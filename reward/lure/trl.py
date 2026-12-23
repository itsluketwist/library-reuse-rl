"""Use lure rewards with TRL's GRPOTrainer (TRL itself is not a dependency)."""

from collections.abc import Callable, Iterable
from typing import Any

from lure.reward import LibraryReward, create_library_reward


def stop_reason_from_tokens(
    completion_ids: list[int] | None,
    eos_token_id: int | Iterable[int] | None,
) -> str | None:
    """
    Work out how a generation ended from its tokens, for trainers that give reward
    functions no finish reason (TRL only passes the completion's token ids).

    A completion that ends on an end-of-sequence token stopped naturally ("stop"), and
    one that doesn't hit the token limit ("length"). Several eos tokens can be given,
    since some models have more than one.

    Returns "stop" or "length", or None when either input is missing.
    """
    if eos_token_id is None or not completion_ids:
        return None
    eos_ids = {eos_token_id} if isinstance(eos_token_id, int) else set(eos_token_id)
    return "stop" if completion_ids[-1] in eos_ids else "length"


def _completion_text(
    completion: str | list[dict[str, str]],
) -> str:
    """
    Get the text of a TRL completion, which is either a plain string (standard format)
    or a list of chat messages (conversational format).

    Returns the completion text.
    """
    if isinstance(completion, str):
        return completion
    return completion[-1]["content"] if completion else ""


def _eos_list(
    eos_token_id: int | Iterable[int] | None,
) -> list[int] | None:
    """
    Copy the eos token id(s) into a list, so they can be checked for every completion.

    Returns the eos token ids, or None when none were given.
    """
    if eos_token_id is None:
        return None
    return [eos_token_id] if isinstance(eos_token_id, int) else list(eos_token_id)


def _batch_arguments(
    completions: list[Any],
    completion_ids: list[list[int]] | None,
    columns: dict[str, Any],
    eos_ids: list[int] | None,
    local_modules_column: str,
    target_libraries_column: str,
    item_id_column: str,
) -> list[dict[str, Any]]:
    """
    Turn a TRL batch into the arguments a LibraryReward scores each completion with.

    TRL passes every dataset column as a list with one value per completion, so each
    completion takes the value at its own index.

    Returns one dict of LibraryReward arguments per completion.
    """
    local_modules = columns.get(local_modules_column)
    target_libraries = columns.get(target_libraries_column)
    item_ids = columns.get(item_id_column)

    return [
        {
            "response": _completion_text(completion),
            "stop_reason": stop_reason_from_tokens(
                completion_ids[index] if completion_ids else None,
                eos_ids,
            ),
            "item_id": item_ids[index] if item_ids else None,
            "local_modules": local_modules[index] if local_modules else None,
            "target_libraries": target_libraries[index] if target_libraries else None,
        }
        for index, completion in enumerate(completions)
    ]


def create_trl_reward(
    reward: LibraryReward | None = None,
    eos_token_id: int | Iterable[int] | None = None,
    local_modules_column: str = "local_modules",
    target_libraries_column: str = "target_libraries",
    item_id_column: str = "id",
) -> Callable[..., list[float]]:
    """
    Wrap a LibraryReward as a TRL GRPOTrainer reward function.

    TRL calls reward functions with a batch of completions, their token ids, and every
    dataset column as a keyword argument. Pass the tokenizer's `eos_token_id` so truncated
    completions can be detected. If the dataset has `local_modules` or
    `target_libraries` columns (the names can be changed), each row's values are used
    for its completion. If instead the reward was created with dicts keyed by item id, each
    row's id is read from the `item_id_column`. By default the reward uses
    create_library_reward's weights.

    Returns a function to pass in GRPOTrainer's `reward_funcs`.
    """
    library_reward = reward or create_library_reward()
    eos_ids = _eos_list(eos_token_id)

    def reward_function(
        completions: list[Any],
        completion_ids: list[list[int]] | None = None,
        **columns: Any,
    ) -> list[float]:
        """
        Score a batch of TRL completions.

        Returns one reward per completion.
        """
        batch = _batch_arguments(
            completions,
            completion_ids,
            columns,
            eos_ids=eos_ids,
            local_modules_column=local_modules_column,
            target_libraries_column=target_libraries_column,
            item_id_column=item_id_column,
        )
        return [library_reward(**arguments) for arguments in batch]

    # trl logs each reward function under its __name__
    reward_function.__name__ = library_reward.__name__
    return reward_function


def create_trl_component_rewards(
    reward: LibraryReward | None = None,
    eos_token_id: int | Iterable[int] | None = None,
    local_modules_column: str = "local_modules",
    target_libraries_column: str = "target_libraries",
    item_id_column: str = "id",
) -> tuple[list[Callable[..., list[float]]], list[float]]:
    """
    Split a LibraryReward into one TRL reward function per component, so TRL logs how
    often completions satisfy each one (e.g. "rewards/external_lib_used/mean").

    Pass the functions as GRPOTrainer's `reward_funcs` and the weights as GRPOConfig's
    `reward_weights`. Each function gives 1.0 when a completion satisfies its component
    and 0.0 otherwise, and TRL multiplies each by its weight and adds them up, so the
    total reward is the same as create_trl_reward's. Every component in the reward's
    weights gets a function, so a component with weight 0 adds nothing but is still
    logged. Each batch is judged once, then shared by all the functions. The other
    arguments work as in create_trl_reward.

    Returns the reward functions and their weights, in the same order.
    """
    library_reward = reward or create_library_reward()
    eos_ids = _eos_list(eos_token_id)

    # TRL calls every function on the same batch in turn, so the first call judges the
    # batch and the rest reuse it. the cache compares the inputs themselves, so a new
    # batch is always judged afresh
    last_batch: list[dict[str, Any]] = []
    last_components: list[dict[str, bool]] = []

    def batch_components(
        completions: list[Any],
        completion_ids: list[list[int]] | None,
        columns: dict[str, Any],
    ) -> list[dict[str, bool]]:
        """
        Judge every completion in a batch, or reuse the judgement of the same batch.

        Returns one dict of component results per completion.
        """
        batch = _batch_arguments(
            completions,
            completion_ids,
            columns,
            eos_ids=eos_ids,
            local_modules_column=local_modules_column,
            target_libraries_column=target_libraries_column,
            item_id_column=item_id_column,
        )
        if batch != last_batch:
            last_components[:] = [
                library_reward.components(**arguments) for arguments in batch
            ]
            last_batch[:] = batch
        return last_components

    def component_function(
        component: str,
    ) -> Callable[..., list[float]]:
        """
        Build the reward function for a single component.

        Returns a TRL reward function named after the component.
        """

        def reward_function(
            completions: list[Any],
            completion_ids: list[list[int]] | None = None,
            **columns: Any,
        ) -> list[float]:
            """
            Check one component for a batch of TRL completions.

            Returns 1.0 for each completion that satisfies the component, else 0.0.
            """
            return [
                float(components[component])
                for components in batch_components(completions, completion_ids, columns)
            ]

        # trl logs each reward function under its __name__
        reward_function.__name__ = component
        return reward_function

    components = list(library_reward.weights)
    return (
        [component_function(component) for component in components],
        [library_reward.weights[component] for component in components],
    )
