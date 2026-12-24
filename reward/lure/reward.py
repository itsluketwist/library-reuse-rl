"""Library-usage reward functions: score a response for reusing external libraries."""

import re
from collections.abc import Callable, Hashable, Iterable, Mapping

from lure.extraction import (
    DEFAULT_REASONING_TAGS,
    ReasoningTags,
    normalise_reasoning_tags,
)
from lure.packages import pip_package
from lure.parsing import ParsedResponse, parse_response


# library or module names, given either as one list shared by every response, or as a dict
# mapping each dataset item's id to that item's own list
NamesOption = Iterable[str] | Mapping[Hashable, Iterable[str]]

# says whether a library exists, given its top-level import name and its pypi package name
# (e.g. "yaml" and "PyYAML"): True, False, or None when it can't tell (e.g. a failed
# lookup), which never counts either way
LibraryExists = Callable[[str, str], bool | None]


# every reward component, in the order they are checked
COMPONENTS: tuple[str, ...] = (
    "correct_format",
    "passes_syntax_check",
    "external_lib_imported",
    "external_lib_used",
    "target_lib_imported",
    "target_lib_used",
    "hallucinated_lib_imported",
)


def _normalise(
    name: str,
) -> str:
    """
    Normalise a library name the way PyPI does (PEP 503), so that equivalent spellings
    match: case is ignored, and runs of "-", "_" and "." are treated as the same.

    Returns the normalised name.
    """
    return re.sub(r"[-_.]+", "-", name).casefold()


def is_target_library(
    library: str,
    target_libraries: Iterable[str],
) -> bool:
    """
    Check whether a library is one of the target libraries. The check ignores case and
    "-" / "_" / "." differences, and accepts either the import name or the PyPI name (so
    `PIL` matches "pillow", and `fast_json` matches "fast-json").

    Returns True when the library matches one of the target libraries.
    """
    wanted = {_normalise(name) for name in target_libraries}
    return _normalise(library) in wanted or _normalise(pip_package(library)) in wanted


def components_from_parsed(
    parsed: ParsedResponse,
    target_libraries: Iterable[str] = (),
    require_reasoning: bool = True,
    library_exists: LibraryExists | None = None,
) -> dict[str, bool]:
    """
    Check each reward component against an already-parsed response.

    When `library_exists` is given, a library only earns the external library credit if
    it confirms the library exists, so the credit only goes to real libraries.

    Returns each component name mapped to whether the response satisfies it.
    """
    # a well-formed response has an answer (and reasoning, for thinking models) and was
    # not cut off by the token limit
    has_reasoning = bool(parsed.reasoning) or not require_reasoning
    correct_format = has_reasoning and bool(parsed.answer) and not parsed.truncated

    targets = list(target_libraries)

    # look each imported library up once, by its import and package names, only when
    # there is a function to ask
    exists = (
        {
            library: library_exists(library, pip_package(library))
            for library in sorted(parsed.external_imports)
        }
        if library_exists is not None
        else {}
    )

    # the libraries that earn the external library credit
    credited = {
        library
        for library in parsed.external_imports
        if library_exists is None or exists[library] is True
    }

    return {
        "correct_format": correct_format,
        "passes_syntax_check": parsed.valid,
        "external_lib_imported": bool(credited),
        "external_lib_used": bool(credited & parsed.external_used),
        # the same two checks again, counting only the target libraries
        "target_lib_imported": any(
            is_target_library(library, targets) for library in parsed.external_imports
        ),
        "target_lib_used": any(
            is_target_library(library, targets) for library in parsed.external_used
        ),
        # a library that doesn't exist (an unknown answer, None, doesn't count)
        "hallucinated_lib_imported": any(answer is False for answer in exists.values()),
    }


def library_components(
    response: str | None,
    stop_reason: str | None = None,
    local_modules: Iterable[str] = (),
    target_libraries: Iterable[str] = (),
    require_reasoning: bool = True,
    reasoning_tags: ReasoningTags = DEFAULT_REASONING_TAGS,
    ignore_placeholders: bool = True,
    library_exists: LibraryExists | None = None,
) -> dict[str, bool]:
    """
    Parse a response and check each reward component, for logging or custom rewards.

    With `ignore_placeholders` (the default), placeholder modules such as `your_module`
    never count as libraries (see analysis.is_placeholder_module).

    Returns each component name mapped to whether the response satisfies it.
    """
    parsed = parse_response(
        response,
        stop_reason=stop_reason,
        local_modules=local_modules,
        reasoning_tags=reasoning_tags,
        require_reasoning=require_reasoning,
        ignore_placeholders=ignore_placeholders,
    )
    return components_from_parsed(
        parsed,
        target_libraries=target_libraries,
        require_reasoning=require_reasoning,
        library_exists=library_exists,
    )


def _freeze(
    names: NamesOption,
) -> tuple[str, ...] | dict[Hashable, tuple[str, ...]]:
    """
    Copy a names option into tuples, so later changes to the caller's lists have no effect.

    Returns a tuple of names, or a dict of tuples when names were given per item id.
    """
    # check for a dict first, since iterating a dict would silently give just its keys
    if isinstance(names, Mapping):
        return {item_id: tuple(item_names) for item_id, item_names in names.items()}
    return tuple(names)


def _choose_names(
    option: str,
    given: Iterable[str] | None,
    default: tuple[str, ...] | dict[Hashable, tuple[str, ...]],
    item_id: Hashable | None,
) -> Iterable[str]:
    """
    Choose the names to use for one response: names passed with the response win, then
    the item's entry when the defaults are a dict keyed by item id, then the default list.

    A missing item id raises an error rather than falling back to no names, since silently
    dropping `local_modules` would count the project's own code as external libraries.

    Returns the chosen names.
    """
    if given is not None:
        return given
    if not isinstance(default, dict):
        return default
    if item_id is None:
        raise ValueError(
            f"{option} was given per item id, so pass item_id when scoring a response.",
        )
    if item_id not in default:
        raise ValueError(f"No {option} given for item_id {item_id!r}.")
    return default[item_id]


class LibraryReward:
    """
    A reward function that scores an LLM response for reusing external libraries.

    Calling it with a response returns the total weight of the components the response
    satisfies. The `local_modules` and `target_libraries` given when it is created are
    either one list for every response, or a dict of lists keyed by dataset item id (then
    each call passes its `item_id`). A list passed when calling overrides both.
    `library_exists` is the function that checks libraries really exist.
    """

    def __init__(
        self,
        weights: dict[str, float],
        local_modules: NamesOption = (),
        target_libraries: NamesOption = (),
        require_reasoning: bool = True,
        reasoning_tags: ReasoningTags = DEFAULT_REASONING_TAGS,
        ignore_placeholders: bool = True,
        library_exists: LibraryExists | None = None,
    ) -> None:
        unknown = set(weights) - set(COMPONENTS)
        if unknown:
            raise ValueError(
                f"Unknown reward components: {sorted(unknown)}. Choose from {COMPONENTS}.",
            )
        # without a function to check libraries, this component could never be satisfied
        if weights.get("hallucinated_lib_imported") and library_exists is None:
            raise ValueError(
                "hallucinated_lib_imported needs library_exists, a function that checks "
                "whether a library exists.",
            )

        self.weights = dict(weights)
        self.local_modules = _freeze(local_modules)
        self.target_libraries = _freeze(target_libraries)
        self.library_exists = library_exists
        self.require_reasoning = require_reasoning
        self.ignore_placeholders = ignore_placeholders
        # checked now, so bad tags fail when the reward is created rather than mid-training
        self.reasoning_tags = normalise_reasoning_tags(reasoning_tags)
        # training frameworks (e.g. TRL) use a reward function's __name__ when logging
        self.__name__ = "library_reward"

    @property
    def max_reward(
        self,
    ) -> float:
        """
        The highest reward possible, useful for normalising rewards to [0, 1].

        Returns the sum of the positive component weights.
        """
        return sum(weight for weight in self.weights.values() if weight > 0)

    def components(
        self,
        response: str | None,
        stop_reason: str | None = None,
        item_id: Hashable | None = None,
        local_modules: Iterable[str] | None = None,
        target_libraries: Iterable[str] | None = None,
    ) -> dict[str, bool]:
        """
        Check each reward component for one response.

        Returns each component name mapped to whether the response satisfies it.
        """
        return library_components(
            response,
            stop_reason=stop_reason,
            local_modules=_choose_names(
                "local_modules",
                given=local_modules,
                default=self.local_modules,
                item_id=item_id,
            ),
            target_libraries=_choose_names(
                "target_libraries",
                given=target_libraries,
                default=self.target_libraries,
                item_id=item_id,
            ),
            require_reasoning=self.require_reasoning,
            reasoning_tags=self.reasoning_tags,
            ignore_placeholders=self.ignore_placeholders,
            library_exists=self.library_exists,
        )

    def __call__(
        self,
        response: str | None,
        stop_reason: str | None = None,
        item_id: Hashable | None = None,
        local_modules: Iterable[str] | None = None,
        target_libraries: Iterable[str] | None = None,
    ) -> float:
        """
        Score one response.

        Returns the total weight of the components the response satisfies.
        """
        components = self.components(
            response,
            stop_reason=stop_reason,
            item_id=item_id,
            local_modules=local_modules,
            target_libraries=target_libraries,
        )
        return float(
            sum(
                self.weights.get(component, 0.0)
                for component, satisfied in components.items()
                if satisfied
            ),
        )


def create_library_reward(
    *,
    correct_format: float = 0.25,
    passes_syntax_check: float = 0.25,
    external_lib_imported: float = 0.5,
    external_lib_used: float = 1.0,
    target_lib_imported: float = 0.0,
    target_lib_used: float = 0.0,
    hallucinated_lib_imported: float = 0.0,
    local_modules: NamesOption = (),
    target_libraries: NamesOption = (),
    library_exists: LibraryExists | None = None,
    require_reasoning: bool = True,
    reasoning_tags: ReasoningTags = DEFAULT_REASONING_TAGS,
    ignore_placeholders: bool = True,
) -> LibraryReward:
    """
    Create a reward function that scores LLM responses for reusing external libraries.

    Each component adds its weight to the reward when the response satisfies it:
    - correct_format: the response has reasoning (unless `require_reasoning` is False) and
      an answer, and was not cut off by the token limit. With `require_reasoning`, a
      response with no reasoning tags is unfinished reasoning, so it has no answer (and no
      code) at all.
    - passes_syntax_check: the answer has python code, and all of it is valid.
    - external_lib_imported: the code imports an external (non-standard-library) library.
    - external_lib_used: the code imports an external library and then actually uses it.
    - target_lib_imported: the code imports one of `target_libraries`.
    - target_lib_used: the code imports one of `target_libraries` and then actually uses it.
    - hallucinated_lib_imported: the code imports a library that doesn't exist, according
      to `library_exists` (needed for this component). Give it a negative weight.

    `library_exists` is a function given a library's top-level import name and its PyPI
    package name (e.g. "yaml" and "PyYAML", from pip_package), returning True if the
    library exists, False if it doesn't, or None if it can't tell. When it is given,
    external_lib_imported and external_lib_used only count libraries it says exist.

    `local_modules` are the project's own modules, which are never counted as libraries.
    With `ignore_placeholders` (the default), neither are placeholder modules such as
    `your_module` or `utils`, which stand for code the response doesn't have (see
    analysis.is_placeholder_module) - set it to False to count every import as before.
    Both `local_modules` and `target_libraries` can be one list for every response, or
    a dict mapping each dataset item's id to its own list - then pass the response's
    `item_id` when scoring it. `reasoning_tags` are the (opening, closing) pairs that wrap
    the model's reasoning, e.g. [("[THINK]", "[/THINK]")], defaulting to <think>-style tags.
    Set a weight to 0 to switch that component off.

    Returns a LibraryReward, called as `reward_func(response, stop_reason=..., item_id=...)`.
    """
    return LibraryReward(
        weights={
            "correct_format": correct_format,
            "passes_syntax_check": passes_syntax_check,
            "external_lib_imported": external_lib_imported,
            "external_lib_used": external_lib_used,
            "target_lib_imported": target_lib_imported,
            "target_lib_used": target_lib_used,
            "hallucinated_lib_imported": hallucinated_lib_imported,
        },
        local_modules=local_modules,
        target_libraries=target_libraries,
        require_reasoning=require_reasoning,
        reasoning_tags=reasoning_tags,
        ignore_placeholders=ignore_placeholders,
        library_exists=library_exists,
    )
