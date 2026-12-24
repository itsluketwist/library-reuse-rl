"""Tests for the TRL GRPOTrainer adapter."""

import pytest
from lure import (
    COMPONENTS,
    LibraryReward,
    create_library_reward,
    create_trl_component_rewards,
    create_trl_reward,
    stop_reason_from_tokens,
)


_EOS = 99
_RESPONSE = "<think>r</think>\n```python\nimport requests\nrequests.get(u)\n```"


class TestStopReasonFromTokens:
    """Tests for stop_reason_from_tokens."""

    @pytest.mark.parametrize(
        ("ids", "eos", "expected"),
        [
            ([1, 2, _EOS], _EOS, "stop"),
            ([1, 2, 3], _EOS, "length"),
            ([1, 2, 7], [_EOS, 7], "stop"),
            (None, _EOS, None),
            ([], _EOS, None),
            ([1, _EOS], None, None),
        ],
    )
    def test_stop_reason(self, ids, eos, expected):
        """Ending on an eos token is a natural stop, otherwise the limit was hit."""
        assert stop_reason_from_tokens(ids, eos) == expected


class TestCreateTrlReward:
    """Tests for create_trl_reward."""

    def test_standard_and_conversational_completions(self):
        """Plain-string and chat-message completions score the same."""
        reward = create_trl_reward()

        rewards = reward(
            completions=[_RESPONSE, [{"role": "assistant", "content": _RESPONSE}]],
        )

        assert rewards == [2.0, 2.0]

    def test_truncation_from_completion_ids(self):
        """Completions not ending in eos lose the format component."""
        reward = create_trl_reward(eos_token_id=_EOS)

        rewards = reward(
            completions=[_RESPONSE, _RESPONSE],
            completion_ids=[[1, _EOS], [1, 2]],
        )

        assert rewards == [2.0, 1.75]

    def test_per_row_dataset_columns(self):
        """Each completion uses its own row's columns, and other columns are ignored."""
        reward = create_trl_reward(
            reward=create_library_reward(target_lib_used=1.0),
            target_libraries_column="target_libs",
        )

        rewards = reward(
            completions=[_RESPONSE, _RESPONSE, _RESPONSE],
            local_modules=[[], ["requests"], None],
            target_libs=[["requests"], ["requests"], ["numpy"]],
            trainer_state=object(),
        )

        assert rewards == [3.0, 0.5, 2.0]

    def test_per_item_names_from_id_column(self):
        """A reward created with per-item dicts reads each row's id from the dataset."""
        reward = create_trl_reward(
            reward=create_library_reward(local_modules={"a": ["requests"], "b": []}),
            item_id_column="task_id",
        )

        rewards = reward(
            completions=[_RESPONSE, _RESPONSE],
            task_id=["a", "b"],
        )

        assert rewards == [0.5, 2.0]

    def test_name(self):
        """TRL logs the reward under its name."""
        # getattr, since type checkers don't know a generic callable has a __name__
        assert getattr(create_trl_reward(), "__name__") == "library_reward"


class TestCreateTrlComponentRewards:
    """Tests for create_trl_component_rewards."""

    def test_one_named_function_per_component(self):
        """Each component gets a function named after it, with its own weight."""
        functions, weights = create_trl_component_rewards(
            reward=create_library_reward(target_lib_used=0.0),
        )

        assert [getattr(function, "__name__") for function in functions] == list(
            COMPONENTS
        )
        assert weights == [0.25, 0.25, 0.5, 1.0, 0.0, 0.0, 0.0]

    def test_weighted_sum_matches_the_combined_reward(self):
        """Weighting and adding the components gives create_trl_reward's total."""
        reward = create_library_reward(target_lib_imported=0.3, target_lib_used=0.7)
        batch = {
            "completions": [_RESPONSE, _RESPONSE, "<think>r</think>\nno code"],
            # the second completion was cut off by the token limit
            "completion_ids": [[1, _EOS], [1, 2], [1, _EOS]],
            "target_libs": [["requests"], ["numpy"], []],
        }
        functions, weights = create_trl_component_rewards(
            reward=reward,
            eos_token_id=_EOS,
            target_libraries_column="target_libs",
        )
        combined = create_trl_reward(
            reward=reward,
            eos_token_id=_EOS,
            target_libraries_column="target_libs",
        )

        per_function = [function(**batch) for function in functions]
        totals = [
            sum(weight * values[index] for weight, values in zip(weights, per_function))
            for index in range(3)
        ]

        assert totals == pytest.approx(combined(**batch))
        assert totals == pytest.approx([3.0, 1.75, 0.25])

    def test_a_batch_is_judged_once(self, monkeypatch):
        """Every function reuses one judgement of a batch, and a new batch is judged again."""
        calls = []
        original = LibraryReward.components

        def counted_components(self, *args, **kwargs):
            calls.append(1)
            return original(self, *args, **kwargs)

        monkeypatch.setattr(LibraryReward, "components", counted_components)
        functions, _ = create_trl_component_rewards()

        for function in functions:
            function(completions=[_RESPONSE, _RESPONSE])
        assert len(calls) == 2

        functions[0](completions=["<think>r</think>\nno code"])
        assert len(calls) == 3
