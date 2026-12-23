"""Tests for the reward profiles in config/rewards.yaml, scored with lure's reward."""

import pytest
import yaml
from lure import LibraryReward

from src.utils.config import load_yaml_config


_REWARDS_CONFIG = "config/rewards.yaml"

# every profile in the rewards config
with open(_REWARDS_CONFIG) as file:
    _PROFILES = list(yaml.safe_load(file))

# one answer of each kind, scored against the main profiles (import, usage, target)
# and lu-import (import's first weights). "numpy" is the task's only target library
_PROFILE_CASES = {
    "hand-written": "print(sum([1, 2]))",
    "unused target import": "import numpy\nprint(sum([1, 2]))",
    "uses another library": "import pandas as pd\npd.Series([1, 2]).sum()",
    "uses a target library": "import numpy as np\nnp.sum([1, 2])",
}


def _score(
    profile: str,
    code: str,
) -> float:
    """
    Score a finished answer holding `code` with a profile's reward, for a task whose only
    target library is numpy.

    Returns the reward.
    """
    reward = LibraryReward(
        weights=load_yaml_config(config_file=_REWARDS_CONFIG, key=profile),
    )
    return reward(
        f"reasoning</think>\n```python\n{code}\n```",
        stop_reason="stop",
        local_modules=[],
        target_libraries=["numpy"],
    )


@pytest.mark.parametrize("profile", _PROFILES)
def test_every_profile_is_a_valid_lure_reward(profile: str):
    """Lure rejects unknown component names, so a typo in a profile fails here."""
    weights = load_yaml_config(config_file=_REWARDS_CONFIG, key=profile)

    assert LibraryReward(weights=weights).weights == weights


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        (
            "hand-written",
            {
                "lu-import": 1.0,
                "lu-import-matched": 0.5,
                "lu-usage": 0.5,
                "lu-target": 0.5,
            },
        ),
        (
            "unused target import",
            {
                "lu-import": 2.0,
                "lu-import-matched": 2.0,
                "lu-usage": 1.0,
                "lu-target": 1.0,
            },
        ),
        (
            "uses another library",
            {
                "lu-import": 2.0,
                "lu-import-matched": 2.0,
                "lu-usage": 2.0,
                "lu-target": 0.5,
            },
        ),
        (
            "uses a target library",
            {
                "lu-import": 2.0,
                "lu-import-matched": 2.0,
                "lu-usage": 2.0,
                "lu-target": 2.0,
            },
        ),
    ],
)
def test_main_profiles_score_each_kind_of_response(
    case: str,
    expected: dict[str, float],
):
    """The import, usage and target rewards differ only in which library use they pay."""
    scores = {profile: _score(profile, _PROFILE_CASES[case]) for profile in expected}

    assert scores == pytest.approx(expected)


@pytest.mark.parametrize("case", list(_PROFILE_CASES))
def test_half_target_profile_sits_between_usage_and_target(case: str):
    """lu-target-half pays every kind of response the average of lu-usage and lu-target."""
    scores = {
        profile: _score(profile, _PROFILE_CASES[case])
        for profile in ["lu-usage", "lu-target", "lu-target-half"]
    }

    assert scores["lu-target-half"] == pytest.approx(
        (scores["lu-usage"] + scores["lu-target"]) / 2
    )
