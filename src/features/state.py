"""Turn one live match state into model features.

This is the serving-side twin of src/features/build_features.py. Training
builds features for all minutes of all matches at once with numpy; the API gets
one match state at a time from a live feed and needs the same numbers.

This file depends on nothing outside the standard library, so the Docker image
stays small. tests/test_serving_parity.py checks that, for real matches, these
features equal the training snapshots exactly. That test is what stops
training/serving skew: the classic production ML bug where the model sees
slightly different inputs live than it saw in training.
"""

from __future__ import annotations

import math
from typing import Mapping

FULL = 90  # regular match length in minutes; must match build_features.FULL


def _share(home: float, away: float) -> float:
    return home / (home + away) if home + away > 0 else 0.5


def state_to_features(s: Mapping[str, float]) -> dict[str, float]:
    """Raw counters (what a live data feed provides) -> model features.

    Expected keys: minute, home_goals, away_goals, home_reds, away_reds,
    home_shots, away_shots, home_shots_on_target, away_shots_on_target,
    home_xg, away_xg, home_passes, away_passes, home_xg_last10, away_xg_last10,
    home_shots_last10, away_shots_last10, home_passes_last10,
    away_passes_last10, elo_diff.
    All counts are for events BEFORE the start of `minute`.
    """
    minute = s["minute"]
    time_left = max(FULL - minute, 0)
    elapsed = min(minute / FULL, 1.0)
    goal_diff = s["home_goals"] - s["away_goals"]
    root_left = math.sqrt(time_left + 1)
    is_level = int(goal_diff == 0)

    return {
        "minute": minute,
        "time_left": time_left,
        "elapsed_frac": elapsed,
        "is_second_half": int(minute >= 46),
        "home_goals": s["home_goals"],
        "away_goals": s["away_goals"],
        "goal_diff": goal_diff,
        "home_reds": s["home_reds"],
        "away_reds": s["away_reds"],
        "red_diff": s["home_reds"] - s["away_reds"],
        "home_shots": s["home_shots"],
        "away_shots": s["away_shots"],
        "home_sot": s["home_shots_on_target"],
        "away_sot": s["away_shots_on_target"],
        "home_xg": s["home_xg"],
        "away_xg": s["away_xg"],
        "xg_diff": s["home_xg"] - s["away_xg"],
        "xg_diff_recent": s["home_xg_last10"] - s["away_xg_last10"],
        "shot_diff_recent": s["home_shots_last10"] - s["away_shots_last10"],
        "pass_share_recent": _share(s["home_passes_last10"], s["away_passes_last10"]),
        "pass_share": _share(s["home_passes"], s["away_passes"]),
        "elo_diff": s["elo_diff"],
        "goal_diff_x_elapsed": goal_diff * elapsed,
        "goal_diff_per_time_left": goal_diff / root_left,
        "is_level": is_level,
        "level_per_time_left": is_level / root_left,
        "abs_goal_diff_per_time_left": abs(goal_diff) / root_left,
    }
