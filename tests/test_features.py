"""Checks on the per-minute snapshots built by src/features/build_features.py.

The two things that would silently ruin the model:
  1. leakage  - a snapshot that "knows" about events after its minute
  2. bad labels or splits - wrong result, or one match in two splits
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.build_features import (
    FEATURE_COLUMNS, add_elo, match_snapshots, per_minute, recent,
)

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOTS = ROOT / "data" / "processed" / "snapshots.parquet"
RAW = ROOT / "data" / "raw"


# --------------------------------------------------------------------------
# unit tests on tiny hand-made inputs (no data download needed)
# --------------------------------------------------------------------------

def make_events(rows):
    cols = ["period", "minute", "second", "type", "team", "shot_outcome",
            "shot_statsbomb_xg", "foul_committed_card", "bad_behaviour_card"]
    return pd.DataFrame([dict(zip(cols, r)) for r in rows])


def test_event_is_only_known_from_the_next_minute():
    # goal at 10:30 -> not in snapshot for minute 10, present from minute 11
    clock = np.array([10 * 60 + 30.0])
    cum = per_minute(clock, np.array([True]), None, 20)
    assert cum[10] == 0 and cum[11] == 1 and cum[19] == 1


def test_recent_window():
    cum = np.arange(15, dtype=float)          # one event per minute
    r = recent(cum, window=10)
    assert r[5] == 5 and r[14] == 10


def test_snapshots_on_a_tiny_match():
    ev = make_events([
        (1, 0, 0, "Pass", "H", None, None, None, None),
        (1, 20, 0, "Shot", "A", "Goal", 0.30, None, None),
        (1, 46, 10, "Shot", "H", "Goal", 0.80, None, None),   # 1st-half stoppage
        (2, 60, 0, "Foul Committed", "A", None, None, "Second Yellow", None),
        (2, 70, 0, "Own Goal For", "H", None, None, None, None),
        (2, 92, 0, "Pass", "A", None, None, None, None),
    ])
    s = match_snapshots(ev, "H", "A").set_index("minute")
    assert s.loc[20, "away_goals"] == 0 and s.loc[21, "away_goals"] == 1
    assert s.loc[45, "goal_diff"] == 0            # stoppage goal counted by half-time
    assert s.loc[61, "away_reds"] == 1 and s.loc[61, "red_diff"] == -1
    assert s.loc[70, "goal_diff"] == 0 and s.loc[71, "goal_diff"] == 1
    assert s.loc[45, "home_xg"] == pytest.approx(0.80)
    assert s.index.max() == 93                    # runs into stoppage time
    assert s.loc[93, "time_left"] == 0


def test_elo_uses_only_earlier_matches():
    m = pd.DataFrame({
        "match_id": [1, 2, 3],
        "match_date": pd.to_datetime(["2015-08-01", "2015-08-08", "2015-08-15"]),
        "kick_off": ["15:00"] * 3,
        "competition": ["L"] * 3,
        "home_team": ["X", "Y", "X"],
        "away_team": ["Y", "Z", "Z"],
        "home_score": [3, 0, 0],
        "away_score": [0, 0, 0],
    })
    e = add_elo(m).set_index("match_id")["elo_diff"]
    assert e[1] == 0                 # nobody has played yet
    assert e[2] < 0                  # Y lost match 1, Z unrated
    assert e[3] > 0                  # X won match 1


# --------------------------------------------------------------------------
# checks on the real built dataset
# --------------------------------------------------------------------------

needs_data = pytest.mark.skipif(not SNAPSHOTS.exists(), reason="run src/features/build_features.py first")


@pytest.fixture(scope="module")
def snaps():
    return pd.read_parquet(SNAPSHOTS)


@needs_data
def test_columns_and_no_missing(snaps):
    assert set(FEATURE_COLUMNS) <= set(snaps.columns)
    assert not snaps[FEATURE_COLUMNS + ["result"]].isna().any().any()


@needs_data
def test_every_match_starts_level_and_ends_at_final_score(snaps):
    matches = pd.read_parquet(RAW / "matches.parquet").set_index("match_id")
    first = snaps.groupby("match_id").first()
    last = snaps.groupby("match_id").last()
    assert (first["minute"] == 0).all()
    assert (first[["home_goals", "away_goals", "home_xg", "away_xg"]] == 0).all().all()
    m = matches.loc[last.index]
    assert (last["home_goals"] == m["home_score"]).all()
    assert (last["away_goals"] == m["away_score"]).all()


@needs_data
def test_labels_match_final_score(snaps):
    last = snaps.groupby("match_id").last()
    expected = np.select([last.goal_diff > 0, last.goal_diff == 0], [0, 1], 2)
    assert (last["result"].to_numpy() == expected).all()


@needs_data
def test_counts_never_go_down(snaps):
    cum_cols = ["home_goals", "away_goals", "home_shots", "away_shots", "home_xg", "away_xg", "home_reds", "away_reds"]
    diffs = snaps.groupby("match_id")[cum_cols].diff().fillna(0)
    assert (diffs >= -1e-9).all().all()


@needs_data
def test_each_match_in_exactly_one_split_and_splits_are_chronological(snaps):
    per_match = snaps.groupby("match_id")["split"].nunique()
    assert (per_match == 1).all()
    dates = snaps.groupby("split")["match_date"].agg(["min", "max"])
    assert dates.loc["train", "max"] < dates.loc["valid", "min"]
    assert dates.loc["valid", "max"] < dates.loc["test", "min"]
