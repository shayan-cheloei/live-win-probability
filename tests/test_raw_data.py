"""Sanity checks on the downloaded StatsBomb data.

The most important check: goals counted from the event stream must add up to
the official final score. Every later step (live score, labels, features)
depends on getting this right.

Run with:  pytest -q
"""

from pathlib import Path

import pandas as pd
import pytest

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
EVENTS_DIR = RAW_DIR / "events"

pytestmark = pytest.mark.skipif(
    not (RAW_DIR / "matches.parquet").exists() or not any(EVENTS_DIR.glob("*.parquet")),
    reason="run src/data/download_statsbomb.py first",
)


def goals_from_events(events: pd.DataFrame, team: str) -> int:
    scored = (events["type"] == "Shot") & (events["shot_outcome"] == "Goal") & (events["team"] == team)
    # StatsBomb logs an own goal twice: "Own Goal Against" for the team that
    # put it in its own net, "Own Goal For" for the team that gets the goal.
    own_goal_for = (events["type"] == "Own Goal For") & (events["team"] == team)
    # Period 5 is a penalty shootout; those kicks are not part of the score.
    in_play = events["period"] < 5
    return int(((scored | own_goal_for) & in_play).sum())


def test_matches_table():
    matches = pd.read_parquet(RAW_DIR / "matches.parquet")
    assert matches["match_id"].is_unique
    assert len(matches) > 1000
    assert matches[["home_team", "away_team", "home_score", "away_score"]].notna().all().all()


def test_event_goals_match_final_score():
    matches = pd.read_parquet(RAW_DIR / "matches.parquet").set_index("match_id")
    files = sorted(EVENTS_DIR.glob("*.parquet"))
    mismatches = []
    for f in files:
        mid = int(f.stem)
        m = matches.loc[mid]
        ev = pd.read_parquet(f)
        home, away = goals_from_events(ev, m.home_team), goals_from_events(ev, m.away_team)
        if (home, away) != (m.home_score, m.away_score):
            mismatches.append((mid, m.home_team, m.away_team, (home, away), (m.home_score, m.away_score)))
    assert not mismatches, f"{len(mismatches)}/{len(files)} matches disagree: {mismatches[:5]}"


def test_event_team_names_match_match_table():
    matches = pd.read_parquet(RAW_DIR / "matches.parquet").set_index("match_id")
    bad = []
    for f in sorted(EVENTS_DIR.glob("*.parquet")):
        m = matches.loc[int(f.stem)]
        teams = set(pd.read_parquet(f, columns=["team"])["team"].dropna())
        if teams != {m.home_team, m.away_team}:
            bad.append((int(f.stem), sorted(teams)))
    assert not bad, f"{len(bad)} matches with unexpected team names: {bad[:5]}"


def test_events_are_ordered_and_complete():
    f = next(EVENTS_DIR.glob("*.parquet"))
    ev = pd.read_parquet(f)
    assert ev["index"].is_monotonic_increasing
    assert {"Starting XI", "Half Start", "Half End"} <= set(ev["type"])
    assert ev["period"].min() == 1 and ev["period"].max() >= 2
