"""Bookmaker odds: margin removal, and the join to the StatsBomb matches."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.odds import ODDS_DIR, fair_probs, join_odds, overround

ROOT = Path(__file__).resolve().parents[1]
needs_odds = pytest.mark.skipif(
    not (ODDS_DIR / "E0.csv").exists() or not (ROOT / "data" / "raw" / "matches.parquet").exists(),
    reason="run src/data/odds.py and the StatsBomb download first",
)


def test_margin_removal():
    odds = np.array([[2.0, 3.4, 4.0], [1.5, 4.5, 7.0]])
    p = fair_probs(odds)
    assert np.allclose(p.sum(axis=1), 1)
    assert (p[:, 0] > p[:, 2]).all()                       # favourite stays favourite
    assert overround(np.array([[3.0, 3.0, 3.0]]))[0] == pytest.approx(0)   # fair book: no margin


@needs_odds
def test_every_match_gets_exactly_its_own_odds():
    matches = pd.read_parquet(ROOT / "data" / "raw" / "matches.parquet")
    j = join_odds(matches)
    assert len(j) == len(matches) and j["match_id"].is_unique
    assert j["HomeTeam"].notna().all(), "some matches found no odds row"
    assert ((j["FTHG"] == j["home_score"]) & (j["FTAG"] == j["away_score"])).all()
    assert ((j["date"] - j["match_date"]).abs() <= pd.Timedelta(days=1)).all()
    assert j[[f"pinnacle_close_{s}" for s in ("home", "draw", "away")]].notna().all().all()
    # the closing market is sharper than a typical retail book: smaller margin
    assert j["pinnacle_close_overround"].mean() < j["b365_open_overround"].mean()
