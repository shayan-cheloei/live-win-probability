"""Training/serving parity.

For real matches, rebuild the live match state at each minute straight from
the raw events (simple, one-minute-at-a-time pandas filters), pass it through
the API's feature code (src/features/state.py), and check the result equals
the training snapshot for that minute.

If someone changes a feature in build_features.py and forgets state.py (or the
other way round), this test fails instead of the live model quietly getting
different inputs from the ones it was trained on.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.build_features import FEATURE_COLUMNS
from src.features.state import state_to_features

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOTS = ROOT / "data" / "processed" / "snapshots.parquet"
RAW = ROOT / "data" / "raw"

pytestmark = pytest.mark.skipif(not SNAPSHOTS.exists(), reason="run src/features/build_features.py first")

N_MATCHES = 25
ON_TARGET = {"Goal", "Saved", "Saved To Post"}
RED = {"Red Card", "Second Yellow"}


def live_state(ev: pd.DataFrame, minute: int, home: str, away: str, elo: float) -> dict:
    """Counters a live feed would hold at the start of `minute`."""
    before = ev[ev["clock"] < 60 * minute]
    last10 = before[before["clock"] >= 60 * (minute - 10)]
    s = {"minute": minute, "elo_diff": elo}
    for side, team in (("home", home), ("away", away)):
        b, r = before[before["team"] == team], last10[last10["team"] == team]
        shots, rshots = b[b["type"] == "Shot"], r[r["type"] == "Shot"]
        card = b["foul_committed_card"].fillna(b["bad_behaviour_card"])
        s[f"{side}_goals"] = int(((shots["shot_outcome"] == "Goal").sum()) + (b["type"] == "Own Goal For").sum())
        s[f"{side}_reds"] = int(card.isin(RED).sum())
        s[f"{side}_shots"] = len(shots)
        s[f"{side}_shots_on_target"] = int(shots["shot_outcome"].isin(ON_TARGET).sum())
        s[f"{side}_xg"] = float(shots["shot_statsbomb_xg"].fillna(0).sum())
        s[f"{side}_passes"] = int((b["type"] == "Pass").sum())
        s[f"{side}_xg_last10"] = float(rshots["shot_statsbomb_xg"].fillna(0).sum())
        s[f"{side}_shots_last10"] = len(rshots)
        s[f"{side}_passes_last10"] = int((r["type"] == "Pass").sum())
    return s


def test_live_features_equal_training_snapshots():
    snaps = pd.read_parquet(SNAPSHOTS)
    matches = pd.read_parquet(RAW / "matches.parquet").set_index("match_id")
    test_ids = snaps.loc[snaps["split"] == "test", "match_id"].drop_duplicates()
    ids = test_ids.sample(N_MATCHES, random_state=0)

    checked = 0
    for mid in ids:
        m = matches.loc[mid]
        ev = pd.read_parquet(RAW / "events" / f"{mid}.parquet")
        ev = ev[ev["period"] < 5].copy()
        # same clock rule as training: 1st-half stoppage time is pinned before 45:00
        secs = ev["minute"] * 60 + ev["second"]
        ev["clock"] = np.where(ev["period"] == 1, np.minimum(secs, 45 * 60 - 0.5), secs)

        rows = snaps[snaps["match_id"] == mid]
        for _, row in rows.iterrows():
            minute = int(row["minute"])
            live = state_to_features(live_state(ev, minute, m.home_team, m.away_team, row["elo_diff"]))
            got = np.array([live[c] for c in FEATURE_COLUMNS], dtype=float)
            want = row[FEATURE_COLUMNS].to_numpy(dtype=float)
            bad = ~np.isclose(got, want, atol=1e-9)
            assert not bad.any(), (
                f"match {mid} minute {minute}: "
                + ", ".join(f"{c} live={g} train={w}" for c, g, w in zip(np.array(FEATURE_COLUMNS)[bad], got[bad], want[bad]))
            )
            checked += 1
    assert checked > N_MATCHES * 90
