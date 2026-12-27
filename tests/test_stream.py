"""Tests for the streaming pipeline (src/stream/), without a Kafka broker.

1. Tracker unit tests on tiny hand-made event streams.
2. Streaming parity: replay real matches message by message through the
   tracker and check every emitted state gives the same features as the
   training snapshot for that minute.
3. End to end: producer messages -> Predictor -> real FastAPI app, checking
   the live forecasts equal the model's forecasts on the training snapshots.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.features.build_features import FEATURE_COLUMNS
from src.features.state import state_to_features
from src.stream.predictor import Predictor, ticker_line
from src.stream.tracker import MatchTracker

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOTS = ROOT / "data" / "processed" / "snapshots.parquet"
MODEL = ROOT / "models" / "logreg_params.json"
needs_data = pytest.mark.skipif(not SNAPSHOTS.exists(), reason="run src/features/build_features.py first")


def ev(minute, second=0, period=None, type="Pass", team="H", **kw):
    period = period or (1 if minute < 45 else 2)
    return {"period": period, "minute": minute, "second": second, "type": type, "team": team, **kw}


# --------------------------------------------------------------------------
# 1. tracker unit tests
# --------------------------------------------------------------------------

def test_minutes_close_only_when_the_stream_moves_past_them():
    t = MatchTracker(1, "H", "A")
    assert [s["minute"] for s in t.add_event(ev(0, 5))] == [0]          # minute 0 closes at 0:00
    assert t.add_event(ev(0, 30)) == []
    closed = t.add_event(ev(3, 10, type="Shot", shot_outcome="Goal", xg=0.4))
    assert [s["minute"] for s in closed] == [1, 2, 3]                    # skipped minutes are filled in
    assert all(s["home_goals"] == 0 for s in closed)                     # goal at 3:10 not yet known at 3:00
    nxt = t.add_event(ev(4, 0))
    assert nxt[0]["minute"] == 4 and nxt[0]["home_goals"] == 1 and nxt[0]["home_xg"] == pytest.approx(0.4)


def test_first_half_stoppage_is_counted_before_half_time():
    t = MatchTracker(1, "H", "A")
    t.add_event(ev(10))
    t.add_event(ev(46, 30, period=1, type="Own Goal For", team="A"))      # 1st-half stoppage time
    closed = t.add_event(ev(45, 0, period=2))
    assert closed[-1]["minute"] == 45 and closed[-1]["away_goals"] == 1


def test_red_cards_and_last10_window():
    t = MatchTracker(1, "H", "A")
    t.add_event(ev(5, type="Shot", shot_outcome="Saved", xg=0.1))
    t.add_event(ev(20, type="Foul Committed", team="A", card="Second Yellow"))
    s = t.add_event(ev(21))[-1]
    assert s["minute"] == 21 and s["away_reds"] == 1
    assert s["home_shots_on_target"] == 1 and s["home_shots_last10"] == 0   # the shot was 16 minutes ago


def test_finish_runs_to_full_time_and_stoppage():
    t = MatchTracker(1, "H", "A")
    t.add_event(ev(0, 1))
    t.add_event(ev(93, 20))
    rest = t.finish()
    assert rest[-1]["minute"] == 94 and t.finished


# --------------------------------------------------------------------------
# 2. streaming parity with training snapshots
# --------------------------------------------------------------------------

@needs_data
def test_streamed_states_equal_training_snapshots():
    from src.stream.replay_producer import build_messages, load_matches

    snaps = pd.read_parquet(SNAPSHOTS)
    matches = load_matches()
    ids = snaps.loc[snaps["split"] == "test", "match_id"].drop_duplicates().sample(25, random_state=1)

    for mid in ids:
        states = []
        tracker = None
        for _, msg in build_messages(int(mid), matches):
            if msg["kind"] == "match_start":
                tracker = MatchTracker(mid, msg["home_team"], msg["away_team"], msg["elo_diff"])
            elif msg["kind"] == "event":
                states += tracker.add_event(msg)
            else:
                states += tracker.finish()

        want = snaps[snaps["match_id"] == mid].sort_values("minute")
        assert [s["minute"] for s in states] == want["minute"].tolist(), f"match {mid}: minutes differ"
        got = np.array([[state_to_features(s)[c] for c in FEATURE_COLUMNS] for s in states])
        bad = ~np.isclose(got, want[FEATURE_COLUMNS].to_numpy(dtype=float), atol=1e-9)
        assert not bad.any(), f"match {mid}: {np.array(FEATURE_COLUMNS)[bad.any(axis=0)]}"


# --------------------------------------------------------------------------
# 3. end to end without Kafka
# --------------------------------------------------------------------------

@needs_data
@pytest.mark.skipif(not MODEL.exists(), reason="run src/models/export_logreg.py first")
def test_end_to_end_replay_through_the_api(monkeypatch):
    import joblib
    from src.stream.replay_producer import build_messages, load_matches

    monkeypatch.setenv("MODEL_PATH", str(MODEL))
    from src.api.main import app

    matches = load_matches()
    mid = int(matches.query("home_team == 'Barcelona' and away_team == 'Real Madrid' "
                            "and match_date == '2016-04-02'")["match_id"].iloc[0])

    with TestClient(app) as client:
        def predict(states):
            r = client.post("/predict/batch", json={"states": states})
            assert r.status_code == 200, r.text
            return r.json()["predictions"]

        p = Predictor(predict)
        forecasts = [f for _, m in build_messages(mid, matches) for f in p.handle(json.loads(json.dumps(m)))]

    snaps = pd.read_parquet(SNAPSHOTS).query("match_id == @mid").sort_values("minute")
    assert [f["minute"] for f in forecasts] == snaps["minute"].tolist()
    assert forecasts[-1]["final"] and not any(f["final"] for f in forecasts[:-1])
    assert (forecasts[-1]["home_goals"], forecasts[-1]["away_goals"]) == (1, 2)

    # live forecasts == the trained model applied to the training snapshots
    expected = joblib.load(ROOT / "models" / "logreg.joblib").predict_proba(snaps[FEATURE_COLUMNS])
    live = np.array([[f["probabilities"][k] for k in ("home", "draw", "away")] for f in forecasts])
    assert np.abs(live - expected).max() < 1e-4      # API rounds to 4 decimals

    assert "FULL TIME" in ticker_line(forecasts[-1])
    assert p.matches == {}                            # finished matches are cleaned up


def test_messages_for_unknown_match_are_skipped():
    p = Predictor(lambda states: pytest.fail("API should not be called"))
    assert p.handle({"kind": "event", "match_id": 99, "period": 1, "minute": 1, "second": 0}) == []


@needs_data
def test_replay_from_s3_matches_local(tmp_path, monkeypatch):
    """With DATA_URI=s3://..., the producer fetches only what it needs and
    builds exactly the same messages as from the local data folder."""
    moto = pytest.importorskip("moto")
    import boto3

    from src.stream import replay_producer as rp

    local_matches = rp.load_matches()
    mid = int(local_matches["match_id"].iloc[0])
    expected = rp.build_messages(mid, local_matches)

    for var in ("AWS_ENDPOINT_URL", "AWS_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "eu-central-1")
    with moto.mock_aws():
        s3 = boto3.client("s3", region_name="eu-central-1")
        s3.create_bucket(Bucket="replay-test", CreateBucketConfiguration={"LocationConstraint": "eu-central-1"})
        data = ROOT / "data"
        for rel in ("raw/matches.parquet", "processed/snapshots.parquet", f"raw/events/{mid}.parquet"):
            s3.upload_file(str(data / rel), "replay-test", f"data/{rel}")

        monkeypatch.setenv("DATA_URI", "s3://replay-test/data")
        monkeypatch.setattr(rp, "CACHE", tmp_path)
        got = rp.build_messages(mid, rp.load_matches())

    assert got == expected
    cached = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.parquet"))
    assert cached == sorted(["processed/snapshots.parquet", "raw/matches.parquet", f"raw/events/{mid}.parquet"])
