"""Kafka round trip on librdkafka's built-in mock broker.

The mock speaks the real Kafka protocol but runs inside this process, so the
test needs no Docker and no running Kafka. It checks the producer's real
replay() publishes a whole match that a consumer can read back in order, and
that the Predictor turns it into one forecast per match minute.
"""

import time
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("confluent_kafka")
from confluent_kafka import Consumer, Producer  # noqa: E402

from src.stream.messages import EVENTS_TOPIC, decode  # noqa: E402
from src.stream.predictor import Predictor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOTS = ROOT / "data" / "processed" / "snapshots.parquet"


@pytest.fixture
def mock_broker():
    holder = Producer({"test.mock.num.brokers": 1, "log_level": 3})
    broker = next(iter(holder.list_topics(timeout=10).brokers.values()))
    bootstrap = f"{broker.host}:{broker.port}"
    holder.produce(EVENTS_TOPIC, b"warmup")      # the mock creates topics on first use
    holder.flush(10)
    yield bootstrap
    holder.flush(1)


@pytest.mark.skipif(not SNAPSHOTS.exists(), reason="run src/features/build_features.py first")
def test_replay_round_trip(mock_broker):
    from src.stream.replay_producer import load_matches, replay

    matches = load_matches()
    mid = int(matches.query("home_team == 'Barcelona' and away_team == 'Real Madrid' "
                            "and match_date == '2016-04-02'")["match_id"].iloc[0])
    replay(mid, speed=1e9, matches=matches, bootstrap=mock_broker)   # no sleeping

    consumer = Consumer({"bootstrap.servers": mock_broker, "group.id": "test",
                         "auto.offset.reset": "earliest", "log_level": 3})
    consumer.subscribe([EVENTS_TOPIC])
    fake_api = lambda states: [  # noqa: E731
        {"probabilities": {}, "fair_odds": {}, "model_version": "fake"} for _ in states]
    predictor = Predictor(fake_api)

    received, forecasts, deadline = [], [], time.time() + 30
    while time.time() < deadline and not (forecasts and forecasts[-1]["final"]):
        msg = consumer.poll(0.5)
        if msg is None or msg.error() or msg.value() == b"warmup":
            continue
        m = decode(msg.value())
        received.append(m)
        forecasts += predictor.handle(m)
    consumer.close()

    assert received[0]["kind"] == "match_start" and received[-1]["kind"] == "match_end"
    seqs = [m["seq"] for m in received if m["kind"] == "event"]
    assert seqs == list(range(len(seqs)))           # every event, in order (one key = one partition)
    n_minutes = pd.read_parquet(SNAPSHOTS, filters=[("match_id", "==", mid)])["minute"].nunique()
    assert len(forecasts) == n_minutes
    assert (forecasts[-1]["home_goals"], forecasts[-1]["away_goals"]) == (1, 2)
