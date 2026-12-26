"""Kafka topic names and message shapes, shared by producer and predictor.

Topic `match-events`  (key = match_id, so one match always lands on one
partition and its events stay in order)
  {"kind": "match_start", "match_id", "home_team", "away_team", "elo_diff", "competition", "match_date"}
  {"kind": "event", "match_id", "seq", "period", "minute", "second", "type", "team", "shot_outcome", "xg", "card"}
  {"kind": "match_end", "match_id", "home_score", "away_score"}

Topic `win-probabilities`  (key = match_id)
  {"match_id", "home_team", "away_team", "minute", "home_goals", "away_goals",
   "probabilities": {...}, "fair_odds": {...}, "model_version"}
"""

from __future__ import annotations

import json
import os

EVENTS_TOPIC = os.getenv("EVENTS_TOPIC", "match-events")
PREDICTIONS_TOPIC = os.getenv("PREDICTIONS_TOPIC", "win-probabilities")
BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")
PARTITIONS = 3


def encode(msg: dict) -> bytes:
    return json.dumps(msg, separators=(",", ":")).encode()


def decode(raw: bytes) -> dict:
    return json.loads(raw)


def ensure_topics(bootstrap: str = BOOTSTRAP) -> None:
    """Create both topics if they do not exist yet (safe to call every start)."""
    from confluent_kafka.admin import AdminClient, NewTopic

    import logging

    log = logging.getLogger("topics")
    admin = AdminClient({"bootstrap.servers": bootstrap})
    existing = set(admin.list_topics(timeout=10).topics)
    new = [NewTopic(t, num_partitions=PARTITIONS, replication_factor=1)
           for t in (EVENTS_TOPIC, PREDICTIONS_TOPIC) if t not in existing]
    if not new:
        return
    # Timeouts everywhere: without them, a broker that never answers makes
    # the service hang at startup with no error message.
    futures = admin.create_topics(new, operation_timeout=10, request_timeout=15)
    for topic, fut in futures.items():
        try:
            fut.result(timeout=20)
            log.info("created topic %s", topic)
        except Exception as exc:
            if "TOPIC_ALREADY_EXISTS" in str(exc):   # another service created it at the same moment
                continue
            log.warning("could not create topic %s: %s", topic, exc)
