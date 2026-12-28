"""Stream processor: match events in, live win probabilities out.

Consumes `match-events`, keeps a MatchTracker per match, and every time a match
minute closes it asks the win-probability API for a forecast. Each forecast is
published to `win-probabilities` and printed as a live ticker line.

The API is called over HTTP rather than imported, so the model can be
redeployed or scaled without touching this service.

Usage:
  python -m src.stream.predictor
Environment:
  KAFKA_BOOTSTRAP  (default localhost:9092)
  API_URL          (default http://localhost:8000)
"""

from __future__ import annotations

import logging
import os
import signal
import time
from typing import Callable

import httpx

from src.stream.messages import BOOTSTRAP, EVENTS_TOPIC, PREDICTIONS_TOPIC, decode, encode, ensure_topics
from src.stream.tracker import MatchTracker

log = logging.getLogger("predictor")

API_URL = os.getenv("API_URL", "http://localhost:8000")

# A function that takes a list of match states and returns the API's predictions.
PredictFn = Callable[[list[dict]], list[dict]]


class Predictor:
    """Message handling with no Kafka in it, so it can be tested directly."""

    def __init__(self, predict: PredictFn):
        self.predict = predict
        self.matches: dict[int, MatchTracker] = {}

    def handle(self, msg: dict) -> list[dict]:
        """One incoming message -> zero or more outgoing forecasts."""
        mid, kind = msg["match_id"], msg["kind"]
        if kind == "match_start":
            self.matches[mid] = MatchTracker(mid, msg["home_team"], msg["away_team"], msg.get("elo_diff", 0.0))
            return []
        tracker = self.matches.get(mid)
        if tracker is None:
            log.warning("message for unknown match %s (missed its match_start?), skipping", mid)
            return []
        if kind == "event":
            states = tracker.add_event(msg)
        elif kind == "match_end":
            states = tracker.finish()
            del self.matches[mid]
        else:
            log.warning("unknown message kind %r", kind)
            return []
        if not states:
            return []

        preds = self.predict(states)
        return [{
            "match_id": mid,
            "home_team": tracker.home_team,
            "away_team": tracker.away_team,
            "minute": s["minute"],
            "home_goals": s["home_goals"],
            "away_goals": s["away_goals"],
            "probabilities": p["probabilities"],
            "fair_odds": p["fair_odds"],
            "model_version": p["model_version"],
            "final": kind == "match_end" and i == len(states) - 1,
        } for i, (s, p) in enumerate(zip(states, preds))]


def http_predict(client: httpx.Client) -> PredictFn:
    """Call /predict/batch, retrying briefly if the API is restarting."""
    def predict(states: list[dict]) -> list[dict]:
        for attempt in range(1, 6):
            try:
                r = client.post("/predict/batch", json={"states": states})
                r.raise_for_status()
                return r.json()["predictions"]
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                if attempt == 5 or (isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500):
                    raise
                log.warning("API call failed (%s), retry %d", exc, attempt)
                time.sleep(attempt)
        raise AssertionError("unreachable")
    return predict


def ticker_line(f: dict) -> str:
    p = f["probabilities"]
    score = f"{f['home_team']} {f['home_goals']}-{f['away_goals']} {f['away_team']}"
    tag = "  FULL TIME" if f["final"] else ""
    return f"{f['minute']:>3}'  {score:<45} H {p['home']:>4.0%}  D {p['draw']:>4.0%}  A {p['away']:>4.0%}{tag}"


def main() -> None:
    from confluent_kafka import Consumer, Producer

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s", datefmt="%H:%M:%S")
    # httpx logs every request at INFO, which buries the ticker; keep its warnings
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ensure_topics(BOOTSTRAP)
    consumer = Consumer({
        "bootstrap.servers": BOOTSTRAP,
        "group.id": "win-prob-predictor",
        "auto.offset.reset": "latest",   # on first start, only matches replayed from now on
        "enable.auto.commit": True,
        # notice within seconds if the topic is created after we subscribe
        # (the default is 5 minutes)
        "topic.metadata.refresh.interval.ms": 5000,
    })
    producer = Producer({"bootstrap.servers": BOOTSTRAP, "linger.ms": 5})
    consumer.subscribe([EVENTS_TOPIC])

    running = True

    def stop(*_):
        nonlocal running
        running = False
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    with httpx.Client(base_url=API_URL, timeout=5.0) as client:
        predictor = Predictor(http_predict(client))
        log.info("listening on %s, API %s", EVENTS_TOPIC, API_URL)
        while running:
            msg = consumer.poll(1.0)
            if msg is None:
                continue
            if msg.error():
                log.error("kafka error: %s", msg.error())
                continue
            try:
                forecasts = predictor.handle(decode(msg.value()))
            except Exception:
                log.exception("failed to process message at offset %s", msg.offset())
                continue
            for f in forecasts:
                producer.produce(PREDICTIONS_TOPIC, key=str(f["match_id"]), value=encode(f))
                print(ticker_line(f), flush=True)
            producer.poll(0)

    log.info("shutting down")
    producer.flush(5)
    consumer.close()


if __name__ == "__main__":
    main()
