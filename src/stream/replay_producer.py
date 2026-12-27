"""Replay a stored match into Kafka event by event, as if it were live.

Reads the raw StatsBomb events of one match and publishes them to the
`match-events` topic in match-clock order, sleeping between events so the
replay runs at a chosen speed.

Usage:
  python -m src.stream.replay_producer                       # El Clasico, 60x speed
  python -m src.stream.replay_producer --speed 120
  python -m src.stream.replay_producer --search Liverpool    # find match ids
  python -m src.stream.replay_producer --match-id 3754097
  python -m src.stream.replay_producer --random-test 3       # 3 random test-set matches at once

--speed 60 means one match minute per real second (about 95 s for a match).

Data comes from the local data/ folder, or from S3 when DATA_URI is set
(e.g. DATA_URI=s3://<bucket>/data, as in Kubernetes). Files are downloaded on
first use into a local cache, so only the matches being replayed are fetched.
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import threading
import time
from pathlib import Path

import pandas as pd

from src.stream.messages import BOOTSTRAP, EVENTS_TOPIC, encode, ensure_topics
from src.stream.tracker import event_clock

log = logging.getLogger("producer")

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path(os.getenv("DATA_CACHE", "/tmp/win-prob-data"))
CLASICO = ("Barcelona", "Real Madrid", "2016-04-02")


def data_file(rel: str) -> Path:
    """Path to a data file, e.g. "raw/matches.parquet": local, or fetched from
    S3 into the cache when DATA_URI=s3://bucket/prefix is set."""
    uri = os.getenv("DATA_URI", "")
    if not uri.startswith("s3://"):
        return ROOT / "data" / rel
    local = CACHE / rel
    if not local.exists():
        from src.stream.s3 import download
        download(f"{uri.rstrip('/')}/{rel}", local)
    return local


def load_matches() -> pd.DataFrame:
    m = pd.read_parquet(data_file("raw/matches.parquet"))
    m["match_date"] = m["match_date"].astype(str)
    return m


def elo_before(match_id: int) -> float:
    """Pre-match Elo difference, as computed for training (minute 0 snapshot)."""
    s = pd.read_parquet(data_file("processed/snapshots.parquet"), columns=["match_id", "minute", "elo_diff"],
                        filters=[("match_id", "==", match_id), ("minute", "==", 0)])
    return float(s["elo_diff"].iloc[0]) if len(s) else 0.0


def build_messages(match_id: int, matches: pd.DataFrame | None = None) -> list[tuple[float, dict]]:
    """All messages for one match as (match_clock_seconds, message), in send order."""
    matches = load_matches() if matches is None else matches
    m = matches.set_index("match_id").loc[match_id]
    ev = pd.read_parquet(data_file(f"raw/events/{match_id}.parquet"))
    ev = ev[ev["period"] < 5].copy()
    ev["clock"] = [event_clock(p, mi, s) for p, mi, s in zip(ev["period"], ev["minute"], ev["second"])]
    ev = ev.sort_values(["clock", "index"], kind="stable")
    card = ev["foul_committed_card"].fillna(ev["bad_behaviour_card"])

    out: list[tuple[float, dict]] = [(0.0, {
        "kind": "match_start", "match_id": int(match_id),
        "home_team": m.home_team, "away_team": m.away_team,
        "elo_diff": elo_before(int(match_id)),
        "competition": m.competition, "match_date": m.match_date,
    })]
    for seq, (row, c) in enumerate(zip(ev.itertuples(index=False), card)):
        xg = row.shot_statsbomb_xg
        out.append((row.clock, {
            "kind": "event", "match_id": int(match_id), "seq": seq,
            "period": int(row.period), "minute": int(row.minute), "second": int(row.second),
            "type": row.type, "team": row.team,
            "shot_outcome": row.shot_outcome if isinstance(row.shot_outcome, str) else None,
            "xg": None if pd.isna(xg) else float(xg),
            "card": c if isinstance(c, str) else None,
        }))
    out.append((out[-1][0], {
        "kind": "match_end", "match_id": int(match_id),
        "home_score": int(m.home_score), "away_score": int(m.away_score),
    }))
    return out


def replay(match_id: int, speed: float, matches: pd.DataFrame, bootstrap: str) -> None:
    from confluent_kafka import Producer

    producer = Producer({"bootstrap.servers": bootstrap, "linger.ms": 5, "enable.idempotence": True})
    msgs = build_messages(match_id, matches)
    start = msgs[0][1]
    log.info("replaying %s vs %s (%s), %d events at %gx", start["home_team"], start["away_team"],
             start["match_date"], len(msgs) - 2, speed)

    t0 = time.monotonic()
    for clock, msg in msgs:
        wait = clock / speed - (time.monotonic() - t0)
        if wait > 0:
            time.sleep(wait)
        producer.produce(EVENTS_TOPIC, key=str(match_id), value=encode(msg))
        producer.poll(0)
    producer.flush(10)
    log.info("finished %s vs %s", start["home_team"], start["away_team"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--match-id", type=int)
    p.add_argument("--random-test", type=int, metavar="N", help="replay N random test-set matches in parallel")
    p.add_argument("--search", help="list matches whose team names contain this text, then exit")
    p.add_argument("--speed", type=float, default=60.0, help="match seconds per real second (default 60)")
    p.add_argument("--bootstrap", default=BOOTSTRAP)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s", datefmt="%H:%M:%S")

    matches = load_matches()
    if args.search:
        hit = matches[matches.home_team.str.contains(args.search, case=False)
                      | matches.away_team.str.contains(args.search, case=False)]
        cols = ["match_id", "match_date", "home_team", "home_score", "away_score", "away_team"]
        print(hit[cols].sort_values("match_date").to_string(index=False))
        return

    if args.random_test:
        test_ids = pd.read_parquet(data_file("processed/snapshots.parquet"), columns=["match_id", "split"]).query("split == 'test'")["match_id"].unique()
        ids = random.sample(sorted(test_ids.tolist()), args.random_test)
    elif args.match_id:
        ids = [args.match_id]
    else:
        h, a, d = CLASICO
        ids = matches.query("home_team == @h and away_team == @a and match_date == @d")["match_id"].tolist()

    ensure_topics(args.bootstrap)
    threads = [threading.Thread(target=replay, args=(i, args.speed, matches, args.bootstrap)) for i in ids]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
