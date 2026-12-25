"""Download StatsBomb open event data for full 2015/16 league seasons.

Saves:
  data/raw/matches.parquet            one row per match (teams, final score, date)
  data/raw/events/<match_id>.parquet  every event of that match (trimmed columns)

The script is resumable: matches already on disk are skipped, so you can stop
it and run it again. Use --limit to grab a few matches for a quick test.

Usage:
  python src/data/download_statsbomb.py              # all ~1,500 matches
  python src/data/download_statsbomb.py --limit 10   # quick test
"""

from __future__ import annotations

import argparse
import logging
import socket
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from statsbombpy import sb
from tqdm import tqdm

# statsbombpy warns on every call that we are not using paid credentials.
warnings.filterwarnings("ignore", message=".*credentials.*")

# statsbombpy makes HTTP requests with no timeout, so one stalled connection
# can freeze the whole download. A default socket timeout turns a stall into
# an error, which the retry loop in fetch_events() then handles.
socket.setdefaulttimeout(30)

log = logging.getLogger("download")

# Full 2015/16 seasons available in StatsBomb open data (season_id 27).
# The Bundesliga 2015/16 set is only 34 matches, so it is left out.
COMPETITIONS = {
    "Premier League": (2, 27),
    "La Liga": (11, 27),
    "Serie A": (12, 27),
    "Ligue 1": (7, 27),
}

MATCH_COLUMNS = [
    "match_id", "match_date", "kick_off", "competition", "season",
    "home_team", "away_team", "home_score", "away_score", "match_week",
]

# Only the event columns the win-probability features need. Keeping this list
# short makes each file ~10x smaller than the full StatsBomb event table.
EVENT_COLUMNS = [
    "id", "index", "match_id", "period", "minute", "second", "timestamp",
    "type", "team", "possession", "possession_team", "player", "location",
    "shot_outcome", "shot_statsbomb_xg", "shot_type",
    "foul_committed_card", "bad_behaviour_card",
    "pass_outcome", "out",
]

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
EVENTS_DIR = RAW_DIR / "events"


def fetch_matches() -> pd.DataFrame:
    frames = []
    for name, (comp_id, season_id) in COMPETITIONS.items():
        df = sb.matches(competition_id=comp_id, season_id=season_id)
        log.info("%-15s %4d matches", name, len(df))
        frames.append(df)
    matches = pd.concat(frames, ignore_index=True)
    return matches[MATCH_COLUMNS].sort_values(["competition", "match_date"]).reset_index(drop=True)


def fetch_events(match_id: int, retries: int = 3) -> pd.DataFrame:
    for attempt in range(1, retries + 1):
        try:
            events = sb.events(match_id=match_id)
            break
        except Exception as exc:  # network hiccups from GitHub raw content
            if attempt == retries:
                raise
            log.warning("match %s attempt %d failed: %s", match_id, attempt, exc)
            time.sleep(2 * attempt)

    # Some columns only exist when that event type occurred in the match
    # (e.g. no red card -> no bad_behaviour_card column). Add them as empty.
    for col in EVENT_COLUMNS:
        if col not in events.columns:
            events[col] = None
    events = events[EVENT_COLUMNS].sort_values("index").reset_index(drop=True)

    # Parquet cannot store Python lists in an object column mixed with NaN,
    # so turn locations like [60.0, 40.0] into two float columns.
    loc = events.pop("location")
    events["x"] = loc.map(lambda v: v[0] if isinstance(v, list) else None).astype("float64")
    events["y"] = loc.map(lambda v: v[1] if isinstance(v, list) else None).astype("float64")
    return events


def align_team_names(events: pd.DataFrame, home: str, away: str) -> pd.DataFrame:
    """Make event team names match the match table.

    In some Ligue 1 matches the events say "Marseille" or "Caen" while the
    match table says "Olympique de Marseille" or "Stade Malherbe Caen". Without
    this fix those teams would look like they never scored. If exactly one of
    the two names already matches, the other event name must be the other team.
    """
    names = set(events["team"].dropna())
    if names == {home, away}:
        return events
    if len(names) != 2:
        raise ValueError(f"expected 2 teams in events, got {sorted(names)}")
    mapping: dict[str, str] = {}
    if home in names:
        mapping = {(names - {home}).pop(): away}
    elif away in names:
        mapping = {(names - {away}).pop(): home}
    else:
        raise ValueError(f"cannot match event teams {sorted(names)} to {home!r} / {away!r}")
    log.info("renamed %s in events to match %s vs %s", mapping, home, away)
    for col in ("team", "possession_team"):
        events[col] = events[col].replace(mapping)
    return events


def download_one(match_id: int, home: str, away: str) -> tuple[int, int]:
    out = EVENTS_DIR / f"{match_id}.parquet"
    if out.exists():
        return match_id, -1
    events = align_team_names(fetch_events(match_id), home, away)
    tmp = out.with_suffix(".tmp")
    events.to_parquet(tmp, index=False)
    tmp.rename(out)  # write-then-rename so a crash never leaves a half file
    return match_id, len(events)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None, help="only download the first N matches")
    parser.add_argument("--workers", type=int, default=8, help="parallel downloads")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    EVENTS_DIR.mkdir(parents=True, exist_ok=True)

    matches = fetch_matches()
    matches.to_parquet(RAW_DIR / "matches.parquet", index=False)
    log.info("saved %d matches to %s", len(matches), RAW_DIR / "matches.parquet")

    todo = matches[["match_id", "home_team", "away_team"]]
    if args.limit:
        todo = todo.head(args.limit)
    ids = todo["match_id"].astype(int).tolist()

    failed, skipped = [], 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(download_one, int(mid), home, away): int(mid)
            for mid, home, away in todo.itertuples(index=False)
        }
        for fut in tqdm(as_completed(futures), total=len(futures), desc="events"):
            mid = futures[fut]
            try:
                _, n = fut.result()
                skipped += n == -1
            except Exception as exc:
                failed.append(mid)
                log.error("match %s failed: %s", mid, exc)

    log.info("done: %d downloaded, %d already on disk, %d failed",
             len(ids) - skipped - len(failed), skipped, len(failed))
    if failed:
        log.info("run the script again to retry failed matches: %s", failed)


if __name__ == "__main__":
    main()
