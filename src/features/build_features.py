"""Turn raw StatsBomb events into per-minute match-state snapshots.

One row = the state of one match at the START of one game minute, using only
events that happened before that moment. The label is the final result.
That is exactly what a live model sees: "it's minute 63, here is everything so
far, what happens next?"

Output: data/processed/snapshots.parquet

Columns
  keys      match_id, competition, match_date, split, minute
  label     result (0 = home win, 1 = draw, 2 = away win)
  features  see FEATURE_COLUMNS below (all from the home team's point of view
            where a difference is used: positive = good for home)

Usage:
  python src/features/build_features.py
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

log = logging.getLogger("features")

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
EVENTS_DIR = RAW_DIR / "events"
OUT_DIR = ROOT / "data" / "processed"

HALF = 45 * 60          # seconds in a regular half
FULL = 90               # regular match length in minutes
WINDOW = 10             # minutes for "recent momentum" features
RED_CARDS = {"Red Card", "Second Yellow"}

# Chronological split, the same for all leagues. Training only on earlier
# matches and testing on later ones mimics real use: you never get to train
# on the future. Split is by match, so no match appears in two sets.
TRAIN_END = pd.Timestamp("2016-02-01")   # train:  Aug 2015 - Jan 2016
VALID_END = pd.Timestamp("2016-04-01")   # valid:  Feb - Mar 2016
                                         # test:   Apr - May 2016

# Elo settings for the pre-match team-strength rating.
ELO_START, ELO_K, ELO_HOME = 1500.0, 20.0, 60.0

LABELS = {"H": 0, "D": 1, "A": 2}

FEATURE_COLUMNS = [
    # clock
    "minute", "time_left", "elapsed_frac", "is_second_half",
    # score
    "home_goals", "away_goals", "goal_diff",
    # discipline
    "home_reds", "away_reds", "red_diff",
    # chances so far
    "home_shots", "away_shots", "home_sot", "away_sot",
    "home_xg", "away_xg", "xg_diff",
    # recent momentum (last WINDOW minutes)
    "xg_diff_recent", "shot_diff_recent", "pass_share_recent",
    # control so far
    "pass_share",
    # pre-match strength (Elo before kick-off, from earlier results only)
    "elo_diff",
    # interactions that help linear models: a 1-goal lead matters more late
    "goal_diff_x_elapsed", "goal_diff_per_time_left",
    # level-game features: the interactions above are all 0 when the score is
    # level, so without these a linear model cannot learn that "level with
    # little time left" means a draw is very likely (found by an API test)
    "is_level", "level_per_time_left", "abs_goal_diff_per_time_left",
]


# --------------------------------------------------------------------------
# pre-match strength
# --------------------------------------------------------------------------

def add_elo(matches: pd.DataFrame) -> pd.DataFrame:
    """Elo rating difference (home - away) before each match.

    Each league is rated separately, in kick-off order, using only results
    of matches that finished earlier, so there is no leakage. Ratings start
    equal, so the first weeks of the season carry little information.
    """
    matches = matches.sort_values(["match_date", "kick_off", "match_id"]).copy()
    ratings: dict[tuple[str, str], float] = {}
    diffs = []
    for row in matches.itertuples(index=False):
        hk, ak = (row.competition, row.home_team), (row.competition, row.away_team)
        rh, ra = ratings.get(hk, ELO_START), ratings.get(ak, ELO_START)
        diffs.append(rh - ra)

        expected_home = 1 / (1 + 10 ** ((ra - (rh + ELO_HOME)) / 400))
        gd = row.home_score - row.away_score
        actual_home = 1.0 if gd > 0 else 0.5 if gd == 0 else 0.0
        margin = math.log(abs(gd) + 1) + 1          # bigger wins move ratings more
        delta = ELO_K * margin * (actual_home - expected_home)
        ratings[hk], ratings[ak] = rh + delta, ra - delta

    matches["elo_diff"] = diffs
    return matches


# --------------------------------------------------------------------------
# per-match snapshots
# --------------------------------------------------------------------------

def event_clock(events: pd.DataFrame) -> np.ndarray:
    """Seconds since kick-off on a single 0-90+ clock.

    StatsBomb minutes are already cumulative (2nd half starts at 45:00), but
    first-half stoppage time (45:00-47:xx in period 1) overlaps the start of
    the second half. Those events are pinned to just before half-time.
    """
    secs = events["minute"].to_numpy() * 60 + events["second"].to_numpy()
    first = events["period"].to_numpy() == 1
    return np.where(first, np.minimum(secs, HALF - 0.5), secs).astype(float)


def per_minute(clock: np.ndarray, mask: np.ndarray, weights: np.ndarray | None, n: int) -> np.ndarray:
    """Cumulative total at the START of each minute 0..n-1.

    An event at clock c (seconds) is known from minute floor(c/60)+1 onwards,
    so the snapshot for minute m only contains events strictly before m:00.
    """
    bins = np.floor(clock[mask] / 60).astype(int) + 1
    bins = np.clip(bins, 0, n - 1)
    w = None if weights is None else weights[mask]
    counts = np.bincount(bins, weights=w, minlength=n)[:n]
    return np.cumsum(counts)


def recent(cum: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """Amount added during the last `window` minutes, from a cumulative series."""
    shifted = np.concatenate([np.zeros(window), cum[:-window]]) if len(cum) > window else np.zeros_like(cum)
    return cum - shifted


def match_snapshots(events: pd.DataFrame, home: str, away: str) -> pd.DataFrame:
    events = events[events["period"] < 5].reset_index(drop=True)   # no shootouts
    clock = event_clock(events)
    # one snapshot per minute from kick-off (0) to full time (last event + 1)
    n = max(FULL, int(np.floor(clock.max() / 60)) + 1) + 1

    etype = events["type"].to_numpy()
    team = events["team"].to_numpy()
    shot = etype == "Shot"
    outcome = events["shot_outcome"].to_numpy()
    xg = events["shot_statsbomb_xg"].fillna(0).to_numpy(dtype=float)
    card = events["foul_committed_card"].fillna(events["bad_behaviour_card"]).to_numpy()
    is_red = np.isin(card, list(RED_CARDS))
    is_pass = etype == "Pass"
    goal = (shot & (outcome == "Goal")) | (etype == "Own Goal For")
    on_target = shot & np.isin(outcome, ["Goal", "Saved", "Saved To Post"])

    def side(mask: np.ndarray, who: str, weights: np.ndarray | None = None) -> np.ndarray:
        return per_minute(clock, mask & (team == who), weights, n)

    s = {}
    for prefix, who in (("home", home), ("away", away)):
        s[f"{prefix}_goals"] = side(goal, who)
        s[f"{prefix}_reds"] = side(is_red, who)
        s[f"{prefix}_shots"] = side(shot, who)
        s[f"{prefix}_sot"] = side(on_target, who)
        s[f"{prefix}_xg"] = side(shot, who, xg)
        s[f"{prefix}_passes"] = side(is_pass, who)

    minute = np.arange(n)
    df = pd.DataFrame(s)
    df["minute"] = minute
    df["time_left"] = np.maximum(FULL - minute, 0)
    df["elapsed_frac"] = np.minimum(minute / FULL, 1.0)
    df["is_second_half"] = (minute >= 46).astype(int)
    df["goal_diff"] = df["home_goals"] - df["away_goals"]
    df["red_diff"] = df["home_reds"] - df["away_reds"]
    df["xg_diff"] = df["home_xg"] - df["away_xg"]

    hp, ap = df["home_passes"].to_numpy(), df["away_passes"].to_numpy()
    df["pass_share"] = np.where(hp + ap > 0, hp / np.maximum(hp + ap, 1), 0.5)
    rhp, rap = recent(hp), recent(ap)
    df["pass_share_recent"] = np.where(rhp + rap > 0, rhp / np.maximum(rhp + rap, 1), 0.5)
    df["xg_diff_recent"] = recent(df["home_xg"].to_numpy()) - recent(df["away_xg"].to_numpy())
    df["shot_diff_recent"] = recent(df["home_shots"].to_numpy()) - recent(df["away_shots"].to_numpy())

    df["goal_diff_x_elapsed"] = df["goal_diff"] * df["elapsed_frac"]
    df["goal_diff_per_time_left"] = df["goal_diff"] / np.sqrt(df["time_left"] + 1)
    df["is_level"] = (df["goal_diff"] == 0).astype(int)
    df["level_per_time_left"] = df["is_level"] / np.sqrt(df["time_left"] + 1)
    df["abs_goal_diff_per_time_left"] = df["goal_diff"].abs() / np.sqrt(df["time_left"] + 1)
    return df.drop(columns=["home_passes", "away_passes"])


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def assign_split(date: pd.Series) -> pd.Series:
    return pd.Series(
        np.where(date < TRAIN_END, "train", np.where(date < VALID_END, "valid", "test")),
        index=date.index,
    )


def build() -> pd.DataFrame:
    matches = pd.read_parquet(RAW_DIR / "matches.parquet")
    matches["match_date"] = pd.to_datetime(matches["match_date"])
    matches = add_elo(matches)
    matches["split"] = assign_split(matches["match_date"])
    matches["result"] = np.select(
        [matches.home_score > matches.away_score, matches.home_score == matches.away_score],
        [LABELS["H"], LABELS["D"]], LABELS["A"],
    )

    frames = []
    for m in tqdm(matches.itertuples(index=False), total=len(matches), desc="matches"):
        ev = pd.read_parquet(EVENTS_DIR / f"{m.match_id}.parquet")
        snap = match_snapshots(ev, m.home_team, m.away_team)
        snap["elo_diff"] = m.elo_diff
        snap["match_id"] = m.match_id
        snap["competition"] = m.competition
        snap["match_date"] = m.match_date
        snap["split"] = m.split
        snap["result"] = m.result
        frames.append(snap)

    df = pd.concat(frames, ignore_index=True)
    keys = ["match_id", "competition", "match_date", "split", "result"]
    return df[keys + FEATURE_COLUMNS]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = build()
    out = OUT_DIR / "snapshots.parquet"
    df.to_parquet(out, index=False)

    per_split = df.groupby("split")["match_id"].nunique()
    log.info("saved %d snapshots from %d matches to %s", len(df), df["match_id"].nunique(), out)
    log.info("matches per split: %s", per_split.to_dict())


if __name__ == "__main__":
    main()
