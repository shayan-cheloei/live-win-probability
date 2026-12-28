"""Bookmaker odds (football-data.co.uk) joined to the StatsBomb matches.

Files: data/raw/odds/{E0,SP1,I1,F1}.csv, the 2015/16 seasons of the four
leagues. Download them with:  python src/data/odds.py

Team names differ between the sources ("Man United" vs "Manchester United",
"Ajaccio GFCO" vs "Gazélec Ajaccio"). Instead of a hand-written table, the
mapping is learned: matches with the same date (+-1 day) and the same final
score are paired, names are compared, and each StatsBomb team takes the odds
name it was paired with most often. The mapping must come out one-to-one, and
the final join is checked against dates and scores (tests/test_odds.py).
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ODDS_DIR = ROOT / "data" / "raw" / "odds"
URL = "https://www.football-data.co.uk/mmz4281/1516/{code}.csv"

# football-data league code -> StatsBomb competition name
LEAGUES = {
    "E0": "England - Premier League",
    "SP1": "Spain - La Liga",
    "I1": "Italy - Serie A",
    "F1": "France - Ligue 1",
}

# Three prices per match, as (home, draw, away) column names
BOOKS = {
    "b365_open": ("B365H", "B365D", "B365A"),     # Bet365, collected days before kick-off
    "pinnacle_open": ("PSH", "PSD", "PSA"),       # Pinnacle, same time
    "pinnacle_close": ("PSCH", "PSCD", "PSCA"),   # Pinnacle at kick-off: the sharpest public price
}


def download() -> None:
    import urllib.request

    ODDS_DIR.mkdir(parents=True, exist_ok=True)
    for code in LEAGUES:
        out = ODDS_DIR / f"{code}.csv"
        urllib.request.urlretrieve(URL.format(code=code), out)
        print(f"downloaded {out}")


def load_odds() -> pd.DataFrame:
    frames = []
    for code, comp in LEAGUES.items():
        d = pd.read_csv(ODDS_DIR / f"{code}.csv", encoding="latin-1").dropna(subset=["HomeTeam"])
        d["competition"] = comp
        # the files mix 08/08/2015 and 21/08/15
        d["date"] = pd.to_datetime(d["Date"], dayfirst=True, format="mixed")
        frames.append(d)
    keep = ["competition", "date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"] + [c for cols in BOOKS.values() for c in cols]
    return pd.concat(frames, ignore_index=True)[keep]


# --------------------------------------------------------------------------
# team-name mapping
# --------------------------------------------------------------------------

def _norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(fc|afc|ac|as|ss|sc|cf|ud|rc|rcd|ogc|sd|ca|club|de|calcio|olympique|stade|en|gfco|united|utd)\b", " ", s)
    return re.sub(r"[^a-z]", "", s)


def _similarity(a: str, b: str) -> float:
    na, nb = _norm(a), _norm(b)
    if na and nb and (na in nb or nb in na):
        return 1.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


def learn_team_mapping(matches: pd.DataFrame, odds: pd.DataFrame) -> dict[tuple[str, str], str]:
    """{(competition, StatsBomb team): odds team}, learned from paired matches."""
    votes: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for comp, m_comp in matches.groupby("competition"):
        o_comp = odds[odds["competition"] == comp]
        for m in m_comp.itertuples(index=False):
            cand = o_comp[((o_comp["date"] - m.match_date).abs() <= pd.Timedelta(days=1))
                          & (o_comp["FTHG"] == m.home_score) & (o_comp["FTAG"] == m.away_score)]
            if cand.empty:
                continue
            score = [_similarity(m.home_team, o.HomeTeam) + _similarity(m.away_team, o.AwayTeam)
                     for o in cand.itertuples(index=False)]
            best = cand.iloc[int(np.argmax(score))]
            votes[(comp, m.home_team)][best.HomeTeam] += 1
            votes[(comp, m.away_team)][best.AwayTeam] += 1

    mapping = {key: c.most_common(1)[0][0] for key, c in votes.items()}
    for comp in matches["competition"].unique():
        targets = [v for (c, _), v in mapping.items() if c == comp]
        dupes = [t for t, n in Counter(targets).items() if n > 1]
        if dupes:
            raise ValueError(f"{comp}: odds names claimed by two teams: {dupes}")
    return mapping


# --------------------------------------------------------------------------
# join and margin removal
# --------------------------------------------------------------------------

def fair_probs(odds: np.ndarray) -> np.ndarray:
    """Decimal odds (n, 3) -> probabilities with the bookmaker margin removed
    (proportional method: scale the implied probabilities to sum to 1)."""
    implied = 1.0 / odds
    return implied / implied.sum(axis=1, keepdims=True)


def overround(odds: np.ndarray) -> np.ndarray:
    """The bookmaker margin: implied probabilities sum to 1 + overround."""
    return (1.0 / odds).sum(axis=1) - 1.0


def join_odds(matches: pd.DataFrame) -> pd.DataFrame:
    """StatsBomb matches + fair probabilities from each book. One row per match."""
    matches = matches.copy()
    matches["match_date"] = pd.to_datetime(matches["match_date"])
    odds = load_odds()
    mapping = learn_team_mapping(matches, odds)

    matches["odds_home"] = [mapping.get((c, t)) for c, t in zip(matches["competition"], matches["home_team"])]
    matches["odds_away"] = [mapping.get((c, t)) for c, t in zip(matches["competition"], matches["away_team"])]
    # each home/away pairing happens exactly once in a double round-robin season
    j = matches.merge(odds, left_on=["competition", "odds_home", "odds_away"],
                      right_on=["competition", "HomeTeam", "AwayTeam"], how="left", validate="one_to_one")

    for book, cols in BOOKS.items():
        prices = j[list(cols)].to_numpy(dtype=float)
        ok = np.isfinite(prices).all(axis=1)
        probs = np.full_like(prices, np.nan)
        probs[ok] = fair_probs(prices[ok])
        for k, side in enumerate(("home", "draw", "away")):
            j[f"{book}_{side}"] = probs[:, k]
        j[f"{book}_overround"] = np.where(ok, (1 / np.where(ok[:, None], prices, 1)).sum(axis=1) - 1, np.nan)
    return j


if __name__ == "__main__":
    download()
