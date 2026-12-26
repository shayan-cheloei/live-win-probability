"""Live match-state tracker: raw events in, one match state per minute out.

This is the streaming version of the feature pipeline. It holds the running
counters for one match (goals, shots, xG, cards, passes, plus a rolling
10-minute window) and, as soon as the event stream moves past a minute
boundary, emits the state for that minute: exactly what the API's /predict
endpoint expects.

It uses the same rules as training (src/features/build_features.py):
  - the state for minute m contains only events with clock < m:00
  - first-half stoppage time is pinned to just before 45:00
  - the match runs to max(90, the minute after the last event)
tests/test_stream_tracker.py replays whole matches through it and checks every
emitted state against the training snapshots.

Pure Python with no Kafka dependency, so it is easy to test.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass, field

log = logging.getLogger("tracker")

HALF = 45 * 60
FULL = 90
WINDOW = 10
ON_TARGET = {"Goal", "Saved", "Saved To Post"}
RED_CARDS = {"Red Card", "Second Yellow"}

COUNTERS = ("goals", "reds", "shots", "shots_on_target", "xg", "passes")
WINDOWED = ("xg", "shots", "passes")


def event_clock(period: int, minute: int, second: int) -> float:
    secs = minute * 60 + second
    return float(min(secs, HALF - 0.5) if period == 1 else secs)


@dataclass
class MatchTracker:
    match_id: int
    home_team: str
    away_team: str
    elo_diff: float = 0.0
    next_minute: int = 0               # next minute whose state has not been emitted
    last_clock: float = 0.0
    finished: bool = False
    totals: dict = field(default_factory=dict)
    recent: deque = field(default_factory=deque)   # (clock, side, kind, value)

    def __post_init__(self):
        self.totals = {f"{s}_{c}": 0 for s in ("home", "away") for c in COUNTERS}

    # ------------------------------------------------------------------
    def _side(self, team: str | None) -> str | None:
        if team == self.home_team:
            return "home"
        if team == self.away_team:
            return "away"
        return None

    def _state(self, minute: int) -> dict:
        """State at the start of `minute`, from the counters as they are now."""
        cutoff = 60 * (minute - WINDOW)
        while self.recent and self.recent[0][0] < cutoff:
            self.recent.popleft()
        window = {f"{s}_{k}_last10": 0 for s in ("home", "away") for k in WINDOWED}
        for _, side, kind, value in self.recent:
            window[f"{side}_{kind}_last10"] += value
        return {"minute": minute, **self.totals, **window, "elo_diff": self.elo_diff}

    def _emit_until(self, clock: float) -> list[dict]:
        """Emit every not-yet-emitted minute m with m:00 <= clock: those
        minutes can no longer receive events, because events arrive in order."""
        out = []
        while 60 * self.next_minute <= clock:
            out.append(self._state(self.next_minute))
            self.next_minute += 1
        return out

    # ------------------------------------------------------------------
    def add_event(self, ev: dict) -> list[dict]:
        """Add one event; return the states of any minutes it closed."""
        if self.finished:
            raise RuntimeError(f"match {self.match_id} already finished")
        if ev["period"] >= 5:          # penalty shootout, not part of the match
            return []
        clock = event_clock(ev["period"], ev["minute"], ev["second"])
        if clock < self.last_clock:
            log.warning("match %s: out-of-order event at %.0fs (last %.0fs)", self.match_id, clock, self.last_clock)
        self.last_clock = max(self.last_clock, clock)

        closed = self._emit_until(clock)

        side = self._side(ev.get("team"))
        if side is None:
            return closed
        etype, outcome = ev.get("type"), ev.get("shot_outcome")
        t = self.totals

        if etype == "Shot":
            xg = float(ev.get("xg") or 0.0)
            t[f"{side}_shots"] += 1
            t[f"{side}_xg"] += xg
            if outcome in ON_TARGET:
                t[f"{side}_shots_on_target"] += 1
            if outcome == "Goal":
                t[f"{side}_goals"] += 1
            self.recent.append((clock, side, "shots", 1))
            self.recent.append((clock, side, "xg", xg))
        elif etype == "Own Goal For":
            t[f"{side}_goals"] += 1
        elif etype == "Pass":
            t[f"{side}_passes"] += 1
            self.recent.append((clock, side, "passes", 1))

        if ev.get("card") in RED_CARDS:
            t[f"{side}_reds"] += 1
        return closed

    def finish(self) -> list[dict]:
        """Full time: emit the remaining minutes, up to the last snapshot."""
        last = max(FULL, int(math.floor(self.last_clock / 60)) + 1)
        out = []
        while self.next_minute <= last:
            out.append(self._state(self.next_minute))
            self.next_minute += 1
        self.finished = True
        return out
