"""Scoring rules for home / draw / away probability forecasts.

All functions take
  y   : int array of outcomes, 0 = home win, 1 = draw, 2 = away win
  p   : float array of shape (n, 3), each row sums to 1
and return a single number where LOWER IS BETTER (except accuracy).
"""

from __future__ import annotations

import numpy as np


def _one_hot(y: np.ndarray) -> np.ndarray:
    out = np.zeros((len(y), 3))
    out[np.arange(len(y)), y] = 1.0
    return out


def log_loss(y: np.ndarray, p: np.ndarray, eps: float = 1e-15) -> float:
    """Average negative log of the probability given to what happened.
    Punishes confident wrong forecasts very hard."""
    p = np.clip(p, eps, 1.0)
    return float(-np.mean(np.log(p[np.arange(len(y)), y])))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    """Multiclass Brier score: mean over rows of the summed squared error
    across the 3 outcomes. 0 is perfect; always saying 1/3 each scores 0.667."""
    return float(np.mean(np.sum((p - _one_hot(y)) ** 2, axis=1)))


def rps(y: np.ndarray, p: np.ndarray) -> float:
    """Ranked probability score, the standard metric in football forecasting.

    The outcomes are ordered (home win > draw > away win), so predicting a draw
    when the home team wins is "less wrong" than predicting an away win. RPS
    compares cumulative probabilities, which rewards that.
    """
    cp = np.cumsum(p, axis=1)[:, :2]
    co = np.cumsum(_one_hot(y), axis=1)[:, :2]
    return float(np.mean(np.sum((cp - co) ** 2, axis=1) / 2))


def accuracy(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(p.argmax(axis=1) == y))


ALL = {"log_loss": log_loss, "brier": brier, "rps": rps, "accuracy": accuracy}


def score_all(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {name: fn(y, p) for name, fn in ALL.items()}


def reliability(y: np.ndarray, p: np.ndarray, outcome: int, bins: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For one outcome: mean forecast vs observed frequency in each bin.

    A calibrated model puts points on the diagonal: when it says 70%,
    the event happens about 70% of the time.
    """
    prob = p[:, outcome]
    hit = (y == outcome).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(prob, edges) - 1, 0, bins - 1)
    mean_pred, observed, count = [], [], []
    for b in range(bins):
        mask = idx == b
        if mask.any():
            mean_pred.append(prob[mask].mean())
            observed.append(hit[mask].mean())
            count.append(mask.sum())
    return np.array(mean_pred), np.array(observed), np.array(count)


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Average gap between forecast and observed frequency, weighted by how
    many forecasts fall in each bin, averaged over the 3 outcomes."""
    errors = []
    for k in range(3):
        mp, ob, n = reliability(y, p, k, bins)
        errors.append(np.sum(n * np.abs(mp - ob)) / n.sum())
    return float(np.mean(errors))
