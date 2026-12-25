"""Load the exported model parameters and predict with numpy only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from src.features.state import state_to_features

MAX_ODDS = 1000.0  # decimal odds are capped; a 0.0001% outcome is not offered at 1,000,000


class WinProbabilityModel:
    def __init__(self, params: dict):
        self.params = params
        self.version: str = params["version"]
        self.feature_columns: list[str] = params["feature_columns"]
        self._mean = np.asarray(params["scaler_mean"], dtype=float)
        self._scale = np.asarray(params["scaler_scale"], dtype=float)
        self._coef = np.asarray(params["coef"], dtype=float)
        self._intercept = np.asarray(params["intercept"], dtype=float)
        n = len(self.feature_columns)
        if self._mean.shape != (n,) or self._coef.shape != (3, n):
            raise ValueError("model parameters do not match the feature list")

    @classmethod
    def load(cls, path: str | Path) -> "WinProbabilityModel":
        return cls(json.loads(Path(path).read_text()))

    def features(self, states: Sequence[Mapping[str, float]]) -> np.ndarray:
        rows = [state_to_features(s) for s in states]
        return np.array([[r[c] for c in self.feature_columns] for r in rows], dtype=float)

    def predict_proba(self, states: Sequence[Mapping[str, float]]) -> np.ndarray:
        z = (self.features(states) - self._mean) / self._scale
        scores = z @ self._coef.T + self._intercept
        scores -= scores.max(axis=1, keepdims=True)
        e = np.exp(scores)
        return e / e.sum(axis=1, keepdims=True)


def fair_odds(p: np.ndarray) -> np.ndarray:
    return np.minimum(1.0 / np.maximum(p, 1e-12), MAX_ODDS)
