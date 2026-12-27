"""Load the exported model parameters and predict with numpy only.

MODEL_PATH can be
  a local file          models/logreg_params.json (the file baked into the image)
  an S3 object          s3://bucket/models/logreg/<version>/logreg_params.json
  an S3 pointer         s3://bucket/models/logreg/champion.json
The pointer is written by src/models/promote.py. It names the model file to
load and which MLflow registry version it came from, so the API can follow
"whatever is champion" without MLflow itself being reachable.
"""

from __future__ import annotations

import json
import os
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
    def load(cls, uri: str | Path) -> "WinProbabilityModel":
        doc = read_json(str(uri))
        if "params_uri" in doc:                  # a champion pointer: follow it once
            params = read_json(doc["params_uri"])
            params["registry"] = {k: doc[k] for k in
                                  ("registered_model", "registry_version", "run_id", "promoted_at", "params_uri")
                                  if k in doc}
            return cls(params)
        return cls(doc)

    def features(self, states: Sequence[Mapping[str, float]]) -> np.ndarray:
        rows = [state_to_features(s) for s in states]
        return np.array([[r[c] for c in self.feature_columns] for r in rows], dtype=float)

    def predict_proba(self, states: Sequence[Mapping[str, float]]) -> np.ndarray:
        z = (self.features(states) - self._mean) / self._scale
        scores = z @ self._coef.T + self._intercept
        scores -= scores.max(axis=1, keepdims=True)
        e = np.exp(scores)
        return e / e.sum(axis=1, keepdims=True)


def s3_client():
    import boto3   # imported here so local runs and tests without S3 don't need it

    region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "eu-central-1"
    return boto3.client("s3", region_name=region)


def split_s3(uri: str) -> tuple[str, str]:
    bucket, _, key = uri.removeprefix("s3://").partition("/")
    if not bucket or not key:
        raise ValueError(f"not an s3://bucket/key URI: {uri}")
    return bucket, key


def read_json(uri: str) -> dict:
    if uri.startswith("s3://"):
        bucket, key = split_s3(uri)
        body = s3_client().get_object(Bucket=bucket, Key=key)["Body"].read()
        return json.loads(body)
    return json.loads(Path(uri).read_text())


def fair_odds(p: np.ndarray) -> np.ndarray:
    return np.minimum(1.0 / np.maximum(p, 1e-12), MAX_ODDS)
