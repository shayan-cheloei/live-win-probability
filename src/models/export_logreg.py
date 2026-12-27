"""Export the trained logistic regression as plain numbers in a JSON file.

Why: a pickled scikit-learn model (models/logreg.joblib) only loads safely with
the exact scikit-learn version that saved it, and it drags scikit-learn, scipy
and pandas into the serving image. A logistic regression is just a scaler plus
a matrix multiply plus a softmax, so we store those numbers and serve with
numpy only. The Docker image ends up several hundred MB smaller.

The script checks that the exported model gives the same probabilities as the
scikit-learn model on every test-set snapshot before it writes anything.

Output: models/logreg_params.json

Usage:
  python src/models/export_logreg.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.features.build_features import FEATURE_COLUMNS  # noqa: E402

MODELS_DIR = ROOT / "models"
SNAPSHOTS = ROOT / "data" / "processed" / "snapshots.parquet"
METRICS = ROOT / "reports" / "metrics.json"
TOLERANCE = 1e-9


def predict_from_params(params: dict, X: np.ndarray) -> np.ndarray:
    """The whole model: standardise, linear scores, softmax."""
    z = (X - np.array(params["scaler_mean"])) / np.array(params["scaler_scale"])
    scores = z @ np.array(params["coef"]).T + np.array(params["intercept"])
    scores -= scores.max(axis=1, keepdims=True)  # numerical stability
    e = np.exp(scores)
    return e / e.sum(axis=1, keepdims=True)


def build_params(pipe, test_metrics: dict | None = None) -> dict:
    """scikit-learn pipeline (StandardScaler + LogisticRegression) -> plain numbers."""
    scaler, clf = pipe[0], pipe[-1]
    assert list(clf.classes_) == [0, 1, 2], clf.classes_
    params = {
        "model": "logistic_regression",
        "version": datetime.now(timezone.utc).strftime("logreg-%Y%m%d-%H%M%S"),
        "trained_with_sklearn": sklearn.__version__,
        "outcomes": ["home", "draw", "away"],
        "feature_columns": FEATURE_COLUMNS,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "coef": clf.coef_.tolist(),
        "intercept": clf.intercept_.tolist(),
    }
    if test_metrics is not None:
        params["test_metrics"] = test_metrics
    return params


def check_matches_sklearn(params: dict, pipe, X: pd.DataFrame) -> float:
    """Largest probability difference between the exported model and scikit-learn.
    Raises if it is above TOLERANCE, so a broken export is never written."""
    diff = float(np.abs(predict_from_params(params, X.to_numpy(dtype=float)) - pipe.predict_proba(X)).max())
    if diff > TOLERANCE:
        raise ValueError(f"exported model differs from scikit-learn by {diff:.2e}")
    return diff


def write_params(params: dict, out: Path = MODELS_DIR / "logreg_params.json") -> Path:
    out.write_text(json.dumps(params, indent=2))
    return out


def main() -> None:
    pipe = joblib.load(MODELS_DIR / "logreg.joblib")
    metrics = json.loads(METRICS.read_text())["test"]["logreg"]["overall"] if METRICS.exists() else None
    params = build_params(pipe, metrics)

    X = pd.read_parquet(SNAPSHOTS).query("split == 'test'")[FEATURE_COLUMNS]
    try:
        diff = check_matches_sklearn(params, pipe, X)
    except ValueError as exc:
        raise SystemExit(f"{exc}, not writing")

    out = write_params(params)
    print(f"max difference vs scikit-learn on {len(X)} test rows: {diff:.1e}")
    print(f"wrote {out} ({out.stat().st_size / 1024:.1f} KB), version {params['version']}")


if __name__ == "__main__":
    main()
