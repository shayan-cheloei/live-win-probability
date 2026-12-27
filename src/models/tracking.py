"""MLflow experiment tracking and model registration for training runs.

Tracking is switched on by setting MLFLOW_TRACKING_URI (for example
http://localhost:5000). Without it, training runs exactly as before, so tests
and quick local runs don't need an MLflow server.

Each training run logs:
  params     model settings, data split sizes, a fingerprint of the training data
  metrics    every model's validation and test scores, plus log loss by match phase
  artifacts  figures, the metrics report, and the exported serving model (JSON)
  model      the scikit-learn pipeline, registered as a new version of
             "win-prob-logreg" and tagged with its validation and test log loss
"""

from __future__ import annotations

import hashlib
import logging
import os
import subprocess
from pathlib import Path

log = logging.getLogger("tracking")

EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "live-win-probability")
REGISTERED_MODEL = "win-prob-logreg"
SERVING_ARTIFACT = "serving/logreg_params.json"


def enabled() -> bool:
    return bool(os.getenv("MLFLOW_TRACKING_URI"))


def file_fingerprint(path: Path) -> str:
    """Short SHA-256 of a file: shows exactly which data a model was trained on."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, timeout=5)
        if sha.returncode != 0:
            return "unknown"
        return sha.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


def _flat_metrics(results: dict) -> dict[str, float]:
    out = {}
    for split in ("valid", "test"):
        for model, r in results[split].items():
            for name, value in r["overall"].items():
                out[f"{split}_{model}_{name}"] = float(value)
            for phase, scores in r["by_phase"].items():
                key = phase.replace("+", "plus").replace("-", "_")
                out[f"{split}_{model}_log_loss_{key}"] = float(scores["log_loss"])
    return out


def log_training_run(*, results: dict, params_file: Path, logreg_pipe, X_example,
                     data_file: Path, row_counts: dict, figures_dir: Path, reports_dir: Path) -> dict | None:
    """Log one training run and register the logistic regression. Returns
    {"run_id", "version"} or None when tracking is off."""
    if not enabled():
        log.info("MLFLOW_TRACKING_URI not set, skipping experiment tracking")
        return None

    import json

    import mlflow
    from mlflow import MlflowClient

    serving = json.loads(Path(params_file).read_text())
    settings = results["settings"]
    mlflow.set_experiment(EXPERIMENT)

    with mlflow.start_run(run_name=serving["version"]) as run:
        mlflow.set_tags({"git_commit": git_commit(), "serving_version": serving["version"]})
        mlflow.log_params({
            "logreg_C": settings["logreg"]["C_best"],
            "xgb_best_iteration": settings["xgboost"]["best_iteration"],
            "xgb_max_depth": settings["xgboost"]["max_depth"],
            "xgb_learning_rate": settings["xgboost"]["learning_rate"],
            "xgb_min_child_weight": settings["xgboost"]["min_child_weight"],
            "n_features": len(serving["feature_columns"]),
            "data_sha256": file_fingerprint(data_file),
            **{f"rows_{k}": v for k, v in row_counts.items()},
        })
        mlflow.log_metrics(_flat_metrics(results))

        mlflow.log_artifacts(str(figures_dir), "figures")
        for name in ("metrics.md", "metrics.json"):
            mlflow.log_artifact(str(reports_dir / name), "reports")
        mlflow.log_artifact(str(params_file), "serving")

        info = mlflow.sklearn.log_model(
            logreg_pipe, name="model", input_example=X_example,
            registered_model_name=REGISTERED_MODEL,
        )
        version = str(info.registered_model_version)

    # Tags on the registry version, so the promote step can compare versions
    # without opening every run.
    client = MlflowClient()
    valid_ll = results["valid"]["logreg"]["overall"]["log_loss"]
    test_ll = results["test"]["logreg"]["overall"]["log_loss"]
    for key, value in {"valid_log_loss": f"{valid_ll:.6f}", "test_log_loss": f"{test_ll:.6f}",
                       "serving_version": serving["version"], "run_id": run.info.run_id}.items():
        client.set_model_version_tag(REGISTERED_MODEL, version, key, value)

    log.info("logged run %s, registered %s version %s (valid log loss %.4f)",
             run.info.run_id, REGISTERED_MODEL, version, valid_ll)
    return {"run_id": run.info.run_id, "version": version}
