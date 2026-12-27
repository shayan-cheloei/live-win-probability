"""Promote a registered model version to champion and publish it for serving.

Steps, in this order, stopping at the first failure:
  1. Gate: the candidate's validation log loss must not be worse than the
     current champion's (by more than TOLERANCE), unless --force.
  2. Smoke test: load the candidate's serving file with the API's own loader
     and check it gives sensible forecasts.
  3. Publish: copy the serving file to S3 and rewrite the champion pointer
     s3://<bucket>/models/logreg/champion.json, which the API reads at startup.
  4. Only then move the MLflow alias "champion" to the candidate.

So the alias never points at a model the API cannot load, and a worse model
is never published by accident. The decision uses the validation set; the
test set stays a report-only number.

Usage:
  python -m src.models.promote                  # promote the newest version
  python -m src.models.promote --version 3
  python -m src.models.promote --version 2 --force   # roll back on purpose
  python -m src.models.promote --show           # list versions, mark the champion

Environment:
  MLFLOW_TRACKING_URI  e.g. http://localhost:5000
  MODEL_BUCKET         S3 bucket; if unset, read from "terraform output bucket"
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.api.model import WinProbabilityModel, s3_client  # noqa: E402
from src.models.tracking import REGISTERED_MODEL, SERVING_ARTIFACT  # noqa: E402

ALIAS = "champion"
TOLERANCE = 0.001        # allowed validation log-loss increase (noise between near-identical runs)
POINTER_KEY = "models/logreg/champion.json"


class PromotionRefused(Exception):
    pass


def bucket_name() -> str:
    if os.getenv("MODEL_BUCKET"):
        return os.environ["MODEL_BUCKET"]
    out = subprocess.run(["terraform", f"-chdir={ROOT / 'infra' / 'terraform'}", "output", "-raw", "bucket"],
                         capture_output=True, text=True)
    if out.returncode != 0 or not out.stdout.strip():
        raise SystemExit("set MODEL_BUCKET or run terraform apply first")
    return out.stdout.strip()


def tag_float(mv, key: str) -> float:
    try:
        return float(mv.tags[key])
    except (KeyError, ValueError):
        raise PromotionRefused(f"version {mv.version} has no '{key}' tag (was it registered by train_baselines.py?)")


def smoke_test(model: WinProbabilityModel) -> None:
    """Forecasts any sane model gets right; catches a broken or swapped file."""
    blank = {k: 0 for k in ("home_reds", "away_reds", "home_shots", "away_shots", "home_shots_on_target",
                            "away_shots_on_target", "home_xg", "away_xg", "home_passes", "away_passes",
                            "home_xg_last10", "away_xg_last10", "home_shots_last10", "away_shots_last10",
                            "home_passes_last10", "away_passes_last10", "elo_diff")}
    lead = model.predict_proba([{**blank, "minute": 85, "home_goals": 2, "away_goals": 0}])[0]
    level = model.predict_proba([{**blank, "minute": 88, "home_goals": 1, "away_goals": 1}])[0]
    if not (lead[0] > 0.9 and level[1] > 0.6):
        raise PromotionRefused(f"smoke test failed: 2-0 at 85' home={lead[0]:.2f}, 1-1 at 88' draw={level[1]:.2f}")


def promote(version: str | None = None, *, force: bool = False, bucket: str | None = None) -> dict:
    import mlflow
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    client = MlflowClient()
    versions = client.search_model_versions(f"name='{REGISTERED_MODEL}'")
    if not versions:
        raise PromotionRefused(f"no versions of {REGISTERED_MODEL} registered yet: train with MLFLOW_TRACKING_URI set")
    if version is None:
        version = str(max(int(v.version) for v in versions))
    candidate = client.get_model_version(REGISTERED_MODEL, version)
    cand_valid = tag_float(candidate, "valid_log_loss")

    try:
        champion = client.get_model_version_by_alias(REGISTERED_MODEL, ALIAS)
    except MlflowException:
        champion = None

    # 1. gate
    if champion is not None and str(champion.version) == str(candidate.version):
        print(f"version {version} is already the champion; republishing it")
    elif champion is not None:
        champ_valid = tag_float(champion, "valid_log_loss")
        verdict = f"candidate v{version} valid log loss {cand_valid:.4f} vs champion v{champion.version} {champ_valid:.4f}"
        if cand_valid > champ_valid + TOLERANCE and not force:
            raise PromotionRefused(f"{verdict}: worse, not promoting (use --force to override)")
        print(verdict + (" (forced)" if cand_valid > champ_valid + TOLERANCE else ": ok"))

    # 2. smoke test with the API's loader
    with tempfile.TemporaryDirectory() as tmp:
        local = mlflow.artifacts.download_artifacts(
            run_id=candidate.run_id, artifact_path=SERVING_ARTIFACT, dst_path=tmp)
        model = WinProbabilityModel.load(local)
        smoke_test(model)
        body = Path(local).read_bytes()

    # 3. publish to S3 (model file first, then the pointer)
    bucket = bucket or bucket_name()
    params_key = f"models/logreg/{model.version}/logreg_params.json"
    pointer = {
        "registered_model": REGISTERED_MODEL,
        "registry_version": str(version),
        "run_id": candidate.run_id,
        "params_uri": f"s3://{bucket}/{params_key}",
        "valid_log_loss": f"{cand_valid:.6f}",
        "test_log_loss": candidate.tags.get("test_log_loss", ""),
        "promoted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    s3 = s3_client()
    s3.put_object(Bucket=bucket, Key=params_key, Body=body, ContentType="application/json")
    s3.put_object(Bucket=bucket, Key=POINTER_KEY, Body=json.dumps(pointer, indent=2).encode(),
                  ContentType="application/json")

    # 4. move the alias last
    client.set_registered_model_alias(REGISTERED_MODEL, ALIAS, str(version))
    print(f"promoted {REGISTERED_MODEL} v{version} ({model.version}) -> s3://{bucket}/{POINTER_KEY}")
    return pointer


def show() -> None:
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    client = MlflowClient()
    rows = sorted(client.search_model_versions(f"name='{REGISTERED_MODEL}'"), key=lambda v: int(v.version))
    if not rows:
        print("no versions registered yet")
    try:   # search results don't include aliases, so look the champion up directly
        champion = str(client.get_model_version_by_alias(REGISTERED_MODEL, ALIAS).version)
    except MlflowException:
        champion = None
    for v in rows:
        mark = "  <- champion" if str(v.version) == champion else ""
        print(f"v{v.version:<4} valid {v.tags.get('valid_log_loss', '?'):<10} test {v.tags.get('test_log_loss', '?'):<10}"
              f" {v.tags.get('serving_version', '')}{mark}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", help="registry version to promote (default: newest)")
    p.add_argument("--force", action="store_true", help="promote even if worse than the champion")
    p.add_argument("--show", action="store_true", help="list versions and exit")
    p.add_argument("--bucket", help="S3 bucket (default: MODEL_BUCKET or terraform output)")
    args = p.parse_args()
    if not os.getenv("MLFLOW_TRACKING_URI"):
        raise SystemExit("set MLFLOW_TRACKING_URI, e.g. http://localhost:5000")
    if args.show:
        return show()
    try:
        promote(args.version, force=args.force, bucket=args.bucket)
    except PromotionRefused as exc:
        raise SystemExit(f"not promoted: {exc}")


if __name__ == "__main__":
    main()
