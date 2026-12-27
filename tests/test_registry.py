"""Model registry and promotion, end to end, with no servers.

MLflow runs on a SQLite file in a temp folder, and S3 is moto's in-process
fake. The test registers real training runs, promotes them through the gate,
and checks the API loads the champion through the S3 pointer.
"""

import json
from pathlib import Path

import pytest

mlflow = pytest.importorskip("mlflow")
moto = pytest.importorskip("moto")

ROOT = Path(__file__).resolve().parents[1]
NEEDED = [ROOT / "models" / "logreg.joblib", ROOT / "models" / "logreg_params.json",
          ROOT / "reports" / "metrics.json", ROOT / "data" / "processed" / "snapshots.parquet"]
pytestmark = pytest.mark.skipif(not all(p.exists() for p in NEEDED),
                                reason="run the data, feature and training steps first")
BUCKET = "test-bucket"


@pytest.fixture
def registry(tmp_path, monkeypatch):
    """Fresh MLflow tracking store and fake S3 bucket for each test."""
    for var in ("AWS_ENDPOINT_URL", "AWS_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "eu-central-1")
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")

    from src.models.tracking import EXPERIMENT
    mlflow.create_experiment(EXPERIMENT, artifact_location=(tmp_path / "artifacts").as_uri())

    with moto.mock_aws():
        import boto3
        boto3.client("s3", region_name="eu-central-1").create_bucket(
            Bucket=BUCKET, CreateBucketConfiguration={"LocationConstraint": "eu-central-1"})
        yield
    mlflow.set_tracking_uri(None)


def register_run() -> str:
    import joblib
    import pandas as pd

    from src.models.tracking import log_training_run
    results = json.loads((ROOT / "reports" / "metrics.json").read_text())
    X = pd.read_parquet(ROOT / "data" / "processed" / "snapshots.parquet").head(5)
    from src.features.build_features import FEATURE_COLUMNS
    out = log_training_run(
        results=results, params_file=ROOT / "models" / "logreg_params.json",
        logreg_pipe=joblib.load(ROOT / "models" / "logreg.joblib"), X_example=X[FEATURE_COLUMNS].astype(float),
        data_file=ROOT / "data" / "processed" / "snapshots.parquet",
        row_counts={"train": 1, "valid": 1, "test": 1},
        figures_dir=ROOT / "reports" / "figures", reports_dir=ROOT / "reports",
    )
    return out["version"]


def set_valid_loss(version: str, value: float) -> None:
    from mlflow import MlflowClient

    from src.models.tracking import REGISTERED_MODEL
    MlflowClient().set_model_version_tag(REGISTERED_MODEL, version, "valid_log_loss", f"{value:.6f}")


def test_register_promote_and_serve(registry):
    from src.api.model import WinProbabilityModel
    from src.models.promote import POINTER_KEY, PromotionRefused, promote

    v1 = register_run()
    assert v1 == "1"
    pointer = promote(bucket=BUCKET)                       # first champion: no gate to pass
    assert pointer["registry_version"] == "1"

    model = WinProbabilityModel.load(f"s3://{BUCKET}/{POINTER_KEY}")
    assert model.params["registry"]["registry_version"] == "1"
    assert model.predict_proba([{**{k: 0 for k in BLANK}, "minute": 85, "home_goals": 2, "away_goals": 0}])[0][0] > 0.9

    v2 = register_run()
    set_valid_loss(v2, 0.80)                              # pretend v2 is clearly worse
    with pytest.raises(PromotionRefused, match="worse"):
        promote(v2, bucket=BUCKET)
    assert WinProbabilityModel.load(f"s3://{BUCKET}/{POINTER_KEY}").params["registry"]["registry_version"] == "1"

    promote(v2, force=True, bucket=BUCKET)                # deliberate override
    assert WinProbabilityModel.load(f"s3://{BUCKET}/{POINTER_KEY}").params["registry"]["registry_version"] == "2"

    from mlflow import MlflowClient

    from src.models.tracking import REGISTERED_MODEL
    assert str(MlflowClient().get_model_version_by_alias(REGISTERED_MODEL, "champion").version) == "2"


def test_api_serves_champion_from_s3(registry, monkeypatch):
    from fastapi.testclient import TestClient

    from src.models.promote import POINTER_KEY, promote
    register_run()
    promote(bucket=BUCKET)

    monkeypatch.setenv("MODEL_PATH", f"s3://{BUCKET}/{POINTER_KEY}")
    from src.api.main import app
    with TestClient(app) as client:
        info = client.get("/model").json()
        assert info["registry"]["registry_version"] == "1"
        assert client.post("/predict", json={"minute": 10, "home_goals": 0, "away_goals": 0}).status_code == 200


def test_smoke_test_rejects_a_nonsense_model():
    import numpy as np

    from src.api.model import WinProbabilityModel
    from src.features.state import state_to_features
    from src.models.promote import PromotionRefused, smoke_test

    cols = list(state_to_features({**{k: 0 for k in BLANK}, "minute": 0, "home_goals": 0, "away_goals": 0}))
    flat = WinProbabilityModel({"version": "flat", "feature_columns": cols, "scaler_mean": [0] * len(cols),
                                "scaler_scale": [1] * len(cols), "coef": np.zeros((3, len(cols))).tolist(),
                                "intercept": [0, 0, 0]})          # always 33/33/33
    with pytest.raises(PromotionRefused, match="smoke test"):
        smoke_test(flat)


BLANK = ["home_reds", "away_reds", "home_shots", "away_shots", "home_shots_on_target", "away_shots_on_target",
         "home_xg", "away_xg", "home_passes", "away_passes", "home_xg_last10", "away_xg_last10",
         "home_shots_last10", "away_shots_last10", "home_passes_last10", "away_passes_last10", "elo_diff"]
