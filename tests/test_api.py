"""API tests.

Most tests use a small synthetic model written to a temp file, so they run
anywhere (including CI later) without the 300 MB dataset. The behaviour tests
at the bottom use the real exported model and are skipped if it is missing.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.features.state import state_to_features

ROOT = Path(__file__).resolve().parents[1]
REAL_MODEL = ROOT / "models" / "logreg_params.json"

MINIMAL = {"minute": 30, "home_goals": 0, "away_goals": 0}
FULL_STATE = {
    "minute": 70, "home_goals": 1, "away_goals": 1, "home_reds": 0, "away_reds": 0,
    "home_shots": 11, "away_shots": 8, "home_shots_on_target": 4, "away_shots_on_target": 3,
    "home_xg": 1.35, "away_xg": 0.9, "home_passes": 380, "away_passes": 290,
    "home_xg_last10": 0.25, "away_xg_last10": 0.05, "home_shots_last10": 2, "away_shots_last10": 1,
    "home_passes_last10": 60, "away_passes_last10": 35, "elo_diff": 45.0,
}


def synthetic_params() -> dict:
    zero_state = {k: 0 for k in FULL_STATE}
    cols = list(state_to_features(zero_state))
    rng = np.random.default_rng(0)
    return {
        "model": "logistic_regression", "version": "test-model", "trained_with_sklearn": "n/a",
        "outcomes": ["home", "draw", "away"], "feature_columns": cols,
        "scaler_mean": [0.0] * len(cols), "scaler_scale": [10.0] * len(cols),
        "coef": rng.normal(0, 0.05, (3, len(cols))).tolist(), "intercept": [0.3, 0.0, -0.1],
    }


def make_client(monkeypatch, path: Path) -> TestClient:
    monkeypatch.setenv("MODEL_PATH", str(path))
    from src.api.main import app
    return TestClient(app)


@pytest.fixture
def client(tmp_path, monkeypatch):
    p = tmp_path / "params.json"
    p.write_text(json.dumps(synthetic_params()))
    with make_client(monkeypatch, p) as c:  # "with" runs the startup that loads the model
        yield c


# --------------------------------------------------------------------------
# endpoints
# --------------------------------------------------------------------------

def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_version": "test-model"}


def test_model_info(client):
    body = client.get("/model").json()
    assert body["version"] == "test-model"
    assert "goal_diff" in body["feature_columns"]


def test_predict_probabilities_and_odds(client):
    r = client.post("/predict", json=FULL_STATE)
    assert r.status_code == 200
    body = r.json()
    p, o = body["probabilities"], body["fair_odds"]
    assert sum(p.values()) == pytest.approx(1, abs=2e-4)
    for k in ("home", "draw", "away"):
        assert 0 < p[k] < 1
        assert o[k] == pytest.approx(1 / p[k], abs=0.01)   # odds are rounded to 2 decimals
    assert body["minute"] == 70 and body["model_version"] == "test-model"
    assert "x-process-time-ms" in r.headers


def test_optional_fields_default_to_zero(client):
    assert client.post("/predict", json=MINIMAL).status_code == 200


def test_batch(client):
    states = [dict(FULL_STATE, minute=m) for m in (10, 50, 89)]
    r = client.post("/predict/batch", json={"states": states})
    assert r.status_code == 200
    assert [p["minute"] for p in r.json()["predictions"]] == [10, 50, 89]


@pytest.mark.parametrize("change, reason", [
    ({"home_goals": -1}, "negative goals"),
    ({"minute": 131}, "minute out of range"),
    ({"home_shots": 2, "home_shots_on_target": 3}, "more shots on target than shots"),
    ({"away_xg": 0.1, "away_xg_last10": 0.5}, "last-10 xG above match xG"),
    ({"home_goal": 1}, "unknown field (typo)"),
])
def test_invalid_states_rejected(client, change, reason):
    r = client.post("/predict", json={**FULL_STATE, **change})
    assert r.status_code == 422, reason


def test_batch_limits(client):
    assert client.post("/predict/batch", json={"states": []}).status_code == 422
    assert client.post("/predict/batch", json={"states": [MINIMAL] * 1001}).status_code == 422


def test_missing_model_reports_unhealthy(tmp_path, monkeypatch):
    with make_client(monkeypatch, tmp_path / "nope.json") as c:
        assert c.get("/health").status_code == 503
        assert c.post("/predict", json=MINIMAL).status_code == 503


# --------------------------------------------------------------------------
# feature derivation
# --------------------------------------------------------------------------

def test_state_features_edge_cases():
    f = state_to_features({**{k: 0 for k in FULL_STATE}, "minute": 93})
    assert f["time_left"] == 0 and f["elapsed_frac"] == 1.0 and f["is_second_half"] == 1
    assert f["pass_share"] == 0.5 and f["pass_share_recent"] == 0.5   # no passes yet


# --------------------------------------------------------------------------
# behaviour of the real model (skipped without models/logreg_params.json)
# --------------------------------------------------------------------------

@pytest.fixture
def real(monkeypatch):
    if not REAL_MODEL.exists():
        pytest.skip("run src/models/export_logreg.py first")
    with make_client(monkeypatch, REAL_MODEL) as c:
        yield c


def probs(client, **state):
    return client.post("/predict", json={**MINIMAL, **state}).json()["probabilities"]


def test_late_two_goal_lead_is_near_certain(real):
    assert probs(real, minute=85, home_goals=2, away_goals=0)["home"] > 0.95


def test_stronger_home_team_favoured_at_kickoff(real):
    p = probs(real, minute=0, elo_diff=150)
    assert p["home"] > p["away"]


def test_red_card_hurts(real):
    base = probs(real, minute=40, home_goals=1, away_goals=0)
    red = probs(real, minute=40, home_goals=1, away_goals=0, home_reds=1)
    assert red["home"] < base["home"]


def test_draw_becomes_likely_when_level_late(real):
    # Level games at minute 88 end as draws about 85% of the time. Before the
    # level-game features the model said about 65% here; this test caught it.
    assert probs(real, minute=88, home_goals=1, away_goals=1)["draw"] > 0.75
