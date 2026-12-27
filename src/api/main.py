"""FastAPI service: live match state in, home/draw/away probabilities out.

Run locally:
  uvicorn src.api.main:app --reload
  then open http://127.0.0.1:8000/docs

Configuration (environment variables):
  MODEL_PATH   local file, s3:// model file, or s3:// champion pointer
               (default models/logreg_params.json)
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request

from src.api.model import WinProbabilityModel, fair_odds
from src.api.schemas import BatchPrediction, BatchRequest, MatchState, ModelInfo, Outcomes, Prediction

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "models" / "logreg_params.json"

log = logging.getLogger("api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once at startup, not on every request. If the file is
    # missing the service still starts, so /health can report the problem.
    uri = os.getenv("MODEL_PATH", str(DEFAULT_MODEL))
    try:
        app.state.model = WinProbabilityModel.load(uri)
        reg = app.state.model.params.get("registry")
        extra = f" (registry version {reg['registry_version']})" if reg else ""
        log.info("loaded model %s from %s%s", app.state.model.version, uri, extra)
    except Exception as exc:  # missing file, S3 access denied, bad JSON...
        app.state.model = None
        log.error("could not load model from %s: %s", uri, exc)
    yield


app = FastAPI(
    title="Live Win-Probability API",
    version="0.2.0",
    description="Home / draw / away probabilities and fair decimal odds for a football match in play.",
    lifespan=lifespan,
)


@app.middleware("http")
async def timing(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time-Ms"] = f"{ms:.2f}"
    return response


def get_model(request: Request) -> WinProbabilityModel:
    model = request.app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    return model


def to_predictions(model: WinProbabilityModel, states: list[MatchState]) -> list[Prediction]:
    raw = [s.model_dump() for s in states]
    probs = model.predict_proba(raw)
    odds = fair_odds(probs)
    return [
        Prediction(
            minute=s.minute,
            probabilities=Outcomes(home=round(p[0], 4), draw=round(p[1], 4), away=round(p[2], 4)),
            fair_odds=Outcomes(home=round(o[0], 2), draw=round(o[1], 2), away=round(o[2], 2)),
            model_version=model.version,
        )
        for s, p, o in zip(states, probs.tolist(), odds.tolist())
    ]


@app.get("/health")
def health(request: Request) -> dict:
    """Liveness and readiness: 'ok' only when the model is loaded."""
    loaded = request.app.state.model is not None
    if not loaded:
        raise HTTPException(status_code=503, detail="model not loaded")
    return {"status": "ok", "model_version": request.app.state.model.version}


@app.get("/model", response_model=ModelInfo)
def model_info(request: Request) -> ModelInfo:
    p = get_model(request).params
    return ModelInfo(**{k: p.get(k) for k in ModelInfo.model_fields})


@app.post("/predict", response_model=Prediction)
def predict(state: MatchState, request: Request) -> Prediction:
    return to_predictions(get_model(request), [state])[0]


@app.post("/predict/batch", response_model=BatchPrediction)
def predict_batch(body: BatchRequest, request: Request) -> BatchPrediction:
    """Up to 1,000 states in one call, e.g. every minute of a replayed match."""
    return BatchPrediction(predictions=to_predictions(get_model(request), body.states))
