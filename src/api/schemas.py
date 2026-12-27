"""Request and response shapes for the win-probability API.

Pydantic checks every request before it reaches the model, so impossible match
states (negative goals, more shots on target than shots, a 200th minute) are
rejected with a clear 422 error instead of producing a confident nonsense
forecast.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

MAX_BATCH = 1000


class MatchState(BaseModel):
    """Everything that happened BEFORE the start of `minute`."""

    # extra="forbid": a typo in a field name is an error, not silently ignored
    model_config = ConfigDict(extra="forbid", json_schema_extra={
        "examples": [{
            "minute": 70, "home_goals": 1, "away_goals": 1, "home_reds": 0, "away_reds": 0,
            "home_shots": 11, "away_shots": 8, "home_shots_on_target": 4, "away_shots_on_target": 3,
            "home_xg": 1.35, "away_xg": 0.9, "home_passes": 380, "away_passes": 290,
            "home_xg_last10": 0.25, "away_xg_last10": 0.05, "home_shots_last10": 2, "away_shots_last10": 1,
            "home_passes_last10": 60, "away_passes_last10": 35, "elo_diff": 45.0,
        }]
    })

    minute: int = Field(ge=0, le=130, description="match minute, 0 = kick-off; stoppage time continues past 90")
    home_goals: int = Field(ge=0, le=20)
    away_goals: int = Field(ge=0, le=20)
    home_reds: int = Field(0, ge=0, le=5)
    away_reds: int = Field(0, ge=0, le=5)
    home_shots: int = Field(0, ge=0, le=100)
    away_shots: int = Field(0, ge=0, le=100)
    home_shots_on_target: int = Field(0, ge=0, le=100)
    away_shots_on_target: int = Field(0, ge=0, le=100)
    home_xg: float = Field(0.0, ge=0, le=20)
    away_xg: float = Field(0.0, ge=0, le=20)
    home_passes: int = Field(0, ge=0, le=2000)
    away_passes: int = Field(0, ge=0, le=2000)
    home_xg_last10: float = Field(0.0, ge=0, le=20, description="xG in the last 10 minutes")
    away_xg_last10: float = Field(0.0, ge=0, le=20)
    home_shots_last10: int = Field(0, ge=0, le=100)
    away_shots_last10: int = Field(0, ge=0, le=100)
    home_passes_last10: int = Field(0, ge=0, le=2000)
    away_passes_last10: int = Field(0, ge=0, le=2000)
    elo_diff: float = Field(0.0, ge=-1000, le=1000, description="pre-match Elo rating, home minus away")

    @model_validator(mode="after")
    def check_consistent(self) -> "MatchState":
        problems = []
        for side in ("home", "away"):
            g = lambda name: getattr(self, f"{side}_{name}")  # noqa: E731
            if g("shots_on_target") > g("shots"):
                problems.append(f"{side}_shots_on_target is larger than {side}_shots")
            for name in ("xg", "shots", "passes"):
                if g(f"{name}_last10") > g(name) + 1e-9:
                    problems.append(f"{side}_{name}_last10 is larger than the match total {side}_{name}")
        if problems:
            raise ValueError("; ".join(problems))
        return self



class Outcomes(BaseModel):
    home: float
    draw: float
    away: float


class Prediction(BaseModel):
    minute: int
    probabilities: Outcomes
    fair_odds: Outcomes = Field(description="decimal odds with no bookmaker margin: 1 / probability")
    model_version: str


class BatchRequest(BaseModel):
    states: list[MatchState] = Field(min_length=1, max_length=MAX_BATCH)


class BatchPrediction(BaseModel):
    predictions: list[Prediction]


class ModelInfo(BaseModel):
    model: str
    version: str
    trained_with_sklearn: str
    feature_columns: list[str]
    test_metrics: dict[str, float] | None = None
    registry: dict[str, str] | None = None   # set when loaded through a champion pointer
