# Live Win-Probability Engine

Predicts home / draw / away probabilities for a football match while it is being played, updating after every event, and compares the model's fair odds with real bookmaker odds.

Built as a portfolio project for live sports data and odds work: event-stream processing, calibrated probability models, and cloud deployment on AWS and Kubernetes.

![Barcelona 1-2 Real Madrid, live win probability](reports/figures/example_match.png)

*El Clásico, 2 April 2016, from the held-out test set, as forecast by the served model. Barcelona go to 81% after taking the lead, a draw becomes the most likely result at 1-1, and Real Madrid's late winner takes them to 84% by the final whistle.*

## Results

Scored on the test set: 306 matches from April and May 2016 that the models never saw, at every minute of every match (29,165 forecasts). Lower is better, except accuracy.

| Model | Log loss | Brier | RPS | Accuracy | Calibration error |
|---|---|---|---|---|---|
| Prior (training-set rates) | 1.049 | 0.632 | 0.228 | 49.6% | 0.042 |
| **Logistic regression** | **0.714** | **0.416** | **0.135** | **68.5%** | **0.035** |
| XGBoost | 0.724 | 0.420 | 0.136 | 67.6% | 0.034 |

Both models cut log loss by about 31 to 32% against the prior. RPS (ranked probability score) is the standard football-forecasting metric: it treats a draw as closer to a home win than an away win is.

**Logistic regression edges out XGBoost.** With 896 training matches, and features that already encode the key interactions (goal difference scaled by time left), the trees find little extra structure and fit noise instead, most visibly in pre-match forecasts. Full breakdown by match phase: [reports/metrics.md](reports/metrics.md).

| Calibration | Error through the match |
|---|---|
| ![reliability](reports/figures/reliability.png) | ![log loss by minute](reports/figures/logloss_by_minute.png) |

The forecasts are well calibrated: when a model says 70%, the event happens about 70% of the time. Error falls steadily as the match unfolds, from close to the prior at kick-off to near zero in stoppage time.

**A bug the API tests caught.** A behaviour test asks the served model a simple question: 1-1 at minute 88, how likely is a draw? Level games at that point end as draws 85% of the time, but the first model said 65%. Every time interaction in the feature set was goal difference multiplied by something, so all of them were 0 in a level game, and a linear model had no way to learn that "level with little time left" means a draw. Three level-game features fixed it: the predicted draw rate at minute 88 rose to 86%, and test log loss improved from 0.721 to 0.714. Aggregate metrics looked fine before the fix. A targeted test was what exposed the blind spot.

## API

The model runs as a FastAPI service. You send the live match state, and it returns home / draw / away probabilities and fair decimal odds (1 / probability, with no bookmaker margin).

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "minute": 70, "home_goals": 1, "away_goals": 1,
  "home_shots": 11, "away_shots": 8, "home_shots_on_target": 4, "away_shots_on_target": 3,
  "home_xg": 1.35, "away_xg": 0.9, "home_passes": 380, "away_passes": 290,
  "home_xg_last10": 0.25, "away_xg_last10": 0.05, "home_shots_last10": 2, "away_shots_last10": 1,
  "home_passes_last10": 60, "away_passes_last10": 35, "elo_diff": 45
}'
```
```json
{"minute": 70,
 "probabilities": {"home": 0.2545, "draw": 0.5933, "away": 0.1521},
 "fair_odds": {"home": 3.93, "draw": 1.69, "away": 6.57},
 "model_version": "logreg-20261225-134214"}
```

| Endpoint | What it does |
|---|---|
| `POST /predict` | one match state, one forecast |
| `POST /predict/batch` | up to 1,000 states in one call, e.g. every minute of a match |
| `GET /health` | 200 when the model is loaded, 503 otherwise (used by the Docker health check) |
| `GET /model` | model version, features and test-set metrics |
| `GET /docs` | interactive API documentation |

Design choices:

- **Strict input validation.** Impossible states are rejected with a 422 error and a clear message, for example more shots on target than shots, last-10-minute xG above the match total, or a misspelled field name. The model never returns a confident forecast for a state that can't happen.
- **No training/serving skew.** Training builds features for all minutes at once with numpy, while the API builds them one state at a time. `tests/test_serving_parity.py` rebuilds the live state from raw events for every minute of 25 test matches and checks the API's features match the training data exactly.
- **A portable model file.** The logistic regression is exported as plain numbers (scaler, coefficients, intercepts) in a 4.5 KB JSON file, and the API predicts with numpy. That means no pickle tied to one scikit-learn version, and no pandas, scikit-learn or scipy in the image. The export script checks the result matches scikit-learn on all 29,165 test forecasts before writing.
- **Production container basics.** A slim base image, a dependency layer cached separately from the code, a non-root user, a health check, and 2 workers. Each prediction takes about 3 ms.

## Status

| Step | What | State |
|---|---|---|
| 1a | Project setup + raw data download | done |
| 1b | Match-state features | done |
| 1c | Baseline models (logistic regression, XGBoost) + evaluation | done |
| 2 | FastAPI + Docker | done |
| 3 | Kafka live replay | next |
| 4 | AWS (ECR, S3, MLflow) | planned |
| 5 | Kubernetes (kind, then EKS with Terraform + Helm) | planned |
| 6 | Sequence transformer + Grafana | optional |

## Data

StatsBomb open event data, full 2015/16 seasons:

| League | Matches |
|---|---|
| Premier League | 380 |
| La Liga | 380 |
| Serie A | 380 |
| Ligue 1 | 377 |
| **Total** | **1,517** |

Each match has roughly 3,500 to 4,500 events (passes, shots, fouls, cards, substitutions) with timestamps and pitch coordinates. Data is free under the StatsBomb open data licence; please credit StatsBomb if you reuse it.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# quick test: 20 matches (~10 seconds)
python src/data/download_statsbomb.py --limit 20

# full download: 1,517 matches (~300 MB)
python src/data/download_statsbomb.py

# build per-minute match snapshots (~40 seconds)
python src/features/build_features.py

# train and evaluate the models (~15 seconds)
python src/models/train_baselines.py

# export the served model to models/logreg_params.json
python src/models/export_logreg.py

# run the API locally, then open http://127.0.0.1:8000/docs
uvicorn src.api.main:app --reload

# or run it in Docker
docker build -t win-prob-api .
docker run --rm -p 8000:8000 win-prob-api

# run all checks
pytest
```

The download is resumable. If it stops, run it again and it skips matches already on disk.

## Match-state snapshots

Each match becomes one row per game minute (144,854 rows in total). A row holds the state of the match at the start of that minute, built only from events that happened before it, and the label is the final result. This is exactly the information a live model has at that moment.

| Group | Features |
|---|---|
| Clock | minute, time left, share of match played, second half flag |
| Score | home goals, away goals, goal difference |
| Discipline | red cards per side (second yellows included) |
| Chances | shots, shots on target, expected goals (xG) per side |
| Momentum | xG, shot and pass-share difference over the last 10 minutes |
| Strength | pre-match Elo difference, from earlier results in the same league only |
| Interactions | goal difference scaled by time played and by time left |
| Level game | level-score flag, and level / absolute goal difference scaled by time left |

**Split by match and by date**, so the model is always tested on matches played after the ones it learned from:

| Split | Period | Matches |
|---|---|---|
| Train | Aug 2015 to Jan 2016 | 896 |
| Validation | Feb to Mar 2016 | 315 |
| Test | Apr to May 2016 | 306 |

**The features carry real signal** (training data, home win rate):

| Goal difference | Minute 0 | Minute 30 | Minute 60 | Minute 80 | Minute 88 |
|---|---|---|---|---|---|
| Home trailing by 1 | | 13% | 6% | 1% | 0% |
| Level | 43% | 40% | 28% | 13% | 7% |
| Home leading by 1 | | 70% | 75% | 88% | 94% |

Pre-match, home teams rated more than 100 Elo points stronger win 63% of the time, against 23% when they are 100+ points weaker.

## Data quality checks

The tests run against the full dataset and catch problems before they reach the model:

- goals counted from the event stream, including own goals, equal the official final score for all 1,517 matches
- team names in events match the match table (20 Ligue 1 matches used short names like "Marseille"; the download script fixes them)
- no snapshot sees an event from its own minute or later
- cumulative counts never decrease, and every match starts at 0-0
- each match sits in exactly one split, and the splits do not overlap in time

## Project layout

```
live-win-probability/
├── src/
│   ├── api/
│   │   ├── main.py                 # FastAPI app and endpoints
│   │   ├── schemas.py              # request validation
│   │   └── model.py                # numpy-only model loading and prediction
│   ├── data/
│   │   └── download_statsbomb.py   # matches + events -> data/raw/
│   ├── features/
│   │   ├── build_features.py       # events -> data/processed/snapshots.parquet
│   │   └── state.py                # one live state -> features (used by the API)
│   └── models/
│       ├── metrics.py              # log loss, Brier, RPS, calibration
│       ├── train_baselines.py      # train, evaluate, write reports/
│       └── export_logreg.py        # model -> portable JSON for serving
├── tests/
│   ├── test_raw_data.py            # score and team-name reconciliation
│   ├── test_features.py            # leakage, labels, splits
│   ├── test_metrics.py             # known-answer tests for the scoring rules
│   ├── test_api.py                 # endpoints, validation, model behaviour
│   └── test_serving_parity.py      # API features == training features
├── reports/                        # metrics and figures (committed)
├── data/, models/                  # not committed, rebuilt by scripts
├── Dockerfile
├── .dockerignore
├── pytest.ini
├── requirements.txt                # everything, for development
├── requirements-api.txt            # only what the container needs
└── README.md
```
