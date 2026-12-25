# Live Win-Probability Engine

Predicts home / draw / away probabilities for a football match while it is being played, updating after every event, and compares the model's fair odds with real bookmaker odds.

Built as a portfolio project for live sports data and odds work: event-stream processing, calibrated probability models, and cloud deployment on AWS and Kubernetes.

![Barcelona 1-2 Real Madrid, live win probability](reports/figures/example_match.png)

*El Clásico, 2 April 2016, from the held-out test set. The model's home / draw / away probabilities after every minute: Barcelona jump to 81% after taking the lead, fall back to a likely draw at 1-1, and Real Madrid take over after the late winner.*

## Results

Scored on the test set: 306 matches from April and May 2016 that the models never saw, at every minute of every match (29,165 forecasts). Lower is better, except accuracy.

| Model | Log loss | Brier | RPS | Accuracy | Calibration error |
|---|---|---|---|---|---|
| Prior (training-set rates) | 1.049 | 0.632 | 0.228 | 49.6% | 0.042 |
| **Logistic regression** | **0.721** | **0.419** | **0.136** | **68.5%** | **0.034** |
| XGBoost | 0.726 | 0.422 | 0.137 | 67.3% | 0.036 |

Both models cut log loss by about 31% against the prior. RPS (ranked probability score) is the standard football-forecasting metric: it treats a draw as closer to a home win than an away win is.

**Logistic regression edges out XGBoost.** With 896 training matches, and features that already encode the key interactions (goal difference scaled by time left), the trees find little extra structure and fit noise instead, most visibly in pre-match forecasts. Full breakdown by match phase: [reports/metrics.md](reports/metrics.md).

| Calibration | Error through the match |
|---|---|
| ![reliability](reports/figures/reliability.png) | ![log loss by minute](reports/figures/logloss_by_minute.png) |

The forecasts are well calibrated: when a model says 70%, the event happens about 70% of the time. Error falls steadily as the match unfolds, from close to the prior at kick-off to near zero in stoppage time.

## Status

| Step | What | State |
|---|---|---|
| 1a | Project setup + raw data download | done |
| 1b | Match-state features | done |
| 1c | Baseline models (logistic regression, XGBoost) + evaluation | done |
| 2 | FastAPI + Docker | next |
| 3 | Kafka live replay | planned |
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
│   ├── data/
│   │   └── download_statsbomb.py   # matches + events -> data/raw/
│   ├── features/
│   │   └── build_features.py       # events -> data/processed/snapshots.parquet
│   └── models/
│       ├── metrics.py              # log loss, Brier, RPS, calibration
│       └── train_baselines.py      # train, evaluate, write reports/
├── tests/
│   ├── test_raw_data.py            # score and team-name reconciliation
│   ├── test_features.py            # leakage, labels, splits
│   └── test_metrics.py             # known-answer tests for the scoring rules
├── reports/                        # metrics and figures (committed)
├── data/, models/                  # not committed, rebuilt by scripts
├── pytest.ini
├── requirements.txt
└── README.md
```
