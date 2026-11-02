# Live Win-Probability Engine

Predicts home / draw / away probabilities for a football match while it is being played, updating after every event, and compares the model's fair odds with real bookmaker odds.

Built as a portfolio project for live sports data and odds work: event-stream processing, calibrated probability models, and cloud deployment on AWS and Kubernetes.

## Status

| Step | What | State |
|---|---|---|
| 1a | Project setup + raw data download | done |
| 1b | Match-state features | next |
| 1c | Baseline models (logistic regression, XGBoost) + Brier score | planned |
| 2 | FastAPI + Docker | planned |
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

# check the data
pytest -q
```

The download is resumable. If it stops, run it again and it skips matches already on disk.

The tests check that goals counted from the event stream (including own goals) add up to the official final score for every downloaded match.

## Project layout

```
live-win-probability/
├── src/
│   └── data/
│       └── download_statsbomb.py   # matches + events -> data/raw/
├── tests/
│   └── test_raw_data.py            # score reconciliation and ordering checks
├── data/                           # not committed, rebuilt by scripts
├── requirements.txt
└── README.md
```
"# live-win-probability" 
