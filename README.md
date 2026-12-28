# Live Win-Probability Engine

[![CI](https://github.com/shayan-cheloei/live-win-probability/actions/workflows/ci.yml/badge.svg)](https://github.com/shayan-cheloei/live-win-probability/actions/workflows/ci.yml)

Predicts home / draw / away probabilities for a football match while it is being played, updating after every match minute, and benchmarks them against real bookmaker odds.

Built as a portfolio project for live sports data and odds work: event-stream processing, calibrated probability models, MLOps, and cloud deployment on AWS and Kubernetes.

**At a glance**

- **Model:** a calibrated logistic regression on 1,517 matches of StatsBomb event data, scored on matches played after the training period. It cuts log loss by 32% against the base rates, and starting it from the pre-match market price cuts it by another 3.6%.
- **Streaming:** matches are replayed event by event through Kafka. A stream processor keeps the live state of every match and calls the model API after each minute.
- **Serving:** a FastAPI service with strict input validation, a numpy-only model file, and tests that prove the live features equal the training features.
- **MLOps:** MLflow tracking and model registry, plus a promotion gate that refuses worse models. The API loads the current champion from S3.
- **Infrastructure:** Terraform for S3, ECR and EKS, one Helm chart for a local kind cluster and EKS, IAM roles for pods with no stored keys, and CI on every push.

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

## Against the bookmakers

Bookmaker odds for all 1,517 matches come from [football-data.co.uk](https://www.football-data.co.uk). Team names differ between the two sources ("Man United" vs "Manchester United"), so the name mapping is learned from matches with the same date and score. It comes out one-to-one, and every match joins with matching scores and dates. The margin is removed by scaling the implied probabilities to sum to 1: Bet365 charges 4.5% on average, Pinnacle about 2%.

**Kick-off forecasts** (test set, 304 matches with complete odds):

| Forecast | Log loss | RPS | Accuracy |
|---|---|---|---|
| Prior (training-set rates) | 1.049 | 0.228 | 49.7% |
| Our model (Elo, no market data) | 0.984 | 0.206 | 53.0% |
| Bet365, days before | 0.940 | 0.192 | 57.2% |
| **Pinnacle, at kick-off (closing)** | **0.938** | **0.191** | 56.6% |

The market is clearly better before kick-off, and that's expected. A price aggregates team news, injuries and line-ups that an Elo rating can't see. The scatter below shows the model's specific weakness: it compresses forecasts and underrates strong favourites. When the market says 85%, the model says 60–70%.

![kick-off forecasts vs market](reports/figures/market_kickoff_scatter.png)

**Market-anchored in-play model.** Professional in-play models start from the pre-match market price and update it with what happens on the pitch. The same logistic regression with Pinnacle's closing price in place of the Elo rating (its weight fades as the match goes on):

| Model | Log loss | pre-match | 1-30 | 31-60 | 61-90 | 90+ |
|---|---|---|---|---|---|---|
| Our model (Elo) | 0.714 | 0.984 | 0.974 | 0.790 | 0.458 | 0.096 |
| **Market-anchored** | **0.689** | **0.934** | **0.924** | **0.768** | **0.451** | **0.095** |

![log loss by minute vs market](reports/figures/market_logloss_by_minute.png)

The gain is largest early in the match and fades by full time, when the score decides almost everything.

**Can the Elo model beat the bookmakers? No.** A flat-stake backtest at Bet365 prices, betting whenever the model sees a 5% edge:

- 231 bets on 304 matches, return on investment **−14.5%** (95% CI −40.6% to +16.7%)
- Closing-line value **−5.9%** (95% CI −7.5% to −4.2%)

The ROI is too noisy to conclude anything from one season, but closing-line value isn't. It measures whether the market moved towards or away from each bet by kick-off, and it was clearly negative. The market corrected against the model's picks, which confirms it had no pre-match edge. Its value is in-play, once it starts from the market price. Full numbers: [reports/market.md](reports/market.md).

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

## Live replay with Kafka

Historical matches are replayed event by event through Kafka as if they were live, and the probabilities update after every match minute.

```mermaid
flowchart LR
    P["Replay producer<br/>stored match events"] -->|match-events| K[("Kafka")]
    K --> C["Predictor<br/>live match state per match"]
    C -->|"POST /predict/batch"| A["Win-probability API"]
    A --> C
    C -->|win-probabilities| K
    C --> T["Live ticker"]
```

```
  0'  Barcelona 0-0 Real Madrid     H  50%  D  26%  A  24%
 55'  Barcelona 0-0 Real Madrid     H  38%  D  44%  A  18%
 56'  Barcelona 1-0 Real Madrid     H  81%  D  15%  A   4%
 62'  Barcelona 1-1 Real Madrid     H  31%  D  52%  A  16%
 84'  Barcelona 1-1 Real Madrid     H  34%  D  63%  A   3%
 85'  Barcelona 1-2 Real Madrid     H  10%  D  41%  A  49%
 93'  Barcelona 1-2 Real Madrid     H   2%  D  14%  A  84%  FULL TIME
```

Run it with Docker Compose:

```bash
docker compose up -d --build              # Kafka, the API and the predictor
docker compose logs -f predictor          # watch the live ticker

# in a second terminal
docker compose run --rm producer                      # El Clásico, 60x speed (~95 seconds)
docker compose run --rm producer --random-test 3      # 3 test-set matches at the same time
docker compose run --rm producer --search Arsenal     # find a match id
docker compose run --rm producer --match-id 3754097 --speed 120

docker compose down
```

How it works:

- **One partition per match.** Events are keyed by match id, so all events of a match go to the same partition and arrive in order, while different matches are processed in parallel.
- **A streaming state tracker** (`src/stream/tracker.py`) keeps running counters for each match and emits a state as soon as the stream moves past a minute boundary. A minute is only emitted once no more events can arrive for it, so a forecast never uses information from later in the match.
- **Streaming matches training exactly.** `tests/test_stream.py` replays 25 full test matches message by message through the tracker and checks every emitted state against the training data. An end-to-end test runs the producer's messages through the predictor and the real API, and checks the live forecasts equal the model's forecasts on the training data.
- **The model is a separate service.** The predictor calls the API over HTTP, with retries, so the model can be redeployed or scaled without restarting the stream.
- **Kafka is tested without Docker.** `tests/test_kafka.py` runs a full match through librdkafka's built-in mock broker, which speaks the real Kafka protocol, and checks every event arrives in order.
- **Safe startup.** Topics are created by the services with timeouts, so a broker that doesn't answer gives a warning instead of a silent hang. The producer is idempotent, so retries never duplicate events.

## AWS infrastructure

All AWS resources are defined as code in `infra/terraform/` and created with one command. Nothing is clicked together in the console.

| Resource | Purpose | Settings |
|---|---|---|
| S3 bucket | raw data, training snapshots, versioned models and their metrics | versioning, encryption, all public access blocked, IAM-only access, old versions expire after 30 days |
| ECR `live-win-prob/api` | API image | immutable tags, vulnerability scan on push, keeps the newest 10 images |
| ECR `live-win-prob/stream` | producer and predictor image | same |

Every image is tagged with the git commit it was built from. With immutable tags, that tag always means the same image. The push script refuses to run with uncommitted changes, so an image can't contain code that isn't in its commit. Every resource is tagged with the project name, so its costs show up separately in Cost Explorer.

```powershell
cd infra/terraform
terraform init
terraform plan          # shows what will be created
terraform apply
cd ../..

.\scripts\upload_to_s3.ps1     # data, model and metrics -> S3
.\scripts\push_images.ps1      # build both images, push to ECR

# when finished: delete everything (bucket and images included)
terraform -chdir=infra/terraform destroy
```

Cost: about 300 MB in S3 and two small images in ECR come to a few cents a month.

## Experiment tracking and model registry

Every training run is logged to MLflow, and every model is registered as a new version. A promote step decides which version the API serves.

```mermaid
flowchart LR
    T["train_baselines.py"] -->|"params, metrics,<br/>figures, model"| M["MLflow<br/>tracking + registry"]
    M -->|"artifacts"| S3[("S3")]
    P["promote.py<br/>gate + smoke test"] -->|"reads versions"| M
    P -->|"model file +<br/>champion.json"| S3
    P -->|"alias: champion"| M
    S3 -->|"at startup"| A["API"]
```

**What each run logs:** the settings of both models, the train/validation/test row counts, and a SHA-256 fingerprint of the training data, so you can see exactly which data a model came from. It also logs every model's validation and test scores (overall and by match phase), the git commit, all figures and reports, and the exported serving file.

**Promotion is a gate, not a copy.** `python -m src.models.promote` runs these steps in order and stops at the first failure:

1. **Compare.** The candidate's validation log loss must not be worse than the current champion's. The test set is only for reporting and is never used for this decision.
2. **Smoke test.** The candidate is loaded with the API's own loader and must give sensible forecasts, such as a 2-0 lead at minute 85 being a near-certain home win.
3. **Publish.** The model file is copied to S3, and the `champion.json` pointer is rewritten.
4. **Move the alias.** Only after the publish succeeds does the MLflow alias `champion` move. So the registry never names a champion the API can't load.

```
$ python -m src.models.promote --version 2
not promoted: candidate v2 valid log loss 0.7500 vs champion v1 0.7008: worse, not promoting (use --force to override)

$ python -m src.models.promote --show
v1    valid 0.700799   test 0.714408   logreg-20261227-155643  <- champion
v2    valid 0.750000   test 0.714408   logreg-20261227-155711
```

**Why the API reads S3 and not MLflow.** In production the API runs in Kubernetes on AWS, where an MLflow server on a laptop isn't reachable, and the API shouldn't depend on MLflow being up anyway. The API only needs read access to one S3 prefix. With `MODEL_PATH=s3://<bucket>/models/logreg/champion.json`, it loads whatever is champion at startup, so a new model is a promote plus a restart, not a new image. `GET /model` shows which registry version and run it's serving. A rollback is `promote --version <old> --force`.

**Run it:**

```powershell
copy .env.example .env      # then put your bucket name in MLFLOW_ARTIFACTS
docker compose up -d --build mlflow                 # UI at http://localhost:5000

$env:MLFLOW_TRACKING_URI = "http://localhost:5000"
python src/models/train_baselines.py                # logs a run, registers a new version
python -m src.models.promote                        # gate, smoke test, publish, set champion
python -m src.models.promote --show

# serve the champion: set MODEL_PATH=s3://<bucket>/models/logreg/champion.json in .env
docker compose up -d --build api
curl http://localhost:8000/model
```

`tests/test_registry.py` runs the whole flow (register, gate, forced override, the API loading through the pointer) against a temporary MLflow store and moto's in-memory S3, so it needs no servers or AWS account.

## Kubernetes

The whole system runs on Kubernetes from one Helm chart (`deploy/helm/win-prob/`). Locally it runs on a [kind](https://kind.sigs.k8s.io/) cluster. On AWS the same chart runs on EKS with different values.

```mermaid
flowchart LR
    J["Replay Job"] -->|match-events| K[("Kafka<br/>StatefulSet")]
    K --> P["Predictor<br/>Deployment"]
    P -->|"HTTP"| SVC["API Service"]
    SVC --> A1["API pod"]
    SVC --> A2["API pod"]
    A1 & A2 -.->|"champion.json<br/>at startup"| S3[("S3")]
    J -.->|"match data"| S3
```

| Resource | Details |
|---|---|
| API Deployment + Service | 2 replicas, rolling updates with zero downtime, PodDisruptionBudget, optional CPU autoscaler |
| Predictor Deployment | Kafka consumer group; can scale to 3 replicas, one per partition |
| Kafka StatefulSet | single-node KRaft broker with a stable DNS name |
| Replay Job | rendered from the same chart on demand, cleans itself up after 10 minutes |

Design choices:

- **Ready means the model is loaded.** The readiness probe calls `/health`, which returns 503 until the model is loaded, so a pod only gets traffic once it can serve forecasts. The liveness probe only checks that the server answers. A missing model then leaves a pod unready, instead of restarting it in a loop.
- **Zero-downtime model updates.** Rolling updates use `maxUnavailable: 0`: a new pod must pass readiness before an old one stops. After `promote`, `kubectl rollout restart` swaps the model with no failed requests.
- **One worker per pod.** Kubernetes scales by adding pods, so each pod runs a single uvicorn worker, and its CPU limit matches one process.
- **Locked-down containers.** They run as a non-root user with a read-only file system and all Linux capabilities dropped, with CPU and memory requests and limits on every container.
- **Credentials.** Locally, S3 access uses a Kubernetes Secret created from your AWS CLI login (`k8s_up.ps1` passes the keys through a temporary file, never on screen). On EKS the same chart instead gives the pods an IAM role through the service account, so no keys exist at all.
- **Known limitation.** Each predictor keeps its matches' live state in memory. If Kafka rebalances partitions in the middle of a match (for example when you scale the predictor), the new owner skips that match until the next kick-off. A production version would keep match state in a shared store or use Kafka Streams state stores.
- **The chart is checked before it ships.** Every rendered resource, including the autoscaler and replay job variants, passes strict validation against the Kubernetes API schemas.

**Run it** (needs Docker Desktop, kind, kubectl and helm):

```powershell
.\scripts\k8s_up.ps1                    # cluster + images + Helm release, waits until ready
kubectl get pods -n winprob

# live ticker in one window, replay in another
kubectl logs -n winprob -f deploy/winprob-win-prob-predictor
.\scripts\k8s_replay.ps1 -ReplayArgs "--random-test 3"

# ship a newly promoted model with zero downtime
python -m src.models.promote --version 2
kubectl rollout restart deploy/winprob-win-prob-api -n winprob
kubectl rollout status deploy/winprob-win-prob-api -n winprob
Invoke-RestMethod http://localhost:8080/model | Select-Object version, registry

# scale the predictor across the 3 Kafka partitions
kubectl scale deploy/winprob-win-prob-predictor -n winprob --replicas 3

.\scripts\k8s_down.ps1                  # delete the cluster
```

### On AWS (EKS)

The same chart runs on Amazon EKS with `values-eks.yaml`. The cluster is a separate Terraform stack (`infra/eks/`), so destroying it never touches the S3 bucket, the images or the MLflow history.

| Choice | Why |
|---|---|
| **EKS Pod Identity, no keys** | The pods' service account is linked to an IAM role that can only read `models/` and `data/` in the bucket. No access keys exist anywhere in the cluster, and on EKS the chart doesn't create the credentials Secret used on kind. |
| **Endpoint locked to your IP** | `eks_up.ps1` detects your public IP and allows only that address to reach the Kubernetes API. |
| **Images by commit** | Pods run the ECR images tagged with the current git commit. The script refuses to deploy if that commit's images were never pushed. |
| **Cost-trimmed demo** | 2 spot nodes (`t3.medium` / `t3a.medium`), public subnets with no NAT gateway, no load balancer (`kubectl port-forward` instead): about 3–4 USD per day, all of it removed by one command. A production cluster would use private subnets behind NAT and on-demand nodes for Kafka. |

```powershell
.\scripts\push_images.ps1            # images for the current commit -> ECR
.\scripts\eks_up.ps1                 # terraform apply (~15 min) + helm install on EKS
kubectl port-forward -n winprob svc/winprob-win-prob-api 8000:8000
.\scripts\k8s_replay.ps1 -ValuesFile values-eks.yaml
.\scripts\eks_down.ps1               # destroy the cluster the same day
```

The live run on EKS (28 December 2026): 2 spot nodes in Frankfurt, all pods ready across both nodes, the champion model loaded from S3 through the pod's IAM role, and the Clásico replayed live. At minute 83, at 1-1, the home win probability jumps from 18% to 37% with no goal: Sergio Ramos was sent off. Then Real Madrid's 85th-minute winner turns it around.

| Cluster | Live replay on EKS |
|---|---|
| ![nodes and pods on EKS](docs/images/eks-nodes-pods.png) | ![live replay on EKS](docs/images/eks-live-replay.png) |

![model registry info served on EKS](docs/images/eks-model-registry.png)

## Status

| Step | What | State |
|---|---|---|
| 1a | Project setup + raw data download | done |
| 1b | Match-state features | done |
| 1c | Baseline models (logistic regression, XGBoost) + evaluation | done |
| 2 | FastAPI + Docker | done |
| 3 | Kafka live replay | done |
| 4a | AWS infrastructure with Terraform (S3, ECR) | done |
| 4b | MLflow experiment tracking and model registry | done |
| 5a | Kubernetes locally: Helm chart on kind | done |
| 5b | Kubernetes on AWS: EKS with Terraform, IAM roles for pods | done |
| 6 | Bookmaker odds: benchmark, market-anchored model, betting backtest | done |
| 7 | CI: tests, Helm lint, Terraform validate on every push | done |
| 8 | Serve the market-anchored model (API takes pre-match odds) | next |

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

# (training also writes models/logreg_params.json, the served model;
#  python src/models/export_logreg.py rebuilds it from models/logreg.joblib)

# run the API locally, then open http://127.0.0.1:8000/docs
uvicorn src.api.main:app --reload

# or run it in Docker
docker build -t win-prob-api .
docker run --rm -p 8000:8000 win-prob-api

# bookmaker odds and the market benchmark
python src/data/odds.py                    # downloads 4 CSV files to data/raw/odds/
python src/models/market_benchmark.py      # writes reports/market.md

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
│   ├── stream/
│   │   ├── replay_producer.py      # stored match -> Kafka, at a chosen speed
│   │   ├── tracker.py              # event stream -> one match state per minute
│   │   ├── predictor.py            # Kafka -> API -> Kafka + live ticker
│   │   ├── messages.py             # topic names, message format, topic setup
│   │   └── s3.py                   # download helper (replay reads data from S3)
│   ├── api/
│   │   ├── main.py                 # FastAPI app and endpoints
│   │   ├── schemas.py              # request validation
│   │   └── model.py                # numpy-only model loading and prediction
│   ├── data/
│   │   ├── download_statsbomb.py   # matches + events -> data/raw/
│   │   └── odds.py                 # bookmaker odds, learned team mapping, margin removal
│   ├── features/
│   │   ├── build_features.py       # events -> data/processed/snapshots.parquet
│   │   └── state.py                # one live state -> features (used by the API)
│   └── models/
│       ├── metrics.py              # log loss, Brier, RPS, calibration
│       ├── train_baselines.py      # train, evaluate, write reports/, log to MLflow
│       ├── export_logreg.py        # model -> portable JSON for serving
│       ├── market_benchmark.py     # vs bookmakers, market-anchored model, backtest
│       ├── tracking.py             # MLflow run logging and model registration
│       └── promote.py              # gate, smoke test, publish to S3, set champion
├── tests/
│   ├── test_raw_data.py            # score and team-name reconciliation
│   ├── test_features.py            # leakage, labels, splits
│   ├── test_metrics.py             # known-answer tests for the scoring rules
│   ├── test_api.py                 # endpoints, validation, model behaviour
│   ├── test_serving_parity.py      # API features == training features
│   ├── test_stream.py              # tracker parity and end-to-end replay
│   ├── test_kafka.py               # round trip on an in-process Kafka broker
│   ├── test_registry.py            # register, promote, gate, serve from S3
│   └── test_odds.py                # odds join and margin removal
├── reports/                        # metrics and figures (committed)
├── docs/images/                    # screenshots of the EKS run
├── .github/workflows/ci.yml        # tests, Helm lint, Terraform validate
├── data/, models/                  # not committed, rebuilt by scripts
├── Dockerfile                      # API image
├── Dockerfile.stream               # producer and predictor image
├── Dockerfile.mlflow               # MLflow server (SQLite history, S3 artifacts)
├── .env.example                    # MLflow artifact location, model to serve
├── docker-compose.yml              # Kafka + API + predictor + producer
├── deploy/helm/win-prob/           # Helm chart: API, predictor, Kafka, replay job
│                                   #   values-kind.yaml (local), values-eks.yaml (AWS)
├── infra/
│   ├── terraform/                  # S3 bucket and ECR repositories
│   ├── eks/                        # EKS cluster, spot nodes, VPC, pod IAM role
│   └── kind/cluster.yaml           # local Kubernetes cluster
├── scripts/
│   ├── upload_to_s3.ps1            # data, model versions and metrics -> S3
│   ├── push_images.ps1             # build and push images tagged with the git commit
│   ├── k8s_up.ps1                  # kind cluster + images + Helm release
│   ├── k8s_replay.ps1              # replay matches as a Kubernetes Job
│   ├── k8s_down.ps1                # delete the local cluster
│   ├── eks_up.ps1                  # EKS cluster + Helm release on AWS
│   └── eks_down.ps1                # uninstall and destroy the EKS stack
├── .dockerignore
├── pytest.ini
├── requirements.txt                # everything, for development
├── requirements-api.txt            # only what the API container needs
├── requirements-stream.txt         # only what the streaming containers need
└── README.md
```
