# Baseline results

## Test set (Apr-May 2016)

| Model | Log loss | Brier | RPS | Accuracy | Calibration error |
|---|---|---|---|---|---|
| prior | 1.0494 | 0.6324 | 0.2275 | 49.6% | 0.0423 |
| logreg | 0.7144 | 0.4155 | 0.1352 | 68.5% | 0.0346 |
| xgboost | 0.7236 | 0.4200 | 0.1362 | 67.6% | 0.0335 |

Log loss by match phase:

| Model | pre-match | 1-30 | 31-60 | 61-90 | 90+ |
|---|---|---|---|---|---|
| prior | 1.049 | 1.049 | 1.049 | 1.049 | 1.060 |
| logreg | 0.984 | 0.975 | 0.789 | 0.458 | 0.098 |
| xgboost | 1.017 | 0.979 | 0.801 | 0.469 | 0.112 |

## Validation set (Feb-Mar 2016)

| Model | Log loss | Brier | RPS | Accuracy | Calibration error |
|---|---|---|---|---|---|
| prior | 1.0793 | 0.6533 | 0.2259 | 42.8% | 0.0039 |
| logreg | 0.7008 | 0.4062 | 0.1250 | 68.8% | 0.0257 |
| xgboost | 0.7260 | 0.4208 | 0.1301 | 67.5% | 0.0196 |

Log loss by match phase:

| Model | pre-match | 1-30 | 31-60 | 61-90 | 90+ |
|---|---|---|---|---|---|
| prior | 1.079 | 1.079 | 1.079 | 1.079 | 1.087 |
| logreg | 1.004 | 0.919 | 0.770 | 0.496 | 0.085 |
| xgboost | 1.030 | 0.947 | 0.804 | 0.510 | 0.108 |
