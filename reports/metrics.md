# Baseline results

## Test set (Apr-May 2016)

| Model | Log loss | Brier | RPS | Accuracy | Calibration error |
|---|---|---|---|---|---|
| prior | 1.0494 | 0.6324 | 0.2275 | 49.6% | 0.0423 |
| logreg | 0.7210 | 0.4186 | 0.1357 | 68.5% | 0.0343 |
| xgboost | 0.7228 | 0.4199 | 0.1365 | 67.5% | 0.0350 |

Log loss by match phase:

| Model | pre-match | 1-30 | 31-60 | 61-90 | 90+ |
|---|---|---|---|---|---|
| prior | 1.049 | 1.049 | 1.049 | 1.049 | 1.060 |
| logreg | 0.982 | 0.974 | 0.798 | 0.470 | 0.110 |
| xgboost | 1.023 | 0.977 | 0.796 | 0.470 | 0.133 |

## Validation set (Feb-Mar 2016)

| Model | Log loss | Brier | RPS | Accuracy | Calibration error |
|---|---|---|---|---|---|
| prior | 1.0793 | 0.6533 | 0.2259 | 42.8% | 0.0039 |
| logreg | 0.7134 | 0.4107 | 0.1258 | 68.7% | 0.0295 |
| xgboost | 0.7285 | 0.4220 | 0.1304 | 67.1% | 0.0252 |

Log loss by match phase:

| Model | pre-match | 1-30 | 31-60 | 61-90 | 90+ |
|---|---|---|---|---|---|
| prior | 1.079 | 1.079 | 1.079 | 1.079 | 1.087 |
| logreg | 1.015 | 0.927 | 0.780 | 0.515 | 0.108 |
| xgboost | 1.035 | 0.950 | 0.803 | 0.512 | 0.137 |
