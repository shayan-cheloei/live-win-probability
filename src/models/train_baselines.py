"""Train and evaluate the baseline win-probability models.

Models
  prior     always predicts the training-set home/draw/away rates (the bar to beat)
  logreg    multinomial logistic regression on scaled features
  xgboost   gradient-boosted trees, early-stopped on the validation set

Hyperparameters are chosen on the validation set. The test set (Apr-May 2016)
is scored once at the end and never used for any choice.

Outputs
  models/logreg.joblib, models/xgboost.json, models/feature_columns.json
  reports/metrics.json, reports/metrics.md
  reports/figures/*.png

Usage:
  python src/models/train_baselines.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

matplotlib.use("Agg")  # write PNGs without needing a screen
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.features.build_features import FEATURE_COLUMNS  # noqa: E402
from src.models.export_logreg import build_params, check_matches_sklearn, write_params  # noqa: E402
from src.models.metrics import expected_calibration_error, reliability, score_all  # noqa: E402
from src.models.tracking import log_training_run  # noqa: E402

log = logging.getLogger("train")

SNAPSHOTS = ROOT / "data" / "processed" / "snapshots.parquet"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

SEED = 42
OUTCOMES = ["home", "draw", "away"]
COLORS = {"prior": "#9e9e9e", "logreg": "#1f77b4", "xgboost": "#d62728"}

# Match phases for the per-phase breakdown. Minute 0 is the pre-match forecast.
PHASES = [("pre-match", 0, 0), ("1-30", 1, 30), ("31-60", 31, 60), ("61-90", 61, 90), ("90+", 91, 200)]


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------

class PriorModel:
    """Predicts the same home/draw/away rates for every row."""

    def fit(self, X, y):
        self.p_ = np.bincount(y, minlength=3) / len(y)
        return self

    def predict_proba(self, X):
        return np.tile(self.p_, (len(X), 1))


def fit_logreg(Xtr, ytr, Xva, yva) -> tuple[object, dict]:
    """Pick the regularisation strength C on validation log loss."""
    best, best_ll, tried = None, np.inf, {}
    for c in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000))
        model.fit(Xtr, ytr)
        ll = score_all(yva, model.predict_proba(Xva))["log_loss"]
        tried[c] = round(ll, 5)
        log.info("logreg C=%-5s valid log loss %.4f", c, ll)
        if ll < best_ll:
            best, best_ll = model, ll
    return best, {"C_tried": tried, "C_best": min(tried, key=tried.get)}


def fit_xgboost(Xtr, ytr, Xva, yva) -> tuple[object, dict]:
    """Shallow trees with a large minimum leaf size: the snapshots of one match
    are highly correlated, so the model must not memorise single matches."""
    params = dict(
        objective="multi:softprob", num_class=3, eval_metric="mlogloss",
        n_estimators=3000, learning_rate=0.03, max_depth=4,
        min_child_weight=200, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=5.0, tree_method="hist", early_stopping_rounds=100,
        random_state=SEED, n_jobs=-1,
    )
    model = XGBClassifier(**params)
    model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    log.info("xgboost best iteration %d, valid log loss %.4f", model.best_iteration, model.best_score)
    info = {k: v for k, v in params.items() if k not in ("n_jobs",)}
    info["best_iteration"] = int(model.best_iteration)
    return model, info


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------

def phase_scores(df: pd.DataFrame, y: np.ndarray, p: np.ndarray) -> dict[str, dict]:
    out = {}
    for name, lo, hi in PHASES:
        mask = df["minute"].between(lo, hi).to_numpy()
        out[name] = {**score_all(y[mask], p[mask]), "rows": int(mask.sum())}
    return out


def evaluate(models: dict, df: pd.DataFrame) -> dict:
    X, y = df[FEATURE_COLUMNS], df["result"].to_numpy()
    res = {}
    for name, model in models.items():
        p = model.predict_proba(X)
        res[name] = {
            "overall": {**score_all(y, p), "ece": expected_calibration_error(y, p)},
            "by_phase": phase_scores(df, y, p),
        }
    return res


def markdown_table(results: dict) -> str:
    lines = [
        "| Model | Log loss | Brier | RPS | Accuracy | Calibration error |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        o = r["overall"]
        lines.append(
            f"| {name} | {o['log_loss']:.4f} | {o['brier']:.4f} | {o['rps']:.4f} "
            f"| {o['accuracy']:.1%} | {o['ece']:.4f} |"
        )
    lines += ["", "Log loss by match phase:", "",
              "| Model | " + " | ".join(p[0] for p in PHASES) + " |",
              "|---|" + "---|" * len(PHASES)]
    for name, r in results.items():
        cells = " | ".join(f"{r['by_phase'][p[0]]['log_loss']:.3f}" for p in PHASES)
        lines.append(f"| {name} | {cells} |")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------

def plot_reliability(models: dict, df: pd.DataFrame, path: Path) -> None:
    X, y = df[FEATURE_COLUMNS], df["result"].to_numpy()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), sharey=True)
    for k, ax in enumerate(axes):
        ax.plot([0, 1], [0, 1], ls="--", color="#bbbbbb", lw=1, label="perfect")
        for name, model in models.items():
            if name == "prior":
                continue
            mp, ob, _ = reliability(y, model.predict_proba(X), k)
            ax.plot(mp, ob, marker="o", ms=4, color=COLORS[name], label=name)
        ax.set_title(f"P({OUTCOMES[k]} win)" if k != 1 else "P(draw)")
        ax.set_xlabel("forecast probability")
        ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.grid(alpha=0.3)
    axes[0].set_ylabel("observed frequency")
    axes[0].legend(loc="upper left", frameon=False)
    fig.suptitle("Reliability on the test set (Apr-May 2016)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_logloss_by_minute(models: dict, df: pd.DataFrame, path: Path) -> None:
    X, y = df[FEATURE_COLUMNS], df["result"].to_numpy()
    minute = df["minute"].clip(upper=95).to_numpy()
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for name, model in models.items():
        p = np.clip(model.predict_proba(X), 1e-15, 1)
        ll = -np.log(p[np.arange(len(y)), y])
        curve = pd.Series(ll).groupby(minute).mean()
        ax.plot(curve.index, curve.values, color=COLORS[name], label=name, lw=2)
    ax.set_xlabel("match minute")
    ax.set_ylabel("log loss (lower is better)")
    ax.set_title("Forecast error through the match, test set")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def pick_example_match(df: pd.DataFrame) -> int:
    """A test match where the side leading at some point did not win:
    the most interesting kind of probability curve to look at."""
    for mid, g in df.groupby("match_id"):
        res = g["result"].iloc[0]
        led_home = (g["goal_diff"] > 0).any() and res != 0
        led_away = (g["goal_diff"] < 0).any() and res != 2
        if (led_home or led_away) and g["goal_diff"].abs().max() >= 1 and g["home_goals"].iloc[-1] + g["away_goals"].iloc[-1] >= 3:
            return int(mid)
    return int(df["match_id"].iloc[0])


def plot_match(model, df: pd.DataFrame, match_id: int, title: str, path: Path) -> None:
    g = df[df["match_id"] == match_id].sort_values("minute")
    p = model.predict_proba(g[FEATURE_COLUMNS])
    fig, ax = plt.subplots(figsize=(9, 4.3))
    ax.stackplot(g["minute"], p[:, 0], p[:, 1], p[:, 2],
                 labels=["home win", "draw", "away win"],
                 colors=["#2e7d32", "#bdbdbd", "#c62828"], alpha=0.85)
    goals = g[g["goal_diff"].diff().fillna(0) != 0]
    for _, row in goals.iterrows():
        ax.axvline(row["minute"], color="black", lw=1, ls=":")
        ax.text(row["minute"], 1.01, f"{int(row.home_goals)}-{int(row.away_goals)}",
                ha="center", va="bottom", fontsize=8)
    ax.set_xlim(0, g["minute"].max()), ax.set_ylim(0, 1)
    ax.set_xlabel("match minute"), ax.set_ylabel("probability")
    ax.set_title(title, pad=16)
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for d in (MODELS_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(SNAPSHOTS)
    train, valid, test = (df[df["split"] == s].reset_index(drop=True) for s in ("train", "valid", "test"))
    log.info("rows: train %d, valid %d, test %d", len(train), len(valid), len(test))

    Xtr, ytr = train[FEATURE_COLUMNS], train["result"].to_numpy()
    Xva, yva = valid[FEATURE_COLUMNS], valid["result"].to_numpy()

    prior = PriorModel().fit(Xtr, ytr)
    logreg, logreg_info = fit_logreg(Xtr, ytr, Xva, yva)
    xgb, xgb_info = fit_xgboost(Xtr, ytr, Xva, yva)
    models = {"prior": prior, "logreg": logreg, "xgboost": xgb}

    results = {
        "valid": evaluate(models, valid),
        "test": evaluate(models, test),
        "settings": {"logreg": logreg_info, "xgboost": xgb_info,
                     "prior_rates": dict(zip(OUTCOMES, prior.p_.round(4).tolist()))},
    }

    joblib.dump(logreg, MODELS_DIR / "logreg.joblib")
    xgb.save_model(MODELS_DIR / "xgboost.json")
    (MODELS_DIR / "feature_columns.json").write_text(json.dumps(FEATURE_COLUMNS, indent=2))
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(results, indent=2))
    (REPORTS_DIR / "metrics.md").write_text(
        "# Baseline results\n\n## Test set (Apr-May 2016)\n\n" + markdown_table(results["test"])
        + "\n\n## Validation set (Feb-Mar 2016)\n\n" + markdown_table(results["valid"]) + "\n"
    )

    plot_reliability(models, test, FIG_DIR / "reliability.png")
    plot_logloss_by_minute(models, test, FIG_DIR / "logloss_by_minute.png")
    mid = pick_example_match(test)
    m = pd.read_parquet(ROOT / "data" / "raw" / "matches.parquet").set_index("match_id").loc[mid]
    title = f"{m.home_team} {m.home_score}-{m.away_score} {m.away_team} ({pd.Timestamp(m.match_date):%d %b %Y}), logistic regression"
    plot_match(logreg, test, mid, title, FIG_DIR / "example_match.png")

    # Export the served model right away (same as src/models/export_logreg.py),
    # so a training run always produces a matching serving file.
    params = build_params(logreg, results["test"]["logreg"]["overall"])
    check_matches_sklearn(params, logreg, test[FEATURE_COLUMNS])
    params_file = write_params(params)

    print("\nTEST SET\n" + markdown_table(results["test"]))
    log.info("saved models to %s and reports to %s, serving model %s", MODELS_DIR, REPORTS_DIR, params["version"])

    tracked = log_training_run(
        results=results, params_file=params_file, logreg_pipe=logreg,
        X_example=valid[FEATURE_COLUMNS].head(5).astype(float), data_file=SNAPSHOTS,
        row_counts={"train": len(train), "valid": len(valid), "test": len(test)},
        figures_dir=FIG_DIR, reports_dir=REPORTS_DIR,
    )
    if tracked:
        print(f"\nMLflow: run {tracked['run_id']}, registered version {tracked['version']}."
              f"\nPromote it with: python -m src.models.promote --version {tracked['version']}")


if __name__ == "__main__":
    main()
