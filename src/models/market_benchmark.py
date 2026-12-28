"""Compare the model with bookmaker odds, on the held-out test set (Apr-May 2016).

1. Kick-off benchmark: our pre-match forecast vs. the bookmakers' prices
   (margin removed) on the same 306 matches.
2. Market-anchored in-play model: the same logistic regression, but its
   pre-match strength comes from Pinnacle's closing price instead of our Elo
   rating. Professional in-play models start from the market like this.
3. Kick-off betting backtest for our own (Elo) model against Bet365 prices:
   return on investment, and closing-line value (did Pinnacle's closing price
   move towards our bets?), with bootstrap confidence intervals.

Outputs: reports/market.json, reports/market.md, reports/figures/market_*.png

Usage:  python src/models/market_benchmark.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.odds import join_odds  # noqa: E402
from src.features.build_features import FEATURE_COLUMNS  # noqa: E402
from src.models.metrics import score_all  # noqa: E402

SNAPSHOTS = ROOT / "data" / "processed" / "snapshots.parquet"
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
SIDES = ("home", "draw", "away")
EDGE = 0.05          # bet when model probability x price > 1.05
N_BOOT = 2000
SEED = 7

MARKET_FEATURES = ["mkt_log_ratio", "mkt_draw", "mkt_log_ratio_x_left", "mkt_draw_x_left"]


def book_probs(df: pd.DataFrame, book: str) -> np.ndarray:
    return df[[f"{book}_{s}" for s in SIDES]].to_numpy(dtype=float)


def add_market_features(snaps: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    p = matches.set_index("match_id")[[f"pinnacle_close_{s}" for s in SIDES]]
    df = snaps.join(p, on="match_id")
    left = 1.0 - df["elapsed_frac"]
    df["mkt_log_ratio"] = np.log(df["pinnacle_close_home"] / df["pinnacle_close_away"])
    df["mkt_draw"] = df["pinnacle_close_draw"]
    # the pre-match view should matter less as the match unfolds
    df["mkt_log_ratio_x_left"] = df["mkt_log_ratio"] * left
    df["mkt_draw_x_left"] = df["mkt_draw"] * left
    return df


def fit(train: pd.DataFrame, cols: list[str]):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=10.0, max_iter=3000))
    return model.fit(train[cols], train["result"])


def by_phase(df: pd.DataFrame, p: np.ndarray) -> dict[str, float]:
    y = df["result"].to_numpy()
    out = {}
    for name, lo, hi in [("pre-match", 0, 0), ("1-30", 1, 30), ("31-60", 31, 60), ("61-90", 61, 90), ("90+", 91, 200)]:
        m = df["minute"].between(lo, hi).to_numpy()
        out[name] = score_all(y[m], p[m])["log_loss"]
    return out


def bootstrap_mean(x: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    means = rng.choice(x, size=(N_BOOT, len(x)), replace=True).mean(axis=1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def backtest(test_kickoff: pd.DataFrame, model_p: np.ndarray, rng: np.random.Generator) -> dict:
    """Flat 1-unit bets at Bet365 prices where our model sees an edge."""
    prices = test_kickoff[["B365H", "B365D", "B365A"]].to_numpy(dtype=float)
    closing_fair = 1.0 / book_probs(test_kickoff, "pinnacle_close")    # fair closing odds
    y = test_kickoff["result"].to_numpy()
    profits, clv = [], []
    for i in range(len(y)):
        if not np.isfinite(prices[i]).all():
            continue
        ev = model_p[i] * prices[i]
        k = int(np.argmax(ev))
        if ev[k] <= 1 + EDGE:
            continue
        profits.append(prices[i, k] - 1 if y[i] == k else -1.0)
        # positive = we got a better price than the fair closing price
        clv.append(prices[i, k] / closing_fair[i, k] - 1)
    profits, clv = np.array(profits), np.array(clv)
    roi = bootstrap_mean(profits, rng)
    clv_s = bootstrap_mean(clv, rng)
    return {"bets": int(len(profits)), "matches": int(len(y)), "edge_threshold": EDGE,
            "roi": roi[0], "roi_ci": roi[1:], "clv": clv_s[0], "clv_ci": clv_s[1:],
            "profit_units": float(profits.sum()) if len(profits) else 0.0}


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    matches = pd.read_parquet(ROOT / "data" / "raw" / "matches.parquet")
    mo = join_odds(matches)
    snaps = add_market_features(pd.read_parquet(SNAPSHOTS), mo)
    snaps["minute"] = snaps["minute"].astype(int)

    train, test = snaps[snaps["split"] == "train"], snaps[snaps["split"] == "test"]
    base_cols = FEATURE_COLUMNS
    mkt_cols = [c for c in FEATURE_COLUMNS if c != "elo_diff"] + MARKET_FEATURES
    base, anchored = fit(train, base_cols), fit(train, mkt_cols)

    # ---- 1. kick-off benchmark --------------------------------------------
    k0 = test[test["minute"] == 0].merge(mo[["match_id", "B365H", "B365D", "B365A"] +
                                         [f"{b}_{s}" for b in ("b365_open", "pinnacle_open") for s in SIDES]],
                                         on="match_id")
    y0 = k0["result"].to_numpy()
    kickoff = {
        "Our model (Elo, no market data)": base.predict_proba(k0[base_cols]),
        "Bet365, days before": book_probs(k0, "b365_open"),
        "Pinnacle, days before": book_probs(k0, "pinnacle_open"),
        "Pinnacle, at kick-off (closing)": book_probs(k0, "pinnacle_close"),
    }
    prior = np.bincount(train["result"].to_numpy()[train["minute"].to_numpy() == 0], minlength=3)
    kickoff = {"Prior (training-set rates)": np.tile(prior / prior.sum(), (len(k0), 1)), **kickoff}
    ok = np.all([np.isfinite(p).all(axis=1) for p in kickoff.values()], axis=0)
    bench = {name: score_all(y0[ok], p[ok]) for name, p in kickoff.items()}

    # ---- 2. market-anchored in-play model ---------------------------------
    p_base, p_anch = base.predict_proba(test[base_cols]), anchored.predict_proba(test[mkt_cols])
    yt = test["result"].to_numpy()
    inplay = {
        "Our model (Elo)": {**score_all(yt, p_base), "by_phase": by_phase(test, p_base)},
        "Market-anchored": {**score_all(yt, p_anch), "by_phase": by_phase(test, p_anch)},
    }

    # ---- 3. betting backtest (our Elo model only: no look-ahead) -----------
    bt = backtest(k0[ok].reset_index(drop=True), kickoff["Our model (Elo, no market data)"][ok], rng)

    results = {"kickoff_matches": int(ok.sum()), "kickoff": bench, "inplay": inplay, "backtest": bt,
               "margins_pct": {b: float(mo[f"{b}_overround"].mean() * 100) for b in ("b365_open", "pinnacle_open", "pinnacle_close")}}
    (REPORTS / "market.json").write_text(json.dumps(results, indent=2))
    (REPORTS / "market.md").write_text(render_md(results))

    # ---- figures ------------------------------------------------------------
    minute = test["minute"].clip(upper=95).to_numpy()
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for label, p, color in [("our model (Elo)", p_base, "#1f77b4"), ("market-anchored", p_anch, "#2e7d32")]:
        ll = -np.log(np.clip(p[np.arange(len(yt)), yt], 1e-15, 1))
        curve = pd.Series(ll).groupby(minute).mean()
        ax.plot(curve.index, curve.values, label=label, color=color, lw=2)
    ax.axhline(bench["Pinnacle, at kick-off (closing)"]["log_loss"], color="#888", ls="--", lw=1,
               label="Pinnacle closing, kick-off only")
    ax.set_xlabel("match minute"), ax.set_ylabel("log loss (lower is better)")
    ax.set_title("Starting from the market price helps most early in the match")
    ax.grid(alpha=0.3), ax.legend(frameon=False)
    fig.tight_layout(), fig.savefig(FIG / "market_logloss_by_minute.png", dpi=130), plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True)
    ours, pin = kickoff["Our model (Elo, no market data)"][ok], kickoff["Pinnacle, at kick-off (closing)"][ok]
    for k, ax in enumerate(axes):
        ax.scatter(pin[:, k], ours[:, k], s=10, alpha=0.5)
        ax.plot([0, 1], [0, 1], color="#bbb", ls="--", lw=1)
        ax.set_title(f"P({SIDES[k]})"), ax.set_xlabel("Pinnacle closing"), ax.grid(alpha=0.3)
    axes[0].set_ylabel("our model at kick-off")
    fig.suptitle("Kick-off forecasts, test set: our Elo model vs. the closing market")
    fig.tight_layout(), fig.savefig(FIG / "market_kickoff_scatter.png", dpi=130), plt.close(fig)

    print(render_md(results))


def render_md(r: dict) -> str:
    lines = [f"# Model vs. bookmaker odds (test set, {r['kickoff_matches']} matches)", "",
             "## Kick-off forecasts", "", "| Forecast | Log loss | Brier | RPS | Accuracy |", "|---|---|---|---|---|"]
    for name, s in r["kickoff"].items():
        lines.append(f"| {name} | {s['log_loss']:.4f} | {s['brier']:.4f} | {s['rps']:.4f} | {s['accuracy']:.1%} |")
    lines += ["", "## In-play forecasts, every minute", "",
              "| Model | Log loss | Brier | RPS | pre-match | 1-30 | 31-60 | 61-90 | 90+ |", "|---|---|---|---|---|---|---|---|---|"]
    for name, s in r["inplay"].items():
        ph = s["by_phase"]
        lines.append(f"| {name} | {s['log_loss']:.4f} | {s['brier']:.4f} | {s['rps']:.4f} | "
                     + " | ".join(f"{ph[k]:.3f}" for k in ("pre-match", "1-30", "31-60", "61-90", "90+")) + " |")
    b = r["backtest"]
    lines += ["", "## Kick-off betting backtest (our Elo model vs. Bet365 prices)", "",
              f"- Bets placed: {b['bets']} of {b['matches']} matches (edge above {b['edge_threshold']:.0%})",
              f"- Return on investment: {b['roi']:+.1%} (95% CI {b['roi_ci'][0]:+.1%} to {b['roi_ci'][1]:+.1%})",
              f"- Closing-line value: {b['clv']:+.1%} (95% CI {b['clv_ci'][0]:+.1%} to {b['clv_ci'][1]:+.1%})", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
