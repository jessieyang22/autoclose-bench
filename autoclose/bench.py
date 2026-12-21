"""Alert auto-close bench.

Question: if an agent learns from past analyst decisions on fraud alerts, what share of
the next day's alert queue can it close without human review, at a fixed budget of
missed fraud, and does a threshold set on yesterday's alerts hold on today's?

Setup (time split, no shuffling across days):
  day 1 = Time < 86400 s, day 2 = the rest.
  Stage 1 (stand-in for the rules engine that raises alerts): logistic regression trained
  on day 1, threshold set on day 1 out-of-fold scores to catch 90% of day-1 fraud.
  Stage 2 (the auto-closer): gradient boosting trained only on day-1 alerts, the items an
  analyst would have seen and labeled. Close threshold set on day-1 out-of-fold scores so
  that at most m of alerted fraud falls below it. Then applied unchanged to day 2.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .fetch_data import fetch

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES = ROOT / "results"
DAY = 86400
SEED = 0
STAGE1_RECALL = 0.90
BUDGETS = [0.01, 0.05, 0.10]
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]


def stage1_model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, alpha=10.0))


def stage2_model(seed=SEED):
    return HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=seed
    )


def oof_scores(make, X, y, seed=SEED, k=5):
    out = np.zeros(len(y))
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(X, y):
        m = make()
        m.fit(X[tr], y[tr])
        out[te] = m.predict_proba(X[te])[:, 1]
    return out


def recall_threshold(scores, y, recall):
    """Highest threshold whose score >= t still catches `recall` of positives."""
    pos = np.sort(scores[y == 1])
    k = int(np.floor((1 - recall) * len(pos)))
    return pos[k]


def close_threshold(scores, y, budget):
    """Highest t such that fraud with score < t is at most `budget` of alerted fraud."""
    pos = np.sort(scores[y == 1])
    k = int(np.floor(budget * len(pos)))  # number of fraud we may close
    return pos[k]  # closing score < pos[k] closes exactly the k lowest-scored fraud (ties aside)


def queue_metrics(scores, y, amt, t):
    close = scores < t
    fraud = y == 1
    return {
        "alerts": int(len(y)),
        "alert_fraud": int(fraud.sum()),
        "auto_close_rate_count": float(close.mean()),
        "auto_close_rate_dollars": float(amt[close].sum() / amt.sum()),
        "missed_fraud": int((close & fraud).sum()),
        "missed_fraud_rate_count": float((close & fraud).sum() / max(fraud.sum(), 1)),
        "missed_fraud_rate_dollars": float(amt[close & fraud].sum() / max(amt[fraud].sum(), 1e-9)),
        "escalated": int((~close).sum()),
        "escalated_precision": float(fraud[~close].mean()) if (~close).any() else float("nan"),
    }


def bootstrap(scores, y, amt, t, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    keys = ["auto_close_rate_count", "auto_close_rate_dollars", "missed_fraud_rate_count", "missed_fraud_rate_dollars"]
    draws = {k: [] for k in keys}
    idx = np.arange(len(y))
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        m = queue_metrics(scores[b], y[b], amt[b], t)
        for k in keys:
            draws[k].append(m[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in draws.items()}


def split(df):
    d1 = df[df["Time"] < DAY].reset_index(drop=True)
    d2 = df[df["Time"] >= DAY].reset_index(drop=True)
    return d1, d2


def run(df: pd.DataFrame | None = None, curve_seeds: int = 20, write: bool = True) -> dict:
    df = fetch() if df is None else df
    d1, d2 = split(df)
    X1, y1, a1 = d1[FEATURES].to_numpy(), d1["Class"].to_numpy(), d1["Amount"].to_numpy()
    X2, y2, a2 = d2[FEATURES].to_numpy(), d2["Class"].to_numpy(), d2["Amount"].to_numpy()

    # Stage 1: alert generator
    s1_oof = oof_scores(stage1_model, X1, y1)
    t1 = recall_threshold(s1_oof, y1, STAGE1_RECALL)
    m1 = stage1_model().fit(X1, y1)
    s1_day2 = m1.predict_proba(X2)[:, 1]
    alert1 = s1_oof >= t1
    alert2 = s1_day2 >= t1
    stage1 = {
        "day1_tx": int(len(y1)), "day2_tx": int(len(y2)),
        "day1_fraud": int(y1.sum()), "day2_fraud": int(y2.sum()),
        "day1_alerts": int(alert1.sum()), "day2_alerts": int(alert2.sum()),
        "day1_alert_rate": float(alert1.mean()), "day2_alert_rate": float(alert2.mean()),
        "day1_fraud_caught": float(y1[alert1].sum() / y1.sum()),
        "day2_fraud_caught": float(y2[alert2].sum() / y2.sum()),
        "day1_alert_precision": float(y1[alert1].mean()),
        "day2_alert_precision": float(y2[alert2].mean()),
    }

    # Stage 2: auto-closer trained only on day-1 alerts (analyst-labeled items)
    XA1, yA1, aA1 = X1[alert1], y1[alert1], a1[alert1]
    XA2, yA2, aA2 = X2[alert2], y2[alert2], a2[alert2]
    s2_oof = oof_scores(stage2_model, XA1, yA1)
    m2 = stage2_model().fit(XA1, yA1)
    s2_day2 = m2.predict_proba(XA2)[:, 1]

    # Comparison: auto-closer trained on every day-1 transaction (labels a team rarely has)
    m2_full = stage2_model().fit(X1, y1)
    s2_day2_full = m2_full.predict_proba(XA2)[:, 1]
    s2_oof_full_on_alerts = oof_scores(stage2_model, X1, y1)[alert1]

    budgets = []
    for b in BUDGETS:
        t = close_threshold(s2_oof, yA1, b)
        t_oracle = close_threshold(s2_day2, yA2, b)
        t_full = close_threshold(s2_oof_full_on_alerts, yA1, b)
        row = {
            "budget": b,
            "threshold": float(t),
            "day1_oof": queue_metrics(s2_oof, yA1, aA1, t),
            "day2": queue_metrics(s2_day2, yA2, aA2, t),
            "day2_ci95": bootstrap(s2_day2, yA2, aA2, t),
            "day2_oracle": queue_metrics(s2_day2, yA2, aA2, t_oracle),
            "day2_full_label_model": queue_metrics(s2_day2_full, yA2, aA2, t_full),
        }
        budgets.append(row)

    # Budget grid on day 2, to show where the auto-close rate falls off
    grid = []
    for b in [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]:
        t = close_threshold(s2_oof, yA1, b)
        q = queue_metrics(s2_day2, yA2, aA2, t)
        grid.append({"budget": b, "day1_oof_auto_close": queue_metrics(s2_oof, yA1, aA1, t)["auto_close_rate_count"],
                     "day2_auto_close": q["auto_close_rate_count"], "day2_auto_close_dollars": q["auto_close_rate_dollars"],
                     "day2_missed": q["missed_fraud"], "day2_missed_rate": q["missed_fraud_rate_count"]})

    # Learning curve: how many past analyst decisions before the closer is useful
    sizes = [250, 500, 1000, 2000, int(len(yA1))]
    curve = []
    rng = np.random.default_rng(SEED)
    for n in sizes:
        reps = 1 if n >= len(yA1) else curve_seeds
        rates, misses, ok = [], [], 0
        for r in range(reps):
            if n >= len(yA1):
                idx = np.arange(len(yA1))
            else:
                idx = rng.choice(len(yA1), n, replace=False)
                if yA1[idx].sum() < 10:
                    continue
            ok += 1
            Xs, ys = XA1[idx], yA1[idx]
            so = oof_scores(lambda: stage2_model(r), Xs, ys, seed=r)
            t = close_threshold(so, ys, 0.05)
            m = stage2_model(r).fit(Xs, ys)
            q = queue_metrics(m.predict_proba(XA2)[:, 1], yA2, aA2, t)
            rates.append(q["auto_close_rate_count"])
            misses.append(q["missed_fraud_rate_count"])
        curve.append({
            "labeled_alerts": n, "runs": ok,
            "median_auto_close": float(np.median(rates)),
            "median_missed_fraud": float(np.median(misses)),
            "worst_missed_fraud": float(np.max(misses)),
        })

    out = {"stage1": stage1, "budgets": budgets, "budget_grid": grid, "learning_curve_budget_5pct": curve}
    out["headline"] = headline(out)
    if write:
        RES.mkdir(exist_ok=True)
        (RES / "results.json").write_text(json.dumps(out, indent=2))
        (RES / "headline.json").write_text(json.dumps(out["headline"], indent=2))
        pd.DataFrame([
            {"budget": r["budget"], **{f"day2_{k}": v for k, v in r["day2"].items()}} for r in budgets
        ]).to_csv(RES / "budgets_day2.csv", index=False)
        pd.DataFrame(grid).to_csv(RES / "budget_grid.csv", index=False)
        pd.DataFrame(curve).to_csv(RES / "learning_curve.csv", index=False)
    return out


def pct(x):
    return f"{100 * x:.1f}%"


def headline(out) -> dict:
    s1 = out["stage1"]
    h = {
        "Day-1 transactions": f"{s1['day1_tx']:,}",
        "Day-2 transactions": f"{s1['day2_tx']:,}",
        "Day-2 alerts raised by stage 1": f"{s1['day2_alerts']:,}",
        "Day-2 fraud caught by stage 1": pct(s1["day2_fraud_caught"]),
        "Day-2 alert precision (share of alerts that are fraud)": pct(s1["day2_alert_precision"]),
    }
    for r in out["budgets"]:
        b = f"{int(round(r['budget'] * 100))}%"
        d2 = r["day2"]
        h[f"Budget {b}, day-2 auto-closed by count"] = pct(d2["auto_close_rate_count"])
        h[f"Budget {b}, day-2 auto-closed by dollars"] = pct(d2["auto_close_rate_dollars"])
        h[f"Budget {b}, day-2 alerted fraud missed (count)"] = f"{d2['missed_fraud']} of {d2['alert_fraud']} ({pct(d2['missed_fraud_rate_count'])})"
        h[f"Budget {b}, day-2 alerted fraud dollars missed"] = pct(d2["missed_fraud_rate_dollars"])
    return h


if __name__ == "__main__":
    o = run()
    for k, v in o["headline"].items():
        print(f"{k}: {v}")
    for c in o["learning_curve_budget_5pct"]:
        print(c)
