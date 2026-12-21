import numpy as np
import pandas as pd

from autoclose import bench


def test_close_threshold_respects_budget_on_fit_data():
    rng = np.random.default_rng(1)
    y = np.r_[np.ones(200), np.zeros(5000)].astype(int)
    s = np.r_[rng.uniform(0.2, 1, 200), rng.uniform(0, 0.5, 5000)]
    for b in [0.0, 0.01, 0.05, 0.1]:
        t = bench.close_threshold(s, y, b)
        missed = ((s < t) & (y == 1)).sum()
        assert missed <= int(np.floor(b * 200))


def test_recall_threshold_catches_target():
    rng = np.random.default_rng(2)
    y = np.r_[np.ones(100), np.zeros(1000)].astype(int)
    s = rng.uniform(size=1100)
    t = bench.recall_threshold(s, y, 0.9)
    assert ((s >= t) & (y == 1)).sum() >= 90


def test_queue_metrics_by_count_and_dollars():
    s = np.array([0.1, 0.2, 0.9, 0.95])
    y = np.array([0, 1, 1, 0])
    a = np.array([10.0, 30.0, 50.0, 10.0])
    m = bench.queue_metrics(s, y, a, 0.5)
    assert m["auto_close_rate_count"] == 0.5
    assert abs(m["auto_close_rate_dollars"] - 0.4) < 1e-12
    assert m["missed_fraud"] == 1
    assert abs(m["missed_fraud_rate_dollars"] - 30 / 80) < 1e-12


def test_time_split_has_no_overlap():
    df = pd.DataFrame({"Time": [0, 86399, 86400, 170000], "Class": [0, 1, 0, 1]})
    d1, d2 = bench.split(df)
    assert d1["Time"].max() < bench.DAY <= d2["Time"].min()
    assert len(d1) + len(d2) == len(df)


def test_end_to_end_on_synthetic_data():
    rng = np.random.default_rng(3)
    n = 30000
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=[f"V{i}" for i in range(1, 29)])
    y = (rng.uniform(size=n) < 0.02).astype(int)
    df.loc[y == 1, ["V1", "V2", "V3"]] += 2.5
    df["Amount"] = rng.gamma(2, 40, n)
    df["Time"] = np.sort(rng.uniform(0, 2 * bench.DAY, n))
    df["Class"] = y
    out = bench.run(df, curve_seeds=2, write=False)
    assert out["stage1"]["day1_fraud_caught"] >= 0.89
    for r in out["budgets"]:
        assert 0 <= r["day2"]["auto_close_rate_count"] <= 1
    assert set(out["headline"]) and all(isinstance(v, str) for v in out["headline"].values())
