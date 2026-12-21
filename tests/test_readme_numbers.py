"""Fails if the README headline table and results/ disagree, or if headline.json is stale."""
import json
import pathlib
import re

from autoclose.bench import headline

ROOT = pathlib.Path(__file__).resolve().parent.parent


def readme_table():
    rows = {}
    for line in (ROOT / "README.md").read_text().splitlines():
        m = re.match(r"^\|\s*(.+?)\s*\|\s*(.+?)\s*\|$", line)
        if m and not set(m.group(1)) <= set("-: "):
            rows[m.group(1)] = m.group(2)
    return rows


def test_headline_json_matches_results_json():
    res = json.loads((ROOT / "results" / "results.json").read_text())
    stored = json.loads((ROOT / "results" / "headline.json").read_text())
    assert headline(res) == stored


def test_readme_headline_matches_results():
    stored = json.loads((ROOT / "results" / "headline.json").read_text())
    table = readme_table()
    missing = [k for k in stored if k not in table]
    assert not missing, f"README is missing headline rows {missing}"
    wrong = {k: (table[k], v) for k, v in stored.items() if table[k] != v}
    assert not wrong, f"README differs from results {wrong}"


def test_readme_grid_and_curve_match_results():
    res = json.loads((ROOT / "results" / "results.json").read_text())
    text = (ROOT / "README.md").read_text()
    for g in res["budget_grid"]:
        row = f"| {g['budget']*100:.0f}% | {g['day1_oof_auto_close']*100:.1f}% | {g['day2_auto_close']*100:.1f}% | {g['day2_auto_close_dollars']*100:.1f}% | {g['day2_missed']} ({g['day2_missed_rate']*100:.1f}%) |"
        assert row in text, row
    for c in res["learning_curve_budget_5pct"]:
        row = f"| {c['labeled_alerts']:,} | {c['runs']} | {c['median_auto_close']*100:.1f}% | {c['median_missed_fraud']*100:.1f}% | {c['worst_missed_fraud']*100:.1f}% |"
        assert row in text, row


def test_readme_prose_numbers_match_results():
    res = json.loads((ROOT / "results" / "results.json").read_text())
    text = (ROOT / "README.md").read_text()
    s1 = res["stage1"]
    b = {round(r["budget"], 2): r for r in res["budgets"]}
    g = {round(x["budget"], 2): x for x in res["budget_grid"]}
    p = lambda x: f"{100 * x:.1f}%"
    expected = [
        f"from {s1['day1_alerts']:,} to {s1['day2_alerts']:,}",
        f"from {p(s1['day1_alert_precision'])} to {p(s1['day2_alert_precision'])}",
        f"({p(b[0.1]['day2_ci95']['missed_fraud_rate_count'][0])} to {p(b[0.1]['day2_ci95']['missed_fraud_rate_count'][1])})",
        f"suggested closing {p(b[0.01]['day1_oof']['auto_close_rate_count'])}",
        f"would have closed {p(b[0.01]['day2_oracle']['auto_close_rate_count'])}",
        f"closed {p(b[0.05]['day2_full_label_model']['auto_close_rate_count'])} at the 5% budget with {b[0.05]['day2_full_label_model']['missed_fraud']} misses",
        f"closing {p(g[0.04]['day2_auto_close'])} of alerts closed {p(g[0.04]['day2_auto_close_dollars'])} of alert dollars",
        f"it was {p(g[0.03]['day2_auto_close'])} of alerts and {p(g[0.03]['day2_auto_close_dollars'])} of dollars",
        f"clears {p(g[0.01]['day2_auto_close'])} of day-2 alerts",
        f"it clears {p(g[0.04]['day2_auto_close'])}",
        f"letting through about {p(g[0.04]['day2_missed_rate'])}",
    ]
    missing = [e for e in expected if e not in text]
    assert not missing, missing
