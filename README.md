# autoclose-bench

If an agent learns from how analysts closed yesterday's fraud alerts, how much of today's alert queue can it close with no human review, and how much fraud slips through when it does?

This repo answers that on public card data. A first-stage model raises alerts, a second-stage "auto-closer" trained only on alerts an analyst would have labeled decides close or escalate, and every close threshold is set on day 1 and then applied unchanged to day 2. Results are reported by count and by dollars, and every number below is checked against the results files by a test.

## Why this exists

[GodHands](https://www.ycombinator.com/companies/godhands) (YC Fall 2026, San Francisco) builds agents for fraud, risk, and compliance teams that learn how analysts make decisions in the tools they already use and then handle similar alerts.

For any team buying that kind of agent, the next question is what the auto-close rate costs. So this repo measures the trade-off directly on public data. It looks at how the auto-close rate moves with the share of fraud you are willing to let through, whether a threshold set yesterday still holds today, and how many labeled alerts a closer needs to watch before it settles down. Card transactions are not trading risk alerts, so treat this as a public stand-in for the shape of the trade-off, not a test of anyone's product.

## Data

The ULB credit card fraud dataset (Dal Pozzolo, Caelen, Johnson, and Bontempi, 2015). 284,807 European card transactions over two days in September 2013, 492 of them fraud. Features are 28 PCA components plus `Amount` and `Time`. Pulled from [OpenML dataset 1597](https://www.openml.org/d/1597) and checked against OpenML's md5. The original release is under the Open Database License. The data is not committed to this repo. `autoclose/fetch_data.py` downloads it into `data/`.

## Setup

1. **Time split.** Day 1 is `Time` < 86,400 seconds and day 2 is everything after. Nothing from day 2 is used to fit or tune anything.
2. **Stage 1, the alert generator.** A logistic regression stands in for the rules engine. Its threshold is set on day-1 out-of-fold scores to catch 90% of day-1 fraud. Everything above the threshold becomes an alert.
3. **Stage 2, the auto-closer.** A gradient boosted tree model is trained only on day-1 alerts, because alerts are the only items an analyst labels. For a miss budget m, the close threshold is the highest score at which at most m of day-1 alerted fraud (out-of-fold) would have been closed.
4. **Day 2.** The same models and thresholds score day 2's alerts. "Missed" means alerted fraud the closer closed. Fraud stage 1 never alerted on is outside this test.

## Headline

| Metric | Value |
|---|---|
| Day-1 transactions | 144,786 |
| Day-2 transactions | 140,021 |
| Day-2 alerts raised by stage 1 | 7,027 |
| Day-2 fraud caught by stage 1 | 89.1% |
| Day-2 alert precision (share of alerts that are fraud) | 2.7% |
| Budget 1%, day-2 auto-closed by count | 25.8% |
| Budget 1%, day-2 auto-closed by dollars | 17.7% |
| Budget 1%, day-2 alerted fraud missed (count) | 0 of 188 (0.0%) |
| Budget 1%, day-2 alerted fraud dollars missed | 0.0% |
| Budget 5%, day-2 auto-closed by count | 95.7% |
| Budget 5%, day-2 auto-closed by dollars | 93.2% |
| Budget 5%, day-2 alerted fraud missed (count) | 14 of 188 (7.4%) |
| Budget 5%, day-2 alerted fraud dollars missed | 9.1% |
| Budget 10%, day-2 auto-closed by count | 97.1% |
| Budget 10%, day-2 auto-closed by dollars | 94.4% |
| Budget 10%, day-2 alerted fraud missed (count) | 29 of 188 (15.4%) |
| Budget 10%, day-2 alerted fraud dollars missed | 13.9% |

What stands out

- **The auto-close rate climbs fast between a 1% and a 4% miss budget.** With a 1% miss budget the closer clears 25.8% of day-2 alerts. With a 4% budget it clears 92.6%. Nearly all the gain comes from giving up a handful of fraud cases that look like ordinary alerts. On this data, closing more than 90% of alerts meant letting through about 7.4% of alerted fraud.
- **Yesterday's threshold drifted on loose budgets.** Day-2 alert volume rose from 5,264 to 7,027 and alert precision fell from 4.8% to 2.7%. A threshold tuned to miss 5% of fraud on day 1 missed 7.4% on day 2. One tuned to miss 10% missed 15.4%, and the bootstrap 95% interval for that miss rate (10.5% to 20.8%) sits above the budget.
- **On tight budgets the drift went the safe way.** At a 1% budget, day 1 out-of-fold suggested closing 50.0% of alerts, but day 2 closed only 25.8%, with zero fraud missed. Setting that threshold on day 2 itself (an oracle you can't have live) would have closed 44.3%.
- **Dollars close slower than counts.** At every budget, the share of alert dollars auto-closed trails the share of alerts. At a 4% budget, closing 92.6% of alerts closed 90.4% of alert dollars. At 3%, it was 85.3% of alerts and 78.7% of dollars.
- **The closer settles fast on volume, slowly on misses.** With 250 labeled alerts, the median auto-close rate at a 5% budget was already 91.3%. But the worst of 16 runs missed 22.9% of alerted fraud. With 1,000 to 2,000 labels the median miss rate was 6.6% to 7.7%, and the worst runs still missed 14.9% to 18.6%.
- **Labels outside the queue barely help.** Training the closer on every day-1 transaction (labels a real team rarely has) closed 93.8% at the 5% budget with 15 misses, close to the alert-only closer's 95.7% with 14.

## Miss budget grid

Close thresholds are set on day-1 out-of-fold scores. Day-2 columns apply them unchanged. Missed counts are out of 188 day-2 alerted fraud cases.

| Budget | Day-1 auto-close (out-of-fold) | Day-2 auto-close | Day-2 auto-close by dollars | Day-2 fraud missed |
|---|---|---|---|---|
| 0% | 18.5% | 9.7% | 5.7% | 0 (0.0%) |
| 1% | 50.0% | 25.8% | 17.7% | 0 (0.0%) |
| 2% | 88.5% | 72.8% | 64.8% | 6 (3.2%) |
| 3% | 92.4% | 85.3% | 78.7% | 9 (4.8%) |
| 4% | 94.0% | 92.6% | 90.4% | 14 (7.4%) |
| 5% | 94.8% | 95.7% | 93.2% | 14 (7.4%) |
| 6% | 94.9% | 95.9% | 93.3% | 14 (7.4%) |
| 8% | 95.4% | 97.1% | 94.3% | 26 (13.8%) |
| 10% | 95.5% | 97.1% | 94.4% | 29 (15.4%) |

## How many analyst decisions it needs

Random subsets of day-1 alerts at a 5% budget, scored on all of day 2. Subsets with fewer than 10 fraud cases are skipped, which is why 250 has 16 runs.

| Labeled alerts | Runs | Median day-2 auto-close | Median day-2 fraud missed | Worst day-2 fraud missed |
|---|---|---|---|---|
| 250 | 16 | 91.3% | 9.6% | 22.9% |
| 500 | 20 | 94.4% | 9.6% | 25.0% |
| 1,000 | 20 | 90.5% | 6.6% | 14.9% |
| 2,000 | 20 | 93.5% | 7.7% | 18.6% |
| 5,264 | 1 | 95.7% | 7.4% | 7.4% |

## What I'd take from it

- Report auto-close rate next to the miss rate at the same threshold, and by dollars too.
- Re-check the close threshold against fresh labeled escalations every day. The drift here came from one day to the next.
- Keep a small random sample of auto-closed alerts going to humans. Two days of data is enough to show the miss rate moving by half its budget.

## Run it

```
/opt/homebrew/bin/python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m autoclose.fetch_data   # about 150 MB from OpenML, md5 checked, cached in data/
.venv/bin/python -m autoclose.bench        # about 6 minutes on a laptop, writes results/
.venv/bin/python -m pytest -q              # logic tests plus README-vs-results check
```

Outputs are `results/results.json` (everything, including bootstrap intervals, the day-2 oracle, and the full-label comparison), `results/headline.json`, `results/budget_grid.csv`, `results/budgets_day2.csv`, and `results/learning_curve.csv`.

## Limits

- Two days of one European card issuer from 2013. Real alert queues, especially trading risk and AML alerts, have different features and far more categories of alert.
- The PCA features hide what each signal means, so there is no way to say which kinds of fraud the closer misses.
- Stage 1 is a model, not a real rules engine. A rules engine would produce a different alert mix.
- With 188 alerted fraud cases on day 2, one fraud case is about 0.5 points of miss rate. The bootstrap intervals in `results/results.json` are wide for that reason.
- Labels here are confirmed fraud, which is cleaner than analyst dispositions in practice.

## License

Code is MIT. The dataset is not included. See the Data section for its source and license.
