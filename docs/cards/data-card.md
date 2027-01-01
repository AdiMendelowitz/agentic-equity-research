# Data card

This card describes the files in `docs/data`, in the spirit of Datasheets for Datasets (Gebru et al.). It is a research demonstration and not investment advice.

## At a glance

| Provenance | What a reader can inspect | What a reader can replay | What a reader cannot verify |
| --- | --- | --- | --- |
| Synthetic control (`detection_curve*.csv`, `exploratory_zero_signal_v3.csv`) | Every seed and signal strength, row by row | Control version 3 and the exploratory diagnostic, with `uv run python docs/report/reproduce.py` | That the control version 2 pilot matches the current code, which differs in all 60 rows |
| Public aggregate CSVs (`eval_*`, `run_history.csv`, `llm_usage.jsonl`) | Whole-sample counts, with SHA-256 values pinned in tests | The figures and the report page, rebuilt from these files | That the counts match the private store they were extracted from |
| Private raw inputs (briefs, outcomes, call-to-price pairing) | Nothing, because none of it is published | Nothing | The scoring itself, which the public build does not rerun |

<details>
<summary>1. The files in <code>docs/data</code>, one row each, except ten <code>bench_*</code> and six <code>eval_*</code> files</summary>

## Contents of `docs/data`

| File | Rows (excluding header) | Holds |
| --- | --- | --- |
| `eval_sample.csv` | 5 | Sample counts as metric and value pairs: ticker-days, tickers, first and last brief month, resolved rows |
| `eval_recommendation.csv` | 4 | Rows, resolved rows and correct calls for each recommendation |
| `eval_calibration.csv` | 6 | Resolved and correct counts by conviction bin |
| `eval_ml_gate.csv` | 7 | Rows, skipped rows, resolved and correct ML predictions by bin of mean cross-validation F1. A skipped row is binned by the mean F1 of the selected model, the one the gate checked. A predicted row is binned by the mean F1 stored with it, which is the LightGBM member's for predictions recorded with the two-model ensemble and the selected model's for earlier ones |
| `eval_backtest_sharpe.csv` | 6 | Row counts by Sharpe-ratio bin from the private backtesting step; row unit and window not recorded in the public tree |
| `run_history.csv` | 29 | Run date, outcome and exit code of scheduled runs; 22 completed with exit code 0, 2 completed with a non-zero code and 5 left no end line. These 7 wrote no usage record |
| `llm_usage.jsonl` | 33 | One usage record per run, with call and token totals and a breakdown by provider and model. 22 records hold calls, and they are the 22 runs that completed with exit code 0. The other 11 are weekend records with no calls, which the run history does not list |
| `detection_curve_run1.csv` | 15 | The first control run, kept on record as a failed design |
| `detection_curve.csv` | 60 | Control version 2, 20 seeds at each of three signal strengths |
| `detection_curve_v3.csv` | 138 | Pre-registered control version 3, 46 seeds at each of three signal strengths |
| `exploratory_zero_signal_v3.csv` | 14 | Summary of an exploratory diagnostic at zero signal, as metric and value pairs |
| `panel_universes.csv` | 1,120 | Panel bench, one row per cell, arm and synthetic universe: log loss, Brier score, AUC, mean probability, up-rate, training and out-of-fold loss |
| `panel_tests.csv` | 9 | The registered comparisons, the guard and the real-price answers, with intervals and p-values |
| `panel_null_check.csv` | 7 | The leakage check, one row per arm |
| `panel_adoption.csv` | 4 | What follows from the answers by the rules of the design |
| `panel_switch.csv` | 320 | The cell whose signal stops halfway, before and after the stop |
| `panel_policies.csv` | 420 | Share of calls made and error rate under three ways of abstaining |
| `panel_reliability.csv` | 560 | Mean probability and up-rate by probability bin, per cell and arm |
| `panel_real_blocks.csv` | 294 | Real prices from 2023 to April 2026: loss per arm and block of 20 sessions. No price is published |
| `panel_real_bands.csv` | 18 | The same prices: mean probability and up-rate by probability band |
| `panel_real_reversal.csv` | 32 | The same prices: rank correlation of last week and next week, one row per block with rough days |
| `panel_real_summary.csv` | 7 | The same prices: totals per arm |
| `explore_real_models.csv` | 4 | Exploratory, real prices from mid-2018 to 2022: gain of the released model and three pooled versions over the past up-rate |
| `explore_real_bands.csv` | 6 | Exploratory, the same prices: how often prices rose by stated probability of the released model |
| `explore_price_level.csv` | 30 | Exploratory: histogram of the correlation between price level and next return, real order and shuffled |
| `explore_signal_years.csv` | 45 | Exploratory: rank correlation of five signals with the next return, by period |
| `explore_rough_markets.csv` | 12 | Exploratory: the reversal signal by fifth of volatility and by year |
| `explore_drift.csv` | 126 | Exploratory: strength and drift of each feature, real order and shuffled. `CCI_20_0.015` is the released column under both kinds |
| `explore_breadth.csv` | 124 | Exploratory, 2026 prices: share of names that rose over the next five sessions, by start session |
| `explore_certainty.csv` | 6 | Exploratory: recorded raw model probabilities in bands, and how often the price rose |
| `explore_memory.csv` | 23 | Exploratory, synthetic data: training and new-row loss by number of trees and rows |

The control files carry one row per seed and signal strength. Version 3 records the signal, seed, whether the gate passed, the model used, the cross-validation F1 mean and standard deviation, balanced accuracy of the two-model ensemble, scored on every seed whether or not the gate passed, and of the oracle, the holdout Brier score of the ensemble, the majority-class accuracy, the label base rate and the number of out-of-sample rows. One row of `detection_curve_v3.csv` was corrected on 22 November 2026 (package version 0.1.5); the correction and the specification it leaves frozen are described in `docs/prereg/control-v3-deviations.md`, which sits beside `docs/prereg/control-v3.md` and is not a data file.

</details>

## Unit of analysis

The unit is the ticker-day, meaning one brief per ticker and day. The [evaluation page](../evaluation.md) reports 2,321 ticker-days across 51 tickers. Of these, 749 were actionable calls (BUY, SELL or AVOID) and 629 of those were resolved against a five-day forward return; HOLD days carry no scored outcome.

The universe is 50 widely followed US-listed names adopted by the author in the predecessor private project, plus SolarEdge (SEDG) added by the author. The selection date was not recorded. The list was chosen with knowledge of market attention at the time, so results speak for these names only.

The ML gate file `eval_ml_gate.csv` holds 2,112 rows against 2,321 ticker-days. Rows with no ML record are not in `eval_ml_gate.csv`, which is why 209 ticker-days have no ML gate row; the public tree does not show why those days carry no ML record. Each line of the file is a bin of mean cross-validation F1, and its `n_rows` column counts ticker-days: one row is one ticker-day with an ML record, counted once by its first run.

On 17 November 2026 the evaluation aggregates were corrected. The figures first published on 9 November counted same-day reruns as separate calls. Of the 2,609 rows first published, 288 were second or later runs of a ticker-day already in the store. All figures on recorded output now count one decision per ticker-day and keep the first run of each day. The scored cohort moved from 342 correct of 707 to 314 of 629. Since version 0.2.0 the evaluation store accepts one write per ticker-day.

## Provenance

The `eval_*` files are published aggregates of recorded pipeline output. Recorded calls are scored by direction at zero over five days by `src/aer/evaluation/weekly_scorer.py`. The frozen scoring definition for synthetic demo output is in `src/aer/evaluation/spec.py`, and the published aggregates were not re-scored with its rules.

The control files are synthetic. They are written by scripts in `docs/report`:

- `run_control.py` writes `detection_curve.csv`.
- `run_control_v3.py` writes `detection_curve_v3.csv`.
- `explore_zero_signal_v3.py` with `--write` writes `exploratory_zero_signal_v3.csv`.
- `tools/panel_bench.py` writes the `panel_*` files. `docs/report/reproduce.py` rebuilds the answers among them from the tables of runs. The `panel_real_*` files come from daily prices that are not published.
- The `explore_*` files are aggregates of the looks listed in [the looks log](../panel-bench/looks.md). They are not regenerable from the public tree.
- `power_v3.py` reads `detection_curve.csv` for standard deviations and prints the seed count.

`detection_curve.csv` is the control version 2 pilot, run on 10 November 2026, and it reproduces byte for byte from the development code of that day, with no single-class cross-validation fold, but not from the current code, while `power_v3.py` reads the committed file, so the pre-registered seed count does not depend on a rerun. `eval_backtest_sharpe.csv` is written by a private backtesting step; the row unit, the window and the bin edges are not recorded in the public tree, and the walk-forward module, where issue #34 was fixed, does not feed it. The public tree cannot rebuild it.

Each control injects a known signal into synthetic prices, with 1,500 sessions per seed. Seed counts and arithmetic for detectable effects are in `src/aer/evaluation/power.py` and `docs/report/power_v3.py`.

`docs/report/traceability.json` lists, for each figure under `docs/img`, its data files, producing function, regeneration command, pinning test and report section.

## Synthetic and real

The control data are synthetic. The evaluation aggregates were scored on real recorded output. The offline demo (`uv run aer-demo`) uses synthetic prices and no real company.

## What is deliberately absent

No real evaluation observation is published at row level. The evaluation aggregates carry no ticker, week or date dimension. Synthetic control rows and run dates are published. See "Limits" on the [evaluation page](../evaluation.md#limits).

## Known issues

Open limitations are tracked as public issues with the `known-limitation` label: https://github.com/AdiMendelowitz/agentic-equity-research/issues?q=label%3Aknown-limitation

The "Limits" section of the [evaluation page](../evaluation.md#limits) lists further caveats, including small samples (629 resolved calls and 120 resolved ML predictions) and the fact that the recorded ML accuracy and the training target are not the same quantity.

## Licence

The repository is released under the MIT licence (`LICENSE`, copyright Adi Mendelowitz). The repository is a demonstration and is not investment advice.

## Rebuilding

From the repository root:

```bash
uv sync --extra dev
uv run python docs/report/build_figures.py
uv run python docs/report/build_report.py --out site
uv run python docs/report/reproduce.py
```

`build_figures.py` regenerates the figures from `docs/data`, and `build_report.py` computes every number on the report page from a file there, except the counts in the correction note and its table, the figures in the control version 3 correction paragraph and the assumed design effects, which are literals in `build_report.py`, together with the timeline dates (10 November 2026, 15 November 2026 and 22 November 2026) and the caption's "46 seeds per signal strength", and records an input hash in the footer. `reproduce.py` re-runs the pre-registered control, the exploratory diagnostic and the figure script and compares their output with the committed files, the figures after normalising the sign of zero and hashed element ids, and compares the built page with `docs/report/page_snapshot.html` after masking the commit and the Python version in its footer. A data or wording change therefore needs a deliberate update of that snapshot. Each other file in `docs/data` prints `SKIPPED (built outside this repository)`. It then prints `RESULT: REPRODUCED` or `RESULT: DIFFERS`.
