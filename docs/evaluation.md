# Evaluation

This page holds the evidence behind the README: the out-of-sample results, the control that checks whether the harness can find a signal, what the recorded calls show and every known limit. [Back to the README](../README.md).

The report is rebuilt from `docs/data` on every push by its own workflow, with the hash of each input in its footer.

## Results at a glance

**Out-of-sample evaluation, version 0.4.0.** *Exploratory evaluation: one out-of-sample block, reported as bounds and descriptives; no hypothesis test is reported for this fold.*

- Over 196 eligible called rows the row 1 mean of the date-centred score is 0.0106. At D = 1, means above 0.0456 are ruled out at 95 percent under that D; at D = 10, means above 0.1213 are. These limits are sensitivity ranges under an assumed design effect and a normal approximation; with one block, their coverage has not been established.
- The calls were right on 101 of 196 rows (0.515). A rule that always says down was right on 118 (0.602), and a class-matched random caller is expected to be right on 111.7 (0.570).
- The calls said up on 31 rows (0.158), while 78 outcomes were up (0.398).
- The gate's Brier skill against the base rate is -1.12 over 18 rows.

**Pooled ML model, version 0.5.0.** *Registered test, fixed by a public digest before its results.* On real prices from 2023 to April 2026, `panel-v1` had a log loss 0.1071 lower than the released blend's and 0.0013 higher than a constant's. It failed the guard with no signal planted, so it is [not recommended](#panel-model-bench).

On the development sample:

- **No measurable edge on recorded output.** 314 of 629 resolved calls were correct (0.499, 95% Wilson interval 0.460 to 0.538, assuming independent calls), counting one decision per ticker and day, and detecting 0.55 against 0.50 would need about 780 independent calls under a two-sided test at the 5% level with 80% power. A rule that always says down scores 350 of 629 (0.556) on the same calls, which describes this one period and is not a tested comparison. These figures are aggregates extracted from the private development store and cannot be regenerated from this repository, while the control, the power calculation and every interval are computed here. They were corrected on 17 November 2026, and the correction note is under "What the evaluation found".

## Does the harness detect a signal that exists?

A null result means little unless the harness can find a signal when one is there. The control injects a signal of strength s into synthetic prices (1,500 sessions per seed) and scores balanced accuracy, whose expected value without skill is 0.50 at any class balance.

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/detection_curve_v3.dark.svg">
  <img src="img/detection_curve_v3.svg" alt="Control version 3 balanced accuracy by signal strength, with per-seed points, intervals and the pre-registered margin" width="720">
</picture></p>

The current control, version 3, is pre-registered. It scores the two-model ensemble on 46 fresh seeds per strength, on every seed whether or not the gate passed, so it measures the estimator and not the system with abstention. Its specification, `docs/prereg/control-v3.md`, was released in a public commit and hashed in [issue 1](https://github.com/AdiMendelowitz/agentic-equity-research/issues/1) before the first public commit of the results; the seed count comes from a power calculation for a margin of 0.03. Correction, 22 November 2026 (package version 0.1.5): one cross-validation fold in one cell (signal 0.6, seed 1008) was scored 1.0 because its true labels and predictions were all one class; the row is corrected and no verdict, table, figure or number here changes, as recorded in `docs/prereg/control-v3-deviations.md`.

| Signal strength s | Ensemble balanced accuracy, every seed | Pre-registered test | Verdict | Gate passed |
| --- | --- | --- | --- | --- |
| 0.0 | 0.516 | 90% interval 0.510 to 0.522 inside 0.47 to 0.53 | equivalent to 0.50 within 0.03: met | 4 of 46 seeds |
| 0.3 | 0.530 | one-sided 95% lower bound 0.519 (not adjusted for multiple comparisons), Holm-adjusted p below 0.001 | above 0.50: met | 5 of 46 seeds |
| 0.6 | 0.565 | one-sided 95% lower bound 0.547 (not adjusted for multiple comparisons), Holm-adjusted p below 0.001 | above 0.50: met | 11 of 46 seeds |

A rule that thresholds the true conditional mean stays 0.104 and 0.145 ahead at s = 0.3 and 0.6. At zero signal the model is inside the margin but slightly above 0.50; the report page carries an exploratory analysis of that excess, whose cause is not identified. The figure above draws 90% t intervals, which are the two-sided form of the one-sided 5% bounds, and the side-by-side block on the report page draws 95% t intervals, so the two show different bounds for the same mean. The command is `uv run python docs/report/run_control_v3.py`.

<details>
<summary>Earlier versions of the control (1 and 2)</summary>

Version 2 used 20 seeds per strength. The model is one uncalibrated classifier per seed, chosen by the gate's cross-validation between LightGBM and logistic regression, with logistic regression when the gate abstains. The deployed calibrated ensemble is not what this measures. Model figures cover all 20 seeds.

```mermaid
flowchart TD
    accTitle: Control version 2 design
    accDescr: A generator with an injected signal feeds synthetic prices, features and labels into one classifier per seed, whose balanced accuracy is compared with an oracle and an analytic ceiling against five expectations fixed before the run.
    gen([Generator, injected signal s, 20 seeds]) --> prices[Synthetic prices, 1,500 sessions]
    prices --> feats[Features and five-day labels]
    feats --> split[Chronological split, last 20% held out after a purge gap]
    split --> clf[One classifier per seed]
    gen --> oracle[Oracle on the true conditional mean]
    gen --> ceiling[Analytic ceiling]
    clf --> balacc[Balanced accuracy]
    oracle --> balacc
    balacc --> expect([Five expectations, fixed before the run])
    ceiling --> expect
    classDef gen fill:#FFFFFF,stroke:#111111,stroke-width:1.5px,color:#111111
    classDef data fill:#FFFFFF,stroke:#111111,stroke-width:1.5px,color:#111111
    classDef model fill:#FFFFFF,stroke:#111111,stroke-width:1.5px,color:#111111
    classDef ref fill:#FFFFFF,stroke:#111111,stroke-width:1.5px,color:#111111
    classDef verdict fill:#FFFFFF,stroke:#111111,stroke-width:1.5px,color:#111111
    class gen gen
    class prices,feats,split data
    class clf model
    class oracle,ceiling ref
    class balacc,expect verdict
```

Five expectations, defined in `src/aer/demo/control.py`, were written down before the run in the private development history, and all five were met. They check the oracle against the ceiling, that the zero-signal interval contains 0.50, that the interval at 0.6 lies above 0.50, that accuracy rises with s, and that at each signal strength the model's mean does not exceed the oracle's mean by more than the model's interval half-width. They are checks on one run, not five independent confirmations.

| Signal strength s | Model balanced accuracy (95% normal interval, multiplier 1.96; the report page table uses t intervals) | Oracle balanced accuracy | Analytic ceiling | Gate predicted |
| --- | --- | --- | --- | --- |
| 0.0 | 0.481 (0.459 to 0.502) | 0.500 | 0.500 | 4 of 20 seeds |
| 0.3 | 0.531 (0.506 to 0.555) | 0.621 | 0.641 | 4 of 20 seeds |
| 0.6 | 0.574 (0.548 to 0.600) | 0.702 | 0.717 | 6 of 20 seeds |

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/detection_curve.dark.svg">
  <img src="img/detection_curve.svg" alt="Control version 2, model and oracle balanced accuracy against signal strength, with ceiling and 0.50 line" width="680">
</picture></p>

The negative control was met narrowly. At zero signal the upper bound of the interval is only 0.002 above 0.50, and the mean sits below 0.50; the interval includes 0.50, which does not make the model equivalent to chance. At s = 0.6 the model's margin over chance is 0.074, against 0.202 for the oracle. The gate fired in 20%, 20% and 30% of seeds as the signal grew, and the paired comparison on the report page found no clear change in how often it passed.

The first run failed as a design and stays on record in `docs/data/detection_curve_run1.csv`. Its injected signal fed back on itself, which turned the strongest setting into a runaway trend, and raw accuracy tracked the label base rate. Version 2 removed the feedback and switched to balanced accuracy. The run of 10 November 2026 predates version 0.1.3, and version 3 supersedes it. The command is `uv run python docs/report/run_control.py`, which writes over the committed `docs/data/detection_curve.csv`, so restore that file with git after a run; the committed file is the run of 10 November 2026, which reproduces from the code of that day but not from the current code, whose replay differs in all 60 rows (`docs/prereg/control-v3-deviations.md`).

</details>

### Passing the gate did not mark the better models

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/gate_pass_vs_refuse.dark.svg">
  <img src="img/gate_pass_vs_refuse.svg" alt="Accuracy on new data of control fits the gate passed and of those it refused, at three signal strengths" width="860">
</picture></p>

**What to look for.** Green should sit to the right of grey at every strength. The two overlap throughout, and at the strong signal the refused fits average 0.567 against 0.560 for the passed ones.

**Why it matters.** The gate refuses most noise, but in this control its score does not rank models by how well they do later. The rank correlation is 0.01, with a 95% interval of -0.20 to 0.23. Only 20 fits passed, so a modest effect could be missed. This chart is exploratory and is no part of the pre-registered test above.

### One model in four gives the same answer every day

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/stuck_fits.dark.svg">
  <img src="img/stuck_fits.svg" alt="Histogram of accuracy on new data for all 138 control fits, with a spike of 37 fits at exactly 50%" width="860">
</picture></p>

**What to look for.** Look for a spike where a smooth hill should be. 37 of 138 fits score exactly 50%, which is where a model lands when it says "up" every day or "down" every day.

**Why it matters.** An average blends these stuck models with working ones and makes the method look evenly weak. At the strong signal the average rises from 0.565 to 0.586 without them. That second number describes the problem and is not a result, since the stuck fits were picked out after the fact.

## What the evaluation found

### Out-of-sample fold, version 0.4.0

*Exploratory evaluation: one out-of-sample block, reported as bounds and descriptives; no hypothesis test is reported for this fold.*

The contract's bytes were final on 2026-12-17 at 13:50 UTC and the out-of-sample rows were first opened on 2026-12-19 at 13:19:43 UTC, both maintainer-reported and not independently verifiable; the digest was posted publicly at 16:59:19 UTC that day in [issue 52](https://github.com/AdiMendelowitz/agentic-equity-research/issues/52). This is a privately specified evaluation plan with post-read public disclosure, not a publicly timestamped preregistration. The public issue documents when the digest was posted, not when the plan was final or when the rows were first opened.

**Verify it yourself.** The contract is [docs/prereg/eval-contract-v1.md](prereg/eval-contract-v1.md), sha256 `763f3f3b0c501cb8c5f97cd7d8f954fea287b751994ffefb0e2139c547855576`. This prints it:

```
uv run python -c "import hashlib;print(hashlib.sha256(open('docs/prereg/eval-contract-v1.md','rb').read()).hexdigest())"
```

From a fresh clone, the public build regenerates every figure and the report from the published aggregate CSVs, whose SHA-256 values are pinned in tests. It does not rerun the scoring or check the call-to-price pairing, whose inputs are private.

To run that check on a release, clone the tag and regenerate everything in one command; the last line it prints is `RESULT: REPRODUCED` when every figure, row and the report page match the committed ones.

```powershell
powershell -NoProfile -File tools\fresh_reproduce.ps1 -Repo https://github.com/AdiMendelowitz/agentic-equity-research.git -Ref v0.4.1
```

> **What this evaluation supports**
> - Statements about these names over this one period: the date-centred score is close to zero and its upper limits are published for each assumed design effect.
> - No claim of skill and no claim of its absence, because one block allows no hypothesis test.
> - No trading result and no advice.
> - A later study under its own contract is the only route to a confirmatory test.

### Later confirmatory study

The contract reads a later confirmatory study only when its new rows span at least 20 blocks of 20 sessions, number at least 2,349 eligible calls, and span at least K blocks. At an assumed 26 resolved calls a week (an assumption of this paragraph, not of the contract) that takes about 90 weeks; at 13, about 181. The study ends only when all three conditions hold; 20 blocks of 20 sessions are 400 sessions, about 80 weeks, whatever the call rate.

### Development sample

The evaluation found no measurable edge. The unit is the ticker-day, one brief per ticker and day. Of 2,321 ticker-days across 51 tickers, 629 were resolved against a five-day forward return, and 314 of those were correct, an accuracy on resolved actionable calls of 0.499 (95% Wilson interval 0.460 to 0.538). That interval contains 0.50. None of the 1,572 HOLD briefs received a scored correctness outcome, and 120 other briefs were not resolved, so this figure describes the resolved calls only.

```mermaid
flowchart TD
    accTitle: Development sample accounting
    accDescr: Of 2,321 briefs, 1,572 are HOLD with no scored outcome, 749 are BUY, SELL or AVOID, of which 120 are unresolved and 629 are resolved, with 314 correct and 315 incorrect.
    briefs[(2,321 briefs, one per ticker-day)] --> hold([1,572 HOLD, no scored outcome])
    briefs --> actionable[749 BUY, SELL or AVOID]
    actionable --> unresolved([120 not resolved])
    actionable --> resolved[629 resolved against a five-day return]
    resolved --> correct([314 correct, 0.499])
    resolved --> incorrect([315 incorrect])
    classDef total fill:#FFFFFF,stroke:#111111,stroke-width:1.5px,color:#111111
    classDef out fill:#FFFFFF,stroke:#111111,stroke-width:1.5px,color:#111111
    classDef scored fill:#FFFFFF,stroke:#111111,stroke-width:1.5px,color:#111111
    classDef good fill:#FFFFFF,stroke:#111111,stroke-width:1.5px,color:#111111
    classDef bad fill:#FFFFFF,stroke:#D10A11,stroke-width:1.5px,color:#111111
    class briefs,actionable total
    class hold,unresolved out
    class resolved scored
    class correct good
    class incorrect bad
```

**Correction, 17 November 2026.** The aggregates first published on 9 November counted same-day reruns of the pipeline as separate calls. Of the 2,609 rows first published, 288 were second or later runs of a ticker-day already in the store. The 78 of them that were resolved calls had been scored against the same five-day outcome as the first run, so they were not independent observations. Every figure on recorded output on this page, in the README and on the report page now counts one decision per ticker-day and keeps the first run of each day. The scored cohort moved from 342 correct of 707 (0.484) to 314 of 629 (0.499), and the resolved ML predictions from 74 correct of 145 to 64 of 120. Keeping the last run of each day instead gives the same 314 of 629, and 63 of 121 for the ML predictions. Under each counting rule, recorded accuracy stays close to 0.50. The cause was evaluation writes without a run identifier. Since version 0.2.0 the store accepts one write per ticker-day, and the first run of a day is the one kept.

From version 0.2.0 the evaluation store enforces the same rule when it writes. Each row carries the identifier of the pipeline run that wrote it, a second write for a ticker-day keeps the first row and is logged, and a store that already holds more than one row for a ticker-day is refused until an explicit clean-up step keeps the first row of each day. No published figure changes.

Detecting a hit rate of 0.55 against 0.50 with 80% power at a two-sided 5% level needs about 780 independent resolved calls (783 by `src/aer/evaluation/power.py`). The sample has 629, and overlapping five-day windows make the independent count lower. The published evaluation could not distinguish a small edge from none.

<details>
<summary>Results by recommendation and ML gate (descriptive only)</summary>

By recommendation, BUY scored 104 of 244 (0.426), SELL 107 of 217 (0.493) and AVOID 103 of 168 (0.613). None of the 1,572 HOLD rows has a scored outcome. The ML gate predicted on 139 of 2,112 rows, and 64 of the 120 resolved predictions were correct (0.533, 95% Wilson interval 0.444 to 0.620); those recorded predictions carry the LightGBM member's direction, or the selected model's for any recorded before the two-model ensemble was added, while the control scores the calibrated ensemble.

</details>

### Being surer did not make it more often right

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/calibration.dark.svg">
  <img src="img/calibration.svg" alt="Share of calls that were right at conviction 0.6, 0.7 and 0.8 with 95% intervals, against the coin-flip line" width="860">
</picture></p>

**What to look for.** The dots should climb from left to right. They go up and then down, and the calls rated 0.8 were right on 19 of 48.

**Why it matters.** A confidence score is useful only if a higher one means more. With 92% of calls rated 0.6 or 0.7, this one also barely separates calls from each other. The last interval is wide, from 27% to 54%.

### Three data faults disappeared and one did not

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/data_faults.dark.svg">
  <img src="img/data_faults.svg" alt="Share of stored rows with each of four data faults, in the development store and in the later block" width="860">
</picture></p>

**What to look for.** Read each line from its grey dot to its coloured one. The three green lines end at zero. The red one goes the wrong way: rows that never got a usable outcome went from 11% to 14%, and 200 more rows of the later block were still waiting for theirs.

**Why it matters.** Results rest on the rows that survive, so the reader should see what was lost. If the missing outcomes are not random, they can tilt every hit rate on this page.

## Synthetic ML bench

Release 0.4.7 ran a bench of the ML layer on synthetic prices: 20 universes of 25 tickers in each of five cells, with no signal, a signal of strength 0.3 or 0.6 in every ticker, or twice that strength in 12 of the 25 tickers and none in the rest. The arms are B0, the past-only up-rate; B1, logistic regression on `ROC_10` alone; B2, class-balanced logistic regression on all features, raw; B3, calibrated LightGBM per ticker; B4, the blend refitted on every labelled row; B5, pooled calibrated LightGBM; and B6, pooled raw logistic regression. The [design](bench/design-v1.md) was fixed and its manifest digest posted on [issue 55](https://github.com/AdiMendelowitz/agentic-equity-research/issues/55) before the run, and [deviations](bench/deviations.md) records how the run went. The per-universe tables are the `docs/data/bench_*.csv` files, and the frozen analysis code draws the four figures below from them.

<!-- BENCH-PROSE START -->
These results were obtained on synthetic panels with a known signal, under the design hashed in issue 55 before any result existed.

**Null check, read first.** At signal 0, no arm beat the past-only up-rate significantly by more than the tolerance fixed in the design (smallest Holm-adjusted p 1.000), so the registered leakage check did not fail and the comparisons below can be read.

**P1.** Does refitting on every labelled row help? Yes: at signal 0.3 on every ticker, the blend refitted on every labelled row had the lower log loss, by 0.0418 nats (the released blend minus the all-rows blend: 0.0418, 95% interval 0.0334 to 0.0497, positive favours the all-rows blend; Holm-adjusted p below 0.001 in a family of 6, 20 universes). Under a stationary signal this measures the value of about 15% more recent rows, not ageing under drift.

**P2.** Does pooling across tickers help when every ticker carries the signal? Yes: at signal 0.3 on every ticker, one calibrated LightGBM model pooled over all tickers had the lower log loss, by 0.0330 nats (per-ticker minus pooled: 0.0330, 95% interval 0.0284 to 0.0387, positive favours pooled; Holm-adjusted p below 0.001 in a family of 6, 20 universes).

**P3.** Does pooling across tickers help when only about half of them carry the signal? Yes: with signal 0.6 on 12 of the 25 tickers and none on the other 13, one calibrated LightGBM model pooled over all tickers had the lower log loss, by 0.0266 nats (per-ticker minus pooled: 0.0266, 95% interval 0.0230 to 0.0301, positive favours pooled; Holm-adjusted p below 0.001 in a family of 6, 20 universes).

**P4.** Does the blend beat the past-only up-rate? No, the reverse: at signal 0.3 on every ticker, the blend refitted on every labelled row had the higher log loss, by 0.0330 nats (the blend minus the up-rate: 0.0330, 95% interval 0.0274 to 0.0394, positive favours the up-rate; Holm-adjusted p below 0.001 in a family of 6, 20 universes).

**P5.** Does Platt calibration improve LightGBM's probabilities? Yes: at signal 0.3 on every ticker, Platt-calibrated LightGBM had the lower log loss, by 0.5023 nats (raw minus calibrated: 0.5023, 95% interval 0.4818 to 0.5254, positive favours calibrated; Holm-adjusted p below 0.001 in a family of 6, 20 universes). Both members are trained with class reweighting, so part of any calibration gain corrects the prior shift that reweighting introduces.

**P6.** Does a conformal gate make fewer errors than the current gate at a matched target answer rate? Yes: at signal 0.3 on every ticker, the conformal gate had the lower selective error rate, by 0.0291 (the current gate minus the conformal gate: 0.0291, 95% interval 0.0069 to 0.0580, positive favours the conformal gate; Holm-adjusted p 0.039 in a family of 6, 19 universes, 1 left out, 1 for the current gate's call count and 0 more for the conformal gate's). Flag: coverage not matched, because the median gap between the two gates' realised answer rates exceeded 0.05. In the scored period the conformal gate's calls per universe had a minimum of 80 and a median of 890.5.

Exploratory, outside the Holm family: the sensitivity analysis that leaves out universes whose realised coverage gap exceeds 0.05 was not computed, because only 2 universes would remain, below the 10 it needs.

<!-- BENCH-PROSE END -->

Each panel of the first figure has its own horizontal scale. In the second, the dashed lines are the released blend and the solid lines the blend refitted on every labelled row, which the legend does not say. The released blend's age counts from the end of its cross-validation block, so its points fall mostly in the last bin, and the step there reflects that geometry as well as age. The fourth shows the margin rule and random abstention only, so it says nothing about P6. In every signal cell the momentum rule and pooled calibrated LightGBM had a lower median log loss than the up-rate, and the blend and per-ticker LightGBM a higher one.

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/bench/q2_arms.dark.svg">
  <img src="img/bench/q2_arms.svg" alt="Log loss of each arm minus that of B4, the blend refitted on every labelled row, with 95% intervals, per cell" width="900">
</picture></p>

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/bench/q1_age.dark.svg">
  <img src="img/bench/q1_age.svg" alt="Log loss against sessions since the last training row for both blends at three refit cadences, signal 0.3" width="720">
</picture></p>

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/bench/q3_reliability.dark.svg">
  <img src="img/bench/q3_reliability.svg" alt="Reliability of raw and calibrated LightGBM, logistic regression and the blend, signal 0.3" width="900">
</picture></p>

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/bench/q4_risk_coverage.dark.svg">
  <img src="img/bench/q4_risk_coverage.svg" alt="Selective risk against coverage for the margin rule and random abstention in the five cells" width="900">
</picture></p>

## Panel model bench

Release 0.5.0 built `panel-v1`, one model for all tickers on features that do not move with the price level, and tested it against the released blend. The [design](panel-bench/design.md) and the code were fixed by a digest on [issue 57](https://github.com/AdiMendelowitz/agentic-equity-research/issues/57) before any result existed. The [run record](panel-bench/deviations.md) says how the run went. The tables are the `docs/data/panel_*.csv` files.

**Outcome.** The pooled model was tested against the released one under a public design and did not meet every condition, so the recommendation stays the same. `panel-v1` is not recommended, because the guard failed. `blend-v1` stays the released model, with its known overconfidence stated beside it.

A gain is a difference in mean log loss, with its 95% interval. Positive favours the model named first.

**Leakage check, read first.** With no signal planted, no model beat the past share of up days by more than 0.0005, so the bench shows no sign of leaked future data.

**Guard: failed.** With no signal, the pooled model may be up to 0.0076 worse than that share, beyond the limit of 0.002. The mean loss was 0.0024 (0.0006 to 0.0076).

| | Question | Gain | Verdict |
| :-- | :-- | --: | :-- |
| P1 | Does it beat the past up-rate when every ticker carries a signal? | 0.0360 (0.0334 to 0.0388) | Yes |
| P2 | Do scale-free features beat the raw ones? | 0.0184 (0.0156 to 0.0216) | Yes |
| P3 | Does each ticker's own strength help when half carry the signal? | 0.0046 (0.0036 to 0.0065) | Yes, below the 0.005 that matters |
| P4 | Does it beat the past up-rate when the signal is a reversal? | 0.0222 (0.0086 to 0.0299) | Yes |
| P5 | Do twelve extra columns help when volatility carries the signal? | -0.0022 (-0.0036 to -0.0009) | No, they were worse, by less than the 0.005 that matters |

P1 to P5 use 20 synthetic universes each, with a Holm adjustment across the five. They show that the method can find signals of these planted sizes, and say nothing about real prices.

**Real prices, 2023 to April 2026.** These were kept closed until the synthetic part had finished: 34,489 predictions for 43 names in 42 blocks of 20 sessions.

- **Is it better than the released blend?** Yes. Its log loss was lower by 0.1071 (0.0943 to 0.1210) on prices that nobody had looked at. This means less overconfidence than the released blend. It does not mean that the model predicts prices.
- **Is it at most 0.005 worse than the past up-rate?** Harm above 0.005 was ruled out. The plain gain was -0.0013 (-0.0027 to -0.0003), so it was worse than a constant.
- **Did last week's losers bounce back in rough markets?** The link was -0.022, and its interval (-0.062 to 0.010) includes zero. It was described and not tested.

### Fixing the overfitting did not make it safe

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/model_ladder.dark.svg">
  <img src="img/model_ladder.svg" alt="Gain of five models over the past up-rate in 20 synthetic universes, with a signal and with none" width="900">
</picture></p>

**What to look for.** Each small dot is one synthetic universe. On the left, the released blend sits far to the left of zero, and the models built on the new recipe sit to the right of it. On the right there is nothing to find, so zero is the best to expect. One universe loses 0.028 with `panel-v1`.

**Why it matters.** A model has to be judged where there is nothing to find as well as where there is something. The version with one strength for every ticker lost least on the right, which is a lead for the next version and was not tested.

**What it means for the next version.** By the rules fixed in the design, scale-free features and each ticker's own strength stay, and the twelve extra columns go. Any new version needs its own test on prices that nobody has used. When the planted signal stopped halfway, `panel-v1` was 0.013 worse than the up-rate afterwards, while its training rows still held the old signal.

## What the model learns from

The charts in this section, and the two in the README on the real prices and the price level, look at the inputs of the ML and at how the models behaved while `panel-v1` was designed. They are not the registered results. They were drawn after the data were seen, from 33 logged [looks](panel-bench/looks.md), so they suggest questions and support no claim. The longer history covers 2015 to 2022. Prices from 2023 to April 2026 were kept closed for the registered test above. The names were chosen in 2026, so companies that failed earlier are missing.

### A promising signal that did not hold

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/signal_by_year.dark.svg">
  <img src="img/signal_by_year.svg" alt="How strongly five simple signals ranked the next week's returns, for 2026 and for each year from 2016 to 2022" width="900">
</picture></p>

**What to look for.** Compare the first column with the rest. The two darkest cells come from six months of 2026, at -0.14 and -0.12. Over the seven earlier years the same two signals average -0.01 and -0.00, and both intervals include zero.

**Why it matters.** Six months of prices can show a pattern that seven years do not. A lead has to be tested on data that did not suggest it.

### Last week's losers in rough markets

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/rough_markets.dark.svg">
  <img src="img/rough_markets.svg" alt="Link between last week's return and next week's, from the calmest to the roughest fifth of days, and by year" width="900">
</picture></p>

**What to look for.** Follow the dots from left to right. The link falls from 0.03 on the calmest days to -0.04 on the roughest, which means that last week's losers did slightly better when markets were rough. On the right, the bar is negative in each year shown.

**Why it matters.** Averaged over all days the signal looks like nothing. The interval for the roughest fifth runs from -0.072 to 0.003 and includes zero, so this stays a lead for a later study.

### Strong features that mean nothing

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/feature_drift.dark.svg">
  <img src="img/feature_drift.svg" alt="Apparent strength of 44 features against their drift, on real prices and on the same prices with the days shuffled" width="900">
</picture></p>

**What to look for.** The squares are features that follow the price level. As a group they sit about as high on both sides, 0.12 on average in real order and 0.13 shuffled, although the shuffled days hold nothing to find.

**Why it matters.** Ranking features by strength alone would keep the wrong ones. Reading strength together with drift separates them, which is why the pooled model uses only features without a price scale.

### Fifty names are not fifty separate lessons

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/names_move_together.dark.svg">
  <img src="img/names_move_together.svg" alt="Share of 50 names that rose over the next five sessions, by start date, against the range expected of independent names" width="900">
</picture></p>

**What to look for.** If names moved on their own, the violet line would stay inside the grey band on 95 days in 100. It leaves the band on 38% of days and runs from 14% to 82%.

**Why it matters.** On far more days than chance allows, the names move together. A test that counts each name as fresh evidence is far too sure of itself, so the intervals for the pooled model on real prices resample whole blocks of dates. The Wilson interval for the 629 recorded calls does not: it assumes independent calls, so it is probably too narrow.

### Its strongest opinions were not its best

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/certainty.dark.svg">
  <img src="img/certainty.svg" alt="The model's own up probability in six bands, and how often the price then rose" width="900">
</picture></p>

**What to look for.** Each violet dot should sit close to its diamond. At both ends the gap is wide: where the model said 3% on average, the price rose 9 times out of 9.

**Why it matters.** Extreme probabilities on noisy data are a usual mark of a model that has memorised. The first band has only 9 rows, so the overall pattern matters more than that number.

### The model memorises, and more trees make it worse

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/memorising.dark.svg">
  <img src="img/memorising.svg" alt="Log loss on training and new rows as one ticker's trees grow, and on new rows as more rows are used and shared" width="900">
</picture></p>

**What to look for.** These are synthetic prices, where the truth is known. On the left, the loss on training rows falls to 0.05 while the loss on new rows climbs to 1.31. On the right, the loss on new rows falls once names share their rows.

**Why it matters.** The first bench found the released blend worse than a constant, and this suggests why. A few hundred rows cannot support 200 trees.

## Exploratory looks

Six of the charts on this page and in the README were drawn after the outcomes were known: the two on the gate and the stuck fits, the data faults, and the three in the README on the buy calls, the gate's scores and the supplier change. The conviction chart was redrawn in the same pass. They come from 22 separate looks at the published files, so they suggest questions and support no claim. The looks behind the charts under "What the model learns from" are counted separately and [listed in full](panel-bench/looks.md). The pre-registered control and the evaluation contract stay the only basis for one.

These looks did not become a chart, and they are listed so that the charts are not read as the only ones:

- After "sell" prices rose on 110 of 217 calls, and after "avoid" on 65 of 168. The scorer treats both as a bet on a fall.
- Recorded ML predictions by gate score were right on 10 of 19, 46 of 79 and 8 of 11 in the three upper groups. The groups are small, and 36 of the 139 predictions carry a score that rounds below 0.50, because the stored score belongs to a different member of the blend.
- The holdout Brier score ranks control fits a little better than the gate's score does (rank correlation -0.29, where lower is better, 95% interval -0.49 to -0.06). Choosing the lowest Brier fits in place of the gate's picks gave 0.606 against 0.560 at the strong signal, on 11 fits each, which is a lead only.
- Control fits that chose LightGBM averaged slightly above those that chose logistic regression at all three strengths, by 0.008, 0.029 and 0.004.
- The spread of the fold scores, the label balance and the best possible score showed only weak links with accuracy.
- The later block has 18 rows with a gate output, which are too few to draw.
- The backtest Sharpe counts cannot be read, because the unit and the window of their rows are not recorded.

## Two targets

The ML layer is trained on one definition of "up" and recorded calls are scored on another.

| Name | Definition |
| --- | --- |
| `ml_up5_net10bp_unadjusted` | Return over 5 sessions above 10 basis points, on split-adjusted, dividend-unadjusted closes, with no label when a split falls inside the window |
| `call_up5_gt0_adjusted_shift1` | Return over 5 sessions above zero, on adjusted closes, in a window that starts one session after the ML label's: from the close of the brief day to the close five sessions later |

## Limits

- Open defects found by outside review are tracked as public issues labelled known-limitation, with an overview in [issue 26](https://github.com/AdiMendelowitz/agentic-equity-research/issues/26).

- No real evaluation observation is published at row level, and the evaluation aggregates carry no ticker, week or date dimension. Synthetic control rows and run dates are published.
- Up to v0.1.2 the ML layer had three leakage defects, fixed in v0.1.3 with a test each. The calibration block followed the training block with no purge gap. The logged Brier score was computed on rows the model was fitted on. The Brier check scored the calibrated ensemble on the rows its calibrator was fitted on. Calibration is now fitted on out-of-fold predictions, and a purged holdout block is used only for evaluation.
- Control version 2 measures one uncalibrated classifier per seed, not the deployed ensemble; version 3 measures the ensemble with the gate's abstention not applied. In version 3 the model scores slightly above 0.50 on pure noise, within the pre-registered margin. In the exploratory analysis the pooled balanced accuracy is 0.5021 with a 95% seed-bootstrap interval of 0.4955 to 0.5085; that interval concerns this statistic only and does not rule out other forms of dependence, and the cause is not identified.
- Samples are small, with 629 resolved calls and 120 resolved ML predictions, counted one per ticker-day.
- Only the LightGBM member of the ensemble is Platt-calibrated, the logged out-of-fold Brier score belongs to the model chosen on the same folds, and the version 3 seed count was planned from version 2 variability, which the strongest signal slightly exceeded.
- The control's oracle thresholds the true conditional mean at the cost and is not the rule that maximises balanced accuracy; the analytic ceiling is for the zero-cost sign problem.
- The control experiment uses one synthetic signal family; it shows the harness can find that signal, not that real prices carry one.
- The control's expectations were fixed before its results in the private development history; each release here is a single commit, so that order cannot be checked from this repository. That applies to versions 1 and 2. From version 3 the specification is released in a public commit, and its hash posted in a public issue, before the first public commit of the results. The hashes for version 3 cover three files; the code they import is fixed by the release commit, and the start of the run is recorded only in a local log.
- The agents emit analysis and a confidence, not a directional call. Each per-agent opinion row therefore stores the synthesis recommendation, so a per-agent hit rate from those rows measures the synthesis and not the agent.
- The specification's own wording, that it was fixed before the run, claims more than this repository can show; the item above states what can be checked. Its lower bounds at the non-zero signals are individual one-sided bounds, not adjusted, beside Holm-adjusted p-values.
- Recorded calls are scored by direction at zero on adjusted closes, while the ML label is a five-day return above a 10 basis point cost on split-adjusted, dividend-unadjusted closes, so the recorded ML accuracy and the training target are not the same quantity. The windows also differ by one session: the model's target runs from the close of the day before the brief to the close four sessions later, while the recorded outcome runs from the close of the brief day to the close five sessions later.
- Since version 0.4.6 the gate applies its cross-validation criteria to the blend and the brief carries the blend's probability and direction. From 17 November 2026 until then the gate applied them to the better single model and the brief carried that model's prediction, with the two-model ensemble probability beside it. The store keeps the blend gate's mean and standard deviation in `ml_blend_cv_f1_mean` and `ml_blend_cv_f1_std`, while `ml_cv_f1_macro` and `ml_cv_f1_std` remain those of the member with the higher mean F1. The 139 published ML predictions (120 resolved) were recorded under earlier rules, which kept the LightGBM member's direction once the two-model ensemble was added and the selected model's direction before it. The holdout Brier comparison is logged as a diagnostic and gates nothing.
- The report page is deployed by its own workflow after the report tests and the redaction scan; it does not wait for the main CI run.
- Briefs are scored against a five-day move, while the underlying thesis spans weeks to months.
- The published aggregates were not re-scored with the HOLD rule, which was defined after they were seen.
- `numba` is overridden in `pyproject.toml` so that `pandas-ta` resolves on Python 3.14.
- LightGBM's `subsample` read 0.8 in earlier releases with no `subsample_freq`, so no fit made by this code, the control included, used row subsampling. It now reads 1.0, which states the configuration that ran and changes no fit.
- The released column `CCI_20_0.015` is not the commodity channel index it is named after. pandas-ta 0.4.71b0 divides only the moving average by the mean deviation, so the column is the price minus a large term that follows recent relative volatility. It is not free of the price scale either. `blend-v1` keeps it as released, and `panel-v1` computes the index itself.
- The real-price part of the panel bench cannot be rerun by a reader, because the price files are not published. Its names were chosen in 2026, so companies that failed earlier are missing. The prices from 2023 to April 2026 have now been used once and cannot serve as unseen data again.
- Live mode is absent.
