# Panel model bench: design

Version 1, 29 December 2026. This file is frozen when the sha256 of `docs/panel-bench/manifest.txt` is posted on a public issue of `AdiMendelowitz/agentic-equity-research`. The manifest lists the sha256 of this file, of the model, harness, analysis and every `aer` module they load, and of `uv.lock`. Any later departure is recorded in `docs/panel-bench/deviations.md` with its date and reason.

## 1. Purpose

The first bench ([design](../bench/design-v1.md)) found that the released model, `blend-v1`, gave worse probabilities than the past share of up days, even with a real signal planted. This bench asks whether a new model, `panel-v1`, repairs that on synthetic panels whose signal is known, and whether it does so on real prices that nobody has looked at. It cannot show that the pipeline's calls make money.

**What is already known.** The model was chosen after exploring synthetic seeds 6000 to 6007 and real prices from 2015 to 2022. On those prices `blend-v1` had a log loss of 0.783 against 0.694 for the past up-rate, and `panel-v1` came within about 0.002 of the up-rate without reliably beating it. Those numbers chose the questions below, and are not results.

## 2. The synthetic cells

Each universe has 25 tickers and 1,100 sessions, built as in the first bench: `aer.demo.generate.synthetic_series` plus a common market shock. Seven cells change the signal.

| Cell | What it holds |
| :-- | :-- |
| none | No signal |
| everywhere | The first bench's momentum signal, strength 0.3, in every ticker |
| half | Strength 0.6 in every second ticker, none in the others |
| rising | As everywhere, plus a drift of 0.002 a session, which gives about 57% up labels |
| reversal | Strength -0.3, so that recent winners tend to fall |
| volatility | No momentum. The drift is 0.0045 below zero after a volatile session and 0.0045 above it after a calm one, the same spread as strength 0.3 |
| switch-off | As everywhere until session 970, then no signal |

Universe seeds 7000 to 7019, the same in every cell. The pilot uses 6999. Seeds 4999 to 5019 belong to the first bench. Seeds 6000 to 6007, 6500 to 6503 and 6700 to 6715 were used while the model and the tests were built.

## 3. The model and the arms

`panel-v1` (`src/aer/ml/panel.py`) is one model for all tickers, fitted on every past labelled row.

- **Features:** 26 columns that do not move with the price level, each standardised within its ticker on training rows and clipped at 8 standard deviations.
- **Members:** a ridge logistic regression, and LightGBM with trees of 4 leaves. Neither uses class weights. The penalty and the number of trees, from none to 300, come from five purged inner splits by date.
- **Each ticker's own strength:** the ridge score is multiplied by a number per ticker, estimated on out-of-fold rows and shrunk towards the common number by empirical Bayes. Its variance is multiplied by five, because five-session labels overlap.
- **Combination:** the plain average of the two members on the log-odds scale.

| Arm | Difference from `panel-v1` |
| :-- | :-- |
| up-rate | Always quotes the share of up labels known at the refit, over all tickers |
| blend-v1 | The released model, one fit per ticker |
| pooled-lgbm | The pooled LightGBM of the first bench |
| panel-raw | The 37 released columns in the same recipe |
| panel-common | One strength for every ticker |
| panel-extended | Twelve more columns: past returns, returns against the market, volatility, the largest daily rise, illiquidity and the market's own return and volatility |
| panel-reweighted | Class weights on |

The released column `CCI_20_0.015` is not the commodity channel index it is named after: pandas-ta 0.4.71b0 divides only the moving average by the mean deviation, so the column moves with the price level. `blend-v1` and `panel-raw` keep it as released. `panel-v1` computes the index itself.

**Overfitting check.** Every fit records its training loss and its out-of-fold loss. A gap above 0.05 is logged as overfitting, and a test fails if `panel-v1` exceeds it on made-up data with or without a signal.

## 4. The registered synthetic test

Refits at sessions 850, 910, 970, 1,030 and 1,090. A row is used for training only if its label had resolved at the refit. Sessions 850 to 1,094 are scored by mean log loss, with probabilities clipped to [1e-6, 1 - 1e-6].

| | Question | Cell | First arm | Second arm | Smallest effect that matters |
| :-- | :-- | :-- | :-- | :-- | --: |
| P1 | Does the model beat the past up-rate? | everywhere | panel-v1 | up-rate | 0.010 |
| P2 | Do scale-free features beat raw ones? | everywhere | panel-v1 | panel-raw | 0.005 |
| P3 | Does each ticker's own strength help when half carry the signal? | half | panel-v1 | panel-common | 0.005 |
| P4 | Does the model beat the up-rate when the signal is a reversal? | reversal | panel-v1 | up-rate | 0.010 |
| P5 | Do the twelve extra columns help when volatility carries the signal? | volatility | panel-extended | panel-v1 | 0.005 |

An estimate is the second arm's loss minus the first's, so a positive number favours the first. The unit is the universe. Each test is the two-sided studentised sign-flip test with 100,000 flips, with a 95% BCa interval from 10,000 resamples and Holm across the five at 0.05, all with the first bench's code and random seed. A result that is not significant is called no effect of interest only if its interval lies inside plus and minus the smallest effect, and inconclusive otherwise.

**Guard.** With no signal, `panel-v1` may be at most 0.002 worse than the up-rate at the upper end of its 95% interval.

**Leakage check.** With no signal, no arm may beat the up-rate by more than 0.0005, by a one-sided test with Holm across the arms. If one does, that is reported first and no model is recommended.

**Described, not tested:** all other arms and cells, training loss against test loss, the switch-off cell before and after session 970, calibration, and two ways of making fewer calls with `panel-v1`. One calls a ticker only if its out-of-fold loss beats the up-rate. The other is the released F1 gate.

## 5. The sealed real-price test

Daily prices of 52 tickers were frozen on 28 December 2026 in two files. The file of 2015 to 2022 was explored. The file of 2023 to 30 April 2026 (sha256 `65bc127c3d8d9ac344ae95bf784f81d5fa5702b5c7b42a8ecdc4b9496a41a8d2`) stays closed until the digest is public and the synthetic part has finished. The first recorded call of this project is dated 15 May 2026, so no recorded call's outcome is in either file.

- **Names:** all but SPY, which serves as the market, and GOOG, the second Alphabet share class. A name enters a refit with at least 400 labelled rows in the last 556. The live data check refuses a one-day move above 50% and a fourth session in a row without volume, so a name leaves at the first of these. A name whose series up to there is too short for the check is left out. So are single price rows that are repeated, incomplete or on a date without a row of SPY. A name for which `blend-v1` cannot be fitted at a refit, for example because a fold holds only one class of label, is left out of every arm at that refit. A name that has no row to score after a refit is not used to train at it.
- **Refits:** every 60 sessions from the first session of 2023. `blend-v1` trains on the last three years of rows, as it does live, with indicators computed on the full history. The other arms train on all past rows.
- **Unit:** blocks of 20 sessions. A block's loss is the mean over its rows, and blocks weigh the same, including the last one, which is shorter.

| | Question | Rule |
| :-- | :-- | :-- |
| S1 | Is `panel-v1` better than `blend-v1`? | Two-sided test as above; smallest effect 0.020 |
| S2 | Is `panel-v1` at most 0.005 worse than the past up-rate? | One-sided sign-flip test against that limit |

Holm runs across the two. The plain gain over the up-rate is reported with its interval, whichever way it goes. The rank correlation between last week's return against the market and the next five sessions is described once, for days with market volatility above its median before 2023.

**How much the sealed test can show.** The same code was run on the explored prices from July 2018 to 2022, which gave 57 blocks. There S1 came out at +0.083, and S2 at -0.0022, where harm was not ruled out. The block differences of S2 had a standard deviation of 0.0135, so the 42 or so sealed blocks give a standard error near 0.0021. Resampling those differences, S2 succeeds in about 70% of cases if `panel-v1` is exactly as good as the up-rate, and in about 45% if it is 0.002 worse. If it is 0.005 worse, S2 still succeeds in 11% to 16% of cases instead of 5%, because the differences are skewed and neighbouring blocks resemble each other. S1 succeeds in at least 87% of cases at its smallest effect. A failure to rule out harm is therefore a likely outcome, and it is not evidence of harm.

**Limits.** The names were chosen in 2026, so companies that failed earlier are missing. That affects both sides of each comparison, and no return figure is reported. Labels near a block's edge overlap the next block, so blocks are not fully independent. Only sums and averages are published, never a price row.

## 6. What follows from the results

`panel-v1` becomes the recommended model only if the leakage check is clean, the guard holds, and P1, S1 and S2 all succeed. A question succeeds if its Holm-adjusted p-value is below 0.05 and its estimate is positive. The smallest effect does not enter that rule, and it is reported beside the result. The recommendation is for `panel-v1` exactly as tested. P2, P3 and P5 guide its next version: whether scale-free features stay, whether each ticker's own strength stays, and whether the twelve extra columns are added. Such a version would need its own test. The live pipeline keeps `blend-v1` in any case, because a later study may already be counting its calls. Changing it is a separate, dated decision.

## 7. Running it

`tools/panel_bench.py` has the steps `manifest`, `pilot`, `run`, `analyse` and `sealed`. The pilot runs one universe per cell at seed 6999 before any registered seed. It prints seconds, memory and the spread of differences between tickers, and no mean, and it repeats one universe in a new process to check that the bytes match. It sets the number of worker processes and nothing else. Each universe is saved when it finishes, with the digest inside, so the run can stop and resume, and the analysis refuses an incomplete set. The sealed step first compares the sha256 of both files, then records when it opened them, and refuses to run under another digest. There is one exception. If that step crashes before it has written any answer, the code may be repaired so that it can finish. The repair and its new digest are added to the public issue and to `docs/panel-bench/deviations.md` before the step runs again, and the synthetic results keep the first digest. Once an answer exists, nothing is repaired.

**One change before the digest was posted.** On 29 December 2026 a newer version of uv wrote `uv.lock` again in a newer layout. Its revision number and the order of some marker lines changed, and no package version did. The manifest had listed the older layout, so the harness refused to start and nothing had run. The manifest now lists the file as committed, and this paragraph was added. The code, the seeds, the questions and the limits are unchanged.

`docs/report/reproduce.py` rebuilds the answers from the committed tables. The sealed part cannot be rerun by a reader, because the price files are not published.

## 8. Sources

- Gu, Kelly and Xiu 2020, "Empirical asset pricing via machine learning", Review of Financial Studies 33(5): pooling across shares, and the feature groups.
- Montero-Manso and Hyndman 2021, "Principles and algorithms for forecasting groups of time series", International Journal of Forecasting 37(4): one model across many series.
- van den Goorbergh and others 2022, "The harm of class imbalance corrections for risk prediction models", JAMIA 29(9): why class weights go.
- Stambaugh 1999, "Predictive regressions", Journal of Financial Economics 54(3): why slow price levels look predictive.
- Canay, Romano and Shaikh 2017, "Randomization tests under an approximate symmetry assumption", Econometrica 85(3): the sign-flip test.
- Holm 1979, "A simple sequentially rejective multiple test procedure", Scandinavian Journal of Statistics 6(2).
- Nagel 2012, "Evaporating liquidity", Review of Financial Studies 25(7): reversal in volatile markets.
