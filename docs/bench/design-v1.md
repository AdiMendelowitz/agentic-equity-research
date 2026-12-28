# ML bench, design v1

Status: version 1, 23 December 2026. The size was set by the author on 23 December 2026: 25 tickers, 20 universes, reference refit every 60 sessions, ablations run. The bench is frozen when one manifest sha256 is posted on a public issue of `AdiMendelowitz/agentic-equity-research`, before any bench metric is computed. The manifest lists the sha256 of this file, the harness, the analysis, inference, figure and report code, every `aer` module the harness and analysis import (a test keeps this list complete), the size-check proxy `docs/bench/size-proxy-v1.json` and its result `docs/bench/size-check-v1.csv`, and `uv.lock`, one line each, sorted by path; the posted digest is the sha256 of that list. The released `docs/bench/design-v1.md` is byte-identical to the frozen file and the released manifest to the hashed one. Each manifest line is the lower-case hex sha256 of the committed bytes, two spaces and the repository path, sorted by path in byte order, with LF after every line. Every hashed file has `eol=lf` in `.gitattributes`. The design is hashed at `docs/bench/design-v1.md`. The list includes `src/aer/evaluation/inference.py` and `.python-version`. Any later change is recorded in `docs/bench/deviations.md` with its date and reason.

## 1. Purpose and scope

The bench asks four questions about the ML layer on synthetic panels whose signal is known, so that each answer can be checked against the truth. It tests the method, not the market: no result here says that the model predicts real prices. It reads no private row and no recorded call.

Two versions of the 0.4.6 predictor appear. `blend-v1` is the released contract: the F1-weighted blend of a logistic model and a Platt-calibrated LightGBM, fitted with the last 15% of labelled rows held out, with direction taken from the blend probability at 0.5 and the gate computed by `blend_gate` in `src/aer/ml/predictor.py` as published in 0.4.6. `blend-v1-allrows` runs the same inner cross-validation, Platt fitting, F1 weights and gate on every labelled row (holdout fraction 0), then refits both members on all of them. The 0.4.7 session pins the md5 of `predictor.py` and `models.py` in its Step 0 and calls them unchanged.

| Question | Plan step | What it decides |
| :-- | :-- | :-- |
| Q1. Does refitting on every labelled row help, and how does skill change with the age of the fit? | 2, rolling-origin replay | Whether to propose that the live fit stop holding out the last 15% of rows |
| Q2. Does the model beat simple baselines, which feature families carry the skill, and does one pooled model beat one model per ticker? | 3, baselines and ablations | Whether a pooled model is worth building on real data |
| Q3. Does calibration improve the probabilities, member by member and for the blend? | 4, calibration measured | Whether the Platt step earns its place |
| Q4. At equal coverage, which abstention rule makes the fewest errors? | 5, conformal gate | Whether to replace the CV F1 gate |

## 2. Data-generating process

Each universe is a panel of 25 tickers over 1,100 sessions, built with `aer.demo.generate.synthetic_series` unchanged. The signal is a moving sum of each ticker's own past shocks (`_mu` in `generate.py`), so the true conditional mean is known for every row.

- Signal strength `s` in {0, 0.3, 0.6}, the grid of control v3.
- Heterogeneity `h` in {homogeneous, split}. Homogeneous gives every ticker signal `s`. Split gives the tickers with an odd 0-based index signal `2s` and the others signal 0, so the panel average is `2s * floor(N/2) / N` for N tickers. With 25 tickers, 12 carry 2s and the panel average is 0.96s; P2 and P3 are not compared with each other as a test. At `s` 0 the two levels are the same data, so five cells are run: `s` 0, and `s` 0.3 and 0.6 under each level.
- A common market shock. For universe seed `us`, `m = np.random.default_rng(us * 1000 + 999).normal(0, 0.008, n)` and `F_t = exp(sum of m_u for u <= t)`. Open, high, low and close are each multiplied by `F_t` after `synthetic_series` returns; volume, `mu` and `expected_forward` are unchanged. A test asserts low at most min(open, close) and high at least max(open, close) on every bar. This gives a pairwise return correlation near 0.2. The signal stays idiosyncratic.
- Universe seeds 5000 to 5019 (20 universes per cell), the same seeds in every cell (common random numbers), ticker seeds `us * 1000 + ticker_index`. Control v3 used none of these seeds.

Labels and features are built by `aer.ml.features` exactly as in production: five-session label above 10 bp, the 37 columns of `FEATURE_COLS`, the split guard (inactive here, since no splits are generated). Features are computed once on the full series. A test checks, for every feature, that its values on rows up to T are the same when computed on the series truncated at T, for three values of T.

The process is stationary apart from volatility regimes: the signal coefficient never changes. The bench therefore says nothing about concept drift.

## 3. Protocol

Rolling origin (Tashman 2000; Hyndman and Athanasopoulos, Forecasting: Principles and Practice, 3rd ed., section 5.10). Sessions are numbered from 0.

- Burn-in: B4 is fitted per ticker at origins 610, 670, 730 and 790 (the reference grid 850 - 60k); its out-of-sample scores on sessions 610 to 849 seed G3, which uses up to the 250 most recent resolved scores, and are never scored.
- Window origins of cadence c are 850 + ck up to 1,094: 13 at cadence 20, 5 at cadence 60 (850, 910, 970, 1,030, 1,090) and 1 at cadence 250. Cadence 60 and 250 origins are therefore cadence 20 origins.
- Evaluation window: sessions 850 to 1,099. A training row is a session t with t + 5 at most the origin. The scored sessions are the first 245 of the window, since the last five never receive a label.
- Inside each fit, selection, calibration and the gate use the existing purged splits (`N_CV_SPLITS` 5, `PURGE_GAP_BARS` 10, `CV_TEST_SIZE_BARS` 55), so the outer loop measures and the inner loop chooses (López de Prado 2018, chapter 7). Each session is predicted with the most recent fit, and scored when its label resolves.
- Reference protocol: per-ticker `blend-v1-allrows`, refit every 60 sessions (about once a quarter).
- Probabilities are clipped to [1e-6, 1 - 1e-6] before log loss, in every arm.
- LightGBM runs with `n_jobs=1` and the `deterministic=True` keyword that 0.4.6 added to `_make_lgbm`; BLAS and OpenMP run at one thread per worker; universes run in parallel over worker processes whose count the pilot sets (section 7).

## 4. Questions, arms and primary contrasts

The endpoint of every primary contrast is the mean log loss of the up probability over the scored sessions, except P6. Log loss is strictly proper and punishes confident errors that Brier tolerates (Gneiting and Raftery 2007). Brier is reported beside it. Each difference is computed so that a positive value favours the first arm named. All tests are two-sided.

Where the arms run: the Q1 cadence arms and the five ablations run only in the `s` 0.3 homogeneous cell. Every cell runs the reference protocol, B0, B1, B2, B3, B5 and B6, both P1 arms at the reference cadence, the Q3 arms and the Q4 policies.

**Q1, refit geometry and age.** Arms: `blend-v1` (holdout-excluded) against `blend-v1-allrows`; refit cadence 20, 60 and 250 sessions (250 means one fit for the whole window). Cadence 5 is dropped, and the reference cadence set to 60, by the author's decision of 23 December. Every origin of a coarser cadence is an origin of cadence 20, so those fits are shared.
- Primary P1: `blend-v1-allrows` against `blend-v1`, at the reference cadence, `s` 0.3, homogeneous. Under stationarity this measures the value of about 15% more recent rows. It is not evidence about ageing under drift.
- Descriptive: log loss against sessions since the last training row, in bins 5 to 9, 10 to 24, 25 to 59, 60 to 109 and 110 to 400, for every cadence and both geometries.

**Q2, baselines, ablations and pooling.** Arms on the reference protocol:
- B0, past-only prevalence: the up-rate of all labels known at the origin. This is the skill reference for every Brier skill score in the bench.
- B1, momentum: class-balanced logistic regression on `ROC_10` alone, raw.
- B2, class-balanced logistic on all features, raw; B3, Platt-calibrated LightGBM on all features; B4, `blend-v1-allrows`.
- B5, pooled calibrated LightGBM, and B6, pooled raw logistic: one model per universe and origin, fitted on the stacked rows of all tickers in the universe, with each feature standardised within ticker on training rows only (Gu, Kelly and Xiu 2020). Pooled inner splits are defined on session dates: five folds of 55 sessions with a 10-session purge, each fold holding every ticker for its dates. Training rows, B0's prevalence and the Platt fit are defined by date in the same way.
- Ablations of B4, each removing one feature family: trend (`SMA_50`, `SMA_200`, `EMA_10`, `EMA_20`, `EMA_30`, `EMA_50`, `EMA_100`, `EMA_200`, `VWMA_20`, `ITS_9`, `IKS_26`, `ADX_14`, `DMP_14`, `DMN_14`), oscillators (`RSI_14`, `MACD_12_26_9`, `MACDs_12_26_9`, `MACDh_12_26_9`, `STOCHk_14_3_3`, `STOCHd_14_3_3`, `STOCHRSIk_14_14_3_3`, `STOCHRSId_14_14_3_3`, `WILLR_14`, `CCI_20_0.015`, `AO_5_34`, `MOM_10`, `ROC_10`), volatility (`BBU_20_2.0_2.0`, `BBM_20_2.0_2.0`, `BBL_20_2.0_2.0`, `ATRr_14`), volume (`OBV`, `vol_ratio`) and range (`rolling_52w_high`, `rolling_52w_low`, `pct_from_high`, `pct_from_low`).
- Primary P2: B5 against B3 at `s` 0.3, homogeneous. Primary P3: B5 against B3 at `s` 0.3, split. Primary P4: B4 against B0 at `s` 0.3, homogeneous. B5 against B4 is descriptive.

**Q3, calibration.** Arms on the reference protocol: LightGBM raw and Platt-calibrated, logistic raw and Platt-calibrated, the blend of raw members and B4. Platt is fitted on pooled out-of-fold scores, as in production (Platt 1999; Niculescu-Mizil and Caruana 2005). Reported: log loss, Brier, Brier skill against B0, and a reliability diagram with ten equal-count bins and the count in each. Both members are trained with class reweighting (`is_unbalance=True` and `class_weight="balanced"`), so part of any calibration gain corrects the prior shift those settings introduce; the report says so.
- Primary P5: calibrated against raw LightGBM at `s` 0.3, homogeneous.

**Q4, abstention at matched coverage.** All policies act on the B4 probability. The endpoint is selective risk, the error rate on the sessions where a call is made (Geifman and El-Yaniv 2017). The first 100 scored sessions are the matching period and sessions 101 to 245 the scored period, for every policy. Matching uses no label from the scored period: c*, G2's margin and G3's starting alpha use only information available by the end of the matching period.
- G1, the current gate: after a refit whose blend gate failed, no call for that ticker until its next refit (60 sessions at the reference cadence). The live system refits daily, so this is its analogue at the bench's cadence.
- G2, margin, per ticker: a call when the probability is at least `m` from 0.5, where `m` is the (1 - c*) quantile of the absolute distance from 0.5 over that ticker's matching-period predictions.
- G3, adaptive conformal, per ticker (Gibbs and Candès 2021): nonconformity one minus the probability of the true class, scored against the most recent 250 resolved out-of-sample scores of the same ticker, seeded from the burn-in and never from training rows. A set holding exactly one class makes a call; an empty or full set abstains. The update is `alpha(t+1) = alpha(t) + 0.005 * (alpha_target - err(t-5))`, applied as each label resolves five sessions late, with alpha clipped to [0, 1] (alpha 0 gives a full set, alpha 1 an empty set). The initial and target alpha is the smallest value on the grid 0.01 to 0.50 in steps of 0.01 whose matching-period coverage is at least c*, computed from predictions only.
- G4, random abstention at c*, at its expectation, so no seed is needed.
- c*, the target coverage, is G1's coverage on the matching period, per universe. Realised coverages on the scored period are reported for every policy, with the G3 minus G1 gap per universe. P6 uses every universe left after the call-count rule. A sensitivity analysis that leaves out universes whose gap exceeds 0.05 is reported beside it, labelled exploratory. If the median absolute gap exceeds 0.05, P6 is reported with the flag "coverage not matched".
- Risk against coverage curves over coverage 0.1 to 1.0 in steps of 0.1 are reported for G2 and G4, with AUGRC as a diagnostic (Traub et al. 2024).
- Primary P6: G3 against G1 selective risk on the scored period, in the cell fixed by the pilot (section 7), `s` 0.3 homogeneous unless the pilot moves it. A universe where G1 or G3 makes fewer than 50 calls in the scored period is left out and counted, with G3's minimum and median call counts reported beside P6. With fewer than 10 universes left, P6 is reported as not testable and removed from the Holm family.

## 5. Inference

The unit of inference is the universe. Universes are independent by construction, so the 20 paired differences of a primary contrast are independent, whatever the dependence across tickers and dates inside a universe.

- Test: the two-sided studentised sign-flip test over universes, `aer.evaluation.inference.sign_flip_test_on_estimates`, with 100,000 random flips (Canay, Romano and Shaikh 2017).
- Interval: 95% BCa bootstrap over universes, 10,000 resamples.
- Random numbers: a fresh `np.random.default_rng(20261221)` per contrast draws the flips first, then the bootstrap resamples.
- Multiplicity: Holm across P1 to P6 at family-wise level 0.05 (Holm 1979). Everything else in this file is descriptive and labelled exploratory.
- Smallest effects of interest, fixed now: P1 0.002 nats, P2 and P3 0.005 nats, P4 0.01 nats, P5 0.005 nats, P6 0.01 in error rate. The registered power is the size check's power at the smallest effect of interest; power from the observed spread is a diagnostic only. A non-significant primary is called evidence of no effect of interest only when its 95% interval lies inside plus and minus its smallest effect of interest, and inconclusive otherwise (Lakens 2017). The Holm family size used is reported.
- Null check, run once in the `s` 0 cell before any primary result is read: each of B1 to B6 is tested against B0 one-sided, with the sign-flip test applied to d minus 0.0005, where d is B0's log loss minus the arm's. The check fails if any Holm-adjusted p over the six is below 0.05. The tolerance exists because the label's up-rate moves slightly with the volatility regime, so `s` 0 is not perfectly signal-free. If the check fails, P1 to P6 are still computed and reported, marked as not interpretable, and the failure is reported first as a leakage finding.

## 6. What a result does and does not support

A significant primary result supports a statement about the method under this stationary process: for example, "on synthetic panels with a known signal, refitting on every labelled row lowered log loss by d". It is a reason to propose a change for real data, and the proposal goes through its own ruling. A null at `s` 0.3 is classed by the rule in section 5. No bench figure is placed beside a recorded-call figure, because the targets and the data differ. Nothing here measures ageing under drift.

## 7. Execution, budget and the pilot

**Shared fits.** A fit is identified by universe, ticker (or pooled), origin, geometry, feature set and model family. Each identical fit is computed once and reused: B2 and B3 are the members of B4, the Q3 raw and calibrated arms are the same fits read before and after Platt, and coarser cadences reuse cadence-20 origins. A test checks that the bench output is byte-identical with the fit cache on and off for one universe of the `s` 0.3 homogeneous cell at seed 4999, the only cell where cadence and ablation fits are shared, and that two runs from an empty cache give the same bytes.

**Checkpoints and resume.** The harness writes each universe and cell to `.scratch/bench/ckpt/<cell>/<universe>.parquet.tmp`, flushes and fsyncs it, then renames it with `os.replace`. A checkpoint is complete only when it opens and its metadata records the manifest digest, cell, universe seed and expected arm and row counts, and those counts match the design. Anything else, and every .tmp file, is deleted and recomputed on resume. Running the start command again after a shutdown or crash resumes where the work stopped. It refuses to run, and names the file, when a checkpoint's digest differs from the digest of the current tree or a hashed file has uncommitted changes. A universe that raises an error is retried once. A second failure stops the run, and any fix goes through `deviations.md` with a new manifest, a newly posted digest and a rerun of every universe, so no result mixes two manifests. The pilot writes to `.scratch/bench/pilot/`. The harness prints only counts, seconds and memory. The analysis recomputes the digest, checks it against every checkpoint and `docs/bench/manifest-v1.txt`, and refuses to compute any contrast until all 100 universe-cell checkpoints are complete. A fixture missing one universe tests that refusal.

**Workers.** The worker count is chosen from 8, 6, 4, 2 and 1. Eligible counts are those for which the pilot's peak working set per worker times the count, plus the main process's peak, plus 2 GB, is below the free memory read at the start of the full run. Of these, the one with the highest throughput measured by the pilot is used. The run refuses to start below 1.5 GB free. OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS are set to 1 in the parent before any worker is spawned. The pilot and the full run start with only the terminal open, and both print free memory. A test checks that one worker and several workers produce the same bytes.

**Budget.** A timing probe on the author's machine (8 logical cores) gave one-thread fit times of 0.87 to 1.00 s. The harness counts 91,500 unique fits over the 100 universe-cell pairs (710 per universe in four cells and 1,735 in the `s` 0.3 homogeneous cell), so the bench needs about 25 core-hours, and wall time lies between about 6 hours (4 workers, full scaling) and 25 hours (none). The pilot projects it as its measured wall time per universe for each cell, times 20 universes, summed over the five cells and divided by the worker count, at the throughput the pilot measures for that count. If the projection exceeds 10 hours, the bench runs on consecutive nights with resume, up to 30 hours in total. A projection above 30 hours is decided by the author before the digest, with tickers 25 to 12 and then universes 20 to 12 as the options in that order; fewer tickers narrows the pooled-model question (P2, P3). No arm or cell is dropped after the digest. The bench reads and writes its checkpoints with pyarrow, which the `dev` extra installs; a base install cannot run it.

**Pilot.** Before the digest, one universe per cell runs with universe seed 4999, outside 5000 to 5019. It prints seconds per universe, G1's coverage per cell and peak memory per worker, and nothing else; its checkpoints are deleted after the size-check proxy, a spread with no mean, is read from them. If G1's coverage in the `s` 0.3 homogeneous cell exceeds 0.9, P6 moves to whichever of the four cells with `s` above 0 has G1 coverage nearest 0.6, with ties going to the lower `s` and then to homogeneous, since at coverage near 1 every policy coincides. The pilot universe of the `s` 0.3 homogeneous cell is run twice, the second time in a new worker process, and its two checkpoints must match byte for byte. The projected wall time, the worker count and P6's cell are written into this file before the digest. Pilot result, 24 December 2026: projected wall time 7.9 hours at 8 workers (180 fits per minute, peak 372 MB per worker); G1's coverage over the matching period was 0.016 in the `s` 0 cell, 0.056 in both `s` 0.3 cells, and 0.072 and 0.080 in the `s` 0.6 homogeneous and split cells, so P6 stays in the `s` 0.3 homogeneous cell; the repeated universe matched byte for byte.

**Size check.** After the pilot and before the digest, the registered test runs on 10,000 simulated vectors per primary, from a normal and from a t with 3 degrees of freedom, at standard deviations of 0.5, 1, 2 and 4 times a pilot proxy (the standard deviation of ticker-level paired differences in the pilot universe divided by 5), at zero and at the smallest effect of interest. It uses n of 20 for P1 to P5 and 10, 15 and 20 for P6, with 10,000 flips per vector in chunks. It reports the false-positive rate, the power and the spread at which power reaches 0.8. No design choice depends on it. Its result, with normal noise at one times the proxy and n of 20, gives a false-positive rate of 0.053 for every primary and a registered power at the smallest effect of interest of 0.08 for P1, 0.77 for P2, 0.68 for P3, 0.96 for P4, 0.06 for P5 and 0.13 for P6; P1, P5 and P6 are therefore underpowered, and a non-significant result for any of them is expected to be classed inconclusive rather than evidence of no effect. Its proxy and result are committed under `docs/bench/` and hashed, and the analysis refuses to run without them; the release copies the result to `docs/data/bench_size_check.csv`.

**Blind build.** The analysis, inference, figure and report code is written, tested and checked before the digest, on synthetic fixture checkpoints that include a failed null check, an untestable P6, universes left out, tied differences and an empty acceptance set (MacCoun and Perlmutter 2015). It is part of the hashed manifest, and it first reads real bench checkpoints only after the digest is posted. The harness (shared fits, checkpoints, pilot and bench scripts) and the analysis (inference, figures, fixtures, size check) are both finished, tested and checked together before the manifest is computed. A change to a hashed file after that check is checked again, and the pilot is repeated if the change touches the harness, before the digest.

**Choices fixed in the harness.** These follow from the text above where it leaves room, and are fixed with the digest:
- B0 is one prevalence per origin, pooled over all tickers' training rows.
- B5's inner folds standardise features on each fold's training sessions, and the final pooled models on all training rows. B6 is raw and has no inner folds.
- The blend of raw members uses B4's F1 weight. B1 goes through the same scaling pipeline as the other logistic arms.
- Fit age counts from the fit's last training row, which for `blend-v1` is the end of its cross-validation block.
- The conformal quantile is the ceil((n+1)(1-alpha))-th smallest score. G3's starting alpha is set per ticker from the scores resolved by session 850, and is 0.50 when no grid value reaches the target coverage.
- Burn-in refits of B4 also record a gate flag, which no policy reads.
- The size check's P6 proxy leaves out a ticker where G1 or G3 makes no call; P1 to P5 use all 245 scored sessions.
- The pilot's projection divides by the measured speed-up over one worker, measured with 6 fits per warm worker; universes run one at a time in the pilot.
- The refusal on uncommitted changes to a hashed file applies to the full run, not to the pilot, whose numbers are written into this file before the digest.
- A worker task that raises is retried once. A worker process that dies stops the run, and running the start command again resumes.
- Each checkpoint records the Python version and the versions of numpy, scipy, scikit-learn, lightgbm, pandas, pandas-ta and pyarrow, and the number of fits whose Platt calibrator failed and fell back to the raw probability; a resume refuses when the versions differ from the first checkpoint's. The analysis reports the fallback count per cell.
- The run prints the pilot's digest beside the current one; the pilot sets only the worker count.
- With 12 or fewer universes the sign-flip p is exact over all 2^k patterns, which is the case for P6 when universes are left out. The null check's one-sided p is half the two-sided p, which is anti-conservative by at most 0.5/(1 + B).
- P6's cell is a constant in the analysis, and the size check refuses a pilot proxy that names another cell.
- Log loss uses probabilities clipped as in the predictor; Brier and Brier skill use unclipped ones. Selective risk pools all tickers' calls within a universe.
- G2's quantile uses linear interpolation, and a margin equal to the threshold makes a call. Risk-coverage curves rank each ticker's scored period by confidence, and AUGRC is the trapezoid from (0, 0) over the ten coverage points. Reliability bins pool all universes within a cell and arm.
- The P6 gap sensitivity needs at least 10 universes, sits outside Holm and is exploratory.
- The registered power is read from the normal-noise row at one times the proxy, at the largest listed n not above the universes used; `bench_primary.csv` adds the observed-spread power as a diagnostic. The size check scales t(3) noise to unit variance, shares noise across primaries with the same n, draws new flips every 500 vectors and finds the spread at 0.8 power by bisection on 2,000 vectors; a primary with no proxy has no size check.
- When G1 never passes in the matching period (c* 0), G2 calls only at the largest margin and G3 starts at alpha 0.01; c* is reported per universe in `bench_q4.csv`.
- The seed-to-results run writes into an empty folder, copies only the pilot settings there, and must compute all 100 checkpoints.
- The scipy floor in `pyproject.toml` (1.14) is below what the bootstrap call needs (1.15), and pyarrow arrives through the dev extra's streamlit; the locked versions satisfy both, and the floors are corrected in the first dependency release after 0.4.7 so that the hashed lock does not change.

## 8. Outputs and reproduction

Released in 0.4.7:
- `docs/data/bench_q1.csv` to `bench_q4.csv`: one row per cell, arm and universe, with the endpoints above; no row-level predictions.
- Long-format files the figures read: `bench_age_bins.csv` (log loss by age bin), `bench_reliability.csv` (ten bins with counts) and `bench_risk_coverage.csv` (risk at each coverage point).
- `docs/data/bench_primary.csv`: P1 to P6 with estimate, interval, raw and Holm-adjusted p, power at the smallest effect of interest, and universes left out; `docs/data/bench_null_check.csv`; `docs/data/bench_size_check.csv`.
- Figures, light and dark: log loss against time since fit (Q1); a dot plot of arm differences from B4 with intervals (Q2); reliability diagrams with counts (Q3); risk against coverage curves (Q4).
- `docs/bench/design-v1.md` (this file), `docs/bench/manifest-v1.txt`, `docs/bench/deviations.md` and one section in `docs/evaluation.md`.

Figures are written with no creation date and a fixed `svg.hashsalt`. Two reproduction claims, worded apart. The default `docs/report/reproduce.py` rebuilds every bench table and figure from the committed per-universe and long-format CSVs and byte-matches them. The seed-to-results run is opt-in (`--bench-from-seeds`), takes one to three nights, and the release notes say whether a complete clean rerun was performed.

## 9. Sources

- Tashman 2000, "Out-of-sample tests of forecasting accuracy: an analysis and review", International Journal of Forecasting 16(4).
- Hyndman and Athanasopoulos, Forecasting: Principles and Practice, 3rd ed., section 5.10, https://otexts.com/fpp3/tscv.html
- López de Prado 2018, Advances in Financial Machine Learning, Wiley, chapter 7.
- Gu, Kelly and Xiu 2020, "Empirical asset pricing via machine learning", Review of Financial Studies 33(5).
- Gneiting and Raftery 2007, "Strictly proper scoring rules, prediction, and estimation", Journal of the American Statistical Association 102(477).
- Platt 1999, "Probabilistic outputs for support vector machines", in Advances in Large Margin Classifiers, MIT Press.
- Niculescu-Mizil and Caruana 2005, "Predicting good probabilities with supervised learning", ICML.
- Geifman and El-Yaniv 2017, "Selective classification for deep neural networks", NeurIPS.
- Gibbs and Candès 2021, "Adaptive conformal inference under distribution shift", NeurIPS.
- Traub et al. 2024, "Overcoming common flaws in the evaluation of selective classification systems", arXiv 2407.01032.
- Canay, Romano and Shaikh 2017, "Randomization tests under an approximate symmetry assumption", Econometrica 85(3).
- Efron 1987, "Better bootstrap confidence intervals", Journal of the American Statistical Association 82(397).
- MacCoun and Perlmutter 2015, "Blind analysis: hide results to seek the truth", Nature 526.
- Lakens 2017, "Equivalence tests: a practical primer for t tests, correlations, and meta-analyses", Social Psychological and Personality Science 8(4).
- Hoenig and Heisey 2001, "The abuse of power: the pervasive fallacy of power calculations for data analysis", The American Statistician 55(1).
- Holm 1979, "A simple sequentially rejective multiple test procedure", Scandinavian Journal of Statistics 6(2).
