# Model card

This card follows the spirit of Model Cards for Model Reporting (Mitchell et al.). It covers the ML layer in `src/aer/ml/`.

## At a glance

| Item | Value |
| --- | --- |
| Task | Whether the five-day forward return exceeds a 10 basis point cost, per ticker and day |
| Models | LightGBM, Platt-calibrated, and class-balanced logistic regression, uncalibrated, combined by an F1-weighted soft vote |
| Place in the pipeline | An abstaining second opinion: it runs after synthesis and post-processing, and no agent or synthesis step reads its output |
| Validation | Purged time-series cross-validation, five folds of 55 bars, a 10-bar gap and a 15% holdout no fit sees |
| Abstention | A gate on the mean (0.52) and the spread (0.15) of cross-validated macro F1 |
| Strongest evidence | The pre-registered control: balanced accuracy 0.530 and 0.565 at the two signal strengths, within 0.03 of chance at zero |
| Synthetic bench, release 0.4.7 | With a signal planted in every ticker, the blend refitted on every labelled row had a log loss 0.0330 nats higher than the past-only up-rate's over 20 universes, and the released blend did worse ([results](../evaluation.md#synthetic-ml-bench)) |
| Panel bench, release 0.5.0 | On real prices from 2023 to April 2026 this blend had a log loss of 0.798, against 0.691 for a past-only up-rate. The pooled replacement `panel-v1` scored 0.692 (means over rows; the test weighs blocks of sessions equally) and is not recommended, because it failed the guard fixed in its design ([results](../evaluation.md#panel-model-bench)) |
| Weakest points | The calibrator and weight that gate a fold are fitted on earlier folds only, so the gate does not test the final calibrator and weight, and the live prediction is 97 bars past the last fitted row. On the synthetic bench the blend's probabilities scored worse than a past-only up-rate in every signal cell |

## Model details

- **Models.** LightGBM and logistic regression (`models.py`), each behind a standard scaler. LightGBM uses 200 estimators, 31 leaves, minimum child samples 30, learning rate 0.05, column sample 0.8, row subsample 1.0 with bagging off and `is_unbalance=True`. Logistic regression uses `class_weight="balanced"`. The seed is 42 (`constants.py`).
- **Features.** The columns in `FEATURE_COLS` (`constants.py`), built by `features.py`: 37 indicator and rolling-window columns such as RSI, MACD, Bollinger bands, moving averages, ATR, ADX and 52-week high and low distances. Two Ichimoku columns are excluded, one because it puts later closes on earlier rows and one because its row alignment was not verified.
- **Label.** One when the five-day forward return exceeds the round-trip cost of 10 basis points, otherwise zero, on split-adjusted, dividend-unadjusted closes (`features.py`, `PREDICTION_HORIZON_DAYS = 5`, `ROUND_TRIP_COST_BPS = 10.0`).
- **Validation.** Labelled rows are ordered in time as a cross-validation block, 10 dropped rows (`PURGE_GAP_BARS`) and a holdout block of 15% (`HOLDOUT_FRACTION`). Cross-validation uses `TimeSeriesSplit` with `N_CV_SPLITS = 5`, a gap of `PURGE_GAP_BARS` and `CV_TEST_SIZE_BARS = 55`. The holdout block is never used to fit anything and only scores a Brier diagnostic.
- **Calibration.** A Platt sigmoid is fitted on the pooled out-of-fold LightGBM probabilities. Only the LightGBM member is calibrated. The ensemble probability is an F1-weighted soft vote of the LightGBM probability, calibrated when a calibrator was fitted, and the logistic probability.
- **Gate.** The gate is computed on the blend by forward cross-fitting over the five folds. For each fold, the Platt calibrator and the F1 weight are fitted on the out-of-fold rows of earlier folds only, and the first fold uses uncalibrated probabilities and weight 0.5. The gate passes unless the blend's mean macro F1 is below `CV_F1_MEAN_MINIMUM` (0.52) or its standard deviation exceeds `CV_F1_STD_HARD_LIMIT` (0.15). The fold standard deviation uses the population formula (`ddof=0`), so over five folds the 0.15 limit equals 0.15 × √(5/4) = 0.168 on the sample scale. When it fails, the layer abstains. The member gate, on the model with the higher mean F1 (ties to logistic regression), stays in `FittedEnsemble` and is the one the pre-registered controls read. The brief and the store keep the blend gate's mean and standard deviation as `blend_cv_f1_mean` and `blend_cv_f1_std`, while `cv_f1_macro` and `cv_f1_std` remain those of the member with the higher mean F1.

**Prediction contract.** The scored number is `prob_up`, the F1-weighted blend that the version 3 control scored, under predictor version `blend-v1`. The direction is up when `prob_up` is at least 0.5 and down otherwise. The gate is computed on the blend as described above. The saved artefact holds both pipelines, the calibrator, the member F1 scores that fix the weight, the threshold, the feature list, the predictor version, the training target and the training row count, so it replays `prob_up` and the direction.

**Two targets.** Both are called "up", and they are not the same quantity.

| Name | Definition |
| --- | --- |
| `ml_up5_net10bp_unadjusted` | Return over 5 sessions above 10 basis points, on split-adjusted, dividend-unadjusted closes, with no label when a split falls inside the window |
| `call_up5_gt0_adjusted_shift1` | Return over 5 sessions above zero, on adjusted closes, in a window that starts one session after the ML label's: from the close of the brief day to the close five sessions later |

## Intended use

A research demonstration of an evaluation method. It is not investment advice and not a trading system. By default it runs offline on synthetic data and makes no model call.

## Evaluation

**Pre-registered control, version 3.** The control scores the two-model ensemble on 46 fresh seeds per signal strength on synthetic prices, whether or not the gate passed.

| Signal strength s | Ensemble balanced accuracy, every seed | Pre-registered test | Verdict | Gate passed |
| --- | --- | --- | --- | --- |
| 0.0 | 0.516 | 90% interval 0.510 to 0.522 inside 0.47 to 0.53 | equivalent to 0.50 within 0.03: met | 4 of 46 seeds |
| 0.3 | 0.530 | one-sided 95% lower bound 0.519 (not adjusted for multiple comparisons), Holm-adjusted p below 0.001 | above 0.50: met | 5 of 46 seeds |
| 0.6 | 0.565 | one-sided 95% lower bound 0.547 (not adjusted for multiple comparisons), Holm-adjusted p below 0.001 | above 0.50: met | 11 of 46 seeds |

The superiority tests compare each strength with 0.50, and the 0.03 margin applies only to the equivalence test at zero signal. The lower bound at 0.3 lies inside the zero-signal interval, and no test between signal strengths was pre-registered, so the table supports comparisons with 0.50 only.

**Recorded output.** 314 of 629 resolved calls were correct (0.499, 95% Wilson interval 0.460 to 0.538, assuming independent calls), counting one decision per ticker and day. Detecting 0.55 against 0.50 would need about 780 independent calls under a two-sided test at the 5% level with 80% power, by the normal approximation in `src/aer/evaluation/power.py`. A rule that always says down scores 350 of 629 (0.556) on the same calls. The ML gate predicted on 139 of 2,112 rows, and 64 of the 120 resolved predictions were correct (0.533, 95% Wilson interval 0.444 to 0.620). These recorded predictions carry the LightGBM member's direction when they were recorded with the two-model ensemble and the selected model's direction when recorded before it, while the control scores the calibrated ensemble. The figures were corrected on 17 November 2026.

**Out-of-sample fold.** *Exploratory evaluation: one out-of-sample block, reported as bounds and descriptives; no hypothesis test is reported for this fold.* The fold holds 196 eligible called rows. The row 1 mean of the date-centred score is 0.0106, and means above 0.0456 are ruled out at 95 percent under D = 1, above 0.1213 under D = 10. These limits are sensitivity ranges under an assumed design effect and a normal approximation; with one block, their coverage has not been established. The hit rate is 0.515 (101 of 196), against 0.602 for always-down and an expected 0.570 for a class-matched random caller. The calls said up on 0.158 of rows while 0.398 of outcomes were up. On the 18 rows with a gate output the gate's Brier score is 0.472, its Brier skill against the base rate is -1.12 and its ROC-AUC is 0.417. The base rate in that skill is the up-share of those 18 rows, 6 of 18 (0.333), which reproduces the published -1.1237; the contract's method text names the fold's up-share, 0.398, which would give a different value. The development fold's design effect of the row 1 score is 1.54 over 4 blocks, below the 6-block floor, so the contract labels it unreliable. Every figure here is read from `docs/data`.

**Contract rows with no figure for this fold.** The contract lists these rows and the published files hold no figure for them (row 2d only in part). Each description is the contract's own wording.

| Row | Contract wording | Why there is no figure | Where it is evidenced |
| --- | --- | --- | --- |
| 2d | leave-one-block-out row 1 estimates | Not estimable with one block: the fold has 1 block after merging (row 4), and the contract needs at least 6 for any tested row. The contract's date-level plot of the row 1 score is private and not published. | none in the public files |
| 3 | macro-F1 across CV folds | Not in the public files. The contract lists it as descriptive and reported, not tested. | none in the public files |
| 5 | inference machinery | Method row: the contract labels it method, so it carries no figure. | `docs/prereg/eval-contract-v1.md`, section 2; `src/aer/evaluation/inference.py`; `tests/test_inference.py` |
| 12 | anonymised-prompt control | The contract records it as not run: the store holds no prompt or response text. | `docs/prereg/eval-contract-v1.md`, row 12 of section 3 |
| 13 | minimum detectable effect and the n needed beside every null; size, coverage and power by simulation | Method row: the contract labels it method, so it carries no figure. | `docs/prereg/eval-contract-v1.md`, section 1 (power simulation); `src/aer/evaluation/power_sim.py`; `tests/test_power_sim.py`; the power at 0.55 in `docs/data/eval_edge_bounds.csv` |
| 14 | label-shuffle and future-shift tests; the Kapoor and Narayanan (Patterns, 2023) leakage list mapped to checks; the gate and holdout guard tests | Method row: the contract labels it method, so it carries no figure. | `docs/cards/model-card.md`, Leakage section; `tests/ml/test_leakage.py` |
| 15 | provenance: commit, data, store, manifest and prices-file hashes, seed and config hash per scoring run; model id and prompt hash read "not recorded in the store" | Method row: the contract labels it method, so it carries no figure. | `tests/test_eval_run.py::test_provenance_pins_its_field_list`; the provenance record itself is private |

**Timeline (UTC).** Contract bytes final 2026-12-17 13:50 (sha256 763f3f3b0c501cb8c5f97cd7d8f954fea287b751994ffefb0e2139c547855576), maintainer-reported, not independently verifiable. First opening of the out-of-sample rows 2026-12-19 13:19:43, from the runner's access log, maintainer-reported. Public posting of the digest 2026-12-19 16:59:19, [issue 52](https://github.com/AdiMendelowitz/agentic-equity-research/issues/52). This is a privately specified evaluation plan with post-read public disclosure, not a publicly timestamped preregistration. The public issue documents when the digest was posted, not when the plan was final or when the rows were first opened.

**Provenance.** Each input of the out-of-sample evaluation is bound by its sha256 in the [contract](../prereg/eval-contract-v1.md#1-what-the-hash-binds), and the contract's own digest is on [issue 52](https://github.com/AdiMendelowitz/agentic-equity-research/issues/52). The store, manifest and prices files are private; the code files are in the 0.3.2 release.

| Input | Public | sha256 |
| --- | --- | --- |
| Evaluation contract, `docs/prereg/eval-contract-v1.md` | yes | `763f3f3b0c501cb8c5f97cd7d8f954fea287b751994ffefb0e2139c547855576` |
| Frozen copy of the evaluation store, `eval-frozen-20261212.db` | no | `5ef4d300595bef538aceb3c44877323bf262163374a4efb681479a3be29ac582` |
| Freeze manifest, `manifest-20261212.json` | no | `e4a5b3040991ac0932181b3d5de9364b0994400c3e1f490304d94687d5951f33` |
| Adjusted closes, `prices-20261212.csv` | no | `81e129f91d1c9b435357fd37dd2f7c4163820871d51b76c489a9c243122a6f7f` |
| Scoring code, `src/aer/evaluation/scoring.py` at 0.3.2 | yes | `a7e1ce8de4fb29f79f70904532443c8852446ccb0e995c61473b1eb102dce508` |
| Inference code, `src/aer/evaluation/inference.py` at 0.3.2 | yes | `7f16770c6f91bf87584d94e674533ab7d7de21bb4b0ffe89902b34630827f403` |
| Session calendar, `src/aer/utils/trading_calendar.py` at 0.3.2 | yes | `97efa30c671d5b36a34dfe58cb189fe230e08975847990284895a64cb6076941` |
| Power simulation for row 1, `power-sim-v5.csv` | no | `8047237db829063d6a14c486ca36d29b64674533e6dd4bea3a04b1263b6f59a5` |

**Deviations and unresolved checks.**

| Item | Kind | Consequence for interpretation |
| --- | --- | --- |
| The digest was posted after the out-of-sample rows were first opened. | timing disclosure | Nothing public fixes the plan before the read, so every out-of-sample result is exploratory. |
| An earlier unpublished sizing paragraph (783 times an estimated design effect) was superseded by the contract's fixed D = 3, a value fixed before the digest that governs only the later study (it is in the contract's stopping rule). | analysis change or omission | The later study's size does not depend on any estimate from these data. |
| The row 9 interval was not computed. | analysis change or omission | The gate-value differences are point estimates with no stated uncertainty. |
| The pairing of rows with prices in the private run is not publicly verifiable. | verification limit | The outcomes rest on the private scoring run; the public check is the sha256 pins of the six files. |
| Counts not in the public files: the development fold's denominator flow, and in the out-of-sample fold the calls before eligibility, the resolved count and the split of unresolvable rows by rule. | verification limit | Those steps of the flow cannot be checked against the published files. |
| The relation of the 18 rows with a gate output to the 196 scored rows is not in the public files. | verification limit | The gate figures of rows 9 to 11 describe those 18 rows alone, and whether each is also one of the 196 cannot be checked from the published aggregates. |

## Leakage

One row per item of the leakage taxonomy of Kapoor and Narayanan (Patterns 4(9), 2023).

| Item | Status | Evidence | Argument |
| --- | --- | --- | --- |
| L1.1 No clean separation of training and test data | tested | `tests/test_models_fixes.py::test_no_holdout_or_gap_row_is_used_for_fitting` | The holdout block and the purge gap never reach a fit. |
| L1.1 Separation of the two evaluation folds | private record, not published | private record, not published | The folds are split by write time before any outcome is read, and the runner checks the input hashes before opening a row; its log is private. |
| L1.2 Pre-processing on training and test data together | not verified | `tests/test_models_fixes.py::test_changing_gap_and_holdout_rows_changes_nothing_that_is_fitted` | The holdout cannot move a fitted scaler, but no test pins that the scaler is refitted inside each cross-validation fold. |
| L1.3 Feature selection on training and test data | not applicable | `src/aer/ml/constants.py` (`FEATURE_COLS`) | The feature list is fixed in code; nothing selects features from data. |
| L1.4 Duplicates | tested | `tests/test_evaluation.py::test_init_db_refuses_a_store_with_duplicates_and_leaves_it_unchanged` | The store refuses a second row for a ticker-day, and the scoring counts duplicate ticker-sessions (none in the out-of-sample fold). |
| L2 Illegitimate features | tested | `tests/ml/test_leakage.py::test_features_do_not_depend_on_future_bars` | Every feature is computed from bars up to its row; two Ichimoku columns are excluded for this reason. |
| L2 LLM look-ahead | not verified | private record, not published | The store records no model id per call, so a model's training cutoff cannot be compared with the brief dates; a model that saw later prices could carry outcome knowledge. |
| L3.1 Temporal leakage | tested | `tests/ml/test_leakage.py::test_label_is_forward_return_at_horizon`, `tests/test_scoring.py::test_base_rate_pool_is_past_only_over_both_folds_and_needs_twenty_rows` | Labels look forward only to their horizon, and the past up-rate benchmark uses rows resolved before the brief date. |
| L3.2 Non-independence between training and test (ML folds) | tested | `tests/ml/test_leakage.py::test_purge_gap_geometry` | A 10-bar purge gap separates folds whose labels span 5 bars. |
| L3.2 Non-independence between the evaluation folds | not verified | not verified | The folds are split by write time, so the 5-session labels of the last development rows can overlap the first out-of-sample rows; the effect was not measured. |
| L3.3 Sampling bias in the test distribution | not verified | `docs/prereg/eval-contract-v1.md` (universe) | The 51 names were chosen by the author and the selection date was not recorded, so results hold for these names only. |

## Effective configuration

The LightGBM classifier sets `subsample=1.0` and leaves `subsample_freq` at 0, so every tree is grown on all training rows. Earlier releases set `subsample=0.8`, which LightGBM ignores while `subsample_freq` is 0, its documented default. No fit in this repository, the pre-registered control included, used row subsampling, and the change to 1.0 moves no fitted model and no published figure. `tests/ml/test_lgbm_config.py` pins both settings and checks that a fit with `subsample=0.5` and no frequency grows the same trees as the stated configuration.

## Limitations

- Samples are small, with 629 resolved calls and 120 resolved ML predictions.
- The control uses one synthetic signal family. It shows the harness can find that signal and does not show that real prices carry one.
- In version 3 the model scores slightly above 0.50 on pure noise, within the pre-registered margin, and the cause is not identified.
- Only the LightGBM member is Platt-calibrated.
- Recorded calls are scored by direction at zero on adjusted closes, while the ML label is a five-day return above a 10 basis point cost on split-adjusted, dividend-unadjusted closes.
- The 139 published ML predictions were recorded under earlier rules, which kept the LightGBM member's direction once the two-model ensemble was added and the selected model's direction before it.
- Rows recorded before 0.4.6 carry the direction of one member, so they come from a different predictor from the rows recorded after it.
- The final models are fitted on the cross-validation block only, and the live prediction is made 97 bars after the last fitted row on the default three-year frame (756 bars), while the gate was measured across a gap of 10 bars. The validation therefore does not reflect that distance, and the effect on accuracy was not measured.
- Briefs are scored against a five-day move, while the underlying thesis spans weeks to months.
- Live mode is absent.

## Ethical and risk considerations

The outputs give no advice and should not inform any financial decision. The repository has no live mode. The demo data are synthetic and no real company appears in it. Null and corrected results are published with the figures they replace.
