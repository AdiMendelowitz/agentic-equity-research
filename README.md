<div align="center">

# agentic-equity-research

**A leakage-tested ML harness for five-day equity forecasts.**

It asks one question and publishes the answer, whatever it is: do the models, or a team of LLM agents, call five-day moves better than simple rules?

[![CI](https://github.com/AdiMendelowitz/agentic-equity-research/actions/workflows/ci.yml/badge.svg)](https://github.com/AdiMendelowitz/agentic-equity-research/actions/workflows/ci.yml)
[![Report](https://img.shields.io/badge/evaluation%20report-live-0891B2?style=flat-square)](https://adimendelowitz.github.io/agentic-equity-research/)
[![Pre-registered](https://img.shields.io/badge/control%20v3-pre--registered-7C3AED?style=flat-square)](https://github.com/AdiMendelowitz/agentic-equity-research/issues/1)
[![Python 3.12 to 3.14](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-334155?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-059669?style=flat-square)](LICENSE)

Start with the [evaluation report](https://adimendelowitz.github.io/agentic-equity-research/), the [model card](docs/cards/model-card.md) or the [quick start](#quick-start).

</div>

> [!CAUTION]
> A research demonstration, not investment advice and not a trading system. By default it runs offline on synthetic data and makes no model call.

The report is rebuilt from `docs/data` on every push by its own workflow, with the hash of each input in its footer.

| **0.565** | **101 of 196** | **82%** | **1,100+** |
| :-- | :-- | :-- | :-- |
| <sub>balanced accuracy at the strongest injected signal, against 0.50 for chance</sub> | <sub>out-of-sample calls right, against 118 for always saying down</sub> | <sub>of 7,033 model calls served by free providers</sub> | <sub>tests on Python 3.12, 3.13 and 3.14</sub> |

## The answer in one table

| Question | Evidence | Answer |
| --- | --- | --- |
| Can the harness find a signal that exists? | Pre-registered control on synthetic prices, 46 seeds per signal strength | Yes. The ensemble reaches balanced accuracy 0.530 and 0.565 at the two signal strengths, both above 0.50 after a Holm adjustment, and stays within 0.03 of chance with no signal. |
| Do the recorded calls beat simple rules? | Development sample, 629 resolved calls | No. The calls were right on 314 of 629, and always saying down was right on 350 of 629. |
| Does that hold out of sample? | One exploratory block, 196 eligible rows | No. The calls were right on 101 of 196, and always saying down on 118. |
| Does the ML gate add value? | The 18 out-of-sample rows with a gate output | Not shown. Its Brier skill against the base rate is negative. |
| Do five agents beat one well-prompted model? | Nothing yet | Not tested yet. It is item 5 on the roadmap. |

The interesting result is the boundary: the harness detects an injected signal, and on real calls it finds none it can tell apart from chance.

<p align="center"><img src="docs/img/hero_evidence.svg" alt="Recorded hit rate against two simple rules, the pre-registered control and model calls by routing tier" width="900"></p>

## The ML

**Task.** Binary classification per ticker and day: does the five-day forward return exceed the 10 basis point round-trip cost? Labels use split-adjusted closes, and every feature is computed from bars up to its own row.

**Models.** LightGBM and class-balanced logistic regression, each behind a standard scaler, on 37 indicator and rolling-window features (`src/aer/ml/`). The configuration that actually ran is stated in the [model card](docs/cards/model-card.md), down to a `subsample` setting LightGBM silently ignored.

**Validation.** Purged time-series cross-validation with five folds of 55 bars, a 10-bar purge gap (twice the label horizon) and a final 15% holdout that no fit ever sees. The picture below is drawn by the code's own splitter, so it cannot drift from the implementation.

<p align="center"><img src="docs/img/cv_geometry.svg" alt="Purged time-series cross-validation folds, purge gaps and the holdout block, drawn from the code" width="760"></p>

**Calibration and abstention.** A Platt sigmoid is fitted on pooled out-of-fold LightGBM probabilities, and the two members are combined by an F1-weighted soft vote. A gate abstains when cross-validated macro F1 is too low or too unstable, so a model with no skill issues no call.

**Leakage, tested.** Future-bar mutation, label alignment, purge-gap geometry and holdout isolation each have a test, and the model card maps every item of the Kapoor and Narayanan (2023) leakage taxonomy to a test, an argument or an honest "not verified". Three leakage defects in releases up to v0.1.2 were fixed in v0.1.3, each with a test.

**Inference.** Recorded calls are scored with a date-centred Pesaran and Timmermann score, sign-flip tests over date blocks and a wild cluster bootstrap, with their size and coverage checked by simulation (`src/aer/evaluation/inference.py`, `power_sim.py`).

## Results at a glance

**Out-of-sample evaluation, version 0.4.0.** *Exploratory evaluation: one out-of-sample block, reported as bounds and descriptives; no hypothesis test is reported for this fold.*

- Over 196 eligible called rows the row 1 mean of the date-centred score is 0.0106. At D = 1, means above 0.0456 are ruled out at 95 percent under that D; at D = 10, means above 0.1213 are. These limits are sensitivity ranges under an assumed design effect and a normal approximation; with one block, their coverage has not been established.
- The calls were right on 101 of 196 rows (0.515). A rule that always says down was right on 118 (0.602), and a class-matched random caller is expected to be right on 111.7 (0.570).
- The calls said up on 31 rows (0.158), while 78 outcomes were up (0.398).
- The gate's Brier skill against the base rate is -1.12 over 18 rows.

On the development sample:

- **No measurable edge on recorded output.** 314 of 629 resolved calls were correct (0.499, 95% Wilson interval 0.460 to 0.538, assuming independent calls), counting one decision per ticker and day, and detecting 0.55 against 0.50 would need about 780 independent calls under a two-sided test at the 5% level with 80% power. A rule that always says down scores 350 of 629 (0.556) on the same calls, which describes this one period and is not a tested comparison. These figures are aggregates extracted from the private development store and cannot be regenerated from this repository, while the control, the power calculation and every interval are computed here. They were corrected on 17 November 2026, and the correction note is under "What the evaluation found".

## Quick start

The package needs Python 3.12 to 3.14 (3.14 is the default) and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run aer-demo   # five synthetic tickers, offline, no model call
uv run python docs/report/reproduce.py --skip-control   # rebuild the figures, compare them with the committed ones, check the report builds
uv run python docs/report/reproduce.py                  # the same, and re-run the pre-registered control and compare its CSV byte for byte
```

<details>
<summary>Sample output of <code>uv run aer-demo</code> (excerpt from a fresh-clone check: banner, two of five briefs, summary)</summary>

```text
SYNTHETIC DATA
No market data and no real company.
Demonstration output of a research pipeline. Not investment advice.
Author: Adi Mendelowitz

Brief: SYN4
  Sessions: 700
  Close: 93.79
  RSI: 33.56
  SMA50: 101.42
  Recent trend: FALLING
  ML gate: predicted, calibrated probability of an up move 0.69

Brief: SYN5
  Sessions: 700
  Close: 84.14
  RSI: 35.98
  SMA50: 88.66
  Recent trend: FALLING
  ML gate: abstained, cross-validation score below the gate threshold
  Cross-validated macro F1: 0.50

Tickers: 5, predicted: 1, elapsed seconds: 13.5
```

</details>

The demo computes indicators, signals and the ML gate locally on synthetic prices and scores its own output. Only the published aggregates in `docs/data` were scored on real output, and no real company appears in the demo.

## Does the harness detect a signal that exists?

A null result means little unless the harness can find a signal when one is there. The control injects a signal of strength s into synthetic prices (1,500 sessions per seed) and scores balanced accuracy, whose expected value without skill is 0.50 at any class balance.

<p align="center"><img src="docs/img/detection_curve_v3.svg" alt="Control version 3 balanced accuracy by signal strength, with per-seed points, intervals and the pre-registered margin" width="720"></p>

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
    classDef gen fill:#0F172A,stroke:#F472B6,stroke-width:1.5px,color:#F1F5F9
    classDef data fill:#0F172A,stroke:#38BDF8,stroke-width:1.5px,color:#F1F5F9
    classDef model fill:#0F172A,stroke:#34D399,stroke-width:1.5px,color:#F1F5F9
    classDef ref fill:#0F172A,stroke:#FBBF24,stroke-width:1.5px,color:#F1F5F9
    classDef verdict fill:#0F172A,stroke:#C4B5FD,stroke-width:1.5px,color:#F1F5F9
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

<p align="center"><img src="docs/img/detection_curve.svg" alt="Control version 2, model and oracle balanced accuracy against signal strength, with ceiling and 0.50 line" width="680"></p>

The negative control was met narrowly. At zero signal the upper bound of the interval is only 0.002 above 0.50, and the mean sits below 0.50; the interval includes 0.50, which does not make the model equivalent to chance. At s = 0.6 the model's margin over chance is 0.074, against 0.202 for the oracle. The gate fired in 20%, 20% and 30% of seeds as the signal grew, and the paired comparison on the report page found no clear change in how often it passed.

The first run failed as a design and stays on record in `docs/data/detection_curve_run1.csv`. Its injected signal fed back on itself, which turned the strongest setting into a runaway trend, and raw accuracy tracked the label base rate. Version 2 removed the feedback and switched to balanced accuracy. The run of 10 November 2026 predates version 0.1.3, and version 3 supersedes it. The command is `uv run python docs/report/run_control.py`, which writes over the committed `docs/data/detection_curve.csv`, so restore that file with git after a run; the committed file is the run of 10 November 2026, which reproduces from the code of that day but not from the current code, whose replay differs in all 60 rows (`docs/prereg/control-v3-deviations.md`).

</details>

## What the evaluation found

### Out-of-sample fold, version 0.4.0

*Exploratory evaluation: one out-of-sample block, reported as bounds and descriptives; no hypothesis test is reported for this fold.*

The contract's bytes were final on 2026-12-17 at 13:50 UTC and the out-of-sample rows were first opened on 2026-12-19 at 13:19:43 UTC, both maintainer-reported and not independently verifiable; the digest was posted publicly at 16:59:19 UTC that day in [issue 52](https://github.com/AdiMendelowitz/agentic-equity-research/issues/52). This is a privately specified evaluation plan with post-read public disclosure, not a publicly timestamped preregistration. The public issue documents when the digest was posted, not when the plan was final or when the rows were first opened.

**Verify it yourself.** The contract is [docs/prereg/eval-contract-v1.md](docs/prereg/eval-contract-v1.md), sha256 `763f3f3b0c501cb8c5f97cd7d8f954fea287b751994ffefb0e2139c547855576`. This prints it:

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
    briefs[(2,321 briefs, one per ticker-day)] --> hold([1,572 HOLD, no scored outcome])
    briefs --> actionable[749 BUY, SELL or AVOID]
    actionable --> unresolved([120 not resolved])
    actionable --> resolved[629 resolved against a five-day return]
    resolved --> correct([314 correct, 0.499])
    resolved --> incorrect([315 incorrect])
    classDef total fill:#0F172A,stroke:#38BDF8,stroke-width:1.5px,color:#F1F5F9
    classDef out fill:#1E293B,stroke:#94A3B8,stroke-width:1.5px,color:#F1F5F9
    classDef scored fill:#0F172A,stroke:#C4B5FD,stroke-width:1.5px,color:#F1F5F9
    classDef good fill:#0F172A,stroke:#34D399,stroke-width:1.5px,color:#F1F5F9
    classDef bad fill:#0F172A,stroke:#F87171,stroke-width:1.5px,color:#F1F5F9
    class briefs,actionable total
    class hold,unresolved out
    class resolved scored
    class correct good
    class incorrect bad
```

**Correction, 17 November 2026.** The aggregates first published on 9 November counted same-day reruns of the pipeline as separate calls. Of the 2,609 rows first published, 288 were second or later runs of a ticker-day already in the store. The 78 of them that were resolved calls had been scored against the same five-day outcome as the first run, so they were not independent observations. Every figure on recorded output in this README and on the report page now counts one decision per ticker-day and keeps the first run of each day. The scored cohort moved from 342 correct of 707 (0.484) to 314 of 629 (0.499), and the resolved ML predictions from 74 correct of 145 to 64 of 120. Keeping the last run of each day instead gives the same 314 of 629, and 63 of 121 for the ML predictions. Under each counting rule, recorded accuracy stays close to 0.50. The cause was evaluation writes without a run identifier. Since version 0.2.0 the store accepts one write per ticker-day, and the first run of a day is the one kept.

From version 0.2.0 the evaluation store enforces the same rule when it writes. Each row carries the identifier of the pipeline run that wrote it, a second write for a ticker-day keeps the first row and is logged, and a store that already holds more than one row for a ticker-day is refused until an explicit clean-up step keeps the first row of each day. No published figure changes.

<p align="center"><img src="docs/img/calibration.svg" alt="Hit rate by conviction bin with intervals, against the 0.50 line" width="640"></p>

Detecting a hit rate of 0.55 against 0.50 with 80% power at a two-sided 5% level needs about 780 independent resolved calls (783 by `src/aer/evaluation/power.py`). The sample has 629, and overlapping five-day windows make the independent count lower. The published evaluation could not distinguish a small edge from none.

<details>
<summary>Results by conviction, recommendation and ML gate (descriptive only)</summary>

By conviction bin, the 0.6 bin scored 119 of 261 (0.456), the 0.7 bin 174 of 316 (0.551) and the 0.8 bin 19 of 48 (0.396); the other three bins hold the remaining 4 resolved calls, 2 of them correct. By recommendation, BUY scored 104 of 244 (0.426), SELL 107 of 217 (0.493) and AVOID 103 of 168 (0.613). None of the 1,572 HOLD rows has a scored outcome. The ML gate predicted on 139 of 2,112 rows, and 64 of the 120 resolved predictions were correct (0.533, 95% Wilson interval 0.444 to 0.620); those recorded predictions carry the LightGBM member's direction, or the selected model's for any recorded before the two-model ensemble was added, while the control scores the calibrated ensemble.

</details>

## How it works

```mermaid
flowchart TD
    request([Ticker and date requested]) --> ind[Deterministic indicators]
    ind --> agents
    subgraph agents [Five agents in parallel]
        direction LR
        fund[Fundamental]
        tech[Technical]
        sent[Sentiment]
        macro[Macro]
        pos[Positioning]
        fund ~~~ tech ~~~ sent ~~~ macro ~~~ pos
    end
    agents --> synth[Synthesis] --> post[Post-processing] --> gate{Cross-validation passes the gate?}
    gate -->|Yes| calib[Prediction with ensemble probability]
    gate -->|No| abstain[Abstain, no ML prediction]
    calib --> brief([Brief stored for scoring])
    abstain --> brief
    agents -.->|model calls| routing[[Model routing, cheapest first]]
    synth -.-> routing
    routing -.-> ledger[(Usage ledger)]
    classDef terminal fill:#1E293B,stroke:#94A3B8,stroke-width:1.5px,color:#F1F5F9
    classDef code fill:#0F172A,stroke:#38BDF8,stroke-width:1.5px,color:#F1F5F9
    classDef agent fill:#0F172A,stroke:#C4B5FD,stroke-width:1.5px,color:#F1F5F9
    classDef llm fill:#0F172A,stroke:#F472B6,stroke-width:1.5px,color:#F1F5F9
    classDef ml fill:#0F172A,stroke:#34D399,stroke-width:1.5px,color:#F1F5F9
    classDef stop fill:#0F172A,stroke:#F87171,stroke-width:1.5px,color:#F1F5F9
    classDef paid fill:#0F172A,stroke:#FBBF24,stroke-width:1.5px,color:#F1F5F9
    class request,brief terminal
    class ind,post,ledger code
    class fund,tech,sent,macro,pos agent
    class synth llm
    class gate,calib ml
    class abstain stop
    class routing paid
```

Cyan boxes are deterministic code, violet the agents, pink the synthesis model call, emerald the ML gate, ruby an abstention and amber the routing layer, drawn as a predefined process and expanded below.

- **Multi-agent pipeline.** Five agents and one synthesis node built with LangGraph, in `src/aer/graph.py` and `src/aer/agents/`.
- **Python-first signals.** Thresholds and classifications run as deterministic code before any model call, in `src/aer/indicators/` and `src/aer/utils/python_replacements.py`.
- **Evaluation.** A scorer for recorded calls (direction of the five-day move, `weekly_scorer.py`), a scoring spec with a resolution rule for every output class of the synthetic demo, and power arithmetic, in `src/aer/evaluation/`.
- **Operations.** A prefetch manifest, a run heartbeat and run history, in `src/aer/prefetch/`, `src/aer/utils/pipeline_heartbeat.py` and `docs/data/run_history.csv`, where 22 of 29 scheduled runs completed with exit code 0.

### Cost-governed model routing

Each model call tries the free providers first and reaches the paid model only when they fail or the prompt exceeds their context limit. Of 7,033 model calls logged over 33 runs, 1,238 (18%) were served by the paid fallback. That is a share of calls, not of tokens or cost; `docs/data/llm_usage.jsonl` holds the token totals.

<details>
<summary>The routing cascade, step by step</summary>

```mermaid
flowchart TD
    begin([Model call requested]) --> tier{Valid tier?}
    tier -->|No| valueerror([ValueError])
    tier -->|Yes| fits{Prompt within the free context limit?}
    fits -->|Yes| primary[Primary free provider]
    primary --> ok1{Usable response, JSON when required?}
    ok1 -->|Yes| done([Response returned, usage metered])
    ok1 -->|No| secondary[Secondary free provider]
    secondary --> ok2{Usable response, JSON when required?}
    ok2 -->|Yes| done
    ok2 -->|No| local{Local Ollama running?}
    fits -->|No| local
    local -->|Yes| ollama[Local model]
    ollama --> ok3{Usable response, JSON when required?}
    ok3 -->|Yes| done
    ok3 -->|No| paid[Paid fallback model]
    local -->|No| paid
    paid --> ok4{Call succeeded?}
    ok4 -->|Yes| fallback([Response returned, marked as fallback])
    ok4 -->|No| error([RuntimeError with the failure chain])
    classDef terminal fill:#1E293B,stroke:#94A3B8,stroke-width:1.5px,color:#F1F5F9
    classDef decision fill:#0F172A,stroke:#C4B5FD,stroke-width:1.5px,color:#F1F5F9
    classDef free fill:#0F172A,stroke:#6EE7B7,stroke-width:1.5px,color:#F1F5F9
    classDef paid fill:#0F172A,stroke:#FBBF24,stroke-width:1.5px,color:#F1F5F9
    classDef good fill:#0F172A,stroke:#34D399,stroke-width:1.5px,color:#F1F5F9
    classDef bad fill:#0F172A,stroke:#F87171,stroke-width:1.5px,color:#F1F5F9
    class begin terminal
    class tier,fits,ok1,ok2,local,ok3,ok4 decision
    class primary,secondary,ollama free
    class paid paid
    class done,fallback good
    class valueerror,error bad
```

Light emerald steps cost nothing per call, amber is the paid model, violet diamonds are checks, emerald ends return a response and ruby ends raise an error. The cascade is in `src/aer/utils/llm_client.py` and the ledger in `src/aer/utils/usage_meter.py`.

</details>

## Engineering at a glance

| Area | What is in place | Where |
| --- | --- | --- |
| Model routing | Four-step provider cascade with the paid model only as fallback, and a usage ledger that counts calls without usage instead of estimating them | `src/aer/utils/llm_client.py`, `usage_meter.py` |
| ML | LightGBM and logistic regression, purged time-series cross-validation, out-of-fold Platt calibration, a holdout block no fit sees, and a gate that abstains | `src/aer/ml/` |
| Leakage | Future-bar mutation, label alignment, purge-gap geometry and holdout isolation tested | `tests/ml/test_leakage.py`, `tests/test_models_fixes.py` |
| Pre-registration | Specification and analysis code hashed in a public issue before the first results commit | `docs/prereg/control-v3.md`, [issue 1](https://github.com/AdiMendelowitz/agentic-equity-research/issues/1) |
| Reproducibility | Report and figures rebuilt from `docs/data` on every push, input hashes in the page footer, byte-identical figure builds tested, and one command that re-runs the control and the figures, compares the control CSV byte for byte, and the figure SVGs after normalising the sign of zero and hashed element ids, with the committed files, and checks that the report page builds and is not empty | `docs/report/reproduce.py`, `.github/workflows/pages.yml` |
| Documentation | A data card and a model card, including the configuration that actually ran | [`docs/cards/`](docs/cards/model-card.md) |
| Release safety | Hermetic imports with sockets refused, redaction scan, gitleaks, licence audit and a mypy ceiling | `tests/test_hermetic.py`, `tools/` |
| Backtesting | A vectorised daily engine with next-day execution, explicit round-trip costs and empyrical metrics, written without `backtrader` | `src/aer/backtesting/`, `tests/backtesting/` |
| Decisions | Five architecture decision records, each naming the tests that enforce it | [`docs/adr/`](docs/adr/README.md) |

Every change is checked locally, released from a private repository as one exported commit, and checked again in public CI.

<details>
<summary>How a change reaches the public repository</summary>

```mermaid
flowchart TD
    start([Change ready in the private repository]) --> fix[Formatter and safe linter fixes]
    fix --> check[Lint, format, type ceiling and tests]
    check --> passed{All checks pass?}
    passed -->|No| notlanded([Not landed, nothing committed])
    passed -->|Yes| land[Land as one private commit]
    land --> export[Export the files tracked at HEAD]
    export --> scans[gitleaks, redaction scan and fresh-environment quick start]
    scans --> clean{Export clean?}
    clean -->|No| stopped([Release stopped, nothing pushed])
    clean -->|Yes| owner{Owner types publish?}
    owner -->|No| stopped
    owner -->|Yes| push[Push one commit to the public repository]
    push --> ci[CI on Python 3.12, 3.13 and 3.14 with scans and the offline demo]
    push --> pages[Pages runs the report tests and rebuilds figures and report from docs/data]
    ci --> green{CI green?}
    green -->|Yes| published([Release reported green])
    green -->|No| failed([Release reported failed])
    pages --> sitecheck{Tests and site scan pass?}
    sitecheck -->|Yes| deployed([Report page deployed])
    sitecheck -->|No| notdeployed([Page not deployed])
    classDef terminal fill:#1E293B,stroke:#94A3B8,stroke-width:1.5px,color:#F1F5F9
    classDef step fill:#0F172A,stroke:#38BDF8,stroke-width:1.5px,color:#F1F5F9
    classDef decision fill:#0F172A,stroke:#C4B5FD,stroke-width:1.5px,color:#F1F5F9
    classDef human fill:#0F172A,stroke:#F472B6,stroke-width:1.5px,color:#F1F5F9
    classDef good fill:#0F172A,stroke:#34D399,stroke-width:1.5px,color:#F1F5F9
    classDef bad fill:#0F172A,stroke:#F87171,stroke-width:1.5px,color:#F1F5F9
    class start terminal
    class fix,check,land,export,scans,push,ci,pages step
    class passed,clean,green,sitecheck decision
    class owner human
    class published,deployed good
    class notlanded,stopped,failed,notdeployed bad
```

Cyan steps run automatically, violet diamonds are automatic checks, the pink diamond is the one human decision, emerald ends are success and ruby ends are failures. The release script waits for the CI run and reports its result.

</details>

## What the tests check

- **Leakage.** `tests/ml/test_leakage.py` covers label alignment, future-bar mutation and purge-gap geometry. `tests/test_models_fixes.py` checks the purge gap before the holdout block, that no holdout row reaches any fit, and that the logged Brier score is out of fold.
- **Hermetic imports.** `tests/test_hermetic.py` imports every module in a fresh process with Python socket connections refused and no database file or credentials.
- **Data gates.** `tests/test_gates.py` checks the published data schemas and keeps the demo package out of ML and evaluation code.
- **Publication checks.** A redaction scan (`tools/redact_check.py`), a secrets scan (gitleaks) and a licence audit that fails on GPL and AGPL licence names in the locked environment run in CI.
- **Pre-registered analysis.** `tests/test_control_v3.py` pins the equivalence, Holm and paired-gap rules on hand-built cases and checks that the specification text states the same constants as the code.
- **Figures and README.** `tests/test_report_figures.py` rebuilds every figure twice and requires byte-identical output that matches the committed files. `tests/test_readme_figures.py` checks that the README figures use the pre-registered intervals and the code's fold layout, and that the counts in this README match the data they are drawn from.
- **Backtesting.** `tests/backtesting/test_engine.py` checks next-day execution, the cost of an entry, an exit and a flip, metrics against hand-computed values, and that changing a later price leaves every earlier result unchanged.
- **Types.** mypy runs in CI against a fixed ceiling of 62 known errors (`tools/mypy_ratchet.py`). A run above the ceiling fails; the ceiling is lowered by hand as errors are fixed, and it compares counts, not which errors.
- **Versions.** CI runs the test suite and a blocking offline demo on Python 3.12, 3.13 and 3.14.

## Limits

- Open defects found by outside review are tracked as public issues labelled known-limitation, with an overview in [issue 26](https://github.com/AdiMendelowitz/agentic-equity-research/issues/26).

<details>
<summary>Every known limit, in full</summary>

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
- The gate applies its cross-validation criteria to the better single model, and since 17 November 2026 the brief carries that model's prediction, with the two-model ensemble probability beside it. The 139 published ML predictions (120 resolved) were recorded under earlier rules, which kept the LightGBM member's direction once the two-model ensemble was added and the selected model's direction before it. The holdout Brier comparison is logged as a diagnostic and gates nothing.
- The report page is deployed by its own workflow after the report tests and the redaction scan; it does not wait for the main CI run.
- Briefs are scored against a five-day move, while the underlying thesis spans weeks to months.
- The published aggregates were not re-scored with the HOLD rule, which was defined after they were seen.
- `numba` is overridden in `pyproject.toml` so that `pandas-ta` resolves on Python 3.14.
- LightGBM's `subsample` read 0.8 in earlier releases with no `subsample_freq`, so no fit made by this code, the control included, used row subsampling. It now reads 1.0, which states the configuration that ran and changes no fit.
- Live mode is absent.

</details>

## Roadmap

The next release is about the ML, in this order:

1. **One prediction, end to end.** The brief's direction and the probability beside it come from the same model, and reloading the saved artefact reproduces both.
2. **Ablations and baselines on one cohort.** Past-only prevalence, a momentum rule, logistic regression, LightGBM and both blends, with feature families added and removed one at a time, reported as paired differences by date block.
3. **Calibration that is measured.** Raw against calibrated for each member and the blend, with Brier score, log loss and reliability diagrams with bin counts.
4. **A conformal gate.** Adaptive conformal abstention tested against the current gate, random abstention and a probability-margin rule at the same answer rate, with risk and coverage curves.
5. **One agent against five.** The single well-prompted model, repeated single-agent sampling and the five-agent graph under a matched token budget, with cost and latency beside accuracy.
6. **LLM look-ahead, measured prospectively.** Pinned model snapshots, a model id and prompt hash per call, and masked against unmasked inputs on the same cases.

## Author and licence

Built by Adi Mendelowitz ([adimendelowitz.dev](https://adimendelowitz.dev)). To cite this repository, use the "Cite this repository" button, which reads `CITATION.cff`.

MIT licence. This repository is a demonstration and is not investment advice.
