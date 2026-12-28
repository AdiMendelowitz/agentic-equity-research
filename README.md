<h1 align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/banner.dark.svg">
  <img src="docs/img/banner.svg" alt="Agentic Equity Research. Four headline figures, each with its baseline, under the agent pipeline" width="1000">
</picture></h1>

<p align="center"><a href="https://github.com/AdiMendelowitz/agentic-equity-research/actions/workflows/ci.yml"><img src="https://github.com/AdiMendelowitz/agentic-equity-research/actions/workflows/ci.yml/badge.svg" alt="CI status"></a> <a href="https://adimendelowitz.github.io/agentic-equity-research/"><img src="https://img.shields.io/badge/evaluation%20report-live-1F7258?labelColor=1F242B&style=flat-square" alt="evaluation report live"></a> <a href="https://github.com/AdiMendelowitz/agentic-equity-research/issues/1"><img src="https://img.shields.io/badge/control%20v3-pre--registered-6A4BA8?labelColor=1F242B&style=flat-square" alt="control v3 pre-registered"></a> <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%20to%203.14-2E6F8E?labelColor=1F242B&style=flat-square" alt="python 3.12 to 3.14"></a> <a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-5D6673?labelColor=1F242B&style=flat-square" alt="licence MIT"></a></p>

<p align="center"><a href="https://adimendelowitz.github.io/agentic-equity-research/">Evaluation report</a>&emsp;<a href="#quick-start">Run the offline demo</a>&emsp;<a href="docs/cards/model-card.md">Model card</a></p>

> [!CAUTION]
> A research demonstration, not investment advice and not a trading system. By default it runs offline on synthetic data and makes no model call.

The evaluation harness detects a signal planted in synthetic prices, yet on the synthetic bench the ML blend scored worse than a past-only up-rate, and recorded calls did not beat a rule that always says down: right on 314 of 629 against 350 of 629.

## <img src="docs/img/icons/answer.svg" width="26" height="26" alt=""> The answer in one picture

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/answer.dark.svg">
  <img src="docs/img/answer.svg" alt="Five questions with a coloured verdict each, the evidence chart beside each, and model calls by venue" width="900">
</picture></p>

<details><summary>The same answer as a table</summary>

| Question | Evidence | Answer |
| :-- | :-- | :-- |
| Can the harness find a signal that exists? | Pre-registered control, 46 seeds per strength | Yes. 0.530 and 0.565 at the two strengths, both above 0.50 after a Holm adjustment |
| Do recorded calls beat simple rules? | Development sample, 629 resolved calls | No. Right on 314 of 629, always down on 350 |
| Does that hold out of sample? | One exploratory block, 196 rows | No. Right on 101 of 196, always down on 118 |
| Does the ML gate add value? | 18 out-of-sample rows | Not shown. Its Brier skill is negative |
| Do five agents beat one model? | Nothing yet | Not tested. Roadmap item 4 |

</details>

## <img src="docs/img/icons/ml.svg" width="26" height="26" alt=""> The ML

**Task.** Does the five-day forward return beat a 10 basis point round-trip cost, per ticker and day? Every feature is computed from bars up to its own row.

**Models.** LightGBM, Platt-calibrated out of fold, and an uncalibrated logistic regression on 37 features, combined by an F1-weighted vote, behind a gate that abstains when cross-validation is weak. The model runs after the agents and synthesis as an abstaining second opinion: the gate decides only whether the ML prediction is shown, and no agent or synthesis step reads it. The blend's probability is the scored number, and the direction follows it at 0.5. The [model card](docs/cards/model-card.md) states the configuration that actually ran.

**Validation.** Purged folds of 55 bars, a 10-bar purge gap and a 15% holdout no fit sees, drawn here by the code's own splitter.

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/cv_geometry.dark.svg">
  <img src="docs/img/cv_geometry.svg" alt="Purged time-series cross-validation folds, purge gaps and the holdout block, drawn from the code" width="760">
</picture></p>

**Leakage, tested.** Future-bar mutation, label alignment, purge-gap geometry and holdout isolation each have a test, and three leakage defects in releases up to v0.1.2 were fixed in v0.1.3.

Open these first: [the purged splitter](src/aer/ml/models.py#L228)&emsp;[the future-bar leakage test](tests/ml/test_leakage.py#L72)&emsp;[the evaluation scorer](src/aer/evaluation/scoring.py#L280)

**Bench.** On synthetic panels with a known signal, the bench, fixed and hashed before any of its results existed, tested six questions about the ML. Of the six pre-registered comparisons, 5 significantly favoured the method the question asks about after a Holm adjustment, 1 significantly favoured its comparator, 0 showed no effect of interest and 0 were inconclusive. The [evaluation page](docs/evaluation.md) gives each one. The comparator that won is the past-only up-rate: with a signal planted in every ticker, the blend refitted on every labelled row had a log loss 0.0330 nats higher than that rate's, and the released blend, which holds out its last 15% of rows, did worse still (P1). All five favourable results compare versions of the ML with each other. In every signal cell the momentum rule and pooled calibrated LightGBM had a lower median log loss than the up-rate, and the blend and per-ticker LightGBM a higher one. The conformal gate's result carries a flag, because the two gates' answer rates were not matched.

## <img src="docs/img/icons/results.svg" width="26" height="26" alt=""> Results at a glance

On the development sample the recorded calls were right on 314 of 629, and always saying down was right on 350 of 629. In the one out-of-sample block they were right on 101 of 196, against 118 for always saying down. One block allows no hypothesis test, so no claim of skill and no claim of its absence follows.

> [!NOTE]
> The bounds, the contract timeline, what the evaluation supports and the 17 November correction are on the [evaluation page](docs/evaluation.md).

## <img src="docs/img/icons/control.svg" width="26" height="26" alt=""> Does the harness detect a signal that exists?

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/detection_curve_v3.dark.svg">
  <img src="docs/img/detection_curve_v3.svg" alt="Control version 3 balanced accuracy by signal strength, with per-seed points, intervals and the pre-registered margin" width="900">
</picture></p>

| Signal strength s | Ensemble balanced accuracy, every seed | Verdict |
| --- | --- | --- |
| 0.0 | 0.516 | Equivalent to 0.50 within 0.03 |
| 0.3 | 0.530 | Above 0.50 after a Holm adjustment |
| 0.6 | 0.565 | Above 0.50 after a Holm adjustment |

The control is pre-registered. The intervals, the earlier controls and the 22 November 2026 correction are on the [evaluation page](docs/evaluation.md#does-the-harness-detect-a-signal-that-exists).

## <img src="docs/img/icons/routing.svg" width="26" height="26" alt=""> Model calls, routed like orders

Every model call is routed the way a broker routes an order for best execution: the free venues are tried first, and the paid model fills only what they reject or cannot take.

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/routing.dark.svg">
  <img src="docs/img/routing.svg" alt="Model calls routed cheapest venue first, with calls filled at each venue" width="900">
</picture></p>

<details><summary><strong>Token P&L, 30 September to 9 November 2026, 33 runs</strong></summary>

| Line | Calls | Input tokens | Output tokens | Share of tokens |
| :-- | --: | --: | --: | --: |
| NVIDIA NIM (free) | 3,121 | 4,522,900 | 2,810,523 | 45.0% |
| Groq (free) | 2,674 | 4,567,378 | 2,116,723 | 41.0% |
| **Free venues, subtotal** | **5,795** | **9,090,278** | **4,927,246** | **86.0%** |
| Anthropic (paid fallback) | 1,238 | 1,180,834 | 1,094,739 | 14.0% |
| **Total** | **7,033** | **10,271,112** | **6,021,985** | **100.0%** |

<sub>From <code>docs/data/llm_usage.jsonl</code>. No call was logged without usage, so nothing here is estimated.</sub>

</details>

<details><summary><strong>Quick start</strong></summary>

The package needs Python 3.12 to 3.14 (3.14 is the default) and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run aer-demo   # five synthetic tickers, offline, no model call
uv run python docs/report/reproduce.py --skip-control   # rebuild the figures, compare them with the committed ones, check the report builds
uv run python docs/report/reproduce.py                  # the same, and re-run the pre-registered control and compare its CSV byte for byte
```

<details>
<summary>1. Sample output of <code>uv run aer-demo</code> (banner, two of five briefs, summary)</summary>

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
  ML gate: abstained, cross-validation score below the gate threshold
  Cross-validated macro F1 (blend gate): 0.50

Brief: SYN5
  Sessions: 700
  Close: 84.14
  RSI: 35.98
  SMA50: 88.66
  Recent trend: FALLING
  ML gate: abstained, cross-validation score below the gate threshold
  Cross-validated macro F1 (blend gate): 0.51

Tickers: 5, predicted: 0, elapsed seconds: 5.5
```

</details>

</details>

## <img src="docs/img/icons/found.svg" width="26" height="26" alt=""> What the evaluation found

The recorded calls show no measurable edge over simple rules, in the development sample or in the one out-of-sample block. The contract fixes what each number means: its [inputs and their hashes](docs/prereg/eval-contract-v1.md#1-what-the-hash-binds), its [inference rules](docs/prereg/eval-contract-v1.md#2-inference-machinery-row-5) and its [rows](docs/prereg/eval-contract-v1.md#3-rows). The contract, its timeline, the digest to verify and the 17 November 2026 correction are on the [evaluation page](docs/evaluation.md#what-the-evaluation-found).

## <img src="docs/img/icons/how.svg" width="26" height="26" alt=""> How it works

```mermaid
flowchart LR
    accTitle: Pipeline from request to stored brief
    accDescr: A ticker and date go through deterministic indicators, five agents, synthesis and post-processing to the ML second opinion, whose gate either adds a blend prediction or abstains, and the brief is stored.
    request([Ticker and date]) --> ind[Deterministic indicators]
    ind --> agents[Five agents]
    agents --> synth[Synthesis]
    synth --> post[Post-processing]
    post --> gate{ML gate}
    gate --> calib[Blend prediction]
    gate --> abstain[Abstain]
    calib --> brief([Stored brief])
    abstain --> brief
    classDef terminal fill:#1E2530,stroke:#9AA3AE,stroke-width:1.5px,color:#E3E7EC
    classDef code fill:#1E2530,stroke:#5FB0C9,stroke-width:1.5px,color:#E3E7EC
    classDef agent fill:#1E2530,stroke:#a894d8,stroke-width:1.5px,color:#E3E7EC
    class request,brief,abstain terminal
    class ind,post,calib code
    class agents agent
    class synth llm
    classDef llm fill:#1E2530,stroke:#D483AE,stroke-width:1.5px,color:#E3E7EC
    class gate gatec
    classDef gatec fill:#1E2530,stroke:#5BB894,stroke-width:1.5px,color:#E3E7EC
    linkStyle default stroke:#9AA3AE,stroke-width:1.5px
```

- Deterministic indicators run before any model call, in `src/aer/indicators/`.
- Five LangGraph agents and one synthesis node run in `src/aer/graph.py`.
- The ML model is an abstaining second opinion that runs after synthesis: its gate abstains when cross-validation is weak, so most models with no skill issue no call (42 of 46 seeds in the no-signal control), and no LLM step reads its output.

The full pipeline, the routing cascade and the release path are on the [architecture page](docs/architecture.md).

<details><summary><strong>Engineering at a glance</strong></summary>

| Area | What is in place |
| :-- | :-- |
| Routing | Free providers first, the paid model only as fallback, and a usage ledger |
| ML | Purged cross-validation, out-of-fold calibration, a holdout no fit sees, an abstaining gate |
| Pre-registration | Specification hashed in a public issue before the first results commit |
| Reproducibility | One command rebuilds the figures and the report and compares them with the committed files |
| Documentation | A [data card and a model card](docs/cards/model-card.md) and five [decision records](docs/adr/README.md) |
| Release safety | Sockets refused in tests, redaction scan, gitleaks, licence audit and a mypy ceiling |

</details>

<details><summary><strong>What the tests check</strong></summary>

Leakage and label alignment, hermetic imports with sockets refused, the published data schemas, the pre-registered analysis rules, byte-identical figure builds and the counts quoted here. The full list is on the [architecture page](docs/architecture.md#what-the-tests-check).

</details>

<details><summary><strong>Limits</strong></summary>

- Open defects found by outside review are tracked as public issues labelled known-limitation, with an overview in [issue 26](https://github.com/AdiMendelowitz/agentic-equity-research/issues/26).
- No real evaluation observation is published at row level, and the evaluation aggregates carry no ticker, week or date dimension.
- The control experiment uses one synthetic signal family; it shows the harness can find that signal, not that real prices carry one.

Every known limit is on the [evaluation page](docs/evaluation.md#limits).

</details>

<details><summary><strong>Roadmap</strong></summary>

Release 0.4.6 made the brief's direction and the probability beside it come from one model, and reloading the saved artefact reproduces both.

Release 0.4.7 ran a synthetic ML bench, fixed and hashed before any of its results existed ([design](docs/bench/design-v1.md), [results](docs/evaluation.md#synthetic-ml-bench)):

1. **Ablations and baselines on one cohort.** Past-only prevalence, a momentum rule, logistic regression, LightGBM and both blends, with feature families removed one at a time, reported as paired differences over synthetic universes.
2. **Calibration that is measured.** Raw against calibrated for each member and the blend, with Brier score, log loss and reliability diagrams with bin counts.
3. **A conformal gate.** Adaptive conformal abstention tested against the current gate, random abstention and a probability-margin rule at a target answer rate set from the current gate (the realised rates were not matched), with risk and coverage curves.

Next:

4. **One agent against five, release 0.5.0.** The single well-prompted model, repeated single-agent sampling and the five-agent graph under a matched token budget, with cost and latency beside accuracy. It needs live model runs, so its design and token budget are approved separately before anything runs.
5. **LLM look-ahead, measured prospectively.** Pinned model snapshots, a model id and prompt hash per call, and masked against unmasked inputs on the same cases.

</details>

## Author and licence

Built by Adi Mendelowitz ([adimendelowitz.dev](https://adimendelowitz.dev)). To cite this repository, use the "Cite this repository" button, which reads `CITATION.cff`.

MIT licence. This repository is a demonstration and is not investment advice.

