# Architecture

This page holds the reference detail behind the README: the full pipeline, the model routing cascade, the release path and the tests. [Back to the README](../README.md).

## How it works

```mermaid
flowchart TD
    accTitle: Full pipeline
    accDescr: A ticker and date pass through deterministic indicators, five parallel agents, synthesis and post-processing to the ML second opinion, whose cross-validation gate yields either an ensemble prediction or an abstention, and the brief is stored, so the ML step feeds no agent or synthesis call; model calls go through cost-ordered routing to a usage ledger.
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
    classDef terminal fill:#FFFFFF,stroke:#111111,stroke-width:1.5px,color:#111111
    classDef code fill:#FFFFFF,stroke:#111111,stroke-width:1.5px,color:#111111
    classDef agent fill:#FFFFFF,stroke:#8A8A8A,stroke-width:1.5px,color:#111111
    classDef llm fill:#FFFFFF,stroke:#8A8A8A,stroke-width:1.5px,color:#111111
    classDef ml fill:#FFFFFF,stroke:#111111,stroke-width:1.5px,color:#111111
    classDef stop fill:#FFFFFF,stroke:#D10A11,stroke-width:1.5px,color:#111111
    classDef paid fill:#FFFFFF,stroke:#D10A11,stroke-width:1.5px,color:#111111
    class request,brief terminal
    class ind,post,ledger code
    class fund,tech,sent,macro,pos agent
    class synth llm
    class gate,calib ml
    class abstain stop
    class routing paid
```

Grey outlines mark the agents and the synthesis model call. Red outlines mark an abstention and the routing layer, which is drawn as a predefined process and expanded below. Black outlines mark everything else, including the ML second opinion and its gate, which runs after synthesis and feeds no model call.

- **Multi-agent pipeline.** Five agents and one synthesis node built with LangGraph, in `src/aer/graph.py` and `src/aer/agents/`.
- **Python-first signals.** Thresholds and classifications run as deterministic code before any model call, in `src/aer/indicators/` and `src/aer/utils/python_replacements.py`.
- **Evaluation.** A scorer for recorded calls (direction of the five-day move, `weekly_scorer.py`), a scoring spec with a resolution rule for every output class of the synthetic demo, and power arithmetic, in `src/aer/evaluation/`.
- **Operations.** A prefetch manifest, a run heartbeat and run history, in `src/aer/prefetch/`, `src/aer/utils/pipeline_heartbeat.py` and `docs/data/run_history.csv`, where 22 of 29 scheduled runs completed with exit code 0.

### Cost-governed model routing

Each model call tries the free providers first and reaches the paid model only when they fail or the prompt exceeds their context limit. The ledger has 33 records, 22 of which hold calls. Of the 7,033 model calls in them, 1,238 (18%) were served by the paid fallback. That is a share of calls, not of tokens or cost; `docs/data/llm_usage.jsonl` holds the token totals.

#### Token totals by provider

Token P&L, 30 September to 9 November 2026, 33 runs.

| Line | Calls | Input tokens | Output tokens | Share of tokens |
| :-- | --: | --: | --: | --: |
| NVIDIA NIM (free) | 3,121 | 4,522,900 | 2,810,523 | 45.0% |
| Groq (free) | 2,674 | 4,567,378 | 2,116,723 | 41.0% |
| **Free venues, subtotal** | **5,795** | **9,090,278** | **4,927,246** | **86.0%** |
| Anthropic (paid fallback) | 1,238 | 1,180,834 | 1,094,739 | 14.0% |
| **Total** | **7,033** | **10,271,112** | **6,021,985** | **100.0%** |

<sub>From <code>docs/data/llm_usage.jsonl</code>. No call was logged without usage, so nothing here is estimated.</sub>

### The routing cascade, step by step

```mermaid
flowchart TD
    accTitle: Model routing cascade
    accDescr: A model call tries the primary and secondary free providers, then a local model, then the paid fallback, returning a metered response or an error.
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
    classDef terminal fill:#FFFFFF,stroke:#111111,stroke-width:1.5px,color:#111111
    classDef decision fill:#FFFFFF,stroke:#111111,stroke-width:1.5px,color:#111111
    classDef free fill:#FFFFFF,stroke:#111111,stroke-width:1.5px,color:#111111
    classDef paid fill:#FFFFFF,stroke:#D10A11,stroke-width:1.5px,color:#111111
    classDef good fill:#FFFFFF,stroke:#111111,stroke-width:1.5px,color:#111111
    classDef bad fill:#FFFFFF,stroke:#D10A11,stroke-width:1.5px,color:#111111
    class begin terminal
    class tier,fits,ok1,ok2,local,ok3,ok4 decision
    class primary,secondary,ollama free
    class paid paid
    class done,fallback good
    class valueerror,error bad
```

Diamonds are checks. Red outlines mark the paid model and the ends that raise an error. The other providers cost nothing per call, and the other ends return a response. The cascade is in `src/aer/utils/llm_client.py` and the ledger in `src/aer/utils/usage_meter.py`.

## How a change reaches the public repository

Every change is checked locally, released from a private repository as one exported commit, and checked again in public CI.


```mermaid
flowchart TD
    accTitle: Release path
    accDescr: A change is checked locally, landed as one private commit, exported and scanned, pushed to the public repository only after the owner types publish, and then checked by CI and the Pages workflow.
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
    classDef terminal fill:#FFFFFF,stroke:#111111,stroke-width:1.5px,color:#111111
    classDef step fill:#FFFFFF,stroke:#111111,stroke-width:1.5px,color:#111111
    classDef decision fill:#FFFFFF,stroke:#111111,stroke-width:1.5px,color:#111111
    classDef human fill:#FFFFFF,stroke:#111111,stroke-width:1.5px,color:#111111
    classDef good fill:#FFFFFF,stroke:#111111,stroke-width:1.5px,color:#111111
    classDef bad fill:#FFFFFF,stroke:#D10A11,stroke-width:1.5px,color:#111111
    class start terminal
    class fix,check,land,export,scans,push,ci,pages step
    class passed,clean,green,sitecheck decision
    class owner human
    class published,deployed good
    class notlanded,stopped,failed,notdeployed bad
```

Rectangles run automatically. Diamonds are automatic checks, except the one where the owner types publish, which is the one human decision. Red ends are failures, and the other ends are successes. The release script waits for the CI run and reports its result.

## What the tests check

- **Leakage.** `tests/ml/test_leakage.py` covers label alignment, future-bar mutation and purge-gap geometry. `tests/test_models_fixes.py` checks the purge gap before the holdout block, that no holdout row reaches any fit, and that the logged Brier score is out of fold.
- **Hermetic imports.** `tests/test_hermetic.py` imports every module in a fresh process with Python socket connections refused and no credentials. One module, `aer.utils.db_sync`, creates an empty local database, `agents/db/recommendations.db`, when it is imported.
- **Data gates.** `tests/test_gates.py` checks the published data schemas and keeps the demo package out of ML and evaluation code.
- **Publication checks.** A redaction scan (`tools/redact_check.py`), a secrets scan (gitleaks) and a licence audit that fails on GPL and AGPL licence names in the locked environment run in CI.
- **Pre-registered analysis.** `tests/test_control_v3.py` pins the equivalence, Holm and paired-gap rules on hand-built cases and checks that the specification text states the same constants as the code.
- **Figures and README.** `tests/test_report_figures.py` rebuilds every figure twice and requires byte-identical output that matches the committed files. `tests/test_readme_figures.py` checks that the README figures use the pre-registered intervals and the code's fold layout, and that the counts in this README match the data they are drawn from.
- **Backtesting.** `tests/backtesting/test_engine.py` checks next-day execution, the cost of an entry, an exit and a flip, metrics against hand-computed values, and that changing a later price leaves every earlier result unchanged.
- **Types.** mypy runs in CI against a fixed ceiling of 58 known errors (`tools/mypy_ratchet.py`). A run above the ceiling fails; the ceiling is lowered by hand as errors are fixed, and it compares counts, not which errors.
- **Versions.** CI runs the test suite and a blocking offline demo on Python 3.12, 3.13 and 3.14.
