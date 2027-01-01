# Changelog

Package versions of agentic-equity-research. Until version 0.1.5 the package version stayed 0.1.0 while public commit titles carried their own labels (v0.1.1 to v0.1.5 between 11 and 15 November 2026, then v0.1); this file starts with the first release whose package version, `CITATION.cff` and `uv.lock` agree, and the public commit history is the record before it. Two public commits of 15 November 2026 (5d7635d and 962d6db) are titled v0.1.5; they are not this release.

## 0.5.0 (1 January 2027)

Added
- `panel-v1` in `src/aer/ml/panel.py`: one model for all tickers, on features that do not move with the price level, with no class weights and a logged overfitting check. The pipeline code in this repository still uses `blend-v1`, which says nothing about the private pipeline that recorded the published calls.
- The panel model bench: its design and manifest in `docs/panel-bench/`, the package `src/aer/panel_bench/` and `tools/panel_bench.py`. The design and the code were fixed by a public digest before the registered runs.
- `docs/report/reproduce.py` rebuilds that bench's answers from its committed tables.
- The registered results. `panel-v1` found the planted signals and was far less overconfident than `blend-v1` on real prices from 2023 to April 2026. It failed the guard with no signal planted, so it is not recommended and `blend-v1` stays the released model.
- Sixteen exploratory or descriptive charts, five in the README and eleven on the evaluation page, each with what to look for and why it matters. Fifteen were drawn after the data were seen and support no claim. `docs/panel-bench/looks.md` and the evaluation page list the looks behind them.
- A known limit: the released column `CCI_20_0.015` is not the commodity channel index, because pandas-ta 0.4.71b0 computes it without its brackets.

Changed
- `tools/land.ps1` and `tools/release.ps1` write what they are waiting for to `notes/runs/landing-status.txt`.
- The conviction chart replaces the earlier calibration figure under the same file name, and the token table moved from the README to the architecture page.
- The data card reconciles the run history with the usage ledger: the 22 finished runs are the 22 records with calls (issue #44).
- The roadmap no longer dates the comparison of one agent with five.
- No number published before this release changes.

## 0.4.8 (29 December 2026)

Changed
- One helper runs the five agent nodes. Each node reports only its own failure, and the brief continues when company data or the current price cannot be fetched.
- The exception handlers in `src/aer/graph.py` name the errors they expect. The agent boundary and the optional enrichment steps still catch every error, so one failed agent does not stop a brief.
- A live ML prediction is skipped when the latest price bar has missing features. Before, the newest complete row was scored without notice.
- The walk-forward signal for a bar reads history up to the bar before it. `n_folds_completed` counts only folds with at least one finite out-of-sample Sharpe ratio, and the new `n_folds_without_metrics` counts the others. The `version` field of the result stays at 1.0 (issue #18), so stored results from before this release count folds by the earlier rule.
- The weekly review flags are `ml_accuracy_below_floor` and `ml_below_floor_and_insufficient_data`, and a flag that cannot be evaluated is empty instead of false.
- The recommendation log refuses a recommendation time that is not before the evaluation window opens. A new opinion row always stores its forward return as NULL until the outcome is known.
- A saved predictor records its training target. `Predictor.load` rejects a file that holds another target or none. The pipeline itself never loads a saved file.
- An unusable model reply raises a named error, and the synthesis step retries it once. In JSON mode the paid fallback rejects a reply without a usable JSON value and drops any text after that value.
- The usage meter also counts Ollama calls and failed requests, the latter in the new field `calls_failed`.
- The holdout Brier scores are logged as a diagnostic that gates nothing, with the calibrated LightGBM member under its own key.
- The control scripts stop before the first cell when the Platt calibrator cannot be fitted.
- Dependency updates in `uv.lock`: langgraph 1.3.5 (with langgraph-prebuilt 1.2.0), yfinance 1.9.0, anthropic 2.23.0, openai 3.74.1 and ruff 0.17.8. No other package moves, and the numerical packages keep their versions.
- The scipy floor is 1.15, and the dev extra names pyarrow with a floor of 26.0.
- The package description names the ML layer as an ML second opinion that can abstain.
- No published figure changes. This release changes `uv.lock` and other files that the bench manifest lists, so the bench digest is checked, and `--bench-from-seeds` is run, at tag v0.4.7.
- The model card and ADR 0004 say that the gate uses the population standard deviation of the fold scores (issue #40), and the data card gives the unit of each line in `eval_ml_gate.csv` (issue #32, still open).

Added
- Model saves use a unique temporary file, and temporary files older than a day are removed.
- Tests that pin the fixed behaviour behind issues #5, #6, #33 and #34.

Removed
- The news agent path and its `NEWS_AGENT_ENABLED` setting, which imported a module this repository does not contain, and the `news` field of the brief.

## 0.4.7 (28 December 2026)

Added
- The synthetic ML bench: its harness, analysis and design (`docs/bench/design-v1.md`), fixed and hashed before any bench result was computed. The digest of `docs/bench/manifest-v1.txt` was posted on [issue 55](https://github.com/AdiMendelowitz/agentic-equity-research/issues/55) before the run.
- The bench's results, on synthetic panels with a known signal: per-universe tables, the six pre-registered comparisons with Holm-adjusted p-values and the null check in `docs/data/bench_*.csv`, four figures in `docs/img/bench/`, and a section in `docs/evaluation.md`. Of the six pre-registered comparisons, 5 significantly favoured the method the question asks about after a Holm adjustment, 1 significantly favoured its comparator, 0 showed no effect of interest and 0 were inconclusive.
- `docs/bench/deviations.md`, the record of departures from the hashed design (none) and of how the run went.
- `docs/data/bench_size_check.csv`, a byte-identical copy of the size check in `docs/bench/size-check-v1.csv`, which the report reads.
- A provenance table in the model card with the sha256 of every input the evaluation contract binds, tied to the contract by a test.
- A table on the report page that shows, for each figure, the data files it reads, the function that draws it and the test that pins it.
- Tests that the ML node runs after synthesis and post-processing and feeds no model call, that the "31 rows" and "18 rows" sentences match `docs/data/eval_contract_rows.csv`, that the README's contract links resolve to headings, and that the names in the 0.4.6 entry exist in the code.

Changed
- The README, the architecture page, the model card, `CITATION.cff` and the banner describe the ML model as an abstaining second opinion that runs after synthesis, and name LightGBM as the only calibrated member of the blend.
- The README's ML section reports the bench's six comparisons, names the one the blend lost and the arms that beat the up-rate, and the model card gains a row for the bench.
- The README opens with both main results and the bench's, and its roadmap marks the prediction contract as shipped in 0.4.6, the bench's three roadmap items as done here and one agent against five as release 0.5.0.
- Figure fixes: the banner's station labels sit below the agent lanes, and in the answer figure the control's value labels clear the dashed line and the first question no longer touches the axis labels.

Notes
- `--bench-from-seeds` clears its scratch folder at start and end, so an interrupted seed-to-results run restarts from zero. No complete clean rerun from seeds was performed for this release.

## 0.4.6 (23 December 2026)

Changed
- The live ML prediction is now the two-model blend. Its direction follows its probability at 0.5, and the version 3 control scored the same blend. Earlier releases stored one member's direction with the blend beside it.
- The live gate is computed on the blend by forward cross-fitting over the five purged folds, with the same two thresholds. The pre-registered controls still read the member gate.
- The saved model file holds both pipelines and the calibrator, and it replays the probability and the direction.
- A cached prediction from an earlier predictor is retrained.
- The demo prints the probability of an up move from the blend.
- The demo labels that number `probability of an up move (blend)` and its score `Cross-validated macro F1 (blend gate)`, and on the five default synthetic tickers it now abstains on all five.
- No published figure changes.

Added
- `prob_up`, `predictor_version`, `blend_cv_f1_mean` and `blend_cv_f1_std` on the prediction, and the `ml_prob_up`, `ml_predictor_version`, `ml_blend_cv_f1_mean` and `ml_blend_cv_f1_std` columns in the evaluation store.
- Two named targets, one for the ML training label and one for the recorded-call endpoint, stated in the model card and the evaluation page.

## 0.4.5 (22 December 2026)

Changed
- The README banner is centred. It shows the title, a metro-style agent pipeline and four outlined figure cards: the control at signal 0.6, the out-of-sample calls right, the share of model calls on free venues and the zero-signal seeds on which the gate passed. Every number is computed from `docs/data`, and both banners are built in a light and a dark version.
- The figures use a role palette of cyan, violet, pink, emerald, amber, ruby and grey, with ink for text, in a light and a dark version. The version 3 control figure colours its seeds by strength, shows the pre-registered margin as a band and labels the seeds on which the gate passed. The cross-validation figure uses cyan, violet and amber.
- One combined figure, "The answer in one picture", replaces the answer table and the three-panel hero figure in the README. The table moves word for word into a fold under the figure.
- The model routing section shows a metro line of the routing, built from the usage ledger, in place of the Mermaid diagram. The architecture page keeps its own diagram.
- Each main README heading carries one icon, and the token table, quick start, engineering table, test list, limits and roadmap are folds. No sentence of evidence changed.
- The README and the figure tests follow the new layout: one Mermaid block, four pictures besides the banner, and a centred page front.

Added
- `docs/img/answer.svg` and `docs/img/routing.svg` with dark versions, traceability rows and tests that read their numbers from `docs/data`.
- Seven section icons in `docs/img/icons/` with a notice of their sources and licences (Lucide under the ISC licence and Phosphor under the MIT licence).
- Design guard tests for the role palette, the heading icons and their licence notice, and the folded sections.

## 0.4.4 (21 December 2026)

Changed
- The README banner is a Swiss grid in black, white and grey with one red. It is built by `build_figures.py` in a light and a dark version, with a flush-left title, three large figures on a twelve-column grid and the agent pipeline captioned with measured figures. Every figure in it is computed from `docs/data`, and the README embeds both versions through a `<picture>` element in the page heading.
- The series colours of every figure are ink for the model and the main series, one grey for the LLM side, seeds, holdout and free providers, and red for the paid share and for misses only.
- Nothing in the README or the top-level documentation pages is centred, the badges use the same ink, grey and red, and the Mermaid diagrams use white nodes with ink, grey or red strokes.

Added
- `docs/img/banner.dark.svg` with its traceability row, and tests that both banners equal their builder output and that an edited figure is detected in each.
- A CI status badge for `ci.yml` in the README.
- Design guard tests for the heading picture, the absence of centred markup and the series colours.

Fixed
- Three sentences in the data card and one on the evaluation page pointed to the README for text that now lives on the evaluation page.
- `.github/dependabot.yml` ignores `pandas` and `pandas-market-calendars`, which the evaluation contract pins.

## 0.4.3 (21 December 2026)

Changed
- The README is a front page of under 1,600 words. It opens with a banner, keeps the answer table, the ML section, the hero figure, the version 3 control figure and the quick start, and adds a section on model routing with a token table read from the usage ledger and a one-diagram summary of the pipeline. Two new pages hold the rest.
- The out-of-sample results, the control tables and earlier controls, the development sample, the contract timeline, the digest to verify and every known limit moved word for word to `docs/evaluation.md`. The full pipeline, the routing cascade, the release path and the list of tests moved word for word to `docs/architecture.md`.
- Every figure is built in a light and a dark version from two palettes on a navy, cyan, violet and salmon scheme, and every figure embed in the README and the evaluation page offers both through a `<picture>` element. The light figures keep an opaque white background and the dark figures are transparent. Reference lines are drawn dashed in ink instead of red.
- Every diagram has an accessible title and description.
- The data card opens with a table of what a reader can inspect, replay and not verify for the synthetic control, the public aggregates and the private inputs, and folds its file table. Each decision record, the decision index and the lessons page open with a table of status and date.
- The tests that read the README now read the page that holds the text, with the same literals and headings. The Mermaid and image tests assert exact counts across the README and the two pages.

Added
- `docs/evaluation.md` and `docs/architecture.md`.
- `docs/img/banner.svg`, a README banner built by `build_figures.py` as plain SVG text with every figure in it computed from `docs/data`, and a test that checks each quote.
- `*.dark.svg` partners for every figure, each with a traceability row.
- `tests/test_docs_links.py`, which requires the README to link to both pages and every relative link in tracked markdown to resolve.
- `tests/test_docs_design.py`, which guards the README word budget, the banned characters, the alt text, the dark sources, the single heading, the diagram titles and the token table.
- Version 0.4.3 in `pyproject.toml` and `CITATION.cff`.

## 0.4.2 (20 December 2026)

Changed
- The README opens with what the harness predicts and a table of the questions it answers, puts a section on the ML second and the control results before the evaluation, folds the release and routing diagrams and the full list of limits into expandable blocks, draws every diagram on a dark-slate fill with coloured outlines, and lists the next ML experiments as its roadmap.
- The model card opens with an at-a-glance table that names its three weakest points, and the decision record index is a table with each record's status.
- `astral-sh/setup-uv` 10.4.0 to 10.4.2 in both workflows.
- Fifteen locked Python packages updated, among them scikit-learn 1.10.0, langgraph 1.3.4, anthropic 2.22.0, openai 3.72.0, mypy 2.5.0 and pip-licenses 6.0.2; `langgraph-sdk` now brings in `meteorjson` 3.13.0. pandas and pandas-market-calendars stay at 3.1.1 and 5.6.1, the versions the scoring run was bound to.
- Version 0.4.2 in `pyproject.toml` and `CITATION.cff`.

## 0.4.1 (20 December 2026)

Added
- A table of the contract rows with no figure for the out-of-sample fold, in the report and the model card: row 3, the method rows 5 and 13 to 15 with a pointer to where each is evidenced, row 12 (not run) and the leave-one-block-out part of row 2d (not estimable with one block).
- A test that reads the row ids from the contract's row table and requires each to be rendered as an evaluation row or listed in that table.
- A note beside row 10 saying that the base rate of the Brier skill is the up-share of the rows with a gate output, with the count read from `docs/data`.
- A row in the deviations table for the unpublished relation between the rows with a gate output and the scored rows.
- Two reproduction tests: an SVG on disk with no traceability row differs, and a figure name present on one side only fails the run in either direction.
- The exact fresh-clone command and its expected last line in the README, and a short box stating what the evaluation supports.
- Tests that read the README's development-sample literals and the changelog's file names, contract digest and sizing figures from `docs/data` and the contract.
- A test that an exchange-holiday call is refused by the evaluation store and that the five-session label skips the holiday.
Changed
- The prefetch manifest test for the news key compares with the UTC date the news fetcher stamps, so it holds between local and UTC midnight.
- Version 0.4.1 in `pyproject.toml` and `CITATION.cff`.

## 0.4.0 (20 December 2026)

Added
- The scored out-of-sample evaluation as six aggregate files in `docs/data` (`eval_contract_rows.csv`, `eval_baselines.csv`, `eval_edge_bounds.csv`, `eval_design_effect.csv`, `eval_gate_value.csv`, `eval_risk_coverage.csv`), scored offline from private inputs, each with its sha256 pinned in `tests/test_data_pins.py` and range, schema and cell-content contracts in `tests/test_eval_data_contracts.py`.
- The evaluation contract, published unchanged as `docs/prereg/eval-contract-v1.md` with its sha256 pinned.
- A report section that opens with a fixed banner, defined once in `docs/report/figures_plotly.py` and shown by the report, the README and the app, saying that the evaluation is exploratory, one out-of-sample block reported as bounds and descriptives with no hypothesis test reported for this fold; then the row 1 bound in the contract's own words for each design effect, every scored row with its label and n, the denominator flow from the published counts, a synthetic worked example checked against the scoring code, the timeline and a table of deviations and unresolved checks.
- `docs/report/figures_plotly.py`, one Plotly view per life-cycle stage and per scored file, shared by the report page and a local Streamlit app in `app/` with one page per stage. The page loads `docs/report/plotly.min.js`, copied byte for byte from the locked plotly package and pinned by sha256, from the same origin.
- The model card's leakage table, one row per item of the Kapoor and Narayanan taxonomy with its status and evidence.
- `tools/fresh_reproduce.ps1`, which clones a ref into `.scratch` and runs the reproduction check there; `docs/report/reproduce.py` now also fails when a traceability row names a missing file or a published figure has no row.
- `tools/eval_run.py`, the runner that checked every bound digest before it opened a row, and its tests, included as run; it reads private inputs, so it cannot be rerun from a clone.
- Tests that pin the lock file's numpy, pandas and pandas-market-calendars versions to those the scoring run used, and a hand-calculated check of the row 1 mean and its D = 1 interval.
Changed
- The report footer hashes each input with CRLF read as LF.
- `tools/check.ps1` runs the dependency audit of the CI audit job and the page-snapshot tests.
- plotly and streamlit join the `dev` extra; the `live` extra keeps both.
- Version 0.4.0 in `pyproject.toml` and `CITATION.cff`.

Disclosure
- Contract bytes final 2026-12-17 13:50 UTC (sha256 763f3f3b0c501cb8c5f97cd7d8f954fea287b751994ffefb0e2139c547855576), maintainer-reported, not independently verifiable; first opening of the out-of-sample rows 2026-12-19 13:19:43 UTC, from the runner's access log, maintainer-reported; public posting of the digest 2026-12-19 16:59:19 UTC in [issue 52](https://github.com/AdiMendelowitz/agentic-equity-research/issues/52). This is a privately specified evaluation plan with post-read public disclosure, not a publicly timestamped preregistration. The public issue documents when the digest was posted, not when the plan was final or when the rows were first opened.
- uv.lock sha256: before 9a50424581f51b7a481160f701d85ac4f53b29a1dd27d6fd8877e09cf612fcd4, after 9fdb4c0be46d1b5b1170de7361701afeb68c2fe10edb8b4ba44f82186cd5ca97 (the package's own version and the dev extra's plotly and streamlit entries changed; no locked dependency version changed; numpy 2.5.5, pandas 3.1.1 and pandas-market-calendars 5.6.1 unchanged).

## 0.3.2 (14 December 2026)

Added
- `aer.evaluation.scoring`: the scoring entry point the evaluation contract binds. Row 1 is the Pesaran-Timmermann score with both margins taken on each brief date, so it measures selection across names on a date and leaves out market timing common to all of them; its block means over 20-session blocks are tested by the studentised sign-flip test. The fold-wide score is reported beside it, split exactly into its within-date and between-date parts, with the count of dates and rows that score 0 and the attenuation factor that puts the row 1 mean in context. Rows 2, 7 and 8 cover the plain hit rate, a market-relative hit rate against SPY and paired comparisons with two past-only benchmarks (5-session momentum and the ticker's past up-rate, Holm across the two). Each row draws from its own seeded random stream, and a brief date carrying a time of day is refused.
- A bound template for folds too short to test: for design effects 1, 2, 5 and 10, the row 1 interval, a Wilson interval for the hit rate at the effective sample size, and the one-sided power to detect a 5-point edge.
- A frame builder that applies every eligibility rule (NYSE session, a 5-session resolution, no duplicate ticker-session, both closes present) with a count per rule, computes outcomes from a frozen price file, and gives rows 7 and 8 their own masks.
- The later study's stopping rule in code: at least 20 blocks of 20 sessions, at least 2,349 calls (783 at a fixed design effect of 3, the simulated 95th percentile for the row 1 score), and at least the block count that simulation shows gives 80 percent power.
- `tools/freeze_manifest.py`: a count-only manifest of a frozen copy of the evaluation store, checked against its sha256 and opened read-only, with the adjusted closes the scorer needs; outcome columns are read only as present or absent.
- `aer.evaluation.power_sim`: processes for an up-leaning caller, a caller who follows the market, an up-leaning caller with skill, a caller whose lean flips when the market turns, and a persistent per-ticker effect, and grids v3 to v5 at 120 to 800 dates. The simulations measured that block MCC, block balanced accuracy, the fold-wide score and the score centred within each block reject far too often with no skill, which is why none of them is tested; the date-centred score holds its size in every process without a ticker effect.
- Tests for the gate and holdout guards, the trading calendar, the prefetch claims and the report's reproduction, including a comparison of the built page with a committed snapshot.
- Tests that pin the prefetch rate limiter at its cap (the call at the cap is allowed, the next is refused), refuse an unknown price domain, and check that the leak guard flags references to the private parent project.
Changed
- The evaluation store marks a row UNRESOLVABLE once its price fetch has failed more than 30 days after its resolution date, refuses a non-finite close or a bar on the wrong date, and keeps resolving later rows when one row raises an unexpected error, counting it separately.
- `docs/report/reproduce.py` compares the figure data and the page, not only the figures.
- The data card states the universe rule (50 widely followed US-listed names adopted in the predecessor private project, plus SolarEdge) and the store's one write per ticker-day; the model card's label wording no longer claims a guard for stock splits.
- ADR 0004 and ADR 0005 amended to match the gate and the evaluation unit as built.
- The public-tree leak guards in `.gitignore`, CI, `tools/land.ps1`, `tools/release.ps1` and `tools/redact_check.py` now apply one generic rule: no root markdown other than README.md and CHANGELOG.md, and no root dot-folder other than .github.
- Prefetch docstrings now state what the manifest's `market_aware` and `vintage` fields do and that the rate limiter refuses the first call over its cap; `resolve_prices_ttl_for_domain` raises `ValueError` for an unknown domain instead of falling back to a default; type-only imports replace six lint suppressions; comments no longer refer to internal review labels.
- Version 0.3.2 in `pyproject.toml`, `CITATION.cff` and `uv.lock`.

## 0.3.1 (10 December 2026)

Added
- A life-cycle section on the report page, after the summary: six stages (data, features, model and gate, evaluation, backtest, release), each a static details element holding the stage's result, its interval where the data hold one, its figure and its pinning test, built only from `docs/report/traceability.json` and `docs/data`. Tests check every number the section prints against its source, and the backtest stage states no return and no Sharpe mean. The page carries no script.
- `docs/report/traceability.json`: one row per figure under `docs/img`, naming its data files, producing function, regeneration command, pinning test and report section, with tests that every named item exists, that no value names a private path, and that the file matches a pinned sha256.
- Tests that pin both Wilson interval functions to `scipy.stats.binomtest` at four points.
- `aer.evaluation.inference`: a studentised sign-flip randomisation test over date blocks, a date-block permutation test, a wild cluster bootstrap with Webb weights below 12 clusters, a design-effect estimator, and the Matthews and Pesaran-Timmermann statistics.
- `aer.evaluation.power_sim`: a seeded simulation of size, power and interval coverage across design effects 1 to 30. In it, permuting predictions against outcomes by date block rejects far too often once correctness clusters by date, so the sign-flip test is the intended primary test. This code is under review before the evaluation contract is fixed and produces no published result yet.

Changed
- The data card names `docs/report/traceability.json`.
- Version 0.3.1 in `pyproject.toml`, `CITATION.cff` and `uv.lock`.

Previous public commit: b18c03b (10 December 2026).

## 0.3.0 (10 December 2026)

Added
- A dependency audit job in CI: pip-audit 2.10.1 checks every locked package, all extras included, against published advisories on every push, and any advisory fails the job. A test fails once an ignore line has passed its expiry date and warns 14 days before.
- Ruff's security rules (S) on the source, tools and report code; each remaining exception is marked on its own line.
- A test that the package version in `pyproject.toml` agrees with `uv.lock`.

Changed
- CI installs with `uv sync --locked`, so a lock file that does not match `pyproject.toml` fails the run instead of being resolved afresh.
- `docs/diagrams/lessons-map.svg` no longer carries an embedded content-credentials manifest.
- Version 0.3.0 in `pyproject.toml`, `CITATION.cff` and `uv.lock`.

Known limitation
- On a store that already holds more than one row for a ticker-day, creating the unique index raises `sqlite3.IntegrityError` rather than `DuplicateTickerDayError` (issue #26); `remove_duplicate_ticker_days()` clears the store as before.

Previous public commit: a460b4f (27 November 2026).

## 0.2.0 (27 November 2026)

Fixed
- Evaluation store writes are idempotent per ticker-day, which closes the known limitation "Registering the same brief twice creates duplicate evaluation rows". A unique index covers ticker and brief date, each row carries the identifier of the pipeline run that wrote it, and an existing store gains that column on first use. A second write for a ticker-day keeps the first row and is logged. A store that already holds more than one row for a ticker-day is refused, unchanged, until `remove_duplicate_ticker_days()` keeps the lowest id of each day. Tests cover reruns, the migration, a concurrent migration and the clean-up. The README describes the store as built, and its roadmap item is removed. No file under `docs/data` changes. `EVAL_DB_SCHEMA_VERSION` stays 1 and `AgentEvalRecord` carries no run identifier in this release.

Changed
- Documentation corrected after an outside review of 0.1.6. The README results now say that only the stronger control setting clears the zero-signal interval, mark the always-bearish comparison as a description of one period, state that the recorded-output figures are extracted aggregates that cannot be regenerated here, give a Wilson interval for the ML hit rate, describe the paid-fallback figure as a share of calls, count the three conviction bins not listed, say that no HOLD row has a scored outcome, date the version 2 control before 0.1.3 and say that its command writes over the committed file, describe how `reproduce.py` compares figures, and state the ML direction rule as the cards do. The model card gives the same ML interval.
- The report page shows the base rate of the matching move beside each recommendation's hit rate, says that the three comparisons are descriptive and not adjusted for multiplicity, and dates the version 2 control before 0.1.3.
- Comments and docstrings no longer carry private review labels, and the `ml_direction` docstring says which member's direction each period of rows holds.
- Dependency updates in `uv.lock` to anthropic 2.12.0, hypothesis 6.170.17, langgraph 1.2.24, openai 3.57.0, pydantic 2.14.4, pydantic-core 2.50.5 and ruff 0.17.6.
- Both workflows use `astral-sh/setup-uv` 10.4.0, pinned by commit.
- Version 0.2.0 in `pyproject.toml`, `CITATION.cff` and `uv.lock`.

Previous public commit: 73a1c0f (24 November 2026).

## 0.1.6 (24 November 2026)

Changed
- Dependency updates in `uv.lock` to langgraph 1.2.23, pydantic-settings 2.16.3, numpy 2.5.5, pandas-market-calendars 5.6.1, empyrical-reloaded 0.7.3, anthropic 2.10.0, openai 3.55.1, pytest-asyncio 1.5.0 and ruff 0.17.5, with langgraph-prebuilt 1.1.3 as langgraph 1.2.23 resolves it. The committed figures and the report page rebuild unchanged.
- The Pages workflow uses version 5 of `actions/upload-pages-artifact` and `actions/deploy-pages`.
- `tools/release.ps1` names the package version in the title of each public commit.
- Version 0.1.6 in `pyproject.toml`, `CITATION.cff` and `uv.lock`.

Added
- `tests/test_data_pins.py` pins the content of every file under `docs/data` by sha256, with line endings normalised as git stores them.

Previous public commit: e038c47 (22 November 2026).

## Documentation update to 0.1.5 (22 November 2026, package version unchanged)

Documented
- `docs/cards/data-card.md` states which model's mean cross-validation F1 places each row of `eval_ml_gate.csv` in its bin.
- `docs/prereg/control-v3-deviations.md` states how far issue #33 reaches into `eval_ml_gate.csv`, measured for all but at most 36 of its 2,112 rows, in place of the sentence that called it not measured; the data file is unchanged.
- `docs/cards/model-card.md` and `README.md` say that ML predictions recorded before the two-model ensemble was added carry the selected model's direction, and those recorded with it the LightGBM member's.

## 0.1.5 (22 November 2026)

Fixed
- Cross-validation F1 scores both classes in every fold (issue #33): `f1_score` is called with `labels=[0, 1]` and `zero_division=0`, so a fold whose true labels and predictions are all one class scores 0.5 instead of 1.0. The cross-validation result also counts such folds.
- Walk-forward validation fails the fold when signal generation returns no signal (issue #34), as it already did when signal generation raised, instead of recording a flat position.

Corrected
- One row of `docs/data/detection_curve_v3.csv` (signal 0.6, seed 1008) in three cells, with no change to any verdict, table, committed figure or README number; the report footer shows the new input hash. The deviation is recorded in `docs/prereg/control-v3-deviations.md`; the specification `docs/prereg/control-v3.md` is unchanged.

Documented
- `docs/cards/data-card.md` and `docs/prereg/control-v3-deviations.md`: the control version 2 pilot (`detection_curve.csv`, 10 November 2026) reproduces from the code that produced it, with no fold affected by issue #33, but not from the 0.1.5 code; the provenance of `eval_backtest_sharpe.csv`.

Changed
- Version 0.1.5 in `pyproject.toml`, `CITATION.cff` and `uv.lock`, with a test that the three agree.

Previous public commit: 6093484 (19 November 2026).
