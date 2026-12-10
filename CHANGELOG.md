# Changelog

Package versions of agentic-equity-research. Until version 0.1.5 the package version stayed 0.1.0 while public commit titles carried their own labels (v0.1.1 to v0.1.5 between 11 and 15 November 2026, then v0.1); this file starts with the first release whose package version, `CITATION.cff` and `uv.lock` agree, and the public commit history is the record before it. Two public commits of 15 November 2026 (5d7635d and 962d6db) are titled v0.1.5; they are not this release.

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
