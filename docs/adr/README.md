# Architecture decision records

| Field | Value |
| :-- | :-- |
| Status | Index of records |
| Date | 2026-11-17 |

Each record names the tests that enforce it.

| Record | Decision | Status |
| --- | --- | --- |
| [0001](0001-fresh-history-and-gated-release.md) | A fresh repository with no inherited history, released as one scanned commit | Accepted |
| [0002](0002-python-first-signals.md) | Thresholds and classifications run as deterministic code before any model call | Accepted |
| [0003](0003-cost-governed-model-routing.md) | Free providers first, a local model next, a paid fallback last, with usage metered | Accepted |
| [0004](0004-ml-gate-purged-cv-abstention.md) | Purged cross-validation, out-of-fold calibration and a gate that abstains | Accepted |
| [0005](0005-evaluation-unit-and-pre-registration.md) | One decision per ticker-day, and a control pre-registered in public | Accepted |
