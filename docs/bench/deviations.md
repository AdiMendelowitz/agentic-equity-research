# Deviations from bench design version 1

The design in `docs/bench/design-v1.md` was frozen when its manifest digest was posted on [issue 55](https://github.com/AdiMendelowitz/agentic-equity-research/issues/55), before the full run started and before any result of it existed. This file records every departure from it, in the order they happened.

No deviation from the design as hashed.

These facts are recorded here so that no reader takes them for deviations:

- The full run chose 2 workers, because 3.0 GB of memory was free when it started, by the design's rule that sets the worker count from free memory and peak memory per worker. It started at 07:41 UTC on 25 December 2026 and wrote 96 of the 100 checkpoints by 22:19 UTC, 14.6 hours, against the 7.9 hours the pilot projected for 8 workers. The pilot's record names an earlier digest than the posted one, because the pilot ran before its numbers were written into the design.
- A worker process then stopped abruptly, and the run wrote nothing more. The harness retries a failed task once but stops when a worker process dies, and running the same command again resumes from the completed checkpoints, as the design specifies. It was run again at 15:29 UTC on 26 December, chose 8 workers with 7.1 GB free, found the versions recorded in the existing checkpoints equal to its own, and computed the last 4 universes in 18 minutes.
- The worker count changes the wall time only: every fit is seeded, LightGBM runs on one thread with its deterministic option, and BLAS and OpenMP run at one thread per worker, as the design specifies.
- The run logged 40 warnings that a calibration set had only one class and calibration was skipped. The design's count of fits whose calibrator fell back to the raw probability is 0 in every cell (column `platt_fallbacks_cell` of `docs/data/bench_q3.csv`). The warnings come from calibrators that count does not cover: the gate fits a calibrator on earlier folds only, and an early fold can hold one class.
- The results were read only after all 100 checkpoints were complete and the recomputed manifest digest equalled the posted one, both before and after the analysis.
