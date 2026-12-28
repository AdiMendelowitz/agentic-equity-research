"""Synthetic complete checkpoints for the blind build of the analysis, design section 7.

The generator knows the truth: each row's up probability is sigmoid(z), z standard normal, and zero in s00. An arm
predicts sigmoid(scale * z + noise * eps), so the sign of every primary contrast is known.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from aer.bench import analysis, arms, checkpoint, manifest, protocol, stats, universe

ROOT = Path(__file__).resolve().parents[2]
SIZE = protocol.Size(4, protocol.BENCH.burn_in, protocol.BENCH.window_end, protocol.BENCH.matching)
CASES = ("clean", "leak", "p6_untestable", "left_out", "tied", "empty_g3")
# arm: (scale, noise, which noise draw); arms that share a draw differ only in scale
_ARMS = {
    "B0": (0.0, 0.0, 0),
    "B1": (0.5, 0.3, 1),
    "B2": (0.7, 0.3, 2),
    "B3": (1.0, 0.8, 3),
    "B4": (1.0, 0.05, 4),
    "B5": (1.0, 0.3, 5),
    "B6": (0.7, 0.3, 6),
    "lgbm-raw": (3.0, 2.4, 3),
    "logistic-cal": (0.9, 0.3, 2),
    "blend-raw": (1.5, 0.1, 7),
}
_OTHER = {"blend-v1": (1.0, 0.5, 8), "blend-v1-allrows": (1.0, 0.05, 4), "B4-no": (1.0, 0.2, 9)}


def copy_hashed(root: Path) -> None:
    """The hashed files under root, with made-up outputs of the size check in place of the pilot's."""
    for path in manifest.hashed_paths(ROOT):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        if path not in manifest.AFTER_PILOT:
            shutil.copyfile(ROOT / path, root / path)
    proxy = {**dict.fromkeys(stats.SESOI, 0.01), "P6_cell": analysis.P6_CELL}
    (root / manifest.SIZE_PROXY).write_bytes(json.dumps(proxy).encode())
    power = [
        {"primary": p, "distribution": "normal", "n": n, "sd_multiplier": 1.0, "effect": sesoi, "rate": 0.5}
        for p, sesoi in stats.SESOI.items()
        for n in stats.SIZE_N[p]
    ]
    analysis.write_csv(root / manifest.SIZE_CHECK, power)


def build_tree(root: Path) -> None:
    """The hashed files and their released manifest, under root."""
    copy_hashed(root)
    (root / "docs" / "bench" / "manifest-v1.txt").write_bytes(manifest.text(root).encode())


def _gate(case: str, cell: str, seed: int, ticker: int, sessions: np.ndarray) -> np.ndarray:
    """One flag per 60-session refit; two refits in three pass."""
    segment = (sessions - protocol.WINDOW_START) // protocol.REFERENCE_CADENCE
    gate = ((ticker + segment) % 3 != 0).astype(np.int8)
    failed_universes = {"p6_untestable": 11, "left_out": 3}.get(case, 0)
    if cell == "s03-hom" and seed < universe.UNIVERSE_SEEDS[0] + failed_universes:
        gate[sessions >= protocol.WINDOW_START + SIZE.matching] = 0
    return gate


def columns(case: str, cell: str, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng([seed, list(universe.CELLS).index(cell)])
    first, end = SIZE.burn_in[0], SIZE.window_end
    sessions = np.arange(first, end)
    parts: dict[str, list[np.ndarray]] = {}
    for i in range(SIZE.n_tickers):
        z = np.zeros(len(sessions)) if cell == "s00" else rng.standard_normal(len(sessions))
        label = (rng.random(len(sessions)) < 1 / (1 + np.exp(-z))).astype(np.int8)
        eps = rng.standard_normal((10, len(sessions)))
        for spec in arms.arm_specs(cell):
            name, at = spec.name, spec.name.split("@")[0]
            scale, noise, draw = _ARMS.get(name) or _OTHER["B4-no" if name.startswith("B4-no") else at]
            prob = 1 / (1 + np.exp(-(scale * z + noise * eps[draw])))
            if case == "leak" and cell == "s00" and name == "B1":
                prob = 0.4 + 0.2 * label
            if case == "tied" and name == "lgbm-raw":
                prob = 1 / (1 + np.exp(-(z + 0.8 * eps[3])))  # B3 exactly
            if case == "empty_g3" and name == "B4" and cell == "s03-hom" and seed == universe.UNIVERSE_SEEDS[0]:
                prob = np.full(len(sessions), 0.5)  # every conformal set is then empty or full
            keep = sessions >= (first if name == "B4" else protocol.WINDOW_START)
            at_session = sessions[keep]
            age = (at_session - protocol.WINDOW_START) % spec.cadence + protocol.PREDICTION_HORIZON_DAYS
            gate = _gate(case, cell, seed, i, at_session) if name == "B4" else np.full(len(at_session), -1, np.int8)
            for column, values in (
                ("arm", np.full(len(at_session), name)),
                ("ticker", np.full(len(at_session), f"SYN{i + 1}")),
                ("session", at_session.astype(np.int32)),
                ("prob", prob[keep]),
                ("label", label[keep]),
                ("fit_age", (age + (127 if spec.geometry == "holdout" else 0)).astype(np.int32)),
                ("gate", gate),
            ):
                parts.setdefault(column, []).append(values)
    return {column: np.concatenate(values) for column, values in parts.items()}


def write_checkpoints(case: str, root: Path, digest: str) -> None:
    for cell in universe.CELLS:
        for seed in universe.UNIVERSE_SEEDS:
            path = checkpoint.path_for(root, cell, seed)
            checkpoint.write(path, columns(case, cell, seed), digest, cell, seed, int(cell == "s00"))
