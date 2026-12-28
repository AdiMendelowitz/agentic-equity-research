"""Checkpoints and resume, design section 7. One parquet file per universe and cell."""

import json
import os
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

_META = b"aer_bench"
_PACKAGES = ("numpy", "scipy", "scikit-learn", "lightgbm", "pandas", "pandas-ta", "pyarrow")


def versions() -> dict[str, str]:
    return {"python": platform.python_version(), **{name: version(name) for name in _PACKAGES}}


def path_for(root: Path, cell: str, universe_seed: int) -> Path:
    return root / cell / f"{universe_seed}.parquet"


def write(
    path: Path,
    columns: dict[str, np.ndarray],
    digest: str,
    cell: str,
    universe_seed: int,
    platt_fallbacks: int = 0,
) -> None:
    """Write to a .tmp file, flush, fsync, then rename, so that a partial file never carries the final name."""
    meta = {
        "digest": digest,
        "cell": cell,
        "universe_seed": universe_seed,
        "arms": len(np.unique(columns["arm"])),
        "rows": len(columns["arm"]),
        "versions": versions(),
        "platt_fallbacks": platt_fallbacks,  # fits whose calibrator failed, so that the raw probability was used
    }
    table = pa.table(columns).replace_schema_metadata({_META: json.dumps(meta, sort_keys=True).encode()})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        pq.write_table(table, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    if os.name != "nt":  # Windows cannot open a folder to fsync it
        folder = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(folder)
        finally:
            os.close(folder)


def read_meta(path: Path) -> dict:
    return json.loads(pq.read_schema(path).metadata[_META])


def matches(meta: dict, expected: dict) -> bool:
    """The expected values, and the records that every checkpoint carries."""
    return {"versions", "platt_fallbacks"} <= meta.keys() and all(meta.get(k) == v for k, v in expected.items())


def state(path: Path, digest: str, cell: str, universe_seed: int, arms: int, rows: int) -> str:
    """ "missing", "complete", "incomplete" (delete and recompute) or "foreign" (another manifest: refuse)."""
    if not path.exists():
        return "missing"
    try:
        table = pq.read_table(path)
        meta = json.loads(table.schema.metadata[_META])
        found = meta["digest"]
    except Exception:  # any unreadable file is incomplete, whatever the reason
        return "incomplete"
    if found != digest:
        return "foreign"
    expected = {"digest": digest, "cell": cell, "universe_seed": universe_seed, "arms": arms, "rows": rows}
    counted = table.num_rows == rows and len(set(table.column("arm").to_pylist())) == arms
    return "complete" if matches(meta, expected) and counted else "incomplete"


def clear_tmp(root: Path) -> int:
    leftovers = list(root.rglob("*.tmp"))
    for path in leftovers:
        path.unlink()
    return len(leftovers)
