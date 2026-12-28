"""The manifest of the hashed files."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import fixtures
import pytest

from aer.bench import manifest

ROOT = Path(__file__).resolve().parents[2]

_IMPORTED = """
import json, sys
from aer.bench import analysis, figures, harness, protocol, universe
harness.compute("s03-hom", universe.PILOT_SEED, protocol.TEST)
loaded = [m for name, m in list(sys.modules.items()) if name == "aer" or name.startswith("aer.")]
print(json.dumps([m.__file__ for m in loaded]))
"""


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    fixtures.copy_hashed(tmp_path)
    return tmp_path


def test_every_aer_module_that_a_run_loads_is_hashed() -> None:
    run = subprocess.run(  # noqa: S603  # this interpreter, fixed code
        [sys.executable, "-c", _IMPORTED], capture_output=True, text=True, encoding="utf-8", cwd=ROOT, check=True
    )
    loaded = {Path(f).resolve().relative_to(ROOT).as_posix() for f in json.loads(run.stdout.splitlines()[-1])}
    assert not loaded - set(manifest.hashed_paths(ROOT))


def test_a_missing_listed_file_is_refused_by_name(tree: Path) -> None:
    (tree / "src/aer/paths.py").unlink()
    with pytest.raises(FileNotFoundError, match="src/aer/paths.py"):
        manifest.digest(tree, before_size_check=True)


def test_only_the_size_check_files_may_be_absent_and_only_before_it(tree: Path) -> None:
    full = manifest.digest(tree)
    assert manifest.digest(tree, before_size_check=True) == full
    for path in manifest.AFTER_PILOT:
        (tree / path).unlink()
    assert manifest.digest(tree, before_size_check=True) != full
    with pytest.raises(FileNotFoundError, match=manifest.SIZE_CHECK):
        manifest.digest(tree)


def test_digest_is_stable_and_follows_every_listed_file(tree: Path) -> None:
    first = manifest.digest(tree)
    assert manifest.digest(tree) == first
    listed = manifest.hashed_paths(tree)
    assert listed == sorted(listed, key=str.encode) and "src/aer/bench/arms.py" in listed
    for line, path in zip(manifest.text(tree).split("\n"), listed, strict=False):
        assert line[64:] == f"  {path}" and set(line[:64]) <= set("0123456789abcdef")
    with (tree / "uv.lock").open("ab") as handle:
        handle.write(b"#\n")
    assert manifest.digest(tree) != first


def test_crlf_is_rejected(tree: Path) -> None:
    (tree / "uv.lock").write_bytes(b"a\r\n")
    with pytest.raises(ValueError, match="uv.lock"):
        manifest.digest(tree)


def test_the_script_writes_the_manifest_and_prints_its_digest(tree: Path, capsys: pytest.CaptureFixture) -> None:
    spec = importlib.util.spec_from_file_location("bench_manifest", ROOT / "tools" / "bench_manifest.py")
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert script.main(tree) == 0
    written = (tree / "docs" / "bench" / "manifest-v1.txt").read_bytes()
    assert written == manifest.text(tree).encode() and b"\r" not in written
    assert capsys.readouterr().out.strip() == manifest.digest(tree)


def test_every_listed_path_has_an_lf_rule() -> None:
    rules = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    for path in manifest.hashed_paths(ROOT):
        pattern = "src/aer/bench/*.py" if path.startswith("src/aer/bench/") else path
        assert f"{pattern} eol=lf\n" in rules, path
