"""Guards on the CI dependency audit job and on locked syncs in .github/workflows/ci.yml."""

import re
import sys
import warnings
from datetime import date, timedelta
from pathlib import Path

import pytest

CI_YML = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "ci.yml"
WARN_DAYS = 14
_IGNORE = re.compile(r"--ignore-vuln[ =](\S+)")
_EXPIRES = re.compile(r"expires (\d{4}-\d{2}-\d{2})")


def _today() -> date:
    return date.today()


def _lines() -> list[str]:
    return CI_YML.read_text(encoding="utf-8").splitlines()


def _job_block(name: str) -> list[str]:
    lines = _lines()
    start = next((i for i, ln in enumerate(lines) if ln == f"  {name}:"), None)
    assert start is not None, f"job {name} missing from ci.yml"
    end = next((i for i in range(start + 1, len(lines)) if re.match(r"  \S+:\s*$", lines[i])), len(lines))
    return lines[start:end]


def check_ignores(lines: list[str]) -> list[str]:
    """Return the problems with every --ignore-vuln line; warn when an expiry is within WARN_DAYS."""
    problems: list[str] = []
    today = _today()
    for i, line in enumerate(lines):
        found = _IGNORE.search(line)
        if not found:
            continue
        vuln_id = found.group(1)
        above = lines[i - 1].strip() if i else ""
        expires = _EXPIRES.search(above)
        detail = _EXPIRES.sub("", above.lstrip("# ")).replace(vuln_id, "")
        if not above.startswith("#") or vuln_id not in above or not expires or len(detail.split()) < 2:
            problems.append(f"line {i + 1}: {vuln_id} needs a comment above with id, package, reason and expires date")
            continue
        expiry = date.fromisoformat(expires.group(1))
        if today > expiry:
            problems.append(f"line {i + 1}: {vuln_id} expired on {expiry}")
        elif expiry - today <= timedelta(days=WARN_DAYS):
            warnings.warn(f"line {i + 1}: {vuln_id} expires on {expiry}", stacklevel=2)
    return problems


def test_audit_job_present_with_timeout_and_no_continue_on_error() -> None:
    block = "\n".join(_job_block("audit"))
    assert "timeout-minutes: 10" in block
    assert "continue-on-error" not in block
    assert "uv export --locked" in block
    assert "pip-audit==" in block


def test_ci_ignore_vuln_lines_are_documented_and_unexpired() -> None:
    assert check_ignores(_lines()) == []


def test_every_uv_sync_is_locked() -> None:
    syncs = [ln for ln in _lines() if "uv sync" in ln]
    assert syncs, "no uv sync line found"
    assert all("--locked" in ln for ln in syncs), syncs


def _with_today(monkeypatch: pytest.MonkeyPatch, today: date) -> None:
    monkeypatch.setattr(sys.modules[__name__], "_today", lambda: today)


_SAMPLE = [
    "      # GHSA-xxxx-yyyy-zzzz requests: fix not released, expires 2027-03-01",
    "      - run: uvx pip-audit --ignore-vuln GHSA-xxxx-yyyy-zzzz -r r.txt",
]


def test_ignore_vuln_before_expiry_passes_without_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    _with_today(monkeypatch, date(2027, 3, 1) - timedelta(days=WARN_DAYS + 1))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert check_ignores(_SAMPLE) == []


def test_ignore_vuln_inside_window_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    _with_today(monkeypatch, date(2027, 3, 1) - timedelta(days=WARN_DAYS))
    with pytest.warns(UserWarning, match="expires on 2027-03-01"):
        assert check_ignores(_SAMPLE) == []


def test_ignore_vuln_after_expiry_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    _with_today(monkeypatch, date(2027, 3, 2))
    assert any("expired" in p for p in check_ignores(_SAMPLE))


def test_ignore_vuln_on_expiry_day_still_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    _with_today(monkeypatch, date(2027, 3, 1))
    with pytest.warns(UserWarning):
        assert check_ignores(_SAMPLE) == []


def test_ignore_vuln_without_comment_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    _with_today(monkeypatch, date(2026, 12, 9))
    assert check_ignores(_SAMPLE[1:]) != []
    assert check_ignores(["      # GHSA-xxxx-yyyy-zzzz", _SAMPLE[1]]) != []


def test_local_check_runs_the_audit_of_the_ci_job() -> None:
    check = (Path(__file__).resolve().parents[1] / "tools" / "check.ps1").read_text(encoding="utf-8")
    block = "\n".join(_job_block("audit"))
    assert sorted(v.rstrip('"') for v in _IGNORE.findall(check)) == sorted(_IGNORE.findall(block))
    assert "uvx pip-audit==2.10.1 --disable-pip --no-deps -r" in check and "pip-audit==2.10.1" in block
    assert "uv export --locked --no-emit-project --all-extras --format requirements-txt" in check
    assert "test_the_report_page_equals_the_committed_snapshot" in check


def test_fresh_reproduce_takes_repo_and_ref() -> None:
    script = (Path(__file__).resolve().parents[1] / "tools" / "fresh_reproduce.ps1").read_text(encoding="utf-8")
    params = re.search(r"param\((.*?)\n\)", script, re.S)
    assert params is not None
    assert re.findall(r"\[string\]\$(\w+)", params.group(1)) == ["Repo", "Ref"]
    assert script.count("Mandatory = $true") == 2
    for needle in ("git clone --no-local", '".scratch"', "fresh-$stamp", "uv sync --frozen --extra dev"):
        assert needle in script, needle
    assert "reproduce.py --skip-control" in script and "RESULT: REPRODUCED" in script and "RESULT: STOP" in script
