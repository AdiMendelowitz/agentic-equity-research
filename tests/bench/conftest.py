"""One BLAS and OpenMP thread for bench tests, as in the harness's workers, restored afterwards."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from threadpoolctl import threadpool_limits

from aer.bench import machine


@pytest.fixture(autouse=True, scope="module")
def one_thread() -> Iterator[None]:
    with threadpool_limits(limits=1):
        yield


@pytest.fixture(autouse=True)
def restore_thread_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in machine.THREAD_VARS:  # the harness sets these in its own process
        monkeypatch.setenv(name, "1")
