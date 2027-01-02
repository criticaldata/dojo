"""Check native limits after initialization and restoration on failure."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from threading import Lock
from time import sleep
from typing import Any

import numpy as np
import pytest
import torch
from threadpoolctl import threadpool_info, threadpool_limits

from dojo_audit.adapters import shortkit


def test_native_thread_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    # Initialize the numerical runtime before changing the environment.
    import_module("sklearn.cluster")
    a = np.zeros(8, dtype=int)
    keys = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
    for n, key in enumerate(keys, start=2):
        monkeypatch.setenv(key, str(n))
    before = {key: os.environ[key] for key in keys}
    active = Lock()

    def interrupted(*args: Any, **kwargs: Any) -> None:
        assert active.acquire(blocking=False), "overlapping process-wide limits"
        try:
            pools = threadpool_info()
            assert pools and all(pool["num_threads"] == 1 for pool in pools)
            assert torch.get_num_threads() == 1
            for line in torch.__config__.parallel_info().splitlines():
                if "mkl_get_max_threads()" in line:
                    assert int(line.split(":")[-1]) == 1
            assert kwargs["config"].seed == 42
            sleep(0.03)
            raise RuntimeError("interrupted")
        finally:
            active.release()

    def run() -> None:
        with pytest.raises(RuntimeError, match="interrupted"):
            shortkit.run_audit(a[:, None], a, a, seed=42)

    monkeypatch.setattr(shortkit, "conditional_audit", interrupted)
    previous = torch.get_num_threads()
    prior_mkl = shortkit._torch_mkl_threads()
    # Exercise the first call outside any nested limit. On a cold process
    # MKL can follow OpenMP until torch.set_num_threads sets its own limit.
    # Establish that state here instead of relying on an earlier test.
    run()
    assert torch.get_num_threads() == previous
    assert shortkit._torch_mkl_threads() == prior_mkl
    with threadpool_limits(limits=3 if prior_mkl == 2 else 2):
        initial = threadpool_info()
        outer_mkl = shortkit._torch_mkl_threads()
        run()
        assert threadpool_info() == initial
        assert shortkit._torch_mkl_threads() == outer_mkl
    assert torch.get_num_threads() == previous
    assert shortkit._torch_mkl_threads() == prior_mkl
    initial = threadpool_info()
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(run) for _ in range(2)]
        for future in futures:
            future.result()
    assert threadpool_info() == initial
    assert {key: os.environ[key] for key in keys} == before


def test_uncontrolled_pool_stops_before_scoring(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shortkit, "threadpool_info", lambda: [{"num_threads": 4}])
    a = np.zeros(8, dtype=int)
    with pytest.raises(ValueError, match="separate process"):
        shortkit.run_audit(a[:, None], a, a)
