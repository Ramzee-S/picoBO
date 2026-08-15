"""Tests for size-aware BLAS thread control (picobo._threads)."""
import importlib
import os
import sys

import numpy as np
import pytest

import picobo
from picobo import _threads


def _mode_under_env(**env):
    """Return (_MODE, _FIXED_N) that picobo._threads resolves under ``env``.

    Reloads the module with the patched environment, captures the resolved
    state, then restores the environment and reloads back to the default.
    (importlib.reload mutates the module in place, so we snapshot the values
    before restoring rather than returning the module object.)
    """
    saved = {k: os.environ.get(k) for k in
             ("PICOBO_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")}
    try:
        for k in saved:
            os.environ.pop(k, None)
        for k, v in env.items():
            os.environ[k] = v
        m = importlib.reload(_threads)
        return m._MODE, m._FIXED_N
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        importlib.reload(_threads)


def test_tiers_monotonic_and_bounded():
    prev = 0
    for n in (0, 50, 127, 128, 200, 383, 384, 1000):
        t = _threads.auto_threads_for_n(n)
        assert t >= 1
        assert t <= _threads._MAX_TIER_THREADS
        assert t <= (os.cpu_count() or 1)
        assert t >= prev  # non-decreasing in N
        prev = t


def test_tier_boundaries():
    # Floor is 2 (a 1-thread fit starves the loop's acquisition step); cap 4.
    cap = min(4, os.cpu_count() or 1)
    assert _threads.auto_threads_for_n(1) == min(2, os.cpu_count() or 1)
    assert _threads.auto_threads_for_n(127) == min(2, os.cpu_count() or 1)
    assert _threads.auto_threads_for_n(128) == cap
    assert _threads.auto_threads_for_n(10_000) == cap


def test_get_state_keys():
    st = picobo.get_blas_threads()
    for k in ("mode", "current", "fixed", "controllable", "cpu_count", "policy"):
        assert k in st


def test_set_fixed_and_auto_roundtrip():
    st0 = picobo.get_blas_threads()
    if not st0["controllable"]:
        pytest.skip("BLAS thread count not controllable in this build")
    picobo.set_blas_threads(2)
    st = picobo.get_blas_threads()
    assert st["mode"] == "fixed"
    assert st["current"] == 2
    picobo.set_blas_threads("auto")
    assert picobo.get_blas_threads()["mode"] == "auto"


def test_set_invalid():
    with pytest.raises(ValueError):
        picobo.set_blas_threads(0)
    with pytest.raises(ValueError):
        picobo.set_blas_threads("nonsense")


def test_auto_applies_per_fit_size():
    st = picobo.get_blas_threads()
    if not st["controllable"]:
        pytest.skip("BLAS thread count not controllable in this build")
    picobo.set_blas_threads("auto")
    rng = np.random.default_rng(0)
    gp = picobo.GP(4)
    Xb = rng.random((200, 4)); gp.fit(Xb, Xb.sum(1))
    assert picobo.get_blas_threads()["current"] == _threads.auto_threads_for_n(200)
    Xs = rng.random((40, 4)); gp.fit(Xs, Xs.sum(1))
    assert picobo.get_blas_threads()["current"] == _threads.auto_threads_for_n(40)


def test_env_precedence_fixed():
    mode, fixed = _mode_under_env(PICOBO_NUM_THREADS="8")
    assert mode == "fixed" and fixed == 8


def test_env_precedence_external():
    mode, _ = _mode_under_env(OMP_NUM_THREADS="6")
    assert mode == "external"


def test_env_picobo_auto_beats_external():
    mode, _ = _mode_under_env(PICOBO_NUM_THREADS="auto", OMP_NUM_THREADS="6")
    assert mode == "auto"


def test_env_default_is_auto():
    mode, _ = _mode_under_env()
    assert mode == "auto"


def teardown_module(module):
    # Leave the process in the default auto state for any later tests.
    picobo.set_blas_threads("auto")
