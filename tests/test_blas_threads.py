"""Tests for size-aware BLAS thread control (picobo._threads)."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

import picobo
from picobo import _threads


def _mode_under_env(**env):
    """Return (_MODE, _FIXED_N) that picobo._threads resolves under ``env``.

    Runs in a FRESH interpreter (the module reads the environment once, at
    import); a subprocess leaves this process untouched.
    The child imports the same picobo package as this process (in-tree or
    installed wheel) via PYTHONPATH.
    """
    child_env = dict(os.environ)
    for k in ("PICOBO_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        child_env.pop(k, None)
    child_env.update(env)
    pkg_parent = os.path.dirname(os.path.dirname(os.path.abspath(picobo.__file__)))
    child_env["PYTHONPATH"] = os.pathsep.join(
        p for p in (pkg_parent, child_env.get("PYTHONPATH", "")) if p)
    code = ("import json, picobo, picobo._threads as t; "
            "assert picobo.__file__ == __import__('sys').argv[1], picobo.__file__; "
            "print(json.dumps([t._MODE, t._FIXED_N]))")
    out = subprocess.run([sys.executable, "-c", code, picobo.__file__],
                         env=child_env, capture_output=True, text=True,
                         timeout=120)
    assert out.returncode == 0, out.stderr
    mode, fixed = json.loads(out.stdout.strip().splitlines()[-1])
    return mode, fixed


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


# ── In-process: env resolution and backend probing ───────────────────────
# The subprocess tests above exercise the real import-time path; these call
# the resolver functions directly with a patched environment and a recording
# BLAS setter (no reload, the real BLAS thread count is never changed), so
# every branch also runs -- and is measured -- in this process.
@pytest.fixture
def fake_blas(monkeypatch):
    calls = []
    monkeypatch.setattr(_threads, "_set_threads",
                        lambda n: calls.append(int(n)) or True)
    monkeypatch.setattr(_threads, "_get_threads",
                        lambda: calls[-1] if calls else 3)
    monkeypatch.setattr(_threads, "_LAST_APPLIED", None)
    monkeypatch.setattr(_threads, "_MODE", _threads._MODE)
    monkeypatch.setattr(_threads, "_FIXED_N", _threads._FIXED_N)
    for k in ("PICOBO_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        monkeypatch.delenv(k, raising=False)
    return calls


@pytest.mark.parametrize("env,mode,fixed,pushed", [
    ({}, "auto", None, [_threads.auto_threads_for_n(0)]),
    ({"PICOBO_NUM_THREADS": "auto"}, "auto", None, []),
    ({"PICOBO_NUM_THREADS": " 3 "}, "fixed", 3, [min(3, _threads._CPU_COUNT)]),
    ({"PICOBO_NUM_THREADS": "0"}, "fixed", 1, [1]),
    ({"PICOBO_NUM_THREADS": "lots"}, "auto", None, []),
    ({"PICOBO_NUM_THREADS": ""}, "auto", None, [_threads.auto_threads_for_n(0)]),
    ({"OPENBLAS_NUM_THREADS": "6"}, "external", None, []),
    ({"OMP_NUM_THREADS": "6"}, "external", None, []),
    ({"PICOBO_NUM_THREADS": "auto", "OMP_NUM_THREADS": "6"}, "auto", None, []),
])
def test_init_from_env_in_process(fake_blas, monkeypatch, env, mode, fixed,
                                  pushed):
    monkeypatch.setattr(_threads, "_FIXED_N", None)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    _threads._init_from_env()
    assert _threads._MODE == mode
    if fixed is not None:
        assert _threads._FIXED_N == fixed
    assert fake_blas == pushed


def test_apply_for_n_by_mode_in_process(fake_blas, monkeypatch):
    monkeypatch.setattr(_threads, "_MODE", "auto")
    _threads.apply_for_n(10)
    _threads.apply_for_n(20)                     # same count: deduplicated
    _threads.apply_for_n(1000)
    expected = []
    for n in (10, 20, 1000):
        t = _threads.auto_threads_for_n(n)
        if not expected or expected[-1] != t:
            expected.append(t)
    assert fake_blas == expected
    monkeypatch.setattr(_threads, "_MODE", "fixed")
    monkeypatch.setattr(_threads, "_FIXED_N", 1)
    _threads.apply_for_n(1000)
    assert fake_blas[-1] == 1
    n = len(fake_blas)
    monkeypatch.setattr(_threads, "_MODE", "external")
    _threads.apply_for_n(1000)
    assert len(fake_blas) == n                   # external: untouched


def test_uncontrollable_blas_in_process(monkeypatch):
    monkeypatch.setattr(_threads, "_set_threads", None)
    monkeypatch.setattr(_threads, "_get_threads", None)
    monkeypatch.setattr(_threads, "_MODE", _threads._MODE)
    monkeypatch.setattr(_threads, "_FIXED_N", _threads._FIXED_N)
    assert _threads.set_blas_threads(2) is None
    st = _threads.get_blas_threads()
    assert st["controllable"] is False and st["current"] is None
    assert st["mode"] == "fixed" and st["fixed"] == 2
    _threads.apply_for_n(10)                     # no backend: no-op


def test_get_threads_failure_reported_as_unknown(fake_blas, monkeypatch):
    def broken():
        raise OSError("no BLAS")
    monkeypatch.setattr(_threads, "_get_threads", broken)
    assert _threads.get_blas_threads()["current"] is None


class _NoForwarder:
    """A libpicobo stand-in without the thread-control forwarder."""


class _ForwarderCannotControl:
    @staticmethod
    def picobo_set_blas_threads(n):
        return 0

    @staticmethod
    def picobo_get_blas_threads():
        return 1

    @staticmethod
    def picobo_can_control_blas_threads():
        return 0


@pytest.mark.parametrize("lib", [_NoForwarder, _ForwarderCannotControl])
def test_resolve_backend_fallback_probe(monkeypatch, lib):
    """Without a usable forwarder the resolver probes the process for an
    OpenBLAS set/get pair; it returns either a working pair or (None, None)
    and never changes the thread count itself."""
    monkeypatch.setattr(_threads, "_lib", lib)
    setter, getter = _threads._resolve_backend()
    assert (setter is None) == (getter is None)
    if getter is not None:
        assert isinstance(getter(), int) and getter() >= 1


def test_resolve_backend_forwarder():
    setter, getter = _threads._resolve_backend()
    if _threads._lib.picobo_can_control_blas_threads():
        assert getter() >= 1


def teardown_module(module):
    # Leave the process in the default auto state for any later tests.
    picobo.set_blas_threads("auto")
