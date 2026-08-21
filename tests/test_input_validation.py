"""Malformed-input regression tests for the ctypes boundary.

Before v0.4.0.11 the prediction/acquisition methods took the point count from
``X.shape[0]`` and passed the array pointer to C without checking the second
dimension, so a 1-D input of shape ``(n_dim,)`` was misread as ``n_dim`` points
and a wrong-column-count matrix caused an out-of-bounds native read that
returned plausible garbage instead of raising. The theta/bounds/prior setters
``memcpy`` a fixed ``n_theta`` doubles and had the same class of gap.

These tests lock in the guards: malformed input must raise ``ValueError`` at the
Python boundary, never reach C. Run with: pytest tests/test_input_validation.py -v
"""
import numpy as np
import pytest

from picobo.engine import GP


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def fitted_gp(rng):
    """A fitted 3-D GP (N=25)."""
    D = 3
    X = rng.random((25, D))
    y = np.sum((X - 0.5) ** 2, axis=1)
    gp = GP(D)
    gp.fit(X, y, n_restarts=1)
    return gp


# ── Prediction / acquisition: wrong rank and wrong column count ──────────

PREDICT_METHODS = ["predict", "predict_mean", "predict_full_cov"]
ACQ_METHODS = ["acquisition_ei", "acquisition_lcb", "acquisition_pi"]


@pytest.mark.parametrize("method", PREDICT_METHODS)
def test_predict_rejects_1d_point(fitted_gp, method):
    """A bare (n_dim,) vector must raise, not be read as n_dim separate points."""
    x = np.array([0.1, 0.2, 0.3])  # shape (3,) for a 3-D model
    with pytest.raises(ValueError, match="2-D"):
        getattr(fitted_gp, method)(x)


@pytest.mark.parametrize("method", PREDICT_METHODS)
def test_predict_rejects_wrong_ncols(fitted_gp, method):
    """A matrix with the wrong number of columns must raise (was an OOB read)."""
    X = np.zeros((4, 2))  # 2 columns, model expects 3
    with pytest.raises(ValueError, match="columns"):
        getattr(fitted_gp, method)(X)


@pytest.mark.parametrize("method", ACQ_METHODS)
def test_acquisition_rejects_1d_point(fitted_gp, method):
    x = np.array([0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="2-D"):
        getattr(fitted_gp, method)(x, 0.5)


@pytest.mark.parametrize("method", ACQ_METHODS)
def test_acquisition_rejects_wrong_ncols(fitted_gp, method):
    X = np.zeros((4, 2))
    with pytest.raises(ValueError, match="columns"):
        getattr(fitted_gp, method)(X, 0.5)


@pytest.mark.parametrize("method", PREDICT_METHODS + ACQ_METHODS)
def test_rejects_non_finite(fitted_gp, method):
    X = np.full((2, 3), np.nan)
    args = (0.5,) if method in ACQ_METHODS else ()
    with pytest.raises(ValueError, match="non-finite"):
        getattr(fitted_gp, method)(X, *args)


def test_predict_accepts_single_point_reshaped(fitted_gp):
    """The documented single-point form (1, n_dim) still works and returns one value."""
    x = np.array([[0.1, 0.2, 0.3]])
    mean, std = fitted_gp.predict(x)
    assert mean.shape == (1,)
    assert std.shape == (1,)


# ── Empty input ──────────────────────────────────────────────────────────

def test_predict_empty_is_safe(fitted_gp):
    """An empty (0, n_dim) matrix must not read past the buffer.

    Zero points is a well-formed request (returns empty arrays) OR a clean
    error -- either is acceptable; a crash / garbage is not.
    """
    X = np.zeros((0, 3))
    try:
        mean, std = fitted_gp.predict(X)
        assert mean.shape == (0,)
    except ValueError:
        pass


# ── ei_value_grad: single-point length ──────────────────────────────────

def test_ei_value_grad_rejects_wrong_length(fitted_gp):
    with pytest.raises(ValueError, match="expected n_dim"):
        fitted_gp.ei_value_grad(np.array([0.1, 0.2]), 0.5)  # 2 != 3


# ── Acquisition-optimizer bounds ─────────────────────────────────────────

def test_optimize_ei_rejects_wrong_bound_length(fitted_gp):
    with pytest.raises(ValueError, match="length n_dim"):
        fitted_gp.optimize_ei(lb=[0, 0], ub=[1, 1], f_best=0.5)  # length 2 != 3


def test_optimize_ei_rejects_inverted_bounds(fitted_gp):
    with pytest.raises(ValueError, match="upper bound"):
        fitted_gp.optimize_ei(lb=[1, 1, 1], ub=[0, 0, 0], f_best=0.5)


def test_optimize_lcb_rejects_non_finite_bounds(fitted_gp):
    with pytest.raises(ValueError, match="non-finite"):
        fitted_gp.optimize_lcb(lb=[0, 0, np.inf], ub=[1, 1, 1])


# ── theta / bounds / prior length (n_theta) ──────────────────────────────

def test_set_theta_rejects_wrong_length(fitted_gp):
    n = fitted_gp.n_theta
    with pytest.raises(ValueError, match="n_theta"):
        fitted_gp.set_theta(np.zeros(n - 1))


def test_set_theta_bounds_rejects_wrong_length(fitted_gp):
    n = fitted_gp.n_theta
    with pytest.raises(ValueError, match="n_theta"):
        fitted_gp.set_theta_bounds(np.full(n - 1, -3.0), np.full(n, 3.0))


def test_set_prior_rejects_wrong_length(fitted_gp):
    n = fitted_gp.n_theta
    with pytest.raises(ValueError, match="n_theta"):
        fitted_gp.set_prior(np.zeros(n + 1), np.ones(n + 1))


def test_set_prior_rejects_nonpositive_var(fitted_gp):
    n = fitted_gp.n_theta
    with pytest.raises(ValueError, match="> 0"):
        fitted_gp.set_prior(np.zeros(n), np.zeros(n))


# ── Likelihood diagnostics: theta length must match n_theta ──────────────
# Before v0.4.0.12 these four methods trusted len(theta): the scalar variants
# read past an undersized array in C, and the grad variants allocated
# len(theta) elements while C wrote n_theta — a native out-of-bounds WRITE
# (heap corruption, delayed abort) reachable from public Python methods.

DIAG_SCALAR = ["neg_lml", "neg_lpl"]
DIAG_GRAD = ["neg_lml_grad", "neg_lpl_grad"]


@pytest.mark.parametrize("method", DIAG_SCALAR + DIAG_GRAD)
@pytest.mark.parametrize("delta", [-1, +1])
def test_diagnostics_reject_wrong_length_theta(fitted_gp, method, delta):
    n = fitted_gp.n_theta
    with pytest.raises(ValueError, match="n_theta"):
        getattr(fitted_gp, method)(np.zeros(n + delta))


@pytest.mark.parametrize("method", DIAG_SCALAR + DIAG_GRAD)
def test_diagnostics_reject_empty_and_scalar_theta(fitted_gp, method):
    with pytest.raises(ValueError, match="n_theta"):
        getattr(fitted_gp, method)(np.empty(0))
    with pytest.raises(ValueError, match="n_theta"):
        getattr(fitted_gp, method)(0.0)


@pytest.mark.parametrize("method", DIAG_SCALAR + DIAG_GRAD)
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_diagnostics_reject_non_finite_theta(fitted_gp, method, bad):
    theta = np.zeros(fitted_gp.n_theta)
    theta[-1] = bad
    with pytest.raises(ValueError, match="non-finite"):
        getattr(fitted_gp, method)(theta)


@pytest.mark.parametrize("method", DIAG_GRAD)
def test_diagnostics_grad_has_n_theta_elements(fitted_gp, method):
    val, grad = getattr(fitted_gp, method)(np.zeros(fitted_gp.n_theta))
    assert np.isfinite(val)
    assert grad.shape == (fitted_gp.n_theta,)
    assert np.all(np.isfinite(grad))


@pytest.mark.parametrize("method", DIAG_SCALAR + DIAG_GRAD)
def test_diagnostics_accept_convertible_theta(fitted_gp, method):
    """int / float32 / non-contiguous / 2-D inputs of the right size convert."""
    n = fitted_gp.n_theta
    ref = getattr(fitted_gp, method)(np.zeros(n))
    for theta in (np.zeros(n, dtype=np.int64),
                  np.zeros(n, dtype=np.float32),
                  np.zeros(2 * n)[::2],
                  np.zeros((1, n))):
        out = getattr(fitted_gp, method)(theta)
        if method in DIAG_GRAD:
            assert out[0] == ref[0]
            np.testing.assert_array_equal(out[1], ref[1])
        else:
            assert out == ref


# ── Subprocess crash isolation ───────────────────────────────────────────
# The v0.4.0.11 diagnostic-method defect corrupted the heap and aborted the
# interpreter LATER (exit 134, "corrupted size vs. prev_size") — inside a
# shared test runner that reads as an unexplained runner death. This test
# replays the exact malformed call in an isolated subprocess and asserts it
# now exits cleanly with a ValueError; if a future regression reintroduces a
# native crash, the failure is pinned to this test instead of killing pytest.

def test_undersized_theta_is_safe_in_subprocess():
    import subprocess
    import sys
    code = (
        "import numpy as np\n"
        "from picobo.engine import GP\n"
        "X = np.random.default_rng(0).random((25, 3))\n"
        "gp = GP(3)\n"
        "gp.fit(X, np.sum((X - 0.5) ** 2, axis=1), n_restarts=1)\n"
        "for m in ('neg_lml', 'neg_lml_grad', 'neg_lpl', 'neg_lpl_grad'):\n"
        "    try:\n"
        "        getattr(gp, m)(np.zeros(1))\n"
        "        raise SystemExit(f'{m}: no exception')\n"
        "    except ValueError:\n"
        "        pass\n"
        "print('OK')\n"
    )
    res = subprocess.run([sys.executable, "-c", code],
                         capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, (
        f"subprocess exited {res.returncode} (native crash?):\n"
        f"stdout={res.stdout!r}\nstderr={res.stderr!r}")
    assert "OK" in res.stdout


# ── Scalar numeric domains (v0.4.0.12) ───────────────────────────────────
# Variances/scales must be finite (and >= 0 or > 0), counts must be positive
# integers: several of these scalars flow into native allocation sizes and
# loop bounds, and invalid values previously produced misleading numerics
# instead of an immediate error.

def test_constructor_rejects_bad_noise():
    for bad in (-1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="noise"):
            GP(3, noise=bad)


def test_set_noise_rejects_bad_values(fitted_gp):
    for bad in (-1e-9, np.nan, -np.inf):
        with pytest.raises(ValueError, match="noise_var"):
            fitted_gp.set_noise(bad)
    fitted_gp.set_noise(0.0)  # zero variance is a supported (noise-free) case
    fitted_gp.set_noise(1e-6)


def test_set_theta_bounds_rejects_inverted(fitted_gp):
    n = fitted_gp.n_theta
    with pytest.raises(ValueError, match="upper bound"):
        fitted_gp.set_theta_bounds(np.full(n, 3.0), np.full(n, -3.0))


def test_set_dsp_prior_rejects_nonpositive_sigma(fitted_gp):
    for bad in (0.0, -1.0, np.nan):
        with pytest.raises(ValueError, match="sigma"):
            fitted_gp.set_dsp_prior(bad)


@pytest.mark.parametrize("method", ["fit", "fit_adaptive", "fit_warm"])
@pytest.mark.parametrize("bad", [-3, 2.5])
def test_fit_rejects_bad_n_restarts(fitted_gp, rng, method, bad):
    # n_restarts=0 stays valid for backward compatibility (C clamps it to 1).
    X = rng.random((10, 3))
    y = X.sum(axis=1)
    with pytest.raises(ValueError, match="n_restarts"):
        getattr(fitted_gp, method)(X, y, n_restarts=bad)


def test_set_warm_restarts_rejects_negative(fitted_gp):
    with pytest.raises(ValueError, match="n_restarts"):
        fitted_gp.set_warm_restarts(-1)


def test_set_refit_strategy_rejects_bad_interval(fitted_gp):
    for bad in (0, -5, 1.5):
        with pytest.raises(ValueError, match="interval"):
            fitted_gp.set_refit_strategy("periodic", interval=bad)


@pytest.mark.parametrize("kwargs", [
    {"n_candidates": 0}, {"n_candidates": -8}, {"n_candidates": 2.5},
    {"n_local_starts": -1}, {"max_lbfgs_iter": -1},
])
def test_optimize_rejects_bad_counts(fitted_gp, kwargs):
    lb, ub = np.zeros(3), np.ones(3)
    with pytest.raises(ValueError):
        fitted_gp.optimize_ei(lb, ub, f_best=0.5, **kwargs)
    with pytest.raises(ValueError):
        fitted_gp.optimize_lcb(lb, ub, **kwargs)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_acquisition_rejects_non_finite_scalar_params(fitted_gp, bad):
    lb, ub = np.zeros(3), np.ones(3)
    Xc = np.full((2, 3), 0.5)
    with pytest.raises(ValueError, match="f_best"):
        fitted_gp.optimize_ei(lb, ub, f_best=bad)
    with pytest.raises(ValueError, match="kappa"):
        fitted_gp.optimize_lcb(lb, ub, kappa=bad)
    with pytest.raises(ValueError, match="f_best"):
        fitted_gp.acquisition_ei(Xc, bad)
    with pytest.raises(ValueError, match="kappa"):
        fitted_gp.acquisition_lcb(Xc, kappa=bad)
    with pytest.raises(ValueError, match="f_best"):
        fitted_gp.acquisition_pi(Xc, bad)
    with pytest.raises(ValueError, match="f_best"):
        fitted_gp.ei_value_grad(np.full(3, 0.5), bad)


def test_optimize_screen_only_still_works(fitted_gp):
    """n_local_starts=0 / max_lbfgs_iter=0 stay valid (screen-only modes)."""
    lb, ub = np.zeros(3), np.ones(3)
    x, val = fitted_gp.optimize_ei(lb, ub, f_best=0.5, n_candidates=64,
                                   n_local_starts=0, max_lbfgs_iter=0)
    assert x.shape == (3,) and np.isfinite(val)


# ── Constructor: no silent fallbacks ─────────────────────────────────────

def test_unknown_kernel_raises():
    with pytest.raises(ValueError, match="kernel must be one of"):
        GP(3, kernel="cubic")  # was silently coerced to RBF


def test_unknown_ard_mode_raises():
    with pytest.raises(ValueError, match="ard_mode must be one of"):
        GP(3, ard_mode="diagonal")


def test_set_ard_mode_rejects_out_of_range_group(fitted_gp):
    with pytest.raises(ValueError, match="out of range"):
        fitted_gp.set_ard_mode("grouped", groups=[[0, 1], [2, 9]])  # 9 >= n_dim


# ── Consistent error policy on numerical fit/update failure ──────────────
# A fit/update that hits the C Cholesky sentinel leaves the model unusable.
# Policy (v0.4.0.11): such a failure warns and marks the model failed; any
# later predict/acquisition call raises RuntimeError until a successful (re)fit.

def test_record_fit_result_oom_sentinel_raises_without_poisoning(fitted_gp):
    """-2e20 (GP_FIT_FAIL_NOMEM) means the C layer could not grow the model
    and left the previous fit unchanged: MemoryError, model stays usable."""
    with pytest.raises(MemoryError, match="unchanged"):
        fitted_gp._record_fit_result(GP._FIT_OOM_SENTINEL, "fit")
    assert fitted_gp._fit_failed is False
    mean, _ = fitted_gp.predict(np.full((1, 3), 0.5))  # still usable
    assert np.isfinite(mean[0])


def test_record_fit_result_marks_and_warns_on_sentinel(fitted_gp):
    # A good value keeps the model usable and clears the flag.
    fitted_gp._record_fit_result(1.5, "fit")
    assert fitted_gp._fit_failed is False
    # The sentinel (and any non-finite value) marks failure and warns.
    for bad in (GP._FIT_FAIL_SENTINEL, GP._FIT_FAIL_SENTINEL - 1.0,
                float("nan"), float("-inf")):
        with pytest.warns(RuntimeWarning, match="Cholesky"):
            fitted_gp._record_fit_result(bad, "fit")
        assert fitted_gp._fit_failed is True
        # Reset for the next iteration.
        fitted_gp._record_fit_result(1.0, "fit")


def test_catastrophic_finite_lml_is_not_a_sentinel(fitted_gp):
    """A genuine, hugely negative finite LML (successful factorization on a
    terribly scaled target — e.g. an update against a degenerate target
    transform early in an Optimizer run) must NOT be misread as a C failure
    code. Regression: `<=` sentinel comparisons classified any lml below
    -2e20 as OOM, turning such fits into spurious MemoryErrors (reachable
    from Optimizer.tell_one at N=2 on targets with large dynamic range,
    e.g. rosenbrock at D=8; observed lml ~ -7.6e21)."""
    # Classification level: far-below-sentinel finite values are successes.
    for v in (-2.1e20, -1e21, -7.6e21, -1e300):
        out = fitted_gp._record_fit_result(v, "update")
        assert out == v
        assert fitted_gp._fit_failed is False
    # End-to-end: a huge-magnitude appended target drives lml ~ -1e21 while
    # the factorization itself is fine. Must not raise, model stays usable.
    gp = GP(2)
    gp.fit(np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([0.0, 1.0]),
           n_restarts=1)
    lml = gp.update(np.array([0.5, 0.5]), 1e12)
    assert np.isfinite(lml)
    mean, _ = gp.predict(np.array([[0.25, 0.25]]))
    assert np.all(np.isfinite(mean))


PREDICT_AND_ACQ = PREDICT_METHODS + ACQ_METHODS + ["ei_value_grad",
                                                   "optimize_ei", "optimize_lcb"]


@pytest.mark.parametrize("method", PREDICT_AND_ACQ)
def test_use_after_failed_fit_raises(fitted_gp, rng, method):
    """After a failed fit/update, using the model must raise, not return garbage."""
    fitted_gp._fit_failed = True
    D = fitted_gp._n_dim
    Xc = rng.random((5, D))
    calls = {
        "predict": lambda: fitted_gp.predict(Xc),
        "predict_mean": lambda: fitted_gp.predict_mean(Xc),
        "predict_full_cov": lambda: fitted_gp.predict_full_cov(Xc),
        "acquisition_ei": lambda: fitted_gp.acquisition_ei(Xc, 0.0),
        "acquisition_lcb": lambda: fitted_gp.acquisition_lcb(Xc, 2.0),
        "acquisition_pi": lambda: fitted_gp.acquisition_pi(Xc, 0.0),
        "ei_value_grad": lambda: fitted_gp.ei_value_grad(Xc[0], 0.0),
        "optimize_ei": lambda: fitted_gp.optimize_ei(np.zeros(D), np.ones(D), 0.0),
        "optimize_lcb": lambda: fitted_gp.optimize_lcb(np.zeros(D), np.ones(D)),
    }
    with pytest.raises(RuntimeError, match="failed numerically"):
        calls[method]()


def test_successful_refit_clears_failed_state(fitted_gp, rng):
    """A successful (re)fit recovers a model previously marked failed."""
    fitted_gp._fit_failed = True
    D = fitted_gp._n_dim
    X = rng.random((20, D))
    y = np.sum(X, axis=1)
    lml = fitted_gp.fit(X, y, n_restarts=1)
    assert np.isfinite(lml)
    assert fitted_gp._fit_failed is False
    mean, std = fitted_gp.predict(rng.random((3, D)))  # no longer raises
    assert np.all(np.isfinite(mean)) and np.all(np.isfinite(std))
