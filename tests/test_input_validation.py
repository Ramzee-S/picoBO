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

import picobo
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
