"""Standalone BO convenience function — no COBO dependency required.

Usage:
    from picobo import minimize

    def objective(x):
        return sum((xi - 0.5)**2 for xi in x)

    result = minimize(objective, d=5, budget=100)
    print(f"Best: x={result['best_x']}, y={result['best_y']}")
"""
import numpy as np
from .optimizer import Optimizer


def minimize(objective, d, budget, bounds=None, seed=42,
             n_initial=None, kernel=None, optimize_noise=True,
             refit_interval=None, n_restarts=None,
             n_sobol_candidates=None, n_local_starts=None,
             max_lbfgs_iter=None,
             fit_objective="lml", select_by="nlml", warm_restarts=1,
             theta_prior=None, dsp_sigma=1.0,
             refit_strategy=None, preset="quality"):
    """Run Bayesian Optimization to minimize an objective function.

    Parameters
    ----------
    objective : callable
        Function f(x) -> float, where x is a 1D array of length d.
    d : int
        Input dimensionality.
    budget : int
        Total number of function evaluations.
    bounds : array-like (d, 2), optional
        Search bounds [[lo, hi], ...]. Default: [0, 1]^d.
    seed : int
        Random seed for initial design.
    n_initial : int, optional
        Number of initial Sobol points. Default: max(2*d, 5).
    kernel : str
        GP kernel: 'rbf', 'matern32', 'matern52'.
    optimize_noise : bool
        Jointly learn the observation-noise variance during hyperparameter
        optimization (L-BFGS with a LogNormal prior).
    refit_interval : int
        Refit hyperparameters every N iterations.
    n_restarts : int
        L-BFGS restarts for hyperopt.
    n_sobol_candidates : int
        Sobol candidates for acquisition screening.
    n_local_starts : int
        Multi-start L-BFGS refinement.
    max_lbfgs_iter : int
        Max L-BFGS iterations per start.
    fit_objective : str
        Hyperparameter fitting objective: 'lml' (default, FAST) or 'loo'
        (LOO pseudo-likelihood — SLOW with the full-ARD setup used here;
        see :class:`Optimizer`).
    select_by : str
        Multi-restart winner criterion: 'nlml' (default) or 'loo'
        (CV-based restart selection — FAST; see :class:`Optimizer`).
    warm_restarts : int
        Restarts for the periodic warm refits (default 1; values > 1 add
        random escape restarts — FAST).
    theta_prior : str
        'none' or 'dsp' (quality gear): dimension-scaled lengthscale prior —
        MAP fitting, composes with either objective (FAST).
    dsp_sigma : float
        Prior std (log-space) for theta_prior='dsp' (default 1.0).
    refit_strategy : str
        'amortized' (gears), 'periodic' (preset=None), 'full', 'warm',
        'none', or 'adaptive'
        (periodic ceiling + early refits on LOO-diagnostic degradation;
        see :class:`Optimizer`).
    preset : str or None
        Gear: "quality" (default), "balanced", "fast" (see
        :data:`picobo.optimizer.GEAR_PRESETS`), or None for the historical
        base (Matern-3/2, 2 restarts, otherwise the stock Optimizer options).
        The options above that default to None take the gear's value (or
        the stock value); values passed explicitly always win.

    Returns
    -------
    dict with keys:
        best_x : ndarray — best point found
        best_y : float — best objective value
        X : ndarray (budget, d) — all evaluated points
        y : ndarray (budget,) — all objective values
        history : list — best_y after each evaluation
    """
    if bounds is None:
        bounds = np.column_stack([np.zeros(d), np.ones(d)])
    bounds = np.asarray(bounds, dtype=np.float64)

    if n_initial is None:
        n_initial = max(2 * d, 5)
    n_initial = min(n_initial, budget)

    # v3 Optimizer with target standardization + Yeo-Johnson transform; by
    # default the "quality" gear (the benchmarked configuration). Options
    # left at None resolve inside Optimizer (explicit > gear > stock).
    # With preset=None, minimize() keeps its historical base:
    # Matern-3/2 with 2 restarts on the Optimizer stock configuration.
    if preset is None:
        kernel = "matern32" if kernel is None else kernel
        n_restarts = 2 if n_restarts is None else n_restarts
    surr = Optimizer(
        n_dim=d, kernel=kernel, noise=1e-4,
        refit_strategy=refit_strategy, refit_interval=refit_interval,
        n_restarts=n_restarts, n_sobol_candidates=n_sobol_candidates,
        n_local_starts=n_local_starts, max_local_iters=max_lbfgs_iter,
        optimize_noise=optimize_noise,
        y_standardize=True, power_transform=True,
        fit_objective=fit_objective, select_by=select_by,
        warm_restarts=warm_restarts,
        theta_prior=theta_prior, dsp_sigma=dsp_sigma,
        preset=preset,
    )

    # Initial design: Sobol
    try:
        from scipy.stats.qmc import Sobol
        sob = Sobol(d, scramble=True, seed=seed)
        X_init = sob.random(n_initial)
    except ImportError:
        rng = np.random.default_rng(seed)
        X_init = rng.random((n_initial, d))

    # Scale to bounds
    lb, ub = bounds[:, 0], bounds[:, 1]
    X_init = lb + X_init * (ub - lb)

    # Evaluate initial points
    X_all = list(X_init)
    y_all = [objective(x) for x in X_init]

    surr.tell(np.array(X_all), np.array(y_all))
    best_y = min(y_all)
    best_x = X_all[y_all.index(best_y)]
    history = [best_y] * n_initial

    # BO loop
    for _ in range(budget - n_initial):
        x_next = surr.suggest(f_best=best_y, bounds=bounds)
        y_next = objective(x_next)
        X_all.append(x_next)
        y_all.append(y_next)
        surr.tell_one(x_next, y_next)

        if y_next < best_y:
            best_y = y_next
            best_x = x_next.copy()
        history.append(best_y)

    return {
        "best_x": np.asarray(best_x),
        "best_y": best_y,
        "X": np.array(X_all),
        "y": np.array(y_all),
        "history": history,
    }
