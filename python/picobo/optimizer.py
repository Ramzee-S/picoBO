"""Optimizer — picoBO with quality enhancements for competitive BO.

Modular improvements over OptimizerV2:
1. Y-standardization: zero-mean, unit-variance transform on targets
2. Acquisition portfolio: EI/LCB alternation for exploration/exploitation balance
3. Power transform: Yeo-Johnson on targets for non-Gaussian distributions
4. Hyperparameter ensemble: Laplace-approximation theta samples, averaged acquisition
5. Input warping: Kumaraswamy CDF warping per dimension
6. Thompson Sampling: posterior sampling for natural multimodal exploration
7. Adaptive LCB kappa: GP-UCB style decaying exploration schedule
8. Local penalization: single-point repulsion from evaluated (training)
   points for diversity — NOT the González batch-sibling penalization,
   which lives on OptimizerV2 as suggest_batch(strategy="lp")
9. Adaptive candidate scaling: more Sobol candidates at higher D
10. Copula transform: empirical CDF -> standard normal, more robust than Yeo-Johnson
11. Trust region: TuRBO-style adaptive local box around the incumbent
    (on in all gears)

All options are independently toggleable. The target transforms are O(N);
the GP engine and the acquisition remain in C.
"""
import numpy as np
from .engine import GP

try:
    from . import _lib  # noqa: F401 -- availability probe for the C fast path
    _HAS_C_EXT = True
except (ImportError, OSError):
    _HAS_C_EXT = False


# ── Yeo-Johnson helpers ──────────────────────────────────────────────

def _yeo_johnson_transform(y, lmbda):
    """Yeo-Johnson transform (works for all real y, unlike Box-Cox)."""
    out = np.empty_like(y)
    pos = y >= 0
    neg = ~pos
    if lmbda != 0:
        out[pos] = ((y[pos] + 1) ** lmbda - 1) / lmbda
    else:
        out[pos] = np.log1p(y[pos])
    if lmbda != 2:
        out[neg] = -((-y[neg] + 1) ** (2 - lmbda) - 1) / (2 - lmbda)
    else:
        out[neg] = -np.log1p(-y[neg])
    return out


def _yeo_johnson_inverse(y_t, lmbda):
    """Inverse Yeo-Johnson transform."""
    out = np.empty_like(y_t)
    pos = y_t >= 0
    neg = ~pos
    if lmbda != 0:
        out[pos] = (y_t[pos] * lmbda + 1) ** (1 / lmbda) - 1
    else:
        out[pos] = np.expm1(y_t[pos])
    if lmbda != 2:
        out[neg] = 1 - (-(2 - lmbda) * y_t[neg] + 1) ** (1 / (2 - lmbda))
    else:
        out[neg] = 1 - np.exp(-y_t[neg])
    return out


def _yeo_johnson_loglik(y, lmbda):
    """Log-likelihood of Yeo-Johnson transform for lambda selection."""
    y_t = _yeo_johnson_transform(y, lmbda)
    n = len(y)
    var = np.var(y_t)
    if var < 1e-30:
        return -np.inf
    ll = -n / 2 * np.log(var)
    ll += (lmbda - 1) * np.sum(np.sign(y) * np.log1p(np.abs(y)))
    return ll


def _optimal_yeo_johnson_lambda(y, lambdas=None):
    """Find optimal lambda by grid search over common values."""
    if lambdas is None:
        lambdas = np.linspace(-2, 2, 41)
    best_ll = -np.inf
    best_lam = 1.0
    for lam in lambdas:
        ll = _yeo_johnson_loglik(y, lam)
        if ll > best_ll:
            best_ll = ll
            best_lam = lam
    return best_lam


# ── Kumaraswamy input warping helpers ────────────────────────────────

def _kumaraswamy_cdf(x, a, b):
    """Kumaraswamy CDF: F(x) = 1 - (1 - x^a)^b for x in [0,1]."""
    x = np.clip(x, 1e-10, 1 - 1e-10)
    return 1.0 - (1.0 - x ** a) ** b


def _kumaraswamy_cdf_single(x, a, b):
    """Scalar version for efficiency in single-point transforms."""
    x = np.clip(x, 1e-10, 1 - 1e-10)
    return 1.0 - (1.0 - x ** a) ** b


def _kumaraswamy_inverse(y, a, b):
    """Inverse Kumaraswamy CDF: F^{-1}(y) = (1 - (1-y)^{1/b})^{1/a}."""
    y = np.clip(y, 1e-12, 1.0 - 1e-12)
    return (1.0 - (1.0 - y) ** (1.0 / b)) ** (1.0 / a)


def _fit_kumaraswamy_params(X):
    """Estimate Kumaraswamy (a, b) per dimension from data distribution.

    Uses moment-matching: match the mean and variance of the data to the
    Kumaraswamy distribution moments. Falls back to (1, 1) (uniform) if
    the data doesn't warrant warping.

    Parameters
    ----------
    X : ndarray (N, D)
        Training inputs in [0,1]^D.

    Returns
    -------
    params : ndarray (D, 2)
        Kumaraswamy (a, b) per dimension.
    """
    N, D = X.shape
    params = np.ones((D, 2))  # default: (1, 1) = identity

    if N < 5:
        return params

    for d in range(D):
        col = np.clip(X[:, d], 1e-10, 1 - 1e-10)
        m = np.mean(col)
        v = np.var(col)

        # Skip if near-uniform (no warping needed)
        if v < 0.01 or v > 0.15:
            # Data is very concentrated or very spread -- warping may help
            # but moment matching is unreliable, use quantile matching instead
            q25, q50, q75 = np.quantile(col, [0.25, 0.5, 0.75])
            if q75 - q25 < 0.05:
                # Very concentrated data -- don't warp
                continue
            # Simple heuristic: estimate concentration from median
            # If median < 0.5, data is left-skewed -> a > 1
            # If median > 0.5, data is right-skewed -> b > 1
            if q50 < 0.35:
                params[d] = [2.0, 1.0]
            elif q50 > 0.65:
                params[d] = [1.0, 2.0]
            continue

        # Moment matching for moderate variance
        # For Kumaraswamy, E[X] = b*Beta(1+1/a, b)
        # Simple grid search over (a, b) in [0.5, 5]
        best_err = np.inf
        for a_try in [0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0]:
            for b_try in [0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0]:
                # Approximate mean via sample
                u = np.linspace(0.01, 0.99, 50)
                warped = _kumaraswamy_cdf(u, a_try, b_try)
                m_est = np.mean(warped)
                v_est = np.var(warped)
                err = (m_est - m)**2 + (v_est - v)**2
                if err < best_err:
                    best_err = err
                    params[d] = [a_try, b_try]

    return params


# ── Copula (quantile) transform helpers ──────────────────────────────

def _copula_transform(y):
    """Transform y to standard normal via empirical CDF (copula transform).

    Steps: y -> ranks -> uniform(0,1) -> norm.ppf -> standard normal.
    More robust than Yeo-Johnson for arbitrary distributions.
    """
    from scipy.stats import norm as _norm
    n = len(y)
    # Rank-based: ties get average rank
    order = np.argsort(np.argsort(y))
    # Map to (0, 1) with continuity correction
    u = (order + 0.5) / n
    # Inverse normal CDF
    return _norm.ppf(u).astype(np.float64)


def _copula_transform_single(y_val, y_all):
    """Transform a single new y value using the stored training distribution.

    Finds where y_val falls in the empirical CDF of y_all, maps to normal.
    """
    from scipy.stats import norm as _norm
    n = len(y_all)
    # Fraction of training points <= y_val (with continuity correction)
    rank = np.sum(y_all <= y_val)
    u = np.clip((rank + 0.5) / (n + 1), 1e-6, 1 - 1e-6)
    return float(_norm.ppf(u))


# ── Adaptive Y-transform selector ────────────────────────────────────

def _select_y_transform(y):
    """Choose best Y-transform based on data distribution.

    Three modes:
    - 'standardize': near-Gaussian data (e.g., Ackley, sphere)
    - 'copula': moderately non-Gaussian without extreme dynamic range
      (e.g., Styblinski)
    - 'power_standardize': extreme dynamic range where the best values
      are compressed by plain standardize (e.g., Rosenbrock). Power
      transform first compresses the high end, preserving signal at
      the low end. This is what HEBO does.
    """
    if len(y) < 8:
        return "standardize"

    # Check dynamic range: if the range is much larger than the IQR,
    # the distribution has extreme outliers. Power transform is needed
    # to prevent standardize from compressing the informative low end.
    y_range = np.max(y) - np.min(y)
    q25, q75 = np.percentile(y, [25, 75])
    y_iqr = max(q75 - q25, 1e-10)
    if y_range > 10 * y_iqr:
        return "power_standardize"

    # Check normality via skewness/kurtosis
    y_centered = (y - np.mean(y)) / max(np.std(y), 1e-10)
    skew = np.mean(y_centered ** 3)
    kurt = np.mean(y_centered ** 4)
    # Normal: skew=0, kurt=3
    if abs(skew) > 1.0 or kurt > 5.0:
        return "copula"
    return "standardize"


# ── Gears (``preset=``) ───────────────────────────────────────────────
# Named configurations of existing options (pure aliases: a gear changes no
# algorithm, only option values). Shared core: Matern-3/2 GP with 2 restarts
# (the minimize() base), amortized bounded refits, trust region, EI/LCB
# alternation with LCB every second step.
_GEAR_CORE = dict(kernel="matern32", n_restarts=2,
                  refit_strategy="amortized", trust_region=True,
                  acq_strategy="ei_lcb", acq_lcb_freq=2)
GEAR_PRESETS = {
    "quality": dict(_GEAR_CORE, theta_prior="dsp"),
    "balanced": dict(_GEAR_CORE, refit_interval="auto",
                     n_sobol_candidates="auto", screen_cache=True,
                     n_local_starts=3, max_local_iters=10),
}
GEAR_PRESETS["fast"] = dict(GEAR_PRESETS["balanced"],
                            amortized_interval="auto")

# Stock values of the options a gear may set: used for options left unset
# (None) when preset=None, or when the gear does not set them. In the
# Optimizer signature these options default to None (a test keeps the two
# in sync).
_STOCK_DEFAULTS = dict(kernel="matern52", n_restarts=3,
                       refit_strategy="periodic", refit_interval=5,
                       n_sobol_candidates=2048, n_local_starts=5,
                       max_local_iters=20, acq_strategy="ei_ts",
                       acq_lcb_freq=3, trust_region=False, theta_prior="none",
                       screen_cache=False, amortized_interval=1)

DEFAULT_PRESET = "quality"


def _resolve_gear(preset, given):
    """Resolve gear-controlled options: explicit (not None) > gear > stock."""
    gear = GEAR_PRESETS[preset] if preset is not None else {}
    return {k: (v if v is not None else gear.get(k, _STOCK_DEFAULTS[k]))
            for k, v in given.items()}


class Optimizer:
    """Enhanced GP surrogate with quality improvements.

    Parameters
    ----------
    n_dim : int
        Input dimensionality.
    kernel : str
        Kernel type: 'rbf', 'matern32', 'matern52'.
    noise : float
        Initial observation noise variance.
    ard_mode : str
        ARD mode: 'isotropic', 'grouped', 'full'.
    refit_strategy : str
        'full', 'warm', 'periodic', 'none', 'adaptive', or 'amortized'.
        'adaptive' is 'periodic' (rank-1 updates, warm refit at the
        refit_interval ceiling) plus EARLY warm refits whenever the LOO
        diagnostics degrade past adaptive_nlpd_delta / adaptive_cov_delta
        since the last refit. Monitoring costs one O(N^3) diagnostic per
        tell (sub-ms at N~100, ~10 ms at N~500) — FAST at loop sizes.
        'amortized' (used by all gears) spreads the hyperparameter refit
        across suggests: instead of the 'periodic' pattern of cheap rank-1
        updates plus one full multi-iteration warm refit every
        refit_interval tells (a cost spike), it runs a *bounded*,
        loose-tolerance warm refit (amortized_max_iter L-BFGS iterations,
        warm-started from the near-fresh theta) every amortized_interval
        tells, keeping the stored YJ lambda frozen (the lambda grid search
        refreshes only at the refit_interval cadence) while re-estimating
        the standardization mean/std at each bounded refit (O(N), free —
        a stale mean/std was measured to bias the GP against
        needle-objective wells; see _transform_y_frozen).
        Flattens the refit spike when the objective is cheap and BO-loop
        overhead is fit-dominated.
    refit_interval : int or "auto"
        Refit every K updates (for 'periodic'; the fallback ceiling for
        'adaptive'). "auto" (periodic only): geometric-in-N schedule —
        refit roughly every ~12% growth of the training set
        (interval = n_train // 8, clamped to [5, 50]); the hyperparameter
        posterior concentrates as N grows, so late fixed-interval refits
        are mostly wasted O(N^3) work.
    n_restarts : int
        Number of random restarts for full hyperopt.
    n_sobol_candidates : int or "auto"
        Number of candidates for acquisition screening. "auto": D-scaled
        (min(2048, max(256, 64*D))) — the screen only seeds the top-K
        local refinement, so its size should track D, not a flat 2048.
    n_local_starts : int
        Number of top candidates to refine with L-BFGS.
    max_local_iters : int
        Max L-BFGS iterations per local start.
    candidate_sampler : str
        Screening sequence for acquisition candidates: 'sobol' (default),
        'halton', 'uniform', or 'lhs'. The C path's candidate set is
        deterministic and identical on every call within a run; the
        Python fallback path (experimental flags active) re-scrambles
        per step.
    preset : str or None
        Gear: "quality" (default), "balanced", "fast", or None for the stock
        configuration — see :data:`GEAR_PRESETS`. The options a gear may set
        (kernel, n_restarts, refit_strategy, refit_interval,
        n_sobol_candidates, n_local_starts, max_local_iters, acq_strategy,
        acq_lcb_freq, trust_region, theta_prior, screen_cache,
        amortized_interval) default to None and resolve as: explicit value,
        else the gear's value, else the stock value (_STOCK_DEFAULTS); the
        per-option defaults quoted below are the stock values. All three
        gears use amortized (bounded) refits, a trust region and EI/LCB
        alternation (LCB every second step) on a Matérn-3/2 GP; "quality"
        adds a dimension-scaled lengthscale prior, "balanced" trades search
        effort for speed (auto refit cadence, D-scaled screen, 3 short local
        refinements; it also sets screen_cache, which has no effect while
        the trust region is on), "fast" additionally thins the bounded
        refits geometrically in N. (Previously, "fast" meant only
        refit_interval="auto" + n_sobol_candidates="auto"; pass
        preset=None with those two options for the old behavior.)
    optimize_noise : bool
        If True, jointly learn noise variance via L-BFGS.
    y_standardize : bool
        If True, standardize targets to zero-mean, unit-variance before GP fit.
    acq_strategy : str
        Acquisition strategy:
        - 'ei': Expected Improvement only (matches v2)
        - 'lcb': Lower Confidence Bound only
        - 'ei_lcb': Alternate EI and LCB (LCB every acq_lcb_freq-th step)
        - 'ei_lcb_adaptive': Like ei_lcb but kappa decays over iterations
        - 'ts': Thompson Sampling — sample from GP posterior, pick argmin
        - 'ei_ts': Alternate EI and Thompson Sampling (default)
        - 'portfolio': Pick best of EI, LCB, PI per step
    acq_lcb_freq : int
        For 'ei_lcb'/'ei_lcb_adaptive': use LCB every N-th step (default 3).
    acq_lcb_kappa : float
        Initial kappa for LCB. For adaptive, decays from this value.
    power_transform : bool
        If True, apply Yeo-Johnson power transform to targets before GP fit.
    theta_ensemble : bool
        If True, average acquisition over K theta samples from a Laplace
        approximation around the MLE. Cost: K extra predict calls per suggest().
    n_theta_samples : int
        Number of theta samples for ensemble (default 5).
    input_warping : bool
        If True, apply Kumaraswamy CDF warping to inputs per dimension.
    local_penalization : bool
        If True, penalize acquisition near already-evaluated points to
        encourage exploration of unvisited regions. Multiplicative penalty
        based on distance to nearest **training** points.

        Note — this is a *single-point* exploration penalty (repulsion from
        already-evaluated points), NOT the batch local-penalization method
        of González et al. 2016, which repels each batch pick from its
        *siblings* in the same batch. The batch method lives on
        :class:`OptimizerV2` as ``suggest_batch(strategy="lp")``; the name
        overlap is historical.
    two_stage_screen : bool
        EXPERIMENTAL. If True, EI suggest steps
        use the C-level two-stage screen: a posterior-MEAN-only screen of
        the usual n_sobol_candidates (no O(N^2 M) solve), full EI on the
        lowest-mean eighth (>= 64), then the usual L-BFGS refinement.
        Default False. Tested in full optimization runs with these
        settings: the same best values as the standard screen across test
        functions, dimensions and budgets, with about 20 % lower suggest
        time at N ~ 300 (a 2x larger stage-1 screen gave worse results and
        is not used). Incompatible knobs
        (theta_ensemble, input_warping,
        local_penalization) take precedence: with any of them on, suggest
        falls back to the Python path and this flag is ignored.
    penalization_radius : float or None
        Characteristic radius for local penalization. If None, auto-set
        to median nearest-neighbor distance in training data.
    adaptive_candidates : bool
        If True, scale n_sobol_candidates with D: n_cand * max(1, D // 5).
    copula_transform : bool
        If True, apply copula (quantile) transform: empirical CDF -> N(0,1).
        More robust than Yeo-Johnson for arbitrary distributions.
        Mutually exclusive with power_transform and y_standardize
        (copula subsumes both).
    adaptive_y : bool
        If True, automatically select between copula and standardize based
        on the target distribution (skewness/kurtosis). Re-evaluated at
        each refit. Overrides y_standardize, copula_transform, power_transform.
    screen_cache : bool
        EXPERIMENTAL. If True, the C suggest
        paths cache the acquisition screen's cross-kernel
        K(X_train, X_cand) across BO steps (the candidate set is static
        within a run), appending one row per tell instead of rebuilding
        the O(N*M*D) kernel matrix every suggest; the cache invalidates
        itself on refits. Deterministic candidate samplers only
        ('sobol'/'halton'); with other samplers or on the Python
        acquisition path the flag has no effect. Results are
        bit-identical to the uncached path for Matern kernels (incl. the
        default) and ARD RBF; isotropic RBF may differ by ~1 ulp.
        Default False. Composes with two_stage_screen. The "balanced" and
        "fast" gears set it, but it has no effect while trust_region is on
        (the moving box changes the candidate set every step); it only
        speeds up runs with trust_region=False.
    trust_region : bool
        If True, restrict each ``suggest`` to a TuRBO-style local box around
        the incumbent instead of the full domain. The box is anisotropic
        (per-dimension side scaled by the ARD lengthscales) and adapts to the
        ``tell`` history: ``tr_success_tol`` consecutive improving steps
        double it (up to ``tr_length_max``), ``tr_failure_tol`` non-improving
        steps halve it, and below ``tr_length_min`` it soft-restarts around
        the current best. Recovers local exploitation on rugged / higher-d
        objectives (e.g. Styblinski) where a global screen wanders. Stock
        default False (global search); on in all gears. Composes with every
        acquisition strategy; with ``screen_cache`` the moving box defeats
        the cache (correct, no speedup). Only ``lb/ub`` change, so it adds
        no per-step overhead.
    tr_length_init : float
        Initial trust-region side length as a fraction of each dimension's
        search range, before per-dimension lengthscale scaling (default 0.8,
        TuRBO's value). In (0, 2].
    tr_length_min : float
        Trust-region soft-restart threshold: when the length falls below
        this the box resets to ``tr_length_init`` (default 1/128 ≈ 0.0078).
    tr_length_max : float
        Maximum trust-region side length (default 1.6). In (0, 2].
    tr_success_tol : int
        Consecutive improving steps that double the box (default 3).
    tr_failure_tol : int or None
        Consecutive non-improving steps that halve the box. None (default)
        uses TuRBO's dim-scaled rule ``max(4, n_dim)``.
    fit_objective : str
        Hyperparameter fitting objective: 'lml' (default, FAST — the
        benchmarked fast path) or 'loo' (LOO pseudo-likelihood — more
        robust under kernel misspecification; its gradient costs one N x N
        gemm per lengthscale parameter, so it is **SLOW with the default
        ard_mode='full'** and near-LML cost only with
        ard_mode='isotropic'/'grouped'; intended for offline fits).
    select_by : str
        Multi-restart winner criterion: 'nlml' (default, objective value)
        or 'loo' (lowest LOO NLPD — CV-based selection at one extra O(N^3)
        inverse per restart, with analytic-gradient optimization kept).
        FAST; safe inside the BO loop.
    warm_restarts : int
        Restarts for warm refits ('warm'/'periodic' strategies). Default 1
        (pure warm start, unchanged behavior); values > 1 add random escape
        restarts so theta cannot stay trapped in a stale local optimum.
        FAST (~×n on the warm refits only; milliseconds at loop sizes).
    amortized_max_iter : int
        For refit_strategy='amortized': L-BFGS-B iteration cap per bounded
        warm refit (default 15). The cap usually binds (the LML valley is
        flat in the poorly-identified ARD directions, so L-BFGS keeps
        walking), making this the speed/quality dial: 15 matches
        periodic-auto's quality on iteration-hungry objectives (e.g.
        ackley) while still undercutting its cost; 5 is ~2x cheaper on the
        fit path but can under-converge theta at sparse cadences — use
        only for smooth/forgiving objectives. FAST.
    amortized_interval : int or "auto"
        For refit_strategy='amortized': run a bounded warm refit every this
        many tells (default 1 = every tell). Values > 1 interleave cheap
        rank-1 updates between bounded refits. "auto": geometric-in-N
        schedule at twice the density of periodic-auto's (interval =
        n_train // 16, clamped to [1, 25]) — bounded refits are ~9x cheaper
        than full catch-up refits, so the denser cadence keeps theta
        fresher and the latency flat while doing less total fit work.
    theta_prior : str
        Hyperprior on the kernel log-hyperparameters: 'none' (default) or
        'dsp' (dimension-scaled lengthscale prior, mean log(sqrt(D)/4)).
        Turns the fit into MAP estimation; composes with BOTH objectives
        (fit_objective='lml' -> MAP type-II ML, 'loo' -> MAP-regularized
        LOO pseudo-likelihood). FAST — priors add O(n_theta) terms only.
        For a custom Gaussian prior use :meth:`set_theta_prior`.
    dsp_sigma : float
        Prior standard deviation (in log-space) for theta_prior='dsp'
        (default 1.0; smaller = stronger regularization toward the mean).
    adaptive_nlpd_delta : float
        For refit_strategy='adaptive': early refit when loo_nlpd worsens
        by more than this since the last refit (default 0.2).
    adaptive_cov_delta : float
        For refit_strategy='adaptive': early refit when loo_coverage95
        drops by more than this since the last refit (default 0.15).
    seed : int or None
        Seed salt for stochastic sampling (the Thompson-sampling acquisition
        and ``suggest_batch(strategy="ts_rff")``). Per-call seeds derive from
        this salt plus a hash of the observed targets: a run reproduces
        exactly in a fresh process, while repetitions with different initial
        data decorrelate.
    """

    def __init__(self, n_dim, kernel=None, noise=1e-4,
                 ard_mode="full", refit_strategy=None,
                 refit_interval=None, n_restarts=None,
                 n_sobol_candidates=None, n_local_starts=None,
                 max_local_iters=None,
                 candidate_sampler="sobol",
                 preset="quality",
                 optimize_noise=True,
                 y_standardize=True,
                 acq_strategy=None,
                 acq_lcb_freq=None,
                 acq_lcb_kappa=2.0,
                 power_transform=True,
                 theta_ensemble=False,
                 n_theta_samples=5,
                 input_warping=False,
                 local_penalization=False,
                 penalization_radius=None,
                 adaptive_candidates=False,
                 copula_transform=False,
                 adaptive_y=False,
                 two_stage_screen=False,
                 screen_cache=None,
                 trust_region=None,
                 tr_length_init=0.8,
                 tr_length_min=1.0 / 128,
                 tr_length_max=1.6,
                 tr_success_tol=3,
                 tr_failure_tol=None,
                 fit_objective="lml",
                 select_by="nlml",
                 warm_restarts=1,
                 amortized_max_iter=15,
                 amortized_interval=None,
                 theta_prior=None,
                 dsp_sigma=1.0,
                 adaptive_nlpd_delta=0.2,
                 adaptive_cov_delta=0.15,
                 seed=None):
        # Gears (presets): the options in _STOCK_DEFAULTS default to None
        # ("not set") and resolve as explicit value > gear value > stock
        # value. A gear is a pure alias of existing options; preset=None
        # selects the stock configuration.
        if preset is not None and preset not in GEAR_PRESETS:
            raise ValueError(
                "preset must be None or one of "
                f"{sorted(GEAR_PRESETS)}, got {preset!r}")
        r = _resolve_gear(preset, dict(
            kernel=kernel, n_restarts=n_restarts,
            refit_strategy=refit_strategy, refit_interval=refit_interval,
            n_sobol_candidates=n_sobol_candidates,
            n_local_starts=n_local_starts, max_local_iters=max_local_iters,
            acq_strategy=acq_strategy, acq_lcb_freq=acq_lcb_freq,
            trust_region=trust_region, theta_prior=theta_prior,
            screen_cache=screen_cache,
            amortized_interval=amortized_interval))
        kernel = r["kernel"]
        n_restarts = r["n_restarts"]
        refit_strategy = r["refit_strategy"]
        refit_interval = r["refit_interval"]
        n_sobol_candidates = r["n_sobol_candidates"]
        n_local_starts = r["n_local_starts"]
        max_local_iters = r["max_local_iters"]
        acq_strategy = r["acq_strategy"]
        acq_lcb_freq = r["acq_lcb_freq"]
        trust_region = r["trust_region"]
        theta_prior = r["theta_prior"]
        screen_cache = r["screen_cache"]
        amortized_interval = r["amortized_interval"]
        self._gp = GP(n_dim, kernel=kernel, noise=noise,
                          ard_mode=ard_mode,
                          learn_noise=optimize_noise)
        # EXPERIMENTAL screen K* cache (see constructor docstring): the
        # flag lives on the GP; the C suggest paths consult it directly.
        self._screen_cache = bool(screen_cache)
        if self._screen_cache and _HAS_C_EXT:
            self._gp.set_screen_cache(True)
        if fit_objective != "lml":
            self._gp.set_fit_objective(fit_objective)
        if select_by != "nlml":
            self._gp.set_restart_selection(select_by)
        if theta_prior == "dsp":
            self._gp.set_dsp_prior(dsp_sigma)
        elif theta_prior != "none":
            raise ValueError(
                f"theta_prior must be 'none' or 'dsp', got {theta_prior!r}")
        self._n_dim = n_dim
        self._kernel = kernel
        self._n_restarts = n_restarts
        self._warm_restarts = warm_restarts
        # Seed salt for stochastic acquisition/batch sampling; per-call seeds
        # are derived from this plus a hash of the observed targets (see
        # optimizer_v2.derive_seed), so runs reproduce while independent
        # repetitions with different initial data decorrelate.
        self._seed = seed
        _valid_refit = ("full", "warm", "none", "periodic", "adaptive",
                        "amortized")
        if refit_strategy not in _valid_refit:
            raise ValueError(
                f"refit_strategy must be one of {_valid_refit}, "
                f"got {refit_strategy!r}")
        self._strategy = refit_strategy
        # Amortized refit knobs (refit_strategy='amortized'): bounded L-BFGS
        # iterations per warm refit, and how often to run one (1 = every
        # tell). See tell_one for the policy.
        if not (isinstance(amortized_max_iter, int) and amortized_max_iter >= 1):
            raise ValueError(
                f"amortized_max_iter must be a positive int, "
                f"got {amortized_max_iter!r}")
        self._amortized_max_iter = amortized_max_iter
        if not (amortized_interval == "auto"
                or (isinstance(amortized_interval, int)
                    and amortized_interval >= 1)):
            raise ValueError(
                f"amortized_interval must be a positive int or 'auto', "
                f"got {amortized_interval!r}")
        self._amortized_interval = amortized_interval
        # Tells since the last bounded refit (drives _amort_eff_interval).
        self._amort_since_bounded = 0
        # refit_interval: int, or "auto" for a geometric-in-N schedule
        # (the theta posterior concentrates as N grows, so refit roughly
        # every ~12% growth of the training set; see _periodic_interval).
        if not (refit_interval == "auto"
                or (isinstance(refit_interval, int) and refit_interval >= 1)):
            raise ValueError(
                f"refit_interval must be a positive int or 'auto', "
                f"got {refit_interval!r}")
        self._refit_interval = refit_interval
        self._updates = 0
        self._last_refit_updates = 0   # for the "auto" periodic schedule
        self._X = None
        self._y = None

        # Adaptive refit state: updates since the last refit, and the LOO
        # diagnostics baseline measured after it.
        self._adapt_nlpd_delta = adaptive_nlpd_delta
        self._adapt_cov_delta = adaptive_cov_delta
        self._since_refit = 0
        self._adapt_ref = None

        # C-level acquisition optimization parameters
        # n_sobol_candidates: int, or "auto" for a D-scaled screen size
        # (the flat default is oversized at low D; see _n_sobol_candidates).
        if not (n_sobol_candidates == "auto"
                or (isinstance(n_sobol_candidates, int)
                    and n_sobol_candidates >= 1)):
            raise ValueError(
                f"n_sobol_candidates must be a positive int or 'auto', "
                f"got {n_sobol_candidates!r}")
        self._n_sobol_candidates_base = n_sobol_candidates
        self._n_local_starts = n_local_starts
        self._max_local_iters = max_local_iters
        self._adaptive_candidates = adaptive_candidates
        if candidate_sampler not in GP.ACQ_SAMPLERS:
            raise ValueError(
                f"candidate_sampler must be one of "
                f"{sorted(GP.ACQ_SAMPLERS)}, got {candidate_sampler!r}")
        self._candidate_sampler = candidate_sampler

        # Noise optimization
        self._optimize_noise = optimize_noise

        # Quality enhancement flags
        self._y_standardize = y_standardize
        self._y_mean = 0.0
        self._y_std = 1.0

        self._acq_strategy = acq_strategy
        self._acq_lcb_freq = acq_lcb_freq
        self._acq_lcb_kappa = acq_lcb_kappa
        self._acq_step = 0
        self._total_budget_est = 100  # rough estimate, updated from data

        self._power_transform = power_transform
        self._yj_lambda = 1.0

        # Theta ensemble (Laplace approximation)
        self._theta_ensemble = theta_ensemble
        self._n_theta_samples = n_theta_samples
        self._theta_samples = None  # populated after fit
        self._theta_mle = None

        # Input warping
        self._input_warping = input_warping
        self._warp_params = np.ones((n_dim, 2))  # (a, b) per dim, default = identity

        # Local penalization
        self._local_penalization = local_penalization
        self._penalization_radius = penalization_radius

        # EXPERIMENTAL: two-stage EI screen.
        # Off by default; when on, EI suggest steps route through the
        # C-level mean-screen -> EI-top-K -> refine driver with stage-1
        # size 1x the normal screen and stage-2 size screen/8 (>= 64).
        self._two_stage_screen = bool(two_stage_screen)
        if self._two_stage_screen:
            _blockers = [n for n, v in (("theta_ensemble", theta_ensemble),
                                        ("input_warping", input_warping),
                                        ("local_penalization",
                                         local_penalization)) if v]
            if _blockers or not _HAS_C_EXT:
                import warnings
                why = (", ".join(_blockers) if _blockers
                       else "the C extension is unavailable")
                warnings.warn(
                    f"two_stage_screen=True has no effect because {why} "
                    "forces the Python acquisition path; suggest() will "
                    "use the standard screen.", UserWarning, stacklevel=2)

        # Trust region (TuRBO-style local search; opt-in, default off). When
        # on, suggest() restricts the acquisition search to an anisotropic box
        # around the incumbent (side scaled per-dim by the ARD lengthscales),
        # and the box grows/shrinks from the tell() success/failure history.
        # See _trust_region_box / _tr_update and the constructor docstring.
        self._trust_region = bool(trust_region)
        if not (isinstance(tr_success_tol, int) and tr_success_tol >= 1):
            raise ValueError(
                f"tr_success_tol must be a positive int, got {tr_success_tol!r}")
        if tr_failure_tol is not None and not (
                isinstance(tr_failure_tol, int) and tr_failure_tol >= 1):
            raise ValueError(
                "tr_failure_tol must be None or a positive int, "
                f"got {tr_failure_tol!r}")
        for _nm, _v in (("tr_length_init", tr_length_init),
                        ("tr_length_min", tr_length_min),
                        ("tr_length_max", tr_length_max)):
            if not (np.isfinite(_v) and 0.0 < _v <= 2.0):
                raise ValueError(f"{_nm} must be in (0, 2], got {_v!r}")
        self._tr_length_init = float(tr_length_init)
        self._tr_length_min = float(tr_length_min)
        self._tr_length_max = float(tr_length_max)
        self._tr_success_tol = int(tr_success_tol)
        # Default failure tolerance follows TuRBO's dim-scaled rule (shrink
        # after ~D consecutive non-improving steps), floored so low-D runs
        # don't collapse the box too eagerly.
        self._tr_failure_tol = (int(tr_failure_tol) if tr_failure_tol is not None
                                else max(4, n_dim))
        self._tr_reset()

        # Copula transform (overrides power_transform and y_standardize)
        self._copula_transform = copula_transform
        if copula_transform:
            self._power_transform = False
            self._y_standardize = False

        # Adaptive Y-transform (overrides all manual Y-transform settings)
        self._adaptive_y = adaptive_y
        self._adaptive_y_mode = "standardize"  # current auto-selected mode

        # Tighten bounds to [-3, 3] (GPFastR-style)
        n_theta = self._gp.n_theta
        lo = np.full(n_theta, -3.0)
        hi = np.full(n_theta, 3.0)
        self._gp.set_theta_bounds(lo, hi)

    @property
    def _n_sobol_candidates(self):
        """Effective candidate count, scaled with D if adaptive/auto."""
        base = self._n_sobol_candidates_base
        if base == "auto":
            # D-scaled screen: the screen only seeds the top-K local
            # refinement, so coverage should track D, not a flat 2048.
            return min(2048, max(256, 64 * self._n_dim))
        if self._adaptive_candidates:
            return base * max(1, self._n_dim // 5)
        return base

    def _periodic_interval(self):
        """Effective refit interval for refit_strategy='periodic'.

        Fixed int: legacy behavior. "auto": geometric-in-N — refit roughly
        every ~12% growth of the training set (interval = n_train // 8,
        clamped to [5, 50], so small-N behavior matches the default fixed
        interval and the schedule only *relaxes* as N grows); the
        hyperparameter posterior concentrates as N grows, so late
        fixed-interval refits are mostly wasted O(N^3) work.
        """
        if self._refit_interval == "auto":
            n = 0 if self._y is None else len(self._y)
            return max(5, min(50, n // 8))
        return self._refit_interval

    def _periodic_should_refit(self, prev_updates):
        """Refit decision for the 'periodic' strategy, covering a batch of
        updates from prev_updates to self._updates.

        Fixed interval keeps the legacy modulo semantics exactly; "auto"
        counts updates since the last refit against the current
        _periodic_interval().
        """
        if self._refit_interval == "auto":
            return (self._updates - self._last_refit_updates
                    >= self._periodic_interval())
        interval = self._refit_interval
        return (self._updates // interval) > (prev_updates // interval)

    def _amort_eff_interval(self):
        """Effective bounded-refit interval for refit_strategy='amortized'.

        Fixed int: as given. "auto": a geometric-in-N schedule at TWICE the
        density of periodic-auto's (interval = n//16, clamped to [1, 25],
        vs n//8 in [5, 50]) — a bounded refit costs ~9 O(N^3) operations
        (a handful of L-BFGS fevals + one rebuild) where a periodic-auto
        catch-up refit costs ~80, so amortized can afford a denser cadence
        (fresher theta, flat latency) while doing strictly less total fit
        work. A cadence driven by how far theta moves was tried and does
        not help: with D-ish log-space hyperparameters the LML valley is
        flat and theta moves O(0.5) per tell forever, so "stillness" never
        happens.
        """
        if self._amortized_interval == "auto":
            n = 0 if self._y is None else len(self._y)
            return max(1, min(25, n // 16))
        return self._amortized_interval

    # ── Input warping ───────────────────────────────────────────

    def _warp_X(self, X):
        """Apply Kumaraswamy CDF warping to input X."""
        if not self._input_warping:
            return X
        X_w = np.empty_like(X)
        for d in range(X.shape[1]):
            a, b = self._warp_params[d]
            if a == 1.0 and b == 1.0:
                X_w[:, d] = X[:, d]
            else:
                X_w[:, d] = _kumaraswamy_cdf(X[:, d], a, b)
        return X_w

    def _warp_x_single(self, x):
        """Warp a single input point."""
        if not self._input_warping:
            return x
        x_w = np.empty_like(x)
        for d in range(len(x)):
            a, b = self._warp_params[d]
            if a == 1.0 and b == 1.0:
                x_w[d] = x[d]
            else:
                x_w[d] = _kumaraswamy_cdf_single(x[d], a, b)
        return x_w

    def _update_warp_params(self):
        """Re-estimate warping params from current training data."""
        if self._input_warping and self._X is not None and len(self._X) >= 5:
            self._warp_params = _fit_kumaraswamy_params(self._X)

    # ── Y transforms ────────────────────────────────────────────

    def _transform_y(self, y):
        """Apply enabled transforms: adaptive, copula, or (power then standardize)."""
        # Adaptive mode: select transform based on data distribution
        if self._adaptive_y:
            self._adaptive_y_mode = _select_y_transform(y)
            if self._adaptive_y_mode == "copula" and len(y) >= 3:
                return _copula_transform(y)
            elif self._adaptive_y_mode == "power_standardize":
                # Power transform first (compresses dynamic range),
                # then standardize. This is the HEBO approach.
                self._yj_lambda = _optimal_yeo_johnson_lambda(y)
                y_t = _yeo_johnson_transform(y, self._yj_lambda)
                self._y_mean = np.mean(y_t)
                self._y_std = max(np.std(y_t), 1e-8)
                return (y_t - self._y_mean) / self._y_std
            else:
                self._y_mean = np.mean(y)
                self._y_std = max(np.std(y), 1e-8)
                return (y - self._y_mean) / self._y_std

        if self._copula_transform:
            if len(y) < 3:
                m = np.mean(y)
                s = max(np.std(y), 1e-8)
                return (y - m) / s
            return _copula_transform(y)
        y_t = y.copy()
        if self._power_transform:
            self._yj_lambda = _optimal_yeo_johnson_lambda(y_t)
            y_t = _yeo_johnson_transform(y_t, self._yj_lambda)
        if self._y_standardize:
            self._y_mean = np.mean(y_t)
            self._y_std = max(np.std(y_t), 1e-8)
            y_t = (y_t - self._y_mean) / self._y_std
        return y_t

    def _transform_y_single(self, y_val):
        """Transform a single y value using stored parameters."""
        if self._adaptive_y:
            if self._adaptive_y_mode == "copula" and self._y is not None and len(self._y) >= 3:
                return _copula_transform_single(y_val, self._y)
            elif self._adaptive_y_mode == "power_standardize":
                y_t = float(_yeo_johnson_transform(np.array([y_val]), self._yj_lambda)[0])
                return (y_t - self._y_mean) / self._y_std
            else:
                return (y_val - self._y_mean) / self._y_std

        if self._copula_transform:
            if self._y is not None and len(self._y) >= 3:
                return _copula_transform_single(y_val, self._y)
            return y_val
        y_t = y_val
        if self._power_transform:
            y_t = float(_yeo_johnson_transform(np.array([y_t]), self._yj_lambda)[0])
        if self._y_standardize:
            y_t = (y_t - self._y_mean) / self._y_std
        return y_t

    def _transform_y_frozen(self, y):
        """Apply the STORED YJ lambda, REFRESHING mean/std, to a full vector.

        Used by the amortized refit strategy between lambda refreshes: the
        Yeo-Johnson lambda stays frozen — crucially skipping the lambda
        grid search (41 full-vector fractional powers) that _transform_y
        re-runs, otherwise the dominant Python overhead of a refit — but the
        standardization mean/std ARE re-estimated from the current
        (lambda-transformed) vector, two O(N) passes on data this method
        computes anyway. Keeping mean/std frozen as well was found to cause
        losses on needle objectives with amortized_interval="auto": with
        an improving minimum the targets drift ever further below the
        stale mean, the GP's zero-mean prior sees an off-center target
        distribution, and on needle objectives (ackley-type) that bias
        swamps the acquisition signal of the narrow well (refreshing
        mean/std closes ackley-8/-16
        entirely at zero cost, neutral elsewhere with either cadence; finer
        lambda tracking is neutral-to-harmful). The refreshed mean/std are
        stored, so subsequent _transform_y_single rank-1 updates stay
        consistent with the training targets set here. Rank-based
        transforms (copula / adaptive) cannot be frozen consistently ->
        full _transform_y.
        """
        if self._adaptive_y or self._copula_transform:
            return self._transform_y(y)
        y_t = y.copy()
        if self._power_transform:
            y_t = _yeo_johnson_transform(y_t, self._yj_lambda)
        if self._y_standardize:
            self._y_mean = np.mean(y_t)
            self._y_std = max(np.std(y_t), 1e-8)
            y_t = (y_t - self._y_mean) / self._y_std
        return y_t

    def _inverse_transform_y(self, y_t):
        """Inverse transform for predictions."""
        y = y_t
        if self._y_standardize:
            y = y * self._y_std + self._y_mean
        if self._power_transform:
            y = _yeo_johnson_inverse(np.atleast_1d(y), self._yj_lambda)
            if np.isscalar(y_t):
                y = float(y[0])
        return y

    # ── Theta ensemble (Laplace approximation) ──────────────────

    def _compute_theta_samples(self):
        """Sample thetas from Laplace approximation around MLE.

        Computes the Hessian of NLL at the MLE via finite differences
        on the gradient, then draws samples from N(theta_mle, H^{-1}).
        """
        theta_mle = self._gp.get_theta()
        self._theta_mle = theta_mle.copy()
        n_th = len(theta_mle)

        # Compute Hessian via finite differences on the gradient
        eps = 1e-4
        H = np.zeros((n_th, n_th))
        _, grad0 = self._gp.neg_lml_grad(theta_mle)

        for i in range(n_th):
            theta_p = theta_mle.copy()
            theta_p[i] += eps
            _, grad_p = self._gp.neg_lml_grad(theta_p)
            H[i, :] = (grad_p - grad0) / eps

        # neg_lml_grad evaluates by writing theta into the model, so after
        # the probe loop the GP sits at the last perturbed theta; restore
        # the MLE state before anything predicts from this model.
        self._gp.set_theta(theta_mle)
        self._gp.recompute()

        # Symmetrize
        H = 0.5 * (H + H.T)

        # Add jitter for numerical stability
        H += np.eye(n_th) * 1e-6

        # Covariance = H^{-1} (inverse Hessian of NLL)
        try:
            L_H = np.linalg.cholesky(H)
            # Solve for covariance: cov = H^{-1}
            L_inv = np.linalg.solve(L_H, np.eye(n_th))
            cov = L_inv.T @ L_inv
        except np.linalg.LinAlgError:
            # Hessian not PD, fall back to diagonal with gradient-based variance
            diag = np.abs(np.diag(H))
            diag = np.maximum(diag, 1e-6)
            cov = np.diag(1.0 / diag)

        # Clip covariance eigenvalues to prevent extreme samples
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.clip(eigvals, 1e-8, 1.0)  # max std = 1.0 in log-space
        cov = eigvecs @ np.diag(eigvals) @ eigvecs.T

        # Draw samples
        rng = np.random.default_rng(self._acq_step + 1000)
        samples = rng.multivariate_normal(theta_mle, cov, size=self._n_theta_samples)

        # Clip to bounds [-3, 3]
        samples = np.clip(samples, -3.0, 3.0)

        self._theta_samples = samples

    def _ensemble_acquisition_ei(self, X_cand, f_best_t):
        """Average EI across theta samples. Restores MLE theta when done."""
        if self._theta_samples is None or len(self._theta_samples) == 0:
            return self._gp.acquisition_ei(X_cand, f_best_t)

        ei_sum = np.zeros(len(X_cand))
        theta_orig = self._theta_mle.copy()

        for theta_s in self._theta_samples:
            self._gp.set_theta(theta_s)
            self._gp.recompute()
            ei_s = self._gp.acquisition_ei(X_cand, f_best_t)
            ei_sum += ei_s

        # Restore MLE theta
        self._gp.set_theta(theta_orig)
        self._gp.recompute()

        return ei_sum / len(self._theta_samples)

    def _ensemble_acquisition_lcb(self, X_cand, kappa):
        """Average LCB across theta samples. Restores MLE theta when done."""
        if self._theta_samples is None or len(self._theta_samples) == 0:
            return self._gp.acquisition_lcb(X_cand, kappa)

        lcb_sum = np.zeros(len(X_cand))
        theta_orig = self._theta_mle.copy()

        for theta_s in self._theta_samples:
            self._gp.set_theta(theta_s)
            self._gp.recompute()
            lcb_s = self._gp.acquisition_lcb(X_cand, kappa)
            lcb_sum += lcb_s

        # Restore MLE theta
        self._gp.set_theta(theta_orig)
        self._gp.recompute()

        return lcb_sum / len(self._theta_samples)

    # ── Data management ──────────────────────────────────────────

    def tell(self, X, y):
        """Set full training data and fit."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        self._X = X.copy()
        self._y = y.copy()

        # Update input warping params
        self._update_warp_params()
        X_fit = self._warp_X(X)

        y_fit = self._transform_y(y)
        self._gp.fit(X_fit, y_fit, n_restarts=self._n_restarts)
        self._updates = 0
        self._acq_step = 0
        self._since_refit = 0
        self._last_refit_updates = 0
        self._adapt_ref = None
        self._amort_since_bounded = 0
        self._tr_reset()   # full (re)fit restarts the trust region

        # Compute theta ensemble after fit
        if self._theta_ensemble:
            self._compute_theta_samples()

    def _adaptive_should_refit(self):
        """Adaptive strategy: refit at the periodic ceiling, or early when
        the LOO diagnostics degraded past the thresholds since the last
        refit. Costs one O(N^3) diagnostic per call. The ceiling follows
        _periodic_interval(), so refit_interval="auto" composes."""
        if self._since_refit >= self._periodic_interval():
            return True
        d = self._gp.diagnostics()
        if d["n_theta"] == 0:
            return False
        if self._adapt_ref is None:
            self._adapt_ref = (d["loo_nlpd"], d["loo_coverage95"])
            return False
        ref_nlpd, ref_cov = self._adapt_ref
        return (d["loo_nlpd"] - ref_nlpd > self._adapt_nlpd_delta
                or ref_cov - d["loo_coverage95"] > self._adapt_cov_delta)

    def tell_one(self, x_new, y_new):
        """Add one observation with auto refit management."""
        x_new = np.asarray(x_new, dtype=np.float64).ravel()
        y_new = float(y_new)

        if self._X is None:
            self._X = x_new.reshape(1, -1)
            self._y = np.array([y_new])
            self._update_warp_params()
            X_fit = self._warp_X(self._X)
            y_fit = self._transform_y(self._y)
            self._gp.fit(X_fit, y_fit, n_restarts=self._n_restarts)
            if self._theta_ensemble:
                self._compute_theta_samples()
            return

        best_before = float(np.min(self._y))   # incumbent before this tell
        self._X = np.vstack([self._X, x_new])
        self._y = np.append(self._y, y_new)
        self._updates += 1
        self._tr_note_observation(best_before, y_new)

        # Warp the new point with current params
        x_warped = self._warp_x_single(x_new)

        if self._strategy == "full":
            self._update_warp_params()
            X_fit = self._warp_X(self._X)
            y_fit = self._transform_y(self._y)
            self._gp.fit(X_fit, y_fit, n_restarts=self._n_restarts)
            if self._theta_ensemble:
                self._compute_theta_samples()
        elif self._strategy == "warm":
            self._update_warp_params()
            X_fit = self._warp_X(self._X)
            y_fit = self._transform_y(self._y)
            self._gp.fit_warm(X_fit, y_fit, n_restarts=self._warm_restarts)
            if self._theta_ensemble:
                self._compute_theta_samples()
        elif self._strategy == "periodic":
            if self._periodic_should_refit(self._updates - 1):
                self._update_warp_params()
                X_fit = self._warp_X(self._X)
                y_fit = self._transform_y(self._y)
                self._gp.fit_warm(X_fit, y_fit,
                                  n_restarts=self._warm_restarts)
                self._last_refit_updates = self._updates
                if self._theta_ensemble:
                    self._compute_theta_samples()
            else:
                y_t = self._transform_y_single(y_new)
                self._gp.update(x_warped, y_t)
        elif self._strategy == "adaptive":
            y_t = self._transform_y_single(y_new)
            self._gp.update(x_warped, y_t)
            self._since_refit += 1
            if self._adaptive_should_refit():
                self._update_warp_params()
                X_fit = self._warp_X(self._X)
                y_fit = self._transform_y(self._y)
                self._gp.fit_warm(X_fit, y_fit,
                                  n_restarts=self._warm_restarts)
                if self._theta_ensemble:
                    self._compute_theta_samples()
                self._since_refit = 0
                self._adapt_ref = None
        elif self._strategy == "amortized":
            # Amortized/bounded refit: spread the hyperparameter refit
            # across suggests to flatten the every-refit_interval spike.
            # Theta is tracked with a BOUNDED, loose-tolerance warm refit
            # (amortized_max_iter L-BFGS iters, factr=1e7/pgtol=1e-4 —
            # warm-started from the near-fresh theta, which a few iters
            # suffice to track) every _amort_eff_interval() tells; cheap
            # rank-1 updates in between. The YJ lambda is REFRESHED only
            # at the periodic refit_interval cadence (running the grid
            # search at every refit would be the dominant Python overhead);
            # between refreshes _transform_y_frozen applies the stored
            # lambda but RE-ESTIMATES mean/std (O(N), free) — a stale
            # mean/std biases the GP against needle wells.
            refresh = self._periodic_should_refit(self._updates - 1)
            self._amort_since_bounded += 1
            if refresh or self._amort_since_bounded >= self._amort_eff_interval():
                if refresh:
                    self._update_warp_params()
                    y_fit = self._transform_y(self._y)
                    self._last_refit_updates = self._updates
                else:
                    y_fit = self._transform_y_frozen(self._y)
                X_fit = self._warp_X(self._X)
                self._gp.fit_warm(X_fit, y_fit,
                                  n_restarts=self._warm_restarts,
                                  max_iter=self._amortized_max_iter,
                                  factr=1e7, pgtol=1e-4)
                self._amort_since_bounded = 0
                if self._theta_ensemble:
                    self._compute_theta_samples()
            else:
                y_t = self._transform_y_single(y_new)
                self._gp.update(x_warped, y_t)
        else:  # none
            y_t = self._transform_y_single(y_new)
            self._gp.update(x_warped, y_t)

    def tell_batch(self, X_new, y_new):
        """Add a batch of observations with ONE refit decision for the batch.

        Batch counterpart of :meth:`tell_one`: warping parameters and the
        target transform are updated once (at refits), all points enter via
        rank-1 Cholesky updates in C otherwise, and at most one (warm) refit
        runs per batch. Mirrors :meth:`tell_one`'s per-strategy semantics
        with the update counter advanced by the batch size.
        """
        X_new = np.atleast_2d(np.asarray(X_new, dtype=np.float64))
        y_new = np.asarray(y_new, dtype=np.float64).ravel()
        q = len(y_new)
        if q == 0:
            return
        if self._X is None:
            self.tell(X_new, y_new)
            return

        best_before = float(np.min(self._y))   # incumbent before this batch
        self._X = np.vstack([self._X, X_new])
        self._y = np.append(self._y, y_new)
        prev = self._updates
        self._updates += q
        # One trust-region update per batch, keyed on the batch's best point.
        self._tr_note_observation(best_before, float(np.min(y_new)))

        def _refit_full():
            self._update_warp_params()
            X_fit = self._warp_X(self._X)
            y_fit = self._transform_y(self._y)
            self._gp.fit(X_fit, y_fit, n_restarts=self._n_restarts)
            if self._theta_ensemble:
                self._compute_theta_samples()

        def _refit_warm():
            self._update_warp_params()
            X_fit = self._warp_X(self._X)
            y_fit = self._transform_y(self._y)
            self._gp.fit_warm(X_fit, y_fit, n_restarts=self._warm_restarts)
            if self._theta_ensemble:
                self._compute_theta_samples()

        def _refit_warm_bounded(refresh):
            # refresh=True re-fits the target transform (YJ lambda etc.);
            # False applies the stored transform frozen (see tell_one).
            if refresh:
                self._update_warp_params()
                y_fit = self._transform_y(self._y)
            else:
                y_fit = self._transform_y_frozen(self._y)
            X_fit = self._warp_X(self._X)
            self._gp.fit_warm(X_fit, y_fit, n_restarts=self._warm_restarts,
                              max_iter=self._amortized_max_iter,
                              factr=1e7, pgtol=1e-4)
            self._amort_since_bounded = 0
            if self._theta_ensemble:
                self._compute_theta_samples()

        def _incremental():
            X_w = self._warp_X(X_new)
            y_t = np.array([self._transform_y_single(v) for v in y_new])
            self._gp.update_batch(X_w, y_t)

        if self._strategy == "full":
            _refit_full()
        elif self._strategy == "warm":
            _refit_warm()
        elif self._strategy == "periodic":
            if self._periodic_should_refit(prev):
                _refit_warm()
                self._last_refit_updates = self._updates
            else:
                _incremental()
        elif self._strategy == "adaptive":
            _incremental()
            self._since_refit += q
            if self._adaptive_should_refit():
                _refit_warm()
                self._since_refit = 0
                self._adapt_ref = None
        elif self._strategy == "amortized":
            # One bounded warm refit per batch (the batch is one "step");
            # the transform refreshes at the periodic cadence.
            refresh = self._periodic_should_refit(prev)
            _refit_warm_bounded(refresh)
            if refresh:
                self._last_refit_updates = self._updates
        else:  # none
            _incremental()

    def refit(self, n_restarts=None):
        """Force a full refit."""
        if self._X is not None:
            nr = n_restarts if n_restarts is not None else self._n_restarts
            self._update_warp_params()
            X_fit = self._warp_X(self._X)
            y_fit = self._transform_y(self._y)
            self._gp.fit(X_fit, y_fit, n_restarts=nr)
            self._updates = 0
            self._since_refit = 0
            self._last_refit_updates = 0
            self._adapt_ref = None
            self._amort_since_bounded = 0
            if self._theta_ensemble:
                self._compute_theta_samples()

    # ── Hyperpriors (MAP fitting) ────────────────────────────────

    def set_dsp_prior(self, sigma=1.0):
        """Enable the dimension-scaled lengthscale prior (MAP fitting).

        Equivalent to ``theta_prior='dsp'`` in the constructor; takes effect
        at the next (re)fit. Composes with both fitting objectives.
        """
        self._gp.set_dsp_prior(sigma)

    def set_theta_prior(self, mean, var):
        """Enable a custom Gaussian prior on the kernel log-hyperparameters.

        ``mean``/``var`` have length ``n_theta`` (the noise entry, when
        ``optimize_noise=True``, keeps its built-in LogNormal prior and
        ignores these). Takes effect at the next (re)fit.
        """
        self._gp.set_prior(mean, var)

    def clear_prior(self):
        """Remove any kernel hyperprior (back to pure ML / LOO fitting)."""
        self._gp.clear_prior()

    # ── Prediction ───────────────────────────────────────────────

    def predict(self, X_test):
        """Predict with inverse transform applied to mean."""
        X_test_w = self._warp_X(X_test)
        mu, std = self._gp.predict(X_test_w)
        if self._y_standardize:
            mu = mu * self._y_std + self._y_mean
            std = std * self._y_std
        if self._power_transform:
            mu = _yeo_johnson_inverse(mu, self._yj_lambda)
        return mu, std

    def predict_mean(self, X_test):
        X_test_w = self._warp_X(X_test)
        mu = self._gp.predict_mean(X_test_w)
        if self._y_standardize:
            mu = mu * self._y_std + self._y_mean
        if self._power_transform:
            mu = _yeo_johnson_inverse(mu, self._yj_lambda)
        return mu

    # ── Acquisition ──────────────────────────────────────────────

    def _current_acq(self):
        """Determine which acquisition to use this step."""
        if self._acq_strategy == "ei":
            return "ei"
        elif self._acq_strategy == "lcb":
            return "lcb"
        elif self._acq_strategy == "ts":
            return "ts"
        elif self._acq_strategy == "ei_ts":
            # Thompson Sampling every acq_lcb_freq-th step
            if self._acq_step % self._acq_lcb_freq == (self._acq_lcb_freq - 1):
                return "ts"
            return "ei"
        elif self._acq_strategy == "ei_lcb":
            if self._acq_step % self._acq_lcb_freq == (self._acq_lcb_freq - 1):
                return "lcb"
            return "ei"
        elif self._acq_strategy == "ei_lcb_adaptive":
            if self._acq_step % self._acq_lcb_freq == (self._acq_lcb_freq - 1):
                return "lcb_adaptive"
            return "ei"
        elif self._acq_strategy == "portfolio":
            return "portfolio"
        return "ei"

    def _adaptive_kappa(self):
        """GP-UCB style adaptive kappa: starts explorative, decays."""
        t = max(self._acq_step, 1)
        # GP-UCB: kappa = sqrt(2 * log(t^2 * pi^2 / 6))
        # Clamped to [0.5, acq_lcb_kappa] for stability
        kappa_ucb = np.sqrt(2.0 * np.log(t * t * np.pi * np.pi / 6.0 + 1.0))
        # Scale so initial kappa matches user setting, then decays
        # At t=1: kappa_ucb ~ 1.9. We scale relative to user's kappa.
        scale = self._acq_lcb_kappa / 2.0
        kappa = max(0.5, scale * kappa_ucb)
        # Decay: reduce exploration over time
        n_data = len(self._y) if self._y is not None else 10
        decay = max(0.3, 1.0 - 0.5 * (n_data / self._total_budget_est))
        return kappa * decay

    def _compute_training_repulsion(self, X_cand):
        """Multiplicative penalty: 0 near training points, 1 far away.

        penalty(x) = prod_i (1 - exp(-||x - x_i||^2 / (2*r^2)))
        for the K nearest training points. Using all points would be O(N*M).
        We use the nearest-neighbor approximation for speed.

        This repels the acquisition from already-EVALUATED points (the
        ``local_penalization`` option). It is distinct from batch
        local penalization (González et al.), which repels each batch pick
        from its siblings; see the class docstring's ``local_penalization``
        note and ``OptimizerV2.suggest_batch(strategy="lp")``.
        """
        if self._X is None or len(self._X) == 0:
            return np.ones(len(X_cand))

        X_train = self._X
        r = self._penalization_radius
        if r is None:
            # Auto: median nearest-neighbor distance in training data
            if len(X_train) < 2:
                r = 0.1
            else:
                # Fast approximate: subsample up to 50 points. Deterministic
                # evenly-spaced stride (not np.random.choice) so the auto
                # radius — and therefore every suggest — reproduces exactly
                # for a given training set (seed-every-RNG-path policy).
                n_sample = min(len(X_train), 50)
                idx = np.linspace(0, len(X_train) - 1, n_sample).astype(int)
                X_sub = X_train[idx]
                dists = np.sqrt(((X_sub[:, None, :] - X_sub[None, :, :]) ** 2).sum(axis=2))
                np.fill_diagonal(dists, np.inf)
                nn_dists = dists.min(axis=1)
                r = max(float(np.median(nn_dists)) * 0.5, 0.01)

        # Compute penalty: for each candidate, distance to all training points
        # Use vectorized computation but limit to nearest K=10 for speed
        penalty = np.ones(len(X_cand))
        K = min(len(X_train), 10)

        # Batch distance computation
        # X_cand: (M, D), X_train: (N, D)
        # For large M*N, chunk it
        M = len(X_cand)
        N = len(X_train)
        chunk = 512
        for start in range(0, M, chunk):
            end = min(start + chunk, M)
            # (chunk, 1, D) - (1, N, D) -> (chunk, N)
            diff = X_cand[start:end, None, :] - X_train[None, :, :]
            dists_sq = (diff * diff).sum(axis=2)  # (chunk, N)
            # Sort to get K nearest
            if N > K:
                idx_k = np.argpartition(dists_sq, K, axis=1)[:, :K]
                dists_sq_k = np.take_along_axis(dists_sq, idx_k, axis=1)
            else:
                dists_sq_k = dists_sq
            # penalty = prod(1 - exp(-d^2 / (2*r^2)))
            pen_terms = 1.0 - np.exp(-dists_sq_k / (2.0 * r * r))
            penalty[start:end] = pen_terms.prod(axis=1)

        return penalty

    # ── Trust region (TuRBO-style local search) ──────────────────────
    def _tr_reset(self):
        """Reset the trust-region state to its initial box length."""
        self._tr_length = self._tr_length_init
        self._tr_success = 0
        self._tr_failure = 0

    def _tr_update(self, improved):
        """Advance the trust-region state after an observation.

        A step that improves the incumbent counts as a success, otherwise a
        failure; ``tr_success_tol`` consecutive successes double the box (up
        to ``tr_length_max``) and ``tr_failure_tol`` consecutive failures
        halve it. Below ``tr_length_min`` the region soft-restarts (box reset
        to the initial length; it re-expands around the current best, which
        is where the next box is centered). No-op unless the trust region is
        enabled.
        """
        if not self._trust_region:
            return
        if improved:
            self._tr_success += 1
            self._tr_failure = 0
        else:
            self._tr_failure += 1
            self._tr_success = 0
        if self._tr_success >= self._tr_success_tol:
            self._tr_length = min(self._tr_length * 2.0, self._tr_length_max)
            self._tr_success = 0
        elif self._tr_failure >= self._tr_failure_tol:
            self._tr_length *= 0.5
            self._tr_failure = 0
            if self._tr_length < self._tr_length_min:
                self._tr_reset()   # soft restart around the current incumbent

    def _tr_note_observation(self, best_before, y_new_min):
        """Feed one tell() outcome to the trust-region state machine.

        ``best_before`` is the incumbent (raw units) before this tell,
        ``y_new_min`` the best of the newly told target(s). Improvement uses
        a small relative threshold so tiny numerical gains don't keep the box
        from ever shrinking. No-op unless the trust region is enabled.
        """
        if not self._trust_region or best_before is None:
            return
        tol = 1e-3 * max(1.0, abs(best_before))
        self._tr_update(y_new_min < best_before - tol)

    def _trust_region_box(self, lb, ub):
        """Anisotropic trust-region box (tr_lb, tr_ub) around the incumbent.

        The box is centered on the best observed point and has per-dimension
        side ``tr_length * w_j * (ub_j - lb_j)``, where ``w_j`` are the ARD
        lengthscales (in search-range units) normalized to geometric mean 1 —
        so long-lengthscale (flat) directions get a wider box, short ones a
        narrower box (TuRBO's scaling). Falls back to isotropic when
        lengthscales are unavailable/degenerate; always clipped to
        ``[lb, ub]`` and guaranteed non-degenerate per dimension.
        """
        center = self._X[int(np.argmin(self._y))]
        width = ub - lb
        # Per-dim weights from the ARD lengthscales, in search-range units.
        w = np.ones(self._n_dim)
        try:
            ls = self._gp.get_lengthscales()
            active, _, x_range = self._gp.get_normalization()
            ls_orig = ls * x_range if active else ls
            with np.errstate(divide="ignore", invalid="ignore"):
                ls_unit = ls_orig / np.where(width == 0.0, 1.0, width)
            ls_unit = ls_unit[np.isfinite(ls_unit) & (ls_unit > 0.0)]
            if ls_unit.size == self._n_dim:
                gmean = np.exp(np.mean(np.log(ls_unit)))
                if np.isfinite(gmean) and gmean > 0.0:
                    w = ls_unit / gmean
        except Exception:
            w = np.ones(self._n_dim)   # any failure -> isotropic box
        side = self._tr_length * w * width
        tr_lb = np.maximum(center - 0.5 * side, lb)
        tr_ub = np.minimum(center + 0.5 * side, ub)
        # Guard degenerate dims (center on a bound, or a collapsed side):
        # fall back to the full range so the acquisition never sees lb==ub.
        bad = ~(tr_ub > tr_lb)
        if np.any(bad):
            tr_lb[bad] = lb[bad]
            tr_ub[bad] = ub[bad]
        return (np.ascontiguousarray(tr_lb, dtype=np.float64),
                np.ascontiguousarray(tr_ub, dtype=np.float64))

    def suggest(self, f_best=None, bounds=None, pending=None,
                _f_best_t_floor=None):
        """Suggest next point using acquisition strategy.

        Parameters
        ----------
        f_best : float or None
            Current best observed value (in original space). Auto-detected if None.
        bounds : array-like, shape (d, 2), or None
            Search bounds. Defaults to [0,1]^d.
        pending : array-like (P, d) or None
            Asynchronous BO: points dispatched but not yet evaluated. They are
            fantasized with the mean liar (variance-only GP-BUCB
            hallucination) and rolled back before returning; the EI
            incumbent is additionally lowered to the best fantasy mean
            (Kriging-Believer semantics), otherwise EI stays positive at a
            pending point whose predicted mean beats f_best and re-picks it.

        Returns
        -------
        x_next : ndarray, shape (d,)
            Suggested point in original (unwarped) space.
        """
        if pending is not None and len(pending) > 0:
            pending = np.atleast_2d(np.asarray(pending, dtype=np.float64))
            n_before = self._gp.n_train
            try:
                # Mean-liar hallucination is "variance-only" (GP-BUCB):
                # conditioning on a fantasy equal to the posterior mean leaves
                # the posterior mean elsewhere unchanged, so predicting all
                # pending means from the base GP and injecting them in one
                # block update is exact — identical to the sequential
                # predict-one/update-one loop, but via level-3 BLAS.
                X_w = self._warp_X(pending)
                mu, _ = self._gp.predict(X_w)
                self._gp.update_batch(X_w, mu)
                # KB incumbent: fantasies count as observations for EI's
                # f_best (in the GP's transformed target space).
                return self.suggest(f_best=f_best, bounds=bounds,
                                    _f_best_t_floor=float(np.min(mu)))
            finally:
                self._gp.truncate(n_before)

        if f_best is None and self._y is not None:
            f_best = float(np.min(self._y))

        d = self._n_dim
        if bounds is None:
            bounds = np.column_stack([np.zeros(d), np.ones(d)])
        lb = np.ascontiguousarray(bounds[:, 0], dtype=np.float64)
        ub = np.ascontiguousarray(bounds[:, 1], dtype=np.float64)

        # Trust region: restrict the acquisition search to an anisotropic box
        # around the incumbent. Only lb/ub change, so every downstream path (C
        # EI, two-stage, TS, portfolio, penalization) searches within the box.
        # (With screen_cache on, the moving box changes the candidate set each
        # step, so the cache rebuilds — correct, just no cache speedup.)
        if self._trust_region and self._X is not None and len(self._X) > 0:
            lb, ub = self._trust_region_box(lb, ub)

        # Transform f_best to GP's internal space
        f_best_t = self._transform_y_single(f_best) if f_best is not None else 0.0
        if _f_best_t_floor is not None:
            f_best_t = min(f_best_t, _f_best_t_floor)

        acq = self._current_acq()
        self._acq_step += 1

        # For EI without ensemble/warping/penalization, use C-level optimizer.
        # Route through GP.optimize_ei (not the raw ctypes symbol) so the
        # fit-failed guard, bounds/scalar validation, and the C NAN sentinel
        # translation all apply here too; the checks are O(D) per call.
        if (acq == "ei" and _HAS_C_EXT
                and not self._theta_ensemble and not self._input_warping
                and not self._local_penalization):
            if self._two_stage_screen:
                # EXPERIMENTAL two-stage screen (see constructor docstring):
                # stage-1 mean screen at 1x n_cand, stage-2 EI on n_cand/8.
                # 1x (not 2x) is deliberate: the 2x stage-1 over-filters
                # sigma-driven EI basins and gives worse results; at 1x, quality
                # matches the blind screen and
                # the small stage-2 is a pure time win.
                n_cand = self._n_sobol_candidates
                x_best, _ = self._gp.optimize_ei_two_stage(
                    lb, ub, f_best_t,
                    n_candidates=n_cand,
                    n_stage2=max(64, n_cand // 8),
                    n_local_starts=self._n_local_starts,
                    max_lbfgs_iter=self._max_local_iters,
                    sampler=self._candidate_sampler)
                return x_best
            x_best, _ = self._gp.optimize_ei(
                lb, ub, f_best_t,
                n_candidates=self._n_sobol_candidates,
                n_local_starts=self._n_local_starts,
                max_lbfgs_iter=self._max_local_iters,
                sampler=self._candidate_sampler)
            return x_best

        # Python-level candidate generation (sampler-aware; scipy path
        # re-scrambles per step, unlike the C path's static candidate set)
        n_cand = self._n_sobol_candidates
        if self._candidate_sampler == "uniform":
            X_cand_orig = np.random.default_rng(
                self._acq_step).random((n_cand, d))
        else:
            try:
                from scipy.stats import qmc
                if self._candidate_sampler == "halton":
                    eng = qmc.Halton(d, scramble=True, seed=self._acq_step)
                    X_cand_orig = eng.random(n_cand)
                elif self._candidate_sampler == "lhs":
                    eng = qmc.LatinHypercube(d, seed=self._acq_step)
                    X_cand_orig = eng.random(n_cand)
                else:  # sobol
                    eng = qmc.Sobol(d, scramble=True, seed=self._acq_step)
                    n_pow2 = 1
                    while n_pow2 < n_cand:
                        n_pow2 *= 2
                    X_cand_orig = eng.random(n_pow2)[:n_cand]
            except ImportError:
                X_cand_orig = np.random.default_rng(
                    self._acq_step).random((n_cand, d))
        X_cand_orig = lb + X_cand_orig * (ub - lb)

        # Warp candidates for GP evaluation
        X_cand_warped = self._warp_X(X_cand_orig)

        # ── Thompson Sampling ────────────────────────────────────
        if acq == "ts":
            mu, std = self._gp.predict(X_cand_warped)
            from .optimizer_v2 import derive_seed
            rng = np.random.default_rng(
                derive_seed(None, self._seed, self._y,
                            extra=self._acq_step * 31 + 7))
            # Sample from posterior: y_sample ~ N(mu, std^2)
            y_samples = mu + std * rng.standard_normal(len(mu))
            idx = np.argmin(y_samples)  # minimization
            return X_cand_orig[idx].copy()

        # ── Standard acquisition functions ───────────────────────
        if acq == "ei":
            if self._theta_ensemble:
                scores = self._ensemble_acquisition_ei(X_cand_warped, f_best_t)
            else:
                scores = self._gp.acquisition_ei(X_cand_warped, f_best_t)
        elif acq in ("lcb", "lcb_adaptive"):
            kappa = self._adaptive_kappa() if acq == "lcb_adaptive" else self._acq_lcb_kappa
            if self._theta_ensemble:
                lcb_vals = self._ensemble_acquisition_lcb(X_cand_warped, kappa)
            else:
                lcb_vals = self._gp.acquisition_lcb(X_cand_warped, kappa)
            # LCB returns mu - kappa*sigma (lower = better), negate for argmax
            scores = -lcb_vals
        elif acq == "portfolio":
            if self._theta_ensemble:
                ei = self._ensemble_acquisition_ei(X_cand_warped, f_best_t)
                lcb = self._ensemble_acquisition_lcb(X_cand_warped,
                                                      self._acq_lcb_kappa)
            else:
                ei = self._gp.acquisition_ei(X_cand_warped, f_best_t)
                lcb = self._gp.acquisition_lcb(X_cand_warped,
                                                self._acq_lcb_kappa)
            pi = self._gp.acquisition_pi(X_cand_warped, f_best_t)
            r_ei = np.argsort(np.argsort(-ei))
            r_lcb = np.argsort(np.argsort(lcb))  # lower LCB = better
            r_pi = np.argsort(np.argsort(-pi))
            rank_sum = r_ei + r_lcb + r_pi
            scores = -rank_sum.astype(float)  # lower rank_sum = better
        else:
            scores = self._gp.acquisition_ei(X_cand_warped, f_best_t)

        # ── Local penalization ───────────────────────────────────
        if self._local_penalization:
            penalty = self._compute_training_repulsion(X_cand_orig)
            scores = scores * penalty

        idx = np.argmax(scores)
        return X_cand_orig[idx].copy()

    # ── Batch suggestions ─────────────────────────────────────────

    def suggest_batch(self, batch_size, f_best=None, bounds=None,
                      strategy="kb", liar="kb", batch_kappa=1.0, seed=None):
        """Suggest a batch of points for parallel evaluation.

        Two strategies (for the full menu — bucb / ts_joint / qei / lp —
        use :class:`OptimizerV2`, which skips the input/target transforms
        this class layers on top):

        ``"kb"`` (default)
            Greedy fantasy loop around this optimizer's own :meth:`suggest`
            (so it honors the configured acquisition strategy, transforms,
            warping and penalization; with a portfolio strategy successive
            batch points rotate through the portfolio). After each pick the
            fantasy value chosen by ``liar`` ("kb" = posterior mean, "cl" =
            worst observed, "pessimistic" = mean + batch_kappa*std) enters
            via a rank-1 update and everything is rolled back at the end.
            ``f_best`` stays at the observed best during the loop: fantasy
            values live in the transformed target space, which may lack an
            inverse (copula), so they are not folded back.

        ``"ts_rff"``
            Pathwise Thompson sampling (coherent RFF posterior sample paths,
            each minimized continuously). With input warping active, the
            paths are optimized in warped space and results are mapped back
            through the inverse Kumaraswamy CDF (unit-cube bounds assumed).
        """
        d = self._n_dim
        if bounds is None:
            bounds = np.column_stack([np.zeros(d), np.ones(d)])
        else:
            bounds = np.asarray(bounds, dtype=np.float64)
        if f_best is None and self._y is not None:
            f_best = float(np.min(self._y))

        diag = float(np.linalg.norm(bounds[:, 1] - bounds[:, 0])) or 1.0
        dup_tol = 1e-6 * diag

        if strategy == "ts_rff":
            from .pathwise import PathwiseSampler
            from .optimizer_v2 import derive_seed, space_filling_point
            s = derive_seed(seed, self._seed, self._y, extra=self.n_train)
            rng = np.random.default_rng(s)
            X_train_w = self._warp_X(self._X)
            sampler = PathwiseSampler(self._gp, X_train_w, self._kernel,
                                      rng=rng)
            sampler.draw(batch_size)
            X_best = sampler.minimize_paths(bounds[:, 0], bounds[:, 1],
                                            n_candidates=512, sobol_seed=s)
            batch = []
            for i, x in enumerate(X_best):
                if self._input_warping:
                    x = np.array([_kumaraswamy_inverse(x[j],
                                                       *self._warp_params[j])
                                  for j in range(d)])
                if batch and min(float(np.linalg.norm(x - b))
                                 for b in batch) < dup_tol:
                    x = space_filling_point(d, bounds, batch, seed=i + 1)
                batch.append(np.asarray(x, dtype=np.float64).copy())
            return batch

        if strategy != "kb":
            raise ValueError(f"unknown batch strategy: {strategy!r} "
                             "(Optimizer supports 'kb' and 'ts_rff'; "
                             "see OptimizerV2 for the full menu)")

        from .optimizer_v2 import space_filling_point
        worst_t = (self._transform_y_single(float(np.max(self._y)))
                   if (liar == "cl" and self._y is not None) else 0.0)

        batch = []
        n_before = self._gp.n_train
        try:
            for i in range(batch_size):
                x_next = self.suggest(f_best=f_best, bounds=bounds)
                if batch and min(float(np.linalg.norm(x_next - b))
                                 for b in batch) < dup_tol:
                    x_next = space_filling_point(d, bounds, batch, seed=i + 1)
                batch.append(x_next.copy())

                x_w = self._warp_x_single(x_next)
                mu, sd = self._gp.predict(x_w.reshape(1, -1))
                if liar == "cl":
                    y_f = worst_t
                elif liar == "pessimistic":
                    y_f = mu[0] + batch_kappa * sd[0]
                else:  # "kb": mean liar, variance-only hallucination
                    y_f = mu[0]
                self._gp.update(x_w, y_f)
        finally:
            self._gp.truncate(n_before)
        return batch

    # ── Raw acquisition (for external use) ──────────────────────

    def ask_ei(self, X_candidates, f_best=None):
        if f_best is None and self._y is not None:
            f_best = float(np.min(self._y))
        f_best_t = self._transform_y_single(f_best)
        X_w = self._warp_X(X_candidates)
        return self._gp.acquisition_ei(X_w, f_best_t)

    def ask_lcb(self, X_candidates, kappa=2.0):
        X_w = self._warp_X(X_candidates)
        return self._gp.acquisition_lcb(X_w, kappa)

    def ask_pi(self, X_candidates, f_best=None):
        if f_best is None and self._y is not None:
            f_best = float(np.min(self._y))
        f_best_t = self._transform_y_single(f_best)
        X_w = self._warp_X(X_candidates)
        return self._gp.acquisition_pi(X_w, f_best_t)

    # ── Diagnostics ──────────────────────────────────────────────

    def loo_diagnostics(self):
        return self._gp.diagnostics()

    @property
    def theta(self):
        return self._gp.get_theta()

    @property
    def n_train(self):
        return self._gp.n_train

    @property
    def noise_var(self):
        return self._gp.noise_var

    @property
    def ard_mode(self):
        return self._gp.ard_mode
