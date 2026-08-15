"""Cross-model selection: fit several kernel/ARD candidates, keep the best.

Optimize each candidate on its fitting objective (analytic gradients), then
select by a cross-validation criterion — cheap model selection given the
closed-form LOO/k-fold diagnostics (one extra O(N^3) inverse per candidate).
FAST relative to the fits themselves; the fits dominate.
"""

import numpy as np

from .engine import GP, seed_rng


def fit_auto(X, y,
             kernels=("rbf", "matern32", "matern52"),
             ard_modes=("isotropic", "full"),
             criterion="loo",
             k=5,
             noise=1e-4,
             learn_noise=True,
             n_restarts=2,
             fit_objective="lml",
             theta_prior="none",
             dsp_sigma=1.0,
             seed=0):
    """Fit every (kernel, ard_mode) candidate and return the best GP.

    Each candidate is optimized on ``fit_objective`` (with the same priors),
    then scored by ``criterion``; the winner is returned fitted and ready to
    use. Deterministic for a given ``seed``.

    Parameters
    ----------
    X, y : arrays (N, D) and (N,)
        Training data.
    kernels : sequence of str
        Candidate kernels ('rbf', 'matern32', 'matern52').
    ard_modes : sequence of str
        Candidate ARD modes ('isotropic' and/or 'full'; 'grouped' is not
        supported here because it needs a group assignment).
    criterion : str
        Selection score (lower is better):
        'loo'   — mean LOO NLPD (default; robust under misspecification),
        'kfold' — mean k-fold NLPD (uses ``k``),
        'lml'   — negative log marginal likelihood.
    k : int
        Folds for ``criterion='kfold'``.
    noise, learn_noise, n_restarts, fit_objective, theta_prior, dsp_sigma
        Passed through to each candidate GP (see :class:`GP` /
        :class:`Optimizer`). Note ``fit_objective='loo'`` with full ARD is
        SLOW — the default 'lml' keeps this helper fast.
    seed : int
        Seeds each candidate's restart RNG (candidate index is mixed in),
        so results are reproducible.

    Returns
    -------
    (gp, report) : the winning fitted :class:`GP`, and a list of dicts
        (one per candidate, sorted best-first) with keys ``kernel``,
        ``ard_mode``, ``score``, ``lml``, ``loo_nlpd``, ``loo_rmse``.
        Failed candidates get ``score=inf``.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    n_dim = X.shape[1]

    if criterion not in ("loo", "kfold", "lml"):
        raise ValueError(
            f"criterion must be 'loo', 'kfold' or 'lml', got {criterion!r}")
    for mode in ard_modes:
        if mode == "grouped":
            raise ValueError("ard_mode 'grouped' needs a group assignment; "
                             "configure it on a GP directly")

    report = []
    best = None   # (score, gp)

    for i, (kernel, ard_mode) in enumerate(
            [(kn, am) for kn in kernels for am in ard_modes]):
        gp = GP(n_dim, kernel=kernel, noise=noise, ard_mode=ard_mode,
                learn_noise=learn_noise)
        if fit_objective != "lml":
            gp.set_fit_objective(fit_objective)
        if theta_prior == "dsp":
            gp.set_dsp_prior(dsp_sigma)
        elif theta_prior != "none":
            raise ValueError(
                f"theta_prior must be 'none' or 'dsp', got {theta_prior!r}")

        seed_rng((int(seed) * 1000003 + i) & 0xFFFFFFFF)
        lml = gp.fit(X, y, n_restarts=n_restarts)

        entry = {"kernel": kernel, "ard_mode": ard_mode, "lml": lml,
                 "loo_nlpd": np.inf, "loo_rmse": np.inf, "score": np.inf}
        if np.isfinite(lml) and lml > -1e19:
            diag = gp.diagnostics()
            entry["loo_nlpd"] = diag["loo_nlpd"]
            entry["loo_rmse"] = diag["loo_rmse"]
            if criterion == "loo":
                entry["score"] = diag["loo_nlpd"]
            elif criterion == "kfold":
                entry["score"] = gp.diagnostics_kfold(k=k, seed=seed)["nlpd"]
            else:  # lml
                entry["score"] = -lml
        report.append(entry)

        if np.isfinite(entry["score"]) and (best is None
                                            or entry["score"] < best[0]):
            best = (entry["score"], gp)

    if best is None:
        raise RuntimeError("fit_auto: every candidate model failed to fit")

    report.sort(key=lambda e: e["score"])
    return best[1], report
