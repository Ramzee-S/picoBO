"""Pathwise (decoupled) GP posterior sampling via random Fourier features.

Implements Wilson et al. (2020), "Efficiently sampling functions from
Gaussian process posteriors": a posterior sample path is

    f_post(x) = f0(x) + k(x, X) (K + sigma_n^2 I)^{-1} (y - f0(X) - eps)

where f0 is a prior sample approximated with random Fourier features (RFF)
and eps ~ N(0, sigma_n^2 I). We use the equivalent decomposition

    f_post(x) = mu(x) + [ f0(x) - k(x, X) (K + sigma_n^2 I)^{-1} (f0(X) + eps) ]

where mu(x) is the exact posterior mean from the C engine and the bracket is
a zero-mean posterior-noise path. This needs no access to the training
targets (the mean carries all target information), so it composes cleanly
with whatever target transform the optimizer applies — the paths live in the
GP's (transformed) target space, and monotone transforms preserve argmins.

The paths are coherent functions (unlike marginal per-point sampling), can be
evaluated at arbitrary x, and are cheap: one N x N solve per batch of draws
plus O(F + N) work per path evaluation. This is the backbone of modern batch
and asynchronous Thompson-sampling BO (TuRBO-style).
"""
import numpy as np

_SQRT3 = 1.7320508075688772
_SQRT5 = 2.2360679774997898

# Degrees of freedom of the Student-t spectral density per kernel:
# a Matern-nu kernel's spectral measure is a multivariate t with 2*nu dof.
_KERNEL_T_DOF = {"rbf": None, "matern32": 3.0, "matern52": 5.0}


def _kernel_cross(kernel, sv, inv_ls2, X1, X2):
    """k(X1, X2) for picoBO's kernels; X in model (normalized) space."""
    # r2[i, j] = sum_d inv_ls2[d] * (X1[i,d] - X2[j,d])^2
    d = X1[:, None, :] - X2[None, :, :]
    r2 = np.einsum("ijd,d->ij", d * d, inv_ls2)
    if kernel == "matern52":
        r = np.sqrt(r2)
        return sv * (1.0 + _SQRT5 * r + (5.0 / 3.0) * r2) * np.exp(-_SQRT5 * r)
    if kernel == "matern32":
        r = np.sqrt(r2)
        return sv * (1.0 + _SQRT3 * r) * np.exp(-_SQRT3 * r)
    return sv * np.exp(-0.5 * r2)  # rbf


class PathwiseSampler:
    """Draw coherent posterior sample paths from a fitted picoBO GP.

    Parameters
    ----------
    gp : picobo.GP
        Fitted engine (used for hyperparameters and the exact posterior mean).
    X_train : ndarray (N, D)
        Training inputs in ORIGINAL space (the same points the GP was told).
    kernel : str
        'rbf', 'matern32' or 'matern52' — must match the GP's kernel.
    n_features : int
        Number of random Fourier features for the prior approximation.
    rng : numpy Generator
    """

    def __init__(self, gp, X_train, kernel, n_features=256, rng=None):
        self._gp = gp
        self._kernel = kernel
        self._F = int(n_features)
        self._rng = rng if rng is not None else np.random.default_rng()

        D = X_train.shape[1]
        ls = gp.get_lengthscales()             # model space, length D
        self._inv_ls2 = 1.0 / np.maximum(ls, 1e-12) ** 2
        self._sv = float(gp.signal_var)
        self._noise = max(float(gp.noise_var), 1e-12)

        active, x_min, x_range = gp.get_normalization()
        self._norm_active = active
        self._x_min = x_min
        self._x_range = np.where(x_range == 0.0, 1.0, x_range)

        self._Xn = self._to_model_space(np.asarray(X_train, dtype=np.float64))
        N = self._Xn.shape[0]

        # RFF frequencies: rows w ~ spectral density of the kernel.
        dof = _KERNEL_T_DOF.get(kernel)
        Z = self._rng.standard_normal((self._F, D))
        if dof is not None:
            # multivariate t: z / sqrt(u / dof), u ~ chi2(dof), per feature
            u = self._rng.chisquare(dof, size=(self._F, 1))
            Z = Z / np.sqrt(np.maximum(u, 1e-12) / dof)
        self._W = Z / np.maximum(ls, 1e-12)[None, :]
        self._b = self._rng.uniform(0.0, 2.0 * np.pi, size=self._F)

        # Noisy train covariance for the pathwise correction term.
        K = _kernel_cross(kernel, self._sv, self._inv_ls2, self._Xn, self._Xn)
        K[np.diag_indices_from(K)] += self._noise + 1e-10
        self._K_noisy = K
        self._N = N
        self._w = None   # (F, q) prior weights, set by draw()
        self._v = None   # (N, q) correction weights, set by draw()

    def _to_model_space(self, X):
        if not self._norm_active:
            return X
        return (X - self._x_min[None, :]) / self._x_range[None, :]

    def _features(self, Xn):
        """RFF feature map, shape (M, F)."""
        proj = Xn @ self._W.T + self._b[None, :]
        return np.sqrt(2.0 * self._sv / self._F) * np.cos(proj)

    def draw(self, n_paths):
        """Sample `n_paths` posterior paths (resamples all randomness)."""
        q = int(n_paths)
        self._w = self._rng.standard_normal((self._F, q))
        f0_train = self._features(self._Xn) @ self._w            # (N, q)
        eps = self._rng.standard_normal((self._N, q)) * np.sqrt(self._noise)
        # One factorization for all paths.
        self._v = np.linalg.solve(self._K_noisy, f0_train + eps)  # (N, q)
        return self

    def __call__(self, X_test):
        """Evaluate all drawn paths at X_test (original space) -> (M, q).

        Values are in the GP's (transformed) target space.
        """
        if self._w is None:
            raise RuntimeError("call draw(n_paths) before evaluating paths")
        X_test = np.atleast_2d(np.asarray(X_test, dtype=np.float64))
        Xn = self._to_model_space(X_test)
        mu = self._gp.predict_mean(X_test)                        # exact mean
        f0 = self._features(Xn) @ self._w                         # (M, q)
        k_x = _kernel_cross(self._kernel, self._sv, self._inv_ls2,
                            Xn, self._Xn)                         # (M, N)
        return mu[:, None] + f0 - k_x @ self._v

    def eval_per_path(self, X_test):
        """Evaluate path j at X_test[j] only — returns shape (q,).

        The diagonal of ``self(X_test)`` without the O(q^2) cross terms;
        this is what per-path refinement loops need.
        """
        if self._w is None:
            raise RuntimeError("call draw(n_paths) before evaluating paths")
        X_test = np.atleast_2d(np.asarray(X_test, dtype=np.float64))
        q = self._w.shape[1]
        if X_test.shape[0] != q:
            raise ValueError(f"expected one point per path ({q}), "
                             f"got {X_test.shape[0]}")
        Xn = self._to_model_space(X_test)
        mu = self._gp.predict_mean(X_test)
        f0 = np.einsum("qf,fq->q", self._features(Xn), self._w)
        k_x = _kernel_cross(self._kernel, self._sv, self._inv_ls2,
                            Xn, self._Xn)                         # (q, N)
        return mu + f0 - np.einsum("qn,nq->q", k_x, self._v)

    def minimize_paths(self, lb, ub, n_candidates=512, refine_iters=15,
                       sobol_seed=None):
        """Minimize each drawn path: Sobol screening + coordinate perturbation.

        Returns ndarray (q, D) — one minimizer per path, in original space.
        """
        lb = np.asarray(lb, dtype=np.float64)
        ub = np.asarray(ub, dtype=np.float64)
        D = lb.size
        q = self._w.shape[1]

        try:
            from scipy.stats.qmc import Sobol
            U = Sobol(D, scramble=True, seed=sobol_seed).random(
                int(n_candidates))
        except ImportError:
            U = self._rng.random((int(n_candidates), D))
        X_cand = lb + U * (ub - lb)

        vals = self(X_cand)                                       # (M, q)
        best_idx = np.argmin(vals, axis=0)
        X_best = X_cand[best_idx].copy()                          # (q, D)
        f_best = vals[best_idx, np.arange(q)].copy()

        # Coordinate perturbation with exponential decay; each iteration
        # probes 2*D points per path, evaluated per-path (no cross terms).
        for it in range(int(refine_iters)):
            scale = 0.1 * 0.95 ** it
            improved = False
            for d in range(D):
                step = scale * (ub[d] - lb[d])
                for sgn in (+1.0, -1.0):
                    X_try = X_best.copy()
                    X_try[:, d] = np.clip(X_try[:, d] + sgn * step,
                                          lb[d], ub[d])
                    v_try = self.eval_per_path(X_try)
                    better = v_try < f_best
                    if np.any(better):
                        X_best[better] = X_try[better]
                        f_best[better] = v_try[better]
                        improved = True
            if not improved:
                break
        return X_best
