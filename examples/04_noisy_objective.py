"""Noisy objectives: jointly learning the observation noise.

With `learn_noise=True` picoBO estimates the observation noise variance jointly
with the kernel hyperparameters (L-BFGS with a LogNormal prior), which stabilises
fits on noisy data.

Run:  python examples/04_noisy_objective.py
"""
import numpy as np
from picobo import GP

rng = np.random.default_rng(1)
true_sigma = 0.1

X = rng.random((150, 3))
clean = np.sum((X - 0.5) ** 2, axis=1)
y = clean + true_sigma * rng.standard_normal(len(clean))    # add noise

gp = GP(n_dim=3, kernel="matern52", noise=1e-2, learn_noise=True)
gp.fit(X, y, n_restarts=3)

learned_sigma = gp.noise_var ** 0.5
print(f"true noise sigma    = {true_sigma:.3f}")
print(f"learned noise sigma = {learned_sigma:.3f}")

# Compare against a fixed tiny-noise fit (which over-fits the noise).
gp_fixed = GP(n_dim=3, kernel="matern52", noise=1e-6, learn_noise=False)
gp_fixed.fit(X, y, n_restarts=3)
print(f"LOO R^2 (learned noise) = {gp.diagnostics()['loo_r2']:.4f}")
print(f"LOO R^2 (fixed 1e-6)    = {gp_fixed.diagnostics()['loo_r2']:.4f}")
