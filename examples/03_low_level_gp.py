"""Using the raw Gaussian process (fitting, prediction, diagnostics).

Reach for `GP` directly when you want a fast GP regressor rather than the full
BO loop -- e.g. as a surrogate inside your own optimizer or for interpolation.

Run:  python examples/03_low_level_gp.py
"""
import numpy as np
from picobo import GP

rng = np.random.default_rng(0)
X = rng.random((120, 4))
y = np.sum((X - 0.5) ** 2, axis=1)          # smooth target

gp = GP(n_dim=4, kernel="matern52", noise=1e-6)
gp.fit(X, y, n_restarts=3)                    # optimizes hyperparameters

# Predict mean and standard deviation on held-out points.
X_test = rng.random((200, 4))
y_test = np.sum((X_test - 0.5) ** 2, axis=1)
mean, std = gp.predict(X_test)

r2 = 1.0 - np.sum((y_test - mean) ** 2) / np.sum((y_test - y_test.mean()) ** 2)
print(f"held-out R^2      = {r2:.4f}")
print(f"mean pred. std    = {std.mean():.4f}")

# Leave-one-out cross-validation diagnostics (analytic, O(N)).
diag = gp.diagnostics()
print(f"LOO R^2           = {diag['loo_r2']:.4f}")
print(f"learned lengthscales = {np.round(gp.get_lengthscales(), 3)}")

# Incremental rank-1 update: add one point without a full refit (O(N^2)).
x_new = rng.random(4)
gp.update(x_new, float(np.sum((x_new - 0.5) ** 2)))
print(f"n_train after update = {gp.n_train}")
