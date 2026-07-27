"""Full-control Bayesian optimization with the ask/tell interface.

Use `Optimizer` (the recommended full-quality configuration) when you want
to drive the loop yourself -- e.g. to evaluate the objective on a cluster, add
custom stopping rules, or mix in your own candidates.

Run:  python examples/02_ask_tell_loop.py
"""
import numpy as np
from scipy.stats.qmc import Sobol
from picobo import Optimizer


def branin(x):
    """2-D Branin on [0,1]^2 (rescaled). Global minimum ~0.398."""
    x1 = 15.0 * x[0] - 5.0
    x2 = 15.0 * x[1]
    a, b, c = 1.0, 5.1 / (4 * np.pi ** 2), 5.0 / np.pi
    r, s, t = 6.0, 10.0, 1.0 / (8 * np.pi)
    return float(a * (x2 - b * x1 ** 2 + c * x1 - r) ** 2
                 + s * (1 - t) * np.cos(x1) + s)


d, budget, n_init = 2, 60, 8
# The default Optimizer config standardizes targets and applies a power
# transform, which matters on objectives with a wide value range like Branin
# (~0.4 to ~300). See README "Configuration Reference".
opt = Optimizer(n_dim=d, kernel="matern52")

# Initial design (Sobol is a good default).
X = Sobol(d, scramble=True, seed=0).random(n_init)
y = np.array([branin(x) for x in X])
opt.tell(X, y)

best_init = float(np.min(y))
best = best_init
for _ in range(budget - n_init):
    x_next = opt.suggest(f_best=best)          # ask
    y_next = branin(x_next)                     # evaluate
    opt.tell_one(x_next, y_next)                # tell (rank-1 update)
    best = min(best, y_next)

print(f"best after initial design ({n_init} pts) = {best_init:.3f}")
print(f"best after BO ({budget} evals)           = {best:.3f}")
print("(Branin global optimum is ~0.398)")
