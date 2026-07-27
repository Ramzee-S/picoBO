"""One-line Bayesian optimization with picoBO.

`minimize` runs the whole BO loop (Sobol initial design, GP surrogate,
acquisition optimization) and returns the best point found.

Run:  python examples/01_minimize.py
"""
import numpy as np
from picobo import minimize


def sphere(x):
    """5-D sphere; global minimum 0 at x = [0.5, ..., 0.5]."""
    return float(np.sum((np.asarray(x) - 0.5) ** 2))


result = minimize(sphere, d=5, budget=80, seed=0)

print(f"best_y = {result['best_y']:.3e}")
print(f"best_x = {np.round(result['best_x'], 3)}")
print(f"evaluations = {len(result['y'])}")
# `history[i]` is the best value seen after i+1 evaluations.
print(f"best after 20 evals = {result['history'][19]:.3e}")
