"""Pytest configuration for picoBO test suite."""
import sys
import os

# Standalone benchmark/validation scripts (run directly with python3);
# they execute at import time and call sys.exit(), so exclude them from
# pytest collection.
collect_ignore = [
    "test_perf_regression.py",
    "test_validate_sklearn.py",
]

# Prefer the in-tree package ONLY when it has a compiled library (development
# build via `install.sh --build-only` + PYTHONPATH). When picoBO is pip-installed
# (e.g. cibuildwheel's wheel test), the source tree has no built .so, so we leave
# it off sys.path and let the tests exercise the installed package instead.
import glob
_repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if glob.glob(os.path.join(_repo, "python", "picobo", "libpicobo.*")):
    sys.path.insert(0, os.path.join(_repo, "python"))
