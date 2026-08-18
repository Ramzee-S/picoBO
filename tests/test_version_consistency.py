"""Single-source-of-truth guard for the package version.

The version string is declared in several places that must never drift apart:

  * ``pyproject.toml``            -> ``[project] version``  (CANONICAL source)
  * ``python/picobo/__init__.py`` -> ``__version__``
  * ``src/picobo_internal.h``     -> ``PICOBO_VERSION`` (compiled into the C lib,
                                     read back here via ``gp_version()``)
  * ``CITATION.cff``             -> ``version``

``test_build.py::test_version_string`` already ties ``__version__`` to the C
library's ``gp_version()``. This test closes the loop by pinning every declared
location to the canonical ``pyproject.toml`` value, so a release that bumps one
file but forgets another fails CI instead of shipping inconsistent metadata.

Treat ``pyproject.toml`` as the source of truth; ``scripts/set_version.py``
rewrites all locations from it in one step.

When picoBO is imported from an installed wheel (no source tree alongside), the
repo files are absent and the file-based checks skip -- the C-vs-Python check in
``test_build.py`` still runs.
"""
import os
import re

import pytest

import picobo

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _repo_file(*parts):
    path = os.path.join(_REPO_ROOT, *parts)
    if not os.path.exists(path):
        pytest.skip(f"{os.path.join(*parts)} not present (installed-wheel context)")
    return path


def _read(*parts):
    with open(_repo_file(*parts), encoding="utf-8") as fh:
        return fh.read()


def _pyproject_version():
    # The [project] version is the only unindented `version = "..."` line;
    # `minimum-version`/`cmake.version` have different keys.
    m = re.search(r'^version\s*=\s*"([^"]+)"', _read("pyproject.toml"), re.MULTILINE)
    assert m, "could not find [project] version in pyproject.toml"
    return m.group(1)


def _citation_version():
    m = re.search(r'^version:\s*(.+?)\s*$', _read("CITATION.cff"), re.MULTILINE)
    assert m, "could not find version in CITATION.cff"
    return m.group(1).strip().strip('"').strip("'")


def _header_version():
    m = re.search(r'#define\s+PICOBO_VERSION\s+"([^"]+)"',
                  _read("src", "picobo_internal.h"))
    assert m, "could not find PICOBO_VERSION in src/picobo_internal.h"
    return m.group(1)


def test_pyproject_matches_package():
    assert _pyproject_version() == picobo.__version__, (
        f"pyproject.toml version {_pyproject_version()!r} != "
        f"picobo.__version__ {picobo.__version__!r}")


def test_citation_matches_package():
    assert _citation_version() == picobo.__version__, (
        f"CITATION.cff version {_citation_version()!r} != "
        f"picobo.__version__ {picobo.__version__!r}")


def test_header_matches_package():
    assert _header_version() == picobo.__version__, (
        f"src/picobo_internal.h PICOBO_VERSION {_header_version()!r} != "
        f"picobo.__version__ {picobo.__version__!r}")
