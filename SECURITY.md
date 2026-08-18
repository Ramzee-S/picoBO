# Security Policy

picoBO is research software for numerical optimization. It is not a networked
service and does not handle secrets, authentication, or untrusted remote input in
normal use. Still, it is a native (C/LAPACK) library called from Python, so
memory-safety issues at the language boundary are the relevant risk class.

## Supported versions

picoBO is pre-1.0 beta. Only the **latest released version** receives fixes.
There are no long-term-support branches yet.

## Threat model

The realistic concern is **memory safety when the C core is fed malformed input
from Python** — for example arrays of the wrong shape, length, or dtype crossing
the ctypes boundary. The library validates rank, dimensionality, length, and
finiteness of user arrays before handing pointers to C so that malformed input
raises a Python `ValueError` rather than causing an out-of-bounds read or write.
A crash, out-of-bounds access, or silently wrong result reachable from
documented Python API calls with in-range arguments is considered a bug we want
to hear about.

picoBO does **not** attempt to defend against deliberately hostile,
carefully-crafted inputs designed to exploit the native layer, nor against
loading a deliberately malicious `libpicobo` build. Treat the objective function
you pass to picoBO as trusted code — it runs in your process.

## Reporting a vulnerability

Please report suspected memory-safety or other security-relevant issues
**privately** rather than opening a public issue:

- Use GitHub's **"Report a vulnerability"** (Security → Advisories) on the
  repository, or
- email the maintainer listed in `CITATION.cff`.

Include a minimal reproducer, the picoBO version, OS/CPU, and how the library was
built or installed (wheel vs source, and the linked BLAS). We aim to acknowledge
reports within a reasonable time for a small research project and will credit
reporters who wish to be credited once a fix is released.
