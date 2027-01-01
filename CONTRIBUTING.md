# Feedback and bug reports

picoBO is maintained by its original author. Bug reports, performance
observations and feature requests are welcome through GitHub Issues.
For security reports, follow [SECURITY.md](SECURITY.md).

The project does not currently accept external patches or pull requests.
Please describe the problem or proposed behavior in your own words.
Keep implementation code and patches out of issue reports.

## Reporting bugs

Include the picoBO version and Git commit if available, your OS and CPU,
how you installed the library, the linked BLAS, and the expected and
observed behavior. For numerical issues, include a seed, input dimensions
and the settings needed to reproduce the result. Remove sensitive data
before posting.

## Reproducing a problem locally

picoBO is a C/LAPACK core with a ctypes Python layer. You need a C toolchain, a
Fortran compiler (for the vendored L-BFGS-B), CMake ≥ 3.16, and Python ≥ 3.10.

```bash
./install.sh --build-only          # build libpicobo.so into python/picobo/
export PYTHONPATH="$PWD/python:$PYTHONPATH"
python -m pytest tests/ -q         # full Python suite
python tests/test_validate_sklearn.py   # numeric validation vs scikit-learn
```

A known-good OpenBLAS matters: some system OpenBLAS builds have a buggy Cholesky.
`import picobo` runs a numerics self-check and raises loudly if the linked BLAS
is bad. The build prefers the `scipy-openblas32` package automatically; see the
README's BLAS notes if the self-check fires.

## API stability

See [API_STABILITY.md](API_STABILITY.md) for the supported interfaces and
experimental features.

## License

picoBO is licensed under the [GNU Affero General Public License, version 3
only](LICENSE) (`AGPL-3.0-only`).
