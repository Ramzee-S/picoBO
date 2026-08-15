/* threads.c — optional runtime control of the BLAS thread count.
 *
 * picoBO targets small evaluation budgets (N < ~500). For the matrix sizes that
 * arise there, an OpenBLAS that spreads every dpotrf/dgemm across all cores of a
 * large machine spends more time launching and synchronizing threads than doing
 * arithmetic — a 40-core fit of a 200x200 kernel is slower than a 1- or 2-thread
 * fit, and it also monopolizes a machine that is often shared with the
 * simulations being optimized. The Python layer picks a small, size-aware thread
 * count and applies it through the two forwarders below.
 *
 * The underlying symbol differs by which BLAS picoBO was linked against:
 *   - scipy-openblas32 (the default for pip/source installs) exports the
 *     prefixed  scipy_openblas_set_num_threads / _get_num_threads
 *   - a plain system OpenBLAS exports openblas_set_num_threads / _get_num_threads
 * We reference all four as *weak* externs: whichever pair the linked BLAS
 * actually defines resolves to a real address, the other pair resolves to NULL,
 * and a non-OpenBLAS BLAS (reference LAPACK, MKL, ...) leaves both NULL so these
 * become safe no-ops (the caller then relies on the BLAS's own env vars). No
 * build-time knowledge of the prefix is required. */

#include "picobo.h"

extern void scipy_openblas_set_num_threads(int) __attribute__((weak));
extern int  scipy_openblas_get_num_threads(void) __attribute__((weak));
extern void openblas_set_num_threads(int)       __attribute__((weak));
extern int  openblas_get_num_threads(void)      __attribute__((weak));

/* Set the number of threads the linked BLAS uses. n is clamped to >= 1.
 * Returns 1 if a control symbol was available and applied, 0 otherwise. */
int picobo_set_blas_threads(int n) {
    if (n < 1) n = 1;
    if (scipy_openblas_set_num_threads) { scipy_openblas_set_num_threads(n); return 1; }
    if (openblas_set_num_threads)       { openblas_set_num_threads(n);       return 1; }
    return 0;
}

/* Current BLAS thread count, or -1 if no control symbol is available. */
int picobo_get_blas_threads(void) {
    if (scipy_openblas_get_num_threads) return scipy_openblas_get_num_threads();
    if (openblas_get_num_threads)       return openblas_get_num_threads();
    return -1;
}

/* 1 if picoBO can control the linked BLAS's thread count, 0 otherwise. */
int picobo_can_control_blas_threads(void) {
    return (scipy_openblas_set_num_threads || openblas_set_num_threads) ? 1 : 0;
}
