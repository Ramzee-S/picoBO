/* cg_solve.h — Conjugate Gradient solver for symmetric positive definite systems.
 *
 * Used as alternative to Cholesky for large N (>300) during hyperopt.
 * CG is O(N^2 * k) per solve vs O(N^3) for Cholesky, where k << N.
 */

#ifndef CG_SOLVE_H
#define CG_SOLVE_H

#include <string.h>
#include <math.h>

/* BLAS declarations */
extern double ddot_(const int* n, const double* x, const int* incx,
                    const double* y, const int* incy);
extern void   dgemv_(const char* trans, const int* m, const int* n,
                     const double* alpha, const double* A, const int* lda,
                     const double* x, const int* incx,
                     const double* beta, double* y, const int* incy);
extern void   daxpy_(const int* n, const double* alpha, const double* x,
                     const int* incx, double* y, const int* incy);
extern void   dcopy_(const int* n, const double* x, const int* incx,
                     double* y, const int* incy);
extern double dnrm2_(const int* n, const double* x, const int* incx);

/* ── cg_solve ──────────────────────────────────────────────────────
 * Solve A*x = b where A is N×N symmetric positive definite (column-major).
 *
 * Parameters:
 *   A        — N×N matrix (column-major, stride N)
 *   N        — dimension
 *   b        — right-hand side (length N)
 *   x        — solution on exit (length N), can be NULL (starts from 0)
 *   r, p, Ap — workspace vectors (each length N)
 *   max_iter — maximum CG iterations (0 = N)
 *   tol      — relative residual tolerance
 *
 * Returns: number of iterations, or -1 on failure.
 */
static inline int
cg_solve(const double* A, int N, const double* b, double* x,
         double* r, double* p, double* Ap,
         int max_iter, double tol)
{
    const int one = 1;
    const double d_one = 1.0, d_zero = 0.0, d_neg1 = -1.0;

    if (max_iter <= 0) max_iter = N;

    double bnorm = dnrm2_(&N, b, &one);
    if (bnorm < 1e-15) {
        memset(x, 0, (size_t)N * sizeof(double));
        return 0;
    }
    double tol_abs = tol * bnorm;

    /* x = 0, r = b, p = b */
    memset(x, 0, (size_t)N * sizeof(double));
    dcopy_(&N, b, &one, r, &one);
    dcopy_(&N, b, &one, p, &one);

    double rTr = ddot_(&N, r, &one, r, &one);

    for (int k = 0; k < max_iter; k++) {
        /* Ap = A * p */
        dgemv_("N", &N, &N, &d_one, A, &N, p, &one, &d_zero, Ap, &one);

        double pAp = ddot_(&N, p, &one, Ap, &one);
        if (pAp <= 0.0) return -(k + 1);  /* A is not positive definite */

        double alpha = rTr / pAp;

        /* x += alpha * p */
        daxpy_(&N, &alpha, p, &one, x, &one);

        /* r -= alpha * Ap */
        double neg_alpha = -alpha;
        daxpy_(&N, &neg_alpha, Ap, &one, r, &one);

        double rnorm = dnrm2_(&N, r, &one);
        if (rnorm < tol_abs) return k + 1;

        double rTr_new = ddot_(&N, r, &one, r, &one);
        double beta = rTr_new / rTr;
        rTr = rTr_new;

        /* p = r + beta * p */
        for (int i = 0; i < N; i++)
            p[i] = r[i] + beta * p[i];
    }

    return max_iter;  /* did not converge */
}

/* ── cg_solve_multi ────────────────────────────────────────────────
 * Solve A*X = B for multiple right-hand sides.
 * B and X are N×nrhs column-major.
 * Returns max iterations used across all solves.
 */
static inline int
cg_solve_multi(const double* A, int N, const double* B, double* X,
               int nrhs, double* r, double* p, double* Ap,
               int max_iter, double tol)
{
    int max_k = 0;
    for (int j = 0; j < nrhs; j++) {
        int k = cg_solve(A, N, B + (size_t)j * N, X + (size_t)j * N,
                         r, p, Ap, max_iter, tol);
        if (k < 0) return k;
        if (k > max_k) max_k = k;
    }
    return max_k;
}

/* ── cg_trace_Ainv_B ───────────────────────────────────────────────
 * Compute tr(A^{-1} B) via CG solves + Hutchinson trace estimator.
 *
 * tr(A^{-1} B) = E[z^T A^{-1} B z] where z ~ N(0,I)
 *
 * Uses n_probes random probe vectors. Each probe requires one CG solve.
 * Total cost: O(N^2 * k * n_probes) vs O(N^3) for explicit inverse.
 */
static inline double
cg_trace_Ainv_B(const double* A, const double* B, int N,
                double* x, double* r, double* p, double* Ap, double* Bz,
                int max_iter, double tol, int n_probes, unsigned long* rng_state)
{
    const int one = 1;
    const double d_one = 1.0, d_zero = 0.0;
    double trace_sum = 0.0;

    /* Simple xorshift64 for probe vectors */
    unsigned long s = *rng_state;

    for (int probe = 0; probe < n_probes; probe++) {
        /* Generate Rademacher probe vector z in r (reuse buffer) */
        /* z[i] = +1 or -1 with equal probability */
        double* z = Ap;  /* reuse Ap as z temporarily */
        for (int i = 0; i < N; i++) {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            z[i] = (s & 1) ? 1.0 : -1.0;
        }

        /* Bz = B * z */
        dgemv_("N", &N, &N, &d_one, B, &N, z, &one, &d_zero, Bz, &one);

        /* Solve A * x = Bz via CG */
        cg_solve(A, N, Bz, x, r, p, Ap, max_iter, tol);

        /* trace contribution = z^T * x */
        trace_sum += ddot_(&N, z, &one, x, &one);
    }

    *rng_state = s;
    return trace_sum / n_probes;
}

#endif /* CG_SOLVE_H */
