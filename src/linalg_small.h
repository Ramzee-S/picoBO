/**
 * linalg_small.h — LAPACK-free linear algebra for small N (≤ 1024).
 *
 * Hand-written Cholesky, triangular solves, and dot products using SIMD.
 * Avoids LAPACK overhead (parameter checking, blocking, function calls).
 * For N > 1024, falls back to LAPACK.
 *
 * All routines operate on column-major layout: A[i + j*lda].
 */

#ifndef LINALG_SMALL_H
#define LINALG_SMALL_H

#include "simd_ops.h"
#include <math.h>

#define SMALL_N_THRESHOLD 1024

/* ── Cholesky factorization (column-wise, in-place) ─────────── */

/**
 * In-place lower Cholesky: A → L where A = L L'.
 * Column-major, stride = lda. Only lower triangle modified.
 * Returns 0 on success, -1 if not positive definite.
 */
static inline int
chol_small(double *A, int N, int lda)
{
    for (int j = 0; j < N; j++) {
        /* Diagonal: L[j,j] = sqrt(A[j,j] - sum(L[j,0..j-1]^2)) */
        double s = A[j + (size_t)j * lda];
        /* Dot product of row j with itself (columns 0..j-1) */
        /* Row j values are at A[j + k*lda] for k=0..j-1 — strided by lda.
         * For SIMD we'd need contiguous data. Use scalar for the diagonal
         * since j is typically small for the early columns. */
        for (int k = 0; k < j; k++) {
            double v = A[j + (size_t)k * lda];
            s -= v * v;
        }
        if (s <= 0.0) return -1;
        A[j + (size_t)j * lda] = sqrt(s);
        double inv_ljj = 1.0 / A[j + (size_t)j * lda];

        /* Off-diagonal: L[i,j] = (A[i,j] - dot(L[i,0..j-1], L[j,0..j-1])) / L[j,j] */
        for (int i = j + 1; i < N; i++) {
            double t = A[i + (size_t)j * lda];
            for (int k = 0; k < j; k++) {
                t -= A[i + (size_t)k * lda] * A[j + (size_t)k * lda];
            }
            A[i + (size_t)j * lda] = t * inv_ljj;
        }
    }
    return 0;
}

/* ── Forward solve: L x = b, overwrite b with x ────────────── */

static inline void
forward_solve_small(const double *L, int N, int lda, double *b, int incb)
{
    for (int i = 0; i < N; i++) {
        double s = b[i * incb];
        for (int k = 0; k < i; k++) {
            s -= L[i + (size_t)k * lda] * b[k * incb];
        }
        b[i * incb] = s / L[i + (size_t)i * lda];
    }
}

/* ── Backward solve: L' x = b, overwrite b with x ──────────── */

static inline void
backward_solve_small(const double *L, int N, int lda, double *b, int incb)
{
    for (int i = N - 1; i >= 0; i--) {
        double s = b[i * incb];
        for (int k = i + 1; k < N; k++) {
            s -= L[k + (size_t)i * lda] * b[k * incb];  /* L'[i,k] = L[k,i] */
        }
        b[i * incb] = s / L[i + (size_t)i * lda];
    }
}

/* ── Cholesky solve: L L' x = b ─────────────────────────────── */

static inline void
chol_solve_small(const double *L, int N, int lda, double *b, int nrhs)
{
    for (int r = 0; r < nrhs; r++) {
        double *col = b + (size_t)r * N;
        forward_solve_small(L, N, lda, col, 1);
        backward_solve_small(L, N, lda, col, 1);
    }
}

/* ── Triangular solve batch: L V = B (M right-hand sides) ───── */

static inline void
forward_solve_batch(const double *L, int N, int lda,
                    double *B, int ldb, int M)
{
    for (int m = 0; m < M; m++) {
        double *col = B + (size_t)m * ldb;
        forward_solve_small(L, N, lda, col, 1);
    }
}

/* ── Cholesky inverse (for gradient computation) ────────────── */

/**
 * Compute K^{-1} from Cholesky factor L, in-place.
 * L is overwritten with the full symmetric inverse.
 * Returns 0 on success.
 */
static inline int
chol_inverse_small(double *L, int N, int lda)
{
    /* Step 1: Invert L in-place (lower triangular inverse) */
    for (int j = 0; j < N; j++) {
        L[j + (size_t)j * lda] = 1.0 / L[j + (size_t)j * lda];
        for (int i = j + 1; i < N; i++) {
            double s = 0.0;
            for (int k = j; k < i; k++) {
                s -= L[i + (size_t)k * lda] * L[k + (size_t)j * lda];
            }
            L[i + (size_t)j * lda] = s / L[i + (size_t)i * lda];
        }
    }

    /* Step 2: K^{-1} = L^{-T} L^{-1} = (L^{-1})' (L^{-1})
     * Compute L_inv' @ L_inv and store as full symmetric matrix */
    /* Build into a temp or in-place. For in-place:
     * K_inv[i,j] = sum_k L_inv[k,i] * L_inv[k,j]  for k >= max(i,j)
     * Since L_inv is lower triangular, L_inv[k,i] = 0 for k < i */
    for (int i = 0; i < N; i++) {
        for (int j = 0; j <= i; j++) {
            double s = 0.0;
            for (int k = i; k < N; k++) {
                s += L[k + (size_t)i * lda] * L[k + (size_t)j * lda];
            }
            L[i + (size_t)j * lda] = s;
            L[j + (size_t)i * lda] = s;  /* symmetrize */
        }
    }

    return 0;
}

/* ── Matrix-vector: y = A' x (transpose) ────────────────────── */

static inline void
matvec_t_small(const double *A, int N, int M, int lda,
               const double *x, double *y)
{
    /* y[j] = sum_i A[i,j] * x[i] for each column j */
    for (int j = 0; j < M; j++) {
        const double *col = A + (size_t)j * lda;
        y[j] = simd_dot(col, x, N);
    }
}

#endif /* LINALG_SMALL_H */
