/* cholesky.c — Cholesky factorization and related operations for picoBO
 *
 * Uses LAPACK dpotrf/dpotrs/dpotri via OpenBLAS.
 *
 * NOTE: a few OpenBLAS builds have a buggy dpotrf/dpotrs (wrong Cholesky). The
 * import-time self-check (python/picobo/_selftest.py) detects this. If it fires,
 * build against a recent OpenBLAS, e.g. -DBLAS_LIBRARIES=/path/to/libopenblas.so
 */

#include "picobo_internal.h"
#include "simd_ops.h"

/* ── cholesky_factorize ──────────────────────────────────────────────
 * In-place lower-triangular Cholesky with adaptive jitter.
 * Tight stride: lda = N.
 * Returns 0 on success, -1 on failure.
 */
int cholesky_factorize(double* A, int N, double jitter)
{
    double diag_buf[512];
    double* diag_save = (N <= 512) ? diag_buf : (double*)malloc((size_t)N * sizeof(double));
    if (!diag_save) return -1;

    for (int i = 0; i < N; i++)
        diag_save[i] = A[i + (size_t)i * N];

    double current_jitter = jitter;
    int max_tries = 7;

    for (int attempt = 0; attempt < max_tries; attempt++) {
        if (attempt > 0)
            for (int i = 0; i < N; i++)
                A[i + (size_t)i * N] = diag_save[i];

        for (int i = 0; i < N; i++)
            A[i + (size_t)i * N] += current_jitter;

        int info = 0;
        dpotrf_("L", &N, A, &N, &info);

        if (info == 0) {
            if (diag_save != diag_buf) free(diag_save);
            return 0;
        }
        if (info < 0) {
            if (diag_save != diag_buf) free(diag_save);
            return -1;
        }

        if (current_jitter == 0.0) current_jitter = 1e-10;
        else current_jitter *= 100.0;
    }

    if (diag_save != diag_buf) free(diag_save);
    return -1;
}

/* ── cholesky_factorize_lda ──────────────────────────────────────────
 * Same as cholesky_factorize but with explicit leading dimension.
 */
int cholesky_factorize_lda(double* A, int N, int lda, double jitter)
{
    double diag_buf[512];
    double* diag_save = (N <= 512) ? diag_buf : (double*)malloc((size_t)N * sizeof(double));
    if (!diag_save) return -1;

    for (int i = 0; i < N; i++)
        diag_save[i] = A[i + (size_t)i * lda];

    double current_jitter = jitter;
    int max_tries = 7;

    for (int attempt = 0; attempt < max_tries; attempt++) {
        if (attempt > 0)
            for (int i = 0; i < N; i++)
                A[i + (size_t)i * lda] = diag_save[i];

        for (int i = 0; i < N; i++)
            A[i + (size_t)i * lda] += current_jitter;

        int info = 0;
        dpotrf_("L", &N, A, &lda, &info);

        if (info == 0) {
            if (diag_save != diag_buf) free(diag_save);
            return 0;
        }
        if (info < 0) {
            if (diag_save != diag_buf) free(diag_save);
            return -1;
        }

        if (current_jitter == 0.0) current_jitter = 1e-10;
        else current_jitter *= 100.0;
    }

    if (diag_save != diag_buf) free(diag_save);
    return -1;
}

/* ── cholesky_solve ──────────────────────────────────────────────────
 * Solve L L' X = B in-place.
 */
void cholesky_solve(const double* L, int N, double* b, int nrhs)
{
    int info = 0;
    dpotrs_("L", &N, &nrhs, L, &N, b, &N, &info);
}

/* ── cholesky_inverse ────────────────────────────────────────────────
 * Compute K^{-1} in-place from Cholesky factor L.
 * Returns 0 on success, -1 on failure.
 */
int cholesky_inverse(double* L, int N)
{
    int info = 0;
    dpotri_("L", &N, L, &N, &info);
    if (info != 0) return -1;

    for (int j = 0; j < N; j++)
        for (int i = j + 1; i < N; i++)
            L[j + (size_t)i * N] = L[i + (size_t)j * N];

    return 0;
}

/* ── cholesky_rank1_update ───────────────────────────────────────────
 * Extend Cholesky factor from N_old to N_old+1.
 * Returns 0 on success, -1 if not positive definite.
 */
int cholesky_rank1_update(double* L, int N_old, int lda,
                          const double* k_cross, double k_self)
{
    if (N_old == 0) {
        if (k_self <= 0.0) return -1;
        L[0] = sqrt(k_self);
        return 0;
    }

    for (int j = 0; j < N_old; j++)
        L[N_old + (size_t)j * lda] = k_cross[j];

    int n_old = N_old;
    int inc_lda = lda;
    dtrsv_("L", "N", "N", &n_old, L, &lda, &L[N_old], &inc_lda);

    double l_sq = ddot_(&n_old, &L[N_old], &inc_lda, &L[N_old], &inc_lda);
    double diag_sq = k_self - l_sq;
    if (diag_sq <= 0.0) return -1;

    L[N_old + (size_t)N_old * lda] = sqrt(diag_sq);
    return 0;
}
