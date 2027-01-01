/* predict.c — GP prediction for picoBO
 *
 * Implements posterior mean and standard deviation prediction using the
 * precomputed Cholesky factor L and weight vector alpha from gp_fit().
 *
 * Mean:  mu(x*) = k(X, x*)' @ alpha  +  y_mean
 * Var:   var(x*) = k(x*, x*) - ||L^{-1} k(X, x*)||^2
 * Std:   std(x*) = sqrt(var(x*))
 *
 * The variance computation uses dtrsm (batch triangular solve) instead
 * of per-point dtrsv, giving ~10-50x speedup for large M.
 */

#include "picobo_internal.h"
#include "simd_ops.h"

void
gp_predict(const gp_model_t* model,
           const double* X_test, int M,
           double* mean_out, double* std_out)
{
    const int N = model->N;
    const int N_alloc = model->N_alloc;

    if (!model->fitted || N == 0 || M == 0) {
        for (int m = 0; m < M; m++)
            mean_out[m] = 0.0;
        if (std_out)
            for (int m = 0; m < M; m++)
                std_out[m] = 0.0;
        return;
    }

    /* ── Normalize X_test if X-normalization is active ──────────── */
    const double* X_test_eff = X_test;
    double* X_test_norm = NULL;
    if (model->normalize_X) {
        const int D = model->D;
        X_test_norm = (double*)malloc((size_t)M * (size_t)D * sizeof(double));
        if (!X_test_norm) {
            for (int m = 0; m < M; m++) mean_out[m] = 0.0;
            if (std_out) for (int m = 0; m < M; m++) std_out[m] = 0.0;
            return;
        }
        for (int d = 0; d < D; d++) {
            for (int m = 0; m < M; m++) {
                X_test_norm[m + (size_t)d * M] =
                    (X_test[m + (size_t)d * M] - model->X_min[d])
                    / model->X_range[d];
            }
        }
        X_test_eff = X_test_norm;
    }

    /* ── Cross-kernel k_star: K(X_train, X_test), size N x M ────── */
    double* k_star = (double*)malloc((size_t)N * (size_t)M * sizeof(double));
    if (!k_star) {
        for (int m = 0; m < M; m++) mean_out[m] = 0.0;
        if (std_out) for (int m = 0; m < M; m++) std_out[m] = 0.0;
        free(X_test_norm);
        return;
    }

    kernel_cross(model, model->X, N, N_alloc,
                 X_test_eff, M, M,
                 k_star, N);

    /* ── Posterior mean: mean = k_star' @ alpha + y_mean ─────────── */
    {
        const char trans = 'T';
        const double one = 1.0, zero = 0.0;
        const int inc1 = 1;
        int n_rows = N, n_cols = M;
        dgemv_(&trans, &n_rows, &n_cols, &one, k_star, &n_rows,
               model->alpha, &inc1, &zero, mean_out, &inc1);
    }
    for (int m = 0; m < M; m++)
        mean_out[m] += model->y_mean;

    /* ── Posterior variance via batch triangular solve ─────────── */
    if (std_out) {
        const double k_self_val = kernel_self(model);

        /* V = L^{-1} @ k_star  via dtrsm (batch solve, all M RHS at once)
         *
         * We need to solve L @ V = k_star for V, where:
         *   L is N x N (lower triangular, lda = N_alloc)
         *   k_star is N x M (lda = N)
         *
         * dtrsm overwrites k_star with V in-place.
         * But L has lda=N_alloc while k_star has lda=N.
         * dtrsm requires the RHS to be a proper matrix with its own lda.
         *
         * dtrsm_('L','L','N','N', N, M, 1.0, L, N_alloc, k_star, N)
         *   side='L':  op(A) @ X = B  where A is on the Left
         *   uplo='L':  A is lower triangular
         *   transa='N': no transpose
         *   diag='N':  non-unit diagonal
         */
        {
            const double one = 1.0;
            int n = N, m = M;
            int lda = N_alloc;
            int ldb = N;  /* k_star leading dimension */
            dtrsm_("L", "L", "N", "N", &n, &m, &one,
                   model->L, &lda, k_star, &ldb);
        }
        /* k_star is now V = L^{-1} @ k_star.
         * var(x_m) = k_self - ||V[:,m]||^2 = k_self - sum_i V[i,m]^2 */

        for (int m = 0; m < M; m++) {
            const double* col = k_star + (size_t)m * N;
            double v_sq = simd_dot(col, col, N);
            double var = k_self_val - v_sq;
            std_out[m] = (var > 0.0) ? sqrt(var) : 0.0;
        }
    }

    free(k_star);
    free(X_test_norm);
}

/* ── gp_predict_prebuilt ─────────────────────────────────────────────
 * EXPERIMENTAL (screen K* cache, acq_cache.c): gp_predict from a
 * prebuilt cross-kernel K(X_train, X_test) — rows [0, N) of a buffer
 * with leading dimension ldk >= N, M columns — skipping the O(N·M·D)
 * kernel build. Bit-identity contract with gp_predict:
 *   - mean: same dgemv on the same values (lda only changes addressing,
 *     not per-column summation order);
 *   - std: rows are packed into an lda-N scratch first, so the dtrsm
 *     and column norms run argument-identical to the uncached call.
 * Returns 0, or -1 on scratch allocation failure (outputs untouched —
 * the caller must fall back to gp_predict). */
int
gp_predict_prebuilt(const gp_model_t* model, int M,
                    const double* kstar, int ldk,
                    double* mean_out, double* std_out)
{
    const int N = model->N;
    const int N_alloc = model->N_alloc;

    if (!model->fitted || N == 0 || M == 0) {
        for (int m = 0; m < M; m++)
            mean_out[m] = 0.0;
        if (std_out)
            for (int m = 0; m < M; m++)
                std_out[m] = 0.0;
        return 0;
    }
    if (ldk < N)
        return -1;

    /* ── Posterior mean: mean = k_star' @ alpha + y_mean ─────────── */
    {
        const char trans = 'T';
        const double one = 1.0, zero = 0.0;
        const int inc1 = 1;
        int n_rows = N, n_cols = M;
        int lda = ldk;
        dgemv_(&trans, &n_rows, &n_cols, &one, kstar, &lda,
               model->alpha, &inc1, &zero, mean_out, &inc1);
    }
    for (int m = 0; m < M; m++)
        mean_out[m] += model->y_mean;

    /* ── Posterior variance via batch triangular solve ─────────── */
    if (std_out) {
        const double k_self_val = kernel_self(model);

        double* V = (double*)malloc((size_t)N * (size_t)M * sizeof(double));
        if (!V)
            return -1;
        for (int m = 0; m < M; m++)
            memcpy(V + (size_t)m * N, kstar + (size_t)m * ldk,
                   (size_t)N * sizeof(double));

        {
            const double one = 1.0;
            int n = N, m = M;
            int lda = N_alloc;
            int ldb = N;
            dtrsm_("L", "L", "N", "N", &n, &m, &one,
                   model->L, &lda, V, &ldb);
        }
        for (int m = 0; m < M; m++) {
            const double* col = V + (size_t)m * N;
            double v_sq = simd_dot(col, col, N);
            double var = k_self_val - v_sq;
            std_out[m] = (var > 0.0) ? sqrt(var) : 0.0;
        }
        free(V);
    }
    return 0;
}

/* ── gp_predict_full_cov ─────────────────────────────────────────────
 * Joint posterior over M test points:
 *   mean = K_*' alpha + y_mean                       (length M)
 *   cov  = K_** - V' V,  V = L^{-1} K_*              (M x M, column-major)
 *
 * cov is the LATENT covariance (no observation noise on the diagonal),
 * consistent with gp_predict's std. This is the primitive behind joint
 * Thompson sampling and q-point (batch) acquisition functions.
 * Cost: O(N^2 M) for the triangular solve + O(N M^2) for the syrk;
 * intended for modest M (batch sizes / candidate sets), not M ~ N >> 100.
 */
void
gp_predict_full_cov(const gp_model_t* model,
                    const double* X_test, int M,
                    double* mean_out, double* cov_out)
{
    const int N = model->N;
    const int N_alloc = model->N_alloc;
    const int D = model->D;

    if (!model->fitted || N == 0 || M == 0) {
        for (int m = 0; m < M; m++) mean_out[m] = 0.0;
        if (cov_out)
            for (size_t k = 0; k < (size_t)M * M; k++) cov_out[k] = 0.0;
        return;
    }

    /* Normalize X_test if X-normalization is active */
    const double* X_test_eff = X_test;
    double* X_test_norm = NULL;
    if (model->normalize_X) {
        X_test_norm = (double*)malloc((size_t)M * (size_t)D * sizeof(double));
        if (!X_test_norm) goto fail;
        for (int d = 0; d < D; d++)
            for (int m = 0; m < M; m++)
                X_test_norm[m + (size_t)d * M] =
                    (X_test[m + (size_t)d * M] - model->X_min[d])
                    / model->X_range[d];
        X_test_eff = X_test_norm;
    }

    {
        double* k_star = (double*)malloc((size_t)N * (size_t)M * sizeof(double));
        if (!k_star) { free(X_test_norm); goto fail; }

        kernel_cross(model, model->X, N, N_alloc,
                     X_test_eff, M, M,
                     k_star, N);

        /* Posterior mean */
        {
            const char trans = 'T';
            const double one = 1.0, zero = 0.0;
            const int inc1 = 1;
            int n_rows = N, n_cols = M;
            dgemv_(&trans, &n_rows, &n_cols, &one, k_star, &n_rows,
                   model->alpha, &inc1, &zero, mean_out, &inc1);
        }
        for (int m = 0; m < M; m++)
            mean_out[m] += model->y_mean;

        if (cov_out) {
            /* Prior test covariance K_** (full symmetric fill) */
            kernel_matrix(model, X_test_eff, M, M,
                          X_test_eff, M, M,
                          1 /* symmetric */, cov_out, M);

            /* V = L^{-1} K_*  (in-place on k_star) */
            {
                const double one = 1.0;
                int n = N, m = M;
                int lda = N_alloc, ldb = N;
                dtrsm_("L", "L", "N", "N", &n, &m, &one,
                       model->L, &lda, k_star, &ldb);
            }

            /* cov = K_** - V' V  (dsyrk on lower triangle, then mirror) */
            {
                const double neg1 = -1.0, one = 1.0;
                int m = M, k = N;
                dsyrk_("L", "T", &m, &k, &neg1, k_star, &k, &one, cov_out, &m);
            }
            for (int j = 0; j < M; j++)
                for (int i = j + 1; i < M; i++)
                    cov_out[j + (size_t)i * M] = cov_out[i + (size_t)j * M];
        }

        free(k_star);
        free(X_test_norm);
        return;
    }

fail:
    for (int m = 0; m < M; m++) mean_out[m] = 0.0;
    if (cov_out)
        for (size_t k = 0; k < (size_t)M * M; k++) cov_out[k] = 0.0;
}

void
gp_predict_mean(const gp_model_t* model,
                const double* X_test, int M,
                double* mean_out)
{
    if (!model->fitted || model->N == 0 || M == 0) {
        for (int m = 0; m < M; m++) mean_out[m] = 0.0;
        return;
    }

    /* For mean-only, we can avoid allocating the full N*M matrix
     * if M is small. For large M, use the standard path. */
    if (M <= 64) {
        /* Small M: compute cross-kernel column by column.
         * For M=1 (acquisition eval), this is the hot path.
         * Uses SIMD dot product for mean computation. */
        const int N = model->N;
        const int N_alloc = model->N_alloc;
        const int D = model->D;
        double* k_col = (double*)malloc((size_t)N * sizeof(double));
        /* Gather buffer for single training point (contiguous for SIMD) */
        double x_test_buf[PICOBO_MAX_DIM];
        double x_train_buf[PICOBO_MAX_DIM];
        if (!k_col) { for (int m = 0; m < M; m++) mean_out[m] = 0.0; return; }

        for (int m = 0; m < M; m++) {
            /* Gather test point into contiguous buffer */
            for (int d = 0; d < D; d++) {
                double x_test_d = X_test[m + (size_t)d * M];
                if (model->normalize_X)
                    x_test_d = (x_test_d - model->X_min[d])
                             / model->X_range[d];
                x_test_buf[d] = x_test_d;
            }

            /* Compute kernel vector */
            for (int i = 0; i < N; i++) {
                /* Gather training point */
                for (int d = 0; d < D; d++)
                    x_train_buf[d] = model->X[i + (size_t)d * N_alloc];

                double r2 = simd_weighted_sqdist(x_train_buf, x_test_buf,
                                                  model->inv_ls2, D);
                double val;
                switch (model->kernel) {
                case GP_KERNEL_RBF:
                    val = model->signal_var * exp(-0.5 * r2);
                    break;
                case GP_KERNEL_MATERN_52: {
                    double r = sqrt(r2);
                    double s5r = 2.2360679774997898 * r;
                    val = model->signal_var * (1.0 + s5r + (5.0/3.0)*r2) * exp(-s5r);
                    break;
                }
                case GP_KERNEL_MATERN_32: {
                    double r = sqrt(r2);
                    double s3r = 1.7320508075688772 * r;
                    val = model->signal_var * (1.0 + s3r) * exp(-s3r);
                    break;
                }
                default:
                    val = model->signal_var * exp(-0.5 * r2);
                    break;
                }
                k_col[i] = val;
            }
            /* mean[m] = k_col' @ alpha  (SIMD dot product) */
            mean_out[m] = simd_dot(k_col, model->alpha, N) + model->y_mean;
        }
        free(k_col);
    } else {
        /* Large M: use full matrix path but skip std */
        gp_predict(model, X_test, M, mean_out, NULL);
    }
}
