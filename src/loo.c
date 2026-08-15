/* loo.c — Leave-One-Out cross-validation diagnostics for picoBO
 *
 * Uses the closed-form LOO formulae based on the inverse kernel matrix:
 *
 *   LOO error_i  = alpha_i / K_inv_{ii}
 *   LOO var_i    = 1 / K_inv_{ii}
 *
 * where alpha = K^{-1} y_centered and K_inv = (K + sigma_n^2 I)^{-1}.
 *
 * Reference: Rasmussen & Williams (2006), Section 5.4.2.
 *
 * All matrices are column-major.
 */

#include "picobo_internal.h"

/* ── compute_K_inv ───────────────────────────────────────────────────
 * Compute and cache K_inv = (K + sigma_n^2 I)^{-1}.
 *
 * Strategy: rebuild the kernel matrix from training data, add noise to
 * the diagonal, Cholesky-factorize, then invert via dpotri.
 * K_inv is stored with tight stride N (not N_alloc).
 * model->X has leading dimension N_alloc.
 */
void
compute_K_inv(gp_model_t* model)
{
    const int N = model->N;
    const int N_alloc = model->N_alloc;

    if (model->K_inv_valid)
        return;

    /* Allocate or reallocate K_inv if needed.
     * K_inv is stored with tight stride N, so needs N*N doubles.
     * After updates, N may have grown beyond the previous allocation. */
    {
        size_t needed = (size_t)N * (size_t)N * sizeof(double);
        if (model->K_inv) {
            free(model->K_inv);
        }
        model->K_inv = (double*)malloc(needed);
        if (!model->K_inv)
            return;
    }

    /* Build kernel matrix K(X_train, X_train) into K_inv buffer.
     * model->X has stride N_alloc; K_inv uses tight stride N. */
    kernel_matrix(model, model->X, N, N_alloc,
                  model->X, N, N_alloc,
                  1, model->K_inv, N);

    /* Add noise variance to the diagonal */
    for (int i = 0; i < N; i++)
        model->K_inv[i + (size_t)i * N] += gp_noise_diag(model, i);

    /* Cholesky factorize in-place (K_inv now holds L, tight stride N) */
    if (cholesky_factorize(model->K_inv, N, 1e-10) != 0)
        return;  /* factorization failed — leave K_inv_valid = 0 */

    /* Invert via dpotri (K_inv now holds K^{-1}, full symmetric) */
    if (cholesky_inverse(model->K_inv, N) != 0)
        return;  /* inversion failed */

    model->K_inv_valid = 1;
}

/* ── gp_loo_diagnostics ──────────────────────────────────────────────
 * Compute LOO-CV diagnostics using the virtual leave-one-out formulae.
 *
 * Returns a gp_diagnostics_t with:
 *   loo_rmse       — root mean squared LOO error
 *   loo_r2         — coefficient of determination (R^2)
 *   loo_nlpd       — negative log predictive density (mean over points)
 *   loo_coverage95 — fraction of LOO errors within 1.96 * sqrt(var)
 *   loo_max_error  — maximum absolute LOO error
 *   lml            — log marginal likelihood
 *   n_theta        — number of hyperparameters
 *   ard_mode       — ARD mode enum value
 */
gp_diagnostics_t
gp_loo_diagnostics(const gp_model_t* model)
{
    gp_diagnostics_t diag;
    memset(&diag, 0, sizeof(diag));

    if (!model->fitted) {
        return diag;
    }

    const int N = model->N;

    /* Ensure K_inv is computed (cast away const — K_inv is a cache) */
    compute_K_inv((gp_model_t*)model);

    if (!model->K_inv_valid) {
        /* Could not compute K_inv — return zeros */
        return diag;
    }

    /* ── Compute LOO statistics ───────────────────────────────────── */
    double sum_sq_error = 0.0;
    double sum_sq_y     = 0.0;  /* SS_tot = sum((y_orig - mean_y)^2) = sum(y_centered^2) */
    double sum_nlpd     = 0.0;
    double max_abs_err  = 0.0;
    int    coverage_cnt = 0;

    for (int i = 0; i < N; i++) {
        double K_inv_ii = model->K_inv[i + (size_t)i * N];

        /* LOO error and variance */
        double error_i = model->alpha[i] / K_inv_ii;
        double var_i   = 1.0 / K_inv_ii;

        /* Guard against negative variance from numerical noise */
        if (var_i < 0.0)
            var_i = 1e-20;

        /* Accumulate squared error for RMSE */
        sum_sq_error += error_i * error_i;

        /* Accumulate SS_tot (using centered y) */
        sum_sq_y += model->y[i] * model->y[i];

        /* Negative log predictive density:
         * NLPD_i = 0.5 * log(2*pi*var_i) + 0.5 * error_i^2 / var_i */
        sum_nlpd += 0.5 * log(2.0 * M_PI * var_i)
                  + 0.5 * error_i * error_i / var_i;

        /* 95% coverage: |error_i| < 1.96 * sqrt(var_i) */
        double abs_err = fabs(error_i);
        if (abs_err < 1.96 * sqrt(var_i))
            coverage_cnt++;

        /* Track maximum absolute error */
        if (abs_err > max_abs_err)
            max_abs_err = abs_err;
    }

    /* ── Assemble diagnostics structure ───────────────────────────── */
    diag.loo_rmse       = sqrt(sum_sq_error / (double)N);
    diag.loo_r2         = (sum_sq_y > 0.0)
                        ? 1.0 - sum_sq_error / sum_sq_y
                        : 0.0;
    diag.loo_nlpd       = sum_nlpd / (double)N;
    diag.loo_coverage95 = (double)coverage_cnt / (double)N;
    diag.loo_max_error  = max_abs_err;
    diag.lml            = model->lml;
    diag.condition_est  = model->cond_est;
    diag.n_theta        = model->n_theta;
    diag.ard_mode       = (int)model->ard_mode;

    return diag;
}

/* ── gp_kfold_diagnostics ────────────────────────────────────────────
 * Exact k-fold CV via the block leave-one-out identity: for fold F,
 *
 *   residuals e_F = (A_FF)^{-1} alpha_F,   pred. cov Sigma_F = (A_FF)^{-1},
 *
 * with A = (K + sigma_n^2 I)^{-1}. |F| = 1 recovers the LOO formulae above.
 * Per-point metrics use the marginal variances diag(Sigma_F) so that k = N
 * reproduces gp_loo_diagnostics exactly and nlpd is comparable across k.
 */
gp_kfold_result_t
gp_kfold_diagnostics(const gp_model_t* model, int k, unsigned int seed)
{
    gp_kfold_result_t res;
    memset(&res, 0, sizeof(res));

    if (!model->fitted || model->N < 2)
        return res;

    const int N = model->N;

    if (k > N) k = N;
    if (k < 2) k = 2;

    compute_K_inv((gp_model_t*)model);
    if (!model->K_inv_valid)
        return res;

    const int max_m = (N + k - 1) / k;

    int*    idx = (int*)malloc((size_t)N * sizeof(int));
    double* S   = (double*)malloc((size_t)max_m * max_m * sizeof(double));
    double* e   = (double*)malloc((size_t)max_m * sizeof(double));
    if (!idx || !S || !e) {
        free(idx); free(S); free(e);
        return res;
    }

    /* Seeded Fisher-Yates shuffle with a local xorshift stream — must not
     * touch the library-global RNG (single-run determinism). */
    for (int i = 0; i < N; i++)
        idx[i] = i;
    {
        unsigned long s = (unsigned long)seed * 2654435761UL + 0x9E3779B9UL;
        for (int i = N - 1; i > 0; i--) {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            int j = (int)(s % (unsigned long)(i + 1));
            int tmp = idx[i]; idx[i] = idx[j]; idx[j] = tmp;
        }
    }

    double sum_sq_error   = 0.0;
    double sum_sq_y       = 0.0;
    double sum_nlpd       = 0.0;
    double sum_nlpd_joint = 0.0;
    double max_abs_err    = 0.0;
    int    coverage_cnt   = 0;
    int    scored         = 0;

    const int base_sz = N / k, rem = N % k;
    int start = 0;

    for (int f = 0; f < k; f++) {
        const int m = base_sz + (f < rem ? 1 : 0);
        if (m == 0)
            continue;

        /* Gather the A_FF sub-block and alpha_F */
        for (int b = 0; b < m; b++) {
            const int ib = idx[start + b];
            for (int a = 0; a < m; a++) {
                const int ia = idx[start + a];
                S[a + (size_t)b * m] = model->K_inv[ia + (size_t)ib * N];
            }
            e[b] = model->alpha[ib];
        }

        /* e_F = (A_FF)^{-1} alpha_F, then Sigma_F = (A_FF)^{-1} */
        if (cholesky_factorize(S, m, 1e-10) != 0) {
            start += m;
            continue;   /* near-singular fold block — skip its points */
        }

        /* log det Sigma_F = -log det A_FF from the factor diagonal */
        double logdet_A_FF = 0.0;
        for (int a = 0; a < m; a++)
            logdet_A_FF += 2.0 * log(S[a + (size_t)a * m]);

        cholesky_solve(S, m, e, 1);
        if (cholesky_inverse(S, m) != 0) {
            start += m;
            continue;
        }

        /* Joint fold NLPD: 0.5*(m log 2pi + log det Sigma_F + e' Sigma^-1 e),
         * where e' Sigma^-1 e = e' A_FF e = alpha_F' e (since A_FF e = alpha_F). */
        {
            double quad = 0.0;
            for (int a = 0; a < m; a++)
                quad += model->alpha[idx[start + a]] * e[a];
            sum_nlpd_joint += 0.5 * (m * log(2.0 * M_PI) - logdet_A_FF + quad);
        }

        for (int a = 0; a < m; a++) {
            double error_a = e[a];
            double var_a   = S[a + (size_t)a * m];
            if (var_a < 0.0)
                var_a = 1e-20;

            sum_sq_error += error_a * error_a;
            sum_sq_y     += model->y[idx[start + a]] * model->y[idx[start + a]];
            sum_nlpd     += 0.5 * log(2.0 * M_PI * var_a)
                          + 0.5 * error_a * error_a / var_a;

            double abs_err = fabs(error_a);
            if (abs_err < 1.96 * sqrt(var_a))
                coverage_cnt++;
            if (abs_err > max_abs_err)
                max_abs_err = abs_err;
        }
        scored += m;
        start += m;
    }

    free(idx); free(S); free(e);

    if (scored == 0)
        return res;

    res.rmse       = sqrt(sum_sq_error / (double)scored);
    res.r2         = (sum_sq_y > 0.0) ? 1.0 - sum_sq_error / sum_sq_y : 0.0;
    res.nlpd       = sum_nlpd / (double)scored;
    res.nlpd_joint = sum_nlpd_joint / (double)scored;
    res.coverage95 = (double)coverage_cnt / (double)scored;
    res.max_error  = max_abs_err;
    res.k          = k;
    res.n          = scored;

    return res;
}
