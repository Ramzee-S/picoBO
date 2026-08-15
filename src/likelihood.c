/* likelihood.c — Log-marginal likelihood computation for picoBO
 *
 * Workspace strategy (optimized — avoids recomputing K):
 *   - work_NN: K (tight stride N), then L after Cholesky
 *   - model->L (first N*N, stride N): saves K before Cholesky, then Q
 *   - work_N: alpha = K^{-1} y
 *   - work_N2: scratch for column norms (column sums)
 *
 * For large N (>300), compute_lml_and_grad_cg uses Conjugate Gradient:
 *   - CG for alpha = K^{-1} y                  O(N^2 * k)
 *   - Stochastic trace for tr(K^{-1} dK/dθ)    O(N^2 * k * n_probes)
 *   - Cholesky only for log|K| (unavoidable)    O(N^3 / 3)
 *   Total: O(N^3/3 + N^2*k*(1+n_probes*n_theta))
 *   vs Cholesky-only: O(2*N^3/3) — the dpotri for K^{-1} is saved.
 */

#include "picobo_internal.h"
#include "cg_solve.h"

/* ── compute_lml ─────────────────────────────────────────────────── */
double compute_lml(gp_model_t* model, const double* theta)
{
    const int N       = model->N;
    const int N_alloc = model->N_alloc;
    const int n_theta = model->n_theta;

    memcpy(model->theta, theta, (size_t)n_theta * sizeof(double));
    picobo_precompute_inv_ls2(model);

    /* When learning noise, read σn² from theta */
    if (model->learn_noise) {
        double log_noise = theta[n_theta - 1];
        model->noise_var = exp(2.0 * log_noise);
        if (model->noise_var < 1e-10) model->noise_var = 1e-10;
    }

    /* Build K in work_NN (tight stride N) */
    kernel_matrix(model, model->X, N, N_alloc,
                  model->X, N, N_alloc,
                  1, model->work_NN, N);

    for (int i = 0; i < N; i++)
        model->work_NN[i + (size_t)i * N] += gp_noise_diag(model, i);

    /* Cholesky: work_NN = L */
    if (cholesky_factorize(model->work_NN, N, 0) != 0) {
        kernel_matrix(model, model->X, N, N_alloc,
                      model->X, N, N_alloc,
                      1, model->work_NN, N);
        for (int i = 0; i < N; i++)
            model->work_NN[i + (size_t)i * N] += gp_noise_diag(model, i);
        if (cholesky_factorize(model->work_NN, N, 1e-6) != 0)
            return 1e20;
    }

    /* Solve for alpha */
    memcpy(model->work_N, model->y, (size_t)N * sizeof(double));
    cholesky_solve(model->work_NN, N, model->work_N, 1);

    /* LML = -0.5*y'alpha - sum(log(L_ii)) - N/2*log(2*pi) */
    double data_fit = 0.0;
    for (int i = 0; i < N; i++)
        data_fit += model->y[i] * model->work_N[i];
    data_fit *= -0.5;

    double log_det = 0.0;
    for (int i = 0; i < N; i++)
        log_det += log(model->work_NN[i + (size_t)i * N]);

    double nlml = -(data_fit - log_det - 0.5 * N * log(2.0 * M_PI));

    /* Kernel prior (excludes noise dimension) */
    {
        int n_kern = n_theta - model->learn_noise;
        if (model->has_prior && model->prior_mean && model->prior_var) {
            for (int j = 0; j < n_kern; j++) {
                double diff = theta[j] - model->prior_mean[j];
                nlml += 0.5 * diff * diff / model->prior_var[j];
            }
        }
    }

    /* LogNormal(-4,1) prior on σn² (always active when learn_noise) */
    if (model->learn_noise) {
        double log_nv = 2.0 * theta[n_theta - 1]; /* log(σn²) */
        nlml += 0.5 * (log_nv + 6.0) * (log_nv + 6.0) / 2.25;
    }

    return nlml;
}

/* ── compute_lml_and_grad ────────────────────────────────────────
 *
 * Optimized: saves K before Cholesky to avoid recomputing it.
 * Uses model->L (first N*N with stride N) as K-save buffer, then Q.
 */
double compute_lml_and_grad(gp_model_t* model,
                            const double* theta, double* grad_out)
{
    const int N       = model->N;
    const int N_alloc = model->N_alloc;
    const int n_theta = model->n_theta;

    memcpy(model->theta, theta, (size_t)n_theta * sizeof(double));
    picobo_precompute_inv_ls2(model);

    /* When learning noise, read σn² from theta */
    if (model->learn_noise) {
        double log_noise = theta[n_theta - 1];
        model->noise_var = exp(2.0 * log_noise);
        if (model->noise_var < 1e-10) model->noise_var = 1e-10;
    }

    /* 1. Build K in work_NN (tight stride N) */
    kernel_matrix(model, model->X, N, N_alloc,
                  model->X, N, N_alloc,
                  1, model->work_NN, N);

    /* 2. Save K before we add noise and factorize (if gradient needed) */
    if (grad_out) {
        /* Save K (without noise) into model->L (stride N, first N*N) */
        memcpy(model->L, model->work_NN, (size_t)N * (size_t)N * sizeof(double));
    }

    /* 3. Add noise and Cholesky */
    for (int i = 0; i < N; i++)
        model->work_NN[i + (size_t)i * N] += gp_noise_diag(model, i);

    if (cholesky_factorize(model->work_NN, N, 0) != 0) {
        /* Rebuild K, add noise+jitter, retry */
        kernel_matrix(model, model->X, N, N_alloc,
                      model->X, N, N_alloc,
                      1, model->work_NN, N);
        if (grad_out)
            memcpy(model->L, model->work_NN, (size_t)N * (size_t)N * sizeof(double));
        for (int i = 0; i < N; i++)
            model->work_NN[i + (size_t)i * N] += gp_noise_diag(model, i);
        if (cholesky_factorize(model->work_NN, N, 1e-6) != 0) {
            if (grad_out)
                for (int j = 0; j < n_theta; j++) grad_out[j] = 0.0;
            return 1e20;
        }
    }

    /* 4. Solve for alpha */
    memcpy(model->work_N, model->y, (size_t)N * sizeof(double));
    cholesky_solve(model->work_NN, N, model->work_N, 1);

    /* 5. LML */
    double data_fit = 0.0;
    for (int i = 0; i < N; i++)
        data_fit += model->y[i] * model->work_N[i];
    data_fit *= -0.5;

    double log_det = 0.0;
    for (int i = 0; i < N; i++)
        log_det += log(model->work_NN[i + (size_t)i * N]);

    double nlml = -(data_fit - log_det - 0.5 * N * log(2.0 * M_PI));

    /* Kernel prior (excludes noise dimension) */
    {
        int n_kern = n_theta - model->learn_noise;
        if (model->has_prior && model->prior_mean && model->prior_var) {
            for (int j = 0; j < n_kern; j++) {
                double diff = theta[j] - model->prior_mean[j];
                nlml += 0.5 * diff * diff / model->prior_var[j];
            }
        }
    }

    /* LogNormal(-4,1) prior on σn² */
    if (model->learn_noise) {
        double log_nv = 2.0 * theta[n_theta - 1];
        nlml += 0.5 * (log_nv + 6.0) * (log_nv + 6.0) / 2.25;
    }

    /* 6. Gradient */
    if (grad_out) {
        /* K_inv from L (dpotri in-place on work_NN) */
        if (cholesky_inverse(model->work_NN, N) != 0) {
            for (int j = 0; j < n_theta; j++) grad_out[j] = 0.0;
            return nlml;
        }
        /* work_NN = K_inv */

        /* Build Q into work_NN (overwriting K_inv): Q = alpha*alpha' - K_inv */
        for (int j = 0; j < N; j++) {
            for (int i = 0; i < N; i++) {
                model->work_NN[i + (size_t)j * N] =
                    model->work_N[i] * model->work_N[j]
                    - model->work_NN[i + (size_t)j * N];
            }
        }
        /* work_NN = Q, model->L (first N*N, stride N) = K */

        kernel_grad(model, model->X, N, N_alloc,
                    model->L, N,       /* K (no noise) */
                    model->work_NN, N, /* Q */
                    grad_out);

        /* Noise gradient: ∂NLML/∂(log σn) = -σn² · tr(Q) */
        if (model->learn_noise) {
            double trQ = 0.0;
            for (int i = 0; i < N; i++)
                trQ += model->work_NN[i + (size_t)i * N];
            grad_out[n_theta - 1] = -model->noise_var * trQ;
        }

        /* Kernel prior gradient (excludes noise) */
        {
            int n_kern = n_theta - model->learn_noise;
            if (model->has_prior && model->prior_mean && model->prior_var) {
                for (int j = 0; j < n_kern; j++) {
                    grad_out[j] += (theta[j] - model->prior_mean[j])
                                 / model->prior_var[j];
                }
            }
        }

        /* Noise prior gradient: d/d(log σn) [0.5*(2·log σn + 4)²] = 2*(2·log σn + 4) */
        if (model->learn_noise) {
            double log_nv = 2.0 * theta[n_theta - 1];
            grad_out[n_theta - 1] += 2.0 * (log_nv + 6.0) / 2.25;
        }
    }

    return nlml;
}


/* ── compute_lml_and_grad_cg ────────────────────────────────────────
 *
 * Hybrid Cholesky+CG for large N:
 * - Cholesky for log|K| (O(N^3/3), unavoidable)
 * - CG for alpha = K^{-1}y (O(N^2*k), replaces Cholesky solve)
 * - Hutchinson + CG for trace(K^{-1} dK/dθ) per gradient component
 *
 * Skips the O(N^3/3) dpotri call entirely.
 * Net saving: ~30-40% at N>=300 when dpotri is the bottleneck.
 */
double compute_lml_and_grad_cg(gp_model_t* model,
                                const double* theta, double* grad_out)
{
    const int N        = model->N;
    const int N_alloc  = model->N_alloc;
    const int n_theta  = model->n_theta;
    const int n_probes = 10;
    const int cg_max   = N < 500 ? N : 500;
    const double cg_tol = 1e-8;
    const int one = 1;

    memcpy(model->theta, theta, (size_t)n_theta * sizeof(double));
    picobo_precompute_inv_ls2(model);

    /* When learning noise, read σn² from theta */
    if (model->learn_noise) {
        double log_noise = theta[n_theta - 1];
        model->noise_var = exp(2.0 * log_noise);
        if (model->noise_var < 1e-10) model->noise_var = 1e-10;
    }

    /* Build K in work_NN */
    kernel_matrix(model, model->X, N, N_alloc,
                  model->X, N, N_alloc,
                  1, model->work_NN, N);

    if (grad_out)
        memcpy(model->L, model->work_NN, (size_t)N * (size_t)N * sizeof(double));

    /* Add noise */
    for (int i = 0; i < N; i++)
        model->work_NN[i + (size_t)i * N] += gp_noise_diag(model, i);

    /* Cholesky for log|K| only — use a temporary copy */
    double* L_tmp = (double*)malloc((size_t)N * (size_t)N * sizeof(double));
    if (!L_tmp) return 1e20;
    memcpy(L_tmp, model->work_NN, (size_t)N * (size_t)N * sizeof(double));

    if (cholesky_factorize(L_tmp, N, 0) != 0) {
        memcpy(L_tmp, model->work_NN, (size_t)N * (size_t)N * sizeof(double));
        if (cholesky_factorize(L_tmp, N, 1e-6) != 0) {
            free(L_tmp);
            if (grad_out)
                for (int j = 0; j < n_theta; j++) grad_out[j] = 0.0;
            return 1e20;
        }
    }

    double log_det = 0.0;
    for (int i = 0; i < N; i++)
        log_det += log(L_tmp[i + (size_t)i * N]);
    free(L_tmp);

    /* CG workspace */
    double* r  = (double*)malloc((size_t)N * sizeof(double));
    double* p  = (double*)malloc((size_t)N * sizeof(double));
    double* Ap = (double*)malloc((size_t)N * sizeof(double));
    if (!r || !p || !Ap) { free(r); free(p); free(Ap); return 1e20; }

    /* Alpha via CG */
    cg_solve(model->work_NN, N, model->y, model->work_N,
             r, p, Ap, cg_max, cg_tol);

    /* NLL */
    double data_fit = 0.0;
    for (int i = 0; i < N; i++)
        data_fit += model->y[i] * model->work_N[i];
    data_fit *= -0.5;

    double nlml = -(data_fit - log_det - 0.5 * N * log(2.0 * M_PI));

    /* Kernel prior (excludes noise) */
    {
        int n_kern = n_theta - model->learn_noise;
        if (model->has_prior && model->prior_mean && model->prior_var) {
            for (int j = 0; j < n_kern; j++) {
                double diff = theta[j] - model->prior_mean[j];
                nlml += 0.5 * diff * diff / model->prior_var[j];
            }
        }
    }

    /* LogNormal(-4,1) prior on σn² */
    if (model->learn_noise) {
        double log_nv = 2.0 * theta[n_theta - 1];
        nlml += 0.5 * (log_nv + 6.0) * (log_nv + 6.0) / 2.25;
    }

    /* Gradient */
    if (grad_out) {
        /* Term 1: 0.5 * alpha^T dK/dθ_k alpha — use kernel_grad with Q=alpha*alpha^T */
        double* Q_alpha = (double*)malloc((size_t)N * (size_t)N * sizeof(double));
        if (!Q_alpha) {
            for (int j = 0; j < n_theta; j++) grad_out[j] = 0.0;
            free(r); free(p); free(Ap);
            return nlml;
        }
        for (int j = 0; j < N; j++)
            for (int i = 0; i < N; i++)
                Q_alpha[i + (size_t)j * N] = model->work_N[i] * model->work_N[j];

        kernel_grad(model, model->X, N, N_alloc,
                    model->L, N,   /* K (no noise) */
                    Q_alpha, N,     /* Q = alpha*alpha^T */
                    grad_out);

        /* Noise data-fit term: -σn² · ||α||² */
        if (model->learn_noise) {
            double alpha_sq = 0.0;
            for (int i = 0; i < N; i++)
                alpha_sq += model->work_N[i] * model->work_N[i];
            grad_out[n_theta - 1] = -model->noise_var * alpha_sq;
        }

        /* Term 2: subtract 0.5 * tr(K_n^{-1} dK/dθ_k) via Hutchinson + CG */
        double* gt_buf = (double*)calloc((size_t)n_theta, sizeof(double));
        double* gt_one = (double*)malloc((size_t)n_theta * sizeof(double));
        double* z_vec  = (double*)malloc((size_t)N * sizeof(double));
        double* x_vec  = (double*)malloc((size_t)N * sizeof(double));

        if (gt_buf && gt_one && z_vec && x_vec) {
            unsigned long rng = 67890UL;
            for (int s = 0; s < n_probes; s++) {
                /* Rademacher probe */
                for (int i = 0; i < N; i++) {
                    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                    z_vec[i] = (rng & 1) ? 1.0 : -1.0;
                }

                /* Solve K_n x = z */
                cg_solve(model->work_NN, N, z_vec, x_vec,
                         r, p, Ap, cg_max, cg_tol);

                /* Build Q_probe = z * x^T in Q_alpha buffer (reuse) */
                for (int j = 0; j < N; j++)
                    for (int i = 0; i < N; i++)
                        Q_alpha[i + (size_t)j * N] = z_vec[i] * x_vec[j];

                kernel_grad(model, model->X, N, N_alloc,
                            model->L, N,
                            Q_alpha, N,
                            gt_one);

                /* Noise Hutchinson term: -σn² · z^T x */
                if (model->learn_noise) {
                    double zx = 0.0;
                    for (int i = 0; i < N; i++)
                        zx += z_vec[i] * x_vec[i];
                    gt_one[n_theta - 1] = -model->noise_var * zx;
                }

                for (int k = 0; k < n_theta; k++)
                    gt_buf[k] += gt_one[k];
            }

            for (int k = 0; k < n_theta; k++)
                grad_out[k] -= gt_buf[k] / n_probes;
        }

        free(gt_buf); free(gt_one); free(z_vec); free(x_vec);
        free(Q_alpha);

        /* Kernel prior gradient (excludes noise) */
        {
            int n_kern = n_theta - model->learn_noise;
            if (model->has_prior && model->prior_mean && model->prior_var) {
                for (int k = 0; k < n_kern; k++)
                    grad_out[k] += (theta[k] - model->prior_mean[k])
                                 / model->prior_var[k];
            }
        }

        /* Noise prior gradient */
        if (model->learn_noise) {
            double log_nv = 2.0 * theta[n_theta - 1];
            grad_out[n_theta - 1] += 2.0 * (log_nv + 6.0) / 2.25;
        }
    }

    free(r); free(p); free(Ap);
    return nlml;
}
