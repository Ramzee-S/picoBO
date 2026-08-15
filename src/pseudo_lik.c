/* pseudo_lik.c — LOO pseudo-likelihood fitting objective for picoBO
 *
 * Negative LOO log predictive probability (Rasmussen & Williams 5.4.2):
 *
 *   -LPL = sum_i [ -0.5*log(A_ii) + alpha_i^2/(2*A_ii) + 0.5*log(2*pi) ]
 *
 * with A = (K + sigma_n^2 I)^{-1} and alpha = A y. The same theta priors as
 * the LML objective are added so bounds/prior behavior matches GP_OBJ_LML.
 *
 * Gradient (R&W eq. 5.13, Z_j = A dK/dtheta_j):
 *
 *   d(LPL)/dtheta_j = sum_i [ alpha_i (Z_j alpha)_i
 *                             - 0.5*(1 + alpha_i^2/A_ii) * (Z_j A)_ii ] / A_ii
 *
 * Cost per evaluation: one Cholesky + dpotri, then one N x N gemm PER
 * LENGTHSCALE parameter (irreducible — R&W 5.4.2). The signal-variance and
 * noise components are gemm-free via A*K = I - sigma_n^2 A, so isotropic /
 * grouped ARD stays close to LML cost while full ARD at large D is a
 * deliberate slow mode.
 *
 * Workspace: work_NN holds K then L then A; model->L (first N*N, stride N)
 * saves the noise-free K for derivative matrices (same trick as
 * compute_lml_and_grad). alpha lives in work_N.
 */

#include "picobo_internal.h"

/* ── Shared prologue: theta install + K build + factorize + A ────────
 * On success work_NN = A (full symmetric), work_N = alpha, and (if save_K)
 * model->L (stride N) holds the noise-free K. Returns 0, or -1 on failure.
 */
static int
lpl_prepare(gp_model_t* model, const double* theta, int save_K)
{
    const int N       = model->N;
    const int N_alloc = model->N_alloc;
    const int n_theta = model->n_theta;

    memcpy(model->theta, theta, (size_t)n_theta * sizeof(double));
    picobo_precompute_inv_ls2(model);

    if (model->learn_noise) {
        double log_noise = theta[n_theta - 1];
        model->noise_var = exp(2.0 * log_noise);
        if (model->noise_var < 1e-10) model->noise_var = 1e-10;
    }

    kernel_matrix(model, model->X, N, N_alloc,
                  model->X, N, N_alloc,
                  1, model->work_NN, N);

    if (save_K)
        memcpy(model->L, model->work_NN, (size_t)N * (size_t)N * sizeof(double));

    for (int i = 0; i < N; i++)
        model->work_NN[i + (size_t)i * N] += gp_noise_diag(model, i);

    if (cholesky_factorize(model->work_NN, N, 0) != 0) {
        kernel_matrix(model, model->X, N, N_alloc,
                      model->X, N, N_alloc,
                      1, model->work_NN, N);
        if (save_K)
            memcpy(model->L, model->work_NN,
                   (size_t)N * (size_t)N * sizeof(double));
        for (int i = 0; i < N; i++)
            model->work_NN[i + (size_t)i * N] += gp_noise_diag(model, i);
        if (cholesky_factorize(model->work_NN, N, 1e-6) != 0)
            return -1;
    }

    memcpy(model->work_N, model->y, (size_t)N * sizeof(double));
    cholesky_solve(model->work_NN, N, model->work_N, 1);

    if (cholesky_inverse(model->work_NN, N) != 0)
        return -1;

    return 0;
}

/* Value from A diag + alpha; returns 1e20 on non-positive diagonal. */
static double
lpl_value(const gp_model_t* model)
{
    const int N = model->N;
    const double* A     = model->work_NN;
    const double* alpha = model->work_N;

    double nlpl = 0.0;
    for (int i = 0; i < N; i++) {
        double Aii = A[i + (size_t)i * N];
        if (Aii <= 0.0)
            return 1e20;
        nlpl += -0.5 * log(Aii)
              + 0.5 * alpha[i] * alpha[i] / Aii
              + 0.5 * log(2.0 * M_PI);
    }
    return nlpl;
}

/* Same theta priors as the LML objective (likelihood.c). */
static double
lpl_prior_value(const gp_model_t* model, const double* theta)
{
    const int n_theta = model->n_theta;
    double v = 0.0;

    int n_kern = n_theta - model->learn_noise;
    if (model->has_prior && model->prior_mean && model->prior_var) {
        for (int j = 0; j < n_kern; j++) {
            double diff = theta[j] - model->prior_mean[j];
            v += 0.5 * diff * diff / model->prior_var[j];
        }
    }
    if (model->learn_noise) {
        double log_nv = 2.0 * theta[n_theta - 1];
        v += 0.5 * (log_nv + 6.0) * (log_nv + 6.0) / 2.25;
    }
    return v;
}

static void
lpl_prior_grad(const gp_model_t* model, const double* theta, double* grad_out)
{
    const int n_theta = model->n_theta;

    int n_kern = n_theta - model->learn_noise;
    if (model->has_prior && model->prior_mean && model->prior_var) {
        for (int j = 0; j < n_kern; j++)
            grad_out[j] += (theta[j] - model->prior_mean[j])
                         / model->prior_var[j];
    }
    if (model->learn_noise) {
        double log_nv = 2.0 * theta[n_theta - 1];
        grad_out[n_theta - 1] += 2.0 * (log_nv + 6.0) / 2.25;
    }
}

/* ── compute_lpl ─────────────────────────────────────────────────── */
double
compute_lpl(gp_model_t* model, const double* theta)
{
    if (lpl_prepare(model, theta, 0) != 0)
        return 1e20;

    double nlpl = lpl_value(model);
    if (nlpl >= 1e20)
        return 1e20;

    return nlpl + lpl_prior_value(model, theta);
}

/* ── compute_lpl_and_grad ────────────────────────────────────────── */
double
compute_lpl_and_grad(gp_model_t* model,
                     const double* theta, double* grad_out)
{
    const int N       = model->N;
    const int N_alloc = model->N_alloc;
    const int n_theta = model->n_theta;
    const int sv_idx  = gp_sv_index(model);
    const int n_ls    = sv_idx;
    const int one     = 1;
    const double d_one = 1.0, d_zero = 0.0;

    if (!grad_out)
        return compute_lpl(model, theta);

    memset(grad_out, 0, (size_t)n_theta * sizeof(double));

    if (lpl_prepare(model, theta, 1) != 0)
        return 1e20;

    double* A     = model->work_NN;   /* full symmetric */
    double* alpha = model->work_N;

    double nlpl = lpl_value(model);
    if (nlpl >= 1e20)
        return 1e20;
    nlpl += lpl_prior_value(model, theta);

    /* Scratch: three N x N matrices + four N vectors */
    size_t NN = (size_t)N * (size_t)N;
    double* base = (double*)malloc(NN * sizeof(double));
    double* G    = (double*)malloc(NN * sizeof(double));
    double* C    = (double*)malloc(NN * sizeof(double));
    double* vecs = (double*)malloc((size_t)4 * N * sizeof(double));
    if (!base || !G || !C || !vecs) {
        free(base); free(G); free(C); free(vecs);
        return nlpl;   /* value is valid; gradient stays zero */
    }
    double* u   = vecs;           /* A alpha */
    double* t   = vecs + N;       /* G alpha */
    double* w   = vecs + 2 * N;   /* Z alpha = A G alpha */
    double* rn2 = vecs + 3 * N;   /* row norms ||a_i||^2 = [A^2]_ii */

    dgemv_("N", &N, &N, &d_one, A, &N, alpha, &one, &d_zero, u, &one);
    for (int i = 0; i < N; i++)
        rn2[i] = ddot_(&N, A + (size_t)i * N, &one, A + (size_t)i * N, &one);

    /* Radial prefactor for dK/d(log ls_p); model->L holds noise-free K */
    kernel_grad_base(model, model->X, N, N_alloc, model->L, N, base, N);

    /* Lengthscale parameters: one gemm each (R&W 5.4.2 cost) */
    for (int p = 0; p < n_ls; p++) {
        kernel_grad_matrix_ls(model, model->X, N, N_alloc, base, N, p, G, N);

        /* C = G A, so (Z_p A)_ii = [A G A]_ii = dot(A(:,i), C(:,i)) */
        dgemm_("N", "N", &N, &N, &N, &d_one, G, &N, A, &N, &d_zero, C, &N);
        dgemv_("N", &N, &N, &d_one, G, &N, alpha, &one, &d_zero, t, &one);
        dgemv_("N", &N, &N, &d_one, A, &N, t, &one, &d_zero, w, &one);

        double acc = 0.0;
        for (int i = 0; i < N; i++) {
            double Aii = A[i + (size_t)i * N];
            double s_i = ddot_(&N, A + (size_t)i * N, &one,
                               C + (size_t)i * N, &one);
            acc += (alpha[i] * w[i]
                    - 0.5 * (1.0 + alpha[i] * alpha[i] / Aii) * s_i) / Aii;
        }
        grad_out[p] = -acc;
    }

    /* Signal variance: dK/d(log sv) = K_nf, and A K_nf = I - sigma_n^2 A,
     * so (Z alpha)_i = alpha_i - sigma_n^2 u_i and
     * (Z A)_ii = A_ii - sigma_n^2 ||a_i||^2 — no gemm. */
    {
        const double nv = model->noise_var;
        double acc = 0.0;
        if (!model->use_fixed_noise) {
            for (int i = 0; i < N; i++) {
                double Aii = A[i + (size_t)i * N];
                double w_i = alpha[i] - nv * u[i];
                double s_i = Aii - nv * rn2[i];
                acc += (alpha[i] * w_i
                        - 0.5 * (1.0 + alpha[i] * alpha[i] / Aii) * s_i) / Aii;
            }
        } else {
            /* Per-point diagonal ν_j = σn² + f_j: A K_nf = I - A diag(ν),
             * so the scalar shortcut generalizes to weighted column sums
             * (u and rn2 cannot be reused — the weights vary per column). */
            for (int i = 0; i < N; i++) {
                double Aii = A[i + (size_t)i * N];
                double wsum = 0.0, ssum = 0.0;
                for (int j = 0; j < N; j++) {
                    double Aij  = A[i + (size_t)j * N];
                    double nu_j = nv + model->fixed_noise[j];
                    wsum += Aij * nu_j * alpha[j];
                    ssum += Aij * Aij * nu_j;
                }
                double w_i = alpha[i] - wsum;
                double s_i = Aii - ssum;
                acc += (alpha[i] * w_i
                        - 0.5 * (1.0 + alpha[i] * alpha[i] / Aii) * s_i) / Aii;
            }
        }
        grad_out[sv_idx] = -acc;
    }

    /* Noise: dK/d(log sigma_n) = 2 sigma_n^2 I, Z = 2 sigma_n^2 A. */
    if (model->learn_noise) {
        const double c2 = 2.0 * model->noise_var;
        double acc = 0.0;
        for (int i = 0; i < N; i++) {
            double Aii = A[i + (size_t)i * N];
            acc += (alpha[i] * c2 * u[i]
                    - 0.5 * (1.0 + alpha[i] * alpha[i] / Aii)
                          * c2 * rn2[i]) / Aii;
        }
        grad_out[n_theta - 1] = -acc;
    }

    lpl_prior_grad(model, theta, grad_out);

    free(base); free(G); free(C); free(vecs);
    return nlpl;
}
