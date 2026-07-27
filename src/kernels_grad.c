/* kernels_grad.c --- Kernel gradient computation for picoBO
 *
 * Computes the gradient of the negative log marginal likelihood (LML) with
 * respect to hyperparameters theta, via the kernel derivative contribution:
 *
 *   grad_out[j] = -0.5 * trace(Q @ dK/dtheta_j)
 *               = -0.5 * sum_{i,k} Q[i+k*ldq] * dK_j[i+k*ldk]
 *
 * where Q = alpha*alpha' - K_inv is precomputed by the caller.
 *
 * Hyperparameter layout (all in log space):
 *   Isotropic:  theta = [log(ls), log(signal_var)]                 n_theta = 2
 *   Grouped:    theta = [log(ls_0), ..., log(ls_{G-1}), log(sv)]   n_theta = G+1
 *   Full ARD:   theta = [log(ls_0), ..., log(ls_{D-1}), log(sv)]   n_theta = D+1
 *
 * All matrices are column-major with explicit leading dimensions:
 *   X[i + d*lda_X], K[i + j*ldk], Q[i + j*ldq].
 */

#include "picobo_internal.h"

/* ----------------------------------------------------------------------- */

static const double SQRT3 = 1.7320508075688772;
static const double SQRT5 = 2.2360679774997898;

/* Map input dimension d to its theta index (lengthscale parameter). */
static inline int
dim_to_theta(const gp_model_t* model, int d)
{
    switch (model->ard_mode) {
    case GP_ARD_ISOTROPIC:
        return 0;
    case GP_ARD_GROUPED:
        return model->dim_to_group[d];
    case GP_ARD_FULL:
        return d;
    default:
        return 0;
    }
}

/* ----------------------------------------------------------------------- */
/* RBF kernel gradient accumulation. */
static void
grad_rbf(const gp_model_t* restrict model,
         const double* restrict X, int N, int lda_X,
         const double* restrict K, int ldk,
         const double* restrict Q, int ldq,
         double* restrict grad_out)
{
    const int D = model->D;
    const int sv_idx = gp_sv_index(model);
    const int n_ls = sv_idx;  /* number of lengthscale params */
    const double* restrict inv_ls2 = model->inv_ls2;

    /* Accumulate lengthscale gradients and signal variance gradient. */
    double grad_sv = 0.0;

    /* Temporary per-pair lengthscale contributions. */
    double ls_buf[PICOBO_MAX_DIM];

    /* Exploit symmetry: loop over lower triangle, double off-diagonal. */
    for (int j = 0; j < N; j++) {
        /* Diagonal: i == j => all deltas are 0, so no lengthscale gradient.
         * Signal variance gradient gets K[j,j]. */
        grad_sv += Q[j + j * ldq] * K[j + j * ldk];

        for (int i = j + 1; i < N; i++) {
            double Qij = Q[i + j * ldq];
            double Kij = K[i + j * ldk];
            double QK2 = 2.0 * Qij * Kij;  /* factor of 2 for symmetry */

            /* Also accumulate signal variance contribution (off-diag x2). */
            grad_sv += QK2;

            /* Per-dimension squared difference * inv_ls2, grouped into
             * the correct theta bucket. */
            memset(ls_buf, 0, (size_t)n_ls * sizeof(double));
            for (int d = 0; d < D; d++) {
                double diff = X[i + d * lda_X] - X[j + d * lda_X];
                double contrib = diff * diff * inv_ls2[d];
                ls_buf[dim_to_theta(model, d)] += contrib;
            }

            for (int p = 0; p < n_ls; p++) {
                grad_out[p] += QK2 * ls_buf[p];
            }
        }
    }

    /* Finalize: apply the -0.5 factor to all lengthscale grads. */
    for (int p = 0; p < n_ls; p++) {
        grad_out[p] *= -0.5;
    }

    /* Signal variance: dK/d(log sv) = K[i,j], so
     * grad[sv_idx] = -0.5 * sum_ij Q_ij * K_ij. */
    grad_out[sv_idx] = -0.5 * grad_sv;
}

/* ----------------------------------------------------------------------- */
/* Matern 5/2 kernel gradient accumulation. */
static void
grad_matern52(const gp_model_t* restrict model,
              const double* restrict X, int N, int lda_X,
              const double* restrict K, int ldk,
              const double* restrict Q, int ldq,
              double* restrict grad_out)
{
    const int D = model->D;
    const int sv_idx = gp_sv_index(model);
    const int n_ls = sv_idx;
    const double* restrict inv_ls2 = model->inv_ls2;
    const double sv = model->signal_var;

    double grad_sv = 0.0;
    double ls_buf[PICOBO_MAX_DIM];

    for (int j = 0; j < N; j++) {
        /* Diagonal: r = 0, derivative w.r.t. lengthscales is 0. */
        grad_sv += Q[j + j * ldq] * K[j + j * ldk];

        for (int i = j + 1; i < N; i++) {
            double Qij = Q[i + j * ldq];

            /* Signal variance: dK/d(log sv) = K[i,j]. */
            grad_sv += 2.0 * Qij * K[i + j * ldk];

            /* Compute r^2 and per-group lengthscale contributions. */
            double r2 = 0.0;
            memset(ls_buf, 0, (size_t)n_ls * sizeof(double));
            for (int d = 0; d < D; d++) {
                double diff = X[i + d * lda_X] - X[j + d * lda_X];
                double c = diff * diff * inv_ls2[d];
                r2 += c;
                ls_buf[dim_to_theta(model, d)] += c;
            }

            double r = sqrt(r2);
            double s5r = SQRT5 * r;
            double base = sv * (5.0 / 3.0) * (1.0 + s5r) * exp(-s5r);

            /* Factor of 2 for off-diagonal symmetry. */
            double coeff = 2.0 * Qij * base;

            for (int p = 0; p < n_ls; p++) {
                grad_out[p] += coeff * ls_buf[p];
            }
        }
    }

    for (int p = 0; p < n_ls; p++) {
        grad_out[p] *= -0.5;
    }
    grad_out[sv_idx] = -0.5 * grad_sv;
}

/* ----------------------------------------------------------------------- */
/* Matern 3/2 kernel gradient accumulation. */
static void
grad_matern32(const gp_model_t* restrict model,
              const double* restrict X, int N, int lda_X,
              const double* restrict K, int ldk,
              const double* restrict Q, int ldq,
              double* restrict grad_out)
{
    const int D = model->D;
    const int sv_idx = gp_sv_index(model);
    const int n_ls = sv_idx;
    const double* restrict inv_ls2 = model->inv_ls2;
    const double sv = model->signal_var;

    double grad_sv = 0.0;
    double ls_buf[PICOBO_MAX_DIM];

    for (int j = 0; j < N; j++) {
        /* Diagonal: r = 0, no lengthscale contribution. */
        grad_sv += Q[j + j * ldq] * K[j + j * ldk];

        for (int i = j + 1; i < N; i++) {
            double Qij = Q[i + j * ldq];

            /* Signal variance. */
            grad_sv += 2.0 * Qij * K[i + j * ldk];

            /* Compute r^2 and per-group contributions. */
            double r2 = 0.0;
            memset(ls_buf, 0, (size_t)n_ls * sizeof(double));
            for (int d = 0; d < D; d++) {
                double diff = X[i + d * lda_X] - X[j + d * lda_X];
                double c = diff * diff * inv_ls2[d];
                r2 += c;
                ls_buf[dim_to_theta(model, d)] += c;
            }

            double r = sqrt(r2);
            double s3r = SQRT3 * r;
            double base = 3.0 * sv * exp(-s3r);

            /* Factor of 2 for off-diagonal symmetry. */
            double coeff = 2.0 * Qij * base;

            for (int p = 0; p < n_ls; p++) {
                grad_out[p] += coeff * ls_buf[p];
            }
        }
    }

    for (int p = 0; p < n_ls; p++) {
        grad_out[p] *= -0.5;
    }
    grad_out[sv_idx] = -0.5 * grad_sv;
}

/* ----------------------------------------------------------------------- */
/* Public entry point.                                                      */
/* ----------------------------------------------------------------------- */

void
kernel_grad(const gp_model_t* model,
            const double* X, int N, int lda_X,
            const double* K, int ldk,
            const double* Q, int ldq,
            double* grad_out)
{
    /* Zero the output buffer. */
    memset(grad_out, 0, (size_t)model->n_theta * sizeof(double));

    switch (model->kernel) {
    case GP_KERNEL_RBF:
        grad_rbf(model, X, N, lda_X, K, ldk, Q, ldq, grad_out);
        break;
    case GP_KERNEL_MATERN_52:
        grad_matern52(model, X, N, lda_X, K, ldk, Q, ldq, grad_out);
        break;
    case GP_KERNEL_MATERN_32:
        grad_matern32(model, X, N, lda_X, K, ldk, Q, ldq, grad_out);
        break;
    default:
        /* Fallback: treat as RBF. */
        grad_rbf(model, X, N, lda_X, K, ldk, Q, ldq, grad_out);
        break;
    }
}
