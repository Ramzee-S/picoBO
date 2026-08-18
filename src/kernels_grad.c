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
#include "simd_ops.h"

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
/* SIMD pair loop, all kernels and ARD modes (gathered contiguous rows).
 *
 * Accumulates the PER-DIMENSION lengthscale gradient
 *
 *   acc[d] = sum_{i>j} coeff(i,j) * (x_id - x_jd)^2 * inv_ls2[d]
 *
 * and folds acc into theta buckets once at the end — valid because the
 * bucket sum commutes with the pair sum. This removes the per-pair
 * ls_buf memset and the per-element dim_to_theta switch of the scalar
 * path, and makes the O(N^2·D) inner loop SIMD over contiguous rows
 * (the same layout trick as kernel_matrix_generic in kernels.c).
 * coeff(i,j) folds in the factor 2 for off-diagonal symmetry:
 *   RBF:        2 * Q_ij * K_ij
 *   Matern 5/2: 2 * Q_ij * sv * (5/3) * (1 + sqrt5·r) * exp(-sqrt5·r)
 *   Matern 3/2: 2 * Q_ij * 3 * sv * exp(-sqrt3·r)
 * (diagonal pairs contribute no lengthscale gradient: all diffs are 0). */
static void
grad_pairs_simd(const gp_model_t* restrict model,
                const double* restrict Xr, int N,
                const double* restrict K, int ldk,
                const double* restrict Q, int ldq,
                double* restrict grad_out)
{
    const int D = model->D;
    const int sv_idx = gp_sv_index(model);
    const int n_ls = sv_idx;
    const double* restrict inv_ls2 = model->inv_ls2;
    const double sv = model->signal_var;
    const gp_kernel_t kern = model->kernel;

    double acc[PICOBO_MAX_DIM];
    memset(acc, 0, (size_t)D * sizeof(double));
    double grad_sv = 0.0;

    for (int j = 0; j < N; j++) {
        grad_sv += Q[j + (size_t)j * ldq] * K[j + (size_t)j * ldk];
        const double* row_j = Xr + (size_t)j * D;

        for (int i = j + 1; i < N; i++) {
            double Qij = Q[i + (size_t)j * ldq];
            double Kij = K[i + (size_t)j * ldk];
            grad_sv += 2.0 * Qij * Kij;

            double coeff;
            if (kern == GP_KERNEL_MATERN_52 || kern == GP_KERNEL_MATERN_32) {
                const double* row_i = Xr + (size_t)i * D;
                double r2 = simd_weighted_sqdist(row_i, row_j, inv_ls2, D);
                double r = sqrt(r2);
                if (kern == GP_KERNEL_MATERN_52) {
                    double s5r = SQRT5 * r;
                    coeff = 2.0 * Qij * sv * (5.0 / 3.0) * (1.0 + s5r)
                            * exp(-s5r);
                } else {
                    coeff = 2.0 * Qij * 3.0 * sv * exp(-SQRT3 * r);
                }
            } else {  /* RBF (and, like the scalar dispatch, any unknown) */
                coeff = 2.0 * Qij * Kij;
            }

            simd_acc_weighted_sqdiff(acc, Xr + (size_t)i * D, row_j,
                                     inv_ls2, coeff, D);
        }
    }

    /* Fold per-dimension accumulators into theta buckets, apply -0.5. */
    for (int d = 0; d < D; d++)
        grad_out[dim_to_theta(model, d)] += acc[d];
    for (int p = 0; p < n_ls; p++)
        grad_out[p] *= -0.5;
    grad_out[sv_idx] = -0.5 * grad_sv;
}

/* ----------------------------------------------------------------------- */
/* Scalar fallbacks (strided X), used when row gathering cannot allocate.  */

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

/* ── Materialized per-parameter derivative matrices ────────────────────
 * The trace-contracted kernel_grad above is all the LML gradient needs;
 * the LOO pseudo-likelihood gradient (pseudo_lik.c) instead needs each
 * dK/d(log ls_p) as an explicit matrix. All three kernels factor as
 *
 *   dK/d(log ls_p)[i,j] = base[i,j] * c_p[i,j],
 *   c_p[i,j] = sum_{d in group p} (x_id - x_jd)^2 / ls_d^2,
 *
 * so we build the radial prefactor `base` once per theta evaluation and
 * then fill each G_p with one O(N^2 |group p|) sweep.
 */

void
kernel_grad_base(const gp_model_t* model,
                 const double* X, int N, int lda_X,
                 const double* K, int ldk,
                 double* base_out, int ldb)
{
    const int D = model->D;
    const double* restrict inv_ls2 = model->inv_ls2;
    const double sv = model->signal_var;

    if (model->kernel == GP_KERNEL_RBF) {
        /* dK/d(log ls_p) = K * c_p */
        for (int j = 0; j < N; j++)
            for (int i = 0; i < N; i++)
                base_out[i + (size_t)j * ldb] = K[i + (size_t)j * ldk];
        return;
    }

    for (int j = 0; j < N; j++) {
        for (int i = j; i < N; i++) {
            double r2 = 0.0;
            for (int d = 0; d < D; d++) {
                double diff = X[i + (size_t)d * lda_X] - X[j + (size_t)d * lda_X];
                r2 += diff * diff * inv_ls2[d];
            }
            double r = sqrt(r2);
            double v;
            if (model->kernel == GP_KERNEL_MATERN_52) {
                double s5r = SQRT5 * r;
                v = sv * (5.0 / 3.0) * (1.0 + s5r) * exp(-s5r);
            } else {  /* GP_KERNEL_MATERN_32 */
                v = 3.0 * sv * exp(-SQRT3 * r);
            }
            base_out[i + (size_t)j * ldb] = v;
            base_out[j + (size_t)i * ldb] = v;
        }
    }
}

void
kernel_grad_matrix_ls(const gp_model_t* model,
                      const double* X, int N, int lda_X,
                      const double* base, int ldb,
                      int p, double* G_out, int ldg)
{
    const int D = model->D;
    const double* restrict inv_ls2 = model->inv_ls2;

    /* Dimensions belonging to theta bucket p */
    int dims[PICOBO_MAX_DIM];
    int n_dims = 0;
    for (int d = 0; d < D; d++)
        if (dim_to_theta(model, d) == p)
            dims[n_dims++] = d;

    for (int j = 0; j < N; j++) {
        G_out[j + (size_t)j * ldg] = 0.0;  /* c_p = 0 on the diagonal */
        for (int i = j + 1; i < N; i++) {
            double c = 0.0;
            for (int t = 0; t < n_dims; t++) {
                const int d = dims[t];
                double diff = X[i + (size_t)d * lda_X] - X[j + (size_t)d * lda_X];
                c += diff * diff * inv_ls2[d];
            }
            double v = base[i + (size_t)j * ldb] * c;
            G_out[i + (size_t)j * ldg] = v;
            G_out[j + (size_t)i * ldg] = v;
        }
    }
}

void
kernel_grad(const gp_model_t* model,
            const double* X, int N, int lda_X,
            const double* K, int ldk,
            const double* Q, int ldq,
            double* grad_out)
{
    /* Zero the output buffer. */
    memset(grad_out, 0, (size_t)model->n_theta * sizeof(double));

    /* SIMD path on gathered contiguous rows (same trick as kernels.c);
     * scalar strided fallback only if the gather cannot allocate. */
    double* Xr = picobo_gather_rows(X, N, lda_X, model->D);
    if (Xr) {
        grad_pairs_simd(model, Xr, N, K, ldk, Q, ldq, grad_out);
        free(Xr);
        return;
    }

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
