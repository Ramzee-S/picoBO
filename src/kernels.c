/* kernels.c — Kernel matrix computation for picoBO
 *
 * All matrices are column-major: X[i + d*lda] is element (i,d).
 * K_out[i + j*ldk] is element (i,j) of the kernel matrix.
 *
 * The model->inv_ls2[d] array (length D) is precomputed upstream so that
 * kernel code is ARD-mode-agnostic: isotropic, grouped, or full ARD all
 * look the same here.
 */

#include "picobo_internal.h"
#include "simd_ops.h"

/* ── Helpers ──────────────────────────────────────────────────────── */

static const double SQRT3 = 1.7320508075688772;
static const double SQRT5 = 2.2360679774997898;

/* Weighted squared distance between rows i (from X1, leading dim lda1) and
 * j (from X2, leading dim lda2), using inv_ls2 weights.
 * Scalar version for column-major strided data. */
static inline double
weighted_sqdist(const double* restrict X1, int i, int lda1,
                const double* restrict X2, int j, int lda2,
                const double* restrict inv_ls2, int D)
{
    double r2 = 0.0;
    for (int d = 0; d < D; d++) {
        double diff = X1[i + d * lda1] - X2[j + d * lda2];
        r2 += diff * diff * inv_ls2[d];
    }
    return r2;
}

/**
 * Gather column-major rows into contiguous row-major buffer for SIMD.
 * Xr_out[i*D + d] = X_cm[i + d*lda].  Returns malloc'd buffer (caller frees).
 */
static double*
gather_rows(const double* X_cm, int N, int lda, int D)
{
    double* Xr = (double*)malloc((size_t)N * (size_t)D * sizeof(double));
    if (!Xr) return NULL;
    for (int i = 0; i < N; i++)
        for (int d = 0; d < D; d++)
            Xr[i * D + d] = X_cm[i + (size_t)d * lda];
    return Xr;
}

/* ── Generic (element-wise) kernel matrix ─────────────────────────── */

/* Apply kernel function to squared distance r2 */
static inline double
apply_kernel(gp_kernel_t kern, double sig2, double r2)
{
    switch (kern) {
    case GP_KERNEL_RBF:
        return sig2 * exp(-0.5 * r2);
    case GP_KERNEL_MATERN_52: {
        double r = sqrt(r2);
        double s5r = SQRT5 * r;
        return sig2 * (1.0 + s5r + (5.0 / 3.0) * r2) * exp(-s5r);
    }
    case GP_KERNEL_MATERN_32: {
        double r = sqrt(r2);
        double s3r = SQRT3 * r;
        return sig2 * (1.0 + s3r) * exp(-s3r);
    }
    default:
        return sig2 * exp(-0.5 * r2);
    }
}

static void
kernel_matrix_generic(const gp_model_t* restrict model,
                      const double* restrict X1, int N1, int lda1,
                      const double* restrict X2, int N2, int lda2,
                      int symmetric,
                      double* restrict K_out, int ldk)
{
    const int D = model->D;
    const double sig2 = model->signal_var;
    const double* restrict inv_ls2 = model->inv_ls2;
    const gp_kernel_t kern = model->kernel;

    /* Pre-gather rows into contiguous row-major buffers for SIMD.
     * Cost: O(N*D) copy, but inner loop becomes O(N^2) SIMD operations
     * instead of O(N^2*D) strided scalar ops.  Net win for N > ~20. */
    double* Xr1 = gather_rows(X1, N1, lda1, D);
    double* Xr2 = symmetric ? Xr1 : gather_rows(X2, N2, lda2, D);

    if (!Xr1 || (!symmetric && !Xr2)) {
        /* Allocation failed — fall back to strided scalar path */
        if (Xr1) free(Xr1);
        if (!symmetric && Xr2) free(Xr2);
        if (symmetric) {
            for (int j = 0; j < N1; j++) {
                K_out[j + j * ldk] = sig2;
                for (int i = j + 1; i < N1; i++) {
                    double r2 = weighted_sqdist(X1, i, lda1, X1, j, lda1, inv_ls2, D);
                    double val = apply_kernel(kern, sig2, r2);
                    K_out[i + j * ldk] = val;
                    K_out[j + i * ldk] = val;
                }
            }
        } else {
            for (int j = 0; j < N2; j++)
                for (int i = 0; i < N1; i++) {
                    double r2 = weighted_sqdist(X1, i, lda1, X2, j, lda2, inv_ls2, D);
                    K_out[i + j * ldk] = apply_kernel(kern, sig2, r2);
                }
        }
        return;
    }

    /* SIMD path: contiguous rows → simd_weighted_sqdist */
    if (symmetric) {
        for (int j = 0; j < N1; j++) {
            K_out[j + j * ldk] = sig2;
            const double* row_j = Xr1 + (size_t)j * D;
            for (int i = j + 1; i < N1; i++) {
                const double* row_i = Xr1 + (size_t)i * D;
                double r2 = simd_weighted_sqdist(row_i, row_j, inv_ls2, D);
                double val = apply_kernel(kern, sig2, r2);
                K_out[i + j * ldk] = val;
                K_out[j + i * ldk] = val;
            }
        }
    } else {
        for (int j = 0; j < N2; j++) {
            const double* row_j = Xr2 + (size_t)j * D;
            for (int i = 0; i < N1; i++) {
                const double* row_i = Xr1 + (size_t)i * D;
                double r2 = simd_weighted_sqdist(row_i, row_j, inv_ls2, D);
                K_out[i + j * ldk] = apply_kernel(kern, sig2, r2);
            }
        }
    }

    free(Xr1);
    if (!symmetric) free(Xr2);
}

/* ── BLAS-accelerated RBF path (isotropic, symmetric) ─────────────── */

/* When the kernel is RBF and isotropic, the squared distance simplifies to
 *   r2(i,j) = inv_ls2_scalar * (||x_i||^2 + ||x_j||^2 - 2 * x_i . x_j)
 * The Gram matrix X*X' can be computed via dsyrk, which is vastly faster
 * than the element-wise loop for large N.
 */
static void
kernel_matrix_blas_sym(const gp_model_t* restrict model,
                       const double* restrict X, int N, int lda_X,
                       double* restrict K_out, int ldk)
{
    const int D = model->D;
    const double sig2 = model->signal_var;
    const double inv_ls2_scalar = model->inv_ls2[0];  /* isotropic: all same */

    /* 1. Compute row norms: norms[i] = ||X[i,:]||^2
     * Gather to row-major for SIMD, then compute dot(row, row). */
    double* norms = (double*)malloc((size_t)N * sizeof(double));
    if (!norms) {
        kernel_matrix_generic(model, X, N, lda_X, X, N, lda_X, 1, K_out, ldk);
        return;
    }
    double* Xr = gather_rows(X, N, lda_X, D);
    if (Xr) {
        for (int i = 0; i < N; i++) {
            const double* row = Xr + (size_t)i * D;
            norms[i] = simd_dot(row, row, D);
        }
        free(Xr);
    } else {
        for (int i = 0; i < N; i++) {
            double s = 0.0;
            for (int d = 0; d < D; d++) {
                double v = X[i + d * lda_X];
                s += v * v;
            }
            norms[i] = s;
        }
    }

    /* 2. Compute G = X * X' via dsyrk
     * X is N x D (column-major with lda = lda_X), so X * X' is N x N.
     * dsyrk('L', 'N', N, D, 1.0, X, lda_X, 0.0, K_out, ldk)
     * computes the lower triangle of C = alpha * A * A' + beta * C
     */
    {
        const char uplo = 'L';
        const char trans = 'N';
        const double alpha_blas = 1.0;
        const double beta_blas = 0.0;
        dsyrk_(&uplo, &trans, &N, &D,
               &alpha_blas, X, &lda_X,
               &beta_blas, K_out, &ldk);
    }

    /* 3. Convert Gram to kernel values:
     *    K[i,j] = sig2 * exp(-0.5 * inv_ls2_scalar
     *                        * (norms[i] + norms[j] - 2*G[i,j]))
     *
     * Only lower triangle was written by dsyrk, so fill lower and mirror. */
    for (int j = 0; j < N; j++) {
        /* Diagonal */
        K_out[j + j * ldk] = sig2;  /* distance to self is 0 */
        for (int i = j + 1; i < N; i++) {
            double r2 = norms[i] + norms[j] - 2.0 * K_out[i + j * ldk];
            /* Guard against numerical noise giving tiny negative r2 */
            if (r2 < 0.0) r2 = 0.0;
            double val = sig2 * exp(-0.5 * inv_ls2_scalar * r2);
            K_out[i + j * ldk] = val;
            K_out[j + i * ldk] = val;  /* mirror to upper */
        }
    }

    free(norms);
}

/* ── BLAS-accelerated RBF path (isotropic, cross-kernel) ──────────── */

static void
kernel_matrix_blas_cross(const gp_model_t* restrict model,
                         const double* restrict X1, int N1, int lda1,
                         const double* restrict X2, int N2, int lda2,
                         double* restrict K_out, int ldk)
{
    const int D = model->D;
    const double sig2 = model->signal_var;
    const double inv_ls2_scalar = model->inv_ls2[0];

    /* 1. Compute row norms */
    double* norms1 = (double*)malloc((size_t)N1 * sizeof(double));
    double* norms2 = (double*)malloc((size_t)N2 * sizeof(double));
    if (!norms1 || !norms2) {
        free(norms1);
        free(norms2);
        kernel_matrix_generic(model, X1, N1, lda1, X2, N2, lda2, 0, K_out, ldk);
        return;
    }

    for (int i = 0; i < N1; i++) {
        double s = 0.0;
        for (int d = 0; d < D; d++) {
            double v = X1[i + d * lda1];
            s += v * v;
        }
        norms1[i] = s;
    }
    for (int j = 0; j < N2; j++) {
        double s = 0.0;
        for (int d = 0; d < D; d++) {
            double v = X2[j + d * lda2];
            s += v * v;
        }
        norms2[j] = s;
    }

    /* 2. Compute G = X1 * X2' via dgemm
     * X1 is N1 x D (lda = lda1), X2 is N2 x D (lda = lda2).
     * dgemm('N', 'T', N1, N2, D, 1.0, X1, lda1, X2, lda2, 0.0, K_out, ldk)
     * computes C = alpha * A * B' + beta * C
     */
    {
        const char transa = 'N';
        const char transb = 'T';
        const double alpha_blas = 1.0;
        const double beta_blas = 0.0;
        dgemm_(&transa, &transb, &N1, &N2, &D,
               &alpha_blas, X1, &lda1, X2, &lda2,
               &beta_blas, K_out, &ldk);
    }

    /* 3. Convert Gram to kernel values */
    for (int j = 0; j < N2; j++) {
        for (int i = 0; i < N1; i++) {
            double r2 = norms1[i] + norms2[j] - 2.0 * K_out[i + j * ldk];
            if (r2 < 0.0) r2 = 0.0;
            K_out[i + j * ldk] = sig2 * exp(-0.5 * inv_ls2_scalar * r2);
        }
    }

    free(norms1);
    free(norms2);
}

/* ── Public API ───────────────────────────────────────────────────── */

void
kernel_matrix(const gp_model_t* model,
              const double* X1, int N1, int lda1,
              const double* X2, int N2, int lda2,
              int symmetric,
              double* K_out, int ldk)
{
    /* BLAS-accelerated path:
     * - RBF kernel only (Gram trick requires pure quadratic form)
     * - Isotropic ARD (single lengthscale, so r2 = c * ||xi - xj||^2)
     * - N1 > 64 (BLAS overhead not worthwhile for tiny matrices)
     */
    if (model->kernel == GP_KERNEL_RBF &&
        model->ard_mode == GP_ARD_ISOTROPIC &&
        N1 > 64) {
        if (symmetric) {
            kernel_matrix_blas_sym(model, X1, N1, lda1, K_out, ldk);
            return;
        } else if (N2 > 64) {
            kernel_matrix_blas_cross(model, X1, N1, lda1, X2, N2, lda2,
                                     K_out, ldk);
            return;
        }
    }

    /* Generic element-wise path (all kernel types, all ARD modes) */
    kernel_matrix_generic(model, X1, N1, lda1, X2, N2, lda2,
                          symmetric, K_out, ldk);
}

void
kernel_cross(const gp_model_t* model,
             const double* X_train, int N_train, int lda_train,
             const double* X_test, int N_test, int lda_test,
             double* K_out, int ldk)
{
    kernel_matrix(model, X_train, N_train, lda_train,
                  X_test, N_test, lda_test, 0, K_out, ldk);
}

double
kernel_self(const gp_model_t* model)
{
    /* For any stationary kernel, K(x, x) = signal_var * f(0) = signal_var
     * since f(0) = 1 for RBF, Matern 3/2, and Matern 5/2. */
    return model->signal_var;
}
