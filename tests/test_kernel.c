/* test_kernel.c — native C tests for the kernel layer.
 *
 * These reach below the public API into the internal kernel routines
 * (picobo_internal.h) that CMake exposes to picobo_static via the private
 * src/ include path. They pin the exact numerical value of every kernel at
 * the C level and finite-difference the analytic kernel gradient
 * (dK/d log-lengthscale) that the hyperparameter optimizer depends on.
 *
 * All X matrices are column-major: X[i + d*lda] = element (i,d).
 */

#include "picobo_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static const double SQRT3 = 1.7320508075688772;
static const double SQRT5 = 2.2360679774997898;

static int g_failures = 0;
static int g_checks   = 0;

#define CHECK(cond, msg)                                                    \
    do {                                                                    \
        g_checks++;                                                         \
        if (!(cond)) {                                                      \
            g_failures++;                                                   \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        }                                                                   \
    } while (0)

#define CHECK_CLOSE(a, b, tol, msg)                                         \
    do {                                                                    \
        g_checks++;                                                         \
        double _d = fabs((a) - (b));                                        \
        if (!(_d <= (tol))) {                                               \
            g_failures++;                                                   \
            fprintf(stderr,                                                 \
                    "FAIL [%s:%d]: %s (|%.9g - %.9g| = %.3g > %.3g)\n",     \
                    __FILE__, __LINE__, msg, (double)(a), (double)(b),      \
                    _d, (double)(tol));                                     \
        }                                                                   \
    } while (0)

/* Independent reference for a kernel value from the weighted sq-distance,
 * mirroring the closed forms documented in include/picobo.h / kernels.c. */
static double ref_kernel(gp_kernel_t kern, double sv, double r2)
{
    switch (kern) {
    case GP_KERNEL_RBF:
        return sv * exp(-0.5 * r2);
    case GP_KERNEL_MATERN_32: {
        double r = sqrt(r2);
        return sv * (1.0 + SQRT3 * r) * exp(-SQRT3 * r);
    }
    case GP_KERNEL_MATERN_52: {
        double r = sqrt(r2);
        double s5r = SQRT5 * r;
        return sv * (1.0 + s5r + (5.0 / 3.0) * r2) * exp(-s5r);
    }
    }
    return NAN;
}

static double weighted_r2(const double* X, int i, int j, int lda, int D,
                          const double* inv_ls2)
{
    double r2 = 0.0;
    for (int d = 0; d < D; d++) {
        double diff = X[i + d * lda] - X[j + d * lda];
        r2 += diff * diff * inv_ls2[d];
    }
    return r2;
}

/* Small fixed 4-point, 2-D design (column-major, lda = N = 4). */
#define KN 4
#define KD 2
static const double KX[KN * KD] = {
    /* column 0 (dim 0) */  0.10, 0.80, -0.30, 0.55,
    /* column 1 (dim 1) */ -0.40, 0.20,  0.65, 0.05,
};

/* Value tests: kernel_matrix / kernel_cross / kernel_self against ref_kernel. */
static void test_kernel_values(gp_kernel_t kern, const char* name)
{
    gp_model_t* m = gp_create(KD, kern);
    /* Default is full ARD: n_theta = D + 1, theta = [log ls_0 .. log ls_{D-1},
     * log sv]. signal_var = exp(theta[D]). */
    double sv = 1.5;
    double theta[KD + 1] = {log(0.7), log(1.1), log(sv)};
    gp_set_theta(m, theta);

    char buf[128];

    /* kernel_self == signal_var for any stationary kernel. */
    snprintf(buf, sizeof buf, "%s: kernel_self != signal_var", name);
    CHECK_CLOSE(kernel_self(m), m->signal_var, 1e-12, buf);
    CHECK_CLOSE(m->signal_var, sv, 1e-12, "signal_var != exp(theta_sv)");

    double K[KN * KN];
    kernel_matrix(m, KX, KN, KN, KX, KN, KN, /*symmetric=*/1, K, KN);

    for (int j = 0; j < KN; j++) {
        for (int i = 0; i < KN; i++) {
            double r2 = weighted_r2(KX, i, j, KN, KD, m->inv_ls2);
            double expect = ref_kernel(kern, m->signal_var, r2);
            snprintf(buf, sizeof buf, "%s: K[%d,%d] value", name, i, j);
            CHECK_CLOSE(K[i + j * KN], expect, 1e-11, buf);
        }
        /* Diagonal equals signal_var. */
        snprintf(buf, sizeof buf, "%s: K diagonal != signal_var", name);
        CHECK_CLOSE(K[j + j * KN], m->signal_var, 1e-11, buf);
    }
    /* Symmetry. */
    for (int j = 0; j < KN; j++)
        for (int i = 0; i < KN; i++)
            CHECK_CLOSE(K[i + j * KN], K[j + i * KN], 1e-12,
                        "kernel_matrix not symmetric");

    /* kernel_cross(train, test): reuse KX as train, a 2-point test set. */
    double Xt[2 * KD] = { 0.0, -0.6,     /* dim 0 */
                          0.3,  0.1 };    /* dim 1 */
    double Kc[KN * 2];
    kernel_cross(m, KX, KN, KN, Xt, 2, 2, Kc, KN);
    for (int t = 0; t < 2; t++) {
        for (int i = 0; i < KN; i++) {
            double r2 = 0.0;
            for (int d = 0; d < KD; d++) {
                double diff = KX[i + d * KN] - Xt[t + d * 2];
                r2 += diff * diff * m->inv_ls2[d];
            }
            double expect = ref_kernel(kern, m->signal_var, r2);
            snprintf(buf, sizeof buf, "%s: kernel_cross[%d,%d]", name, i, t);
            CHECK_CLOSE(Kc[i + t * KN], expect, 1e-11, buf);
        }
    }
    gp_destroy(m);
}

/* Finite-difference check of the analytic dK/d(log lengthscale), one per-dim
 * lengthscale parameter (full ARD => theta bucket p == dimension p). */
static void test_kernel_gradient(gp_kernel_t kern, const char* name)
{
    gp_model_t* m = gp_create(KD, kern);
    double theta[KD + 1] = {log(0.9), log(1.3), log(1.2)};
    gp_set_theta(m, theta);

    /* Noise-free kernel matrix and its gradient base (shared across params). */
    double K[KN * KN], base[KN * KN];
    kernel_matrix(m, KX, KN, KN, KX, KN, KN, 1, K, KN);
    kernel_grad_base(m, KX, KN, KN, K, KN, base, KN);

    const double eps = 1e-6;
    char buf[128];
    for (int p = 0; p < KD; p++) {
        double G[KN * KN];
        kernel_grad_matrix_ls(m, KX, KN, KN, base, KN, p, G, KN);

        /* Central finite difference of kernel_matrix w.r.t. theta[p]=log ls_p. */
        double Kp[KN * KN], Km[KN * KN];
        double tp[KD + 1], tm[KD + 1];
        for (int j = 0; j < KD + 1; j++) { tp[j] = theta[j]; tm[j] = theta[j]; }
        tp[p] += eps;
        tm[p] -= eps;
        gp_set_theta(m, tp);
        kernel_matrix(m, KX, KN, KN, KX, KN, KN, 1, Kp, KN);
        gp_set_theta(m, tm);
        kernel_matrix(m, KX, KN, KN, KX, KN, KN, 1, Km, KN);
        gp_set_theta(m, theta);   /* restore before base is reused next p */

        for (int j = 0; j < KN; j++) {
            for (int i = 0; i < KN; i++) {
                double fd = (Kp[i + j * KN] - Km[i + j * KN]) / (2.0 * eps);
                double tol = 1e-7 + 1e-5 * fabs(fd);
                snprintf(buf, sizeof buf, "%s: dK/dlogls_%d[%d,%d] != FD",
                         name, p, i, j);
                CHECK_CLOSE(G[i + j * KN], fd, tol, buf);
            }
        }
    }
    gp_destroy(m);
}

int main(void)
{
    test_kernel_values(GP_KERNEL_RBF,       "RBF");
    test_kernel_values(GP_KERNEL_MATERN_32, "Matern32");
    test_kernel_values(GP_KERNEL_MATERN_52, "Matern52");

    test_kernel_gradient(GP_KERNEL_RBF,       "RBF");
    test_kernel_gradient(GP_KERNEL_MATERN_32, "Matern32");
    test_kernel_gradient(GP_KERNEL_MATERN_52, "Matern52");

    if (g_failures == 0) {
        printf("test_kernel: ALL %d CHECKS PASSED\n", g_checks);
        return 0;
    }
    fprintf(stderr, "test_kernel: %d/%d CHECKS FAILED\n", g_failures, g_checks);
    return 1;
}
