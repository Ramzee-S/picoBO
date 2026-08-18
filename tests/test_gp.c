/* test_gp.c — native C-ABI tests for the picoBO GP engine.
 *
 * Exercises the PUBLIC C API (include/picobo.h) directly, with no Python in
 * the loop: create/fit/predict/update/truncate lifecycle, posterior sanity,
 * full-covariance consistency, and finite-difference checks of the analytic
 * gradients the library returns (EI gradient and the marginal-likelihood
 * gradient). This is the C-level counterpart to the Python gradient checks.
 *
 * Built by CMake as the `test_gp` executable (linked against picobo_static)
 * and run under CTest / the ASan+UBSan CI job, where a boundary violation in
 * the fit/predict/acquisition paths surfaces as a sanitizer abort.
 *
 * Convention: all X matrices are column-major, X[i + d*N] = element (i,d),
 * matching the public API and LAPACK.
 */

#include "picobo.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* ── Tiny assertion harness ───────────────────────────────────────── */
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
                    "FAIL [%s:%d]: %s (|%.6g - %.6g| = %.3g > %.3g)\n",     \
                    __FILE__, __LINE__, msg, (double)(a), (double)(b),      \
                    _d, (double)(tol));                                     \
        }                                                                   \
    } while (0)

/* Smooth 2-D test objective; the GP should interpolate it well. */
static double objective(double x0, double x1)
{
    return sin(1.3 * x0) + 0.5 * cos(0.9 * x1) + 0.1 * x0 * x1;
}

/* ── Lifecycle + input-domain guards ──────────────────────────────── */
static void test_lifecycle(void)
{
    CHECK(gp_version() != NULL, "gp_version returned NULL");

    /* gp_create rejects D outside [1, GP_MAX_DIM] (returns NULL). */
    CHECK(gp_create(0, GP_KERNEL_RBF) == NULL, "D=0 should be rejected");
    CHECK(gp_create(GP_MAX_DIM + 1, GP_KERNEL_RBF) == NULL,
          "D>GP_MAX_DIM should be rejected");

    gp_model_t* m = gp_create(3, GP_KERNEL_MATERN_52);
    CHECK(m != NULL, "gp_create(3) failed");
    CHECK(gp_get_n_dim(m) == 3, "n_dim mismatch");
    CHECK(gp_get_n_train(m) == 0, "fresh model should have 0 training points");
    gp_destroy(m);
    gp_destroy(NULL); /* must be a safe no-op */
}

/* Fit a model to a grid sample of `objective`; return it (caller destroys). */
static gp_model_t* fit_reference_model(const double** X_out, const double** y_out,
                                       int* N_out)
{
    static double X[64 * 2];
    static double y[64];
    int N = 0;
    /* 7x7 grid on [-2, 2]^2 (49 points). */
    for (int i = 0; i < 7; i++) {
        for (int j = 0; j < 7; j++) {
            double x0 = -2.0 + 4.0 * i / 6.0;
            double x1 = -2.0 + 4.0 * j / 6.0;
            X[N + 0 * 49] = x0;   /* column-major, lda = 49 */
            X[N + 1 * 49] = x1;
            y[N] = objective(x0, x1);
            N++;
        }
    }
    gp_model_t* m = gp_create(2, GP_KERNEL_MATERN_52);
    gp_set_noise(m, 1e-8);       /* near-interpolation */
    gp_set_learn_noise(m, 0);
    gp_seed_rng(12345u);
    double nlml = gp_fit(m, X, N, 2, y, 4);
    CHECK(isfinite(nlml), "gp_fit returned non-finite NLML");
    CHECK(gp_get_n_train(m) == N, "n_train != N after fit");

    *X_out = X;
    *y_out = y;
    *N_out = N;
    return m;
}

/* ── Posterior sanity: interpolation + non-negative variance ──────── */
static void test_predict(gp_model_t* m, const double* X, const double* y, int N)
{
    /* Predict at the training points: mean ~ y, std small (near-noiseless). */
    double mean[64], sd[64];
    gp_predict(m, X, N, mean, sd);
    for (int i = 0; i < N; i++) {
        CHECK(isfinite(mean[i]) && isfinite(sd[i]), "non-finite prediction");
        CHECK(sd[i] >= -1e-9, "negative predictive std");
        CHECK_CLOSE(mean[i], y[i], 5e-3, "poor interpolation at training point");
        CHECK(sd[i] < 5e-2, "predictive std too large at a training point");
    }

    /* predict_mean must agree with predict's mean. */
    double mean2[64];
    gp_predict_mean(m, X, N, mean2);
    for (int i = 0; i < N; i++)
        CHECK_CLOSE(mean[i], mean2[i], 1e-10, "predict_mean != predict mean");

    /* Full covariance: diagonal must match predict's variance (std^2). */
    double fmean[8], cov[8 * 8];
    /* Use the first 5 training points as test points. */
    double Xt[5 * 2];
    for (int i = 0; i < 5; i++) {
        Xt[i + 0 * 5] = X[i + 0 * N];
        Xt[i + 1 * 5] = X[i + 1 * N];
    }
    gp_predict_full_cov(m, Xt, 5, fmean, cov);
    double smean[5], ssd[5];
    gp_predict(m, Xt, 5, smean, ssd);
    for (int i = 0; i < 5; i++) {
        CHECK_CLOSE(fmean[i], smean[i], 1e-9, "full_cov mean != predict mean");
        CHECK_CLOSE(cov[i + i * 5], ssd[i] * ssd[i], 1e-7,
                    "full_cov diagonal != predict variance");
    }
    /* Covariance must be symmetric. */
    for (int i = 0; i < 5; i++)
        for (int j = 0; j < 5; j++)
            CHECK_CLOSE(cov[i + j * 5], cov[j + i * 5], 1e-9,
                        "covariance not symmetric");
}

/* ── Incremental update + truncation rollback ─────────────────────── */
static void test_update_truncate(void)
{
    const double* X;
    const double* y;
    int N;
    gp_model_t* m = fit_reference_model(&X, &y, &N);
    int n0 = gp_get_n_train(m);

    double xn[2] = {0.37, -0.81};
    double yn = objective(xn[0], xn[1]);
    gp_update(m, xn, yn);
    CHECK(gp_get_n_train(m) == n0 + 1, "n_train did not grow after gp_update");

    /* The freshly added point should now be interpolated well. */
    double mean, sd;
    gp_predict(m, xn, 1, &mean, &sd);
    CHECK_CLOSE(mean, yn, 5e-3, "poor fit at freshly updated point");

    /* Roll back to the original set; count must return exactly. */
    int back = gp_truncate(m, n0);
    CHECK(back == n0, "gp_truncate returned wrong count");
    CHECK(gp_get_n_train(m) == n0, "n_train wrong after truncate");

    /* Truncate to >= N is a no-op. */
    CHECK(gp_truncate(m, n0 + 100) == n0, "truncate above N should be a no-op");
    gp_destroy(m);
}

/* ── Finite-difference check of the analytic EI gradient ──────────── */
static void test_ei_gradient(void)
{
    const double* X;
    const double* y;
    int N;
    gp_model_t* m = fit_reference_model(&X, &y, &N);

    double f_best = y[0];
    for (int i = 1; i < N; i++)
        if (y[i] < f_best) f_best = y[i];

    /* A few interior points away from the training grid nodes. */
    double pts[3][2] = {{0.3, -0.4}, {-1.1, 0.7}, {1.5, 1.2}};
    const double eps = 1e-5;
    for (int p = 0; p < 3; p++) {
        double grad[2];
        double ei = gp_ei_value_grad(m, pts[p], f_best, grad);
        CHECK(isfinite(ei) && ei >= -1e-12, "EI value invalid");
        for (int d = 0; d < 2; d++) {
            double xp[2] = {pts[p][0], pts[p][1]};
            double xm[2] = {pts[p][0], pts[p][1]};
            xp[d] += eps;
            xm[d] -= eps;
            double ei_p = gp_ei_value_grad(m, xp, f_best, NULL);
            double ei_m = gp_ei_value_grad(m, xm, f_best, NULL);
            double fd = (ei_p - ei_m) / (2.0 * eps);
            /* Mixed absolute/relative tolerance: EI gradients can be small. */
            double tol = 1e-4 + 1e-3 * fabs(fd);
            CHECK_CLOSE(grad[d], fd, tol, "EI gradient != finite difference");
        }
    }
    gp_destroy(m);
}

/* ── Finite-difference check of the marginal-likelihood gradient ──── */
static void test_lml_gradient(void)
{
    const double* X;
    const double* y;
    int N;
    gp_model_t* m = fit_reference_model(&X, &y, &N);

    int nt = gp_get_n_theta(m);
    double theta_opt[8];
    gp_get_theta(m, theta_opt);

    /* Evaluate the gradient OFF the optimum: at theta_opt the analytic gradient
     * is ~0, so any FD truncation error swamps a relative check. Shifting each
     * hyperparameter puts us on a clear slope where analytic vs FD is meaningful. */
    double theta[8];
    for (int k = 0; k < nt; k++) theta[k] = theta_opt[k] + 0.4;

    double grad[8];
    double f0 = gp_neg_lml_grad(m, theta, grad);
    CHECK(isfinite(f0), "neg_lml non-finite");

    const double eps = 1e-6;
    for (int k = 0; k < nt; k++) {
        double tp[8], tm[8];
        for (int j = 0; j < nt; j++) { tp[j] = theta[j]; tm[j] = theta[j]; }
        tp[k] += eps;
        tm[k] -= eps;
        double fp = gp_neg_lml(m, tp);
        double fm = gp_neg_lml(m, tm);
        double fd = (fp - fm) / (2.0 * eps);
        /* Loose enough for central-difference truncation on a high-curvature
         * likelihood, tight enough to catch a wrong sign or scale. */
        double tol = 1e-2 + 5e-3 * fabs(fd);
        CHECK_CLOSE(grad[k], fd, tol, "LML gradient != finite difference");
    }
    gp_destroy(m);
}

int main(void)
{
    test_lifecycle();

    const double* X;
    const double* y;
    int N;
    gp_model_t* m = fit_reference_model(&X, &y, &N);
    test_predict(m, X, y, N);
    gp_destroy(m);

    test_update_truncate();
    test_ei_gradient();
    test_lml_gradient();

    if (g_failures == 0) {
        printf("test_gp: ALL %d CHECKS PASSED\n", g_checks);
        return 0;
    }
    fprintf(stderr, "test_gp: %d/%d CHECKS FAILED\n", g_failures, g_checks);
    return 1;
}
