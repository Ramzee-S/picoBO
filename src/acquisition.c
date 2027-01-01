/* acquisition.c — Acquisition functions for Bayesian optimization in picoBO
 *
 * Implements Expected Improvement (EI), Lower Confidence Bound (LCB),
 * and Probability of Improvement (PI).  All assume minimization:
 *   f_best is the best (lowest) observed objective value.
 *
 * Helper functions normal_pdf() and normal_cdf() are also exposed
 * internally for use by other modules.
 */

#include "picobo_internal.h"

#ifndef M_SQRT1_2
#define M_SQRT1_2  0.70710678118654752440  /* 1/sqrt(2) */
#endif

/* ── normal_pdf ──────────────────────────────────────────────────────
 * Standard normal probability density function.
 *   phi(x) = exp(-0.5 * x^2) / sqrt(2 * pi)
 */
double
normal_pdf(double x)
{
    return exp(-0.5 * x * x) / sqrt(2.0 * M_PI);
}

/* ── normal_cdf ──────────────────────────────────────────────────────
 * Standard normal cumulative distribution function.
 *   Phi(x) = 0.5 * erfc(-x / sqrt(2))
 *
 * Uses erfc from math.h for full double precision (~1e-15 accuracy).
 * Clamps extreme tails to avoid unnecessary erfc evaluation.
 */
double
normal_cdf(double x)
{
    if (x < -8.0) return 0.0;
    if (x >  8.0) return 1.0;
    return 0.5 * erfc(-x * M_SQRT1_2);
}

/* ── gp_acquisition_ei ───────────────────────────────────────────────
 * Expected Improvement acquisition function (for minimization).
 *
 *   EI(x) = (f_best - mu(x)) * Phi(z) + sigma(x) * phi(z)
 *
 * where z = (f_best - mu(x)) / sigma(x).
 *
 * When sigma(x) is negligible (< 1e-12), the EI reduces to the
 * deterministic improvement max(f_best - mu(x), 0).
 *
 * Returns GP_STATUS_OK, GP_STATUS_EINVAL on M <= 0, or GP_STATUS_ENOMEM
 * if the prediction workspace could not be allocated. On any nonzero
 * status ei_out is left untouched — a resource failure must not surface
 * as a plausible all-zero acquisition surface.
 */
int
gp_acquisition_ei(const gp_model_t* model,
                  const double* X_cand, int M,
                  double f_best, double* ei_out)
{
    if (M <= 0)
        return GP_STATUS_EINVAL;
    double* mean = (double*)malloc((size_t)M * sizeof(double));
    double* std  = (double*)malloc((size_t)M * sizeof(double));
    if (!mean || !std) {
        free(mean);
        free(std);
        return GP_STATUS_ENOMEM;
    }

    gp_predict(model, X_cand, M, mean, std);

    for (int m = 0; m < M; m++) {
        double improvement = f_best - mean[m];

        if (std[m] < 1e-12) {
            ei_out[m] = fmax(improvement, 0.0);
        } else {
            double z = improvement / std[m];
            ei_out[m] = improvement * normal_cdf(z)
                      + std[m] * normal_pdf(z);
        }
    }

    free(mean);
    free(std);
    return GP_STATUS_OK;
}

/* EXPERIMENTAL (screen K* cache): EI over a prebuilt K(X_train, X_cand)
 * (see gp_predict_prebuilt). Transform identical to gp_acquisition_ei.
 * Returns 0, or -1 on allocation failure (ei_out untouched; caller
 * falls back to the uncached path). */
int
gp_acquisition_ei_prebuilt(const gp_model_t* model, int M,
                           const double* kstar, int ldk,
                           double f_best, double* ei_out)
{
    double* mean = (double*)malloc((size_t)M * sizeof(double));
    double* std  = (double*)malloc((size_t)M * sizeof(double));
    if (!mean || !std ||
        gp_predict_prebuilt(model, M, kstar, ldk, mean, std) != 0) {
        free(mean);
        free(std);
        return -1;
    }

    for (int m = 0; m < M; m++) {
        double improvement = f_best - mean[m];

        if (std[m] < 1e-12) {
            ei_out[m] = fmax(improvement, 0.0);
        } else {
            double z = improvement / std[m];
            ei_out[m] = improvement * normal_cdf(z)
                      + std[m] * normal_pdf(z);
        }
    }

    free(mean);
    free(std);
    return 0;
}

/* ── gp_acquisition_lcb ──────────────────────────────────────────────
 * Lower Confidence Bound acquisition function (for minimization).
 *
 *   LCB(x) = mu(x) - kappa * sigma(x)
 *
 * Lower values of LCB are preferred; the minimizer selects the
 * candidate with the smallest LCB value.
 *
 * Same status contract as gp_acquisition_ei (outputs untouched on
 * failure).
 */
int
gp_acquisition_lcb(const gp_model_t* model,
                   const double* X_cand, int M,
                   double kappa, double* lcb_out)
{
    if (M <= 0)
        return GP_STATUS_EINVAL;
    double* mean = (double*)malloc((size_t)M * sizeof(double));
    double* std  = (double*)malloc((size_t)M * sizeof(double));
    if (!mean || !std) {
        free(mean);
        free(std);
        return GP_STATUS_ENOMEM;
    }

    gp_predict(model, X_cand, M, mean, std);

    for (int m = 0; m < M; m++)
        lcb_out[m] = mean[m] - kappa * std[m];

    free(mean);
    free(std);
    return GP_STATUS_OK;
}

/* EXPERIMENTAL (screen K* cache): LCB over a prebuilt K*. Transform
 * identical to gp_acquisition_lcb; same contract as the EI variant. */
int
gp_acquisition_lcb_prebuilt(const gp_model_t* model, int M,
                            const double* kstar, int ldk,
                            double kappa, double* lcb_out)
{
    double* mean = (double*)malloc((size_t)M * sizeof(double));
    double* std  = (double*)malloc((size_t)M * sizeof(double));
    if (!mean || !std ||
        gp_predict_prebuilt(model, M, kstar, ldk, mean, std) != 0) {
        free(mean);
        free(std);
        return -1;
    }

    for (int m = 0; m < M; m++)
        lcb_out[m] = mean[m] - kappa * std[m];

    free(mean);
    free(std);
    return 0;
}

/* ── gp_acquisition_pi ───────────────────────────────────────────────
 * Probability of Improvement acquisition function (for minimization).
 *
 *   PI(x) = Phi((f_best - mu(x)) / sigma(x))
 *
 * A small epsilon (1e-12) is added to sigma to avoid division by zero
 * when the GP prediction is deterministic.
 *
 * Same status contract as gp_acquisition_ei (outputs untouched on
 * failure).
 */
int
gp_acquisition_pi(const gp_model_t* model,
                  const double* X_cand, int M,
                  double f_best, double* pi_out)
{
    if (M <= 0)
        return GP_STATUS_EINVAL;
    double* mean = (double*)malloc((size_t)M * sizeof(double));
    double* std  = (double*)malloc((size_t)M * sizeof(double));
    if (!mean || !std) {
        free(mean);
        free(std);
        return GP_STATUS_ENOMEM;
    }

    gp_predict(model, X_cand, M, mean, std);

    for (int m = 0; m < M; m++)
        pi_out[m] = normal_cdf((f_best - mean[m]) / (std[m] + 1e-12));

    free(mean);
    free(std);
    return GP_STATUS_OK;
}
