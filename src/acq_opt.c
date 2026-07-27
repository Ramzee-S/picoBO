/**
 * acq_opt.c — C-level acquisition function optimization.
 *
 * Two-phase approach (from GPFastR):
 *   Phase 1: Quasi-random screening (Sobol default, Halton option)
 *   Phase 2: Multi-start refinement (coordinate perturbation OR L-BFGS-B)
 *
 * All in C. Zero Python callbacks.
 */

#include "picobo_internal.h"
#include "simd_ops.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>

/* From sobol.c */
extern void sobol_generate(double *X_out, int M, int D, int lda, int offset);

/* ── Halton sequence (kept as option) ────────────────────────── */

static const int HALTON_PRIMES[20] = {
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29,
    31, 37, 41, 43, 47, 53, 59, 61, 67, 71
};

static double halton_value(int index, int base) {
    double result = 0.0;
    double f = 1.0 / base;
    int i = index + 1;
    while (i > 0) {
        result += f * (i % base);
        i /= base;
        f /= base;
    }
    return result;
}

static void halton_generate(double *X_out, int M, int D, int lda, int offset) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < D; j++) {
            int base = (j < 20) ? HALTON_PRIMES[j] :
                       HALTON_PRIMES[j % 20] + (j / 20) * 2;
            X_out[i + j * lda] = halton_value(i + offset, base);
        }
    }
}

/* ── EI evaluation helpers ───────────────────────────────────── */

static double neg_ei_at(gp_model_t *model, const double *x, double f_best) {
    double mean, std;
    gp_predict(model, x, 1, &mean, &std);
    if (std < 1e-12) {
        return (mean < f_best) ? -(f_best - mean) : 0.0;
    }
    double z = (f_best - mean) / std;
    return -((f_best - mean) * normal_cdf(z) + std * normal_pdf(z));
}

/* Finite-difference gradient with central differences */
static double neg_ei_and_grad(
    gp_model_t *model, const double *x, double f_best,
    double *grad, int D, const double *lb, const double *ub
) {
    double f0 = neg_ei_at(model, x, f_best);
    if (grad == NULL) return f0;

    double x_p[PICOBO_MAX_DIM];
    memcpy(x_p, x, D * sizeof(double));

    for (int j = 0; j < D; j++) {
        double h = 1e-5 * (ub[j] - lb[j]);
        if (h < 1e-12) h = 1e-7;
        double orig = x_p[j];
        double x_lo = fmax(orig - h, lb[j]);
        double x_hi = fmin(orig + h, ub[j]);
        double actual_h = x_hi - x_lo;
        if (actual_h < 1e-15) { grad[j] = 0.0; continue; }

        x_p[j] = x_hi;
        double f_hi = neg_ei_at(model, x_p, f_best);
        x_p[j] = x_lo;
        double f_lo = neg_ei_at(model, x_p, f_best);
        x_p[j] = orig;
        grad[j] = (f_hi - f_lo) / actual_h;
    }
    return f0;
}

/* ── L-BFGS-B single start ───────────────────────────────────── */

static void fill_task_acq(char *task, const char *str, int len) {
    int slen = (int)strlen(str);
    if (slen > len) slen = len;
    memcpy(task, str, slen);
    for (int i = slen; i < len; i++) task[i] = ' ';
}

static double acqopt_lbfgsb_single(
    gp_model_t *model, double *x, double f_best,
    const double *lb, const double *ub, int D, int max_iter
) {
    int n = D, m = 8;
    double factr = 1e4, pgtol = 1e-6;
    int iprint = -1;

    int *nbd   = (int *)calloc(n, sizeof(int));
    double *lo = (double *)malloc(n * sizeof(double));
    double *up = (double *)malloc(n * sizeof(double));
    double *g  = (double *)calloc(n, sizeof(double));
    int lwa = 2 * m * n + 5 * n + 11 * m * m + 8 * m;
    double *wa = (double *)calloc(lwa, sizeof(double));
    int *iwa   = (int *)calloc(3 * n, sizeof(int));
    char task[61], csave[61];
    int lsave[4], isave[44];
    double dsave[29];
    double f;

    for (int i = 0; i < n; i++) { nbd[i] = 2; lo[i] = lb[i]; up[i] = ub[i]; }
    fill_task_acq(task, "START", 60);
    task[60] = '\0';

    int iter = 0;
    while (iter < max_iter) {
        setulb_(&n, &m, x, lo, up, nbd, &f, g,
                &factr, &pgtol, wa, iwa, task, &iprint,
                csave, lsave, isave, dsave, 60, 60);
        if (strncmp(task, "FG", 2) == 0) {
            f = neg_ei_and_grad(model, x, f_best, g, D, lb, ub);
        } else if (strncmp(task, "NEW_X", 5) == 0) {
            if (++iter >= max_iter) fill_task_acq(task, "STOP", 60);
        } else {
            break;
        }
    }

    free(nbd); free(lo); free(up); free(g); free(wa); free(iwa);
    return f;
}

/* ── GPFastR-style coordinate perturbation refinement ─────────── */

/**
 * Refine a point by coordinate-wise perturbation with exponential decay.
 * From GPFastR's acq/optimize.rs — simpler and more robust than L-BFGS.
 */
static double acqopt_perturb_single(
    gp_model_t *model, double *x, double f_best,
    const double *lb, const double *ub, int D, int max_iter
) {
    double best_neg_ei = neg_ei_at(model, x, f_best);
    double x_try[PICOBO_MAX_DIM];

    for (int iter = 0; iter < max_iter; iter++) {
        /* Exponential decay: 10% → ~3.6% → ~1.3% ... of domain width */
        double scale = 0.1 * pow(0.95, (double)iter);
        int improved = 0;

        for (int d = 0; d < D; d++) {
            double step = scale * (ub[d] - lb[d]);

            /* Try positive perturbation */
            memcpy(x_try, x, D * sizeof(double));
            x_try[d] = fmin(x[d] + step, ub[d]);
            double f_plus = neg_ei_at(model, x_try, f_best);
            if (f_plus < best_neg_ei) {
                best_neg_ei = f_plus;
                memcpy(x, x_try, D * sizeof(double));
                improved = 1;
                continue;
            }

            /* Try negative perturbation */
            x_try[d] = fmax(x[d] - step, lb[d]);
            double f_minus = neg_ei_at(model, x_try, f_best);
            if (f_minus < best_neg_ei) {
                best_neg_ei = f_minus;
                x[d] = x_try[d];
                improved = 1;
            }
        }

        if (!improved) break;  /* Converged */
    }
    return best_neg_ei;
}

/* ── Public API ───────────────────────────────────────────────── */

/**
 * Optimize EI entirely in C.
 *
 * Algorithm:
 *   1. Generate quasi-random candidates (Sobol or Halton)
 *   2. Batch-evaluate EI at all candidates
 *   3. Take top-K candidates
 *   4. Refine each with L-BFGS-B or coordinate perturbation
 *   5. Return best of {screening best, refined points}
 *
 * Returns: best EI value (positive = improvement expected).
 */
double gp_optimize_ei(
    gp_model_t *model,
    const double *lb, const double *ub,
    double f_best,
    int n_candidates, int n_local_starts, int max_lbfgs_iter,
    double *x_best_out
) {
    int D = model->D;
    int M = n_candidates;

    /* ── Step 1: Quasi-random candidates ── */
    double *X_cand = (double *)malloc(M * D * sizeof(double));
    /* Default: Sobol. Set USE_HALTON=1 to use Halton instead. */
    sobol_generate(X_cand, M, D, M, 1);

    /* Scale [0,1] → [lb, ub] */
    for (int j = 0; j < D; j++) {
        double range = ub[j] - lb[j];
        for (int i = 0; i < M; i++) {
            X_cand[i + j * M] = lb[j] + X_cand[i + j * M] * range;
        }
    }

    /* ── Step 2: Batch EI evaluation ── */
    double *ei_vals = (double *)malloc(M * sizeof(double));
    gp_acquisition_ei(model, X_cand, M, f_best, ei_vals);

    /* ── Step 3: Top-K selection ── */
    int K = n_local_starts;
    if (K > M) K = M;
    int *top_idx = (int *)malloc(K * sizeof(int));
    for (int k = 0; k < K; k++) {
        double best_val = -DBL_MAX;
        int best_i = 0;
        for (int i = 0; i < M; i++) {
            int skip = 0;
            for (int kk = 0; kk < k; kk++)
                if (top_idx[kk] == i) { skip = 1; break; }
            if (skip) continue;
            if (ei_vals[i] > best_val) { best_val = ei_vals[i]; best_i = i; }
        }
        top_idx[k] = best_i;
    }

    /* Initialize best from screening */
    double best_neg_ei = -ei_vals[top_idx[0]];
    for (int j = 0; j < D; j++)
        x_best_out[j] = X_cand[top_idx[0] + j * M];

    /* ── Step 4: Multi-start refinement ── */
    double *x_start = (double *)malloc(D * sizeof(double));
    for (int k = 0; k < K; k++) {
        int idx = top_idx[k];
        for (int j = 0; j < D; j++)
            x_start[j] = X_cand[idx + j * M];

        double neg_ei;
        if (max_lbfgs_iter > 0) {
            /* L-BFGS-B refinement (stronger, slower) */
            neg_ei = acqopt_lbfgsb_single(
                model, x_start, f_best, lb, ub, D, max_lbfgs_iter);
        } else {
            /* Coordinate perturbation (GPFastR-style, faster) */
            neg_ei = acqopt_perturb_single(
                model, x_start, f_best, lb, ub, D, 30);
        }

        if (neg_ei < best_neg_ei) {
            best_neg_ei = neg_ei;
            memcpy(x_best_out, x_start, D * sizeof(double));
        }
    }

    free(X_cand); free(ei_vals); free(top_idx); free(x_start);
    return -best_neg_ei;
}

/**
 * Same as gp_optimize_ei but uses Halton instead of Sobol.
 */
double gp_optimize_ei_halton(
    gp_model_t *model,
    const double *lb, const double *ub,
    double f_best,
    int n_candidates, int n_local_starts, int max_lbfgs_iter,
    double *x_best_out
) {
    int D = model->D;
    int M = n_candidates;

    double *X_cand = (double *)malloc(M * D * sizeof(double));
    halton_generate(X_cand, M, D, M, 0);

    for (int j = 0; j < D; j++) {
        double range = ub[j] - lb[j];
        for (int i = 0; i < M; i++)
            X_cand[i + j * M] = lb[j] + X_cand[i + j * M] * range;
    }

    double *ei_vals = (double *)malloc(M * sizeof(double));
    gp_acquisition_ei(model, X_cand, M, f_best, ei_vals);

    int K = n_local_starts;
    if (K > M) K = M;
    int *top_idx = (int *)malloc(K * sizeof(int));
    for (int k = 0; k < K; k++) {
        double best_val = -DBL_MAX;
        int best_i = 0;
        for (int i = 0; i < M; i++) {
            int skip = 0;
            for (int kk = 0; kk < k; kk++)
                if (top_idx[kk] == i) { skip = 1; break; }
            if (skip) continue;
            if (ei_vals[i] > best_val) { best_val = ei_vals[i]; best_i = i; }
        }
        top_idx[k] = best_i;
    }

    double best_neg_ei = -ei_vals[top_idx[0]];
    for (int j = 0; j < D; j++)
        x_best_out[j] = X_cand[top_idx[0] + j * M];

    double *x_start = (double *)malloc(D * sizeof(double));
    for (int k = 0; k < K; k++) {
        int idx = top_idx[k];
        for (int j = 0; j < D; j++)
            x_start[j] = X_cand[idx + j * M];

        double neg_ei;
        if (max_lbfgs_iter > 0)
            neg_ei = acqopt_lbfgsb_single(model, x_start, f_best, lb, ub, D, max_lbfgs_iter);
        else
            neg_ei = acqopt_perturb_single(model, x_start, f_best, lb, ub, D, 30);

        if (neg_ei < best_neg_ei) {
            best_neg_ei = neg_ei;
            memcpy(x_best_out, x_start, D * sizeof(double));
        }
    }

    free(X_cand); free(ei_vals); free(top_idx); free(x_start);
    return -best_neg_ei;
}
