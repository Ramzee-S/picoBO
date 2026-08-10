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

/* ── Analytical EI value + gradient ──────────────────────────────
 *
 * EI(x) = (f_best - mu)·Phi(z) + sigma·phi(z),  z = (f_best - mu)/sigma
 * with the standard envelope identity dEI = -Phi(z)·dmu + phi(z)·dsigma
 * (the terms through z cancel). We need dmu/dx and dsigma/dx:
 *   dmu/dx_j   = sum_i alpha_i · dk_i/dx_j
 *   dvar/dx_j  = -2 · sum_i beta_i · dk_i/dx_j,  beta = K^{-1} k_s
 *   dsigma/dx_j = dvar/dx_j / (2·sigma)
 * For picoBO's kernels (r2 = sum_d inv_ls2[d]·Δ_d², Δ_d = xn_d - Xn_id):
 *   dk_i/dxn_j = C_i · inv_ls2[j] · Δ_ij, with
 *     RBF : C_i = -k_i
 *     M52 : C_i = -sv·(5/3)·(1 + sqrt5·r)·e^{-sqrt5·r}
 *     M32 : C_i = -3·sv·e^{-sqrt3·r}
 * A trailing chain-rule factor 1/X_range[j] maps the gradient back to the
 * original (un-normalized) input space. Matches gp_predict's mean/var exactly.
 */
static double neg_ei_and_grad_analytic(
    gp_model_t *model, const double *x, double f_best,
    double *grad, int D, const double *lb, const double *ub
) {
    (void)lb; (void)ub;
    const int N = model->N;
    const int N_alloc = model->N_alloc;
    const double sv = model->signal_var;

    double xn[PICOBO_MAX_DIM];
    for (int j = 0; j < D; j++)
        xn[j] = model->normalize_X
              ? (x[j] - model->X_min[j]) / model->X_range[j] : x[j];

    double *k_s  = (double *)malloc((size_t)N * sizeof(double));
    double *Cvec = (double *)malloc((size_t)N * sizeof(double));
    double *v    = (double *)malloc((size_t)N * sizeof(double));
    double *beta = (double *)malloc((size_t)N * sizeof(double));
    if (!k_s || !Cvec || !v || !beta) {
        free(k_s); free(Cvec); free(v); free(beta);
        return neg_ei_at(model, x, f_best);   /* fall back to value-only */
    }

    for (int i = 0; i < N; i++) {
        double r2 = 0.0;
        for (int j = 0; j < D; j++) {
            double dlt = xn[j] - model->X[i + (size_t)j * N_alloc];
            r2 += dlt * dlt * model->inv_ls2[j];
        }
        double k, C;
        switch (model->kernel) {
        case GP_KERNEL_MATERN_52: {
            double r = sqrt(r2), s5r = 2.2360679774997898 * r, e = exp(-s5r);
            k = sv * (1.0 + s5r + (5.0/3.0) * r2) * e;
            C = -sv * (5.0/3.0) * (1.0 + s5r) * e;
            break;
        }
        case GP_KERNEL_MATERN_32: {
            double r = sqrt(r2), s3r = 1.7320508075688772 * r, e = exp(-s3r);
            k = sv * (1.0 + s3r) * e;
            C = -3.0 * sv * e;
            break;
        }
        default: {  /* RBF */
            k = sv * exp(-0.5 * r2);
            C = -k;
            break;
        }
        }
        k_s[i] = k;
        Cvec[i] = C;
        v[i] = k;      /* v will be overwritten with L^{-1} k_s */
    }

    /* mu = k_s' alpha + y_mean */
    double mu = model->y_mean;
    for (int i = 0; i < N; i++) mu += k_s[i] * model->alpha[i];

    /* v = L^{-1} k_s ; beta = L^{-T} v = K^{-1} k_s */
    {
        const int inc = 1;
        dtrsv_("L", "N", "N", &N, model->L, &N_alloc, v, &inc);
        for (int i = 0; i < N; i++) beta[i] = v[i];
        dtrsv_("L", "T", "N", &N, model->L, &N_alloc, beta, &inc);
    }
    double vv = 0.0;
    for (int i = 0; i < N; i++) vv += v[i] * v[i];
    double var = kernel_self(model) - vv;
    double sigma = (var > 1e-24) ? sqrt(var) : 0.0;

    double imp = f_best - mu;

    if (sigma < 1e-12) {
        /* Degenerate: EI ~ max(imp,0); grad ~ -dmu (through the imp term). */
        double neg = (imp > 0.0) ? -imp : 0.0;
        if (grad) {
            for (int j = 0; j < D; j++) {
                double s = 0.0;
                for (int i = 0; i < N; i++)
                    s += model->alpha[i] * Cvec[i]
                       * (xn[j] - model->X[i + (size_t)j * N_alloc]);
                double dmu = model->inv_ls2[j] * s;
                double scale = model->normalize_X ? 1.0 / model->X_range[j] : 1.0;
                grad[j] = (imp > 0.0) ? (dmu * scale) : 0.0;  /* d(neg)/dx = dmu */
            }
        }
        free(k_s); free(Cvec); free(v); free(beta);
        return neg;
    }

    double z = imp / sigma;
    double Phi = normal_cdf(z), phi = normal_pdf(z);
    double neg = -(imp * Phi + sigma * phi);

    if (grad) {
        for (int j = 0; j < D; j++) {
            double sa = 0.0, sb = 0.0;
            for (int i = 0; i < N; i++) {
                double dlt = xn[j] - model->X[i + (size_t)j * N_alloc];
                double wc = Cvec[i] * dlt;
                sa += model->alpha[i] * wc;
                sb += beta[i] * wc;
            }
            double dmu  = model->inv_ls2[j] * sa;
            double dvar = -2.0 * model->inv_ls2[j] * sb;
            double dsig = dvar / (2.0 * sigma);
            double dEI  = -Phi * dmu + phi * dsig;          /* d(EI)/dxn_j */
            double scale = model->normalize_X ? 1.0 / model->X_range[j] : 1.0;
            grad[j] = -dEI * scale;                          /* d(neg_EI)/dx_j */
        }
    }

    free(k_s); free(Cvec); free(v); free(beta);
    return neg;
}

/* Public wrapper: EI value and its analytical gradient d(EI)/dx at a single
 * point x (original input space). Returns EI; fills grad_out (length D) if
 * non-NULL. Useful for gradient-based acquisition and for testing. */
double gp_ei_value_grad(gp_model_t *model, const double *x,
                        double f_best, double *grad_out)
{
    double neg = neg_ei_and_grad_analytic(model, x, f_best, grad_out,
                                          model->D, NULL, NULL);
    if (grad_out)
        for (int j = 0; j < model->D; j++) grad_out[j] = -grad_out[j];
    return -neg;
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
            f = neg_ei_and_grad_analytic(model, x, f_best, g, D, lb, ub);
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
