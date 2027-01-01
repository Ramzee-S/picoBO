/**
 * acq_opt.c — C-level acquisition function optimization.
 *
 * Two-phase approach (from GPFastR):
 *   Phase 1: Quasi-random screening (Sobol default, Halton option)
 *   Phase 2: Multi-start refinement (coordinate perturbation OR L-BFGS-B)
 *
 * Supports two objectives through one shared driver:
 *   EI  (maximize; internally minimizes -EI)      — gp_optimize_ei
 *   LCB (minimize mu - kappa*sigma directly)      — gp_optimize_lcb
 *
 * All in C. Zero Python callbacks.
 */

#include "picobo_internal.h"
#include "simd_ops.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>

/* From sobol.c */
extern void sobol_generate(double *X_out, int M, int D, int lda, int offset);

/* ── Halton sequence (kept as option) ────────────────────────── */

/* First 128 primes — one base per dimension up to PICOBO_MAX_DIM. (The
 * old 20-entry table synthesized non-prime bases for dims > 20, giving
 * degenerate projections.) */
static const int HALTON_PRIMES[128] = {
      2,   3,   5,   7,  11,  13,  17,  19,  23,  29,
     31,  37,  41,  43,  47,  53,  59,  61,  67,  71,
     73,  79,  83,  89,  97, 101, 103, 107, 109, 113,
    127, 131, 137, 139, 149, 151, 157, 163, 167, 173,
    179, 181, 191, 193, 197, 199, 211, 223, 227, 229,
    233, 239, 241, 251, 257, 263, 269, 271, 277, 281,
    283, 293, 307, 311, 313, 317, 331, 337, 347, 349,
    353, 359, 367, 373, 379, 383, 389, 397, 401, 409,
    419, 421, 431, 433, 439, 443, 449, 457, 461, 463,
    467, 479, 487, 491, 499, 503, 509, 521, 523, 541,
    547, 557, 563, 569, 571, 577, 587, 593, 599, 601,
    607, 613, 617, 619, 631, 641, 643, 647, 653, 659,
    661, 673, 677, 683, 691, 701, 709, 719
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
            int base = HALTON_PRIMES[j % 128];
            X_out[i + j * lda] = halton_value(i + offset, base);
        }
    }
}

/* ── Uniform / Latin-hypercube candidates (deterministic) ────────
 * xorshift64* with fixed seeds: like the Sobol path (fixed offset), the
 * candidate set is identical on every call — reproducible runs, no
 * global RNG state, thread-behavior unchanged. */

static inline double xs_next(unsigned long long *s) {
    unsigned long long x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    /* top 53 bits -> [0, 1) */
    return (double)((x * 2685821657736338717ULL) >> 11) / 9007199254740992.0;
}

static void uniform_generate(double *X_out, int M, int D, int lda) {
    unsigned long long s = 0x9E3779B97F4A7C15ULL;
    for (int j = 0; j < D; j++)
        for (int i = 0; i < M; i++)
            X_out[i + j * lda] = xs_next(&s);
}

static void lhs_generate(double *X_out, int M, int D, int lda) {
    unsigned long long s = 0xD1B54A32D192ED03ULL;
    int *perm = (int *)malloc(M * sizeof(int));
    if (!perm) { uniform_generate(X_out, M, D, lda); return; }
    for (int j = 0; j < D; j++) {
        for (int i = 0; i < M; i++) perm[i] = i;
        for (int i = M - 1; i > 0; i--) {         /* Fisher-Yates */
            int k = (int)(xs_next(&s) * (i + 1));
            if (k > i) k = i;
            int t = perm[i]; perm[i] = perm[k]; perm[k] = t;
        }
        /* one jittered point per stratum */
        for (int i = 0; i < M; i++)
            X_out[i + j * lda] = (perm[i] + xs_next(&s)) / M;
    }
    free(perm);
}

/* Shared candidate generation (also used by acq_cache.c): the exact
 * per-sampler calls the screen drivers use, [0,1]^D, col-major lda M. */
void
acq_generate_candidates(double* X_out, int M, int D, int sampler)
{
    switch (sampler) {
    case GP_ACQ_SAMPLER_HALTON:  halton_generate(X_out, M, D, M, 0); break;
    case GP_ACQ_SAMPLER_UNIFORM: uniform_generate(X_out, M, D, M);   break;
    case GP_ACQ_SAMPLER_LHS:     lhs_generate(X_out, M, D, M);       break;
    default:                     sobol_generate(X_out, M, D, M, 1);  break;
    }
}

/* ── Objective descriptor ─────────────────────────────────────── */
/* The driver minimizes obj(x):
 *   EI mode  : obj = -EI(x)             (params: f_best)
 *   LCB mode : obj = mu(x) - kappa*sigma(x)   (params: kappa)   */

typedef struct {
    int    is_lcb;   /* 0 = EI, 1 = LCB */
    double f_best;   /* EI only */
    double kappa;    /* LCB only */
} acq_obj_t;

/* ── Shared posterior value+gradient core ─────────────────────────
 *
 * Computes mu(x), sigma(x) and (optionally) dmu/dx, dvar/dx at a single
 * point x in the ORIGINAL input space, using the model's Cholesky factor.
 *   dmu/dx_j   = sum_i alpha_i · dk_i/dx_j
 *   dvar/dx_j  = -2 · sum_i beta_i · dk_i/dx_j,  beta = K^{-1} k_s
 * For picoBO's kernels (r2 = sum_d inv_ls2[d]·Δ_d², Δ_d = xn_d - Xn_id):
 *   dk_i/dxn_j = C_i · inv_ls2[j] · Δ_ij, with
 *     RBF : C_i = -k_i
 *     M52 : C_i = -sv·(5/3)·(1 + sqrt5·r)·e^{-sqrt5·r}
 *     M32 : C_i = -3·sv·e^{-sqrt3·r}
 * A trailing chain-rule factor 1/X_range[j] maps the gradient back to the
 * original (un-normalized) input space. Matches gp_predict exactly.
 *
 * Returns 0 on success, -1 on allocation failure (outputs untouched).
 */
static int
posterior_value_grad(gp_model_t *model, const double *x,
                     double *mu_out, double *var_out,
                     double *dmu, double *dvar, int D)
{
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
        return -1;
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
        if (dvar) {
            for (int i = 0; i < N; i++) beta[i] = v[i];
            dtrsv_("L", "T", "N", &N, model->L, &N_alloc, beta, &inc);
        }
    }
    double vv = 0.0;
    for (int i = 0; i < N; i++) vv += v[i] * v[i];
    double var = kernel_self(model) - vv;
    if (var < 0.0) var = 0.0;

    *mu_out = mu;
    *var_out = var;

    if (dmu || dvar) {
        for (int j = 0; j < D; j++) {
            double sa = 0.0, sb = 0.0;
            for (int i = 0; i < N; i++) {
                double dlt = xn[j] - model->X[i + (size_t)j * N_alloc];
                double wc = Cvec[i] * dlt;
                sa += model->alpha[i] * wc;
                if (dvar) sb += beta[i] * wc;
            }
            double scale = model->normalize_X ? 1.0 / model->X_range[j] : 1.0;
            if (dmu)  dmu[j]  = model->inv_ls2[j] * sa * scale;
            if (dvar) dvar[j] = -2.0 * model->inv_ls2[j] * sb * scale;
        }
    }

    free(k_s); free(Cvec); free(v); free(beta);
    return 0;
}

/* ── Objective value (no gradient), via gp_predict ────────────── */

static double acq_value_at(gp_model_t *model, const double *x,
                           const acq_obj_t *obj) {
    double mean, std;
    gp_predict(model, x, 1, &mean, &std);

    if (obj->is_lcb)
        return mean - obj->kappa * std;

    /* EI (negated for minimization) */
    if (std < 1e-12)
        return (mean < obj->f_best) ? -(obj->f_best - mean) : 0.0;
    double z = (obj->f_best - mean) / std;
    return -((obj->f_best - mean) * normal_cdf(z) + std * normal_pdf(z));
}

/* ── Objective value + analytic gradient ──────────────────────────
 *
 * EI:  EI = (f_best - mu)·Phi(z) + sigma·phi(z),  z = (f_best - mu)/sigma,
 *      with the envelope identity dEI = -Phi(z)·dmu + phi(z)·dsigma
 *      (the terms through z cancel). Returns -EI and d(-EI)/dx.
 * LCB: LCB = mu - kappa·sigma; dLCB = dmu - kappa·dsigma.
 * Both use dsigma = dvar / (2·sigma) with a degenerate-sigma guard.
 */
static double
acq_value_grad(gp_model_t *model, const double *x,
               const acq_obj_t *obj, double *grad, int D)
{
    double mu, var;
    double dmu[PICOBO_MAX_DIM], dvar[PICOBO_MAX_DIM];

    if (posterior_value_grad(model, x, &mu, &var,
                             grad ? dmu : NULL,
                             grad ? dvar : NULL, D) != 0)
        return acq_value_at(model, x, obj);   /* fall back to value-only */

    double sigma = (var > 1e-24) ? sqrt(var) : 0.0;

    if (obj->is_lcb) {
        if (grad) {
            for (int j = 0; j < D; j++) {
                double dsig = (sigma > 1e-12) ? dvar[j] / (2.0 * sigma) : 0.0;
                grad[j] = dmu[j] - obj->kappa * dsig;
            }
        }
        return mu - obj->kappa * sigma;
    }

    /* EI */
    double imp = obj->f_best - mu;

    if (sigma < 1e-12) {
        /* Degenerate: EI ~ max(imp,0); grad ~ dmu (through the imp term). */
        double neg = (imp > 0.0) ? -imp : 0.0;
        if (grad)
            for (int j = 0; j < D; j++)
                grad[j] = (imp > 0.0) ? dmu[j] : 0.0;
        return neg;
    }

    double z = imp / sigma;
    double Phi = normal_cdf(z), phi = normal_pdf(z);
    double neg = -(imp * Phi + sigma * phi);

    if (grad) {
        for (int j = 0; j < D; j++) {
            double dsig = dvar[j] / (2.0 * sigma);
            double dEI  = -Phi * dmu[j] + phi * dsig;
            grad[j] = -dEI;
        }
    }
    return neg;
}

/* Public wrapper: EI value and its analytical gradient d(EI)/dx at a single
 * point x (original input space). Returns EI; fills grad_out (length D) if
 * non-NULL. Useful for gradient-based acquisition and for testing. */
double gp_ei_value_grad(gp_model_t *model, const double *x,
                        double f_best, double *grad_out)
{
    acq_obj_t obj = {0, f_best, 0.0};
    double neg = acq_value_grad(model, x, &obj, grad_out, model->D);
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
    gp_model_t *model, double *x, const acq_obj_t *obj,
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
    if (!nbd || !lo || !up || !g || !wa || !iwa) {
        /* Skip refinement on allocation failure: +inf never beats the
         * screening result, so the caller keeps its argmin unchanged. */
        free(nbd); free(lo); free(up); free(g); free(wa); free(iwa);
        return INFINITY;
    }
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
            f = acq_value_grad(model, x, obj, g, D);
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
    gp_model_t *model, double *x, const acq_obj_t *obj,
    const double *lb, const double *ub, int D, int max_iter
) {
    double best_val = acq_value_at(model, x, obj);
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
            double f_plus = acq_value_at(model, x_try, obj);
            if (f_plus < best_val) {
                best_val = f_plus;
                memcpy(x, x_try, D * sizeof(double));
                improved = 1;
                continue;
            }

            /* Try negative perturbation */
            x_try[d] = fmax(x[d] - step, lb[d]);
            double f_minus = acq_value_at(model, x_try, obj);
            if (f_minus < best_val) {
                best_val = f_minus;
                x[d] = x_try[d];
                improved = 1;
            }
        }

        if (!improved) break;  /* Converged */
    }
    return best_val;
}

/* ── Shared optimization driver ───────────────────────────────── */

/**
 * Optimize an acquisition objective entirely in C.
 *
 * Algorithm:
 *   1. Generate quasi-random candidates (Sobol or Halton)
 *   2. Batch-evaluate the acquisition at all candidates
 *   3. Take top-K candidates
 *   4. Refine each with L-BFGS-B or coordinate perturbation
 *   5. Return best of {screening best, refined points}
 *
 * Returns the best objective value (minimized: -EI or LCB).
 */
static double optimize_acq(
    gp_model_t *model,
    const double *lb, const double *ub,
    const acq_obj_t *obj, int sampler,
    int n_candidates, int n_local_starts, int max_lbfgs_iter,
    double *x_best_out
) {
    int D = model->D;
    int M = n_candidates;

    /* Guard argument domains and allocation results: this entry point is
     * reachable through the C API, so Python-side validation alone is not
     * enough. NAN signals invalid arguments or allocation failure
     * (x_best_out is left untouched); no finite acquisition value is NAN. */
    if (M <= 0 || D <= 0 ||
        (size_t)M > SIZE_MAX / sizeof(double) / (size_t)D)
        return NAN;

    double *X_cand   = (double *)malloc((size_t)M * (size_t)D * sizeof(double));
    double *obj_vals = (double *)malloc((size_t)M * sizeof(double));
    if (!X_cand || !obj_vals) {
        free(X_cand); free(obj_vals);
        return NAN;
    }

    /* ── Step 1: Screening candidates (see GP_ACQ_SAMPLER_*) ──
     * EXPERIMENTAL: with the screen K* cache enabled (acq_cache.c) the
     * static candidate set and its cross-kernel come from the cache;
     * any cache failure falls back to the stock path below, so behavior
     * can only degrade to the status quo. `cand` is what the later
     * steps read — either the cache's buffer or the local X_cand. */
    const double *cand = X_cand;
    const double *ck = NULL;
    int cldk = 0;
    int cached = 0;
    if (model->screen_cache_enabled) {
        const double *cc = NULL;
        if (acq_cache_acquire(model, lb, ub, M, sampler,
                              &cc, &ck, &cldk) == 0) {
            cached = 1;
            cand = cc;
        }
    }
    if (!cached) {
        acq_generate_candidates(X_cand, M, D, sampler);

        /* Scale [0,1] → [lb, ub] */
        for (int j = 0; j < D; j++) {
            double range = ub[j] - lb[j];
            for (int i = 0; i < M; i++) {
                X_cand[i + j * M] = lb[j] + X_cand[i + j * M] * range;
            }
        }
    }

    /* ── Step 2: Batch evaluation (obj_vals: smaller = better) ── */
    int evaluated = 0;
    if (cached) {
        if (obj->is_lcb) {
            evaluated = (gp_acquisition_lcb_prebuilt(
                model, M, ck, cldk, obj->kappa, obj_vals) == 0);
        } else if (gp_acquisition_ei_prebuilt(
                model, M, ck, cldk, obj->f_best, obj_vals) == 0) {
            for (int i = 0; i < M; i++) obj_vals[i] = -obj_vals[i];
            evaluated = 1;
        }
    }
    if (!evaluated) {
        int st;
        if (obj->is_lcb) {
            st = gp_acquisition_lcb(model, cand, M, obj->kappa, obj_vals);
        } else {
            st = gp_acquisition_ei(model, cand, M, obj->f_best, obj_vals);
            if (st == GP_STATUS_OK)
                for (int i = 0; i < M; i++) obj_vals[i] = -obj_vals[i];
        }
        if (st != GP_STATUS_OK) {
            free(X_cand); free(obj_vals);
            return NAN;
        }
    }

    /* ── Step 3: Top-K selection (lowest obj_vals) ──
     * K = 0 (screen-only, no refinement) is valid: the loops below run
     * zero times and the screening argmin is returned as-is. */
    int K = n_local_starts;
    if (K > M) K = M;
    if (K < 0) K = 0;
    int *top_idx = (int *)malloc((size_t)(K > 0 ? K : 1) * sizeof(int));
    if (!top_idx) {
        free(X_cand); free(obj_vals);
        return NAN;
    }
    for (int k = 0; k < K; k++) {
        double best_val = DBL_MAX;
        int best_i = 0;
        for (int i = 0; i < M; i++) {
            int skip = 0;
            for (int kk = 0; kk < k; kk++)
                if (top_idx[kk] == i) { skip = 1; break; }
            if (skip) continue;
            if (obj_vals[i] < best_val) { best_val = obj_vals[i]; best_i = i; }
        }
        top_idx[k] = best_i;
    }

    /* Initialize best from screening (direct argmin: also correct for K=0,
     * where top_idx holds no entries) */
    int scr_best = 0;
    for (int i = 1; i < M; i++)
        if (obj_vals[i] < obj_vals[scr_best]) scr_best = i;
    double best_obj = obj_vals[scr_best];
    for (int j = 0; j < D; j++)
        x_best_out[j] = cand[scr_best + j * M];

    /* ── Step 4: Multi-start refinement ── */
    double *x_start = (double *)malloc((size_t)D * sizeof(double));
    if (!x_start) {
        /* Screening argmin is already in x_best_out — return it. */
        free(X_cand); free(obj_vals); free(top_idx);
        return best_obj;
    }
    for (int k = 0; k < K; k++) {
        int idx = top_idx[k];
        for (int j = 0; j < D; j++)
            x_start[j] = cand[idx + j * M];

        double val;
        if (max_lbfgs_iter > 0) {
            /* L-BFGS-B refinement (stronger, slower) */
            val = acqopt_lbfgsb_single(
                model, x_start, obj, lb, ub, D, max_lbfgs_iter);
        } else {
            /* Coordinate perturbation (GPFastR-style, faster) */
            val = acqopt_perturb_single(
                model, x_start, obj, lb, ub, D, 30);
        }

        if (val < best_obj) {
            best_obj = val;
            memcpy(x_best_out, x_start, D * sizeof(double));
        }
    }

    free(X_cand); free(obj_vals); free(top_idx); free(x_start);
    return best_obj;
}

/* ── Public API ───────────────────────────────────────────────── */

double gp_optimize_ei(
    gp_model_t *model,
    const double *lb, const double *ub,
    double f_best,
    int n_candidates, int n_local_starts, int max_lbfgs_iter,
    double *x_best_out
) {
    acq_obj_t obj = {0, f_best, 0.0};
    double best = optimize_acq(model, lb, ub, &obj, 0,
                               n_candidates, n_local_starts, max_lbfgs_iter,
                               x_best_out);
    return -best;   /* best EI value (positive = improvement expected) */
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
    acq_obj_t obj = {0, f_best, 0.0};
    double best = optimize_acq(model, lb, ub, &obj, GP_ACQ_SAMPLER_HALTON,
                               n_candidates, n_local_starts, max_lbfgs_iter,
                               x_best_out);
    return -best;
}

/**
 * Like gp_optimize_ei but with an explicit screening sampler
 * (GP_ACQ_SAMPLER_SOBOL / _HALTON / _UNIFORM / _LHS). Unknown values fall
 * back to Sobol.
 */
double gp_optimize_ei_sampler(
    gp_model_t *model,
    const double *lb, const double *ub,
    double f_best,
    int n_candidates, int n_local_starts, int max_lbfgs_iter,
    int sampler,
    double *x_best_out
) {
    acq_obj_t obj = {0, f_best, 0.0};
    double best = optimize_acq(model, lb, ub, &obj, sampler,
                               n_candidates, n_local_starts, max_lbfgs_iter,
                               x_best_out);
    return -best;
}

/* qsort comparator for ascending doubles (two-stage stage-1 selection). */
static int cmp_double_asc(const void *a, const void *b)
{
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

/**
 * EXPERIMENTAL — two-stage EI maximization.
 *
 *   Stage 1: screen n_candidates quasi-random points by posterior MEAN only
 *            (gp_predict with std_out = NULL — skips the O(N^2 M) triangular
 *            solve), keep the n_stage2 lowest-mean candidates.
 *   Stage 2: full EI over those n_stage2 candidates, then the usual
 *            multi-start refinement (L-BFGS-B or coordinate perturbation)
 *            from the top n_local_starts.
 *
 * Rationale: a large cheap stage-1
 * buys basin *coverage*; EI only needs evaluating near the low-mean field.
 * In single-step experiments this matched/beat a blind EI screen of half
 * the size on quality at lower cost.
 *
 * Same conventions as gp_optimize_ei: deterministic candidate sets, returns
 * the best EI found (positive), NAN on invalid arguments or allocation
 * failure (x_best_out untouched). n_stage2 is clamped to [1, n_candidates].
 * May change or be removed.
 */
double gp_optimize_ei_two_stage(
    gp_model_t *model,
    const double *lb, const double *ub,
    double f_best,
    int n_candidates, int n_stage2,
    int n_local_starts, int max_lbfgs_iter,
    int sampler,
    double *x_best_out
) {
    const int D = model->D;
    const int M = n_candidates;

    if (M <= 0 || D <= 0 ||
        (size_t)M > SIZE_MAX / sizeof(double) / (size_t)D)
        return NAN;
    int K2 = n_stage2;
    if (K2 < 1) K2 = 1;
    if (K2 > M) K2 = M;

    double *X_cand = (double *)malloc((size_t)M * (size_t)D * sizeof(double));
    double *mu     = (double *)malloc((size_t)M * sizeof(double));
    double *mu_srt = (double *)malloc((size_t)M * sizeof(double));
    double *X2     = (double *)malloc((size_t)K2 * (size_t)D * sizeof(double));
    double *obj2   = (double *)malloc((size_t)K2 * sizeof(double));
    int    *idx2   = (int *)malloc((size_t)K2 * sizeof(int));
    if (!X_cand || !mu || !mu_srt || !X2 || !obj2 || !idx2) {
        free(X_cand); free(mu); free(mu_srt); free(X2); free(obj2); free(idx2);
        return NAN;
    }

    /* ── Stage 1a: candidates (same samplers as optimize_acq) ──
     * EXPERIMENTAL: with the screen K* cache enabled, candidates and
     * their cross-kernel come from the cache (see optimize_acq). */
    const double *cand = X_cand;
    const double *ck = NULL;
    int cldk = 0;
    int cached = 0;
    if (model->screen_cache_enabled) {
        const double *cc = NULL;
        if (acq_cache_acquire(model, lb, ub, M, sampler,
                              &cc, &ck, &cldk) == 0) {
            cached = 1;
            cand = cc;
        }
    }
    if (!cached) {
        acq_generate_candidates(X_cand, M, D, sampler);
        for (int j = 0; j < D; j++) {
            double range = ub[j] - lb[j];
            for (int i = 0; i < M; i++)
                X_cand[i + (size_t)j * M] =
                    lb[j] + X_cand[i + (size_t)j * M] * range;
        }
    }

    /* ── Stage 1b: mean-only screen + lowest-mean selection ── */
    if (!cached ||
        gp_predict_prebuilt(model, M, ck, cldk, mu, NULL) != 0)
        gp_predict(model, cand, M, mu, NULL);

    memcpy(mu_srt, mu, (size_t)M * sizeof(double));
    qsort(mu_srt, (size_t)M, sizeof(double), cmp_double_asc);
    {
        double thresh = mu_srt[K2 - 1];
        int n_sel = 0;
        for (int i = 0; i < M && n_sel < K2; i++)
            if (mu[i] <= thresh)
                idx2[n_sel++] = i;
        K2 = n_sel;   /* NaN means could shrink the selection; keep actual */
    }
    if (K2 < 1) {   /* pathological (all-NaN means) — no usable candidates */
        free(X_cand); free(mu); free(mu_srt); free(X2); free(obj2); free(idx2);
        return NAN;
    }

    /* ── Stage 2: full EI on the selected candidates ── */
    for (int k = 0; k < K2; k++)
        for (int j = 0; j < D; j++)
            X2[k + (size_t)j * K2] = cand[idx2[k] + (size_t)j * M];
    int evaluated2 = 0;
    if (cached) {
        /* Gather the selected K* columns (lda N) so stage 2 skips its
         * kernel rebuild too; packed layout matches the uncached call. */
        const int N = model->N;
        double *ks2 = (double *)malloc((size_t)N * (size_t)K2
                                       * sizeof(double));
        if (ks2) {
            for (int k = 0; k < K2; k++)
                memcpy(ks2 + (size_t)k * N,
                       ck + (size_t)idx2[k] * cldk,
                       (size_t)N * sizeof(double));
            if (gp_acquisition_ei_prebuilt(model, K2, ks2, N,
                                           f_best, obj2) == 0)
                evaluated2 = 1;
            free(ks2);
        }
    }
    if (!evaluated2 &&
        gp_acquisition_ei(model, X2, K2, f_best, obj2) != GP_STATUS_OK) {
        free(X_cand); free(mu); free(mu_srt); free(X2); free(obj2);
        free(idx2);
        return NAN;
    }
    for (int k = 0; k < K2; k++) obj2[k] = -obj2[k];   /* minimize -EI */

    /* Best from stage 2 (screen result before refinement) */
    int scr_best = 0;
    for (int k = 1; k < K2; k++)
        if (obj2[k] < obj2[scr_best]) scr_best = k;
    double best_obj = obj2[scr_best];
    for (int j = 0; j < D; j++)
        x_best_out[j] = X2[scr_best + (size_t)j * K2];

    /* ── Stage 3: multi-start refinement (same dispatch as optimize_acq) ── */
    int K = n_local_starts;
    if (K > K2) K = K2;
    if (K < 0) K = 0;
    double *x_start = (double *)malloc((size_t)D * sizeof(double));
    int *picked = (K > 0)
        ? (int *)malloc((size_t)K * sizeof(int)) : NULL;
    if (x_start && (K == 0 || picked)) {
        acq_obj_t obj = {0, f_best, 0.0};
        /* top-K selection among the K2 stage-2 values (K is small) */
        for (int k = 0; k < K; k++) {
            double best_val = DBL_MAX;
            int best_i = -1;
            for (int i = 0; i < K2; i++) {
                int skip = 0;
                for (int kk = 0; kk < k; kk++)
                    if (picked[kk] == i) { skip = 1; break; }
                if (skip) continue;
                if (obj2[i] < best_val) { best_val = obj2[i]; best_i = i; }
            }
            if (best_i < 0) break;
            picked[k] = best_i;

            for (int j = 0; j < D; j++)
                x_start[j] = X2[best_i + (size_t)j * K2];

            double val;
            if (max_lbfgs_iter > 0) {
                val = acqopt_lbfgsb_single(
                    model, x_start, &obj, lb, ub, D, max_lbfgs_iter);
            } else {
                val = acqopt_perturb_single(
                    model, x_start, &obj, lb, ub, D, 30);
            }
            if (val < best_obj) {
                best_obj = val;
                memcpy(x_best_out, x_start, (size_t)D * sizeof(double));
            }
        }
    }
    /* allocation failure: stage-2 argmax is already in x_best_out. */
    free(x_start);
    free(picked);

    free(X_cand); free(mu); free(mu_srt); free(X2); free(obj2); free(idx2);
    return -best_obj;   /* best EI value (positive = improvement expected) */
}

/**
 * Minimize LCB(x) = mu(x) - kappa*sigma(x). Same two-phase machinery as
 * gp_optimize_ei. Returns the best (lowest) LCB value found.
 */
double gp_optimize_lcb(
    gp_model_t *model,
    const double *lb, const double *ub,
    double kappa,
    int n_candidates, int n_local_starts, int max_lbfgs_iter,
    double *x_best_out
) {
    acq_obj_t obj = {1, 0.0, kappa};
    return optimize_acq(model, lb, ub, &obj, 0,
                        n_candidates, n_local_starts, max_lbfgs_iter,
                        x_best_out);
}
