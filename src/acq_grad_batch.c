/* acq_grad_batch.c — EXPERIMENTAL: batched posterior/EI value + gradient
 *
 * Shared core: mu(x), var(x) and a gradient CONTEXT (not materialized
 * gradient matrices) for all M candidates in one BLAS-3 pass. The
 * single-point path (posterior_value_grad in acq_opt.c) does 2 dtrsv + an
 * O(N*D) contraction per point; here the M triangular solves batch into
 * 2 dtrsm and the M contractions fold into 2 dgemm using
 *
 *   dmu[m,j]  =  inv_ls2[j] * ( xn[m,j] * s1[m] - G1[m,j] ) / range_j
 *   dvar[m,j] = -2 inv_ls2[j] * ( xn[m,j] * s2[m] - G2[m,j] ) / range_j
 *
 * with G1 = W1' Xt, G2 = W2' Xt (both M x D), W1[i,m] = C[i,m]*alpha[i],
 * W2[i,m] = C[i,m]*beta[i,m], beta = K^{-1} k_star (second dtrsm), s1/s2
 * column sums of W1/W2, and C the closed-form kernel-derivative factor
 * (RBF/M32/M52) matching posterior_value_grad.
 *
 * Each public entry point assembles its own outputs DIRECTLY from the
 * context (fused, column-streaming) — dmu/dvar are never materialized, so
 * the assembly costs one pass over the output arrays and nothing more:
 *   gp_posterior_grad_batch — mu, std, dmu, dstd (the modular primitive)
 *   gp_acquisition_ei_grad  — EI + d(EI)/dx (matches gp_acquisition_ei and
 *                             gp_ei_value_grad exactly)
 *
 * Cost vs the value-only screen (gp_acquisition_ei): one extra O(N^2 M)
 * dtrsm + two O(N M D) dgemm + O(N M) elementwise.
 *
 * EXPERIMENTAL: C ABI is internal-tier; may change
 * or be removed.
 */

#include <stdint.h>

#include "picobo_internal.h"

/* Gradient context filled by the core; all buffers M x D col-major (lda M)
 * or length M. Owned by the core; release with grad_ctx_free. */
typedef struct {
    double* Xn;   /* normalized candidates          (M x D) */
    double* G1;   /* W1' Xt                         (M x D) */
    double* G2;   /* W2' Xt                         (M x D) */
    double* s1;   /* column sums of W1              (M)     */
    double* s2;   /* column sums of W2              (M)     */
} grad_ctx_t;

static void
grad_ctx_free(grad_ctx_t* ctx)
{
    free(ctx->Xn); free(ctx->G1); free(ctx->G2);
    free(ctx->s1); free(ctx->s2);
    ctx->Xn = ctx->G1 = ctx->G2 = ctx->s1 = ctx->s2 = NULL;
}

/* Fills mu (M), var (M) and the gradient context. Returns 0 on success,
 * -1 on allocation failure (ctx is released, outputs untouched).
 * Assumes model->fitted && N > 0 && M > 0 and pre-checked sizes. */
static int
posterior_grad_batch_core(const gp_model_t* model,
                          const double* X_cand, int M,
                          double* mu, double* var, grad_ctx_t* ctx)
{
    const int N = model->N;
    const int N_alloc = model->N_alloc;
    const int D = model->D;
    const double sv = model->signal_var;

    /* K, C : N x M temporaries (k_star and the derivative factor; K is
     * reused in place for V = L^{-1} k_star, then beta, then W2). */
    double* K = (double*)malloc((size_t)N * (size_t)M * sizeof(double));
    double* C = (double*)malloc((size_t)N * (size_t)M * sizeof(double));
    ctx->Xn = (double*)malloc((size_t)M * (size_t)D * sizeof(double));
    ctx->G1 = (double*)malloc((size_t)M * (size_t)D * sizeof(double));
    ctx->G2 = (double*)malloc((size_t)M * (size_t)D * sizeof(double));
    ctx->s1 = (double*)malloc((size_t)M * sizeof(double));
    ctx->s2 = (double*)malloc((size_t)M * sizeof(double));
    if (!K || !C || !ctx->Xn || !ctx->G1 || !ctx->G2 || !ctx->s1 || !ctx->s2) {
        free(K); free(C); grad_ctx_free(ctx);
        return -1;
    }

    /* ── Normalize candidates into model space ─────────────────────── */
    for (int d = 0; d < D; d++) {
        for (int m = 0; m < M; m++) {
            double x = X_cand[m + (size_t)d * M];
            ctx->Xn[m + (size_t)d * M] = model->normalize_X
                ? (x - model->X_min[d]) / model->X_range[d] : x;
        }
    }

    /* ── k_star (K) and derivative factor (C), both N x M ──────────── */
    for (int m = 0; m < M; m++) {
        double* Kcol = K + (size_t)m * N;
        double* Ccol = C + (size_t)m * N;
        for (int i = 0; i < N; i++) {
            double r2 = 0.0;
            for (int d = 0; d < D; d++) {
                double dlt = ctx->Xn[m + (size_t)d * M]
                           - model->X[i + (size_t)d * N_alloc];
                r2 += dlt * dlt * model->inv_ls2[d];
            }
            double k, c;
            switch (model->kernel) {
            case GP_KERNEL_MATERN_52: {
                double r = sqrt(r2), s5r = 2.2360679774997898 * r;
                double e = exp(-s5r);
                k = sv * (1.0 + s5r + (5.0/3.0) * r2) * e;
                c = -sv * (5.0/3.0) * (1.0 + s5r) * e;
                break;
            }
            case GP_KERNEL_MATERN_32: {
                double r = sqrt(r2), s3r = 1.7320508075688772 * r;
                double e = exp(-s3r);
                k = sv * (1.0 + s3r) * e;
                c = -3.0 * sv * e;
                break;
            }
            default: {  /* RBF */
                k = sv * exp(-0.5 * r2);
                c = -k;
                break;
            }
            }
            Kcol[i] = k;
            Ccol[i] = c;
        }
    }

    /* ── mu = K' alpha + y_mean ─────────────────────────────────────── */
    {
        const char trans = 'T';
        const double one = 1.0, zero = 0.0;
        const int inc1 = 1;
        int n_rows = N, n_cols = M;
        dgemv_(&trans, &n_rows, &n_cols, &one, K, &n_rows,
               model->alpha, &inc1, &zero, mu, &inc1);
    }
    for (int m = 0; m < M; m++) mu[m] += model->y_mean;

    /* ── V = L^{-1} K (batch solve, in place), then var per column ─── */
    {
        const double one = 1.0;
        int n = N, mm = M, lda = N_alloc, ldb = N;
        dtrsm_("L", "L", "N", "N", &n, &mm, &one, model->L, &lda, K, &ldb);
    }
    {
        const double k_self_val = kernel_self(model);
        for (int m = 0; m < M; m++) {
            const double* col = K + (size_t)m * N;
            double vv = 0.0;
            for (int i = 0; i < N; i++) vv += col[i] * col[i];
            double v = k_self_val - vv;
            var[m] = (v > 0.0) ? v : 0.0;
        }
    }

    /* ── beta = L^{-T} V = K^{-1} k_star (in place) ─────────────────── */
    {
        const double one = 1.0;
        int n = N, mm = M, lda = N_alloc, ldb = N;
        dtrsm_("L", "L", "T", "N", &n, &mm, &one, model->L, &lda, K, &ldb);
    }

    /* ── W2 = C .* beta (into K) and W1 = C .* alpha (into C), with
     *    column sums s2/s1 ─────────────────────────────────────────── */
    for (int m = 0; m < M; m++) {
        double* Kcol = K + (size_t)m * N;   /* beta -> W2 */
        double* Ccol = C + (size_t)m * N;   /* C    -> W1 */
        double a2 = 0.0, a1 = 0.0;
        for (int i = 0; i < N; i++) {
            double w2 = Ccol[i] * Kcol[i];
            double w1 = Ccol[i] * model->alpha[i];
            Kcol[i] = w2;
            Ccol[i] = w1;
            a2 += w2;
            a1 += w1;
        }
        ctx->s2[m] = a2;
        ctx->s1[m] = a1;
    }

    /* ── G1 = W1' Xt, G2 = W2' Xt (both M x D, col-major lda M — the
     *    same layout as Xn, so per-column assembly streams) ─────────── */
    {
        const double one = 1.0, zero = 0.0;
        int d = D, mm = M, n = N, lda = N, ldb = N_alloc, ldc = M;
        dgemm_("T", "N", &mm, &d, &n, &one, C, &lda, model->X, &ldb,
               &zero, ctx->G1, &ldc);
        dgemm_("T", "N", &mm, &d, &n, &one, K, &lda, model->X, &ldb,
               &zero, ctx->G2, &ldc);
    }

    free(K);
    free(C);
    return 0;
}

/* Per-dimension scale factor for gradients in the ORIGINAL input space. */
static inline double
grad_scale(const gp_model_t* model, int j)
{
    double scale = model->normalize_X ? 1.0 / model->X_range[j] : 1.0;
    return model->inv_ls2[j] * scale;
}

/* Shared entry guard: GP_STATUS_OK = proceed, GP_STATUS_EINVAL = caller
 * must return that status immediately (outputs untouched). These entry
 * points are reachable through the C API, so Python-side validation is
 * not enough. */
static int
entry_ok(const gp_model_t* model, int M)
{
    if (M <= 0)
        return GP_STATUS_EINVAL;
    if (!model->fitted || model->N == 0 ||
        (size_t)M > SIZE_MAX / sizeof(double)
                        / (size_t)(model->D > 0 ? model->D : 1) ||
        (size_t)M > SIZE_MAX / sizeof(double) / (size_t)model->N_alloc)
        return GP_STATUS_EINVAL;
    return GP_STATUS_OK;
}

/* ── Public: batched posterior + gradients ─────────────────────────
 * mu_out/std_out have length M; dmu_out/dstd_out are M x D col-major
 * (lda M, same layout as X_cand). dmu_out and/or dstd_out may be NULL.
 * std/dstd conventions match gp_predict and posterior_value_grad:
 * std = sqrt(max(var, 0)); dstd = dvar / (2 std), 0 where std < 1e-12.
 * Returns GP_STATUS_OK, GP_STATUS_EINVAL on invalid arguments or an
 * unusable model, or GP_STATUS_ENOMEM on workspace allocation failure
 * (outputs untouched on any nonzero status — same contract as
 * gp_acquisition_ei). */
int
gp_posterior_grad_batch(const gp_model_t* model,
                        const double* X_cand, int M,
                        double* mu_out, double* std_out,
                        double* dmu_out, double* dstd_out)
{
    const int D = model->D;

    int st = entry_ok(model, M);
    if (st != GP_STATUS_OK)
        return st;


    double* var = (double*)malloc((size_t)M * sizeof(double));
    grad_ctx_t ctx = {0};
    if (!var ||
        posterior_grad_batch_core(model, X_cand, M, mu_out, var, &ctx) != 0) {
        free(var);
        return GP_STATUS_ENOMEM;
    }

    /* inv2s[m] = 1/(2 sigma) with the degenerate guard (reuses var). */
    double* inv2s = var;
    for (int m = 0; m < M; m++) {
        double sigma = (var[m] > 0.0) ? sqrt(var[m]) : 0.0;
        std_out[m] = sigma;
        inv2s[m] = (sigma > 1e-12) ? 0.5 / sigma : 0.0;
    }

    /* Fused per-column assembly: every access is sequential. */
    for (int j = 0; j < D; j++) {
        const double f1 = grad_scale(model, j);
        const double* xnj = ctx.Xn + (size_t)j * M;
        const double* g1  = ctx.G1 + (size_t)j * M;
        const double* g2  = ctx.G2 + (size_t)j * M;
        double* dm = dmu_out  ? dmu_out  + (size_t)j * M : NULL;
        double* ds = dstd_out ? dstd_out + (size_t)j * M : NULL;
        for (int m = 0; m < M; m++) {
            if (dm) dm[m] = f1 * (xnj[m] * ctx.s1[m] - g1[m]);
            if (ds) ds[m] = -2.0 * f1 * (xnj[m] * ctx.s2[m] - g2[m])
                            * inv2s[m];
        }
    }

    free(var);
    grad_ctx_free(&ctx);
    return GP_STATUS_OK;
}

/* ── Public: batched EI value + gradient ───────────────────────────
 * ei_out has length M; grad_out is M x D col-major (lda M):
 * grad_out[m + j*M] = d(EI)/dx_j at candidate m, original input space.
 * grad_out == NULL falls back to gp_acquisition_ei. Values/gradients
 * match gp_acquisition_ei and gp_ei_value_grad exactly. Returns
 * GP_STATUS_* (same contract as gp_posterior_grad_batch). */
int
gp_acquisition_ei_grad(const gp_model_t* model,
                       const double* X_cand, int M,
                       double f_best,
                       double* ei_out, double* grad_out)
{
    const int D = model->D;

    int st = entry_ok(model, M);
    if (st != GP_STATUS_OK)
        return st;
    if (!grad_out)     /* value-only: the standard batched screen is optimal */
        return gp_acquisition_ei(model, X_cand, M, f_best, ei_out);


    double* mu  = (double*)malloc((size_t)M * sizeof(double));
    double* var = (double*)malloc((size_t)M * sizeof(double));
    grad_ctx_t ctx = {0};
    if (!mu || !var ||
        posterior_grad_batch_core(model, X_cand, M, mu, var, &ctx) != 0) {
        free(mu); free(var);
        return GP_STATUS_ENOMEM;
    }

    /* Per-candidate coefficients so the fused assembly streams:
     *   grad[m,j] = cA[m]*dmu[m,j] + cB[m]*dvar[m,j]
     * non-degenerate: cA = -Phi(z), cB = phi(z)/(2 sigma)   (envelope
     * identity dEI = -Phi dmu + phi dsigma, dsigma = dvar/(2 sigma));
     * degenerate (sigma < 1e-12): EI ~ max(imp,0), cA = -(imp>0), cB = 0
     * — same conventions as acq_value_grad. cA/cB reuse mu/var. */
    double* cA = mu;
    double* cB = var;
    for (int m = 0; m < M; m++) {
        double sigma = (var[m] > 1e-24) ? sqrt(var[m]) : 0.0;
        double imp = f_best - mu[m];

        if (sigma < 1e-12) {
            ei_out[m] = (imp > 0.0) ? imp : 0.0;
            cA[m] = (imp > 0.0) ? -1.0 : 0.0;
            cB[m] = 0.0;
            continue;
        }

        double z = imp / sigma;
        double Phi = normal_cdf(z), phi = normal_pdf(z);
        ei_out[m] = imp * Phi + sigma * phi;
        cA[m] = -Phi;
        cB[m] = phi * 0.5 / sigma;
    }

    /* Fused per-column assembly: dmu/dvar computed inline, never stored. */
    for (int j = 0; j < D; j++) {
        const double f1 = grad_scale(model, j);
        const double* xnj = ctx.Xn + (size_t)j * M;
        const double* g1  = ctx.G1 + (size_t)j * M;
        const double* g2  = ctx.G2 + (size_t)j * M;
        double* g = grad_out + (size_t)j * M;
        for (int m = 0; m < M; m++) {
            double dmu_v  = f1 * (xnj[m] * ctx.s1[m] - g1[m]);
            double dvar_v = -2.0 * f1 * (xnj[m] * ctx.s2[m] - g2[m]);
            g[m] = cA[m] * dmu_v + cB[m] * dvar_v;
        }
    }

    free(mu); free(var);
    grad_ctx_free(&ctx);
    return GP_STATUS_OK;
}
