/* EXPERIMENTAL: opt-in acquisition screen K* cache.
 *
 * The C suggest path screens a DETERMINISTIC candidate set (identical on
 * every call within a run) and X_train grows by one row per tell, yet
 * every suggest rebuilds the cross-kernel K(X_train, X_cand) — the
 * O(N·M·D) term that dominates screen cost (probe: ~98 % of a mean
 * screen, 23–58 % of a whole suggest at M=2048).
 *
 * This cache stores the scaled candidate set and K* (N rows used of
 * N_cap capacity, lda N_cap, M columns — gp_predict's orientation) and
 * grows it one O(M·D) row per new training point. Validity is checked
 * by VALUE against everything K* depends on:
 *   - theta snapshot (covers lengthscales + signal variance; a warm
 *     refit that lands on identical theta correctly keeps the cache)
 *   - normalize_X flag and X_min / X_range snapshots (full fits may
 *     renormalize X in place)
 *   - fit_epoch (bumped by every gp_fit: a full re-fit on different
 *     data of the same shape can never alias a stale cache)
 *   - lb / ub / M / sampler / D and row capacity
 * gp_truncate simply clamps N_cached; re-appended rows are recomputed
 * from the model's current X, so fantasy-rollback patterns stay correct.
 *
 * Bit-identity: cached values equal freshly built ones exactly on the
 * element-wise kernel path (all Matern kernels, any ARD; ARD RBF).
 * The isotropic-RBF BLAS path computes distances via GEMM, whose
 * rounding can differ between the M-column build and a 1-row append by
 * ~1 ulp — numerically irrelevant, but exact-equality tests should use
 * a Matern kernel.
 *
 * Everything here is behind model->screen_cache_enabled (default off);
 * any failure path returns -1 and callers fall back to the uncached
 * code, so behavior can only degrade to the status quo.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "picobo.h"
#include "picobo_internal.h"

struct acq_screen_cache {
    /* config key */
    int M, D, sampler;
    double* lb;            /* D */
    double* ub;            /* D */
    /* validity snapshot */
    unsigned long long fit_epoch;
    int n_theta;
    double* theta;         /* n_theta */
    int normalize_X;
    double* X_min;         /* D (valid when normalize_X) */
    double* X_range;       /* D (valid when normalize_X) */
    /* payload */
    double* X_cand;        /* M x D col-major, lda M, scaled to [lb, ub] */
    double* X_cand_eff;    /* == X_cand, or a normalized copy (owned) */
    double* kstar;         /* N_cap x M col-major, lda N_cap */
    int N_cached;          /* rows [0, N_cached) are valid */
    int N_cap;             /* row capacity of kstar */
};

void
acq_cache_notify_truncate(struct acq_screen_cache* c, int n)
{
    if (c && c->N_cached > n)
        c->N_cached = (n < 0) ? 0 : n;
}

void
acq_cache_destroy(struct acq_screen_cache* c)
{
    if (!c) return;
    free(c->lb);
    free(c->ub);
    free(c->theta);
    free(c->X_min);
    free(c->X_range);
    if (c->X_cand_eff != c->X_cand)
        free(c->X_cand_eff);
    free(c->X_cand);
    free(c->kstar);
    free(c);
}

static int
cache_matches(const struct acq_screen_cache* c, const gp_model_t* model,
              const double* lb, const double* ub, int M, int sampler)
{
    const int D = model->D;
    if (c->M != M || c->D != D || c->sampler != sampler)
        return 0;
    if (c->fit_epoch != model->fit_epoch)
        return 0;
    if (c->n_theta != model->n_theta ||
        memcmp(c->theta, model->theta,
               (size_t)model->n_theta * sizeof(double)) != 0)
        return 0;
    if (c->normalize_X != model->normalize_X)
        return 0;
    if (model->normalize_X &&
        (memcmp(c->X_min, model->X_min, (size_t)D * sizeof(double)) != 0 ||
         memcmp(c->X_range, model->X_range,
                (size_t)D * sizeof(double)) != 0))
        return 0;
    if (memcmp(c->lb, lb, (size_t)D * sizeof(double)) != 0 ||
        memcmp(c->ub, ub, (size_t)D * sizeof(double)) != 0)
        return 0;
    if (c->N_cap < model->N)
        return 0;
    return 1;
}

/* Append K* rows for training points [c->N_cached, model->N). Rows come
 * from the model's stored X (already normalized when active — gp_update
 * normalizes new points with the same stored X_min/X_range this cache
 * snapshotted, so no further transform is needed). */
static void
cache_append_rows(struct acq_screen_cache* c, const gp_model_t* model)
{
    const int N = model->N;
    for (int i = c->N_cached; i < N; i++) {
        kernel_cross(model,
                     model->X + i, 1, model->N_alloc,
                     c->X_cand_eff, c->M, c->M,
                     c->kstar + i, c->N_cap);
    }
    c->N_cached = N;
}

static struct acq_screen_cache*
cache_build(gp_model_t* model, const double* lb, const double* ub,
            int M, int sampler)
{
    const int D = model->D;
    struct acq_screen_cache* c =
        (struct acq_screen_cache*)calloc(1, sizeof(*c));
    if (!c) return NULL;

    const int N_cap = model->N_alloc;
    if (N_cap < model->N ||
        (size_t)M > SIZE_MAX / sizeof(double) / (size_t)(D > N_cap ? D : N_cap))
        { acq_cache_destroy(c); return NULL; }

    c->lb     = (double*)malloc((size_t)D * sizeof(double));
    c->ub     = (double*)malloc((size_t)D * sizeof(double));
    c->theta  = (double*)malloc((size_t)model->n_theta * sizeof(double));
    c->X_cand = (double*)malloc((size_t)M * (size_t)D * sizeof(double));
    c->kstar  = (double*)malloc((size_t)N_cap * (size_t)M * sizeof(double));
    if (!c->lb || !c->ub || !c->theta || !c->X_cand || !c->kstar) {
        acq_cache_destroy(c);
        return NULL;
    }

    /* Candidate set: identical generation + scaling to optimize_acq /
     * gp_optimize_ei_two_stage, so cached and uncached runs screen the
     * exact same points. (Only deterministic samplers reach this point;
     * acq_cache_acquire rejects uniform/lhs.) */
    acq_generate_candidates(c->X_cand, M, D, sampler);
    for (int j = 0; j < D; j++) {
        double range = ub[j] - lb[j];
        for (int i = 0; i < M; i++)
            c->X_cand[i + (size_t)j * M] =
                lb[j] + c->X_cand[i + (size_t)j * M] * range;
    }

    /* Normalized evaluation copy (mirrors gp_predict's transform). */
    c->X_cand_eff = c->X_cand;
    if (model->normalize_X) {
        c->X_min   = (double*)malloc((size_t)D * sizeof(double));
        c->X_range = (double*)malloc((size_t)D * sizeof(double));
        double* Xn = (double*)malloc((size_t)M * (size_t)D * sizeof(double));
        if (!c->X_min || !c->X_range || !Xn) {
            free(Xn);
            acq_cache_destroy(c);
            return NULL;
        }
        for (int d = 0; d < D; d++) {
            for (int m = 0; m < M; m++) {
                Xn[m + (size_t)d * M] =
                    (c->X_cand[m + (size_t)d * M] - model->X_min[d])
                    / model->X_range[d];
            }
        }
        c->X_cand_eff = Xn;
        memcpy(c->X_min, model->X_min, (size_t)D * sizeof(double));
        memcpy(c->X_range, model->X_range, (size_t)D * sizeof(double));
    }

    c->M = M;
    c->D = D;
    c->sampler = sampler;
    c->fit_epoch = model->fit_epoch;
    c->n_theta = model->n_theta;
    memcpy(c->theta, model->theta,
           (size_t)model->n_theta * sizeof(double));
    c->normalize_X = model->normalize_X;
    memcpy(c->lb, lb, (size_t)D * sizeof(double));
    memcpy(c->ub, ub, (size_t)D * sizeof(double));
    c->N_cap = N_cap;
    c->N_cached = 0;
    cache_append_rows(c, model);   /* initial fill, rows [0, N) */
    return c;
}

int
acq_cache_acquire(gp_model_t* model, const double* lb, const double* ub,
                  int M, int sampler,
                  const double** X_cand_out, const double** kstar_out,
                  int* ldk_out)
{
    if (!model || !model->fitted || model->N <= 0 || M <= 0)
        return -1;
    /* Uniform / LHS candidates are RNG-driven and differ on every call:
     * caching them would freeze the candidate set AND desynchronize the
     * global RNG stream vs the uncached path. Deterministic samplers
     * only. */
    if (sampler != GP_ACQ_SAMPLER_SOBOL && sampler != GP_ACQ_SAMPLER_HALTON)
        return -1;

    struct acq_screen_cache* c = model->screen_cache;
    if (c && !cache_matches(c, model, lb, ub, M, sampler)) {
        acq_cache_destroy(c);
        c = model->screen_cache = NULL;
    }
    if (!c) {
        c = cache_build(model, lb, ub, M, sampler);
        if (!c) return -1;
        model->screen_cache = c;
    } else {
        if (c->N_cached > model->N)   /* gp_truncate rolled data back */
            c->N_cached = model->N;
        if (c->N_cached < model->N)
            cache_append_rows(c, model);
    }

    *X_cand_out = c->X_cand;
    *kstar_out  = c->kstar;
    *ldk_out    = c->N_cap;
    return 0;
}
