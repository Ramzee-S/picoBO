/* utils.c — Utility functions for picoBO
 *
 * Precomputed lengthscale cache, dynamic buffer management, and RNG.
 */

#include "picobo_internal.h"
#include <stdint.h>

/* ── xorshift64 RNG state (file-scoped) ──────────────────────── */
static uint64_t rng_state = 0x123456789ABCDEF0ULL;

static uint64_t xorshift64(void)
{
    uint64_t s = rng_state;
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    rng_state = s;
    return s;
}

/* ── picobo_seed_rng ────────────────────────────────────────── */
void picobo_seed_rng(unsigned int seed)
{
    /* Ensure non-zero state (xorshift64 has an absorbing zero) */
    rng_state = (uint64_t)seed;
    if (rng_state == 0)
        rng_state = 0x123456789ABCDEF0ULL;
}

/* ── gp_seed_rng (public) ───────────────────────────────────────
 * Seed the library-global RNG used by hyperparameter-optimization
 * restarts. Fits are deterministic given the data and a seed set
 * immediately beforehand; without seeding, consecutive fits consume
 * successive draws from the shared stream and may land on slightly
 * different (equally valid) hyperparameters. */
void gp_seed_rng(unsigned int seed)
{
    picobo_seed_rng(seed);
}

/* ── picobo_rand_uniform ────────────────────────────────────── */
double picobo_rand_uniform(double lo, double hi)
{
    /* Map 64-bit integer to [0, 1) then scale to [lo, hi) */
    double u = (double)(xorshift64() >> 11) * (1.0 / 9007199254740992.0);
    return lo + u * (hi - lo);
}

/* ── picobo_gather_rows ─────────────────────────────────────── */
double* picobo_gather_rows(const double* X_cm, int N, int lda, int D)
{
    double* Xr = (double*)malloc((size_t)N * (size_t)D * sizeof(double));
    if (!Xr) return NULL;
    for (int i = 0; i < N; i++)
        for (int d = 0; d < D; d++)
            Xr[i * D + d] = X_cm[i + (size_t)d * lda];
    return Xr;
}

/* ── picobo_precompute_inv_ls2 ──────────────────────────────── */
void picobo_precompute_inv_ls2(gp_model_t* model)
{
    const int D = model->D;

    switch (model->ard_mode) {
    case GP_ARD_ISOTROPIC: {
        /* Single shared lengthscale: theta[0] = log(ls) */
        double inv = exp(-2.0 * model->theta[0]);
        for (int d = 0; d < D; d++)
            model->inv_ls2[d] = inv;
        break;
    }
    case GP_ARD_GROUPED: {
        /* Group lengthscales: theta[g] = log(ls_g) */
        for (int d = 0; d < D; d++) {
            int g = model->dim_to_group[d];
            model->inv_ls2[d] = exp(-2.0 * model->theta[g]);
        }
        break;
    }
    case GP_ARD_FULL: {
        /* Per-dimension: theta[d] = log(ls_d) */
        for (int d = 0; d < D; d++)
            model->inv_ls2[d] = exp(-2.0 * model->theta[d]);
        break;
    }
    }

    /* Signal variance: last kernel hyperparameter (before noise if learn_noise) */
    model->signal_var = exp(model->theta[gp_sv_index(model)]);
}

/* ── picobo_ensure_capacity ─────────────────────────────────── */
int picobo_ensure_capacity(gp_model_t* model, int N_needed)
{
    if (N_needed <= model->N_alloc)
        return 0;

    const int D        = model->D;
    const int old_cap  = model->N_alloc;
    int new_cap        = (int)(old_cap * 1.5);
    if (new_cap < N_needed + 64)
        new_cap = N_needed + 64;
    if (new_cap < 256)
        new_cap = 256;

    /* Allocate ALL replacement buffers up front. Only if every allocation
     * succeeds do we copy the retained data, free the old buffers, and swap
     * the new ones in. On any failure we free the partial set and leave the
     * model completely untouched, so a failed growth can never destroy valid
     * existing storage (the previous code freed each old buffer immediately
     * after allocating its replacement, so an OOM mid-way left the model with
     * NULL pointers at the new capacity). Returns 0 on success, -1 on OOM. */
    double* new_X     = (double*)calloc((size_t)new_cap * D, sizeof(double));
    double* new_y     = (double*)calloc((size_t)new_cap, sizeof(double));
    double* new_fn    = (double*)calloc((size_t)new_cap, sizeof(double));
    double* new_L     = (double*)calloc((size_t)new_cap * new_cap, sizeof(double));
    double* new_alpha = (double*)calloc((size_t)new_cap, sizeof(double));
    double* new_Kinv  = (double*)calloc((size_t)new_cap * new_cap, sizeof(double));
    double* new_wN    = (double*)calloc((size_t)new_cap, sizeof(double));
    double* new_wN2   = (double*)calloc((size_t)new_cap, sizeof(double));
    double* new_wNN   = (double*)calloc((size_t)new_cap * new_cap, sizeof(double));

    if (!new_X || !new_y || !new_fn || !new_L || !new_alpha ||
        !new_Kinv || !new_wN || !new_wN2 || !new_wNN) {
        free(new_X); free(new_y); free(new_fn); free(new_L);
        free(new_alpha); free(new_Kinv);
        free(new_wN); free(new_wN2); free(new_wNN);
        return -1;   /* model left unchanged */
    }

    /* ── Preserve retained data into the wider layout ────────── */
    if (model->X && model->N > 0) {
        /* X is column-major: D columns of N_alloc rows each. Copy each
         * column's valid rows into the wider layout. */
        for (int d = 0; d < D; d++) {
            memcpy(new_X + (size_t)d * new_cap,
                   model->X + (size_t)d * old_cap,
                   (size_t)model->N * sizeof(double));
        }
    }
    if (model->y && model->N > 0)
        memcpy(new_y, model->y, (size_t)model->N * sizeof(double));
    if (model->fixed_noise && model->N > 0)
        memcpy(new_fn, model->fixed_noise, (size_t)model->N * sizeof(double));
    if (model->L && model->N > 0) {
        /* Lower-triangular Cholesky factor, column by column. */
        for (int j = 0; j < model->N; j++) {
            memcpy(new_L + (size_t)j * new_cap,
                   model->L + (size_t)j * old_cap,
                   (size_t)model->N * sizeof(double));
        }
    }
    /* alpha, K_inv and the workspaces carry no data worth preserving across a
     * grow: alpha and K_inv are recomputed by the next factorization, and the
     * workspaces are scratch. They start zeroed (calloc). */

    /* ── Commit: free old buffers, swap in the new ones ──────── */
    free(model->X);           model->X = new_X;
    free(model->y);           model->y = new_y;
    free(model->fixed_noise); model->fixed_noise = new_fn;
    free(model->L);           model->L = new_L;
    free(model->alpha);       model->alpha = new_alpha;
    free(model->K_inv);       model->K_inv = new_Kinv;
    model->K_inv_valid = 0;
    free(model->work_N);      model->work_N  = new_wN;
    free(model->work_N2);     model->work_N2 = new_wN2;
    free(model->work_NN);     model->work_NN = new_wNN;

    model->N_alloc = new_cap;
    return 0;
}
