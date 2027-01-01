/* gp_core.c — Core GP lifecycle, configuration, and fitting for picoBO
 *
 * Implements all lifecycle (create/destroy), configuration, ARD mode,
 * prior, and fitting functions declared in picobo.h.
 *
 * Internal storage conventions:
 *   - model->X is column-major with leading dimension N_alloc.
 *     Kernel functions access X[i + d*N_alloc], so N_alloc is the stride.
 *     The buffer is allocated to hold N_alloc*D doubles; the first N rows
 *     of each column are meaningful.
 *   - model->L is column-major with leading dimension N_alloc.
 *     This allows incremental updates (gp_update) without repacking L.
 *     LAPACK/BLAS calls on L use N_alloc as lda.
 *   - model->alpha, model->y are vectors of length N (within N_alloc buffer).
 *   - Workspace buffers (work_N, work_N2, work_NN) are N_alloc-sized.
 */

#include "picobo_internal.h"
#include <stdio.h>

/* ================================================================== */
/* Helper: compare doubles for qsort (used in median computation)     */
/* ================================================================== */

static int
cmp_double(const void* a, const void* b)
{
    double da = *(const double*)a;
    double db = *(const double*)b;
    if (da < db) return -1;
    if (da > db) return  1;
    return 0;
}

/* ================================================================== */
/* Helper: compute median of an array of doubles                      */
/* ================================================================== */

static double
median_of(double* arr, int n)
{
    if (n <= 0) return 0.0;
    if (n == 1) return arr[0];

    /* Sort in-place (caller's temporary buffer) */
    qsort(arr, (size_t)n, sizeof(double), cmp_double);

    if (n % 2 == 1) {
        return arr[n / 2];
    } else {
        return 0.5 * (arr[n / 2 - 1] + arr[n / 2]);
    }
}

/* ================================================================== */
/* Helper: rebuild Cholesky decomposition and alpha from current data  */
/*         Uses N_alloc as leading dimension for L and X.              */
/* ================================================================== */

static int
rebuild_decomposition(gp_model_t* model)
{
    const int N = model->N;
    const int N_alloc = model->N_alloc;

    if (N == 0) return 0;

    /* 1. Build K directly into L (stride N_alloc).
     *    model->X has stride N_alloc, L has stride N_alloc. */
    kernel_matrix(model, model->X, N, N_alloc,
                  model->X, N, N_alloc,
                  1, model->L, N_alloc);

    /* Add noise variance to diagonal */
    for (int i = 0; i < N; i++)
        model->L[i + (size_t)i * N_alloc] += gp_noise_diag(model, i);

    /* 2. Cholesky factorize L with lda = N_alloc */
    {
        int info = 0;
        int n = N;
        int lda = N_alloc;
        dpotrf_("L", &n, model->L, &lda, &info);
        if (info != 0) {
            /* Retry with jitter */
            kernel_matrix(model, model->X, N, N_alloc,
                          model->X, N, N_alloc,
                          1, model->L, N_alloc);
            for (int i = 0; i < N; i++)
                model->L[i + (size_t)i * N_alloc] += gp_noise_diag(model, i) + 1e-6;
            dpotrf_("L", &n, model->L, &lda, &info);
            if (info != 0)
                return -1;
        }
    }

    /* Condition estimate from Cholesky diagonal: kappa ~ (max L_ii / min L_ii)^2 */
    {
        double l_max = 0.0, l_min = 1e300;
        for (int i = 0; i < N; i++) {
            double l_ii = fabs(model->L[i + (size_t)i * N_alloc]);
            if (l_ii > l_max) l_max = l_ii;
            if (l_ii < l_min) l_min = l_ii;
        }
        model->cond_est = (l_min > 0.0) ? (l_max / l_min) * (l_max / l_min) : 1e20;
    }

    /* 3. Solve for alpha: copy y to alpha, then solve L L' alpha = y */
    memcpy(model->alpha, model->y, (size_t)N * sizeof(double));
    {
        int n = N;
        int nrhs = 1;
        int lda = N_alloc;
        int info = 0;
        dpotrs_("L", &n, &nrhs, model->L, &lda, model->alpha, &lda, &info);
    }

    return 0;
}

/* ================================================================== */
/*                        LIFECYCLE                                    */
/* ================================================================== */

gp_model_t*
gp_create(int n_dim, gp_kernel_t kernel)
{
    /* Hard dimension limit: internal per-dimension stack buffers are sized
     * for a bounded D, and GP-BO at small budgets stops being useful well
     * before this bound anyway. */
    if (n_dim < 1 || n_dim > GP_MAX_DIM)
        return NULL;

    gp_model_t* model = (gp_model_t*)calloc(1, sizeof(gp_model_t));
    if (!model) return NULL;

    /* Configuration */
    model->D = n_dim;
    model->kernel = kernel;
    model->noise_var = 1e-6;
    model->learn_noise = 0;
    model->use_fixed_noise = 0;

    /* ARD mode: default is full ARD */
    model->ard_mode = GP_ARD_FULL;
    model->n_theta = n_dim + 1;

    /* Hyperparameters: length n_theta */
    model->theta       = (double*)calloc((size_t)model->n_theta, sizeof(double));
    model->theta_lower = (double*)calloc((size_t)model->n_theta, sizeof(double));
    model->theta_upper = (double*)calloc((size_t)model->n_theta, sizeof(double));

    if (!model->theta || !model->theta_lower || !model->theta_upper) {
        gp_destroy(model);
        return NULL;
    }

    /* Initialize theta: log(1.0) = 0.0 for all */
    for (int j = 0; j < model->n_theta; j++) {
        model->theta[j] = 0.0;
        model->theta_lower[j] = -10.0;
        model->theta_upper[j] =  10.0;
    }

    /* Precomputed inv_ls2: length D */
    model->inv_ls2 = (double*)calloc((size_t)n_dim, sizeof(double));
    if (!model->inv_ls2) {
        gp_destroy(model);
        return NULL;
    }

    /* X normalization: allocate buffers, disabled by default */
    model->normalize_X = 0;
    model->X_min  = (double*)calloc((size_t)n_dim, sizeof(double));
    model->X_range = (double*)calloc((size_t)n_dim, sizeof(double));
    if (!model->X_min || !model->X_range) {
        gp_destroy(model);
        return NULL;
    }

    /* Training data */
    model->N = 0;
    model->N_alloc = 64;

    model->X     = (double*)calloc((size_t)model->N_alloc * n_dim, sizeof(double));
    model->y     = (double*)calloc((size_t)model->N_alloc, sizeof(double));
    model->L     = (double*)calloc((size_t)model->N_alloc * model->N_alloc, sizeof(double));
    model->alpha = (double*)calloc((size_t)model->N_alloc, sizeof(double));
    model->fixed_noise = (double*)calloc((size_t)model->N_alloc, sizeof(double));

    if (!model->X || !model->y || !model->L || !model->alpha
        || !model->fixed_noise) {
        gp_destroy(model);
        return NULL;
    }

    /* Workspace buffers */
    model->work_N  = (double*)calloc((size_t)model->N_alloc, sizeof(double));
    model->work_N2 = (double*)calloc((size_t)model->N_alloc, sizeof(double));
    model->work_NN = (double*)calloc((size_t)model->N_alloc * model->N_alloc, sizeof(double));

    if (!model->work_N || !model->work_N2 || !model->work_NN) {
        gp_destroy(model);
        return NULL;
    }

    /* State flags */
    model->fitted = 0;
    model->K_inv = NULL;
    model->K_inv_valid = 0;
    model->y_mean = 0.0;
    model->lml = 0.0;

    /* Objective / selection defaults */
    model->fit_objective = GP_OBJ_LML;
    model->restart_selection = GP_SELECT_NLML;

    /* Refit defaults */
    model->refit_strategy = GP_REFIT_NONE;
    model->refit_interval = 5;
    model->warm_restarts = 1;
    model->adapt_nlpd_delta = 0.2;
    model->adapt_cov_delta = 0.15;
    model->adapt_ref_valid = 0;
    model->max_incremental = 20;
    model->updates_since_refit = 0;
    model->incremental_updates = 0;

    /* Groups */
    model->dim_to_group = NULL;
    model->n_groups = 0;

    /* Prior */
    model->has_prior = 0;
    model->prior_mean = NULL;
    model->prior_var = NULL;

    /* Precompute inv_ls2 from initial theta */
    picobo_precompute_inv_ls2(model);

    return model;
}

void
gp_destroy(gp_model_t* model)
{
    if (!model) return;

    acq_cache_destroy(model->screen_cache);
    free(model->theta);
    free(model->theta_lower);
    free(model->theta_upper);
    free(model->inv_ls2);
    free(model->X_min);
    free(model->X_range);
    free(model->X);
    free(model->y);
    free(model->L);
    free(model->alpha);
    free(model->fixed_noise);
    free(model->work_N);
    free(model->work_N2);
    free(model->work_NN);
    free(model->K_inv);
    free(model->dim_to_group);
    free(model->prior_mean);
    free(model->prior_var);

    free(model);
}

/* ================================================================== */
/*                       CONFIGURATION                                 */
/* ================================================================== */

int
gp_get_normalization(const gp_model_t* model,
                     double* x_min_out, double* x_range_out)
{
    if (x_min_out)
        memcpy(x_min_out, model->X_min, (size_t)model->D * sizeof(double));
    if (x_range_out)
        memcpy(x_range_out, model->X_range, (size_t)model->D * sizeof(double));
    return model->normalize_X;
}

void
gp_set_normalize(gp_model_t* model, int normalize)
{
    model->normalize_X = normalize;
}

/* EXPERIMENTAL: opt-in acquisition screen K*
 * cache (acq_cache.c). Off by default; disabling drops any held cache.
 * Cache validity is checked by value on every use, so no other model
 * mutation needs to know about it. */
void
gp_set_screen_cache(gp_model_t* model, int enable)
{
    model->screen_cache_enabled = enable ? 1 : 0;
    if (!enable && model->screen_cache) {
        acq_cache_destroy(model->screen_cache);
        model->screen_cache = NULL;
    }
}

int
gp_get_screen_cache(const gp_model_t* model)
{
    return model->screen_cache_enabled;
}

void
gp_set_noise(gp_model_t* model, double noise_var)
{
    model->noise_var = noise_var;
}

int
gp_set_learn_noise(gp_model_t* model, int flag)
{
    int want = flag ? 1 : 0;
    if (want == model->learn_noise)
        return GP_STATUS_OK;

    int old_nt = model->n_theta;

    if (want) {
        /* Enable: expand theta arrays by 1 for log(σn) */
        int new_nt = old_nt + 1;
        double* nt = (double*)malloc((size_t)new_nt * sizeof(double));
        double* nl = (double*)malloc((size_t)new_nt * sizeof(double));
        double* nu = (double*)malloc((size_t)new_nt * sizeof(double));
        if (!nt || !nl || !nu) {
            free(nt); free(nl); free(nu);
            return GP_STATUS_ENOMEM;
        }

        memcpy(nt, model->theta,       (size_t)old_nt * sizeof(double));
        memcpy(nl, model->theta_lower,  (size_t)old_nt * sizeof(double));
        memcpy(nu, model->theta_upper,  (size_t)old_nt * sizeof(double));

        /* Initialize log(σn) from current noise_var */
        double nv = model->noise_var > 1e-20 ? model->noise_var : 1e-6;
        nt[old_nt] = 0.5 * log(nv);
        nl[old_nt] = -8.0;    /* σn² >= exp(-16) ≈ 1e-7   */
        nu[old_nt] =  0.0;    /* σn² <= exp(0) = 1        */

        free(model->theta);
        free(model->theta_lower);
        free(model->theta_upper);
        model->theta       = nt;
        model->theta_lower = nl;
        model->theta_upper = nu;
        model->n_theta     = new_nt;
        model->learn_noise = 1;
    } else {
        /* Disable: write back learned noise, shrink arrays */
        double log_noise = model->theta[old_nt - 1];
        model->noise_var = exp(2.0 * log_noise);

        int new_nt = old_nt - 1;
        double* nt = (double*)malloc((size_t)new_nt * sizeof(double));
        double* nl = (double*)malloc((size_t)new_nt * sizeof(double));
        double* nu = (double*)malloc((size_t)new_nt * sizeof(double));
        if (!nt || !nl || !nu) {
            free(nt); free(nl); free(nu);
            return GP_STATUS_ENOMEM;
        }

        memcpy(nt, model->theta,       (size_t)new_nt * sizeof(double));
        memcpy(nl, model->theta_lower,  (size_t)new_nt * sizeof(double));
        memcpy(nu, model->theta_upper,  (size_t)new_nt * sizeof(double));

        free(model->theta);
        free(model->theta_lower);
        free(model->theta_upper);
        model->theta       = nt;
        model->theta_lower = nl;
        model->theta_upper = nu;
        model->n_theta     = new_nt;
        model->learn_noise = 0;
    }
    return GP_STATUS_OK;
}

double
gp_get_noise_var(const gp_model_t* model)
{
    return model->noise_var;
}

int
gp_set_noise_vector(gp_model_t* model, const double* noise_var, int n)
{
    if (!noise_var || n <= 0) {
        gp_clear_noise_vector(model);
        return 0;
    }
    for (int i = 0; i < n; i++) {
        if (!(noise_var[i] >= 0.0) || noise_var[i] != noise_var[i]
            || noise_var[i] > 1e300)
            return -1;
    }

    if (picobo_ensure_capacity(model, n) != 0)
        return -1;   /* out of memory; model unchanged */
    memcpy(model->fixed_noise, noise_var, (size_t)n * sizeof(double));
    /* Rows beyond n (appended later via gp_update) default to 0 */
    for (int i = n; i < model->N_alloc; i++)
        model->fixed_noise[i] = 0.0;
    model->use_fixed_noise = 1;
    return 0;
}

void
gp_clear_noise_vector(gp_model_t* model)
{
    model->use_fixed_noise = 0;
    if (model->fixed_noise)
        memset(model->fixed_noise, 0,
               (size_t)model->N_alloc * sizeof(double));
}

int
gp_get_noise_vector(const gp_model_t* model, double* out)
{
    if (!model->use_fixed_noise)
        return 0;
    if (out)
        memcpy(out, model->fixed_noise, (size_t)model->N * sizeof(double));
    return model->N;
}

void
gp_set_use_cg(gp_model_t* model, int use_cg)
{
    model->use_cg = use_cg;
}

void
gp_set_theta(gp_model_t* model, const double* theta)
{
    memcpy(model->theta, theta, (size_t)model->n_theta * sizeof(double));
    picobo_precompute_inv_ls2(model);
    if (model->learn_noise) {
        double log_noise = model->theta[model->n_theta - 1];
        model->noise_var = exp(2.0 * log_noise);
        if (model->noise_var < 1e-10) model->noise_var = 1e-10;
    }
}

void
gp_get_theta(const gp_model_t* model, double* theta_out)
{
    memcpy(theta_out, model->theta, (size_t)model->n_theta * sizeof(double));
}

void
gp_set_theta_bounds(gp_model_t* model,
                    const double* lower, const double* upper)
{
    memcpy(model->theta_lower, lower, (size_t)model->n_theta * sizeof(double));
    memcpy(model->theta_upper, upper, (size_t)model->n_theta * sizeof(double));
}

int
gp_get_n_train(const gp_model_t* model)
{
    return model->N;
}

int
gp_get_n_dim(const gp_model_t* model)
{
    return model->D;
}

int
gp_get_n_theta(const gp_model_t* model)
{
    return model->n_theta;
}

const char*
gp_version(void)
{
    return PICOBO_VERSION;
}

/* ================================================================== */
/*                          ARD MODE                                   */
/* ================================================================== */

void
gp_set_groups(gp_model_t* model, const int* dim_to_group, int n_groups)
{
    free(model->dim_to_group);
    model->dim_to_group = (int*)malloc((size_t)model->D * sizeof(int));
    if (model->dim_to_group) {
        memcpy(model->dim_to_group, dim_to_group,
               (size_t)model->D * sizeof(int));
    }
    model->n_groups = n_groups;
}

gp_ard_mode_t
gp_get_ard_mode(const gp_model_t* model)
{
    return model->ard_mode;
}

void
gp_get_lengthscales(const gp_model_t* model, double* ls_out)
{
    const int D = model->D;

    switch (model->ard_mode) {
    case GP_ARD_ISOTROPIC:
        for (int d = 0; d < D; d++)
            ls_out[d] = exp(model->theta[0]);
        break;
    case GP_ARD_GROUPED:
        for (int d = 0; d < D; d++)
            ls_out[d] = exp(model->theta[model->dim_to_group[d]]);
        break;
    case GP_ARD_FULL:
        for (int d = 0; d < D; d++)
            ls_out[d] = exp(model->theta[d]);
        break;
    }
}

int
gp_set_ard_mode(gp_model_t* model, gp_ard_mode_t mode)
{
    const int D = model->D;
    const gp_ard_mode_t old_mode = model->ard_mode;
    const int old_n_theta = model->n_theta;

    /* No-op if mode is unchanged */
    if (mode == old_mode)
        return 0;

    /* Compute new n_theta (kernel params + noise if learn_noise) */
    int new_n_theta;
    switch (mode) {
    case GP_ARD_ISOTROPIC:
        new_n_theta = 2;
        break;
    case GP_ARD_GROUPED:
        if (!model->dim_to_group)
            return -1;  /* groups must be set first */
        new_n_theta = model->n_groups + 1;
        break;
    case GP_ARD_FULL:
        new_n_theta = D + 1;
        break;
    default:
        return -1;
    }
    new_n_theta += model->learn_noise;

    /* ── Collect old per-dimension lengthscale values ────────────── */
    double* old_ls_per_dim = (double*)malloc((size_t)D * sizeof(double));
    if (!old_ls_per_dim)
        return -1;

    for (int d = 0; d < D; d++) {
        switch (old_mode) {
        case GP_ARD_ISOTROPIC:
            old_ls_per_dim[d] = model->theta[0];
            break;
        case GP_ARD_GROUPED:
            old_ls_per_dim[d] = model->theta[model->dim_to_group[d]];
            break;
        case GP_ARD_FULL:
            old_ls_per_dim[d] = model->theta[d];
            break;
        }
    }

    /* Old signal variance (last kernel element, before noise if learn_noise) */
    int old_sv_idx = old_n_theta - 1 - model->learn_noise;
    double old_sigvar = model->theta[old_sv_idx];
    double old_log_noise = 0.0;
    if (model->learn_noise)
        old_log_noise = model->theta[old_n_theta - 1];

    /* ── Collect old per-dimension bounds ─────────────────────────── */
    double* old_lo_per_dim = (double*)malloc((size_t)D * sizeof(double));
    double* old_hi_per_dim = (double*)malloc((size_t)D * sizeof(double));
    if (!old_lo_per_dim || !old_hi_per_dim) {
        free(old_ls_per_dim);
        free(old_lo_per_dim);
        free(old_hi_per_dim);
        return -1;
    }

    for (int d = 0; d < D; d++) {
        int idx;
        switch (old_mode) {
        case GP_ARD_ISOTROPIC:  idx = 0; break;
        case GP_ARD_GROUPED:    idx = model->dim_to_group[d]; break;
        case GP_ARD_FULL:       idx = d; break;
        default:                idx = 0; break;
        }
        old_lo_per_dim[d] = model->theta_lower[idx];
        old_hi_per_dim[d] = model->theta_upper[idx];
    }
    double old_sigvar_lo = model->theta_lower[old_sv_idx];
    double old_sigvar_hi = model->theta_upper[old_sv_idx];

    /* ── Allocate new arrays ─────────────────────────────────────── */
    double* new_theta = (double*)calloc((size_t)new_n_theta, sizeof(double));
    double* new_lower = (double*)calloc((size_t)new_n_theta, sizeof(double));
    double* new_upper = (double*)calloc((size_t)new_n_theta, sizeof(double));
    if (!new_theta || !new_lower || !new_upper) {
        free(old_ls_per_dim);
        free(old_lo_per_dim);
        free(old_hi_per_dim);
        free(new_theta);
        free(new_lower);
        free(new_upper);
        return -1;
    }

    /* ── Map old theta to new ────────────────────────────────────── */
    /* Temporary buffer for median computation */
    double* tmp_vals = (double*)malloc((size_t)D * sizeof(double));
    if (!tmp_vals) {
        free(old_ls_per_dim);
        free(old_lo_per_dim);
        free(old_hi_per_dim);
        free(new_theta);
        free(new_lower);
        free(new_upper);
        return -1;
    }

    switch (mode) {
    case GP_ARD_ISOTROPIC: {
        /* new theta[0] = median of all old per-dim ls values */
        memcpy(tmp_vals, old_ls_per_dim, (size_t)D * sizeof(double));
        new_theta[0] = median_of(tmp_vals, D);

        /* Bounds: widest (most permissive) across all dims */
        double widest_lo = old_lo_per_dim[0];
        double widest_hi = old_hi_per_dim[0];
        for (int d = 1; d < D; d++) {
            if (old_lo_per_dim[d] < widest_lo) widest_lo = old_lo_per_dim[d];
            if (old_hi_per_dim[d] > widest_hi) widest_hi = old_hi_per_dim[d];
        }
        new_lower[0] = widest_lo;
        new_upper[0] = widest_hi;
        break;
    }
    case GP_ARD_GROUPED: {
        /* new theta[g] = median of old ls values for dims in group g */
        for (int g = 0; g < model->n_groups; g++) {
            int cnt = 0;
            double widest_lo = 1e20;
            double widest_hi = -1e20;
            for (int d = 0; d < D; d++) {
                if (model->dim_to_group[d] == g) {
                    tmp_vals[cnt++] = old_ls_per_dim[d];
                    if (old_lo_per_dim[d] < widest_lo)
                        widest_lo = old_lo_per_dim[d];
                    if (old_hi_per_dim[d] > widest_hi)
                        widest_hi = old_hi_per_dim[d];
                }
            }
            new_theta[g] = (cnt > 0) ? median_of(tmp_vals, cnt) : 0.0;
            new_lower[g] = (cnt > 0) ? widest_lo : -10.0;
            new_upper[g] = (cnt > 0) ? widest_hi :  10.0;
        }
        break;
    }
    case GP_ARD_FULL: {
        /* new theta[d] = old per-dim value directly */
        for (int d = 0; d < D; d++) {
            new_theta[d] = old_ls_per_dim[d];
            new_lower[d] = old_lo_per_dim[d];
            new_upper[d] = old_hi_per_dim[d];
        }
        break;
    }
    }

    /* Signal variance: last kernel element (before noise if learn_noise) */
    {
        int new_sv_idx = new_n_theta - 1 - model->learn_noise;
        new_theta[new_sv_idx] = old_sigvar;
        new_lower[new_sv_idx] = old_sigvar_lo;
        new_upper[new_sv_idx] = old_sigvar_hi;
    }

    /* Preserve noise parameter if learn_noise */
    if (model->learn_noise) {
        new_theta[new_n_theta - 1] = old_log_noise;
        new_lower[new_n_theta - 1] = -8.0;
        new_upper[new_n_theta - 1] =  0.0;
    }

    /* ── Replace arrays in model ─────────────────────────────────── */
    free(model->theta);
    free(model->theta_lower);
    free(model->theta_upper);
    model->theta       = new_theta;
    model->theta_lower = new_lower;
    model->theta_upper = new_upper;
    model->n_theta     = new_n_theta;
    model->ard_mode    = mode;

    /* ── Resize prior if active ──────────────────────────────────── */
    if (model->has_prior && model->prior_mean && model->prior_var) {
        /* Collect old prior per-dimension */
        double* old_pmean_per_dim = (double*)malloc((size_t)D * sizeof(double));
        double* old_pvar_per_dim  = (double*)malloc((size_t)D * sizeof(double));

        if (old_pmean_per_dim && old_pvar_per_dim) {
            for (int d = 0; d < D; d++) {
                int idx;
                switch (old_mode) {
                case GP_ARD_ISOTROPIC:  idx = 0; break;
                case GP_ARD_GROUPED:    idx = model->dim_to_group[d]; break;
                case GP_ARD_FULL:       idx = d; break;
                default:                idx = 0; break;
                }
                old_pmean_per_dim[d] = model->prior_mean[idx];
                old_pvar_per_dim[d]  = model->prior_var[idx];
            }

            double old_pmean_sv = model->prior_mean[old_sv_idx];
            double old_pvar_sv  = model->prior_var[old_sv_idx];

            /* Reallocate */
            free(model->prior_mean);
            free(model->prior_var);
            model->prior_mean = (double*)calloc((size_t)new_n_theta, sizeof(double));
            model->prior_var  = (double*)calloc((size_t)new_n_theta, sizeof(double));

            if (model->prior_mean && model->prior_var) {
                switch (mode) {
                case GP_ARD_ISOTROPIC: {
                    /* Median of per-dim prior means; max of per-dim prior vars */
                    memcpy(tmp_vals, old_pmean_per_dim, (size_t)D * sizeof(double));
                    model->prior_mean[0] = median_of(tmp_vals, D);
                    double max_var = old_pvar_per_dim[0];
                    for (int d = 1; d < D; d++) {
                        if (old_pvar_per_dim[d] > max_var)
                            max_var = old_pvar_per_dim[d];
                    }
                    model->prior_var[0] = max_var;
                    break;
                }
                case GP_ARD_GROUPED: {
                    for (int g = 0; g < model->n_groups; g++) {
                        int cnt = 0;
                        double max_var = 0.0;
                        for (int d = 0; d < D; d++) {
                            if (model->dim_to_group[d] == g) {
                                tmp_vals[cnt++] = old_pmean_per_dim[d];
                                if (old_pvar_per_dim[d] > max_var)
                                    max_var = old_pvar_per_dim[d];
                            }
                        }
                        model->prior_mean[g] = (cnt > 0)
                            ? median_of(tmp_vals, cnt) : 0.0;
                        model->prior_var[g] = (cnt > 0) ? max_var : 1.0;
                    }
                    break;
                }
                case GP_ARD_FULL: {
                    for (int d = 0; d < D; d++) {
                        model->prior_mean[d] = old_pmean_per_dim[d];
                        model->prior_var[d]  = old_pvar_per_dim[d];
                    }
                    break;
                }
                }

                /* Signal variance prior */
                {
                    int new_sv_idx = new_n_theta - 1 - model->learn_noise;
                    model->prior_mean[new_sv_idx] = old_pmean_sv;
                    model->prior_var[new_sv_idx]  = old_pvar_sv;
                }
            } else {
                /* Allocation failed — disable prior */
                model->has_prior = 0;
            }
        } else {
            /* Allocation failed — just clear prior */
            free(model->prior_mean);
            free(model->prior_var);
            model->prior_mean = NULL;
            model->prior_var  = NULL;
            model->has_prior  = 0;
        }

        free(old_pmean_per_dim);
        free(old_pvar_per_dim);
    }

    free(old_ls_per_dim);
    free(old_lo_per_dim);
    free(old_hi_per_dim);
    free(tmp_vals);

    /* Recompute cached values and invalidate K_inv */
    picobo_precompute_inv_ls2(model);
    model->K_inv_valid = 0;

    return 0;
}

/* ================================================================== */
/*                           PRIOR                                     */
/* ================================================================== */

void
gp_set_prior(gp_model_t* model,
             const double* prior_mean, const double* prior_var)
{
    const int nt = model->n_theta;

    /* Always reallocate to ensure correct size */
    free(model->prior_mean);
    free(model->prior_var);
    model->prior_mean = (double*)malloc((size_t)nt * sizeof(double));
    model->prior_var  = (double*)malloc((size_t)nt * sizeof(double));

    if (model->prior_mean && model->prior_var) {
        memcpy(model->prior_mean, prior_mean, (size_t)nt * sizeof(double));
        memcpy(model->prior_var,  prior_var,  (size_t)nt * sizeof(double));
        model->has_prior = 1;
    } else {
        free(model->prior_mean);
        free(model->prior_var);
        model->prior_mean = NULL;
        model->prior_var  = NULL;
        model->has_prior  = 0;
    }
}

void
gp_clear_prior(gp_model_t* model)
{
    free(model->prior_mean);
    free(model->prior_var);
    model->prior_mean = NULL;
    model->prior_var  = NULL;
    model->has_prior  = 0;
}

void
gp_set_dsp_prior(gp_model_t* model, double sigma)
{
    const int nt = model->n_theta;
    const int D  = model->D;

    /* Allocate or reallocate */
    free(model->prior_mean);
    free(model->prior_var);
    model->prior_mean = (double*)malloc((size_t)nt * sizeof(double));
    model->prior_var  = (double*)malloc((size_t)nt * sizeof(double));

    if (!model->prior_mean || !model->prior_var) {
        free(model->prior_mean);
        free(model->prior_var);
        model->prior_mean = NULL;
        model->prior_var  = NULL;
        model->has_prior  = 0;
        return;
    }

    /* DSP prior: lengthscale params get mean = log(sqrt(D)/4),
     * signal variance gets mean = 0.0.
     * All variances = sigma^2. */
    double ls_mean = log(sqrt((double)D) / 4.0);
    double var_val = sigma * sigma;

    int sv_idx = gp_sv_index(model);
    for (int j = 0; j < sv_idx; j++) {
        model->prior_mean[j] = ls_mean;
        model->prior_var[j]  = var_val;
    }
    model->prior_mean[sv_idx] = 0.0;
    model->prior_var[sv_idx]  = var_val;

    model->has_prior = 1;
}

/* ================================================================== */
/* Helper: data-informed theta initialization heuristic                */
/* ================================================================== */

static void
theta_init_heuristic(gp_model_t* model)
{
    const int N = model->N;
    const int D = model->D;
    if (N < 2) return;

    /* Estimate typical pairwise distance (sample a few pairs) */
    double total_dist = 0.0;
    int n_pairs = 0;
    int step = (N > 20) ? N / 20 : 1;
    for (int i = 0; i < N; i += step) {
        for (int j = i + step; j < N; j += step) {
            double d2 = 0.0;
            for (int d = 0; d < D; d++) {
                double diff = model->X[i + (size_t)d * model->N_alloc]
                            - model->X[j + (size_t)d * model->N_alloc];
                d2 += diff * diff;
            }
            total_dist += sqrt(d2);
            n_pairs++;
        }
    }
    double median_dist = (n_pairs > 0) ? total_dist / n_pairs : 1.0;
    double ls_init = median_dist / sqrt((double)D);
    if (ls_init < 1e-6) ls_init = 0.1;
    if (ls_init > 100.0) ls_init = 10.0;

    /* Signal variance: variance of y */
    double y_var = 0.0;
    for (int i = 0; i < N; i++)
        y_var += model->y[i] * model->y[i];
    y_var /= N;
    if (y_var < 1e-10) y_var = 1.0;

    /* Set theta */
    double log_ls = log(ls_init);
    int sv_idx = gp_sv_index(model);
    for (int j = 0; j < sv_idx; j++)
        model->theta[j] = log_ls;
    model->theta[sv_idx] = log(y_var);

    /* Initialize noise from data variance when learning noise */
    if (model->learn_noise) {
        double noise_init = 0.01 * y_var;
        if (noise_init < 1e-10) noise_init = 1e-6;
        model->theta[model->n_theta - 1] = 0.5 * log(noise_init);
        model->noise_var = noise_init;
    }

    picobo_precompute_inv_ls2(model);
}

/* ================================================================== */
/*                          FITTING                                    */
/* ================================================================== */

double
gp_fit(gp_model_t* model,
       const double* X, int N, int D,
       const double* y,
       int n_restarts)
{
    /* Validate dimensions */
    if (D != model->D)
        return -1e20;

    /* Every full fit replaces the training data wholesale: bump the
     * epoch so the screen K* cache (acq_cache.c) can never alias rows
     * from a previous dataset of coincidentally identical shape. */
    model->fit_epoch++;

    /* Handle edge case: no data */
    if (N <= 0) {
        model->N = 0;
        model->fitted = 0;
        model->lml = 0.0;
        return 0.0;
    }

    /* Ensure capacity for N points */
    if (picobo_ensure_capacity(model, N) != 0)
        return GP_FIT_FAIL_NOMEM;   /* out of memory; model unchanged */

    const int N_alloc = model->N_alloc;

    /* Copy X: user X has stride N (tightly packed, column-major).
     * model->X is stored with stride N_alloc (leading dimension).
     * Copy column-by-column to respect the stride. */
    for (int d = 0; d < D; d++) {
        memcpy(model->X + (size_t)d * N_alloc,
               X + (size_t)d * N,
               (size_t)N * sizeof(double));
    }

    /* Copy y and compute y_mean */
    memcpy(model->y, y, (size_t)N * sizeof(double));

    double y_sum = 0.0;
    for (int i = 0; i < N; i++)
        y_sum += model->y[i];
    model->y_mean = y_sum / (double)N;

    /* Center y */
    for (int i = 0; i < N; i++)
        model->y[i] -= model->y_mean;

    model->N = N;

    /* X normalization: compute min/range and normalize X in-place */
    if (model->normalize_X) {
        for (int d = 0; d < D; d++) {
            double xmin = model->X[(size_t)d * N_alloc];
            double xmax = xmin;
            for (int i = 1; i < N; i++) {
                double v = model->X[i + (size_t)d * N_alloc];
                if (v < xmin) xmin = v;
                if (v > xmax) xmax = v;
            }
            model->X_min[d] = xmin;
            double range = xmax - xmin;
            if (range == 0.0) range = 1.0;  /* constant dimension */
            model->X_range[d] = range;

            /* Normalize in-place */
            for (int i = 0; i < N; i++) {
                model->X[i + (size_t)d * N_alloc] =
                    (model->X[i + (size_t)d * N_alloc] - xmin) / range;
            }
        }
    }

    /* Data-informed theta initialization for first restart */
    theta_init_heuristic(model);

    /* Hyperparameter optimization */
    (void)hyperopt_multi_restart(model, n_restarts, 100);

    /* Write back learned noise from theta */
    if (model->learn_noise) {
        double log_noise = model->theta[model->n_theta - 1];
        model->noise_var = exp(2.0 * log_noise);
        if (model->noise_var < 1e-10) model->noise_var = 1e-10;
    }

    /* Rebuild final decomposition with optimal theta.
     * hyperopt_multi_restart leaves the best theta installed and
     * precompute_inv_ls2 called.  We build K -> L (with lda=N_alloc)
     * and solve for alpha. */
    picobo_precompute_inv_ls2(model);

    if (rebuild_decomposition(model) != 0) {
        /* Decomposition failed */
        model->fitted = 0;
        return -1e20;
    }

    /* Compute log marginal likelihood.
     * LML = -0.5 * y' alpha - sum(log(L_ii)) - 0.5*N*log(2*pi)
     * Note: L has lda = N_alloc, so diagonal is L[i + i*N_alloc]. */
    {
        double data_fit = 0.0;
        for (int i = 0; i < N; i++)
            data_fit += model->y[i] * model->alpha[i];
        data_fit *= -0.5;

        double log_det = 0.0;
        for (int i = 0; i < N; i++)
            log_det += log(model->L[i + (size_t)i * N_alloc]);

        double constant = -0.5 * N * log(2.0 * M_PI);

        model->lml = data_fit - log_det + constant;
    }

    model->fitted = 1;
    model->K_inv_valid = 0;
    model->incremental_updates = 0;
    model->updates_since_refit = 0;
    model->adapt_ref_valid = 0;

    return model->lml;
}

static double
gp_fit_warm_restarts_impl(gp_model_t* model,
                          const double* X, int N, int D,
                          const double* y, int n_restarts, int max_iter,
                          double factr, double pgtol)
{
    /* Validate dimensions */
    if (D != model->D)
        return -1e20;

    /* Like gp_fit: this entry replaces the training data wholesale, so
     * bump the epoch for the screen K* cache. (The internal refit
     * policy does NOT come through here — it re-optimizes theta on the
     * model's own data via hyperopt directly, where the cache's
     * theta-snapshot comparison is the correct, cheaper check.) */
    model->fit_epoch++;

    /* Handle edge case */
    if (N <= 0) {
        model->N = 0;
        model->fitted = 0;
        model->lml = 0.0;
        return 0.0;
    }

    /* Ensure capacity for N points */
    if (picobo_ensure_capacity(model, N) != 0)
        return GP_FIT_FAIL_NOMEM;   /* out of memory; model unchanged */

    const int N_alloc = model->N_alloc;

    /* Copy X column-by-column with stride N_alloc */
    for (int d = 0; d < D; d++) {
        memcpy(model->X + (size_t)d * N_alloc,
               X + (size_t)d * N,
               (size_t)N * sizeof(double));
    }

    /* Copy y */
    memcpy(model->y, y, (size_t)N * sizeof(double));

    /* Compute y_mean and center */
    double y_sum = 0.0;
    for (int i = 0; i < N; i++)
        y_sum += model->y[i];
    model->y_mean = y_sum / (double)N;
    for (int i = 0; i < N; i++)
        model->y[i] -= model->y_mean;

    model->N = N;

    /* X normalization: recompute min/range and normalize X in-place */
    if (model->normalize_X) {
        for (int d = 0; d < D; d++) {
            double xmin = model->X[(size_t)d * N_alloc];
            double xmax = xmin;
            for (int i = 1; i < N; i++) {
                double v = model->X[i + (size_t)d * N_alloc];
                if (v < xmin) xmin = v;
                if (v > xmax) xmax = v;
            }
            model->X_min[d] = xmin;
            double range = xmax - xmin;
            if (range == 0.0) range = 1.0;  /* constant dimension */
            model->X_range[d] = range;

            /* Normalize in-place */
            for (int i = 0; i < N; i++) {
                model->X[i + (size_t)d * N_alloc] =
                    (model->X[i + (size_t)d * N_alloc] - xmin) / range;
            }
        }
    }

    /* Restart 0 warm-starts from the current theta (theta_init_heuristic
     * is intentionally NOT re-run); restarts 1..n-1 are random escape
     * hatches within the theta bounds. max_iter caps the L-BFGS-B
     * iterations per restart (50 for the standard warm refit; a small
     * value drives the amortized/bounded refit policy). factr/pgtol <= 0
     * use the standard quality tolerances. */
    hyperopt_multi_restart_tol(model, n_restarts, max_iter, factr, pgtol);

    /* Write back learned noise from theta */
    if (model->learn_noise) {
        double log_noise = model->theta[model->n_theta - 1];
        model->noise_var = exp(2.0 * log_noise);
        if (model->noise_var < 1e-10) model->noise_var = 1e-10;
    }

    /* Rebuild final decomposition */
    picobo_precompute_inv_ls2(model);

    if (rebuild_decomposition(model) != 0) {
        model->fitted = 0;
        return -1e20;
    }

    /* Compute LML */
    {
        double data_fit = 0.0;
        for (int i = 0; i < N; i++)
            data_fit += model->y[i] * model->alpha[i];
        data_fit *= -0.5;

        double log_det = 0.0;
        for (int i = 0; i < N; i++)
            log_det += log(model->L[i + (size_t)i * N_alloc]);

        double constant = -0.5 * N * log(2.0 * M_PI);
        model->lml = data_fit - log_det + constant;
    }

    model->fitted = 1;
    model->K_inv_valid = 0;
    model->incremental_updates = 0;
    model->updates_since_refit = 0;
    model->adapt_ref_valid = 0;

    return model->lml;
}

double
gp_fit_warm_restarts(gp_model_t* model,
                     const double* X, int N, int D,
                     const double* y, int n_restarts)
{
    return gp_fit_warm_restarts_impl(model, X, N, D, y, n_restarts, 50,
                                     0.0, 0.0);
}

/* Bounded warm refit: as gp_fit_warm_restarts, but caps L-BFGS-B at
 * max_iter iterations per restart and lets the caller loosen the L-BFGS-B
 * convergence tolerances (factr/pgtol <= 0 keep the standard quality
 * tolerances 1e4/1e-6). A small max_iter — with loose tolerances,
 * warm-started from the current theta, which is only one step stale —
 * drives the amortized refit policy: spreading the hyperparameter refit
 * across suggests instead of a full multi-iteration refit every
 * refit_interval tells. max_iter < 1 is clamped to 1. */
double
gp_fit_warm_restarts_maxiter(gp_model_t* model,
                             const double* X, int N, int D,
                             const double* y, int n_restarts, int max_iter,
                             double factr, double pgtol)
{
    if (max_iter < 1) max_iter = 1;
    return gp_fit_warm_restarts_impl(model, X, N, D, y, n_restarts, max_iter,
                                     factr, pgtol);
}

double
gp_fit_warm(gp_model_t* model,
            const double* X, int N, int D,
            const double* y)
{
    return gp_fit_warm_restarts(model, X, N, D, y, 1);
}

/* Shared post-update refit policy: decides from the strategy and the
 * update counters whether to re-optimize hyperparameters, and rebuilds
 * the decomposition + LML if it does. Counters must already be advanced. */
static void
apply_refit_policy(gp_model_t* model)
{
    int do_refit = 0;
    switch (model->refit_strategy) {
    case GP_REFIT_FULL:
        do_refit = 1;
        break;
    case GP_REFIT_WARM:
        do_refit = 1;
        break;
    case GP_REFIT_NONE:
        do_refit = 0;
        break;
    case GP_REFIT_PERIODIC:
        if (model->updates_since_refit >= model->refit_interval)
            do_refit = 1;
        break;
    case GP_REFIT_ADAPTIVE:
        /* Periodic ceiling first (avoids the diagnostic cost when a refit
         * is due anyway), then the LOO degradation triggers. */
        if (model->updates_since_refit >= model->refit_interval) {
            do_refit = 1;
            break;
        }
        {
            gp_diagnostics_t d = gp_loo_diagnostics(model);
            if (d.n_theta == 0)
                break;   /* diagnostics unavailable (e.g. K_inv failed) */
            if (!model->adapt_ref_valid) {
                /* First check since the last refit: establish the baseline */
                model->adapt_ref_nlpd = d.loo_nlpd;
                model->adapt_ref_cov = d.loo_coverage95;
                model->adapt_ref_valid = 1;
                break;
            }
            if (d.loo_nlpd - model->adapt_ref_nlpd > model->adapt_nlpd_delta
                || model->adapt_ref_cov - d.loo_coverage95
                       > model->adapt_cov_delta)
                do_refit = 1;
        }
        break;
    }

    if (model->incremental_updates >= model->max_incremental)
        do_refit = 1;

    if (!do_refit || model->refit_strategy == GP_REFIT_NONE)
        return;

    switch (model->refit_strategy) {
    case GP_REFIT_FULL:
        hyperopt_multi_restart(model, 3, 100);
        break;
    case GP_REFIT_WARM:
    case GP_REFIT_PERIODIC:
    case GP_REFIT_ADAPTIVE:
        hyperopt_multi_restart(model,
                               model->warm_restarts > 0
                                   ? model->warm_restarts : 1,
                               50);
        break;
    case GP_REFIT_NONE:
        break;
    }

    picobo_precompute_inv_ls2(model);
    rebuild_decomposition(model);

    /* Recompute LML */
    {
        const int N = model->N;
        const int N_alloc = model->N_alloc;
        double data_fit = 0.0;
        for (int i = 0; i < N; i++)
            data_fit += model->y[i] * model->alpha[i];
        data_fit *= -0.5;

        double log_det = 0.0;
        for (int i = 0; i < N; i++)
            log_det += log(model->L[i + (size_t)i * N_alloc]);

        model->lml = data_fit - log_det - 0.5 * N * log(2.0 * M_PI);
    }

    model->updates_since_refit = 0;
    model->incremental_updates = 0;
    model->K_inv_valid = 0;
    model->adapt_ref_valid = 0;   /* re-baseline diagnostics after refit */
}

double
gp_update(gp_model_t* model, const double* x_new, double y_new)
{
    return gp_update_noisy(model, x_new, y_new, 0.0);
}

double
gp_update_noisy(gp_model_t* model, const double* x_new, double y_new,
                double noise_var_new)
{
    const int D = model->D;
    const int N_old = model->N;
    const int N_new = N_old + 1;

    /* Ensure capacity for one more point */
    if (picobo_ensure_capacity(model, N_new) != 0)
        return GP_FIT_FAIL_NOMEM;   /* out of memory; model unchanged */

    const int N_alloc = model->N_alloc;

    /* Record the appended point's fixed per-point noise term */
    if (noise_var_new > 0.0)
        model->use_fixed_noise = 1;   /* earlier rows stay 0 */
    model->fixed_noise[N_old] = noise_var_new;

    /* ── Append x_new to X with stride N_alloc ───────────────────── */
    /* model->X has stride N_alloc.  No repacking needed: just place
     * the new point at row index N_old in each column.
     * If X-normalization is active, normalize x_new before storing. */
    if (model->normalize_X) {
        for (int d = 0; d < D; d++)
            model->X[N_old + (size_t)d * N_alloc] =
                (x_new[d] - model->X_min[d]) / model->X_range[d];
    } else {
        for (int d = 0; d < D; d++)
            model->X[N_old + (size_t)d * N_alloc] = x_new[d];
    }

    /* Append y_new (centered) */
    model->y[N_old] = y_new - model->y_mean;

    /* ── Compute cross-kernel: k_cross[i] = K(X[i,:], x_new) ────── */
    double* k_cross = model->work_N;

    if (N_old > 0) {
        /* Compute element-by-element using X with stride N_alloc.
         * Use the already-stored (possibly normalized) new point. */
        for (int i = 0; i < N_old; i++) {
            /* Compute weighted squared distance between X[i,:] and the
             * new point (already stored at row N_old, normalized if needed) */
            double r2 = 0.0;
            for (int d = 0; d < D; d++) {
                double diff = model->X[i + (size_t)d * N_alloc]
                            - model->X[N_old + (size_t)d * N_alloc];
                r2 += diff * diff * model->inv_ls2[d];
            }

            double val;
            switch (model->kernel) {
            case GP_KERNEL_RBF:
                val = model->signal_var * exp(-0.5 * r2);
                break;
            case GP_KERNEL_MATERN_52: {
                double r = sqrt(r2);
                double s5r = 2.2360679774997898 * r;  /* sqrt(5)*r */
                val = model->signal_var * (1.0 + s5r + (5.0/3.0) * r2)
                      * exp(-s5r);
                break;
            }
            case GP_KERNEL_MATERN_32: {
                double r = sqrt(r2);
                double s3r = 1.7320508075688772 * r;  /* sqrt(3)*r */
                val = model->signal_var * (1.0 + s3r) * exp(-s3r);
                break;
            }
            default:
                val = model->signal_var * exp(-0.5 * r2);
                break;
            }
            k_cross[i] = val;
        }
    }

    /* Self-covariance + noise */
    double k_self = kernel_self(model) + gp_noise_diag(model, N_old);

    /* ── Rank-1 Cholesky update ──────────────────────────────────── */
    if (cholesky_rank1_update(model->L, N_old, N_alloc,
                              k_cross, k_self) != 0) {
        /* Update failed — fall back to full recomputation */
        model->N = N_new;
        if (gp_recompute(model) != GP_STATUS_OK)
            return GP_FIT_FAIL_NUMERIC;
        return model->lml;
    }

    model->N = N_new;

    /* ── Update alpha = K^{-1} y ─────────────────────────────────── */
    /* Recompute alpha by solving L L' alpha = y with lda = N_alloc */
    memcpy(model->alpha, model->y, (size_t)N_new * sizeof(double));
    {
        int n = N_new;
        int nrhs = 1;
        int lda = N_alloc;
        int ldb = N_alloc;
        int info = 0;
        dpotrs_("L", &n, &nrhs, model->L, &lda,
                model->alpha, &ldb, &info);
    }

    /* ── Recompute LML ───────────────────────────────────────────── */
    {
        double data_fit = 0.0;
        for (int i = 0; i < N_new; i++)
            data_fit += model->y[i] * model->alpha[i];
        data_fit *= -0.5;

        double log_det = 0.0;
        for (int i = 0; i < N_new; i++)
            log_det += log(model->L[i + (size_t)i * N_alloc]);

        double constant = -0.5 * N_new * log(2.0 * M_PI);
        model->lml = data_fit - log_det + constant;
    }

    model->fitted = 1;
    model->K_inv_valid = 0;
    model->incremental_updates++;
    model->updates_since_refit++;

    apply_refit_policy(model);

    return model->lml;
}

/**
 * Add B observations at once via a BLOCK Cholesky extension:
 *
 *   K = [K11 Kc; Kc' Kb]  =>  L21 = (L11^{-1} Kc)',  L22 = chol(Kb - L21 L21')
 *
 * One dtrsm on the N x B panel + one B x B factorization replaces B
 * sequential dtrsv rank-1 updates; alpha is re-solved once and the refit
 * policy is applied once for the whole batch (counters advance by B).
 * Falls back to sequential rank-1 updates if the corner factorization
 * fails (e.g. near-duplicate points).
 *
 * X_new is B x D column-major with stride B (tightly packed).
 */
double
gp_update_batch(gp_model_t* model,
                const double* X_new, const double* y_new, int B)
{
    return gp_update_batch_noisy(model, X_new, y_new, NULL, B);
}

double
gp_update_batch_noisy(gp_model_t* model,
                      const double* X_new, const double* y_new,
                      const double* noise_var_new, int B)
{
    const int D = model->D;

    if (B <= 0)
        return model->lml;

    /* Sequential path: single point, or no factor to extend yet. */
    if (B == 1 || !model->fitted || model->N == 0) {
        double lml = model->lml;
        for (int b = 0; b < B; b++) {
            double x_buf[PICOBO_MAX_DIM];
            for (int d = 0; d < D; d++)
                x_buf[d] = X_new[b + (size_t)d * B];
            lml = gp_update_noisy(model, x_buf, y_new[b],
                                  noise_var_new ? noise_var_new[b] : 0.0);
        }
        return lml;
    }

    const int N_old = model->N;
    const int N_new = N_old + B;
    if (picobo_ensure_capacity(model, N_new) != 0)
        return GP_FIT_FAIL_NOMEM;   /* out of memory; model unchanged */
    const int N_alloc = model->N_alloc;

    /* Record the appended points' fixed per-point noise terms */
    for (int b = 0; b < B; b++) {
        double nv = noise_var_new ? noise_var_new[b] : 0.0;
        if (nv > 0.0)
            model->use_fixed_noise = 1;
        model->fixed_noise[N_old + b] = nv;
    }

    /* ── Append rows (normalized if active) and centered targets ── */
    for (int b = 0; b < B; b++) {
        for (int d = 0; d < D; d++) {
            double v = X_new[b + (size_t)d * B];
            if (model->normalize_X)
                v = (v - model->X_min[d]) / model->X_range[d];
            model->X[N_old + b + (size_t)d * N_alloc] = v;
        }
        model->y[N_old + b] = y_new[b] - model->y_mean;
    }

    /* ── Cross and corner kernel blocks ──────────────────────────── */
    double* Kc = (double*)malloc((size_t)N_old * B * sizeof(double));
    double* Kb = (double*)malloc((size_t)B * B * sizeof(double));
    if (!Kc || !Kb) {
        free(Kc); free(Kb);
        /* Fall back: rows will be rewritten by gp_update. */
        double lml = model->lml;
        for (int b = 0; b < B; b++) {
            double x_buf[PICOBO_MAX_DIM];
            for (int d = 0; d < D; d++)
                x_buf[d] = X_new[b + (size_t)d * B];
            lml = gp_update_noisy(model, x_buf, y_new[b],
                                  noise_var_new ? noise_var_new[b] : 0.0);
        }
        return lml;
    }

    const double* X_blk = model->X + N_old;      /* new rows, lda N_alloc */
    kernel_cross(model, model->X, N_old, N_alloc,
                 X_blk, B, N_alloc, Kc, N_old);
    kernel_matrix(model, X_blk, B, N_alloc,
                  X_blk, B, N_alloc, 1 /* symmetric */, Kb, B);
    for (int b = 0; b < B; b++)
        Kb[b + (size_t)b * B] += gp_noise_diag(model, N_old + b);

    /* ── Panel solve P = L11^{-1} Kc, corner S = Kb - P'P ─────────── */
    {
        const double one = 1.0, neg1 = -1.0;
        int n = N_old, m = B;
        int lda = N_alloc, ldb = N_old;
        dtrsm_("L", "L", "N", "N", &n, &m, &one, model->L, &lda, Kc, &ldb);
        dsyrk_("L", "T", &m, &n, &neg1, Kc, &ldb, &one, Kb, &m);
    }

    if (cholesky_factorize_lda(Kb, B, B, 0.0) != 0) {
        /* Near-singular corner — fall back to sequential rank-1 updates
         * (which themselves fall back to a full recompute if needed). */
        free(Kc); free(Kb);
        double lml = model->lml;
        for (int b = 0; b < B; b++) {
            double x_buf[PICOBO_MAX_DIM];
            for (int d = 0; d < D; d++)
                x_buf[d] = X_new[b + (size_t)d * B];
            lml = gp_update_noisy(model, x_buf, y_new[b],
                                  noise_var_new ? noise_var_new[b] : 0.0);
        }
        return lml;
    }

    /* ── Write L21 = P' and L22 into the factor ──────────────────── */
    for (int b = 0; b < B; b++)
        for (int j = 0; j < N_old; j++)
            model->L[N_old + b + (size_t)j * N_alloc] = Kc[j + (size_t)b * N_old];
    for (int jc = 0; jc < B; jc++)
        for (int ir = jc; ir < B; ir++)
            model->L[N_old + ir + (size_t)(N_old + jc) * N_alloc] =
                Kb[ir + (size_t)jc * B];

    free(Kc); free(Kb);

    model->N = N_new;

    /* ── alpha = K^{-1} y and LML ─────────────────────────────────── */
    memcpy(model->alpha, model->y, (size_t)N_new * sizeof(double));
    {
        int n = N_new, nrhs = 1, info = 0;
        dpotrs_("L", &n, &nrhs, model->L, &N_alloc,
                model->alpha, &N_alloc, &info);
    }
    {
        double data_fit = 0.0;
        for (int i = 0; i < N_new; i++)
            data_fit += model->y[i] * model->alpha[i];
        data_fit *= -0.5;

        double log_det = 0.0;
        for (int i = 0; i < N_new; i++)
            log_det += log(model->L[i + (size_t)i * N_alloc]);

        model->lml = data_fit - log_det - 0.5 * N_new * log(2.0 * M_PI);
    }

    model->fitted = 1;
    model->K_inv_valid = 0;
    model->incremental_updates += B;
    model->updates_since_refit += B;

    apply_refit_policy(model);   /* once per batch, counters advanced by B */

    return model->lml;
}

int
gp_truncate(gp_model_t* model, int n)
{
    /* Roll the active training set back to its first `n` points. gp_update
     * appends fantasy points at rows >= N_old and leaves the original rows,
     * y_mean and hyperparameters untouched. Cholesky factors are nested:
     * the leading n x n block of L is already the factor of the leading
     * n x n block of K, so no refactorization is needed — only alpha and
     * the LML have to be recomputed. Total cost O(n^2) (one dpotrs). */
    if (n < 0) n = 0;
    if (n >= model->N) return model->N;   /* nothing to undo */

    /* Screen K* cache: rows >= n become stale the moment a later
     * gp_update overwrites them, and by then N has grown back so the
     * cache cannot detect it — invalidate those rows NOW. */
    if (model->screen_cache)
        acq_cache_notify_truncate(model->screen_cache, n);

    model->N = n;
    if (n == 0) {
        model->fitted = 0;
        model->lml = 0.0;
        return 0;
    }

    if (!model->fitted) {
        /* No valid factor to truncate — rebuild from scratch. */
        gp_recompute(model);
        return model->N;
    }

    const int N_alloc = model->N_alloc;

    /* alpha = K_n^{-1} y_n via the (truncated) existing factor */
    memcpy(model->alpha, model->y, (size_t)n * sizeof(double));
    {
        int nn = n, nrhs = 1, info = 0;
        dpotrs_("L", &nn, &nrhs, model->L, &N_alloc,
                model->alpha, &N_alloc, &info);
        if (info != 0) {
            gp_recompute(model);   /* defensive fallback */
            return model->N;
        }
    }

    /* Recompute LML for the truncated set */
    {
        double data_fit = 0.0;
        for (int i = 0; i < n; i++)
            data_fit += model->y[i] * model->alpha[i];
        data_fit *= -0.5;

        double log_det = 0.0;
        for (int i = 0; i < n; i++)
            log_det += log(model->L[i + (size_t)i * N_alloc]);

        double constant = -0.5 * n * log(2.0 * M_PI);
        model->lml = data_fit - log_det + constant;
    }

    model->K_inv_valid = 0;
    return model->N;
}

int
gp_recompute(gp_model_t* model)
{
    if (model->N == 0) return GP_STATUS_OK;

    picobo_precompute_inv_ls2(model);

    if (rebuild_decomposition(model) != 0) {
        model->fitted = 0;
        return GP_STATUS_EFAIL;
    }

    /* Recompute LML */
    const int N = model->N;
    const int N_alloc = model->N_alloc;

    double data_fit = 0.0;
    for (int i = 0; i < N; i++)
        data_fit += model->y[i] * model->alpha[i];
    data_fit *= -0.5;

    double log_det = 0.0;
    for (int i = 0; i < N; i++)
        log_det += log(model->L[i + (size_t)i * N_alloc]);

    double constant = -0.5 * N * log(2.0 * M_PI);
    model->lml = data_fit - log_det + constant;

    model->fitted = 1;
    model->K_inv_valid = 0;
    return GP_STATUS_OK;
}

void
gp_set_refit_strategy(gp_model_t* model,
                      gp_refit_strategy_t strategy, int interval)
{
    model->refit_strategy = strategy;
    model->refit_interval = interval;
}

void
gp_set_warm_restarts(gp_model_t* model, int n_restarts)
{
    model->warm_restarts = n_restarts > 0 ? n_restarts : 1;
}

void
gp_set_adaptive_thresholds(gp_model_t* model,
                           double nlpd_delta, double cov_delta)
{
    model->adapt_nlpd_delta = nlpd_delta;
    model->adapt_cov_delta = cov_delta;
}

void
gp_set_fit_objective(gp_model_t* model, gp_fit_objective_t objective)
{
    model->fit_objective = (int)objective;
}

void
gp_set_restart_selection(gp_model_t* model, gp_restart_select_t mode)
{
    model->restart_selection = (int)mode;
}

/* ================================================================== */
/*                       DIAGNOSTICS HELPERS                           */
/* ================================================================== */

double
gp_neg_lml(gp_model_t* model, const double* theta)
{
    if (model->N == 0)
        return 1e20;

    return compute_lml(model, theta);
}

double
gp_neg_lml_grad(gp_model_t* model,
                const double* theta, double* grad_out)
{
    if (model->N == 0) {
        if (grad_out) {
            for (int j = 0; j < model->n_theta; j++)
                grad_out[j] = 0.0;
        }
        return 1e20;
    }

    return compute_lml_and_grad(model, theta, grad_out);
}

double
gp_neg_lpl(gp_model_t* model, const double* theta)
{
    if (model->N == 0)
        return 1e20;

    return compute_lpl(model, theta);
}

double
gp_neg_lpl_grad(gp_model_t* model,
                const double* theta, double* grad_out)
{
    if (model->N == 0) {
        if (grad_out) {
            for (int j = 0; j < model->n_theta; j++)
                grad_out[j] = 0.0;
        }
        return 1e20;
    }

    return compute_lpl_and_grad(model, theta, grad_out);
}
