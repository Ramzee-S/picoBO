/**
 * noise_opt.c — Noise variance optimization via LML grid search.
 *
 * GPFastR optimizes noise jointly with hyperparameters. picoBO keeps noise
 * separate. This module bridges the gap: evaluate LML at a grid of noise
 * values, pick the best, then refit. All in C — no Python overhead.
 *
 * Typical grid: [1e-8, 1e-6, 1e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1]
 * Cost: ~8 × gp_fit (cheap when refit_interval > 1 skips hyperopt).
 */

#include "picobo_internal.h"
#include <float.h>

/* Default noise grid (log-spaced from 1e-8 to 0.1) */
static const double DEFAULT_NOISE_GRID[] = {
    1e-8, 1e-6, 1e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1
};
#define DEFAULT_NOISE_GRID_SIZE 8

/**
 * Optimize observation noise via LML grid search.
 *
 * For each candidate noise value:
 *   1. Set model->noise_var = candidate
 *   2. Refit GP (full hyperopt with n_restarts)
 *   3. Evaluate LML
 *   4. Track best
 *
 * On exit: model->noise_var set to best, model refitted with optimal noise.
 *
 * Parameters:
 *   model       — fitted GP model (must have data loaded via gp_fit first)
 *   noise_grid  — array of candidate noise values (NULL → use default grid)
 *   n_grid      — number of candidates (0 → use default grid)
 *   n_restarts  — L-BFGS restarts for each grid point
 *
 * Returns: best noise variance found.
 */
double gp_optimize_noise(
    gp_model_t *model,
    const double *noise_grid,
    int n_grid,
    int n_restarts
) {
    if (model->N < 2) return model->noise_var;

    /* Use default grid if none provided */
    const double *grid = noise_grid;
    int ng = n_grid;
    if (grid == NULL || ng <= 0) {
        grid = DEFAULT_NOISE_GRID;
        ng = DEFAULT_NOISE_GRID_SIZE;
    }

    /* Save current state */
    double original_noise = model->noise_var;
    double *saved_theta = (double *)malloc((size_t)model->n_theta * sizeof(double));
    memcpy(saved_theta, model->theta, (size_t)model->n_theta * sizeof(double));

    double best_noise = original_noise;
    double best_nlml = DBL_MAX;
    double *best_theta = (double *)malloc((size_t)model->n_theta * sizeof(double));
    memcpy(best_theta, model->theta, (size_t)model->n_theta * sizeof(double));

    for (int g = 0; g < ng; g++) {
        double noise_candidate = grid[g];
        model->noise_var = noise_candidate;

        /* Warm-start from saved theta for speed */
        memcpy(model->theta, saved_theta, (size_t)model->n_theta * sizeof(double));
        picobo_precompute_inv_ls2(model);

        /* Fit with this noise level */
        double nlml = hyperopt_multi_restart(model, n_restarts,
                                              40 /* max_iter */);

        if (nlml < best_nlml) {
            best_nlml = nlml;
            best_noise = noise_candidate;
            memcpy(best_theta, model->theta, (size_t)model->n_theta * sizeof(double));
        }
    }

    /* Install best noise and theta, rebuild decomposition */
    model->noise_var = best_noise;
    memcpy(model->theta, best_theta, (size_t)model->n_theta * sizeof(double));
    gp_recompute(model);

    free(saved_theta);
    free(best_theta);

    return best_noise;
}

/**
 * Quick noise optimization with a coarse grid (fewer evaluations).
 * Good for periodic re-optimization during BO loop.
 */
double gp_optimize_noise_fast(gp_model_t *model) {
    static const double FAST_GRID[] = { 1e-6, 1e-4, 1e-3, 0.01, 0.05 };
    return gp_optimize_noise(model, FAST_GRID, 5, 1);
}
