/* picobo.h — Lightning-fast Gaussian Process for Bayesian Optimization
 *
 * Design principles:
 *   1. Single header, single shared library
 *   2. All matrices are double*, column-major (LAPACK-compatible)
 *   3. No dynamic allocation in hot paths (user provides workspace)
 *   4. Thread-safe: no global state (everything in gp_model_t)
 *   5. ARD mode system: isotropic/grouped/full with zero hot-path cost
 */

#ifndef PICOBO_H
#define PICOBO_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── Kernel types ─────────────────────────────────────────────── */
typedef enum {
    GP_KERNEL_RBF        = 0,   /* Squared exponential / Gaussian */
    GP_KERNEL_MATERN_32  = 1,   /* Matern 3/2 */
    GP_KERNEL_MATERN_52  = 2,   /* Matern 5/2 */
} gp_kernel_t;

/* ── ARD mode ─────────────────────────────────────────────────── */
typedef enum {
    GP_ARD_ISOTROPIC = 0,   /* 1 shared lengthscale: n_theta = 2 */
    GP_ARD_GROUPED   = 1,   /* G group lengthscales: n_theta = G+1 */
    GP_ARD_FULL      = 2,   /* D per-dim lengthscales: n_theta = D+1 */
} gp_ard_mode_t;

/* ── Refit strategy ───────────────────────────────────────────── */
typedef enum {
    GP_REFIT_FULL     = 0,
    GP_REFIT_WARM     = 1,
    GP_REFIT_NONE     = 2,
    GP_REFIT_PERIODIC = 3,
} gp_refit_strategy_t;

/* ── Opaque GP model handle ───────────────────────────────────── */
typedef struct gp_model gp_model_t;

/* ── Diagnostics structure ────────────────────────────────────── */
typedef struct {
    double loo_rmse;
    double loo_r2;
    double loo_nlpd;
    double loo_coverage95;
    double loo_max_error;
    double lml;
    double condition_est;   /* Estimated condition number from Cholesky diagonal */
    int    n_theta;
    int    ard_mode;
} gp_diagnostics_t;

/* ── Lifecycle ────────────────────────────────────────────────── */

gp_model_t* gp_create(int n_dim, gp_kernel_t kernel);
void        gp_destroy(gp_model_t* model);

/* ── Configuration ────────────────────────────────────────────── */

void gp_set_normalize(gp_model_t* model, int normalize);
/* Copy the stored per-dimension X_min / X_range (length D each; either may be
 * NULL) and return whether X-normalization is active (0/1). Exposes the exact
 * input scaling the model applies, e.g. for Python-side pathwise sampling. */
int  gp_get_normalization(const gp_model_t* model,
                          double* x_min_out, double* x_range_out);
void gp_set_noise(gp_model_t* model, double noise_var);
void gp_set_learn_noise(gp_model_t* model, int flag);
double gp_get_noise_var(const gp_model_t* model);
void gp_set_use_cg(gp_model_t* model, int use_cg);
void gp_set_theta(gp_model_t* model, const double* theta);
void gp_get_theta(const gp_model_t* model, double* theta_out);
void gp_set_theta_bounds(gp_model_t* model,
                         const double* lower, const double* upper);

/* ── ARD Mode ─────────────────────────────────────────────────── */

int  gp_set_ard_mode(gp_model_t* model, gp_ard_mode_t mode);
void gp_set_groups(gp_model_t* model,
                   const int* dim_to_group, int n_groups);
gp_ard_mode_t gp_get_ard_mode(const gp_model_t* model);
int  gp_get_n_theta(const gp_model_t* model);
void gp_get_lengthscales(const gp_model_t* model, double* ls_out);

/* ── Prior / MAP ──────────────────────────────────────────────── */

void gp_set_prior(gp_model_t* model,
                  const double* prior_mean, const double* prior_var);
void gp_clear_prior(gp_model_t* model);
void gp_set_dsp_prior(gp_model_t* model, double sigma);

/* ── Fitting ──────────────────────────────────────────────────── */

double gp_fit(gp_model_t* model,
              const double* X, int N, int D,
              const double* y,
              int n_restarts);

double gp_fit_warm(gp_model_t* model,
                   const double* X, int N, int D,
                   const double* y);

double gp_update(gp_model_t* model,
                 const double* x_new, double y_new);

/* Block Cholesky extension: one dtrsm panel solve + one B x B factorization
 * instead of B sequential rank-1 updates; the refit policy is applied once
 * per batch (counters advance by B). Falls back to sequential rank-1 updates
 * when B == 1, the model is unfitted, or the corner block is near-singular. */
double gp_update_batch(gp_model_t* model,
                       const double* X_new, const double* y_new, int B);

/* Seed the library-global RNG used by hyperparameter-optimization restarts.
 * Call immediately before gp_fit for reproducible fits; without seeding,
 * consecutive fits consume successive draws from the shared stream. */
void gp_seed_rng(unsigned int seed);

void gp_recompute(gp_model_t* model);

/* Roll back the active training set to its first `n` points and rebuild the
 * decomposition (used to undo fantasy rank-1 updates in batch acquisition).
 * Cheaper and drift-free vs a full re-fit: keeps the current hyperparameters
 * and y_mean, and the original rows are untouched by gp_update. No-op if
 * n >= current N; clamps at 0. Returns the new training count. */
int gp_truncate(gp_model_t* model, int n);

/* Expected Improvement value and its analytical gradient d(EI)/dx at a single
 * point x (original input space, length D). Returns EI; fills grad_out (length
 * D) when non-NULL. */
double gp_ei_value_grad(gp_model_t* model, const double* x,
                        double f_best, double* grad_out);

void gp_set_refit_strategy(gp_model_t* model,
                           gp_refit_strategy_t strategy, int interval);

/* ── Prediction ───────────────────────────────────────────────── */

void gp_predict(const gp_model_t* model,
                const double* X_test, int M,
                double* mean_out, double* std_out);

void gp_predict_mean(const gp_model_t* model,
                     const double* X_test, int M,
                     double* mean_out);

/* Joint posterior over M test points: mean (length M) and full latent
 * covariance (M x M, column-major, no observation noise on the diagonal —
 * consistent with gp_predict's std). Primitive for joint Thompson sampling
 * and q-point batch acquisition. cov_out may be NULL (mean only). */
void gp_predict_full_cov(const gp_model_t* model,
                         const double* X_test, int M,
                         double* mean_out, double* cov_out);

/* ── Acquisition ──────────────────────────────────────────────── */

void gp_acquisition_ei(const gp_model_t* model,
                       const double* X_cand, int M,
                       double f_best, double* ei_out);

void gp_acquisition_lcb(const gp_model_t* model,
                        const double* X_cand, int M,
                        double kappa, double* lcb_out);

void gp_acquisition_pi(const gp_model_t* model,
                       const double* X_cand, int M,
                       double f_best, double* pi_out);

/* ── Acquisition optimization (C-level, no Python callbacks) ──── */

/* max_lbfgs_iter > 0: use L-BFGS-B refinement; == 0: coordinate perturbation */
double gp_optimize_ei(gp_model_t* model,
                      const double* lb, const double* ub,
                      double f_best,
                      int n_candidates, int n_local_starts,
                      int max_lbfgs_iter,
                      double* x_best_out);

/* Same but with Halton quasi-random instead of Sobol */
double gp_optimize_ei_halton(gp_model_t* model,
                             const double* lb, const double* ub,
                             double f_best,
                             int n_candidates, int n_local_starts,
                             int max_lbfgs_iter,
                             double* x_best_out);

/* Minimize LCB(x) = mu(x) - kappa*sigma(x) with the same two-phase machinery
 * as gp_optimize_ei. Returns the best (lowest) LCB value found. Combined with
 * mean-liar fantasy updates this gives the GP-BUCB batch strategy. */
double gp_optimize_lcb(gp_model_t* model,
                       const double* lb, const double* ub,
                       double kappa,
                       int n_candidates, int n_local_starts,
                       int max_lbfgs_iter,
                       double* x_best_out);

/* ── Noise optimization ──────────────────────────────────────── */

double gp_optimize_noise(gp_model_t* model,
                         const double* noise_grid, int n_grid,
                         int n_restarts);
double gp_optimize_noise_fast(gp_model_t* model);

/* ── Diagnostics ──────────────────────────────────────────────── */

gp_diagnostics_t gp_loo_diagnostics(const gp_model_t* model);

double gp_neg_lml(gp_model_t* model, const double* theta);
double gp_neg_lml_grad(gp_model_t* model,
                       const double* theta, double* grad_out);

/* ── Info ─────────────────────────────────────────────────────── */

int         gp_get_n_train(const gp_model_t* model);
int         gp_get_n_dim(const gp_model_t* model);
const char* gp_version(void);

#ifdef __cplusplus
}
#endif
#endif /* PICOBO_H */
