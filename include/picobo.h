/* picobo.h — Gaussian Process engine for Bayesian Optimization
 *
 * API STABILITY: this C interface is INTERNAL and carries no stability
 * guarantee — it may change between any two releases without notice or a
 * deprecation cycle (see API_STABILITY.md). The supported public API is
 * the Python package (`picobo.minimize`, `picobo.Optimizer`, `picobo.GP`).
 *
 * Design principles:
 *   1. Single header, single shared library
 *   2. All matrices are double*, column-major (LAPACK-compatible)
 *   3. Model state lives in a preallocated per-model workspace (gp_model_t),
 *      grown amortized as N increases. Repeated fit/update/predict on a fixed
 *      capacity does not reallocate the model buffers. Some paths (prediction,
 *      acquisition, and acquisition optimization) do allocate small temporary
 *      buffers per call.
 *   4. NOT thread-safe. A gp_model_t must not be shared across threads
 *      concurrently, and the library additionally keeps process-global state:
 *      a global RNG seeded via gp_seed_rng() (used by hyperopt restart draws)
 *      and process-global BLAS thread controls. Run one model per thread or
 *      process and parallelize with processes, not threads.
 *   5. ARD mode system: isotropic/grouped/full with zero hot-path cost
 */

#ifndef PICOBO_H
#define PICOBO_H

#include <stddef.h>

/* Hard upper limit on the input dimension D. picoBO targets small
 * evaluation budgets, where GP-BO quality degrades well before this bound
 * (expect degradation from D ~ 20); the hard limit exists because internal
 * per-dimension stack buffers are sized for a bounded D and because beyond
 * it the method is no longer meaningfully better than random search at
 * small budgets. gp_create returns NULL for D outside [1, GP_MAX_DIM]. */
#define GP_MAX_DIM 50

#ifdef __cplusplus
extern "C" {
#endif

/* Failure sentinels returned by the double-returning fit/update entry
 * points (gp_fit, gp_fit_warm*, gp_update*). Any return <= GP_FIT_FAIL_NUMERIC
 * is a failure, not a log-marginal-likelihood:
 *   GP_FIT_FAIL_NUMERIC — numerical failure (Cholesky/decomposition) or
 *                         invalid arguments; the model may be unusable.
 *   GP_FIT_FAIL_NOMEM   — allocation failure while growing capacity; the
 *                         model is left UNCHANGED (previous fit stays valid). */
#define GP_FIT_FAIL_NUMERIC (-1e20)
#define GP_FIT_FAIL_NOMEM   (-2e20)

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
    GP_REFIT_ADAPTIVE = 4,   /* periodic ceiling + early warm refit when the
                                LOO diagnostics degrade beyond the thresholds
                                set by gp_set_adaptive_thresholds. Monitoring
                                costs one O(N^3) inverse per update. */
} gp_refit_strategy_t;

/* ── Fitting objective ────────────────────────────────────────── */
typedef enum {
    GP_OBJ_LML = 0,   /* FAST (default): Type-II ML, negative log marginal
                         likelihood — the benchmarked fast path */
    GP_OBJ_LOO = 1,   /* LOO pseudo-likelihood (R&W 5.4.2); gradient costs
                         one N x N gemm per lengthscale parameter — near-LML
                         cost with isotropic/grouped ARD (FAST), SLOW with
                         full ARD (one gemm per dimension): intended for
                         offline fits, not fast BO loops */
} gp_fit_objective_t;

/* ── Multi-restart selection criterion ────────────────────────── */
typedef enum {
    GP_SELECT_NLML = 0,   /* FAST (default): pick the restart with the best
                             objective value */
    GP_SELECT_LOO  = 1,   /* FAST: pick the restart with the best LOO NLPD
                             (one extra O(N^3) inverse per restart — safe
                             inside the BO loop) */
} gp_restart_select_t;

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

/* ── Exact k-fold CV result (block leave-one-out identity) ────── */
typedef struct {
    double rmse;         /* root mean squared held-out error */
    double r2;           /* coefficient of determination */
    double nlpd;         /* mean per-point negative log predictive density */
    double nlpd_joint;   /* joint fold NLPD (full fold covariance), per point:
                            sum over folds of the joint Gaussian NLPD divided
                            by n. Equals nlpd when k = N. */
    double coverage95;   /* fraction of errors within 1.96 * predictive std */
    double max_error;    /* maximum absolute held-out error */
    int    k;            /* number of folds actually used */
    int    n;            /* number of points scored (excludes skipped folds) */
} gp_kfold_result_t;

/* ── Lifecycle ────────────────────────────────────────────────── */

gp_model_t* gp_create(int n_dim, gp_kernel_t kernel);
void        gp_destroy(gp_model_t* model);

/* ── Configuration ────────────────────────────────────────────── */

void gp_set_normalize(gp_model_t* model, int normalize);
/* EXPERIMENTAL: opt-in acquisition screen K* cache.
 * When enabled, the C suggest paths (gp_optimize_ei / gp_optimize_lcb /
 * gp_optimize_ei_two_stage) reuse the static candidate set's cross-kernel
 * across calls, appending one row per new training point instead of
 * rebuilding (deterministic samplers only: sobol / halton). Results are
 * bit-identical to the uncached path for the element-wise kernel configs
 * (all Matern kernels, ARD RBF); the isotropic-RBF BLAS path may differ
 * by ~1 ulp on appended rows. Off by default. May change or be removed. */
void gp_set_screen_cache(gp_model_t* model, int enable);
int  gp_get_screen_cache(const gp_model_t* model);
/* Copy the stored per-dimension X_min / X_range (length D each; either may be
 * NULL) and return whether X-normalization is active (0/1). Exposes the exact
 * input scaling the model applies, e.g. for Python-side pathwise sampling. */
int  gp_get_normalization(const gp_model_t* model,
                          double* x_min_out, double* x_range_out);
void gp_set_noise(gp_model_t* model, double noise_var);
/* Enable/disable joint noise learning. Resizes the theta/bound arrays
 * (adds/removes the trailing log-noise entry). Returns 0 on success
 * (including a no-op when the flag is unchanged); GP_STATUS_ENOMEM if the
 * resized arrays could not be allocated, in which case the model is left
 * completely unchanged (previous theta layout and flag stay valid). */
int  gp_set_learn_noise(gp_model_t* model, int flag);
double gp_get_noise_var(const gp_model_t* model);

/* ── Fixed per-point observation noise (optional, off by default) ──
 * Stochastic-kriging / FixedNoiseGP pattern: supply a KNOWN variance per
 * training point (e.g. from replicate measurements). Entry i is ADDED to
 * the scalar noise_var on diagonal entry i of the kernel matrix, so it
 * composes with learn_noise (the learned scalar becomes a global nugget on
 * top of the fixed per-point variances). No new hyperparameters.
 *
 * gp_set_noise_vector copies `noise_var[0..n-1]` (all entries must be
 * finite and >= 0); row i corresponds to training row i of the NEXT
 * gp_fit call (or the current training set if already fitted — call
 * gp_recompute to apply). NULL or n <= 0 clears the vector. Points later
 * appended via gp_update/gp_update_batch get a fixed term of 0 unless
 * added through gp_update_noisy / gp_update_batch_noisy. Returns 0 on
 * success, -1 on invalid input.
 * gp_get_noise_vector fills out (length >= current N) with the active
 * per-point terms and returns N, or 0 when no vector is active. */
int  gp_set_noise_vector(gp_model_t* model, const double* noise_var, int n);
void gp_clear_noise_vector(gp_model_t* model);
int  gp_get_noise_vector(const gp_model_t* model, double* out);
void gp_set_use_cg(gp_model_t* model, int use_cg);
/* Choose the hyperparameter fitting objective (default GP_OBJ_LML). The LOO
 * objective always uses the Cholesky path (it needs the full diagonal of
 * K^{-1}), so use_cg is ignored while it is active. */
void gp_set_fit_objective(gp_model_t* model, gp_fit_objective_t objective);
/* Choose how hyperopt_multi_restart picks the winning restart (default
 * GP_SELECT_NLML). With GP_SELECT_LOO, restarts are still optimized on the
 * fitting objective (analytic gradients) but the winner is the restart with
 * the lowest LOO NLPD — cheap CV robustness under kernel misspecification. */
void gp_set_restart_selection(gp_model_t* model, gp_restart_select_t mode);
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

/* Warm refit with escape hatch: restart 0 warm-starts from the current
 * theta (like gp_fit_warm — theta_init_heuristic is NOT re-run), restarts
 * 1..n_restarts-1 start from random points within the theta bounds so a
 * warm-refit sequence cannot stay trapped in a stale local optimum.
 * gp_fit_warm is equivalent to n_restarts = 1. */
double gp_fit_warm_restarts(gp_model_t* model,
                            const double* X, int N, int D,
                            const double* y, int n_restarts);

/* As gp_fit_warm_restarts, but caps L-BFGS-B at max_iter iterations per
 * restart (gp_fit_warm_restarts is equivalent to max_iter = 50) and lets
 * the caller loosen the L-BFGS-B convergence tolerances — factr/pgtol <= 0
 * keep the standard quality tolerances (1e4 / 1e-6). A small max_iter with
 * loose tolerances drives the amortized/bounded refit policy: warm-started
 * from the current (one-step-stale) theta, a few iterations track the
 * optimum, so the refit can run every suggest instead of a full refit every
 * refit_interval tells. max_iter < 1 is clamped to 1. */
double gp_fit_warm_restarts_maxiter(gp_model_t* model,
                                    const double* X, int N, int D,
                                    const double* y, int n_restarts,
                                    int max_iter,
                                    double factr, double pgtol);

double gp_update(gp_model_t* model,
                 const double* x_new, double y_new);

/* Like gp_update, but records `noise_var_new` as the appended point's fixed
 * per-point noise term (see gp_set_noise_vector). gp_update is equivalent
 * to noise_var_new = 0. */
double gp_update_noisy(gp_model_t* model,
                       const double* x_new, double y_new,
                       double noise_var_new);

/* Block Cholesky extension: one dtrsm panel solve + one B x B factorization
 * instead of B sequential rank-1 updates; the refit policy is applied once
 * per batch (counters advance by B). Falls back to sequential rank-1 updates
 * when B == 1, the model is unfitted, or the corner block is near-singular. */
double gp_update_batch(gp_model_t* model,
                       const double* X_new, const double* y_new, int B);

/* Like gp_update_batch, but noise_var_new (length B, or NULL for all-zero)
 * gives each appended point's fixed per-point noise term. */
double gp_update_batch_noisy(gp_model_t* model,
                             const double* X_new, const double* y_new,
                             const double* noise_var_new, int B);

/* Seed the library-global RNG used by hyperparameter-optimization restarts.
 * Call immediately before gp_fit for reproducible fits; without seeding,
 * consecutive fits consume successive draws from the shared stream. */
void gp_seed_rng(unsigned int seed);

/* BLAS thread control (see src/threads.c). picoBO's target regime (small N)
 * usually runs fastest with a small BLAS thread count; the Python layer uses
 * these to apply a size-aware default instead of letting OpenBLAS grab every
 * core. Safe no-ops when linked against a BLAS whose thread count cannot be
 * controlled at runtime. */
int picobo_set_blas_threads(int n);
int picobo_get_blas_threads(void);
int picobo_can_control_blas_threads(void);

/* Rebuild the decomposition (Cholesky, alpha, LML) from the CURRENT
 * hyperparameters and training data — required after gp_set_theta /
 * gp_set_noise / gp_set_noise_vector / gp_set_learn_noise on a fitted
 * model. Returns 0 on success (including the N == 0 no-op);
 * GP_STATUS_EFAIL if the factorization failed, in which case the model is
 * marked unfitted. */
int gp_recompute(gp_model_t* model);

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

/* Restarts used by the automatic refit policy's warm refits (strategies
 * GP_REFIT_WARM / GP_REFIT_PERIODIC after gp_update). Default 1 (pure warm
 * start, historical behavior); values > 1 add random escape restarts like
 * gp_fit_warm_restarts. */
void gp_set_warm_restarts(gp_model_t* model, int n_restarts);

/* Degradation thresholds for GP_REFIT_ADAPTIVE (defaults 0.2 / 0.15): an
 * early warm refit triggers when, relative to the diagnostics measured
 * after the last refit, loo_nlpd worsens by more than nlpd_delta OR
 * loo_coverage95 drops by more than cov_delta. The refit_interval passed
 * to gp_set_refit_strategy remains the periodic fallback ceiling. */
void gp_set_adaptive_thresholds(gp_model_t* model,
                                double nlpd_delta, double cov_delta);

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

/* Status codes for the batched acquisition evaluators below. A resource
 * failure is reported instead of silently emitting a plausible-looking
 * all-zero acquisition surface; on any nonzero status the output buffers
 * are left untouched. */
#define GP_STATUS_OK      0   /* success                                  */
#define GP_STATUS_EINVAL -1   /* invalid arguments or unusable model      */
#define GP_STATUS_ENOMEM -2   /* workspace allocation failed              */
#define GP_STATUS_EFAIL  -3   /* numerical failure (e.g. factorization)   */

int gp_acquisition_ei(const gp_model_t* model,
                      const double* X_cand, int M,
                      double f_best, double* ei_out);

int gp_acquisition_lcb(const gp_model_t* model,
                       const double* X_cand, int M,
                       double kappa, double* lcb_out);

int gp_acquisition_pi(const gp_model_t* model,
                      const double* X_cand, int M,
                      double f_best, double* pi_out);

/* EXPERIMENTAL — batched EI value + analytic gradient over M candidates in
 * one BLAS-3 pass (2 dtrsm + 2 dgemm). ei_out has length M; grad_out is
 * M x D column-major (lda M, same layout as X_cand): grad_out[m + j*M] =
 * d(EI)/dx_j at candidate m, in the original input space. grad_out == NULL
 * falls back to gp_acquisition_ei. Values/gradients match gp_acquisition_ei
 * and gp_ei_value_grad exactly. Returns GP_STATUS_* (outputs untouched on
 * failure). May change or be removed. */
int gp_acquisition_ei_grad(const gp_model_t* model,
                           const double* X_cand, int M,
                           double f_best,
                           double* ei_out, double* grad_out);

/* EXPERIMENTAL — two-stage EI maximization: stage 1 screens n_candidates
 * quasi-random points by posterior MEAN only (no O(N^2 M) solve), stage 2
 * evaluates full EI on the n_stage2 lowest-mean candidates (clamped to
 * [1, n_candidates]) and refines from the top n_local_starts. Same
 * conventions as gp_optimize_ei (returns best EI, NAN on invalid args or
 * allocation failure). May change or be removed. */
double gp_optimize_ei_two_stage(gp_model_t* model,
                                const double* lb, const double* ub,
                                double f_best,
                                int n_candidates, int n_stage2,
                                int n_local_starts, int max_lbfgs_iter,
                                int sampler,
                                double* x_best_out);

/* EXPERIMENTAL — batched posterior + gradients: mu, std (length M) and
 * dmu/dx, dstd/dx (M x D col-major, lda M, same layout as X_cand), all in
 * one BLAS-3 pass. The modular screening primitive: any acquisition score
 * (UCB potentials, sigma-gradient exploration credits, ...) can be
 * assembled from these in the caller. dmu_out/dstd_out may be NULL.
 * std/dstd match gp_predict / posterior_value_grad conventions (dstd = 0
 * where std < 1e-12). Returns GP_STATUS_* (outputs untouched on failure).
 * May change or be removed. */
int gp_posterior_grad_batch(const gp_model_t* model,
                            const double* X_cand, int M,
                            double* mu_out, double* std_out,
                            double* dmu_out, double* dstd_out);

/* ── Acquisition optimization (C-level, no Python callbacks) ──── */

/* Screening-candidate samplers for gp_optimize_ei_sampler. All are
 * deterministic: the candidate set is identical on every call within a
 * run (Sobol/Halton use a fixed offset; uniform/LHS use fixed-seed
 * xorshift64*), so single-run reproducibility is preserved. */
#define GP_ACQ_SAMPLER_SOBOL   0
#define GP_ACQ_SAMPLER_HALTON  1
#define GP_ACQ_SAMPLER_UNIFORM 2
#define GP_ACQ_SAMPLER_LHS     3

/* max_lbfgs_iter > 0: use L-BFGS-B refinement; == 0: coordinate perturbation.
 * n_local_starts == 0: screen-only (returns the screening argmin).
 * All gp_optimize_* variants return NAN (x_best_out untouched) on invalid
 * arguments (n_candidates <= 0, D <= 0, candidate-buffer size overflow) or
 * candidate-buffer allocation failure; no finite acquisition value is NAN. */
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

/* Like gp_optimize_ei but with an explicit GP_ACQ_SAMPLER_* screening
 * sampler (unknown values fall back to Sobol). */
double gp_optimize_ei_sampler(gp_model_t* model,
                              const double* lb, const double* ub,
                              double f_best,
                              int n_candidates, int n_local_starts,
                              int max_lbfgs_iter,
                              int sampler,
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

/* Exact k-fold CV at the model's current hyperparameters via the block
 * leave-one-out identity: for a held-out fold F, the residuals are
 * (A_FF)^{-1} alpha_F and the predictive covariance is (A_FF)^{-1}, where
 * A = (K + sigma_n^2 I)^{-1}. Costs one O(N^3) inverse (cached across calls)
 * plus k small Choleskys of size N/k — no refits. k is clamped to [2, N];
 * k = N reproduces gp_loo_diagnostics exactly. The fold assignment is a
 * seeded shuffle, so results are deterministic for a given seed. */
gp_kfold_result_t gp_kfold_diagnostics(const gp_model_t* model,
                                       int k, unsigned int seed);   /* FAST */

double gp_neg_lml(gp_model_t* model, const double* theta);
double gp_neg_lml_grad(gp_model_t* model,
                       const double* theta, double* grad_out);

/* Negative LOO pseudo-likelihood (sum of LOO NLPDs, plus the same theta
 * priors as the LML objective) and its analytic gradient (R&W eq. 5.13). */
double gp_neg_lpl(gp_model_t* model, const double* theta);
double gp_neg_lpl_grad(gp_model_t* model,
                       const double* theta, double* grad_out);

/* ── Info ─────────────────────────────────────────────────────── */

int         gp_get_n_train(const gp_model_t* model);
int         gp_get_n_dim(const gp_model_t* model);
const char* gp_version(void);


#ifdef __cplusplus
}
#endif
#endif /* PICOBO_H */
