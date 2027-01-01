/* picobo_internal.h — Internal structures and constants */
#ifndef PICOBO_INTERNAL_H
#define PICOBO_INTERNAL_H

#include "picobo.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>

/* ── Constants ─────────────────────────────────────────────────── */
#define PICOBO_MAX_DIM     128
#define PICOBO_MAX_GROUPS   64
/* Keep in sync with python/picobo/__init__.py (checked by tests/test_build.py
 * via gp_version()). */
#define PICOBO_VERSION     "0.4.1.1"

/* Fixed-size stack buffers throughout the C core are sized by PICOBO_MAX_DIM,
 * while gp_create() only admits n_dim <= GP_MAX_DIM. If a future edit raised
 * GP_MAX_DIM above PICOBO_MAX_DIM those buffers would overflow, so pin the
 * invariant at compile time. */
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(GP_MAX_DIM <= PICOBO_MAX_DIM,
               "GP_MAX_DIM must not exceed PICOBO_MAX_DIM (stack buffer size)");
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ── BLAS/LAPACK prototypes ────────────────────────────────────── */
/* We call Fortran BLAS/LAPACK directly via their C ABI names */

/* BLAS */
extern double ddot_(const int* n, const double* x, const int* incx,
                    const double* y, const int* incy);
extern void   dcopy_(const int* n, const double* x, const int* incx,
                     double* y, const int* incy);
extern void   dscal_(const int* n, const double* alpha,
                     double* x, const int* incx);
extern void   daxpy_(const int* n, const double* alpha,
                     const double* x, const int* incx,
                     double* y, const int* incy);
extern void   dgemv_(const char* trans, const int* m, const int* n,
                     const double* alpha, const double* A, const int* lda,
                     const double* x, const int* incx,
                     const double* beta, double* y, const int* incy);
extern void   dgemm_(const char* transa, const char* transb,
                     const int* m, const int* n, const int* k,
                     const double* alpha, const double* A, const int* lda,
                     const double* B, const int* ldb,
                     const double* beta, double* C, const int* ldc);
extern void   dsyrk_(const char* uplo, const char* trans,
                     const int* n, const int* k,
                     const double* alpha, const double* A, const int* lda,
                     const double* beta, double* C, const int* ldc);
extern void   dtrsv_(const char* uplo, const char* trans, const char* diag,
                     const int* n, const double* A, const int* lda,
                     double* x, const int* incx);
extern void   dtrsm_(const char* side, const char* uplo,
                     const char* transa, const char* diag,
                     const int* m, const int* n,
                     const double* alpha, const double* A, const int* lda,
                     double* B, const int* ldb);
extern double dnrm2_(const int* n, const double* x, const int* incx);

/* LAPACK */
extern void dpotrf_(const char* uplo, const int* n, double* A,
                    const int* lda, int* info);
extern void dpotrs_(const char* uplo, const int* n, const int* nrhs,
                    const double* A, const int* lda,
                    double* B, const int* ldb, int* info);
extern void dpotri_(const char* uplo, const int* n, double* A,
                    const int* lda, int* info);

/* ── L-BFGS-B Fortran interface ────────────────────────────────── */
extern void setulb_(const int* n, const int* m,
                    double* x, const double* l, const double* u,
                    const int* nbd, double* f, double* g,
                    const double* factr, const double* pgtol,
                    double* wa, int* iwa,
                    char* task, const int* iprint,
                    char* csave, int* lsave, int* isave, double* dsave,
                    int task_len, int csave_len);

/* ── Internal model structure ──────────────────────────────────── */
struct gp_model {
    /* Configuration */
    int D;
    gp_kernel_t kernel;
    double noise_var;
    int learn_noise;            /* 1 = include log(σn) in theta for joint L-BFGS */

    /* Fixed per-point observation noise (stochastic-kriging pattern):
     * when use_fixed_noise, diag entry i of K gets noise_var + fixed_noise[i].
     * fixed_noise has length N_alloc; row i corresponds to training row i
     * (same indexing as y), so gp_truncate needs no special handling. */
    int use_fixed_noise;
    double* fixed_noise;

    /* ARD mode */
    gp_ard_mode_t ard_mode;
    int n_theta;
    int n_groups;
    int* dim_to_group;          /* length D, NULL if not grouped */

    /* Hyperparameters: length n_theta */
    double* theta;
    double* theta_lower;
    double* theta_upper;

    /* Prior */
    int has_prior;
    double* prior_mean;         /* length n_theta, NULL if no prior */
    double* prior_var;          /* length n_theta */

    /* Precomputed: inv_ls2[d] = 1/ls_d^2 — always length D */
    double* inv_ls2;
    double  signal_var;         /* exp(theta[n_theta-1]) */

    /* Training data (owned, column-major) */
    int N;
    int N_alloc;
    double* X;                  /* N_alloc x D */
    double* y;                  /* N_alloc, centered */
    double  y_mean;

    /* Cached decomposition */
    double* L;                  /* N_alloc x N_alloc lower Cholesky */
    double* alpha;              /* K^{-1} y, length N_alloc */
    double  lml;
    int     fitted;             /* 1 if model has been fit */

    /* Optional K_inv cache */
    double* K_inv;              /* N x N */
    int     K_inv_valid;

    /* Workspace */
    double* work_N;
    double* work_N2;
    double* work_NN;

    /* Refit strategy */
    gp_refit_strategy_t refit_strategy;
    int refit_interval;
    int warm_restarts;        /* restarts for policy-driven warm refits */

    /* Adaptive refit state (GP_REFIT_ADAPTIVE): reference diagnostics from
     * just after the last refit, and degradation thresholds. */
    double adapt_nlpd_delta;
    double adapt_cov_delta;
    double adapt_ref_nlpd;
    double adapt_ref_cov;
    int    adapt_ref_valid;
    int updates_since_refit;
    int incremental_updates;
    int max_incremental;

    /* X normalization */
    int normalize_X;          /* 0 = off, 1 = on */
    double* X_min;            /* length D, min per dimension */
    double* X_range;          /* length D, range per dimension (max-min) */

    /* Condition number estimate */
    double cond_est;          /* Estimated condition number from Cholesky diagonal */

    /* Solver mode: 0 = Cholesky (default), 1 = hybrid CG for large N */
    int use_cg;

    /* Fitting objective (gp_fit_objective_t) and multi-restart selection
     * criterion (gp_restart_select_t) */
    int fit_objective;
    int restart_selection;

    /* EXPERIMENTAL: opt-in acquisition screen
     * K* cache (acq_cache.c). The screen's candidate set is static
     * within a run and X_train grows by one row per update, so the
     * O(N·M·D) cross-kernel K(X_train, X_cand) can be cached and grown
     * one row per tell instead of rebuilt every suggest. fit_epoch is
     * bumped by every gp_fit so a full data replacement can never alias
     * a stale cache (theta / normalization snapshots catch refits). */
    int screen_cache_enabled;
    struct acq_screen_cache* screen_cache;
    unsigned long long fit_epoch;
};

/* ── Signal variance index helper ─────────────────────────────── */
/* When learn_noise=1, theta layout is [ls..., log_sv, log_noise],
 * so signal_var moves from n_theta-1 to n_theta-2. */
static inline int gp_sv_index(const gp_model_t* m) {
    return m->n_theta - 1 - m->learn_noise;
}

/* ── Diagonal noise helper ─────────────────────────────────────── */
/* Total observation-noise variance on diagonal entry i of K: the scalar
 * (possibly learned) noise_var plus the optional fixed per-point term. */
static inline double gp_noise_diag(const gp_model_t* m, int i) {
    return m->noise_var + (m->use_fixed_noise ? m->fixed_noise[i] : 0.0);
}

/* ── Internal function declarations ────────────────────────────── */

/* utils.c */
void   picobo_precompute_inv_ls2(gp_model_t* model);
/* Grow the model's preallocated buffers to hold at least N_needed points.
 * Atomic: on allocation failure the model is left completely unchanged.
 * Returns 0 on success, -1 on out-of-memory. */
int    picobo_ensure_capacity(gp_model_t* model, int N_needed);
/* Gather column-major rows into a contiguous row-major buffer for SIMD:
 * out[i*D + d] = X_cm[i + d*lda]. Returns malloc'd buffer (caller frees)
 * or NULL on allocation failure (callers keep a strided scalar fallback). */
double* picobo_gather_rows(const double* X_cm, int N, int lda, int D);
double picobo_rand_uniform(double lo, double hi);
void   picobo_seed_rng(unsigned int seed);

/* kernels.c */
void kernel_matrix(const gp_model_t* model,
                   const double* X1, int N1, int lda1,
                   const double* X2, int N2, int lda2,
                   int symmetric, double* K_out, int ldk);
void kernel_cross(const gp_model_t* model,
                  const double* X_train, int N_train, int lda_train,
                  const double* X_test, int N_test, int lda_test,
                  double* K_out, int ldk);
double kernel_self(const gp_model_t* model);

/* kernels_grad.c */
void kernel_grad(const gp_model_t* model,
                 const double* X, int N, int lda_X,
                 const double* K, int ldk,
                 const double* Q, int ldq,
                 double* grad_out);     /* length n_theta */
/* Fill base such that dK/d(log ls_p)[i,j] = base[i,j] * c_p[i,j], where
 * c_p[i,j] = sum over dims d in group p of (x_id - x_jd)^2 / ls_d^2.
 * For RBF base = K (noise-free); for Matern it is the radial prefactor. */
void kernel_grad_base(const gp_model_t* model,
                      const double* X, int N, int lda_X,
                      const double* K, int ldk,
                      double* base_out, int ldb);
/* Materialize G = dK/d(log ls_p) (full symmetric N x N) from base. */
void kernel_grad_matrix_ls(const gp_model_t* model,
                           const double* X, int N, int lda_X,
                           const double* base, int ldb,
                           int p, double* G_out, int ldg);

/* cholesky.c */
int  cholesky_factorize(double* A, int N, double jitter);
int  cholesky_factorize_lda(double* A, int N, int lda, double jitter);
void cholesky_solve(const double* L, int N, double* b, int nrhs);
int  cholesky_inverse(double* L, int N);
int  cholesky_rank1_update(double* L, int N_old, int lda,
                           const double* k_cross, double k_self);

/* likelihood.c */
double compute_lml(gp_model_t* model, const double* theta);
double compute_lml_and_grad(gp_model_t* model,
                            const double* theta, double* grad_out);
double compute_lml_and_grad_cg(gp_model_t* model,
                                const double* theta, double* grad_out);

/* pseudo_lik.c — negative LOO pseudo-likelihood objective */
double compute_lpl(gp_model_t* model, const double* theta);
double compute_lpl_and_grad(gp_model_t* model,
                            const double* theta, double* grad_out);

/* hyperopt.c */
double hyperopt_lbfgsb(gp_model_t* model, double* theta,
                       int max_iter, double factr, double pgtol);
double hyperopt_multi_restart(gp_model_t* model, int n_restarts,
                              int max_iter);
double hyperopt_multi_restart_tol(gp_model_t* model, int n_restarts,
                                  int max_iter, double factr, double pgtol);

/* predict.c — uses public API */
/* Predict from a prebuilt cross-kernel K(X_train, X_cand) (N rows used,
 * leading dimension ldk >= N, M columns) instead of building it. Mirrors
 * gp_predict bit-for-bit: the mean gemv runs on kstar directly; the std
 * path packs rows [0,N) into an lda-N scratch so the dtrsm call matches
 * the uncached one argument-for-argument. Returns 0, or -1 on scratch
 * allocation failure with outputs untouched (caller must fall back). */
int gp_predict_prebuilt(const gp_model_t* model, int M,
                        const double* kstar, int ldk,
                        double* mean_out, double* std_out);

/* acquisition.c */
double normal_cdf(double x);
double normal_pdf(double x);
/* EI / LCB over a prebuilt K* (same contract as gp_predict_prebuilt).
 * Identical transforms to gp_acquisition_ei / gp_acquisition_lcb.
 * Return 0, or -1 on allocation failure with outputs untouched. */
int gp_acquisition_ei_prebuilt(const gp_model_t* model, int M,
                               const double* kstar, int ldk,
                               double f_best, double* ei_out);
int gp_acquisition_lcb_prebuilt(const gp_model_t* model, int M,
                                const double* kstar, int ldk,
                                double kappa, double* lcb_out);

/* acq_opt.c */
/* Fill X_out (M x D col-major, lda M) with the sampler's candidate set
 * in [0,1]^D — the exact generation optimize_acq uses (sobol offset 1,
 * halton offset 0; uniform/lhs consume the library-global RNG). */
void acq_generate_candidates(double* X_out, int M, int D, int sampler);

/* acq_cache.c — EXPERIMENTAL opt-in screen K* cache */
/* Ensure the model's screen cache covers (lb, ub, M, sampler) and rows
 * [0, model->N). Rebuilds on any mismatch (theta / normalization /
 * fit_epoch / bounds / size / sampler / capacity), appends rows for new
 * training points otherwise. On success returns 0 and sets *X_cand_out
 * (M x D col-major, lda M, scaled to [lb, ub]), *kstar_out and *ldk_out.
 * Returns -1 (allocation failure or unfit model) — caller must fall back
 * to the uncached path. */
int acq_cache_acquire(gp_model_t* model, const double* lb, const double* ub,
                      int M, int sampler,
                      const double** X_cand_out, const double** kstar_out,
                      int* ldk_out);
void acq_cache_destroy(struct acq_screen_cache* cache);
/* Called by gp_truncate BEFORE it shrinks model->N: marks cached rows
 * >= n as invalid (a later gp_update may overwrite those X rows while
 * growing N back, which the acquire-time check cannot see). */
void acq_cache_notify_truncate(struct acq_screen_cache* cache, int n);

/* loo.c */
void compute_K_inv(gp_model_t* model);

#endif /* PICOBO_INTERNAL_H */
