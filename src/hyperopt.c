/* hyperopt.c — Hyperparameter optimization for picoBO
 *
 * Uses L-BFGS-B (bound-constrained quasi-Newton) via the Fortran
 * implementation by Zhu, Byrd, Lu-Chen, and Nocedal.  Each call to
 * setulb_ either requests a function/gradient evaluation ("FG") or
 * reports a new iterate ("NEW_X"), convergence ("CONV"), or error.
 *
 * Multi-restart strategy: the first restart is a warm start from the
 * current theta; subsequent restarts sample random starting points
 * within the theta bounds.
 */

#include "picobo_internal.h"
#include <stdio.h>

/* ── Helper: pad a C string into a Fortran-style fixed-width char array ── */
static void
fill_task(char* task, const char* str, int len)
{
    int slen = (int)strlen(str);
    if (slen > len) slen = len;
    memcpy(task, str, (size_t)slen);
    for (int i = slen; i < len; i++)
        task[i] = ' ';
}

/* ── hyperopt_lbfgsb ─────────────────────────────────────────────────
 * Run a single L-BFGS-B optimization from the given starting point.
 *
 * Parameters:
 *   model    — GP model (used for LML evaluation; theta bounds read from it)
 *   theta    — starting point on entry, optimal point on exit (length n_theta)
 *   max_iter — maximum number of L-BFGS-B iterations
 *   factr    — convergence tolerance on function value (relative)
 *              Typical: 1e7 (moderate), 1e1 (very tight)
 *   pgtol    — convergence tolerance on projected gradient norm
 *              Typical: 1e-5
 *
 * Returns: final negative LML value.
 */
double hyperopt_lbfgsb(gp_model_t* model, double* theta,
                       int max_iter, double factr, double pgtol)
{
    const int n = model->n_theta;
    const int m = 10;  /* L-BFGS-B memory (number of corrections) */

    /* ── Allocate workspace ──────────────────────────────────────── */
    /* Bound types: 2 = both lower and upper bounded for all params */
    int* nbd = (int*)malloc((size_t)n * sizeof(int));
    if (!nbd) return 1e20;
    for (int i = 0; i < n; i++)
        nbd[i] = 2;

    /* Gradient vector */
    double* g = (double*)calloc((size_t)n, sizeof(double));

    /* L-BFGS-B real workspace:
     * wa size = (2*m + 5)*n + 11*m*m + 8*m  */
    size_t wa_size = (size_t)(2 * m + 5) * n + (size_t)11 * m * m + 8 * m;
    double* wa = (double*)calloc(wa_size, sizeof(double));

    /* L-BFGS-B integer workspace: iwa size = 3*n */
    int* iwa = (int*)calloc((size_t)3 * n, sizeof(int));

    /* Fortran character arrays (fixed length 60) */
    char task[60];
    char csave[60];
    fill_task(task, "START", 60);
    memset(csave, ' ', 60);

    /* Fortran logicals and integer/double save arrays */
    int    lsave[4];
    int    isave[44];
    double dsave[29];

    memset(lsave, 0, sizeof(lsave));
    memset(isave, 0, sizeof(isave));
    memset(dsave, 0, sizeof(dsave));

    /* Suppress L-BFGS-B internal printing */
    int iprint = -1;

    /* Function value */
    double f = 0.0;

    if (!g || !wa || !iwa) {
        free(nbd); free(g); free(wa); free(iwa);
        return 1e20;
    }

    /* ── Main L-BFGS-B loop ──────────────────────────────────────── */
    int iter = 0;
    for (;;) {
        setulb_(&n, &m, theta,
                model->theta_lower, model->theta_upper,
                nbd, &f, g, &factr, &pgtol,
                wa, iwa, task, &iprint,
                csave, lsave, isave, dsave,
                60, 60);

        if (strncmp(task, "FG", 2) == 0) {
            /* L-BFGS-B requests function and gradient evaluation */
            if (model->fit_objective == GP_OBJ_LOO)
                f = compute_lpl_and_grad(model, theta, g);
            else if (model->use_cg && model->N >= 300)
                f = compute_lml_and_grad_cg(model, theta, g);
            else
                f = compute_lml_and_grad(model, theta, g);
        }
        else if (strncmp(task, "NEW_X", 5) == 0) {
            /* A new iterate has been accepted */
            iter++;
            if (iter >= max_iter) {
                /* Force termination by setting task to STOP */
                fill_task(task, "STOP", 60);
            }
            /* Otherwise continue the loop — L-BFGS-B will call
             * setulb_ again with the current task */
        }
        else {
            /* task starts with "CONV", "STOP", "ERROR", or "ABNO"
             * — optimization has terminated */
            break;
        }
    }

    /* Ensure final f corresponds to the returned theta */
    f = (model->fit_objective == GP_OBJ_LOO)
        ? compute_lpl(model, theta)
        : compute_lml(model, theta);

    /* ── Cleanup ─────────────────────────────────────────────────── */
    free(nbd);
    free(g);
    free(wa);
    free(iwa);

    return f;
}

/* ── hyperopt_multi_restart ──────────────────────────────────────────
 * Multi-restart hyperparameter optimization.
 *
 * Parameters:
 *   model      — GP model
 *   n_restarts — total number of restarts (including the warm start)
 *   max_iter   — maximum L-BFGS-B iterations per restart
 *
 * Strategy:
 *   Restart 0: warm start from model->theta (current hyperparameters)
 *   Restarts 1..n_restarts-1: random starting points within bounds
 *
 * On exit: model->theta is set to the best theta found.
 * Returns: best (lowest) selection score — the objective value (negative
 * LML, or negative LPL under GP_OBJ_LOO), or the LOO NLPD under
 * GP_SELECT_LOO. Callers comparing across invocations (e.g. the noise
 * grid) therefore select on the same criterion automatically.
 */
double hyperopt_multi_restart(gp_model_t* model, int n_restarts,
                              int max_iter)
{
    /* Tighter convergence for better hyperparameter quality.
     * factr=1e4 (was 1e7): converges ~2-3 more L-BFGS iterations but
     * produces measurably better lengthscales.
     * pgtol=1e-6 (was 1e-5): tighter gradient criterion. */
    return hyperopt_multi_restart_tol(model, n_restarts, max_iter,
                                      1e4, 1e-6);
}

/* As hyperopt_multi_restart, but with caller-chosen L-BFGS-B convergence
 * tolerances. Looser tolerances (e.g. factr=1e7, pgtol=1e-4) suit the
 * amortized/bounded refit policy, where each refit only needs to TRACK a
 * one-step-stale optimum rather than polish it. factr/pgtol <= 0 fall back
 * to the standard quality tolerances (1e4 / 1e-6). */
double hyperopt_multi_restart_tol(gp_model_t* model, int n_restarts,
                                  int max_iter, double factr, double pgtol)
{
    const int n_theta = model->n_theta;

    if (factr <= 0.0) factr = 1e4;
    if (pgtol <= 0.0) pgtol = 1e-6;

    /* Save the initial theta for the warm start */
    double* best_theta = (double*)malloc((size_t)n_theta * sizeof(double));
    double* try_theta  = (double*)malloc((size_t)n_theta * sizeof(double));

    if (!best_theta || !try_theta) {
        free(best_theta);
        free(try_theta);
        return 1e20;
    }

    memcpy(best_theta, model->theta, (size_t)n_theta * sizeof(double));
    double best_f = 1e20;

    /* Ensure at least 1 restart */
    if (n_restarts < 1)
        n_restarts = 1;

    for (int r = 0; r < n_restarts; r++) {
        if (r == 0) {
            /* Warm start: use current theta */
            memcpy(try_theta, model->theta, (size_t)n_theta * sizeof(double));
        } else {
            /* Random start within bounds (kernel params only).
             * When learn_noise, keep noise at the data-informed
             * estimate — randomizing it wastes L-BFGS iterations. */
            int n_rand = model->learn_noise ? n_theta - 1 : n_theta;
            for (int j = 0; j < n_rand; j++) {
                try_theta[j] = picobo_rand_uniform(
                    model->theta_lower[j], model->theta_upper[j]);
            }
            if (model->learn_noise)
                try_theta[n_theta - 1] = model->theta[n_theta - 1];
        }

        double f = hyperopt_lbfgsb(model, try_theta, max_iter, factr, pgtol);

        /* Selection score: by default the objective value; with
         * GP_SELECT_LOO the restart is scored by its LOO NLPD instead
         * (one extra Cholesky + dpotri; skipped when the objective is
         * already the LOO pseudo-likelihood). */
        if (model->restart_selection == GP_SELECT_LOO
            && model->fit_objective != GP_OBJ_LOO
            && f < 1e19)
            f = compute_lpl(model, try_theta);

        if (f < best_f) {
            best_f = f;
            memcpy(best_theta, try_theta, (size_t)n_theta * sizeof(double));
        }
    }

    /* Install the best theta into the model */
    memcpy(model->theta, best_theta, (size_t)n_theta * sizeof(double));
    picobo_precompute_inv_ls2(model);

    free(best_theta);
    free(try_theta);

    return best_f;
}
