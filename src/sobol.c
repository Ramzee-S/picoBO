/**
 * sobol.c — Sobol quasi-random sequence generator.
 *
 * Gray-code implementation: O(1) per point.
 * Tabulated direction numbers for dimensions 2-21, scrambled Van der Corput fallback.
 * Supports up to PICOBO_MAX_DIM (128) dimensions.
 *
 * Based on:
 *   S. Joe and F.Y. Kuo, "Constructing Sobol sequences with better
 *   two-dimensional projections", SIAM J. Sci. Comput. 30, 2635-2654 (2008).
 *
 * The polynomials for dimensions 2-14 follow the table of Joe and Kuo
 * (https://web.maths.unsw.edu.au/~fkuo/sobol/), whose licence is reproduced
 * below. The initial direction numbers, and the polynomials for dimensions
 * 15-21, are picoBO's own choice; the latter are not all primitive.
 *
 * Copyright (c) 2008, Frances Y. Kuo and Stephen Joe
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 *     * Redistributions of source code must retain the above copyright
 *       notice, this list of conditions and the following disclaimer.
 *
 *     * Redistributions in binary form must reproduce the above copyright
 *       notice, this list of conditions and the following disclaimer in the
 *       documentation and/or other materials provided with the distribution.
 *
 *     * Neither the names of the copyright holders nor the names of the
 *       University of New South Wales and the University of Waikato
 *       and its contributors may be used to endorse or promote products derived
 *       from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 * (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 * LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
 * ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include "picobo_internal.h"
#include <string.h>
#include <stdlib.h>

#define SOBOL_BITS 32
#define SOBOL_MAX_DIM_JK 21  /* dimensions with tabulated direction numbers */

/* ── Initial direction numbers ──────────────────────────────────── */

/* Each entry: { degree s, polynomial coefficient a, m[1..s] }
 * Polynomial over GF(2): x^s + a_{s-1}*x^{s-1} + ... + a_0
 * 'a' encodes the coefficients (excluding leading x^s and constant 1):
 *   bit k of 'a' is the coefficient of x^k.
 */
typedef struct {
    int s;          /* degree of the polynomial */
    unsigned a;     /* polynomial coefficients (excluding x^s and 1) */
    unsigned m[6];  /* initial direction numbers m[1..s] (odd integers) */
} jk_entry_t;

/* Direction numbers for dimensions 2-21 (polynomials of dims 2-14 as in Joe-Kuo) */
static const jk_entry_t JK_INIT[] = {
    /* dim 2:  s=1, poly=x+1, a=0 */
    { 1, 0, { 1 } },
    /* dim 3:  s=2, poly=x^2+x+1, a=1 */
    { 2, 1, { 1, 1 } },
    /* dim 4:  s=3, poly=x^3+x+1, a=1 */
    { 3, 1, { 1, 1, 1 } },
    /* dim 5:  s=3, poly=x^3+x^2+1, a=2 */
    { 3, 2, { 1, 3, 1 } },
    /* dim 6:  s=4, poly=x^4+x+1, a=1 */
    { 4, 1, { 1, 1, 1, 1 } },
    /* dim 7:  s=4, poly=x^4+x^3+1, a=4 */
    { 4, 4, { 1, 3, 5, 1 } },
    /* dim 8:  s=5, poly=x^5+x^2+1, a=2 */
    { 5, 2, { 1, 1, 5, 3, 1 } },
    /* dim 9:  s=5, poly=x^5+x^3+1, a=4 */
    { 5, 4, { 1, 3, 1, 7, 1 } },
    /* dim 10: s=5, poly=x^5+x^3+x^2+x+1, a=7 */
    { 5, 7, { 1, 1, 7, 1, 1 } },
    /* dim 11: s=5, poly=x^5+x^4+x^2+x+1, a=11 */
    { 5, 11, { 1, 3, 7, 7, 1 } },
    /* dim 12: s=5, poly=x^5+x^4+x^3+x+1, a=13 */
    { 5, 13, { 1, 1, 3, 5, 1 } },
    /* dim 13: s=5, poly=x^5+x^4+x^3+x^2+1, a=14 */
    { 5, 14, { 1, 3, 5, 5, 1 } },
    /* dim 14: s=6, poly=x^6+x+1, a=1 */
    { 6, 1, { 1, 1, 1, 1, 1, 1 } },
    /* dim 15: s=6, poly=x^6+x^4+x^2+x+1, a=11 */
    { 6, 11, { 1, 1, 3, 3, 1, 1 } },
    /* dim 16: s=6, poly=x^6+x^5+x^2+x+1, a=19 */
    { 6, 19, { 1, 3, 1, 1, 1, 1 } },
    /* dim 17: s=6, poly=x^6+x^5+x^3+x^2+1, a=25 */
    { 6, 25, { 1, 3, 3, 5, 1, 1 } },
    /* dim 18: s=6, poly=x^6+x^5+x^4+x+1, a=37 */
    { 6, 37, { 1, 1, 5, 7, 1, 1 } },
    /* dim 19: s=6, poly=x^6+x^5+x^4+x^2+x+1, a=41 */
    { 6, 41, { 1, 3, 5, 3, 1, 1 } },
    /* dim 20: s=5 */
    { 5, 8, { 1, 1, 3, 1, 1 } },
    /* dim 21 */
    { 5, 16, { 1, 3, 1, 3, 1 } },
};
#define N_JK_ENTRIES (sizeof(JK_INIT) / sizeof(JK_INIT[0]))

/* ── Sobol state ──────────────────────────────────────────────── */

typedef struct {
    unsigned V[PICOBO_MAX_DIM][SOBOL_BITS];  /* direction numbers */
    unsigned state[PICOBO_MAX_DIM];           /* current Gray-code state */
    int D;
    int count;  /* number of points generated */
} sobol_state_t;

/* Rightmost zero bit position (Gray-code trick) */
static int rightmost_zero(unsigned n) {
    /* ~n has 1 where n has 0; position of lowest set bit in ~n */
    unsigned v = ~n & (n + 1);
    int pos = 0;
    while (v > 1) { v >>= 1; pos++; }
    return pos;
}

/* Initialize Sobol direction numbers for all dimensions */
static void sobol_init(sobol_state_t *s, int D) {
    memset(s, 0, sizeof(sobol_state_t));
    s->D = D;
    s->count = 0;

    /* Dimension 0: Van der Corput in base 2 */
    for (int i = 0; i < SOBOL_BITS; i++) {
        s->V[0][i] = 1u << (SOBOL_BITS - 1 - i);
    }

    /* Dimensions 1..D-1: use the tabulated direction numbers */
    for (int d = 1; d < D; d++) {
        if (d - 1 < (int)N_JK_ENTRIES) {
            const jk_entry_t *jk = &JK_INIT[d - 1];
            int deg = jk->s;

            /* Set initial direction numbers (left-justified in 32 bits) */
            for (int i = 0; i < deg && i < SOBOL_BITS; i++) {
                s->V[d][i] = jk->m[i] << (SOBOL_BITS - 1 - i);
            }

            /* Generate remaining via recurrence:
             * V[i] = V[i-s] XOR (V[i-s] >> s)
             *       XOR sum_k( a_k * V[i-s+k] )   for k=1..s-1
             * where a_k is bit (s-1-k) of the polynomial coefficient.
             */
            for (int i = deg; i < SOBOL_BITS; i++) {
                unsigned val = s->V[d][i - deg] ^ (s->V[d][i - deg] >> deg);
                for (int k = 1; k < deg; k++) {
                    if ((jk->a >> (deg - 1 - k)) & 1) {
                        val ^= s->V[d][i - deg + k];
                    }
                }
                s->V[d][i] = val;
            }
        } else {
            /* Fallback for high dimensions: scrambled Van der Corput */
            unsigned scramble = (unsigned)(d * 2654435761u);
            scramble = scramble * 2246822519u;
            for (int i = 0; i < SOBOL_BITS; i++) {
                s->V[d][i] = (1u << (SOBOL_BITS - 1 - i)) ^ (scramble >> (i % 16));
            }
        }
    }
}

/* Generate the next point. Returns values in [0, 1)^D */
static void sobol_next(sobol_state_t *s, double *out) {
    if (s->count == 0) {
        /* First point is zero (or could be 0.5^D for scrambled) */
        for (int d = 0; d < s->D; d++) {
            out[d] = 0.0;
        }
        s->count++;
        return;
    }

    /* Gray code: find rightmost zero bit of (count - 1) */
    int c = rightmost_zero((unsigned)(s->count - 1));
    if (c >= SOBOL_BITS) c = SOBOL_BITS - 1;

    double scale = 1.0 / 4294967296.0;  /* 1 / 2^32 */
    for (int d = 0; d < s->D; d++) {
        s->state[d] ^= s->V[d][c];
        out[d] = s->state[d] * scale;
    }
    s->count++;
}

/* ── Public function: generate M Sobol points ─────────────────── */

/**
 * Generate M quasi-random points in [0,1]^D using Sobol sequence.
 * Output: X_out is column-major (stride lda), X_out[i + j*lda] = point i, dim j.
 * offset: skip the first 'offset' points (for multiple calls).
 */
void sobol_generate(double *X_out, int M, int D, int lda, int offset) {
    sobol_state_t state;
    sobol_init(&state, D);

    double point[PICOBO_MAX_DIM];

    /* Skip offset points */
    for (int i = 0; i < offset; i++) {
        sobol_next(&state, point);
    }

    /* Generate M points */
    for (int i = 0; i < M; i++) {
        sobol_next(&state, point);
        for (int j = 0; j < D; j++) {
            X_out[i + j * lda] = point[j];
        }
    }
}
