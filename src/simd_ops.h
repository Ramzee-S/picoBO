/**
 * simd_ops.h — AVX2+FMA SIMD operations for GP hot paths.
 *
 * Dual-accumulator pattern from GPFastR for hiding FMA latency.
 * Falls back to scalar when AVX2 is not available at compile time.
 */

#ifndef SIMD_OPS_H
#define SIMD_OPS_H

#include <math.h>

#ifdef __AVX2__
#include <immintrin.h>
#define PICOBO_HAS_AVX2 1
#else
#define PICOBO_HAS_AVX2 0
#endif

/**
 * SIMD dot product of two double arrays.
 * Uses dual accumulators to hide FMA latency (3-cycle on modern x86).
 */
static inline double simd_dot(const double *a, const double *b, int n) {
#if PICOBO_HAS_AVX2 && defined(__FMA__)
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();

    int i = 0;
    /* Process 8 elements per iteration (2x4 with dual accumulators) */
    for (; i + 7 < n; i += 8) {
        __m256d a0 = _mm256_loadu_pd(a + i);
        __m256d b0 = _mm256_loadu_pd(b + i);
        __m256d a1 = _mm256_loadu_pd(a + i + 4);
        __m256d b1 = _mm256_loadu_pd(b + i + 4);
        acc0 = _mm256_fmadd_pd(a0, b0, acc0);
        acc1 = _mm256_fmadd_pd(a1, b1, acc1);
    }
    /* Process remaining 4 elements */
    for (; i + 3 < n; i += 4) {
        __m256d a0 = _mm256_loadu_pd(a + i);
        __m256d b0 = _mm256_loadu_pd(b + i);
        acc0 = _mm256_fmadd_pd(a0, b0, acc0);
    }

    /* Horizontal sum */
    acc0 = _mm256_add_pd(acc0, acc1);
    __m128d lo = _mm256_castpd256_pd128(acc0);
    __m128d hi = _mm256_extractf128_pd(acc0, 1);
    lo = _mm_add_pd(lo, hi);
    hi = _mm_unpackhi_pd(lo, lo);
    lo = _mm_add_sd(lo, hi);
    double result = _mm_cvtsd_f64(lo);

    /* Scalar tail */
    for (; i < n; i++) {
        result += a[i] * b[i];
    }
    return result;
#else
    /* Scalar fallback */
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        sum += a[i] * b[i];
    }
    return sum;
#endif
}

/**
 * SIMD squared distance: ||a - b||^2.
 * Dual accumulators for FMA latency hiding.
 */
static inline double simd_squared_dist(const double *a, const double *b, int n) {
#if PICOBO_HAS_AVX2 && defined(__FMA__)
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();

    int i = 0;
    for (; i + 7 < n; i += 8) {
        __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i));
        __m256d d1 = _mm256_sub_pd(_mm256_loadu_pd(a + i + 4), _mm256_loadu_pd(b + i + 4));
        acc0 = _mm256_fmadd_pd(d0, d0, acc0);
        acc1 = _mm256_fmadd_pd(d1, d1, acc1);
    }
    for (; i + 3 < n; i += 4) {
        __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i));
        acc0 = _mm256_fmadd_pd(d0, d0, acc0);
    }

    acc0 = _mm256_add_pd(acc0, acc1);
    __m128d lo = _mm256_castpd256_pd128(acc0);
    __m128d hi = _mm256_extractf128_pd(acc0, 1);
    lo = _mm_add_pd(lo, hi);
    hi = _mm_unpackhi_pd(lo, lo);
    lo = _mm_add_sd(lo, hi);
    double result = _mm_cvtsd_f64(lo);

    for (; i < n; i++) {
        double d = a[i] - b[i];
        result += d * d;
    }
    return result;
#else
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        double d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
#endif
}

/**
 * SIMD weighted squared distance: sum((a[i]-b[i])^2 * w[i]).
 * Used for ARD kernel computation with inv_ls2 weights.
 */
static inline double simd_weighted_sqdist(const double *a, const double *b,
                                           const double *w, int n) {
#if PICOBO_HAS_AVX2 && defined(__FMA__)
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();

    int i = 0;
    for (; i + 7 < n; i += 8) {
        __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i));
        __m256d d1 = _mm256_sub_pd(_mm256_loadu_pd(a + i + 4), _mm256_loadu_pd(b + i + 4));
        __m256d w0 = _mm256_loadu_pd(w + i);
        __m256d w1 = _mm256_loadu_pd(w + i + 4);
        __m256d dd0 = _mm256_mul_pd(d0, d0);
        __m256d dd1 = _mm256_mul_pd(d1, d1);
        acc0 = _mm256_fmadd_pd(dd0, w0, acc0);
        acc1 = _mm256_fmadd_pd(dd1, w1, acc1);
    }
    for (; i + 3 < n; i += 4) {
        __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i));
        __m256d w0 = _mm256_loadu_pd(w + i);
        __m256d dd0 = _mm256_mul_pd(d0, d0);
        acc0 = _mm256_fmadd_pd(dd0, w0, acc0);
    }

    acc0 = _mm256_add_pd(acc0, acc1);
    __m128d lo = _mm256_castpd256_pd128(acc0);
    __m128d hi = _mm256_extractf128_pd(acc0, 1);
    lo = _mm_add_pd(lo, hi);
    hi = _mm_unpackhi_pd(lo, lo);
    lo = _mm_add_sd(lo, hi);
    double result = _mm_cvtsd_f64(lo);

    for (; i < n; i++) {
        double d = a[i] - b[i];
        result += d * d * w[i];
    }
    return result;
#else
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        double d = a[i] - b[i];
        sum += d * d * w[i];
    }
    return sum;
#endif
}

/**
 * SIMD weighted squared-difference accumulation:
 *   acc[i] += coeff * (a[i] - b[i])^2 * w[i]
 * Used by the kernel-gradient contraction (per-dimension lengthscale
 * gradients accumulated across pairs, folded into theta buckets once at
 * the end).
 */
static inline void simd_acc_weighted_sqdiff(double *acc, const double *a,
                                            const double *b, const double *w,
                                            double coeff, int n) {
#if PICOBO_HAS_AVX2 && defined(__FMA__)
    __m256d cf = _mm256_set1_pd(coeff);

    int i = 0;
    for (; i + 3 < n; i += 4) {
        __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i));
        __m256d w0 = _mm256_loadu_pd(w + i);
        __m256d dd0 = _mm256_mul_pd(d0, d0);
        __m256d t0 = _mm256_mul_pd(_mm256_mul_pd(dd0, w0), cf);
        _mm256_storeu_pd(acc + i, _mm256_add_pd(_mm256_loadu_pd(acc + i), t0));
    }
    for (; i < n; i++) {
        double d = a[i] - b[i];
        acc[i] += coeff * d * d * w[i];
    }
#else
    for (int i = 0; i < n; i++) {
        double d = a[i] - b[i];
        acc[i] += coeff * d * d * w[i];
    }
#endif
}

#endif /* SIMD_OPS_H */
