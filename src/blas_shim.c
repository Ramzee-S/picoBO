/* blas_shim.c — plain-name BLAS-1 forwarders for symbol-prefixed BLAS builds.
 *
 * picoBO's C sources are remapped at compile time (-Ddaxpy_=scipy_daxpy_, ...)
 * so they call a symbol-prefixed BLAS directly. But the vendored Fortran
 * L-BFGS-B (external/lbfgsb/*.f) also references four BLAS-1 routines under
 * their *plain* Fortran names — daxpy_, dcopy_, ddot_, dscal_ — and Fortran
 * cannot be remapped the same way. When the linked BLAS exports prefixed
 * symbols (scipy-openblas32 exports scipy_daxpy_ etc.), those plain names are
 * otherwise undefined.
 *
 * This file supplies them, forwarding to the prefixed implementations. It is
 * compiled and linked ONLY for prefixed-BLAS builds (guarded by
 * PICOBO_BLAS_SHIM_SCIPY, set by CMake) and is NOT subject to the -D symbol
 * remap applied to the rest of the C, so the plain names below stay plain.
 * For an ordinary system BLAS (plain symbols) this file is not built at all.
 */
#ifdef PICOBO_BLAS_SHIM_SCIPY

extern void   scipy_daxpy_(const int *n, const double *da, const double *dx,
                           const int *incx, double *dy, const int *incy);
extern void   scipy_dcopy_(const int *n, const double *dx, const int *incx,
                           double *dy, const int *incy);
extern double scipy_ddot_ (const int *n, const double *dx, const int *incx,
                           const double *dy, const int *incy);
extern void   scipy_dscal_(const int *n, const double *da, double *dx,
                           const int *incx);

void daxpy_(const int *n, const double *da, const double *dx,
            const int *incx, double *dy, const int *incy) {
    scipy_daxpy_(n, da, dx, incx, dy, incy);
}

void dcopy_(const int *n, const double *dx, const int *incx,
            double *dy, const int *incy) {
    scipy_dcopy_(n, dx, incx, dy, incy);
}

double ddot_(const int *n, const double *dx, const int *incx,
             const double *dy, const int *incy) {
    return scipy_ddot_(n, dx, incx, dy, incy);
}

void dscal_(const int *n, const double *da, double *dx, const int *incx) {
    scipy_dscal_(n, da, dx, incx);
}

#endif /* PICOBO_BLAS_SHIM_SCIPY */
