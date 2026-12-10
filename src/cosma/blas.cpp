#include <cosma/blas.hpp>

#include <cstdint>

// The file is not needed if GPU is used
#ifdef COSMA_WITH_BLAS

namespace {
#ifdef COSMA_BLAS_INT64
using blas_int = std::int64_t;
#else
using blas_int = int;
#endif
} // namespace

// Fortran BLAS interface.
//
// The hidden string-length arguments of the character parameters are omitted,
// which is the usual practice for calling ?gemm from C/C++ and works with all
// common BLAS implementations.
extern "C" {
void sgemm_(const char *transa,
            const char *transb,
            const blas_int *m,
            const blas_int *n,
            const blas_int *k,
            const float *alpha,
            const float *a,
            const blas_int *lda,
            const float *b,
            const blas_int *ldb,
            const float *beta,
            float *c,
            const blas_int *ldc);

void dgemm_(const char *transa,
            const char *transb,
            const blas_int *m,
            const blas_int *n,
            const blas_int *k,
            const double *alpha,
            const double *a,
            const blas_int *lda,
            const double *b,
            const blas_int *ldb,
            const double *beta,
            double *c,
            const blas_int *ldc);

void cgemm_(const char *transa,
            const char *transb,
            const blas_int *m,
            const blas_int *n,
            const blas_int *k,
            const std::complex<float> *alpha,
            const std::complex<float> *a,
            const blas_int *lda,
            const std::complex<float> *b,
            const blas_int *ldb,
            const std::complex<float> *beta,
            std::complex<float> *c,
            const blas_int *ldc);

void zgemm_(const char *transa,
            const char *transb,
            const blas_int *m,
            const blas_int *n,
            const blas_int *k,
            const std::complex<double> *alpha,
            const std::complex<double> *a,
            const blas_int *lda,
            const std::complex<double> *b,
            const blas_int *ldb,
            const std::complex<double> *beta,
            std::complex<double> *c,
            const blas_int *ldc);
}

namespace cosma {
namespace {
constexpr char no_trans = 'N';
}

void gemm(const int M,
          const int N,
          const int K,
          const double alpha,
          const double *A,
          const int lda,
          const double *B,
          const int ldb,
          const double beta,
          double *C,
          const int ldc) {
    const blas_int m = M, n = N, k = K;
    const blas_int lda_ = lda, ldb_ = ldb, ldc_ = ldc;
    dgemm_(&no_trans, &no_trans, &m, &n, &k,
           &alpha, A, &lda_, B, &ldb_, &beta, C, &ldc_);
}

void gemm(const int M,
          const int N,
          const int K,
          const std::complex<double> alpha,
          const std::complex<double> *A,
          const int lda,
          const std::complex<double> *B,
          const int ldb,
          const std::complex<double> beta,
          std::complex<double> *C,
          const int ldc) {
    const blas_int m = M, n = N, k = K;
    const blas_int lda_ = lda, ldb_ = ldb, ldc_ = ldc;
    zgemm_(&no_trans, &no_trans, &m, &n, &k,
           &alpha, A, &lda_, B, &ldb_, &beta, C, &ldc_);
}

void gemm(const int M,
          const int N,
          const int K,
          const float alpha,
          const float *A,
          const int lda,
          const float *B,
          const int ldb,
          const float beta,
          float *C,
          const int ldc) {
    const blas_int m = M, n = N, k = K;
    const blas_int lda_ = lda, ldb_ = ldb, ldc_ = ldc;
    sgemm_(&no_trans, &no_trans, &m, &n, &k,
           &alpha, A, &lda_, B, &ldb_, &beta, C, &ldc_);
}

void gemm(const int M,
          const int N,
          const int K,
          const std::complex<float> alpha,
          const std::complex<float> *A,
          const int lda,
          const std::complex<float> *B,
          const int ldb,
          const std::complex<float> beta,
          std::complex<float> *C,
          const int ldc) {
    const blas_int m = M, n = N, k = K;
    const blas_int lda_ = lda, ldb_ = ldb, ldc_ = ldc;
    cgemm_(&no_trans, &no_trans, &m, &n, &k,
           &alpha, A, &lda_, B, &ldb_, &beta, C, &ldc_);
}

} // namespace cosma
#endif
