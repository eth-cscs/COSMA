// CPU builds: local gemm with the host BLAS
#include "blas.hpp"
#include "local_multiply.hpp"
#include "profiler.hpp"

#include <complex>

namespace cosma {

template <typename Scalar>
void local_gemm(cosma_context<Scalar> *,
                Scalar *matrixA,
                Scalar *matrixB,
                Scalar *matrixC,
                int m,
                int n,
                int k,
                Scalar alpha,
                Scalar beta,
                bool) {
    PE(multiply_computation_gemm);
    gemm(m, n, k, alpha, matrixA, m, matrixB, k, beta, matrixC, m);
    PL();
}

// template instantiations
template void local_gemm<double>(cosma_context<double> *ctx,
    double *matrixA,
    double *matrixB,
    double *matrixC,
    int m,
    int n,
    int k,
    double alpha,
    double beta,
    bool copy_c_back);

template void local_gemm<float>(cosma_context<float> *ctx,
    float *matrixA,
    float *matrixB,
    float *matrixC,
    int m,
    int n,
    int k,
    float alpha,
    float beta,
    bool copy_c_back);

template void local_gemm<std::complex<double>>(cosma_context<std::complex<double>> *ctx,
    std::complex<double> *matrixA,
    std::complex<double> *matrixB,
    std::complex<double> *matrixC,
    int m,
    int n,
    int k,
    std::complex<double> alpha,
    std::complex<double> beta,
    bool copy_c_back);

template void local_gemm<std::complex<float>>(cosma_context<std::complex<float>> *ctx,
    std::complex<float> *matrixA,
    std::complex<float> *matrixB,
    std::complex<float> *matrixC,
    int m,
    int n,
    int k,
    std::complex<float> alpha,
    std::complex<float> beta,
    bool copy_c_back);

} // namespace cosma
