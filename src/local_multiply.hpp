#pragma once
#include <cosma/context.hpp>

namespace cosma {

template <typename Scalar>
void local_multiply(cosma_context<Scalar> *ctx,
                    Scalar *a,
                    Scalar *b,
                    Scalar *c,
                    int m,
                    int n,
                    int k,
                    Scalar alpha,
                    Scalar beta,
                    bool copy_c_back);

template <typename Scalar>
void local_multiply_cpu(Scalar *a,
                        Scalar *b,
                        Scalar *c,
                        int m,
                        int n,
                        int k,
                        Scalar alpha,
                        Scalar beta);

template <typename scalar>
void local_multiply(context<scalar> &ctx,
                    scalar *a,
                    scalar *b,
                    scalar *c,
                    int m,
                    int n,
                    int k,
                    scalar alpha,
                    scalar beta,
                    bool copy_c_back);

template <typename scalar>
void local_multiply(scalar *a,
                    scalar *b,
                    scalar *c,
                    int m,
                    int n,
                    int k,
                    scalar alpha,
                    scalar beta,
                    bool copy_c_back);

// The gemm behind local_multiply: gemm_cpu.cpp (host BLAS) or gpu/gemm_gpu.cpp
// (Tiled-MM, pins the matrices first). copy_c_back = false leaves the result on
// the device, CPU builds ignore it.
template <typename Scalar>
void local_gemm(cosma_context<Scalar> *ctx,
                Scalar *a,
                Scalar *b,
                Scalar *c,
                int m,
                int n,
                int k,
                Scalar alpha,
                Scalar beta,
                bool copy_c_back);
} // namespace cosma
