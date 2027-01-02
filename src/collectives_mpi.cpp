// collectives of host buffers with MPI
#include "collectives.hpp"
#include "communicator.hpp"
#include "context_impl.hpp"

#include <complex>

namespace cosma {
namespace collectives {

bool on_device() { return false; }

template <typename Scalar>
void copy(cosma_context<Scalar> *ctx,
          Interval &P,
          Scalar *in,
          Scalar *out,
          Scalar *reshuffle_buffer,
          std::vector<std::vector<int>> &size_before,
          std::vector<int> &total_before,
          int total_after,
          size_t step) {
    ctx->internal().cosma_comm()->copy(P,
                                       in,
                                       out,
                                       reshuffle_buffer,
                                       size_before,
                                       total_before,
                                       total_after,
                                       step);
}

template <typename Scalar>
void reduce(cosma_context<Scalar> *ctx,
            Interval &P,
            Scalar *LC,
            Scalar *C,
            Scalar *reshuffle_buffer,
            Scalar *reduce_buffer,
            std::vector<std::vector<int>> &c_current,
            std::vector<int> &c_total_current,
            std::vector<std::vector<int>> &c_expanded,
            std::vector<int> &c_total_expanded,
            Scalar alpha,
            Scalar beta,
            size_t step,
            bool) {
    ctx->internal().cosma_comm()->reduce(P,
                                         LC,
                                         C,
                                         reshuffle_buffer,
                                         reduce_buffer,
                                         c_current,
                                         c_total_current,
                                         c_expanded,
                                         c_total_expanded,
                                         alpha,
                                         beta,
                                         step);
}

// template instantiations
template void copy<float>(
    cosma_context<float> *ctx,
    Interval &P,
    float *in,
    float *out,
    float *reshuffle_buffer,
    std::vector<std::vector<int>> &size_before,
    std::vector<int> &total_before,
    int total_after,
    size_t step);

template void reduce<float>(
    cosma_context<float> *ctx,
    Interval &P,
    float *LC,
    float *C,
    float *reshuffle_buffer,
    float *reduce_buffer,
    std::vector<std::vector<int>> &c_current,
    std::vector<int> &c_total_current,
    std::vector<std::vector<int>> &c_expanded,
    std::vector<int> &c_total_expanded,
    float alpha,
    float beta,
    size_t step,
    bool copy_c_back);

template void copy<double>(
    cosma_context<double> *ctx,
    Interval &P,
    double *in,
    double *out,
    double *reshuffle_buffer,
    std::vector<std::vector<int>> &size_before,
    std::vector<int> &total_before,
    int total_after,
    size_t step);

template void reduce<double>(
    cosma_context<double> *ctx,
    Interval &P,
    double *LC,
    double *C,
    double *reshuffle_buffer,
    double *reduce_buffer,
    std::vector<std::vector<int>> &c_current,
    std::vector<int> &c_total_current,
    std::vector<std::vector<int>> &c_expanded,
    std::vector<int> &c_total_expanded,
    double alpha,
    double beta,
    size_t step,
    bool copy_c_back);

template void copy<std::complex<float>>(
    cosma_context<std::complex<float>> *ctx,
    Interval &P,
    std::complex<float> *in,
    std::complex<float> *out,
    std::complex<float> *reshuffle_buffer,
    std::vector<std::vector<int>> &size_before,
    std::vector<int> &total_before,
    int total_after,
    size_t step);

template void reduce<std::complex<float>>(
    cosma_context<std::complex<float>> *ctx,
    Interval &P,
    std::complex<float> *LC,
    std::complex<float> *C,
    std::complex<float> *reshuffle_buffer,
    std::complex<float> *reduce_buffer,
    std::vector<std::vector<int>> &c_current,
    std::vector<int> &c_total_current,
    std::vector<std::vector<int>> &c_expanded,
    std::vector<int> &c_total_expanded,
    std::complex<float> alpha,
    std::complex<float> beta,
    size_t step,
    bool copy_c_back);

template void copy<std::complex<double>>(
    cosma_context<std::complex<double>> *ctx,
    Interval &P,
    std::complex<double> *in,
    std::complex<double> *out,
    std::complex<double> *reshuffle_buffer,
    std::vector<std::vector<int>> &size_before,
    std::vector<int> &total_before,
    int total_after,
    size_t step);

template void reduce<std::complex<double>>(
    cosma_context<std::complex<double>> *ctx,
    Interval &P,
    std::complex<double> *LC,
    std::complex<double> *C,
    std::complex<double> *reshuffle_buffer,
    std::complex<double> *reduce_buffer,
    std::vector<std::vector<int>> &c_current,
    std::vector<int> &c_total_current,
    std::vector<std::vector<int>> &c_expanded,
    std::vector<int> &c_total_expanded,
    std::complex<double> alpha,
    std::complex<double> beta,
    size_t step,
    bool copy_c_back);

} // namespace collectives
} // namespace cosma
