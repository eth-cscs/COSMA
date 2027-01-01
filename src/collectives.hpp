#pragma once
// Private: the communication of a parallel step. CMake chooses one of the
// implementations: collectives_mpi.cpp, gpu/collectives_nccl.cpp or
// gpu/collectives_gpu_aware_mpi.cpp.
#include <cosma/context.hpp>
#include <cosma/interval.hpp>

#include <cstddef>
#include <vector>

namespace cosma {
namespace collectives {

// true if reduce can take the local result from the device buffer of Tiled-MM
bool on_device();

// all-gather within the communication ring, see communicator::copy
template <typename Scalar>
void copy(cosma_context<Scalar> *ctx,
          Interval &P,
          Scalar *in,  // original matrix
          Scalar *out, // expanded matrix
          Scalar *reshuffle_buffer,
          std::vector<std::vector<int>> &size_before,
          std::vector<int> &total_before,
          int total_after,
          size_t step);

// reduce-scatter within the communication ring, see communicator::reduce
template <typename Scalar>
void reduce(cosma_context<Scalar> *ctx,
            Interval &P,
            Scalar *LC, // expanded matrix
            Scalar *C,  // original matrix
            Scalar *reshuffle_buffer,
            Scalar *reduce_buffer,
            std::vector<std::vector<int>> &c_current,
            std::vector<int> &c_total_current,
            std::vector<std::vector<int>> &c_expanded,
            std::vector<int> &c_total_expanded,
            Scalar alpha,
            Scalar beta,
            size_t step,
            // false: the local result is only in the device buffer of
            // Tiled-MM, not in LC. Always true unless on_device()
            bool copy_c_back);

} // namespace collectives
} // namespace cosma
