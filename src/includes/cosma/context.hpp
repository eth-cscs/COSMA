#pragma once
#include <cstddef>
#include <memory>

namespace cosma {

template <typename Scalar>
class cosma_context {
  public:
    // The implementation: the memory pool, the GPU handles and the cached
    // communicator. Defined in the private header context_impl.hpp, so that
    // the layout of this class does not depend on the build options.
    struct impl;

    cosma_context();
    cosma_context(size_t cpu_mem_limit,
                  int streams,
                  int tile_m,
                  int tile_n,
                  int tile_k);
    ~cosma_context();

    cosma_context(const cosma_context &) = delete;
    cosma_context &operator=(const cosma_context &) = delete;

    long long get_cpu_memory_limit() const;

    void turn_on_output();

    // run-time options, initialized from the COSMA_* environment variables
    bool adapt_to_scalapack_strategy = true;

    bool overlap_comm_and_comp = false;

    bool pin_host_buffers = true;

    // for COSMA itself: needs context_impl.hpp
    impl &internal();

  private:
    std::unique_ptr<impl> impl_;
};

template <typename Scalar>
using global_context = cosma_context<Scalar> *;

template <typename Scalar>
using context = std::unique_ptr<cosma_context<Scalar>>;

template <typename Scalar>
context<Scalar> make_context();

template <typename Scalar>
context<Scalar> make_context(size_t cpu_mem_limit,
                             int streams,
                             int tile_m,
                             int tile_n,
                             int tile_k);

// Meyer's singleton, thread-safe in C++11, but not in C++03.
// The thread-safety is guaranteed by the standard in C++11:
//     If control enters the declaration concurrently
//     while the variable is being initialized,
//     the concurrent execution shall wait
//     for completion of the initialization
template <typename Scalar>
global_context<Scalar> get_context_instance();
} // namespace cosma
