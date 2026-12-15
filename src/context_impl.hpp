#pragma once
// Private: the implementation of cosma_context, for COSMA's own sources.
#include <cosma/config.hpp>
#include <cosma/context.hpp>
#include <cosma/strategy.hpp>

#include "communicator.hpp"
#include "memory_pool.hpp"

#include <memory>

#include <mpi.h>

#ifdef COSMA_HAVE_GPU
#include <Tiled-MM/device_stream.hpp>
#include <Tiled-MM/tiled_mm.hpp>
#endif

namespace cosma {

template <typename Scalar>
struct cosma_context<Scalar>::impl {
    impl(long long cpu_mem_limit,
         int streams,
         int tile_m,
         int tile_n,
         int tile_k);
    ~impl();

    // Caches the communicator for (comm, strategy), reused by the next
    // multiplication with the same communicator and strategy.
    void register_state(MPI_Comm comm, const Strategy &strategy);

    communicator *cosma_comm() { return prev_cosma_comm.get(); }

#if defined(COSMA_WITH_GPU_AWARE_MPI) || defined(COSMA_WITH_NCCL)
    gpu::device_stream gpu_stream;
#endif
    memory_pool<Scalar> mem_pool;
#ifdef COSMA_HAVE_GPU
    std::unique_ptr<gpu::mm_handle<Scalar>> gpu_ctx;
#endif
    long long cpu_memory_limit;
    bool output = false;

  private:
    Strategy prev_strategy;
    std::unique_ptr<communicator> prev_cosma_comm;

    // Runs during MPI_Finalize, the last point where the cached
    // communicator can still be freed.
    static int finalize_delete_fn(MPI_Comm, int, void *attr_val, void *);
    void attach_finalize_hook();
    int finalize_keyval_ = MPI_KEYVAL_INVALID;
};
} // namespace cosma
