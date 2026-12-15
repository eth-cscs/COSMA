#include <complex>
#include <stdlib.h>

#include "context_impl.hpp"
#include "profiler.hpp"
#include <cosma/environment_variables.hpp>

#include <iostream>

namespace cosma {
// cosma_context::impl

template <typename Scalar>
cosma_context<Scalar>::impl::impl(long long cpu_mem_limit,
                                  int streams,
                                  int tile_m,
                                  int tile_n,
                                  int tile_k)
    : cpu_memory_limit(cpu_mem_limit) {
    mem_pool.amortization = get_memory_pool_amortization();
    // do not reserve nor resize the memory pool: cpu_memory_limit is only the
    // upper bound when creating a strategy, the problem might need much less
#ifdef COSMA_HAVE_GPU
    gpu_ctx = gpu::make_context<Scalar>(streams, tile_m, tile_n, tile_k);
#endif
}

template <typename Scalar>
cosma_context<Scalar>::impl::~impl() {
    mem_pool.unpin_all();
    int mpi_finalized;
    MPI_Finalized(&mpi_finalized);
    if (!mpi_finalized && finalize_keyval_ != MPI_KEYVAL_INVALID) {
        // Detach this instance so the finalize callback cannot run on
        // freed memory. The callback also frees the keyval.
        MPI_Comm_delete_attr(MPI_COMM_SELF, finalize_keyval_);
    }
#ifdef DEBUG
    if (output) {
        std::cout << "context destroyed" << std::endl;
    }
#endif
}

template <typename Scalar>
int cosma_context<Scalar>::impl::finalize_delete_fn(MPI_Comm,
                                                    int,
                                                    void *attr_val,
                                                    void *) {
    auto *self = static_cast<impl *>(attr_val);
    self->prev_cosma_comm.reset();
    MPI_Comm_free_keyval(&self->finalize_keyval_);
    return MPI_SUCCESS;
}

template <typename Scalar>
void cosma_context<Scalar>::impl::attach_finalize_hook() {
    int initialized, finalized;
    MPI_Initialized(&initialized);
    MPI_Finalized(&finalized);
    if (!initialized || finalized)
        return; // no MPI: no cached communicator to free
    MPI_Comm_create_keyval(
        MPI_COMM_NULL_COPY_FN, &finalize_delete_fn, &finalize_keyval_, nullptr);
    MPI_Comm_set_attr(MPI_COMM_SELF, finalize_keyval_, this);
}

template <typename Scalar>
void cosma_context<Scalar>::impl::register_state(MPI_Comm comm,
                                                 const Strategy &strategy) {
    if (comm == MPI_COMM_NULL)
        return;

    // The constructor may run before MPI_Init; attach at first use.
    if (finalize_keyval_ == MPI_KEYVAL_INVALID) {
        attach_finalize_hook();
    }

    int same_comm = 0;

    if (!prev_cosma_comm || prev_cosma_comm->full_comm() == MPI_COMM_NULL) {
        prev_strategy = strategy;

        PE(preprocessing_communicators);
        prev_cosma_comm = std::make_unique<cosma::communicator>(strategy, comm);
        PL();
    } else {
        MPI_Comm prev_comm = prev_cosma_comm->full_comm();
        int comm_compare;
        MPI_Comm_compare(prev_comm, comm, &comm_compare);
        same_comm = comm_compare == MPI_CONGRUENT || comm_compare == MPI_IDENT;

        bool same_strategy = strategy == prev_strategy;

        // if same_comm and same strategy -> reuse the communicators
        if (!same_comm || !same_strategy) {
            prev_strategy = strategy;

            PE(preprocessing_communicators);
            prev_cosma_comm =
                std::make_unique<cosma::communicator>(strategy, comm);
            PL();

            mem_pool.unpin_all();
            mem_pool.already_pinned = false;
            mem_pool.resized = false;
        }
    }

#ifdef COSMA_HAVE_GPU
    if (!prev_cosma_comm->is_idle() && !mem_pool.resized && same_comm &&
        strategy == prev_strategy) {
        mem_pool.already_pinned = true;
    }
#endif
}

// cosma_context

template <typename Scalar>
cosma_context<Scalar>::cosma_context()
    : cosma_context(get_cpu_max_memory<Scalar>(),
                    gpu_streams(),
                    gpu_max_tile_m(),
                    gpu_max_tile_n(),
                    gpu_max_tile_k()) {}

template <typename Scalar>
cosma_context<Scalar>::cosma_context(size_t cpu_mem_limit,
                                     int streams,
                                     int tile_m,
                                     int tile_n,
                                     int tile_k)
    : adapt_to_scalapack_strategy(get_adapt_strategy())
    , overlap_comm_and_comp(get_overlap_comm_and_comp())
    , pin_host_buffers(get_memory_pinning())
    , impl_(
          new impl((long long)cpu_mem_limit, streams, tile_m, tile_n, tile_k)) {
}

template <typename Scalar>
cosma_context<Scalar>::~cosma_context() = default;

template <typename Scalar>
typename cosma_context<Scalar>::impl &cosma_context<Scalar>::internal() {
    return *impl_;
}

template <typename Scalar>
long long cosma_context<Scalar>::get_cpu_memory_limit() const {
    return impl_->cpu_memory_limit;
}

template <typename Scalar>
void cosma_context<Scalar>::turn_on_output() {
    impl_->output = true;
    impl_->mem_pool.turn_on_output();
}

template <typename Scalar>
context<Scalar> make_context() {
    return std::make_unique<cosma_context<Scalar>>();
}

template <typename Scalar>
context<Scalar> make_context(size_t cpu_mem_limit,
                             int streams,
                             int tile_m,
                             int tile_n,
                             int tile_k) {
    return std::make_unique<cosma_context<Scalar>>(
        cpu_mem_limit, streams, tile_m, tile_n, tile_k);
}

// Meyer's singleton, thread-safe in C++11, but not in C++03.
// The thread-safety is guaranteed by the standard in C++11:
//     If control enters the declaration concurrently
//     while the variable is being initialized,
//     the concurrent execution shall wait
//     for completion of the initialization
template <typename Scalar>
global_context<Scalar> get_context_instance() {
    static context<Scalar> ctxt = make_context<Scalar>();
    return ctxt.get();
}

using zfloat = std::complex<float>;
using zdouble = std::complex<double>;

// template instantiation for cosma_context
template class cosma_context<float>;
template class cosma_context<double>;
template class cosma_context<zfloat>;
template class cosma_context<zdouble>;

// template instantiation for make_context
template context<float> make_context();
template context<double> make_context();
template context<zfloat> make_context();
template context<zdouble> make_context();

template context<float> make_context(size_t cpu_mem_limit,
                                     int streams,
                                     int tile_m,
                                     int tile_n,
                                     int tile_k);
template context<double> make_context(size_t cpu_mem_limit,
                                      int streams,
                                      int tile_m,
                                      int tile_n,
                                      int tile_k);
template context<zfloat> make_context(size_t cpu_mem_limit,
                                      int streams,
                                      int tile_m,
                                      int tile_n,
                                      int tile_k);
template context<zdouble> make_context(size_t cpu_mem_limit,
                                       int streams,
                                       int tile_m,
                                       int tile_n,
                                       int tile_k);

// template instantiation for get_context_instance
template global_context<float> get_context_instance();
template global_context<double> get_context_instance();
template global_context<zfloat> get_context_instance();
template global_context<zdouble> get_context_instance();
} // namespace cosma
