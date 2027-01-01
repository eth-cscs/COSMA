#pragma once
// Private: what the other sources know about the GPU. The types are defined in
// src/gpu/, and CMake chooses the source files which implement the functions,
// so that this header is the same in every build.
#include <memory>

#include <mpi.h>

namespace cosma {

// Tiled-MM handle, stream and device buffers, see gpu/device_state.hpp
template <typename Scalar>
struct device_state;

// NCCL (RCCL) communicator, see gpu/collectives_nccl.cpp
struct device_comm;

// nullptr in CPU builds
template <typename Scalar>
std::shared_ptr<device_state<Scalar>>
make_device_state(int streams, int tile_m, int tile_n, int tile_k);

// Collective. nullptr in builds without NCCL (RCCL)
std::shared_ptr<device_comm> make_device_comm(MPI_Comm comm);

} // namespace cosma
