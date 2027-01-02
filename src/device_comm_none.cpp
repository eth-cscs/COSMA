// builds without NCCL (RCCL): no device communicators
#include "device.hpp"

namespace cosma {
std::shared_ptr<device_comm> make_device_comm(MPI_Comm) { return nullptr; }
} // namespace cosma
