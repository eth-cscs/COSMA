#include "gpu/device_state.hpp"

#include <complex>

namespace cosma {

template <typename Scalar>
std::shared_ptr<device_state<Scalar>>
make_device_state(int streams, int tile_m, int tile_n, int tile_k) {
    auto state = std::make_shared<device_state<Scalar>>();
    state->mm_handle =
        ::gpu::make_context<Scalar>(streams, tile_m, tile_n, tile_k);
    return state;
}

template std::shared_ptr<device_state<float>>
make_device_state(int, int, int, int);
template std::shared_ptr<device_state<double>>
make_device_state(int, int, int, int);
template std::shared_ptr<device_state<std::complex<float>>>
make_device_state(int, int, int, int);
template std::shared_ptr<device_state<std::complex<double>>>
make_device_state(int, int, int, int);

} // namespace cosma
