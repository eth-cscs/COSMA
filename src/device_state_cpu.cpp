// CPU builds: no device state
#include "device.hpp"

#include <complex>

namespace cosma {

template <typename Scalar>
std::shared_ptr<device_state<Scalar>> make_device_state(int, int, int, int) {
    return nullptr;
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
