// CPU builds: nothing to pin
#include <complex>
#include "pinned_buffers.hpp"

template <typename T>
void pinned_buffers<T>::add(T*, std::size_t) {}

template <typename T>
void pinned_buffers<T>::clear() {}

// template instantiation for pinned_buffers
template struct pinned_buffers<float>;
template struct pinned_buffers<double>;
template struct pinned_buffers<std::complex<float>>;
template struct pinned_buffers<std::complex<double>>;
