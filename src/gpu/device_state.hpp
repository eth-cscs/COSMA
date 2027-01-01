#pragma once
#include "device.hpp"

#include <Tiled-MM/device_stream.hpp>
#include <Tiled-MM/device_vector.hpp>
#include <Tiled-MM/tiled_mm.hpp>

#include <memory>

namespace cosma {

// The order of the members matters: the stream is destroyed last.
template <typename Scalar>
struct device_state {
    // stream of the collectives on the device, created on first use
    ::gpu::runtime_api::StreamType stream() {
        if (!stream_)
            stream_ = std::make_unique<::gpu::device_stream>();
        return stream_->stream();
    }

  private:
    std::unique_ptr<::gpu::device_stream> stream_;

  public:
    ::gpu::device_vector<Scalar> send_buffer;
    ::gpu::device_vector<Scalar> receive_buffer;
    std::unique_ptr<::gpu::mm_handle<Scalar>> mm_handle;
};

} // namespace cosma
