#pragma once
#include <cstddef>
#include <unordered_map>

// container of pinned buffers, does nothing in CPU builds
// (pinned_buffers_cpu.cpp)
template <typename T>
struct pinned_buffers {
    std::unordered_map<T*, std::size_t> list;

    void add(T* ptr, std::size_t size);

    void clear();
};
