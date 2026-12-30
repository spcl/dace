// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
#ifndef __DACE_ALLOC_H
#define __DACE_ALLOC_H

#include <cstddef>
#include <limits>
#include <new>
#include <type_traits>

#include "types.h"

// Device-callable on CUDA (which provides device-side ``operator new[]``),
// host-only on HIP and other runtimes (which do not).
#if defined(__CUDACC__)
#define DACE_ALLOC_ATTR DACE_HDFI
#else
#define DACE_ALLOC_ATTR DACE_HFI
#endif

namespace dace {
    // Aligned heap arrays. The aligned ``operator delete[]`` runs no destructors, so only trivially
    // destructible types are allocated aligned; all others use plain ``new[]`` / ``delete[]``.

    template <typename T, bool Debug = false>
    DACE_ALLOC_ATTR T *aligned_new_array(std::size_t size, std::size_t alignment) {
        T *ptr = nullptr;
#if defined(__cpp_aligned_new)
        // Compiler supports aligned new (C++17 feature)
        if constexpr (std::is_trivially_destructible<T>::value) {
            ptr = new (std::align_val_t(alignment)) T[size];
        } else {
            ptr = new T[size];
        }
#else
        // Plain new and delete[], just to be safe
        ptr = new T[size];
#endif
        if constexpr (Debug && std::is_floating_point<T>::value) {
            const T nan_value = std::numeric_limits<T>::quiet_NaN();
            for (std::size_t i = 0; i < size; ++i) {
                ptr[i] = nan_value;
            }
        }
        return ptr;
    }

    template <typename T>
    DACE_ALLOC_ATTR void aligned_delete_array(T *ptr, std::size_t alignment) {
#if defined(__cpp_aligned_new)
        // Compiler supports aligned new (C++17 feature)
        if constexpr (std::is_trivially_destructible<T>::value) {
            ::operator delete[](ptr, std::align_val_t(alignment));
        } else {
            delete[] ptr;
        }
#else
        // Plain new and delete[], just to be safe
        delete[] ptr;
#endif
    }
}  // namespace dace

#undef DACE_ALLOC_ATTR

#endif  // __DACE_ALLOC_H
