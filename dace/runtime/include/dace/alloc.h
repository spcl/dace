// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef __DACE_ALLOC_H
#define __DACE_ALLOC_H

#include <cstddef>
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

    template <typename T>
    DACE_ALLOC_ATTR T *aligned_new_array(std::size_t size, std::size_t alignment) {
#if defined(__cpp_aligned_new)
        // Compiler supports aligned new (C++17 feature)
        if constexpr (std::is_same<T, complex64>::value || std::is_same<T, complex128>::value) {
            // new T[size] would zero every element through the default constructor. The raw allocation implicitly
            // creates the objects, and aligned_delete_array frees it.
            return static_cast<T *>(::operator new[](size * sizeof(T), std::align_val_t(alignment)));
        } else if constexpr (std::is_trivially_destructible<T>::value) {
            return new (std::align_val_t(alignment)) T[size];
        } else {
            return new T[size];
        }
#else
        // Plain new and delete[], just to be safe
        return new T[size];
#endif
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
