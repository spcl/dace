// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
#ifndef __DACE_ALLOC_H
#define __DACE_ALLOC_H

#include <cstddef>
#include <new>
#include <type_traits>

#include "types.h"

// Device-callable on CUDA and HIP, both of which provide device-side ``operator new[]`` (HIP only the
// unaligned one, so HIP device code takes the plain branch below); host-only on other runtimes.
#if defined(__CUDACC__) || defined(__HIPCC__)
    #define DACE_ALLOC_ATTR DACE_HDFI
#else
    #define DACE_ALLOC_ATTR DACE_HFI
#endif

#if defined(DACE_MIMALLOC)
extern "C" void *mi_malloc_aligned(std::size_t size, std::size_t alignment);
extern "C" void mi_free(void *ptr);
#endif

namespace dace
{
    // Aligned heap arrays. The aligned ``operator delete[]`` runs no destructors, so only trivially
    // destructible types are allocated aligned; all others use plain ``new[]`` / ``delete[]``.

    template <typename T>
    DACE_ALLOC_ATTR T *aligned_new_array(std::size_t size, std::size_t alignment)
    {
#if defined(__cpp_aligned_new) && !defined(__HIP_DEVICE_COMPILE__)
        // Compiler supports aligned new (C++17 feature)
        if constexpr (std::is_trivially_destructible<T>::value) {
    #if defined(DACE_MIMALLOC) && !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
            return static_cast<T *>(mi_malloc_aligned(size * sizeof(T), alignment ? alignment : alignof(T)));
    #else
            return new (std::align_val_t(alignment)) T[size];
    #endif
        } else {
            return new T[size];
        }
#else
        // Plain new and delete[], just to be safe
        return new T[size];
#endif
    }

    template <typename T>
    DACE_ALLOC_ATTR void aligned_delete_array(T *ptr, std::size_t alignment)
    {
#if defined(__cpp_aligned_new) && !defined(__HIP_DEVICE_COMPILE__)
        // Compiler supports aligned new (C++17 feature)
        if constexpr (std::is_trivially_destructible<T>::value) {
    #if defined(DACE_MIMALLOC) && !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
            mi_free(ptr);
    #else
            ::operator delete[](ptr, std::align_val_t(alignment));
    #endif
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
