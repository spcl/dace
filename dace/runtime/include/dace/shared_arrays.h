// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
#ifndef __DACE_SHARED_ARRAYS_H
#define __DACE_SHARED_ARRAYS_H

#include <algorithm>
#include <cstddef>
#include <mutex>
#include <vector>

#include "alloc.h"

namespace dace {

    /**
     * The arrays of a program that callbacks receive, and that currently exist.
     *
     * The program allocates and frees the arrays. If Python created a view of an array, the program instead gives up
     * its reference with a call into Python. The memory is freed when no view exists either (see
     * dace.dtypes.ArrayHandle).
     */
    class SharedArrays {
        struct Allocation {
            char *begin;
            std::size_t bytes;
            std::size_t alignment;  ///< Zero for memory from ``new`` without an alignment
            bool has_view;
        };

        std::mutex mutex;
        std::vector<Allocation> allocations;
        void (*release_function)(void *begin) = nullptr;

    public:
        /// Records a new array
        template <typename T>
        T *add(T *begin, std::size_t size, std::size_t alignment) {
#if !defined(__cpp_aligned_new)
            alignment = 0;
#endif
            std::lock_guard<std::mutex> lock(mutex);
            allocations.push_back({reinterpret_cast<char *>(begin), size * sizeof(T), alignment, false});
            return begin;
        }

        /// The program does not use an array anymore
        template <typename T>
        void release(T *begin) {
            Allocation allocation{};
            {
                std::lock_guard<std::mutex> lock(mutex);
                auto found = std::find_if(allocations.begin(), allocations.end(), [&](const Allocation &each) {
                    return each.begin == reinterpret_cast<char *>(begin);
                });
                allocation = *found;
                *found = allocations.back();
                allocations.pop_back();
            }
            if (allocation.has_view)
                release_function(begin);  // Without the lock, as Python may be waiting for it in another thread
            else
                free(begin, allocation.alignment);
        }

        /// Frees the memory of an array, whose elements have no destructor
        static void free(void *begin, std::size_t alignment) {
            if (alignment)
                aligned_delete_array(static_cast<char *>(begin), alignment);
            else
                delete[] static_cast<char *>(begin);
        }

        /// Finds the array that contains an address, of which Python creates a view. Returns false if there is none
        bool share(void *address, void (*release)(void *), void **begin, std::size_t *alignment) {
            std::lock_guard<std::mutex> lock(mutex);
            for (auto &each : allocations) {
                const char *first = static_cast<char *>(address);
                if (first < each.begin || first >= each.begin + std::max<std::size_t>(each.bytes, 1))
                    continue;
                each.has_view = true;
                release_function = release;
                *begin = each.begin;
                *alignment = each.alignment;
                return true;
            }
            return false;
        }
    };

}  // namespace dace

#endif  // __DACE_SHARED_ARRAYS_H
