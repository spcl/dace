// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Stable sort of one strided row on several threads: equal blocks sorted apart, then merged pairwise. Standard C++
// and OpenMP only; without OpenMP, and inside a parallel region, a row is one block.
#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace dace {
    namespace sort {

        /// Fewest keys worth a thread of their own, so rows under twice this stay serial. Laptop, 4 threads, warm team:
        /// 32768 int32 keys take 0.58 ms on one thread and 0.20 ms on four, and a cold team costs tens of microseconds.
        constexpr long long MIN_KEYS_PER_THREAD = 1 << 14;

        inline int row_threads(long long n) {
#ifdef _OPENMP
            if (n >= 2 * MIN_KEYS_PER_THREAD && !omp_in_parallel())
                return static_cast<int>(std::min<long long>(n / MIN_KEYS_PER_THREAD, omp_get_max_threads()));
#endif
            (void)n;
            return 1;
        }

        /// Elements of the sorted ``a`` among the first ``k`` of the stable merge of ``a`` and ``b``.
        template <typename T, typename Less>
        long long merge_split(long long k, const T *a, long long na, const T *b, long long nb, Less less) {
            long long low = std::max(0LL, k - nb), high = std::min(k, na);
            while (low < high) {
                const long long mid = low + (high - low) / 2;
                if (less(b[k - mid - 1], a[mid]))
                    high = mid;
                else
                    low = mid + 1;
            }
            return low;
        }

        /// ``body(k)`` for ``k`` in ``[0, n)``, shared over ``threads``.
        template <typename Body>
        void for_each_element(long long n, [[maybe_unused]] int threads, Body body) {
#pragma omp parallel for num_threads(threads) if (threads > 1)
            for (long long k = 0; k < n; ++k)
                body(k);
        }

        /// Sort ``data[0:n]`` in ``blocks`` blocks with ``sort_block(first, last)``, which must agree with ``less``.
        /// The result is stable when ``sort_block`` is.
        template <typename T, typename Less, typename SortBlock>
        void sort_blocks(std::unique_ptr<T[]> &data, long long n, Less less, SortBlock sort_block, int blocks) {
            if (blocks <= 1) {
                sort_block(data.get(), data.get() + n);
                return;
            }
            const auto start = [n, blocks](int block) { return n * std::min(block, blocks) / blocks; };
#pragma omp parallel for num_threads(blocks) schedule(static, 1)
            for (int block = 0; block < blocks; ++block)
                sort_block(data.get() + start(block), data.get() + start(block + 1));
            std::unique_ptr<T[]> merged(new T[n]);
            for (int width = 1; width < blocks; width *= 2) {
                // Each thread writes its own block's range of the merged pair it lies in
#pragma omp parallel for num_threads(blocks) schedule(static, 1)
                for (int block = 0; block < blocks; ++block) {
                    const int pair = block - block % (2 * width);
                    const long long first = start(pair), middle = start(pair + width), last = start(pair + 2 * width);
                    const T *a = data.get() + first, *b = data.get() + middle;
                    const long long low = start(block) - first, high = start(block + 1) - first;
                    const long long a_low = merge_split(low, a, middle - first, b, last - middle, less);
                    const long long a_high = merge_split(high, a, middle - first, b, last - middle, less);
                    std::merge(a + a_low, a + a_high, b + (low - a_low), b + (high - a_high),
                               merged.get() + start(block), less);
                }
                data.swap(merged);
            }
        }

        /// Write the keys ``in[0:n:in_stride]`` to ``out[0:n:out_stride]`` in ``less`` order, stably; the two may be
        /// the same buffer.
        template <typename T, typename Less>
        void sort_row(const T *in, long long in_stride, T *out, long long out_stride, long long n, Less less,
                      int threads) {
            std::unique_ptr<T[]> keys(new T[n]);
            for_each_element(n, threads, [&](long long k) { keys[k] = in[k * in_stride]; });
            sort_blocks(keys, n, less, [less](T *first, T *last) { std::stable_sort(first, last, less); }, threads);
            for_each_element(n, threads, [&](long long k) { out[k * out_stride] = keys[k]; });
        }

        /// Write the positions of the keys in stable ``less`` order to ``out``.
        template <typename T, typename Less>
        void argsort_row(const T *in, long long in_stride, std::int64_t *out, long long out_stride, long long n,
                         Less less, int threads) {
            std::unique_ptr<std::int64_t[]> order(new std::int64_t[n]);
            for_each_element(n, threads, [&](long long k) { order[k] = k; });
            const auto before = [=](std::int64_t a, std::int64_t b) {
                return less(in[a * in_stride], in[b * in_stride]);
            };
            sort_blocks(
                order, n, before,
                [before](std::int64_t *first, std::int64_t *last) { std::stable_sort(first, last, before); }, threads);
            for_each_element(n, threads, [&](long long k) { out[k * out_stride] = order[k]; });
        }

    }  // namespace sort
}  // namespace dace
