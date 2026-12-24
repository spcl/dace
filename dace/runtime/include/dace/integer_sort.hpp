// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Integer keys: ska_sort (third party, Boost license) per block, merged by dace/sort.hpp.
#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <utility>

#include "../../../external/ska_sort/ska_sort.hpp"
#include "sort.hpp"

namespace dace {
    namespace integer_sort {

        /// Write the keys ``in[0:n:in_stride]`` ascending to ``out[0:n:out_stride]``; the two may be the same buffer.
        template <typename T>
        void sort_row(const T *in, long long in_stride, T *out, long long out_stride, long long n, int threads) {
            std::unique_ptr<T[]> keys(new T[n]);
            ::dace::sort::for_each_element(n, threads, [&](long long k) { keys[k] = in[k * in_stride]; });
            ::dace::sort::sort_blocks(
                keys, n, [](T a, T b) { return a < b; }, [](T *first, T *last) { ::ska_sort(first, last); }, threads);
            ::dace::sort::for_each_element(n, threads, [&](long long k) { out[k * out_stride] = keys[k]; });
        }

        /// A key and where it stood. Trivial, so a row of them costs no serial initialization.
        template <typename T>
        struct Placed {
            T key;
            std::int64_t position;
        };

        /// Write the stable ascending positions of the keys to ``out``. ska_sort is not stable: sorting by (key,
        /// position), which no two share, gives the stable order.
        template <typename T>
        void argsort_row(const T *in, long long in_stride, std::int64_t *out, long long out_stride, long long n,
                         int threads) {
            using Item = Placed<T>;
            const auto by = [](const Item &item) { return std::make_pair(item.key, item.position); };
            std::unique_ptr<Item[]> items(new Item[n]);
            ::dace::sort::for_each_element(n, threads, [&](long long k) { items[k] = {in[k * in_stride], k}; });
            ::dace::sort::sort_blocks(
                items, n, [by](const Item &a, const Item &b) { return by(a) < by(b); },
                [by](Item *first, Item *last) { ::ska_sort(first, last, by); }, threads);
            ::dace::sort::for_each_element(n, threads, [&](long long k) { out[k * out_stride] = items[k].position; });
        }

    }  // namespace integer_sort
}  // namespace dace
