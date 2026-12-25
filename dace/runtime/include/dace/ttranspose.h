// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstddef>
#include <cstdint>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace dace {

    // Out-of-place tensor transpose ``out[perm(i)] = alpha * in[i] + beta * out[perm(i)]``.
    //
    // ``in_strides`` and ``out_strides`` are in elements; ``out_strides[a]`` is the output stride of INPUT axis ``a``.
    // Unit axes go, and neighbouring axes the permutation keeps together become one. When one axis is the innermost of
    // both sides the call is a strided copy along it. Otherwise the axis contiguous in the input and the one contiguous
    // in the output are tiled together (HPTT's scheme, Springer et al., arXiv:1704.04374): a 64x64 macro tile of 8x8
    // micro tiles, so loads and stores both stream through cache lines. Every other axis is walked outside the tiles.
    // A call that moves at least TTRANSPOSE_PARALLEL_ELEMENTS elements outside a parallel region shares its tiles over
    // the OpenMP team; a smaller one, or one inside a parallel region, runs on the calling thread and opens no region.

    constexpr std::size_t TTRANSPOSE_MAX_RANK = 32;
    constexpr int64_t TTRANSPOSE_MICRO = 8;
    constexpr int64_t TTRANSPOSE_MACRO = 64;
    // Below this a team's fork and join cost more than the copy saves.
    constexpr int64_t TTRANSPOSE_PARALLEL_ELEMENTS = int64_t(1) << 18;

    // The merged axes: extents and strides, the read axis (contiguous in the input), the write axis (contiguous in the
    // output), the other axes (``outer``, last fastest) and the work items the call splits into.
    struct TtransposeLayout {
        int rank = 0, read = 0, write = 0, n_outer = 0;
        int64_t extent[TTRANSPOSE_MAX_RANK] = {0}, in[TTRANSPOSE_MAX_RANK] = {0}, out[TTRANSPOSE_MAX_RANK] = {0};
        int outer[TTRANSPOSE_MAX_RANK] = {0};
        int64_t elements = 1, read_tiles = 1, write_tiles = 1, items = 0;
    };

    inline TtransposeLayout ttranspose_layout(int ndim, const int64_t *shape, const int64_t *in_strides,
                                              const int64_t *out_strides) {
        TtransposeLayout l;
        for (int a = 0; a < ndim; ++a) {
            if (shape[a] <= 0)
                return l;  // nothing to move: no items
            l.elements *= shape[a];
            if (shape[a] == 1)
                continue;
            const int last = l.rank - 1;
            if (l.rank > 0 && l.in[last] == in_strides[a] * shape[a] && l.out[last] == out_strides[a] * shape[a]) {
                l.extent[last] *= shape[a];
                l.in[last] = in_strides[a];
                l.out[last] = out_strides[a];
            } else {
                l.extent[l.rank] = shape[a];
                l.in[l.rank] = in_strides[a];
                l.out[l.rank] = out_strides[a];
                ++l.rank;
            }
        }
        for (int a = 1; a < l.rank; ++a) {
            if (l.in[a] < l.in[l.read])
                l.read = a;
            if (l.out[a] < l.out[l.write])
                l.write = a;
        }
        for (int a = 0; a < l.rank; ++a) {
            if (a != l.read && a != l.write)
                l.outer[l.n_outer++] = a;
        }
        int64_t outer_count = 1;
        for (int k = 0; k < l.n_outer; ++k)
            outer_count *= l.extent[l.outer[k]];
        if (l.rank == 0) {
            l.items = 1;
        } else if (l.read == l.write) {
            // A strided copy: chunks of one macro tile's worth of elements along the shared axis
            l.read_tiles =
                (l.extent[l.read] + TTRANSPOSE_MACRO * TTRANSPOSE_MACRO - 1) / (TTRANSPOSE_MACRO * TTRANSPOSE_MACRO);
            l.items = outer_count * l.read_tiles;
        } else {
            l.read_tiles = (l.extent[l.read] + TTRANSPOSE_MACRO - 1) / TTRANSPOSE_MACRO;
            l.write_tiles = (l.extent[l.write] + TTRANSPOSE_MACRO - 1) / TTRANSPOSE_MACRO;
            l.items = outer_count * l.read_tiles * l.write_tiles;
        }
        return l;
    }

    // ``count`` elements of tile row ``r`` along the write axis: an 8-wide (micro) or shorter (edge) row.
    template <typename T, bool OVERWRITE>
    inline void ttranspose_row(const T *__restrict__ src, T *__restrict__ dst, int64_t count, int64_t wi, int64_t wo,
                               T alpha, T beta) {
        for (int64_t w = 0; w < count; ++w) {
            if (OVERWRITE) {
                dst[w * wo] = static_cast<T>(alpha * src[w * wi]);
            } else {
                dst[w * wo] = static_cast<T>(alpha * src[w * wi] + beta * dst[w * wo]);
            }
        }
    }

    // One work item: a macro tile (or a copy chunk) at outer position ``outer_index``.
    template <typename T, bool OVERWRITE>
    inline void ttranspose_item(const TtransposeLayout &l, int64_t item, const T *__restrict__ in, T *__restrict__ out,
                                T alpha, T beta) {
        if (l.rank == 0) {
            *out = static_cast<T>(OVERWRITE ? alpha * *in : alpha * *in + beta * *out);
            return;
        }
        const int64_t tiles = l.read == l.write ? l.read_tiles : l.read_tiles * l.write_tiles;
        int64_t tile = item % tiles, outer_index = item / tiles;
        const T *src = in;
        T *dst = out;
        for (int k = l.n_outer - 1; k >= 0; --k) {
            const int a = l.outer[k];
            const int64_t i = outer_index % l.extent[a];
            outer_index /= l.extent[a];
            src += i * l.in[a];
            dst += i * l.out[a];
        }
        if (l.read == l.write) {
            const int64_t chunk = TTRANSPOSE_MACRO * TTRANSPOSE_MACRO, start = tile * chunk;
            const int64_t count = start + chunk < l.extent[l.read] ? chunk : l.extent[l.read] - start;
            ttranspose_row<T, OVERWRITE>(src + start * l.in[l.read], dst + start * l.out[l.read], count, l.in[l.read],
                                         l.out[l.read], alpha, beta);
            return;
        }
        const int64_t ri = l.in[l.read], ro = l.out[l.read], wi = l.in[l.write], wo = l.out[l.write];
        const int64_t r0 = (tile / l.write_tiles) * TTRANSPOSE_MACRO, w0 = (tile % l.write_tiles) * TTRANSPOSE_MACRO;
        const int64_t r1 = r0 + TTRANSPOSE_MACRO < l.extent[l.read] ? r0 + TTRANSPOSE_MACRO : l.extent[l.read];
        const int64_t w1 = w0 + TTRANSPOSE_MACRO < l.extent[l.write] ? w0 + TTRANSPOSE_MACRO : l.extent[l.write];
        for (int64_t wm = w0; wm < w1; wm += TTRANSPOSE_MICRO) {
            const int64_t width = wm + TTRANSPOSE_MICRO < w1 ? TTRANSPOSE_MICRO : w1 - wm;
            for (int64_t rm = r0; rm < r1; rm += TTRANSPOSE_MICRO) {
                const int64_t height = rm + TTRANSPOSE_MICRO < r1 ? TTRANSPOSE_MICRO : r1 - rm;
                const T *s = src + rm * ri + wm * wi;
                T *d = dst + rm * ro + wm * wo;
                if (width == TTRANSPOSE_MICRO && height == TTRANSPOSE_MICRO) {
                    // A full micro tile: constant trip counts the compiler unrolls and vectorizes
                    for (int64_t r = 0; r < TTRANSPOSE_MICRO; ++r) {
                        ttranspose_row<T, OVERWRITE>(s + r * ri, d + r * ro, TTRANSPOSE_MICRO, wi, wo, alpha, beta);
                    }
                } else {
                    for (int64_t r = 0; r < height; ++r) {
                        ttranspose_row<T, OVERWRITE>(s + r * ri, d + r * ro, width, wi, wo, alpha, beta);
                    }
                }
            }
        }
    }

    template <typename T, bool OVERWRITE>
    inline void ttranspose_run(const TtransposeLayout &l, const T *in, T *out, T alpha, T beta) {
#ifdef _OPENMP
        if (l.elements >= TTRANSPOSE_PARALLEL_ELEMENTS && l.items > 1 && !omp_in_parallel()) {
#pragma omp parallel for schedule(static)
            for (int64_t item = 0; item < l.items; ++item)
                ttranspose_item<T, OVERWRITE>(l, item, in, out, alpha, beta);
            return;
        }
#endif
        for (int64_t item = 0; item < l.items; ++item)
            ttranspose_item<T, OVERWRITE>(l, item, in, out, alpha, beta);
    }

    template <typename T>
    inline void ttranspose(const T *in, T *out, int ndim, const int64_t *shape, const int64_t *in_strides,
                           const int64_t *out_strides, T alpha, T beta) {
        const TtransposeLayout l = ttranspose_layout(ndim, shape, in_strides, out_strides);
        if (beta == T(0)) {
            ttranspose_run<T, true>(l, in, out, alpha, beta);
        } else {
            ttranspose_run<T, false>(l, in, out, alpha, beta);
        }
    }

}  // namespace dace
