// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Tiled transpose and in-place symmetrize: a square tile staged through shared memory makes both accesses
// run along rows. The tile is ``[TILE][TILE + 1]``; the padding column avoids a shared-memory bank conflict.

#pragma once

#include "cudacommon.cuh"  // the backend runtime header, plus the gpu* aliases used below

namespace dace {
    namespace cuda_transpose {

        //: One tile edge. 32 makes a tile row exactly one warp, so a tile's global read and its global
        //: write are each a single coalesced burst.
        constexpr int TILE = 32;
        //: Tile rows a block covers per step; each thread walks ``TILE / BLOCK_ROWS`` elements. 8 keeps the
        //: block at 256 threads, which is enough to hide the latency without starving occupancy.
        constexpr int BLOCK_ROWS = 8;

        inline int tiles_along(int extent) { return (extent + TILE - 1) / TILE; }

        /// ``out[c, r] = in[r, c]`` for an ``rows x cols`` input. Row-major, leading dimensions given.
        template <typename T>
        __global__ void transpose_kernel(const T *__restrict__ in, T *__restrict__ out, int rows, int cols, int ld_in,
                                         int ld_out) {
            __shared__ T tile[TILE][TILE + 1];

            int c = blockIdx.x * TILE + threadIdx.x;
            int r = blockIdx.y * TILE + threadIdx.y;
            for (int k = 0; k < TILE; k += BLOCK_ROWS) {
                if (c < cols && (r + k) < rows) {
                    tile[threadIdx.y + k][threadIdx.x] = in[(long long)(r + k) * ld_in + c];
                }
            }
            __syncthreads();

            // Swap the roles of the block indices so the WRITE also runs along a row.
            c = blockIdx.y * TILE + threadIdx.x;
            r = blockIdx.x * TILE + threadIdx.y;
            for (int k = 0; k < TILE; k += BLOCK_ROWS) {
                if (c < rows && (r + k) < cols) {
                    out[(long long)(r + k) * ld_out + c] = tile[threadIdx.x][threadIdx.y + k];
                }
            }
        }

        /// Mirror a window of a ``rows x cols`` matrix across the diagonal, in place.
        ///
        /// The window is the nest ``for a in [row_lo, row_hi): for b in [a + col_offset, col_hi)``. ``source_upper``:
        /// read
        /// ``x[a, b]`` and write ``x[b, a]``; otherwise read ``x[b, a]`` and write ``x[a, b]``. So the source element
        /// is
        /// ``x[i, j]`` and the destination ``x[j, i]`` in both cases, with ``(a, b) = (i, j)`` or ``(j, i)``. Tiles
        /// that hold no source element exit immediately.
        ///
        /// Every destination address is written by exactly one thread of one block, and ``col_offset >= 1`` keeps the
        /// source elements and the destinations apart, so the in-place update needs no ordering between blocks.
        template <typename T>
        __global__ void symmetrize_kernel(T *__restrict__ x, int rows, int cols, int ld, int row_lo, int row_hi,
                                          int col_hi, int col_offset, int source_upper) {
            __shared__ T tile[TILE][TILE + 1];

            const int r0 = blockIdx.y * TILE;
            const int c0 = blockIdx.x * TILE;
            // The tile holds a source element only if some (i, j) in it has b >= a + col_offset.
            if (source_upper ? (c0 + TILE - 1 < r0 + col_offset) : (r0 + TILE - 1 < c0 + col_offset))
                return;

            for (int k = 0; k < TILE; k += BLOCK_ROWS) {
                const int r = r0 + threadIdx.y + k;
                const int c = c0 + threadIdx.x;
                if (r < rows && c < cols) {
                    tile[threadIdx.y + k][threadIdx.x] = x[(long long)r * ld + c];
                }
            }
            __syncthreads();

            for (int k = 0; k < TILE; k += BLOCK_ROWS) {
                // ``tile[tx][ty + k]`` holds the source element (i, j) below; the write goes to (j, i), whose
                // column index runs with threadIdx.x and is therefore coalesced.
                const int i = r0 + threadIdx.x;
                const int j = c0 + threadIdx.y + k;
                if (i >= rows || j >= cols || j >= rows || i >= cols)
                    continue;
                const int a = source_upper ? i : j;
                const int b = source_upper ? j : i;
                if (a < row_lo || a >= row_hi || b < a + col_offset || b >= col_hi)
                    continue;
                x[(long long)j * ld + i] = tile[threadIdx.x][threadIdx.y + k];
            }
        }

        template <typename T>
        gpuError_t transpose(const T *in, T *out, int rows, int cols, int ld_in, int ld_out, gpuStream_t stream) {
            if (rows <= 0 || cols <= 0)
                return gpuSuccess;
            const dim3 grid(tiles_along(cols), tiles_along(rows), 1);
            const dim3 block(TILE, BLOCK_ROWS, 1);
            transpose_kernel<T><<<grid, block, 0, stream>>>(in, out, rows, cols, ld_in, ld_out);
            return gpuPeekAtLastError();
        }

        template <typename T>
        gpuError_t symmetrize(T *x, int rows, int cols, int ld, int row_lo, int row_hi, int col_hi, int col_offset,
                              bool source_upper, gpuStream_t stream) {
            if (rows <= 0 || cols <= 0)
                return gpuSuccess;
            const dim3 grid(tiles_along(cols), tiles_along(rows), 1);
            const dim3 block(TILE, BLOCK_ROWS, 1);
            symmetrize_kernel<T><<<grid, block, 0, stream>>>(x, rows, cols, ld, row_lo, row_hi, col_hi, col_offset,
                                                             source_upper ? 1 : 0);
            return gpuPeekAtLastError();
        }

    }  // namespace cuda_transpose
}  // namespace dace
