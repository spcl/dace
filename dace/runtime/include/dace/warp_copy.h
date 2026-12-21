// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
#ifndef __DACE_WARP_COPY_H
#define __DACE_WARP_COPY_H

#include <cstddef>

#include "copy.h"
#include "types.h"

// Warp *schedules* for low-precision global <-> shared transfers, not a new copy primitive.
//
// The element copy is dace::CopyNDDynamic from copy.h. These functions only add the warp
// assignment around it:
//
//   warp_line        one contiguous line split across one warp's lanes
//   gather_lines     scattered source lines picked by an index list, one warp per line,
//                    packed into consecutive destination lines; CopyND has no index list,
//                    so this is the one new operation
//   gather_lines_3d  the outer-slice loop around gather_lines
//
// The same functions serve global->shared and shared->global; the caller swaps the pointers.
// VEC is the 16 B vector width: 8 for half/bfloat16, 16 for float8, 4 for float32, 2 for
// float64. A pass picks the schedule from CopyPlan.

namespace dace {
    namespace warp_copy {

        constexpr int WARP_SIZE = 32;

        // One contiguous line split across a warp's lanes in VEC-element chunks; a full chunk is one
        // CopyNDDynamic vector, a tail chunk is copied element by element.
        template <typename T, int VEC>
        DACE_HDFI void warp_line(T *dst, const T *src, int length, int lane) {
            for (int base = lane * VEC; base < length; base += WARP_SIZE * VEC) {
                if (base + VEC <= length) {
                    CopyNDDynamic<T, VEC, false, 1>::Dynamic::Copy(src + base, dst + base, 1, 1, 1);
                } else {
                    for (int i = base; i < length; ++i)
                        dst[i] = src[i];
                }
            }
        }

        // Scattered lines: destination line i is source line index[i], each `length` elements long.
        // Warp `warp` of `warps` takes lines warp, warp + warps, ...; lane l copies chunk l.
        template <typename T, int VEC>
        DACE_HDFI void gather_lines(T *dst, const T *src, const int *index, int lines, int length, int dst_stride,
                                    int src_stride, int lane, int warp, int warps) {
            for (int i = warp; i < lines; i += warps) {
                warp_line<T, VEC>(dst + static_cast<size_t>(i) * dst_stride,
                                  src + static_cast<size_t>(index[i]) * src_stride, length, lane);
            }
        }

        // The same gather over `outer` slices of a 3D array: gather_lines is the 2D template
        // the pass calls in the outer loop.
        template <typename T, int VEC>
        DACE_HDFI void gather_lines_3d(T *dst, const T *src, const int *index, int lines, int length, int outer,
                                       int dst_outer_stride, int src_outer_stride, int dst_stride, int src_stride,
                                       int lane, int warp, int warps) {
            for (int o = 0; o < outer; ++o) {
                gather_lines<T, VEC>(dst + static_cast<size_t>(o) * dst_outer_stride,
                                     src + static_cast<size_t>(o) * src_outer_stride, index, lines, length, dst_stride,
                                     src_stride, lane, warp, warps);
            }
        }

        // Compile-time copy-implementation selection. The lowering instantiates exactly one
        // specialization; there is no runtime switch over the copy kind.
        enum class CopyKind { Line, Gather, Gather3D };

        template <CopyKind KIND, typename T, int VEC>
        struct CopyImplementation;

        template <typename T, int VEC>
        struct CopyImplementation<CopyKind::Line, T, VEC> {
            static DACE_HDFI void run(T *dst, const T *src, int length, int lane) {
                warp_line<T, VEC>(dst, src, length, lane);
            }
        };

        template <typename T, int VEC>
        struct CopyImplementation<CopyKind::Gather, T, VEC> {
            static DACE_HDFI void run(T *dst, const T *src, const int *index, int lines, int length, int dst_stride,
                                      int src_stride, int lane, int warp, int warps) {
                gather_lines<T, VEC>(dst, src, index, lines, length, dst_stride, src_stride, lane, warp, warps);
            }
        };

        template <typename T, int VEC>
        struct CopyImplementation<CopyKind::Gather3D, T, VEC> {
            static DACE_HDFI void run(T *dst, const T *src, const int *index, int lines, int length, int outer,
                                      int dst_outer_stride, int src_outer_stride, int dst_stride, int src_stride,
                                      int lane, int warp, int warps) {
                gather_lines_3d<T, VEC>(dst, src, index, lines, length, outer, dst_outer_stride, src_outer_stride,
                                        dst_stride, src_stride, lane, warp, warps);
            }
        };

    }  // namespace warp_copy
}  // namespace dace

#endif  // __DACE_WARP_COPY_H
