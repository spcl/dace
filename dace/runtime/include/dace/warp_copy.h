// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
#ifndef __DACE_WARP_COPY_H
#define __DACE_WARP_COPY_H

#include <cstddef>

#include "copy.h"
#include "types.h"

// Warp *schedules* for low-precision global <-> shared transfers, not a new copy primitive.
//
// The element copy is dace::CopyNDDynamic from copy.h: compile-time rank, runtime extent,
// VECLEN element vector, strides, and memcpy at the innermost level. These functions only
// add the warp assignment around it:
//
//   warp_line   one line split across lanes, one VEC chunk per lane, loop for long lines
//   warp_column one column split across lanes, same schedule
//   gather_columns   the new operation: an unstructured list of rows, one warp per
//                    destination column; lane l copies chunk l. There is no CopyND
//                    equivalent because CopyND has no index list.
//   gather_columns_3d  the outer-slice loop around gather_columns.
//
// The same functions serve global->shared and shared->global; the caller swaps the pointers.
// VEC is the 16 B vector width: 8 for half/bfloat16, 16 for float8, 4 for float32, 2 for
// float64. A pass picks the schedule, the warp assignment and the outer loop from CopyPlan.

namespace dace {
namespace warp_copy {

constexpr int WARP_SIZE = 32;

// One contiguous line, split across a warp's lanes in VEC-element chunks. Each chunk is
// one dace::CopyNDDynamic copy; the warp schedule is the only thing added here.
template <typename T, int VEC>
DACE_HDFI void warp_line(T* dst, const T* src, int length, int lane, int warps = 1) {
  const int step = warps * WARP_SIZE * VEC;
  for (int base = lane * VEC; base < length; base += step) {
    const int chunk = base + VEC < length ? VEC : length - base;
    if (chunk == VEC) {
      // CopyNDDynamic's dynamic extent counts VEC-element vectors, so one full chunk is one vector.
      CopyNDDynamic<T, VEC, false, 1>::Dynamic::Copy(src + base, dst + base, 1, 1, 1);
    } else {
      for (int i = 0; i < chunk; ++i) dst[base + i] = src[base + i];
    }
  }
}

// One column, split across the warp's lanes; a full chunk is one CopyNDDynamic vector.
template <typename T, int VEC>
DACE_HDFI void warp_column(T* dst, const T* src, int length, int lane) {
  const int step = WARP_SIZE * VEC;
  for (int base = lane * VEC; base < length; base += step) {
    const int chunk = base + VEC < length ? VEC : length - base;
    if (chunk == VEC) {
      CopyNDDynamic<T, VEC, false, 1>::Dynamic::Copy(src + base, dst + base, 1, 1, 1);
    } else {
      for (int i = 0; i < chunk; ++i) dst[base + i] = src[base + i];
    }
  }
}

// Unstructured columns: column c of the destination reads row rows[c] of the source.
// Warp `warp` of `warps` takes columns warp, warp + warps, ...; lane l copies chunk l.
template <typename T, int VEC>
DACE_HDFI void gather_columns(T* dst, const T* src, const int* rows, int columns, int length, int dst_stride,
                            int src_stride, int lane, int warp, int warps) {
  for (int c = warp; c < columns; c += warps) {
    warp_column<T, VEC>(dst + static_cast<size_t>(c) * dst_stride,
                        src + static_cast<size_t>(rows[c]) * src_stride, length, lane);
  }
}

// The same gather over `outer` slices of a 3D array: gather_columns is the 2D template
// the pass calls in the outer loop.
template <typename T, int VEC>
DACE_HDFI void gather_columns_3d(T* dst, const T* src, const int* rows, int columns, int length, int outer,
                               int dst_outer_stride, int src_outer_stride, int dst_stride, int src_stride, int lane,
                               int warp, int warps) {
  for (int o = 0; o < outer; ++o) {
    gather_columns<T, VEC>(dst + static_cast<size_t>(o) * dst_outer_stride,
                         src + static_cast<size_t>(o) * src_outer_stride, rows, columns, length, dst_stride,
                         src_stride, lane, warp, warps);
  }
}

// Compile-time copy-implementation selection. The lowering instantiates exactly one
// specialization; there is no runtime switch over the copy kind.
enum class CopyKind { Line, Column, Gather, Gather3D };

template <CopyKind KIND, typename T, int VEC>
struct CopyImplementation;

template <typename T, int VEC>
struct CopyImplementation<CopyKind::Line, T, VEC> {
  static DACE_HDFI void run(T* dst, const T* src, int length, int lane, int warps = 1) {
    warp_line<T, VEC>(dst, src, length, lane, warps);
  }
};

template <typename T, int VEC>
struct CopyImplementation<CopyKind::Column, T, VEC> {
  static DACE_HDFI void run(T* dst, const T* src, int length, int lane) {
    warp_column<T, VEC>(dst, src, length, lane);
  }
};

template <typename T, int VEC>
struct CopyImplementation<CopyKind::Gather, T, VEC> {
  static DACE_HDFI void run(T* dst, const T* src, const int* rows, int columns, int length, int dst_stride,
                            int src_stride, int lane, int warp, int warps) {
    gather_columns<T, VEC>(dst, src, rows, columns, length, dst_stride, src_stride, lane, warp, warps);
  }
};

template <typename T, int VEC>
struct CopyImplementation<CopyKind::Gather3D, T, VEC> {
  static DACE_HDFI void run(T* dst, const T* src, const int* rows, int columns, int length, int outer,
                            int dst_outer_stride, int src_outer_stride, int dst_stride, int src_stride, int lane,
                            int warp, int warps) {
    gather_columns_3d<T, VEC>(dst, src, rows, columns, length, outer, dst_outer_stride, src_outer_stride, dst_stride,
                            src_stride, lane, warp, warps);
  }
};

}  // namespace warp_copy
}  // namespace dace

#endif  // __DACE_WARP_COPY_H
