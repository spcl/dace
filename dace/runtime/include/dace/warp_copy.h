// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
#ifndef __DACE_WARP_COPY_H
#define __DACE_WARP_COPY_H

#include <cstddef>

#include "types.h"

// Warp-level copies for low-precision global <-> shared transfers.
//
// A contiguous run is one line: the warp splits it into VEC-element chunks, one per lane,
// and walks the line. A set of unstructured but individually contiguous columns (a gather
// of rows) is copied one column per warp: lane l takes the l-th VEC-element chunk of the
// column, so the global side coalesces one row and the shared side receives a contiguous
// column. The same functions serve global->shared and shared->global; the caller swaps the
// pointers. VEC is the 16 B vector width of the element type: 8 for half/bfloat16, 16 for
// float8, 4 for float32, 2 for float64.
//
// Higher ranks loop around the two-dimensional template: copy_columns_3d walks the outer
// slices and calls copy_columns. A pass that lowers a copy picks the template, the warp
// assignment and the outer loop from its CopyPlan.

namespace dace {
namespace warp_copy {

constexpr int WARP_SIZE = 32;

// One contiguous line, split across a warp's lanes in VEC-element chunks.
template <typename T, int VEC>
DACE_HDFI void copy_line(T* dst, const T* src, int length, int lane, int warps = 1) {
  const int step = warps * WARP_SIZE * VEC;
  for (int base = lane * VEC; base < length; base += step) {
    const int end = base + VEC < length ? base + VEC : length;
    __DACE_UNROLL
    for (int i = base; i < end; ++i) dst[i] = src[i];
  }
}

// One column of `length` contiguous elements, split across the warp's lanes.
template <typename T, int VEC>
DACE_HDFI void copy_column(T* dst, const T* src, int length, int lane) {
  const int step = WARP_SIZE * VEC;
  for (int base = lane * VEC; base < length; base += step) {
    const int end = base + VEC < length ? base + VEC : length;
    __DACE_UNROLL
    for (int i = base; i < end; ++i) dst[i] = src[i];
  }
}

// Unstructured columns: column c of the destination reads row rows[c] of the source.
// Warp `warp` of `warps` takes columns warp, warp + warps, ...; lane l copies chunk l.
template <typename T, int VEC>
DACE_HDFI void copy_columns(T* dst, const T* src, const int* rows, int columns, int length, int dst_stride,
                            int src_stride, int lane, int warp, int warps) {
  for (int c = warp; c < columns; c += warps) {
    copy_column<T, VEC>(dst + static_cast<size_t>(c) * dst_stride,
                        src + static_cast<size_t>(rows[c]) * src_stride, length, lane);
  }
}

// The same gather over `outer` slices of a 3D array: copy_columns is the 2D template the
// pass calls in the outer loop.
template <typename T, int VEC>
DACE_HDFI void copy_columns_3d(T* dst, const T* src, const int* rows, int columns, int length, int outer,
                               int dst_outer_stride, int src_outer_stride, int dst_stride, int src_stride, int lane,
                               int warp, int warps) {
  for (int o = 0; o < outer; ++o) {
    copy_columns<T, VEC>(dst + static_cast<size_t>(o) * dst_outer_stride,
                         src + static_cast<size_t>(o) * src_outer_stride, rows, columns, length, dst_stride,
                         src_stride, lane, warp, warps);
  }
}

// Compile-time copy-implementation selection. The lowering instantiates exactly one
// specialization; there is no runtime switch over the copy kind.
enum class CopyKind { Line, Column, Columns, Columns3D };

template <CopyKind KIND, typename T, int VEC>
struct CopyImplementation;

template <typename T, int VEC>
struct CopyImplementation<CopyKind::Line, T, VEC> {
  static DACE_HDFI void run(T* dst, const T* src, int length, int lane, int warps = 1) {
    copy_line<T, VEC>(dst, src, length, lane, warps);
  }
};

template <typename T, int VEC>
struct CopyImplementation<CopyKind::Column, T, VEC> {
  static DACE_HDFI void run(T* dst, const T* src, int length, int lane) {
    copy_column<T, VEC>(dst, src, length, lane);
  }
};

template <typename T, int VEC>
struct CopyImplementation<CopyKind::Columns, T, VEC> {
  static DACE_HDFI void run(T* dst, const T* src, const int* rows, int columns, int length, int dst_stride,
                            int src_stride, int lane, int warp, int warps) {
    copy_columns<T, VEC>(dst, src, rows, columns, length, dst_stride, src_stride, lane, warp, warps);
  }
};

template <typename T, int VEC>
struct CopyImplementation<CopyKind::Columns3D, T, VEC> {
  static DACE_HDFI void run(T* dst, const T* src, const int* rows, int columns, int length, int outer,
                            int dst_outer_stride, int src_outer_stride, int dst_stride, int src_stride, int lane,
                            int warp, int warps) {
    copy_columns_3d<T, VEC>(dst, src, rows, columns, length, outer, dst_outer_stride, src_outer_stride, dst_stride,
                            src_stride, lane, warp, warps);
  }
};

}  // namespace warp_copy
}  // namespace dace

#endif  // __DACE_WARP_COPY_H
