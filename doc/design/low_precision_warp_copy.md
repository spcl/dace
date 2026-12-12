Copyright 2019-2026 ETH Zurich and the DaCe authors. SPDX-License-Identifier: BSD-3-Clause

# Low-precision warp copies: global ↔ shared templates

**Status:** templates and planner fields implemented. The DaCe pass that emits the templates
is the next step; [copy_transpose_lowering.md](copy_transpose_lowering.md) plans it.

## 1. Why

The Ault ICON-VT smoke shows the low-precision case is a copy-layout problem first:

| dtype | good layout | bad layout | ratio |
| --- | ---: | ---: | ---: |
| fp64 | 27.8 GB/s | 1.04 GB/s | 26.6x |
| fp32 | 22.1 GB/s | 0.467 GB/s | 47.3x |
| fp16 | 4.10 GB/s | 0.422 GB/s | 9.7x |

A `Copy` lowered as a scalar loop on the bad order is also a vectorization cliff. The
lowering needs (a) a vector width matched to the element type, (b) a warp assignment that
puts contiguous lanes on the contiguous dimension, and (c) a gather form for the
scattered lines that are contiguous only inside each line.

## 1b. Not a CopyND replacement

`dace::CopyNDDynamic` (in `dace/copy.h`) already copies a runtime-extent, compile-time-rank,
vectorized line or strided block, with a `memcpy` fast path. The library here does **not**
re-implement it:

- `warp_line` is a **warp schedule** around `CopyNDDynamic`: it only chooses which lane
  takes which VEC-element chunk of a contiguous line; each full chunk is one
  `CopyNDDynamic::Dynamic::Copy` call of one vector.
- `gather_lines` is the genuinely new operation: `CopyNDDynamic` has no index list, so a
  warp-per-line gather over `index[i]` cannot be expressed by it.
- `gather_lines_3d` loops the outer slice around `gather_lines`.

Hence the explicit names: `warp_line`, `gather_lines`, `gather_lines_3d`, and the
compile-time policy `CopyKind::Line/Gather/Gather3D`.

## 2. Warp assignment rules

1. **Contiguous line.** The planner's line plan (`kind == CopyKind.LINE`) gives the
   contiguous axis. One warp walks it:
   `lanes_per_line = min(WARP, ceil(run_bytes / 16 B))`, and a warp can take
   `lines_per_warp = WARP / lanes_per_line` such lines at once. A 16 B line puts one lane
   on each of 32 lines; a 32 KiB line uses all 32 lanes in a loop.
2. **Scattered lines.** When no axis has unit stride and a step (the gather plan,
   `kind == CopyKind.GATHER`), one warp takes one destination line: lane `l` copies
   the `l`-th `VEC`-element chunk of the line. The source line is `index[i]`, so the
   global read coalesces within the row and the destination write is contiguous.
   `lines_per_warp = 1`; the caller loops `i = warp; i < lines; i += warps`.
3. **Up to 3D.** `gather_lines_3d` loops the outer slice and calls the 2D template; the
   pass loops higher ranks around it. A 1D copy, and a contiguous line of a 2D
   copy, is `warp_line`.
4. **Both directions.** Global→shared and shared→global are the same function with the
   pointers swapped. On CUDA the generic pointers resolve to the address space; on CPU
   the test compiles the host path.

## 3. Templates

`dace/runtime/include/dace/warp_copy.h`:

```cpp
template <typename T, int VEC> warp_line(dst, src, length, lane);
template <typename T, int VEC> gather_lines(dst, src, index, lines, length,
                                              dst_stride, src_stride, lane, warp, warps);
template <typename T, int VEC> gather_lines_3d(..., outer, dst_outer_stride, ...);
```

`VEC` is the 16 B vector width: **8 for fp16/bf16, 16 for fp8, 4 for fp32, 2 for fp64**.
Each full chunk is one `CopyNDDynamic` vector; the same source compiles for CPU and CUDA.

## 4. Autovectorization of fp16

`Vectorization` with `vector_len >= 2` now applies to fp16 and compiles on CPU. Two fixes
made that true:

1. `dace/runtime/include/dace/vector.h`: `generalvec<T, N>` (the non-fundamental element
   type used for half/bfloat16/float8) had no arithmetic. Added elementwise `+ - * /` and
   vector-scalar `*`, so a vectorized half kernel has the same operators as its scalar
   form.
2. The test `tests/passes/fp16_autovectorize_test.py` builds a half tasklet, applies
   `Vectorization(vector_len=2)`, compiles, and checks the exact half result.

The planner still recommends at least length 2 for fp16; length 8 (16 B) is the target
when the line is long enough and the target has native half vectors.

## 5. Compile-time copy implementations (no runtime dispatch)

The choice is made when the SDFG is lowered, not when it runs. `CopyPlan` carries a
`CopyKind` enum in `kind` (`LINE` or `GATHER`); `LowerCopyPlan` branches on it **in the
compiler pass** and emits exactly one kernel. The generated C++ calls one specialization:

```cpp
enum class CopyKind { Line, Gather, Gather3D };

template <CopyKind KIND, typename T, int VEC> struct CopyImplementation;

CopyImplementation<CopyKind::Line,      T, VEC>::run(...);   // line lowering
CopyImplementation<CopyKind::Gather,    T, VEC>::run(...);   // warp-per-line gather
CopyImplementation<CopyKind::Gather3D,  T, VEC>::run(...);   // 3D outer loop
```

There is no `switch`, function pointer, or `if (kind == ...)` in the emitted code; the
kind, the element type and the vector width are template arguments fixed at compile time.
`CopyPlan.template_name` is the exact specialization a lowering emits; the line case names the `CopyND`-backed schedule, the gather case names `CopyKind::Gather`.

| field | line plan | gather plan |
| --- | --- | --- |
| `kind` | `CopyKind.LINE` | `CopyKind.GATHER` |
| `axis` | the contiguous axis | `None` |
| `lanes_per_line` | `min(32, ceil(run/16 B))` | 1 |
| `lines_per_warp` | `32 / lanes_per_line` | 1 |

Planner cases cover long/short lines and the line gather; the C++ test instantiates
`CopyImplementation` for all three ranks.

## 6. Verification

- `tests/codegen/warp_copy_test.cpp`: fp16/fp32/fp64, 1D line, 2D line gather, 3D
  outer loop; compiled and run by `tests/codegen/warp_copy_test.py` under g++. Prints `WARP-COPY OK`.
- `tests/passes/fp16_autovectorize_test.py`: half copy vectorized at length 2.
- `tests/passes/copy_planner_test.py`: 17 cases including the warp fields.

Run locally:

```bash
g++ -std=c++20 -O2 -I dace/runtime/include tests/codegen/warp_copy_test.cpp -o /tmp/warp_copy
/tmp/warp_copy
PYTHONHASHSEED=0 python -m pytest -x tests/passes/copy_planner_test.py tests/passes/fp16_autovectorize_test.py tests/codegen/warp_copy_test.py
```

## 7. Limitations

- The templates are host-tested; GPU compilation and a bank-conflict swizzle for the
  shared destination are next.
- `LowerCopyPlan` still emits the vectorized line map for full contiguous copies; it does
  not yet emit `gather_lines` for an indirect copy. The planner fields are the contract.
- The gather tile size is one warp's lines; the pass chooses the outer tile from the
  number of warps per block and the shared-memory budget.
