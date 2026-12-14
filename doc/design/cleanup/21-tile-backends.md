<!-- Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved. -->

# 21: tile backends, the remaining cleanup

Read [../python_tile_backends.md](../python_tile_backends.md) first. Triton, cuTile and TileLang already share one
walker and one `Dialect` interface (`codegen/python/kernel.py`, `emit.py`); each dialect file is 100-300 lines.

## Owner rulings (12-09)

- Keep BOTH cuTile lowerings: `dialects/cutile.py` (Python `cuda.tile`, Python backend) and
  `dialects/cuda_tile_cpp.py` (CUDA Tile C++ in the C++/CUDA generator, `compiler.cuda.tile_backend: cuda_tile`).
- Integer helpers defined once: DONE in 8fe99a5296 (`Dialect.integer_ops`, `Dialect.integer_helpers()`; TileLang uses
  its native `T.floordiv` family, CUDA Tile C++ keeps its C++ prelude). Reproducer:
  `tests/codegen/python_backend/tile_kernels_test.py::test_floored_index_helpers_round_negative_operands_down`.

## Ticket 21-A: move CUDA Tile C++ out of the Python backend

- `dialects/cuda_tile_cpp.py` (392 lines) serves the C++ generator, yet sits in `codegen/python/dialects/`. Eight
  modules import from it: `codegen/codegen.py`, `codegen/targets/experimental_cuda.py`,
  `experimental_cuda_helpers/scope_strategies.py`, `libraries/ai/context.py`,
  `transformation/dataflow/add_threadblock_map.py`, `transformation/passes/move_array_out_of_kernel.py`,
  `gpu_specialization/grid_stride_kernels.py`, `gpu_specialization/codegen_preprocess_passes.py`.
- Split: `is_tile_kernel`, `tile_kernels`, `expand_outside_tile_kernels`, `check_tile_toolchain` (what passes need) go
  to a neutral `dace/codegen/tile_kernels.py`; the emitter (`CudaTileCpp`, `CppKernelEmitter`, `PRELUDE`,
  `CudaTileCppFlags`) goes to `dace/codegen/targets/cuda_tile.py`. It keeps subclassing `Dialect`/`KernelEmitter`
  from `codegen/python/kernel.py` (that is the shared walker, which is correct).
- Update every import; no re-export shim. Tests: `tests/codegen/cuda_tile_cpp_test.py`,
  `tests/codegen/python_backend/cuda_tile_dialect_test.py`, `tests/gpu_specialization/block_tile_kernels_test.py`.

## Ticket 21-B: one source for the tile BLAS and reduce kernels

- `libraries/triton_expansions.py` (368 lines) holds hand-written Triton kernels for Gemm, BatchedMatMul, Gemv, Dot,
  Ger, Axpy and Reduce. Only Triton has them; cuTile and TileLang run those nodes as CuPy calls, so their modules hold
  no kernel for them.
- Design: expand these nodes into BLOCK tile ops (`libraries/tileops`: `TileMMA`, `TileReduce`, `TileBinop`,
  `MaskedCopy`) inside a GPU map, the form `VectorizeGPU` produces, so the shared walker writes them in every dialect.
  A `TileOps` implementation per node, selected by the Python backend's `prepare.py` the way it selects `Triton` today
  (`prepare.py:70`). Refusals stay as now (integer or complex types, unexpected rank, host operands fall back to CuPy).
- This also covers the gap closed PR #2708 left (it had CuPy BLAS expansions and a `VectorizeCuTile` entry point).
- Done when: `triton_expansions.py` is deleted, `tests/codegen/python_backend/library_expansions_test.py` passes for
  all three dialects, and a Gemm in cuTile and TileLang produces a kernel, not a CuPy call. Performance at L size on
  ault25 (Triton) within 15% of the hand-written kernels; if not, keep Triton's hand-written kernel as the Triton
  implementation and use tile ops for the others.

**21-B source port: DONE.** `tile_expansions.py` now supplies the shared `TileOps` expansion for every dialect;
`triton_expansions.py`, its test home, and all selection shims are deleted. Local evidence covers 126 generated and
syntax-checked kernels, six library-source checks, and **54 + 46 + 2** passing host tests, including the no-identity
Reduce CuPy-fallback regression. GPU numerics, Triton L-size timing and CUDA-13 cuTile execution remain unverified;
they are acceptance gates, not skipped passes.

## Ticket 21-C: the two cuTile lowerings accept and refuse the same operations

- Build one case list (tile op kind x dtype x shape class) from `libraries/tileops/ops.py` and the dialects' `functions`
  tables. For each case, generate the kernel in both `cutile` and `cuda_tile_cpp` and record accept or refuse.
- Every case one accepts and the other refuses is either a missing spelling (add it) or a real DSL limit (document it
  in python_tile_backends.md under Rules).
- Test: one parametrized test over the case list that checks both lowerings agree on acceptance; execution needs a
  CUDA 13 driver (not on ault25, driver 12.8: run where available, mark `cutile`/`cuda_tile`).

## Environment notes

- ault: the `/scratch/ybudanaz/cloudsc-fix/.venv` has Triton 3.6 and CuPy, no `cuda.tile`, no `tilelang`; ault25's
  driver is CUDA 12.8. So only Triton runs on ault today. Installing `tilelang` there would add the second dialect.
