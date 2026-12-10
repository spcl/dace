Copyright 2026 ETH Zurich and the DaCe authors. SPDX-License-Identifier: BSD-3-Clause

# Copy-lowering planner: staging semi-structured loads with static information

Status: design + prototype (`dace/sdfg/analysis/copy_planner.py`, 11 tests). No pass or
codegen is wired yet; this document defines the contract they must implement.

## 1. Why

The ICON-VT smoke (`relayout/docs/smoke_experiments.md`) measures a vertical stencil at
three precisions on one machine (the Ault CPU run is in section 2b there; the
low-precision warp templates are in [low_precision_warp_copy.md](low_precision_warp_copy.md)):

| dtype | good layout (levels contiguous) | bad layout (cells contiguous) | ratio |
| --- | ---: | ---: | ---: |
| fp64 | 34.8 GB/s | 5.27 GB/s | 6.6x |
| fp32 | 35.7 GB/s | 3.38 GB/s | 10.6x |
| fp16 | 18.8 GB/s | 2.45 GB/s | 7.7x |

Hand-written staging into a 64x16 local tile recovers about half the gap on the bad
layout (2.0-2.5x) but never beats the good layout; on the good layout staging is
*slower*. The lesson for the compiler is not "always stage to shared memory": it is
"choose the contiguous axis, vectorize it, and stage only when the direct access is
line-amplified". The planner below makes that decision from the SDFG's static shape
and stride information.

## 2. Input: what the SDFG already knows

For every access the lowering has:

- the memlet subset: per-dimension offset, extent, step;
- the array descriptor: byte strides, dtype, storage;
- the map nest: iteration order and which dimension is innermost;
- the target: shared/TCDM size, warp width, and the backend's vector width.

`Pattern(extents, strides, dtype_bytes, steps, reuse)` is that projection; `reuse` is how
many times the enclosing loop uses one fetched line (1 = no reuse). The planner does
not read an SDFG yet; a pass builds a `Pattern` from the memlet and descriptor.

## 3. Decision procedure

`plan_copy(pattern, vector_bytes=16, line_bytes=128, warp=32, banks=32,
bank_bytes=4, shared_bytes=48 KiB) -> CopyPlan`:

1. **Contiguous axis.** The axis with `step == 1`, `extent > 1`, and
   `stride == dtype_bytes`, smallest stride first.
2. **No unit-stride axis.** Emit a `gather` plan: one warp collects `warp` elements
   (one per lane) into a local tile; the tile is the staging unit. This is the
   arbitrary-index halo case, not a line copy.
3. **Line plan.** `run_bytes = extent * dtype_bytes`,
   `vector_elements = min(extent, vector_bytes // dtype_bytes)`,
   `lines = ceil(run_bytes / line_bytes)`, `transactions = ceil(run_bytes /
   (vector_elements * dtype_bytes))`.
4. **Amplification** `phi = max(1, lines * line_bytes / (reuse * run_bytes))` (bytes
   fetched per useful byte, after reuse). This is the granularity term of the cost model,
   not a fitted parameter; a 200 B run touching two lines reports 1.28, not 1.0.
5. **Staging.** Stage when `phi >= 1.5` (the extra local write and read must be paid
   back) and the tile fits `shared_bytes`; otherwise emit the direct vector line. The
   threshold is a constant, not a fitted parameter; a 720 B run at 1.07x is not staged.
6. **Bank conflicts.** `gcd(stride_elements, banks)` is the conflict degree of the
   strided/gather case; 1 is conflict-free. A pass may add XOR swizzling when it is
   not 1; the planner reports the number, it does not rewrite indices.

The plan is total: a malformed pattern raises, a well-formed one always returns a
plan. `CopyPlan.kind` is `"line"` or `"gather"`; `staged` says whether the tile is
used; `reason` is the one-line explanation a diagnostic prints.

**What the rule predicts, and what it does not.** It predicts direction: a
line-amplified access (`phi > 1`) stages, a line-granular one does not. It does not
predict magnitude. The measured 2.0-2.5x staging gain in the VT smoke comes from
memory-level parallelism and prefetch on the tiled copy, not from a reduction in
fetched bytes; the plan selects that path but does not quantify it. Nor does it explain
the fp16-good column being 1.9x slower than fp64-good at identical layout: that is a
compute/instruction effect (fp16 arithmetic and the per-element loop), outside a copy
planner. A magnitude claim needs the measured ledger plus a machine-specific MLP term.

## 4. Pass integration

Pass `CopyLoweringPlan` (implemented in
`dace/transformation/passes/copy_lowering_plan.py`; it annotates the node, codegen is still
future work). It runs after `gpu_shared_memory` / `insert_explicit_copies` and before codegen:

1. Walk each state's memlets that cross a global-to-local boundary (global array to a
   transient in `GPU_Shared`/`Snitch_TCDM`, or a staging copy inserted by
   `gpu_shared_memory`).
2. Build `Pattern` from the memlet's global side (`subset`, `strides`, `dtype`) and the
   map nest's innermost dimension.
3. Call `plan_copy`; attach the plan to the copy node (a `CopyPlan` property on the
   library node, or a side table keyed by node id).
4. For `kind == "line"` and `staged == False`, lower to a vectorized copy on the
   contiguous axis. Implemented by `LowerCopyPlan`
   (`dace/transformation/passes/lower_copy_plan.py`): a full contiguous copy becomes a
   map over the outer axes and vector chunks plus a `dtypes.vector` tasklet; a
   transpose, partial subset, gather, non-divisible extent or dtype mismatch is left as
   a copy with a reason.
5. For `kind == "line"` and `staged == True`, emit a tiled copy: the outer map walks
   tiles, the inner map copies one contiguous line per warp (lane `l` loads vector `l`),
   then the consumer reads the tile. Pad the tile's leading dimension to a
   non-power-of-two when `bank_conflict > 1`.
6. For `kind == "gather"`, emit one lane per index into the tile; the index array is
   read as a scalar per lane; the tile write is coalesced. If the indices are static,
   replay them offline to estimate distinct lines (`replayed_blocks`) and choose the
   tile size.
7. A plan that does not fit (`stage_bytes > shared_bytes`, or a target without shared
   memory) keeps the direct access and the pass records why.

Codegen contract: the copy node carries the plan; the CUDA/HIP/SoftHier generators emit
`vectorized load` (line) or `per-lane gather` (gather), never a generic per-element
loop. `fp16` is loaded as 16 B vectors (8 elements); arithmetic is promoted to fp32 in
registers, so conversion is fused into the load, not a separate staging pass.

## 5. Precision policy

The planner's vector width follows the element size: fp64 2, fp32 4, fp16/bf16 8, fp8 16
elements per 16 B load. Staging is about *spatial* contiguity, not precision; the
observation that fp16 needs better staging is a consequence of the line being
`128/2 = 64` elements wide, which makes a vertical run of 90 levels only two lines.
The planner therefore reports `lines` per run and never assumes precision implies a
layout.

## 6. Compatibility and tests

- The analysis module imports only `dataclasses` and `math`; it works on DaCe main and
  on `extended` without a branch guard.
- Prototype tests: `tests/passes/copy_planner_test.py` (13 cases),
  `tests/passes/copy_lowering_plan_test.py` (2 annotation cases) and
  `tests/passes/lower_copy_plan_test.py` (5 cases: 1D/2D vectorized copies compile and
  are correct; non-divisible and transpose copies are refused).
- Next: a pass test on a small SDFG with a strided memlet, then a codegen test that the
  vectorized line copy reproduces the scalar copy.

## 7. Limitations

- The bank-conflict number is the gcd heuristic, not an exact shared-bank simulation.
- No asynchronous/TMA staging; the plan is synchronous.
- The gather plan assumes random indices; a sorted/blocked index list could use a
  contiguous line per block, which the replay step should detect.
- The planner does not choose the tile iteration order; that is the pass's scheduling
  decision, guided by `lines` and `bank_conflict`.
