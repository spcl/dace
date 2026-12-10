Copyright 2026 ETH Zurich and the DaCe authors. SPDX-License-Identifier: BSD-3-Clause

# Local PR: tiled transpose and gather copy lowering

**Branch:** `local-pr/copy-transpose-lowering` (based on `extended`)
**Status:** proposal; `LowerCopyPlan` currently lowers only full contiguous line copies.

## Goal

Extend `LowerCopyPlan` from contiguous copies to the two shapes the layout paper actually
needs:

1. **Transpose copy.** A `Copy` whose source and destination subsets differ by a
   permutation becomes a tiled map: outer tiles over the destination, an inner map over
   the tile, vectorized along the destination's contiguous axis. The source side is a
   strided gather; the destination side is a coalesced vector store. Acceptance: the
   compiled SDFG reproduces the transposed array for non-square shapes; the inner map is
   vectorized (check the generated code for `dace::vec`).
2. **Gather copy with an index list.** A `Copy` whose source subset is `A[idx[i]]`
   becomes one lane per index, writing the destination tile coalesced; replay the index
   list offline to choose the tile size (`copy_planner`'s `kind == "gather"`). Acceptance:
   the compiled SDFG reproduces `A[idx]`, and a sorted index list is detected and lowered
   as line copies per block.

## Files

- `dace/transformation/passes/lower_copy_plan.py`: tile construction, permutation and
  index modes, codegen-visible plan attributes.
- `tests/passes/lower_copy_plan_test.py`: transpose (rectangular), gather (sorted and
  random), and a bank-conflict padding case.
- `doc/design/copy_lowering_planner.md`: update the pass section when the code lands.

## Acceptance

- Both modes compile and are numerically correct on CPU; a GPU test is optional.
- The generated code contains vector loads/stores on the destination axis.
- Every unsupported pattern still returns a one-line reason and leaves the copy intact.

## Risks

- Tile shape and vector width interact with the map's schedule; start with the CPU
  target and one warp-sized tile before claiming GPU performance.
- A random gather cannot be vectorized on the source; the win is the coalesced write and
  the staged tile, not the load.
