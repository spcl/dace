<!-- Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved. -->

# 10: value forwarding, one reaching-write forwarder

## Normal form

A read of a transient (or a scalar) whose value comes from ONE reaching write that is a copy, a constant fill or a
same-iteration store reads that write's source instead. The copy and the transient go when nothing else reads them.

## Members today

| Pass | File (lines) | Pipeline call sites | What it forwards |
|---|---|---|---|
| ForwardCopies | `canonicalize/forward_copies.py` (695) | `pipeline.py:310` | (1) offset copy: read the source at the shifted index, (2) copy map: a transient a map fills element by element is read at the mapped source index, across states when it has one writer |
| FoldScalarReadCopies | `canonicalize/fold_scalar_read_copies.py` (421) | `:295`, `:637`, `:1050` | the frontend's scalar read copies `A[i] -> A_index -> tasklet`, result copies `tasklet -> result -> A[i]`, a library call's write-back |
| ForwardStoreToLoad | `canonicalize/forward_store_to_load.py` (125) | `:619` | a read of `A[s]` after a store to `A[s]` in the same iteration reads the stored value |
| EliminateCopyBack | `canonicalize/eliminate_copy_back.py` (251) | `:616`, `:691`, `:973` | a map reading `A[S]` into a transient that is copied back to `A[S]` writes `A[S]` in place |
| FillThroughCopies | `canonicalize/fill_through_copies.py` (91) | `:1013` | a copy of a constant-filled array becomes a fill of the destination (warpx esirkepov) |
| OneElementCopiesToTasklets | `canonicalize/one_element_copies_to_tasklets.py` (71) | `:1054` | a one-element access-node copy inside a map becomes a copy tasklet (a lowering step, keep separate, see below) |

About 1,650 lines.

## Design

**Analysis** `reaching_writes(state | region) -> dict[read edge, Source]` where `Source` is one of:
`Copy(src, subset map)`, `Fill(value)`, `Store(tasklet, connector)`, `Unknown`. Within a state it is a walk of the
memlet graph from each read to its unique writer; across states it requires one writer of the transient in the whole
SDFG and no write of the source and no rebinding of the index symbols between them (ForwardCopies already proves this
for copy maps: lift that check into the analysis). Subset maps are affine index functions of the writer's map
parameters (ForwardCopies' offset and gather cases).

**Rewrite** one function `forward(read, source)`:
- `Copy`: reconnect the read to the source at the composed subset (offset copy, copy map, scalar read copy,
  copy-back all reduce to this; copy-back is the case where the read is the copy into the original array).
- `Fill`: replace by a fill of the destination (FillThroughCopies) or by the constant in the tasklet.
- `Store`: connect the reading tasklet to the storing tasklet's output (ForwardStoreToLoad).
Then drop the copy and the transient when no reader is left (ArrayElimination already does this; call it, do not
re-implement).

**Cases as data**: the `Source` kind plus a refusal table: WCR writer (never forward, it reads), View source, the
source written between writer and reader, a reader in a nested SDFG with a different symbol mapping.

OneElementCopiesToTasklets is a lowering of copies inside maps for codegen, not forwarding; leave it, but move it to
the finish stage next to the other target-facing steps.

## Steps

1. Implement `reaching_writes` with unit tests built from the members' test programs:
   `tests/passes/canonicalize/forward_copies_map_test.py`, `forward_copies_offset_test.py`,
   `tests/canonicalize/canonicalize_forward_store_to_load_test.py`,
   `tests/passes/canonicalize/eliminate_copy_back_test.py`, `fill_through_copies_test.py`, and the 7 test files that
   name FoldScalarReadCopies.
2. `ForwardValues` pass = analysis + rewrite. Switch members over one per commit, in this order: FillThroughCopies,
   ForwardStoreToLoad, EliminateCopyBack, FoldScalarReadCopies, ForwardCopies.
3. One call site per round where the members ran (the cleanup round and the statement round); the copy-back call
   before `AccumulatorCopyChainToWCR` (`:616`) stays first, because the reduction lift needs the in-place form.

## Done when

Members deleted, one `ForwardValues` with at most two call sites, the member tests pass through `canonicalize`, the
full sweep shows the same transients removed per kernel (count transients after canonicalize), equal outputs.
