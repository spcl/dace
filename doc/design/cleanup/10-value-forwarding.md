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

## Tickets

Tickets follow the templates in [02-how-to-fuse-passes.md](02-how-to-fuse-passes.md#ticket-templates-families-10-19-refer-to-these); commands are in [00-agent-guide.md](00-agent-guide.md). One ticket = one commit. Line numbers are at extended 93f218374c: search for the quoted call if they moved.

**10-A** (template A). Module `canonicalize/value_forwarding.py`.
```python
@dataclass(frozen=True)
class Copy:        # the read sees src[subset_map(index)]
    src: str
    subset: subsets.Range
@dataclass(frozen=True)
class Fill:        # the read sees a constant
    value: str
@dataclass(frozen=True)
class Store:       # the read sees a tasklet output in the same iteration
    tasklet: nodes.Tasklet
    connector: str
Source = Copy | Fill | Store
def reaching_writes(sdfg: SDFG) -> dict[MultiConnectorEdge, Source]: ...   # reads without a unique source are absent
```
Move the matching code from `forward_copies.py` (offset copy, copy map, single-writer check across states),
`forward_store_to_load.py`, `eliminate_copy_back.py`, `fill_through_copies.py`, `fold_scalar_read_copies.py`.
Refusals (one predicate each): `wcr_writer`, `view_source`, `source_written_between`, `nested_symbol_mapping_differs`.
Test programs: `tests/passes/canonicalize/forward_copies_map_test.py`, `forward_copies_offset_test.py`,
`tests/canonicalize/canonicalize_forward_store_to_load_test.py`, `tests/passes/canonicalize/eliminate_copy_back_test.py`,
`fill_through_copies_test.py`.

**10-B**: add `class ForwardValues(ppl.Pass)` to the module: `apply_pass` calls `reaching_writes`, then one
`forward(read, source)` per entry, then `ArrayElimination` for transients without readers. No call site yet; one test
per Source kind in the 10-A test file. Commit.

**10-S1 .. 10-S5** (template S), in this order; ForwardValues takes each member's call sites:

| Ticket | Member | Call sites to replace (`pipeline.py`) |
|---|---|---|
| 10-S1 | FillThroughCopies | `:1013` |
| 10-S2 | ForwardStoreToLoad | `:619` |
| 10-S3 | EliminateCopyBack | `:616`, `:691`, `:973`; `:616` must stay BEFORE `AccumulatorCopyChainToWCR` (the reduction lift needs the in-place form) |
| 10-S4 | FoldScalarReadCopies | `:295`, `:637`, `:1050` |
| 10-S5 | ForwardCopies | `:310` |

After 10-S5, merge neighbouring ForwardValues calls so at most two remain (cleanup round, statement round).

**10-M**: move `OneElementCopiesToTasklets()` from `:1054` next to the other finish-stage lowering steps; run
`tests/passes/canonicalize/one_element_copies_to_tasklets_test.py` (or the files `grep -rln OneElementCopiesToTasklets tests` lists). Commit.

## Done when

Members deleted, `ForwardValues` sites retained at nine (owner ruling 2026-12-11, below), the member tests pass
through `canonicalize`, the full sweep shows the same transients removed per kernel (count transients after
canonicalize), equal outputs.

Closure evidence for the nine sites (the "at most two" criterion above is refused with evidence):

- Three non-interchangeable parameter groups (`ForwardValues` semantics in `value_forwarding.py`): 7× default
  (`scopes=False, fill_only=False`), 1× `fill_only=True` at recompose (`pipeline.py:993`, Fill row only), 1×
  `scopes=True` at finish (`pipeline.py:1029`, also folds map-broadcast `EntryNode` consumers). Fewer than three
  sites is impossible without unifying these parameters in `value_forwarding.py`.
- No same-parameter pair is execution-adjacent: the `StructuralCleanup` pair is separated by `FuseStates` and
  `ArrayElimination` (head before fusion, tail after it), the statement-round pair by
  `InductionVariableSubstitution` (first site stays before it and before `AccumulatorCopyChainToWCR`, 10-S3), and
  `pipeline.py:670` must precede `MapToForLoop` lowering. See the pipeline comments and commits `64920484f9`
  (original switch refusal), `336f01c0be` (10-S3), `aa972ad7b4` (finish ordering vs. `OneElementCopiesToTasklets`)
  and `54d80909cf` (cleanup-head site rationale).
- Reaching fewer sites would require parameter unification in `value_forwarding.py` (out of scope here) plus
  phase reordering of the sites above.
