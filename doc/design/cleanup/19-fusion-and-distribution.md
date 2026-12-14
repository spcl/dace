<!-- Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved. -->

# 19: fusion and distribution, one dependence test

## Normal form

Distribution: every loop body is split into one loop per strongly connected component of its dependence graph, so
each part that can be parallel is a perfect nest. Fusion (after parallelization): adjacent loops or maps over the
same or a shared iteration space whose dependences allow it are one, so no intermediate array is written and read.
Both decisions are answers of ONE dependence analysis over a body or a pair of scopes.

## Members today

Distribution:

| Pass | File (lines) | Call sites | Does |
|---|---|---|---|
| SplitStatements | `canonicalize/split_statements.py` (1,653) | `pipeline.py:374`, `:619` | one perfect nest per independent output statement, incl. inside ifs and gathers |
| PerfectLoopNesting | `canonicalize/loop_distribution.py` (531, with the next) | `:728` | distribute the parent loop over the body's dependence components; on GPU sink what cannot separate |
| DistributeProducerConsumerLoop | same file | `:730` | distribute a linear chain across forward deps (98 s, 27 fires on 12-08) |
| ConditionalLastValue | `idiom_recognition/conditional_last_value.py` (253) | `:783` | split at a conditional scalar store the later blocks read |
| LoopFission | `passes/loop_fission.py` (886) | used by `interstate/move_loop_invariant_if_up.py` (`independent_block_groups`, `_fission_blocks`) | one loop per independent group; `interstate/loop_fusion.py` is its exact inverse and shares its soundness kernel in `passes/break_anti_dependence.py` |

Fusion:

| Pass | File (lines) | Call sites | Does |
|---|---|---|---|
| FuseMaps | `passes/fuse_maps.py` (529) | `:926` | vertical + horizontal map fusion driver (215 s, 74 fires) |
| MapFusionVertical | `dataflow/map_fusion_vertical.py` (3,365, main-owned) | via FuseMaps | the transformation |
| FuseMapsAtSharedAxes | `canonicalize/fuse_maps_at_shared_axes.py` (324) | `:932` | producer map with a consumer over a subset of its axes |
| FuseLoops | `canonicalize/fuse_loops.py` (97) | `:697`, `:902`, `:920` | same-range sequential sibling loops |
| ReorderStateForLoopFusion | `canonicalize/reorder_state_for_loop_fusion.py` (190) | `:901` | move a state out from between two loops |
| MapReduceFusion / MapWCRFusion | `dataflow/mapreduce.py` (407, main-owned) | `:935` | map then reduce; MapWCRFusion takes the expanded (WCR-nest) form, including nests public MapCollapse refuses (Sequential inner), and stays until 19-F absorbs its gate |
| DistributeTaskletIntoMap | `dataflow/distribute_tasklet_into_map.py` (109) | `:922` | a free tasklet into the consumer map |

## Design

**Analysis** `dependences(scope_a, scope_b | body) -> DepGraph`: nodes are statements (a tasklet with its accesses,
or a nested scope summarized by its read and write sets with index functions), edges are flow/anti/output
dependences with a distance vector or "unknown". Start from the soundness kernel LoopFission and LoopFusion
already share (`passes/break_anti_dependence.py`, `loop_fission.independent_block_groups`), and LoopToMap's access-range
machinery and SMT fallback (`interstate/loop_to_map.py`, `LiftInvariants`) for "can these iterations overlap". One
analysis, cached per body per round.

**Distribution** = Tarjan SCCs of the body's DepGraph, emitted in topological order, one loop per SCC
(LoopFission's `independent group` and PerfectLoopNesting's `dependence components` are this). SplitStatements is the
special case with no edges between output statements; ConditionalLastValue is the case where the conditional store
is its own SCC once its scalar is privatized. DistributeProducerConsumerLoop is SCCs of a chain.

**Fusion** = for two adjacent scopes, fuse if every dependence between them has distance 0 on the shared axes (vertical)
or there is none (horizontal). FuseLoops and FuseMaps differ only in scope kind; FuseMapsAtSharedAxes is the subset-axes
case; ReorderStateForLoopFusion and DistributeTaskletIntoMap are enablers (move the blocking statement, then fuse).
MapFusionVertical stays as the graph surgery (main-owned); the decision moves to the analysis.

## Tickets

Tickets follow the templates in [02-how-to-fuse-passes.md](02-how-to-fuse-passes.md#ticket-templates-families-10-19-refer-to-these); commands are in [00-agent-guide.md](00-agent-guide.md). One ticket = one commit. Line numbers are at extended 93f218374c: search for the quoted call if they moved.

**19-A** (template A). Module `canonicalize/dependences.py`.
```python
@dataclass(frozen=True)
class Statement:
    node: nodes.Node | ControlFlowBlock
    reads: tuple[tuple[str, subsets.Range], ...]
    writes: tuple[tuple[str, subsets.Range], ...]
class DepKind(enum.Enum):
    FLOW = 1; ANTI = 2; OUTPUT = 3
@dataclass(frozen=True)
class Dependence:
    src: int; dst: int; kind: DepKind
    distance: tuple[sympy.Basic, ...] | None   # None = unknown
def dependences(body: SDFGState | ControlFlowRegion, axes: tuple[str, ...]) -> tuple[list[Statement], list[Dependence]]: ...
```
Start from `passes/break_anti_dependence.py` and `loop_fission.independent_block_groups`; overlap questions go to
LoopToMap's access-range check (import it). Test programs: `tests/passes/canonicalize/loop_distribution*_test.py`,
`grep -rln SplitStatements tests` (19 files), `fuse_loops_test.py`, `fuse_maps_at_shared_axes_test.py`,
`mapreduce_test.py`.

**19-B**: `def components(stmts, deps) -> list[list[int]]` (Tarjan SCCs in topological order, deterministic ties by
statement index) and `class DistributeLoops(ppl.Pass)` emitting one loop per component.

**19-S** distribution (template S): PerfectLoopNesting (`:728`), DistributeProducerConsumerLoop (`:730`, with
MoveIfIntoLoop as a parameter), LoopFission (keep `independent_block_groups` until `move_loop_invariant_if_up` calls
`dependences`), SplitStatements (`:374`, `:619`), ConditionalLastValue (`:783`) last.

**19-F**: `class FuseScopes(ppl.Pass)`: for adjacent scopes, fuse when every dependence between them has distance 0 on
the shared axes, or none; surgery stays in MapFusionVertical (main-owned) and the loop-fusion code. Template S for
FuseLoops (`:697`, `:902`, `:920`), FuseMapsAtSharedAxes (`:932`), then FuseMaps' decision (`:926`).
ReorderStateForLoopFusion (`:901`) and DistributeTaskletIntoMap (`:922`) become enabler steps of FuseScopes.
MapReduceFusion and MapWCRFusion (`:935`) stay: reduce fusion is decided here, not by FuseScopes. MapWCRFusion
owns the expanded (WCR-nest) form -- nests public MapCollapse refuses (Sequential inner schedule) fuse only through
its forced collapse, after its own gate (exact range agreement, exclusive transient, WCR present, matching subsets) --
so 19-F may only delete it with that gate covered. Extra check: fire_compare `seconds` for FuseScopes not above FuseMaps (215 s base).

**19-F offset review: ACCEPT.** FuseScopes' loop row is the old FuseLoops rewrite over the unchanged LoopFusion legality
kernel; offsets are preserved verbatim or refused, never rebased. A nine-case numerical probe covering same-range,
read-ahead/behind, offset-start, renamed-iterator, adjacent-range and map/shared-axis cases passed with exact outputs,
and `fuse_loops_test.py + fuse_loops_numpy_test.py` passed **11/11**. This closes the semantic eyeball only; the full
pipeline suites, GPU reorder path and fire-compare timing remain final-tree acceptance gates.

## Done when

One distribution pass and one fusion driver over one dependence analysis, members deleted or reduced to surgery
helpers, sweep: same number of maps and transients after canonicalize per kernel (fewer is a gain), equal outputs.
