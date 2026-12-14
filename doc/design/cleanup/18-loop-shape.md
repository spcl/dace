<!-- Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved. -->

# 18: loop shape, one iteration-domain normal form

## Normal form

Every loop and map iterates from 0 with a positive unit step over an untiled, unrolled-back domain, one iterator per
array dimension, with one spelling of integer division in its bounds. Maps stay maps: canonicalization never lowers a
map to a loop to lift it back.

## Members today

| Pass | File (lines) | Call sites | Does |
|---|---|---|---|
| NormalizeLoopAndMapOrigin | `canonicalize/normalization/normalize_loops_and_maps.py` (415) | `pipeline.py:734` | origin 0, stride kept |
| NormalizeNegativeStride | `canonicalize/normalization/normalize_negative_stride.py` (119) | `:639`, `:696` | negative to positive stride |
| UntileLoops / UntileMaps | `canonicalize/untile_loops.py` (957) | `:697` / `:963` | collapse hand tiling (keep both, dace-tactics) |
| RerollUnrolledLoops | `canonicalize/reroll_unrolled_loops.py` (1,110) | `:697`, `:726` | re-roll hand-unrolled lane chains |
| SplitFlatIterators | `canonicalize/split_flat_iterators.py` (309) | `:303` | flat iterator over a View to one per dimension |
| ModuloBandSplit | `passes/parallelization_prep.py` (2,023, shared) | `:791` | wrapping modulo indices to affine bands |
| MapToForLoop | `dace/transformation/dataflow/map_for_loop.py` (407) | `:687` via `PatternApplyOnceEverywhere` | map to loop (main transformation) |

## The map-loop round trip (the biggest time sink)

On the 12-08 subset `PatternApplyOnceEverywhere` (632 s) driving `MapToForLoop` (591 s, 10,394 fires on 52
kernels) was the most expensive step of canonicalization: maps the frontend produced are lowered to loops so the
loop passes see one form, and LoopToMap lifts them back later. Find out why at `pipeline.py:687`:

1. List which later passes need loops and would miss maps: candidates are the recognizers (they match `LoopRegion`
   via `candidate_loops`) and loop distribution.
2. For each, check whether it can take a map as a loop whose iterations are known independent (a map IS a parallel
   loop). The recognizers' `perfect_nest` already accepts maps in places (`library_contraction` in `contraction.py` handles map nests).
3. Lower only the maps those passes would rewrite (a map whose body has a carried accumulator via WCR, or a nest a
   recognizer matches), not every map.

Target: MapToForLoop fires only where a recognizer then fires; canonicalization time drops by its share.

## Round-trip census (18-A, 12-09)

Method: a throwaway recording harness (kept outside the repo) wraps `MapToForLoop.apply` — the
`pipeline.py:687` stage applies through the same class, and a stack walk flags fires from
`canonicalize/pipeline.py` — plus `LoopLift.lift_in` (every loop->map lift, including `LoopToMap`),
`ShortLoopUnroll.unroll_one`, the `LoopUnroll` transformation, `FuseLoops.fuse_one`, and an
end-of-`CanonicalizationPipeline` classification (maps / unrolled / fused / stayed / other). Tracking
is by loop identity, not a `loop.label` prefix: a prefix defeats DaCe's own duplicate-label rename and
breaks the layout-equality test in `pattern_matching_state_local_test.py`.

Scope: the 23 files `grep -rln MapToForLoop tests` lists, each run once alone on the laptop (section 2
command). All pass except `tests/nest_subgraph_test.py` (15 passed, 1 failed:
`test_nesting_a_map_keeps_the_ordering_edge_that_orders_an_earlier_read_before_it`), which fails
identically on extended without the harness — pre-existing, no lower fires there.

Result: 119 lowers, 2 through `pipeline.py:687`, both lifted back to a map in the same run
(`test_expand_nested_sdfg_inputs.py`: gather `loop_..._gather_indirect_613_0` and scatter
`loop_..._scatter_indirect_619_0`, each lowered once per full `canonicalize()` and lifted before the
run ended). 15 full-canonicalize runs happened in 5 files (untile 4, boundary-write 6, expand-nested
2, fusion-hazard 1, wcr 2); the rest apply `MapToForLoop` directly and assert on the loop form.

| File (`tests/...`) | lowered (pipeline / direct) | maps | unrolled | fused | stayed | other* |
|---|---|---|---|---|---|---|
| `canonicalize/canonicalize_inverse_pair_roundtrip_test.py` | 1 (0 / 1) | 1 | 0 | 0 | 0 | 0 |
| `canonicalize/canonicalize_untile_loops_test.py` | 0 | 0 | 0 | 0 | 0 | 0 |
| `canonicalize/loop_to_einsum_test.py` | 1 (0 / 1) | 0 | 0 | 0 | 0 | 1 |
| `canonicalize/map_to_for_loop_and_empty_state_test.py` | 19 (0 / 19) | 0 | 0 | 0 | 0 | 19 |
| `nest_subgraph_test.py` | 0 | 0 | 0 | 0 | 0 | 0 |
| `passes/canonicalize/route_ordering_through_data_test.py` | 0 | 0 | 0 | 0 | 0 | 0 |
| `passes/pattern_matching_state_local_test.py` | 24 (0 / 24) | 0 | 0 | 0 | 0 | 24 |
| `passes/vectorization/boundary_write_ordering_test.py` | 1 (0 / 1) | 0 | 0 | 0 | 0 | 1 |
| `sdfg/cfg_list_in_place_test.py` | 2 (0 / 2) | 0 | 0 | 0 | 0 | 2 |
| `transformations/inline_ordering_edges_test.py` | 0 | 0 | 0 | 0 | 0 | 0 |
| `transformations/interstate/expand_nested_sdfg_inputs_covariance_test.py` | 1 (0 / 1) | 0 | 0 | 0 | 0 | 1 |
| `transformations/interstate/loop_to_map_test.py` | 1 (0 / 1) | 1 | 0 | 0 | 0 | 0 |
| `transformations/interstate/test_expand_nested_sdfg_inputs.py` | 24 (2 / 22) | 2 | 0 | 0 | 0 | 22 |
| `transformations/interstate/test_inline_multistate_sdfg.py` | 2 (0 / 2) | 0 | 0 | 0 | 0 | 2 |
| `transformations/known_parallel_loops_test.py` | 15 (0 / 15) | 0 | 0 | 0 | 0 | 15 |
| `transformations/loop_fusion_hazard_test.py` | 14 (0 / 14) | 0 | 0 | 0 | 0 | 14 |
| `transformations/map_for_loop_keeps_tokens_test.py` | 1 (0 / 1) | 0 | 0 | 0 | 0 | 1 |
| `transformations/maptoforloop_cfg_list_test.py` | 3 (0 / 3) | 0 | 0 | 0 | 0 | 3 |
| `transformations/maptoforloop_test.py` | 4 (0 / 4) | 0 | 0 | 0 | 0 | 4 |
| `transformations/move_if_into_loop_and_map_symmetric_test.py` | 6 (0 / 6) | 6 | 0 | 0 | 0 | 0 |
| `transformations/pattern_type_prefilter_test.py` | 0 | 0 | 0 | 0 | 0 | 0 |
| `transformations/trivial_tasklet_elimination_test.py` | 0 | 0 | 0 | 0 | 0 | 0 |
| `transformations/wcr_to_augassign_test.py` | 0 | 0 | 0 | 0 | 0 | 0 |
| Total | 119 (2 / 117) | 10 | 0 | 0 | 0 | 109 |

\* `other` = loop gone with no lift/unroll/fuse observed; all 109 are SDFGs the test freed after
asserting on the loop form (nothing detached-live). No lowered loop was unrolled or fused in any file.

The 10 maps-again: the 2 in-pipeline round trips above, plus 8 test-driven round trips —
`test_looptomap_then_maptoloop_then_looptomap`, `test_loop_to_map_round_trip_through_nested_sdfg_recovers_map`,
and 6 × `move_if_into_loop_and_map_symmetric` guard-map tests (each `single_state_body_N_map`).

Read for the owner: where the round trip is exercised, every lowered loop comes back as a map (10/10,
2/2 through the pipeline stage). Whether most production lowers come back unchanged was answered by the Ault bench
sweep below.

### Bench-sweep census (18-A, 12-13, Ault job `936693`)

Method: ran `ticket-18a-loop-census/ault_census.sh` on Ault (`ault18`, job `936693`) covering all 24
`MapToForLoop`-referencing test files (345 tests) and a 64-shard sweep over `poly,tsvc,tsvc25,automata` and
`loop_level_reasoning,scientific_computing` (`--limit 1200` per kernel). 63/64 sweep shards completed before the 4 h
job wall-time limit (shard 0 timed out on a single long kernel); the companion 64/64-shard `fire_profile.py` sweep in
the same job recorded 7,516 `MapToForLoop` fires across 131 kernels (458.8 s).

| Scope | `lowers` | `maps` | `stayed` | `other` | `unrolled` | `fused` | `lifts` |
|---|---|---|---|---|---|---|---|
| 24 test files (345 tests) | 156 (8 pipeline / 148 direct) | 16 (8 at canon end) | 133 (0 at canon end) | 1 | 0 | 6 | 142 |
| Bench sweep (63/64 shards) | 7,520 | 2,687 (35.7%) | 4,710 (62.6%) | 123 (1.6%) | 0 | 0 | 4,101 |

**Decision (18-A closed)**: Only 35.7% of lowered maps on the production benchmark sweep return as maps; **62.6%
(4,710 / 7,520)** stay as loops or are consumed by loop-level passes. `MapToForLoop` is therefore **explicitly
retained** in `CanonicalizationPipeline` rather than removed or speculatively narrowed.

## Design for the rest

One `NormalizeIterationDomains` pass applying, per loop or map, in order: untile (both kinds, keep the two classes
as entry points for dace-tactics), re-roll, flat-iterator split, negative stride, origin 0, modulo band split. Each is
a rewrite of the domain plus a substitution in the body, so they share one helper "replace iterator `i` by
`f(i')` in the scope" (today each file has its own). The division spellings were already merged on 12-08
(`NormalizeFloorDivision` and `TruncateInterstateIntegerDivisions` are gone).

## Tickets

Tickets follow the templates in [02-how-to-fuse-passes.md](02-how-to-fuse-passes.md#ticket-templates-families-10-19-refer-to-these); commands are in [00-agent-guide.md](00-agent-guide.md). One ticket = one commit. Line numbers are at extended 93f218374c: search for the quoted call if they moved.

**18-A**: round-trip census (doc only). Wrap `MapToForLoop` at `pipeline.py:687` in a recording run: tag each loop it
creates (`loop.label` prefix check is enough), then at the end of canonicalize print which tagged loops became maps
again, were unrolled/fused, or stayed loops. Run on the files `grep -rln MapToForLoop tests` lists (one at a time) and
on the sweep. Record the counts in this file. If most loops become maps again unchanged: report; the owner decides.
Unit-test half recorded above (12-09); bench-sweep half still open (needs ault).

**18-B**: shared helper `canonicalize/normalization/substitute_iterator.py`:
```python
def replace_iterator(scope: LoopRegion | nodes.MapEntry, state: SDFGState | None, old: str,
                     new_value: sympy.Basic) -> None:
    """Replace iterator ``old`` by ``new_value`` in memlets, tasklet code, interstate edges and nested symbol maps."""
```
Collect the per-file copies first (grep `replace_dict\|replace(` in the members' files) and write one test per
location kind.

**18-S1 .. 18-S6**: switch each member to the helper, one commit each: NormalizeLoopAndMapOrigin, NormalizeNegativeStride,
SplitFlatIterators, RerollUnrolledLoops, UntileLoops/UntileMaps (keep both classes: dace-tactics), ModuloBandSplit.

**18-M**: one `NormalizeIterationDomains` stage: merge the call sites `:696`, `:697`, `:734` first (adjacent), then
`:639`, `:726`, `:303`, `:791`, `:963` one per commit with ault check. Tests in every ticket:
`grep -rln NormalizeLoopAndMapOrigin tests` (11 files), `canonicalize_untile_loops_test.py`, `untile_maps_test.py`,
`canonicalize_reroll_unrolled_test.py`, `split_flat_iterators_test.py`, `parallelization_prep_test.py`.

## Done when

One `NormalizeIterationDomains` implementation owns the shared domain rewrites. Timed single-member stages remain
where their consumers require them: early negative-stride normalization before simplification, reroll immediately
before/after distribution, modulo-band segmentation before the first lift, and map untiling after fusion.
`NormalizeLoopsAndMaps`/`NormalizeStridedMaps` remain the separate unit-stride normal form used by fusion alignment
and vectorization. Combining these distinct modes into one stage would not remove duplicate implementations and is
therefore not an acceptance criterion. `MapToForLoop` is explicitly retained per the 18-A Ault census above (62.6%
of lowered maps stay loops on the production sweep). Final sweep: same maps after canonicalize per kernel, equal
outputs, canonicalize time no worse.
