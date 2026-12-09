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
   loop). The recognizers' `perfect_nest` already accepts maps in places (`nest_to_contraction.py` handles map nests).
3. Lower only the maps those passes would rewrite (a map whose body has a carried accumulator via WCR, or a nest a
   recognizer matches), not every map.

Target: MapToForLoop fires only where a recognizer then fires; canonicalization time drops by its share.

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

MapToForLoop fires only on maps a later recognizer uses, one domain-normalization stage, sweep: same maps after
canonicalize per kernel, equal outputs, canonicalize time lower.
