# Canonicalization Design Document

Canonicalization rewrites an SDFG into the Canonical Parallel Form (CPF): one shape per computation, every proven
parallel axis a map, every computation the pipeline recognizes a library node, and every remaining loop sequential
for a recorded reason. This document fixes the rules every canonicalization pass follows. The user guide is
`doc/sdfg/canonicalize.rst`, and the pipeline is `dace/transformation/passes/canonicalize/pipeline.py`.

## 1. Program model

The pipeline normalizes first and parallelizes second. Before any parallelism is derived, the program is a set of
maximally distributed sequential loop nests.

1. **Ingest** raises control flow to regions, converts counted while loops to for loops, and settles one spelling
   for integer division, views and constants.
2. **Normalize statements** lowers maps to loops, one loop per dimension. Three kinds of map stay whole, because no
   proof on the loop could rebuild them (`proven_beyond_loops`): a map whose range is read from data, a map that
   scatters a reduction through a computed index, and a map that reduces at its exit. Loop distribution is maximal, so each
   loop nest holds one statement or one strongly connected group of statements. Rerolling, untiling, unrolling and
   perfect nesting bring each nest to one shape. Scalars and arrays are privatized before their guards are normalized
   and nested, because a guard may otherwise keep one storage shared across unrelated uses.
3. **Lift semantics** recognizes library operators (contractions, reductions, scans) on the
   normalized loop nests. A recognizer matches loops and maps alike.
4. **Derive parallelism** turns each loop that is proven independent into a map. The lift in ParallelizeLoops is the
   only map maker, with one configuration for every call. Loops that are parallel only under a premise are versioned
   on it. A loop that updates in place has two parallel forms, and ParallelizeLoops picks: a plain map behind a cheap
   run-time check when a premise gives one, else a map that reduces.
5. **Recompose** fuses maximally. Partial fusion moves a map's summed-only axes innermost, so the shared outer axes
   fuse.
6. **Finish** removes dead stores, hoists map-invariant guards and records each loop's reason. Last, the contiguous
   maps that only copy or zero-fill lift to Copy/Fill library nodes.

## 2. Symbols and scalars

A name is a symbol if and only if it is structural, that is, it decides which data is touched or how much of it.
A name is structural when it appears in one of these places:

1. a data descriptor: a shape, stride, offset or total size;
2. an iteration space: a loop's variable, init, condition or update, or a map range (dynamic range inputs included);
3. a data access: a memlet subset or volume, a tasklet's subscript of a connector (`A[k]`), or a subscript in an
   interstate edge or in a loop or branch condition (`if A[k] > 0` makes `k` structural);
4. a binding the callee evaluates as a symbol: a nested SDFG's symbol mapping whose inner name is structural in the
   nested SDFG (a data-only inner name passes as a scalar connector), or a library node property the callee reads as a
   symbol (a runtime coefficient, such as a BLAS `alpha` or `beta`, is data wired by a scalar connector).

An assignment to a structural name does not make the names its value reads structural: a scalar or a data read can be
assigned to a symbol (`k = a[0]; j = k + 1` leaves `k` data when `k` itself indexes nothing). Two cases are the index
itself under another name:

- a bare copy: `j = k` with `j` structural makes `k` structural, because the frontend binds an index scalar that way;
- a scalar that holds no data: an argument never written, or a value computed from symbols alone
  (`t = i + W; n = min(t, N)` with `n` a loop bound). Promotion makes it a symbol and propagation folds it away.

Every other name is a transient scalar: a value read only as data. Free symbols of the program's signature (`N`) keep
their form, because only names the SDFG assigns are candidates.

| Program | Name | Form | Why |
|---|---|---|---|
| `for i in range(N): b[i] = ...` | `i`, `N` | symbol | iteration space and index |
| `b[j] = x; j = j + 1` | `j` | symbol | index of a store (compaction) |
| `idx = col[k]; y[idx] += v` | `idx` | symbol | read from data, used as an index |
| `n = ptr[i + 1]; for k in range(ptr[i], n)` | `n` | symbol | loop bound |
| `k = k + 1`, later `out = k` | `k` | scalar | read only as data; its update is a reduction |
| `s = s + a[i]` | `s` | scalar | a sum |
| `m = a[i]; if m > 0: ...` | `m` | scalar | a data guard; if-conversion turns the branch into a select |

A branch condition does not make a name structural. Only a subscript does: `if m > 0` reads `m` as data, while
`if A[m] > 0` uses `m` to select an element. A loop condition is different: it bounds an iteration space (rule 2).

The rule follows from what each form is for. A symbol is what memlets, dependence tests and code generation turn into
addresses and trip counts. A value written as a symbol is hidden from dataflow: it lives on interstate edges, so a
loop that updates it stays a loop and its update cannot become a reduction or a select. A data access written with a
scalar is opaque to dependence tests, so the loop cannot be proven parallel.

Boolean symbols are the one exception. A symbol that is declared `bool`, or that is only assigned comparisons and other
boolean values, stays a symbol although it is structural nowhere. It is a branch condition under a name: the passes that
hoist, merge and fuse guards read conditions from interstate edges.

Promotion makes a scalar a symbol only when it is structural, and demotion makes a symbol a scalar only when it is
not. Both ask one predicate (`structural_symbols`, and `structural_scalars` for the scalar side, in
`normalization/demote_non_structural_symbols.py`), so a name never moves back and forth between the two forms. A
recognizer matches the form its subject has.

A symbol has a scale, `SMALL` or `DEFAULT` (KLEV against NPROMA). A proof may take every `SMALL` expression to be
much smaller (`<<`) than every `DEFAULT` one. Each order it takes is recorded as a runtime assumption, and the
compiled program checks it on every call. One function, `scale_of`, gives the scale of an expression: a linear sum of
`SMALL` symbols is `SMALL`, the same plus positive multiples of `DEFAULT` symbols is `DEFAULT`, and anything else (a
product of symbols) has no scale. A nested SDFG's symbol has the scale of the value it is mapped to, and the orders
its proofs take are checked on entry wherever the nest sits. Schedules also count a literal extent below 64 as small.

## 3. Write-conflict resolution (WCR)

- Normalization turns every `+=` and every WCR memlet of a lowered map into a plain read-modify-write update.
- One helper builds a WCR memlet (`with_wcr`), and many passes call it: the lift in ParallelizeLoops, the lifts of
  library operators for their private accumulators, and the run-time checks for their violation counts. One recognizer
  classifies an update and its operator (`AugAssignToWCR.update`).
- An update of the program becomes a WCR only in the lift of ParallelizeLoops, and only at a map boundary: the body
  writes a private scalar, and the edge from that scalar to the map exit carries the WCR
  (`body -> t -> exit -(wcr)-> X[s]`). A data-dependent scatter keeps its WCR at the write.
- A map that stays whole keeps its WCR, and the boundary helper moves it to the map boundary.

## 4. Premises

A premise is a fact about input values that a proof may use. A parallelism verdict is no premise: it is never stored,
and a pass that needs one proves it again.

- **Where they live.** Facts about symbols are in the `SymbolRepo` of the SDFG, facts about the contents of a container
  in its `PremiseRepo`. A premise holds on entry to the SDFG or inside one region, such as the arm of a run-time check.
- **Who states them.** Every premise has a source.
  - `DECLARED`: the caller, or a parallel map of the program. The caller states input contracts in one way, with members
    of `dace.PremiseKind` in `@dace.program(premises=...)`, or with `sdfg.add_premise` for a program that exists only as
    an SDFG. A `dace.map` with a plain store `X[idx[i]] = v` declares
    `idx` injective over the range of the map (`DeclareMapPremises`). A map with a write-conflict resolution, a store
    that updates what it reads, and a store under a condition declare nothing.
  - `DTYPE`: the dtype implies it: an unsigned array is nonnegative.
  - `INFERRED`: the program itself implies it, for example a transient is nonnegative because every store into it is.
  - `DERIVED`: the program implies it together with a declared premise.
  - `CHECKED`: a run-time check established it. It holds in the arm behind the check only.
- **What is trusted.** A declared premise about a container is trusted and never checked, so a wrong declaration gives
  wrong results. Facts about symbols are checked on every call, together with every relation a
  pass assumed without a proof (`runtime_assumptions`). When one fact has several sources, the first in the
  list above is kept.
- **When they end.** A premise about a container ends at the first store into the container, or into another container
  the premise names. An inferred sign holds for every store, so it survives them. A premise goes with its container and
  with the region it is scoped to.
- Hints are display text only. No pass skips a proof because of a hint or an origin mark.

## 5. Rules for every pass

1. **One canonical form per concept**, reached by normalization.
2. **One creator per construct**: one WCR helper, one map maker, one pass per kind of privatization, one versioning pass
   per premise, one helper that counts the violations of a fact at run time (`count_violations`), and one update
   classifier. Other passes call these.
3. **No ping-pong**: no pass creates a form that a later pass reverts.
4. **No preference flags**: no option that makes a pass refuse a case so a later pass sees it. Order lives in the
   pipeline, and a cost rule lives with the decision it guards.
5. **No stamps**: no attribute that records where a node came from for a later pass to trust.
6. **Remove nothing main has.** The extended branch only adds to spcl/dace main.
7. A failing test after a redesign is first read as a limit of the pass. Tests are re-pinned only with a label-free
   comparison that shows the new form is equal or better.

The kinds of privatization and their passes:

| Kind | Pass |
|---|---|
| a transient written anew before each group of reads gets a name per group | `PrivatizeScalarsAndArrays` |
| a transient that several loops, maps or branches use as scratch gets a name per owner | `SplitLocalTransients` |
| a constant element of a shared array that each iteration rewrites becomes a private scalar | `PromoteConstantIndexAccess` |
| a scratch buffer of a loop gets one more dimension, indexed by the iteration | `expand_iteration_private`, called by the lift |
| the accumulator of a reduction becomes a private scalar of the map body | `NormalizeWCR` |

## 6. Status (v1.2.0)

Implemented: maps lowered to loops before normalization, the single WCR helper and update classifier, updates that become
WCR only at the lift boundary (declared maps and lifted loops share NormalizeWCR's boundary rewrite), one
ParallelizeLoops configuration that makes the choice between a check and a reduction, PremiseRepo with the premises
parallel maps declare, no trusted hints in lowering, partial fusion, one versioning pass per premise (declared premises
trusted), the structural symbol rule including data guards, and a
Reduce that absorbs the identity store before it (`ReduceAbsorbsInit`), so maximal fusion merges it with its neighbors.
One fill and copy lift ends the pipeline.
The target specialization starts by expanding those nodes to maps, since its passes chunk, interchange and share out maps.

In progress:
- recognizers that match only symbol carriers (argmax value carriers, counters, scans, carried lifts);
- the lift inlining single-state bodies, with the symbol phase as its postcondition.
