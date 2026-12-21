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
2. **Normalize statements** lowers every map to loops, one loop per dimension. Loop distribution is maximal, so each
   loop nest holds one statement or one strongly connected group of statements. Rerolling, untiling, unrolling and
   perfect nesting bring each nest to one shape.
3. **Lift semantics** recognizes library operators (contractions, reductions, scans) on the
   normalized loop nests. A recognizer matches loops and maps alike.
4. **Derive parallelism** turns each loop that is proven independent into a map. The lift in ParallelizeLoops is the
   only map maker. Loops that are parallel only under a premise are versioned on it.
5. **Recompose** fuses maximally. Partial fusion moves a map's summed-only axes innermost, so the shared outer axes
   fuse. Contiguous copy and zero-fill maps lift once to Copy/Fill library nodes after that fusion.
6. **Finish** removes dead stores, hoists map-invariant guards and records each loop's reason.

## 2. Symbols and scalars

A name is a symbol if and only if it is structural:

- it accesses data: a memlet subset, a tasklet subscript index, or an indirect index;
- it defines a shape, a stride or an offset of a data descriptor.

Everything else is a transient scalar: counts, sums, flags, and loop-carried values read only as data. A counter
`k = k + 1` that only a later store reads is a scalar, and its update is a reduction. A compaction index
`b[j] = x; j = j + 1` is a symbol.
A name a condition reads is not structural for that reason: a guard computed from data (`m = a[i]; if m > 0`) is a
scalar, and if-conversion turns its branch into a select.

Promotion promotes only structural scalars, and demotion demotes only non-structural symbols. Both ask one
structural predicate, so a name never moves back and forth between the two forms. A recognizer matches the form its
subject has.

## 3. Write-conflict resolution (WCR)

- Normalization turns every `+=` and every WCR memlet into a plain read-modify-write update, because every map is a
  loop at that point.
- The lift in ParallelizeLoops is the only place a WCR is made, and only at a map boundary: the body writes a private
  scalar, and the edge from that scalar to the map exit carries the WCR (`body -> t -> exit -(wcr)-> X[s]`). A
  data-dependent scatter keeps its WCR at the write.
- One helper builds a WCR memlet (`with_wcr`), and one recognizer classifies an update and its operator
  (`AugAssignToWCR.update`).
- A map the program declares keeps its WCR, and the boundary helper moves it to the map boundary.

## 4. Premises

- A fact a later pass needs is a premise in the SDFG's `PremiseRepo`, beside the `SymbolRepo`. Premises are global or
  scoped to a region. A premise about a container holds only until something writes the container.
- A user `dace.map` is a declaration: the premises it implies (a plain `X[idx[i]] = v` implies `idx` is injective
  over the range) are trusted without a run-time check.
- Derived proofs are not stored. A pass that needs a parallelism verdict proves it again.
- Hints are display text only. No pass skips a proof because of a hint or an origin mark.

## 5. Rules for every pass

1. **One canonical form per concept**, reached by normalization.
2. **One creator per construct**: one WCR maker, one map maker, one privatizer, one versioning pass per premise, and one
   update classifier. Other passes call these helpers.
3. **No ping-pong**: no pass creates a form that a later pass reverts.
4. **No preference flags**: no option that makes a pass refuse a case so a later pass sees it. Order lives in the
   pipeline, and a cost rule lives with the decision it guards.
5. **No stamps**: no attribute that records where a node came from for a later pass to trust.
6. **Remove nothing main has.** The extended branch only adds to spcl/dace main.
7. A failing test after a redesign is first read as a limit of the pass. Tests are re-pinned only with a label-free
   comparison that shows the new form is equal or better.

## 6. Status (v1.2.0)

Implemented: maps lowered to loops before normalization, the single WCR helper and update classifier, WCR only at the
lift boundary (declared maps and lifted loops share NormalizeWCR's boundary rewrite), PremiseRepo, no trusted hints in
lowering, partial fusion, one versioning pass per premise (declared premises trusted), the structural symbol rule
including data guards, and the fill and copy lift running once after fusion.

In progress:
- recognizers that match only symbol carriers (argmax value carriers, counters, scans, carried lifts);
- one ParallelizeLoops configuration and one privatizer;
- the lift inlining single-state bodies, with the symbol phase as its postcondition;
- a Reduce absorbing the identity store before it, so maximal fusion can merge it with its neighbors.
