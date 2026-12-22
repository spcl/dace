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

- Normalization turns every `+=` and every WCR memlet into a plain read-modify-write update, because every map is a
  loop at that point.
- The lift in ParallelizeLoops is the only place a WCR is made, and only at a map boundary: the body writes a private
  scalar, and the edge from that scalar to the map exit carries the WCR (`body -> t -> exit -(wcr)-> X[s]`). A
  data-dependent scatter keeps its WCR at the write.
- One helper builds a WCR memlet (`with_wcr`), and one recognizer classifies an update and its operator
  (`AugAssignToWCR.update`).
- A map the program declares keeps its WCR, and the boundary helper moves it to the map boundary.

## 4. Premises

- An input contract is stated in one way: `@dace.program(premises=...)`, or `sdfg.add_premise` for a program that exists
  only as an SDFG, with members of `dace.PremiseKind`. A premise of a symbol goes to the `SymbolRepo` and is checked on
  every call, together with every relation a pass assumed without a proof (`runtime_assumptions`). A premise of a
  container goes to the `PremiseRepo` and is trusted.
- A stored fact names who establishes it: the caller (`DECLARED`), a dtype (`DTYPE`), the program
  alone (`INFERRED`) or with a declared premise (`DERIVED`), or a run-time check, inside
  its branch only (`CHECKED`).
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
