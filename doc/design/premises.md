<!-- Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved. -->

# Premises: claims about input data and symbols

Snapshot: worktree `dace-v110-cleanup`, HEAD `1481c63755`. The working tree has `keyed_scatter.py` staged for deletion. Its lines are cited as `HEAD:` paths and are marked "deleted in working tree". Paths are relative to the repository root.

## 1. What a premise is

A premise is a claim about input data or symbols that a rewrite may rely on. It has exactly one of three sources:

| Source | Who establishes it | Where it holds | Example |
|---|---|---|---|
| `INFERRED` | a static analysis proves it from the program | from the block that establishes it on | `t = x * x` is nonnegative; an unsigned array is nonnegative |
| `DECLARED` | the user states it (`facts=`, `premises=`, `add_data_assumption`, `set_symbol_assumptions`) | on SDFG entry, until a block writes the container | `perm` is a permutation of `0..N-1` |
| `CHECKED` | a run-time test the compiler inserted (`specialize_loop_under_condition`) | inside the fast arm of that test only | `col` injective per row, tested once before the loop |

A rewrite asks one question, "does premise P hold here?", and never cares which source answers it. The source only
decides the cost: INFERRED and DECLARED are free, CHECKED costs a hoisted test, and a CHECKED premise can be the
answer only inside its arm.

There are two families.

* Symbol premises. A sign predicate, a scale, or a relation between symbols. Kinds: `Predicate` (5), `Scale` (2), `RelationKind` (6) in `dace/symbolic_facts.py:17-57`.
* Data premises. A property of the contents of one container. Kinds: `PremiseKind` (16 members) in `dace/symbolic_facts.py`. A data premise is a `Premise` dataclass with fields `kind`, `lo`, `hi`, `sentinel`, `segments`, `width`, `partners`, `grid`, plus `source` (a `PremiseSource`: `DECLARED`, `INFERRED`, or `CHECKED`) and `origin` (the blocks or reason establishing an inferred premise). `source` and `origin` do not take part in equality.

The code identifiers are `Premise`, `PremiseKind`, `PremiseSource`, `facts=`, `data_facts_at`; `array_facts.Fact` is a `(container, Premise)` pair alias. The prose name for the concept is "premise".

Where premises are stored:

* Symbol premises live in the `SymbolRepo` of the SDFG: `params.predicates`, `params.relations`, `small`, `runtime_assumptions` (`dace/sdfg/symbol_repo.py:255-272`).
* DECLARED data premises live in `SymbolRepo.data`, a map from container name to an ordered set of `Premise` (`dace/sdfg/symbol_repo.py:272-290`). They hold on entry to the SDFG only. `SymbolResolver.data_facts_at` returns them at a block while no earlier block writes the container, and it translates them into nested SDFGs (`dace/sdfg/state.py:3961-4000`).
* INFERRED data premises for containers the program writes are either recorded in `SymbolRepo.data` by `InferPremises` (inferred signs, and `NONNEGATIVE` for unsigned arguments) or computed on demand. `array_facts.facts_at` computes them on demand as `Premise` with `source=INFERRED` (`dace/transformation/passes/analysis/array_facts.py`) and appends the declared ones with `declared_facts`.
* CHECKED data premises are recorded on the fast arm by `specialize_loop_under_condition`: `source=CHECKED` claims established by the run-time test are visible inside that arm only, so a nested pass sees them and does not test them again.

How to declare a premise:

```python
# Data premise, on an SDFG (dace/sdfg/sdfg.py:1427). Raises if the premise cannot hold for the container.
sdfg.add_data_assumption("idx", symbolic.Premise(symbolic.PremiseKind.NONNEGATIVE))
sdfg.add_data_assumption("perm", symbolic.permutation(0, N - 1))

# Data premise, on a program (dace/frontend/python/interface.py:41, parser.py:218)
@dace.program(facts={"perm": [permutation(0, M - 1), Premise(PremiseKind.NONNEGATIVE)]})

# Premise by name, on a program (dace/premises/spec.py:226, interface.py:42)
@dace.program(premises={"col": [{"segment_injective": {"segments": "row_ptr"}}], "relations": ["N % 64 == 0"]})

# Symbol premises (dace/sdfg/sdfg.py:1403-1425)
sdfg.set_symbol_scale("K", symbolic.Scale.SMALL)
sdfg.set_symbol_assumptions("N", frozenset({symbolic.Predicate.POSITIVE}))
sdfg.add_symbol_relation(symbolic.Relation(symbolic.RelationKind.LE, K, N))
```

`@dace.program(facts=...)` calls `register_data_facts` (`dace/frontend/python/parser.py:218-234`), which calls `add_data_assumption` per premise. The special key `"level_schedule"` expands to two `LEVEL_SCHEDULE` premises (`parser.py:227-231`). `add_array(..., assumptions=...)` also declares premises (`dace/sdfg/sdfg.py:2690-2691`).

A second front door is the premise registry (`dace/premises/`). A premise kind has a name, a prompt sentence, a host-side check `holds`, an optional `shape` for generating inputs, and an optional `assume` that records `Premise`s on the SDFG (`dace/premises/spec.py:98-114`). The parser runs `premise_spec.assume` after `register_data_facts` (`parser.py:1146-1147`). The built-in kinds are in `dace/premises/builtin.py:25-37`. Section 4 lists their mapping to `PremiseKind` members.

Validation. `check_data_fact` rejects a premise that cannot hold for the container, for example a rank-2 container for a kind that needs rank 1 (`dace/sdfg/sdfg.py:1448-1505`). `SymbolRepo.validate` repeats the shape rules (`dace/sdfg/symbol_repo.py:467-510`).

How proofs read the premises. Symbol premises become a `Facts` object, which `symbolic.ask`, `holds`, `provably_*` read (`dace/symbolic_facts.py:253-409`, `:902-1036`). Data premises become z3 axioms over the array reads of a dependence query (`array_facts.fact_axioms`, `array_facts.py:1556-1627`, and `smt_dependence.declared_element_terms`, `smt_dependence.py:900-940`).

Run-time checks. Symbol premises are checked on every call by the generated `__dace_check_assumptions_<name>` (`dace/sdfg/symbol_repo.py:563-610`, `dace/codegen/targets/framecode.py:516-529`). Data premises are never checked by generated entry code. A pass that needs a data premise either trusts the declaration or versions the loop on a check it builds itself with `specialize_loop_under_condition` (`dace/transformation/passes/loop_specialization.py:269-431`): `if check: parallel else: original loop`, with the tested claim recorded as a `CHECKED` premise on the fast arm. The config key `optimizer.canonicalization.guards` (default true, `dace/config_schema.yml:144`) turns the versioning off. The host-side `premises.check` (`dace/premises/spec.py:178`) has no caller in `dace/`. Only `tests/premises/premises_test.py:48` calls it.

## 2. Data premise kinds

Notation. "Declared by" lists code that creates the premise from a user request. "Inferred by" lists analyses that create the same kind for containers the program writes. "Consumed by" lists passes that read it.

Producers common to every kind: `sdfg.add_data_assumption` (`sdfg.py:1427`), `sdfg.set_data_assumptions` (`sdfg.py:1437`), `add_array(assumptions=)` (`sdfg.py:2690`), `@dace.program(facts=)` (`parser.py:218`). Not repeated below.

### INJECTIVE

* Meaning. The entries other than `sentinel` are pairwise distinct and lie in `[lo, hi]` (`symbolic_facts.py:63-65`). Example: `perm = [2, 0, 1]` is injective with `lo=0, hi=2`. `permutation(lo, hi)` builds one without sentinel (`symbolic_facts.py:189`).
* Declared by. Premise `injective` (`builtin.py:180-192`) and premise `permutation` (`builtin.py:193-210`, adds `[0, N-1]`). The bench maps `PERMUTATION` and `INJECTIVE` to it (`hpcagent_bench/array_facts.py:92-96`).
* Inferred by. `injective_fact`: a scatter of distinct iteration values after a constant fill, with the fill as sentinel (`array_facts.py:346-366`). `row_copy_fact`: a whole copy of one row of a `ROW_INJECTIVE` input (`array_facts.py:426-435`).
* Consumed by.
  * `array_facts.fact_axioms` adds `x != y => A[x] != A[y]` and the range axiom (`array_facts.py:1613-1621`).
  * `smt_dependence.declared_element_terms` does the same for witness search (`smt_dependence.py:918-929`).
  * `wcr_conversion.injective_entries` answers whether a gather index is injective, which lets a WCR drop (`wcr_conversion.py:378-385`). Callers: `wcr_conversion.py:167`, `:404`, `move_if_into_loop.py:104`, `owner_axes.py:140`, `:173`.
  * `narrow_index_arrays.bounded_by_premise` reads `lo, hi` to narrow an index array to int32 (`narrow_index_arrays.py:41-50`).
  * `equality_guarded_axis.bounded_within` reads `lo, hi` (`equality_guarded_axis.py:101-110`).
  * `check_data_fact` rejects a sentinel-free premise whose range is smaller than the extent (`sdfg.py:1495-1505`).
* Run-time check. With no declared premise, `ScatterToGuardedMaps` versions each scatter loop on a duplicate count of the index array, built from a sort plus a duplicate count, so O(n log n) (`guarded_scatter.py:92-110`, contract "permutation or abort" with `emit_unparallelized_else_branch` off). It is a check of the same property, but it does not produce an `INJECTIVE` premise for later passes.
* Declared today. Bench: yes (`INJECTIVE`, `PERMUTATION`).

### NONDECREASING

* Meaning. `A[x] <= A[y]` for `lo <= x <= y <= hi` (`symbolic_facts.py:66-67`). Example: CSR row pointers `[0, 2, 2, 5]` with `lo=0, hi=3`.
* Declared by. Premise `nondecreasing` and `nondecreasing_last_axis` (`builtin.py:129-166`). Only rank 1 is stated to DaCe (`builtin.py:132`). Bench maps `NONDECREASING` and `NONDECREASING_LAST_AXIS` (`hpcagent_bench/array_facts.py:97-101`). Premise `segment_injective` does not declare it. A CSR pair needs two premises.
* Inferred by. `scan_fact` (prefix max or prefix sum of nonnegative values, `array_facts.py:509-532`), `copied_nondecreasing` (`:650-688`), `nondecreasing_fact` (`:691-745`).
* Consumed by.
  * `fact_axioms` (`array_facts.py:1623`) and `declared_element_terms` (`smt_dependence.py:930-940`).
  * `wcr_conversion` takes the ragged segment `[T[e], T[e+1])` as a bound on the store row (`wcr_conversion.py:211-215`).
  * `segment_confined_loops.declared_monotone` skips the run-time monotone check for a declared pointer (`segment_confined_loops.py:559-571`).
  * Keyed scatter turned sorted keys into a segmented reduction (`HEAD:.../contracts/keyed_scatter.py:139-141`, deleted in working tree).
* Run-time check. `nondecreasing_check` counts descents `p[c+1] < p[c]` in one parallel pass, O(n), hoisted out of loops that leave the pointer unchanged (`under_constraint.py:684-722`). Used by `segment_confined_loops.py:733` and keyed scatter.
* Declared today. Bench: yes.

### NONNEGATIVE

* Meaning. Every entry is `>= 0` (`symbolic_facts.py:68-69`). Example: `[0, 3, 7]`. Any rank.
* Declared by. Premise `nonnegative` (`builtin.py:112-124`, symbol or array). Bench: `NONNEGATIVE` (`hpcagent_bench/array_facts.py:101-103`, the `else` branch).
* Inferred by. `nonnegative_containers`, for transients and symbols whose every store is provably nonnegative, added in `facts_at` (`array_facts.py:928-1002`, `:1210-1212`). `InferSignFacts` records `NONNEGATIVE` with `source=INFERRED` for values the program computes (clips at zero, squares).
* Consumed by.
  * `fact_axioms` (`array_facts.py:1609`), `element_range` (`smt_dependence.py:878`).
  * `SignPremises.declared` folds `abs`, `max(c, x)`, `min(c, x)` and sign tests in tasklets (`sign_premises.py:167-180`).
  * `scan_fact` accepts a prefix sum only over nonnegative input (`array_facts.py:522`).
* Run-time check. None for the data premise.
* Declared today. Bench: yes.

### POSITIVE

* Meaning. Every entry is `> 0` (`symbolic_facts.py:102-103`).
* Declared by. Premise `positive` (`builtin.py:102-111`). Nothing in the bench or in `dace/` declares it for an array.
* Inferred by. Nothing records `POSITIVE`; `InferSignFacts` records only `NONNEGATIVE` for values the program computes.
* Consumed by. `element_range` (`smt_dependence.py:880`, bound `>= 1`) and `SignPremises.declared` (`sign_premises.py:175-178`, also a `BOUNDED` with `lo > 0`). `fact_axioms` has no `POSITIVE` branch, so the dependence solver ignores it (`array_facts.py:1609-1627`).
* Run-time check. None.
* Declared today. Never declared.

### BOUNDED

* Meaning. Every entry lies in `[lo, hi]`, an open side is `None` (`symbolic_facts.py:73-74`). Example: an index array with `lo=0, hi=N-1`.
* Declared by. Premise `bounded` (`builtin.py:212-237`).
* Inferred by. `bounded_facts`, for one-dimensional integer transients with bounded stores (`array_facts.py:1154-1184`).
* Consumed by. `fact_axioms` (`array_facts.py:1611`), `element_range` (`smt_dependence.py:882-897`), `SignPremises.declared` (`sign_premises.py:175-178`), `narrow_index_arrays` (`:42`), `equality_guarded_axis` (`:102`).
* Run-time check. None.
* Declared today. Never declared.

### SEGMENT_INJECTIVE

* Meaning. Entries are pairwise distinct inside each segment `[segments[r], segments[r+1])` (`symbolic_facts.py:70-72`). Example: CSR `indices` with `indptr=[0,2,2,5]` and `indices=[1,4, 0,3,2]`.
* Declared by. Premise `segment_injective` (`builtin.py:239-262`). The bench has a `csr` group, see Gaps.
* Inferred by. Nothing.
* Consumed by. `fact_axioms` only (`array_facts.py:1581-1593`). Instances grow with rows times index pairs.
* Run-time check. None for the premise itself.
* Declared today. Not declared as a premise. The bench emits a key `"csr"` that this tree's `register_data_facts` does not handle (Gaps item 7).

### COLOR_INJECTIVE

* Meaning. Entries are pairwise distinct among positions where the container `segments` (a nonnegative coloring of the same shape) holds one value (`symbolic_facts.py:75-77`). Example: FEM assembly with `key=[0,1,0]` and `color=[0,0,1]`.
* Declared by. Nothing in `dace/` or the bench. Tests only (`tests/codegen/cpf/test_keyed_scatter.py:87`, deleted in working tree).
* Consumed by. Keyed scatter `declared_premise` (`HEAD:.../keyed_scatter.py:134-137`), deleted in working tree. After that deletion nothing consumes it. It remains in `check_data_fact` (`sdfg.py:1489`) and `text` (`symbolic_facts.py:160`).
* Run-time check. At HEAD, an O(n) tag-array `ScatterConflictCheck` (`HEAD:.../keyed_scatter.py:279-282`). Gone with the file.
* Declared today. Never declared.

### LEVEL_SCHEDULE

* Meaning. Half of a valid level schedule, declared on two containers. On the row order `Q` with `segments` the level pointers `P`, level `l` holds rows `Q[P[l]..P[l+1]]`, none twice. On the column indices `J` with `segments` the row pointers `R`, every nonzero `(i, j)`, `j != i` has `level(j) < level(i)` (`symbolic_facts.py:78-82`).
* Declared by. `facts={"level_schedule": (row_ptr, col_idx, order, level_ptr)}` (`parser.py:227-231`). Nothing in the bench.
* Consumed by. `level_scheduled_loops.declared` (`level_scheduled_loops.py:239-249`). It demands that exactly two such premises exist in the program.
* Run-time check. Without a declaration, `add_level_check`: an O(levels) cost cut-off, then an O(nnz) validity check (`level_scheduled_loops.py:270-282`). A failure runs the sequential arm.
* Declared today. Never declared.

### ROW_INJECTIVE

* Meaning. Any rank. Entries are pairwise distinct inside each row along the last axis. Rows may share values (`symbolic_facts.py:84-85`). Example: `[[0,1],[1,0]]`.
* Declared by. Nothing in `dace/` or the bench. Tests only (`tests/passes/row_injective_facts_test.py:17`).
* Consumed by. `fact_axioms` via `row_injective_axioms` (`array_facts.py:1575-1577`, `:1630-1645`). `row_copy_fact` requires it on the source (`array_facts.py:433`).
* Run-time check. `ScatterToGuardedMaps` checks every row of a two-dimensional input once at entry, O(rows x cols), for a copy of one row (`guarded_scatter.py:238-239`, `row_guard_source` `:1907`). It does not record the premise.
* Declared today. Never declared.

### DISJOINT_SEGMENTS

* Meaning. Segments `[A[x], A[x]+width)` for `lo <= x <= hi` ascend without overlap: `A[x]+width <= A[y]` for `x < y` (`symbolic_facts.py:86-88`). Example: `A=[0,4,8]`, `width=4`.
* Declared by. `disjoint_segments()` helper (`symbolic_facts.py:194`). No production caller. Passes copy a declared premise into nested SDFGs (`disjoint_segments.py:90-102`).
* Inferred by. `segments_fact` from a running sum of widths (`array_facts.py:748-807`), `checked_fact` and `flag_fact` after a `GuardDisjointSegments` check (`:810-858`), `segment_hypotheses` as a hypothesis the solver proves under (`:1519-1553`).
* Consumed by. `fact_axioms` (`array_facts.py:1625`), `wcr_conversion` (`:209-210`, the width bounds the store row), `GuardDisjointSegments` (`disjoint_segments.py`).
* Run-time check. `add_segment_check`: one parallel pass counting pairs with `T[x+1] < T[x] + W`, O(len(T)) (`disjoint_segments.py:54-75`). The footprints case, `GuardDisjointSegments(footprints=True)`, is O(1) (`disjoint_segments.py:268`).
* Declared today. Never declared. Only derived and checked.

### SYMMETRIC_ADJACENCY

* Meaning. A neighbour table `A` of shape `(degree, *entities)`. Slot `k` of entity `e` names `A[k, e]`, and `e` lists `f` as often as `f` lists `e`. `segments` names the block table for a blocked set (`symbolic_facts.py:89-92`). Example: a ring `A=[[1,2,0],[2,0,1]]` is not symmetric as written, `A=[[1,0]]` is.
* Declared by. Tests only (`tests/passes/symmetric_scatter_to_gather_test.py:25`).
* Consumed by. `symmetric_gather.declared` (`symmetric_gather.py:268-275`).
* Run-time check. One parallel pass, O(entities x degree^2): every entry in range and each pair listed as often in both directions (`symmetric_gather.py:432`, docstring `:15`).
* Declared today. Never declared.

### COLUMN_INJECTIVE

* Meaning. Rank 2. Entries are pairwise distinct inside each column along the first axis (`symbolic_facts.py:93-95`). Example: LULESH corner node lists.
* Declared by. Tests only (`tests/passes/column_injective_facts_test.py:19`). A pass declares it inside a nested SDFG after its own check (`injective_columns.py:238-240`).
* Consumed by. `fact_axioms` via `column_injective_axioms` (`array_facts.py:1578`, `:1648-1663`), `wcr_conversion.column_injective` (`wcr_conversion.py:368-374`, callers `:330`, `:350`), `injective_columns` (`:215`).
* Run-time check. `increasing_columns_check`: one pass finds each column strictly increasing, O(n), hoisted (`injective_columns.py:93-112`). This is stronger than injective.
* Declared today. Never declared.

### HERMITIAN

* Meaning. `partners=(plus, minus)` are index arrays into a C-order grid `grid`. `plus` is injective, `minus[i]` is the grid point of `-plus[i]`, and where the images meet every row of `A` is real. Scattering through both gives a conjugate-symmetric grid whose inverse FFT is real (`symbolic_facts.py:96-101`).
* Declared by. Tests only (`tests/passes/canonicalize/conjugate_symmetric_fft_test.py:87`).
* Consumed by. `hermitian.declared_premises` (`hermitian.py:388-395`), read by the FFT lowering's ingest hook and vendor expansion. The nesting translation drops it for a nested SDFG (`state.py:3989-3990`).
* Run-time check. `add_check` counts violations, each count O(n) in the containers read (`hermitian.py:410-413`).
* Declared today. Never declared.

### UNIQUE_PAIRS

* Meaning. The pairs `(A[x], B[x])`, `B` named by `segments`, are pairwise distinct (a COO list after `sum_duplicates`) (`symbolic_facts.py:104-106`).
* Declared by. Nothing in `dace/` or the bench. One test builds it (`tests/passes/graph_premise_facts_test.py:67`).
* Consumed by. `fact_axioms` only (`array_facts.py:1594-1606`).
* Run-time check. None.
* Declared today. Never declared. No producer and no check.

### SYMMETRIC_LAST_TWO_AXES

* Meaning. Rank 2 or more. `A[..., p, q] == A[..., q, p]` (`symbolic_facts.py:107-108`). Example: QE pair index `ijtoh`.
* Declared by. Tests only (`tests/passes/symmetric_pair_fold_test.py:17`).
* Consumed by. `symmetric_pair_fold` (`symmetric_pair_fold.py:947-950`). `check_data_fact` rejects provably unequal last two extents (`sdfg.py:1479-1484`).
* Run-time check. `add_symmetry_check`: one parallel pass at entry, O(size of table), versions the whole nest (`symmetric_pair_fold.py:846-856`, `:957-962`).
* Declared today. Never declared.

### ZERO_TAIL

* Meaning. Along the last axis, within `[lo, hi]`, the zero entries form a suffix: `A[.., x] == 0` implies `A[.., y] == 0` for `x <= y` (`symbolic_facts.py:109-112`). Example: band occupations `[0.9, 0.4, 0, 0]`.
* Declared by. Tests only (`tests/passes/canonicalize/zero_tail_loop_bound_test.py:23`).
* Consumed by. `zero_tail_loop_bound.premise` (`zero_tail_loop_bound.py:506-516`) and the pass gate (`:598-606`), which skips the whole pass when no premise exists.
* Run-time check. `zero_tail_check`: O(n) count of positions where a zero is followed by a nonzero (`zero_tail_loop_bound.py:548-565`).
* Declared today. Never declared.

## 3. Symbol facts

### Sign predicates (`Predicate`, `symbolic_facts.py:17-24`)

* Meaning. A sign fact about one symbol: `POSITIVE`, `NONNEGATIVE`, `NEGATIVE`, `NONPOSITIVE`, `NONZERO`. Stored in `params.predicates` and turned into relations by `predicate_relation` (`symbolic_facts.py:212-223`).
* Declared by.
  * `SymbolRepo.set_predicates` (`symbol_repo.py:369`) through `sdfg.set_symbol_assumptions` (`sdfg.py:1411`) and `add_symbol(predicates=)` (`sdfg.py:1357`).
  * `set_symbol_nonnegative_assumptions` marks every signed-integer symbol that the caller named with `declare_nonnegative_symbols` (`assume_symbols_nonnegative.py:94-104`, `:40`). It is called at the start of `canonicalize` (`pipeline.py:1659-1660`).
  * Unsigned dtypes give `NONNEGATIVE` for free (`symbol_repo.py:161`).
  * Descriptor extents give `NONNEGATIVE` for the symbols they use (`sdfg.py:1546-1552`).
  * Premises `positive` and `nonnegative` on a symbol add a relation instead of a predicate (`builtin.py:90-99`).
* Bench. `declare_positive` (`canonical.py:436-441`, `POSITIVE`) and `nonnegative_symbols` passed to `canonicalize(nonnegative_symbols=)` (`canonical.py:271-281`, `:458-470`).
* Consumed by. Every proof that calls `symbolic.ask` and friends. The dependence solver, `LoopToMap`, loop fusion and CPU/GPU scheduling all read `SymbolResolver.facts_at`. The assumption-guard pass reads them (`assume_symbols_nonnegative.py:162-175`).
* Run-time check. `declared_assumptions` lists the declared predicates of the symbols the program takes (`symbol_repo.py:563-585`). The generated `__dace_check_assumptions_*` tests each at call time, O(1) each, and the init returns null on failure (`framecode.py:516-529`). `AssumeSymbolConstraints` additionally prepends a guard state with an abort tasklet per assumed nonnegative symbol that sizes memory (`assume_symbols_nonnegative.py:125-243`).
* Declared today. Bench: `POSITIVE` and `NONNEGATIVE`. `NEGATIVE`, `NONPOSITIVE`, `NONZERO` are never declared by any code (Gaps item 2).

### Scale (`Scale.SMALL`, `symbolic_facts.py:27-32`)

* Meaning. Every `SMALL` symbol is much smaller than every `DEFAULT` one. A proof that relies on this records `lhs < rhs` in `runtime_assumptions`.
* Declared by. `sdfg.set_symbol_scale` (`sdfg.py:1403`), premise `small` (`builtin.py:61-85`, default bound 64), bench `declare_small` (`canonical.py:427-433`).
* Consumed by. `symbolic.is_small`, `is_small_extent`, `is_large`, `much_less`, `ask` (`symbolic_facts.py:861-927`). Schedulers call `is_small_extent` (`mark_simd_maps.py:58`, `unroll_small_maps.py:72`, `decide_cpu_parallel_axes.py:445-503`, `wavefront/skew.py:664`).
* Run-time check. Each order proven only from scales is stored in `runtime_assumptions` (`symbol_repo.py:588-595`) and checked by `__dace_check_assumptions_*` on every call, O(1) per order. `free_symbols` adds their symbols to the program parameters (`sdfg.py:2086-2088`).
* Declared today. Bench: yes (`public.scales`).

### Relations (`RelationKind`, `symbolic_facts.py:35-57`)

* Meaning. `LT`, `LE`, `EQ`, `NE`, `DIVIDES` (`lhs` divides `rhs`), `MUCH_LT` (`lhs << rhs`). Stored in `params.relations`.
* Declared by.
  * `sdfg.add_symbol_relation` (`sdfg.py:1419`).
  * Premise `relation` and `small` (`builtin.py:265-313`), including `a % b == 0` and `a << b` (`builtin.py:271-288`).
  * Frontend runtime `assert` over symbols (`newast.py:3205-3221`).
  * `DeclareInBoundsExtents`: the single-symbol lower bounds that always-executed accesses imply, only bounds above 1 (`in_bounds_facts.py:90-134`, called from `pipeline.py:1661`).
  * Schedule-tree conversion (`tree_to_sdfg.py:1412`).
* Consumed by. Same as predicates. `Facts.solve` eliminates relations into slack variables (`symbolic_facts.py:539-630`).
* Run-time check. Declared relations over symbols the program takes are checked at call time in `__dace_check_assumptions_*`, O(1) each (`symbol_repo.py:581-584`, `:601-607`). Relations that name a loop iterator are skipped (`symbol_repo.py:566-568`).
* Declared today. Bench: no relation is declared. `SMALL` also adds `s < 64` via the premise path only.

## 4. Premise registry names to premise kinds

| Premise name | Subject | Premise it declares | `dace/premises/builtin.py` |
| --- | --- | --- | --- |
| `small` | symbol | `Scale.SMALL` plus `s < 64` | `:61-85` |
| `positive` | symbol or array | `0 < s` or `POSITIVE` | `:102-111` |
| `nonnegative` | symbol or array | `0 <= s` or `NONNEGATIVE` | `:112-124` |
| `nondecreasing` | array | `NONDECREASING` over `[0, N-1]` (rank 1 only) | `:145-155` |
| `nondecreasing_last_axis` | array | `NONDECREASING` for rank 1, nothing for higher rank | `:156-166` |
| `injective` | array | `INJECTIVE` | `:180-192` |
| `permutation` | array | `INJECTIVE` with `[0, N-1]` | `:193-210` |
| `bounded` | array | `BOUNDED` | `:227-237` |
| `segment_injective` | two arrays | `SEGMENT_INJECTIVE` | `:249-262` |
| `relation` | symbols | any `Relation` | `:303-313` |

Ten premise kinds have no premise name: `COLOR_INJECTIVE`, `LEVEL_SCHEDULE`, `ROW_INJECTIVE`, `DISJOINT_SEGMENTS`, `SYMMETRIC_ADJACENCY`, `COLUMN_INJECTIVE`, `HERMITIAN`, `UNIQUE_PAIRS`, `SYMMETRIC_LAST_TWO_AXES`, `ZERO_TAIL`. Only `facts=` can state them. Only `level_schedule` has a shortcut key.

## 5. Summary table

"Check" is the cost of a run-time check that a pass builds. "none" means no check exists in the tree. "Bench" is what `hpcagent_bench/array_facts.py` and `cpf/canonical.py` declare.

| Kind | Declared by | Consumed by | Run-time check | Bench |
| --- | --- | --- | --- | --- |
| INJECTIVE | premises `injective`, `permutation`, `facts=` | `fact_axioms`, `declared_element_terms`, `wcr_conversion`, `owner_axes`, `move_if_into_loop`, `narrow_index_arrays`, `equality_guarded_axis` | sort + duplicate count, O(n log n), `guarded_scatter` | yes |
| NONDECREASING | premises `nondecreasing*`, `facts=` | `fact_axioms`, `declared_element_terms`, `wcr_conversion`, `segment_confined_loops`, keyed scatter (deleted) | descent count, O(n) | yes |
| NONNEGATIVE | premise `nonnegative`, `facts=` | `fact_axioms`, `element_range`, `SignPremises`, `scan_fact` | none | yes |
| POSITIVE | premise `positive`, `facts=` | `element_range`, `SignPremises` | none | never |
| BOUNDED | premise `bounded`, `facts=` | `fact_axioms`, `element_range`, `SignPremises`, `narrow_index_arrays`, `equality_guarded_axis` | none | never |
| SEGMENT_INJECTIVE | premise `segment_injective`, `facts=` | `fact_axioms` | none | never as a premise (`csr` key mismatch) |
| COLOR_INJECTIVE | `facts=` only | keyed scatter (deleted in working tree) | O(n) tag array (deleted) | never |
| LEVEL_SCHEDULE | `facts={"level_schedule"}` | `level_scheduled_loops` | O(levels) then O(nnz) | never |
| ROW_INJECTIVE | `facts=` only | `fact_axioms`, `row_copy_fact` | O(rows x cols) for the row-copy case only | never |
| DISJOINT_SEGMENTS | `facts=` only, inferred | `fact_axioms`, `wcr_conversion`, `GuardDisjointSegments` | O(n), O(1) for footprints | never |
| SYMMETRIC_ADJACENCY | `facts=` only | `symmetric_gather` | O(entities x degree^2) | never |
| COLUMN_INJECTIVE | `facts=` only | `fact_axioms`, `wcr_conversion`, `injective_columns` | O(n), checks strictly increasing | never |
| HERMITIAN | `facts=` only | `hermitian` (lowering ingest hook + expansion) | O(n) per count | never |
| UNIQUE_PAIRS | `facts=` only | `fact_axioms` | none | never |
| SYMMETRIC_LAST_TWO_AXES | `facts=` only | `symmetric_pair_fold` | O(size of table) | never |
| ZERO_TAIL | `facts=` only | `zero_tail_loop_bound` | O(n) | never |
| Sign predicates | `set_symbol_assumptions`, `declare_nonnegative_symbols`, dtype, extents | every `ask` | O(1) per symbol per call, plus abort guard state | `POSITIVE`, `NONNEGATIVE` |
| `Scale.SMALL` | `set_symbol_scale`, premise `small` | `is_small*`, `much_less`, schedulers | O(1) per proven order per call | yes |
| Relations | `add_symbol_relation`, premises, `assert`, `DeclareInBoundsExtents` | every `ask` | O(1) per relation per call | none |

## 6. Gaps

1. Kinds with no producer in `dace/` or the bench (tests and user `facts=` only): `COLOR_INJECTIVE`, `ROW_INJECTIVE`, `SYMMETRIC_ADJACENCY`, `COLUMN_INJECTIVE`, `HERMITIAN`, `UNIQUE_PAIRS`, `SYMMETRIC_LAST_TWO_AXES`, `ZERO_TAIL`, `LEVEL_SCHEDULE`. Without a premise name, a manifest cannot request them. `POSITIVE`, `BOUNDED` and `SEGMENT_INJECTIVE` have a premise name but the bench never uses it. The bench declares only 3 of 16 premise kinds (`INJECTIVE`, `NONDECREASING`, `NONNEGATIVE`), and `PERMUTATION` is `INJECTIVE` with a range.
2. Symbol predicates `NEGATIVE`, `NONPOSITIVE`, `NONZERO` have no declarer. Passes only ask them through `predicate_relation`. `SIGN_PREDICATES` lists the first two but not `NONZERO` (`assume_symbols_nonnegative.py:19-26`).
3. Kinds with no consumer after the working-tree deletion: `COLOR_INJECTIVE`. Kinds whose only consumer is the dependence solver axioms: `SEGMENT_INJECTIVE`, `UNIQUE_PAIRS`. `UNIQUE_PAIRS` has a consumer and no producer, so the consumer is dead code today.
4. `POSITIVE` is read by `element_range` and `SignPremises`, but `fact_axioms` has no branch for it. A declared `POSITIVE` array gives the dependence solver no axiom, while `NONNEGATIVE` does (`array_facts.py:1609`).
5. Data premises have no entry check. Symbol premises have one (`__dace_check_assumptions_*`), a declared data premise that is wrong gives silent wrong results. The host check `premises.check` exists but nothing in `dace/` calls it. Only the bench checks arrays (`hpcagent_bench/array_facts.py:check`).
6. Duplicate mechanisms.
   * Sympy assumptions versus the symbol repository. `SetSymbolNonnegativeAssumptions` still says "Set the SymPy `nonnegative=True` assumption" in its docstring but writes `Predicate.NONNEGATIVE` into the repository (`assume_symbols_nonnegative.py:106-113`). `symbolic.contract_facts` builds a third copy of "every symbol is a nonnegative integer" for callers without an SDFG (`symbolic.py:5473-5495`).
   * The nonnegativity request lives twice. `declare_nonnegative_symbols` stores a frozenset in a private attribute of the root SDFG that serialization drops (`assume_symbols_nonnegative.py:28-47`), then the pass copies it into `Predicate.NONNEGATIVE`. The guard pass reads both (`:162-175`).
   * Run-time assumptions live twice. `SymbolRepo.runtime_assumptions` is serialized and checked at call time. `tracked_assumptions` (`record_assumption`, attribute `_tracked_assumptions`) feeds the abort guard state (`dace/transformation/tracked_assumptions.py:9-30`, `assume_symbols_nonnegative.py:164-203`).
   * Two ways to state sign facts on arrays and symbols: `facts=` and `premises=`. `nondecreasing_last_axis` declares nothing for rank above 1 (`builtin.py:129-134`).
   * `SignPremises`, `element_range` and `nonnegative_containers` each reimplement "which arrays are nonnegative" (`sign_premises.py:167`, `smt_dependence.py:876-897`, `array_facts.py:928`).
   * Shape rules for a premise repeat in `sdfg.check_data_fact` (`sdfg.py:1448-1505`) and `SymbolRepo.validate` (`symbol_repo.py:487-510`) with different "elementwise" tuples. The first excludes `SYMMETRIC_ADJACENCY` and the second includes it.
   * `array_facts` module docstring lists 8 kinds (`array_facts.py:5-14`), the enum has 16.
7. Bench interface mismatch. `dace_facts` returns `result["csr"] = [(indptr, indices), ...]` (`hpcagent_bench/array_facts.py:112-113`). `register_data_facts` treats every key but `"level_schedule"` as a container name (`parser.py:227-234`), and its docstring says CSR is stated with premises. Unless the pinned DaCe handles `"csr"`, this raises `KeyError` for container `csr`. The bench never uses `premises=`. The fix is to emit `NONDECREASING` on `indptr` and `SEGMENT_INJECTIVE` on `indices` through `facts=` or `premises=`.
8. Premises an analysis could infer at pipeline start, before `canonicalize` runs. Today only transients get inferred premises. Inputs get none.
   * `NONNEGATIVE` and `BOUNDED [0, extent-1]` for an index array `idx` that an always-executed access reads as `A[idx[i]]` over an in-bounds access. `DeclareInBoundsExtents` already finds in-bounds accesses with `always_runs` for symbols (`in_bounds_facts.py:90-134`) and could extend to index arrays. This holds only under the program's own no-out-of-bounds assumption.
   * `NONNEGATIVE` and `BOUNDED` from the dtype of unsigned or small-integer input arrays, as `symbol_repo.py:161` does for unsigned symbols.
   * `POSITIVE` for a symbol that is a size of a descriptor with a nonempty always-executed access (already done for lower bounds above 1 only, `in_bounds_facts.py:130-134`).
   * `SYMMETRIC_LAST_TWO_AXES` is not inferable from shape. Equal last extents are necessary, not sufficient.
   * Not inferable: `INJECTIVE`, `NONDECREASING`, `ROW_INJECTIVE`, `COLUMN_INJECTIVE`, `SEGMENT_INJECTIVE`, `UNIQUE_PAIRS`, `COLOR_INJECTIVE`, `SYMMETRIC_ADJACENCY`, `HERMITIAN`, `ZERO_TAIL`, `LEVEL_SCHEDULE` are properties of input values. Only a producer in the program (a fill, a scan, a sort) makes them derivable, and `facts_at` already covers the transient cases.
