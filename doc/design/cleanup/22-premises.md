<!-- Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved. -->

# 22: one premise concept, three sources

Owner ruling (12-09): "fact" folds into "premise". A premise is a claim about input data or symbols that a rewrite
may rely on. It has exactly one of three sources:

| Source | Who establishes it | Where it holds | Example |
|---|---|---|---|
| `INFERRED` | a static analysis proves it from the program | from the block that establishes it on | `t = x * x` is nonnegative; an unsigned array is nonnegative |
| `DECLARED` | the user states it (`facts=`, `premises=`, `add_data_assumption`, `set_symbol_assumptions`) | on SDFG entry, until a block writes the container | `perm` is a permutation of `0..N-1` |
| `CHECKED` | a run-time test the compiler inserted (`specialize_loop_under_condition`) | inside the fast arm of that test only | `col` injective per row, tested once before the loop |

A rewrite asks one question, "does premise P hold here?", and never cares which source answers it. The source only
decides the cost: INFERRED and DECLARED are free, CHECKED costs a hoisted test, and a CHECKED premise can be the
answer only inside its arm.

## Today: four names for one thing

All paths below are relative to the `~/Work/dace` repository root.

- `DataFactKind` (16 kinds) and `DataFact` (a `NamedTuple`: `kind`, `lo`, `hi`, `sentinel`, `segments`, `width`,
  `partners`, `grid`) in `dace/symbolic_facts.py:60-126`: the claim. Stored per container in `SymbolRepo.data`
  (`dace/sdfg/symbol_repo.py:272-290`); read at a block by `SymbolResolver.data_facts_at` (`dace/sdfg/state.py`).
  30 files name `DataFact`, 41 name `DataFactKind`.
- Symbol claims: `Predicate`, `Scale`, `RelationKind` (`dace/symbolic_facts.py:17-57`), stored in the same repo
  (`params.predicates`, `params.relations`, `small`, `runtime_assumptions`).
- `ArrayFact` in `dace/transformation/passes/analysis/array_facts.py:68`: the INFERRED claim, a second dataclass with
  its own field set plus `origin` (which blocks establish it). Computed on demand by `array_facts.facts_at`, never
  stored. `FactKind` there is an alias of `DataFactKind` (`:64`). 5 files name `ArrayFact`.
- The premise registry `dace/premises/` (`spec.py`, `builtin.py`): named, user-facing kinds with a prompt sentence, a
  host-side `holds` check and an `assume` that records `DataFact`s. This is the DECLARED front door.
- CHECKED claims are recorded nowhere: `specialize_loop_under_condition`
  (`dace/transformation/passes/loop_specialization.py:268`) builds `if check: fast else: original`, but the fast arm
  does not know what the check established, so a nested pass cannot use it and may test it again.
- `doc/design/premises.md` already says "a premise is a fact about the input data or the symbols", so the docs half
  agree; the code does not.

## Design

1. One claim type, `Premise` (today's `DataFact` plus `source` and `origin`), and one kind enum, `PremiseKind` (today's
   `DataFactKind`). `source` and `origin` do not take part in equality or hashing: the same claim from two sources is
   one premise (keep the stronger source: DECLARED over INFERRED over CHECKED).
2. `ArrayFact` goes: `array_facts.facts_at` returns `Premise`s with `source=INFERRED` and `origin` filled.
3. Every inferred premise that is valid from SDFG entry is recorded in `SymbolRepo.data` at `InferPremises` time
   (ticket 01-F does this for signs); the ones valid only from a block stay computed on demand.
4. `specialize_loop_under_condition` records the tested claim on the fast arm with `source=CHECKED`; lookups inside
   the arm see it, so nested versioning does not test it again.
5. Symbol claims (`Predicate`, `Scale`, relations) keep their types in this task: they already have one store and
   one lookup (`Facts`). Only their prose name changes.

## Tickets

Commands are in [00-agent-guide.md](00-agent-guide.md). One ticket = one commit.

**22-A (doc only)**: in `doc/design/premises.md` rewrite section 1 with the source table above, and use "premise" for
the concept everywhere in prose ("data premise", "symbol premise"); code identifiers stay as they are in this ticket.
Commit.

**22-B**: add to `dace/symbolic_facts.py`:
```python
class PremiseSource(enum.Enum):
    """Who establishes a premise; ordered from strongest to weakest."""
    DECLARED = 1
    INFERRED = 2
    CHECKED = 3
```
`DataFact` is a `NamedTuple`, so a new field changes equality. Convert it to
`@dataclass(frozen=True, slots=True)` with the same fields in the same order, then add
`source: PremiseSource = dataclasses.field(default=PremiseSource.DECLARED, compare=False)` and
`origin: str = dataclasses.field(default="", compare=False)`. Positional construction keeps working (same field
order). Search for tuple use first: `grep -rn "DataFact(" dace tests` and any `._replace(`, `._asdict(`, unpacking or
indexing of a `DataFact`; change those call sites in the same commit. Tests:
`tests/premises/premises_test.py`, `tests/passes/parallelize_loops_array_facts_test.py`,
`tests/passes/disjoint_segments_test.py`, `tests/symbolic_assumption_provenance_test.py`. Then ault tests.sbatch.
Stop if: serialization (`SymbolRepo` to/from JSON) changes output for an existing saved SDFG: report.

**22-C**: replace `ArrayFact` by `DataFact` with `source=PremiseSource.INFERRED`. `ArrayFact.array` becomes the
dict key or a separate return value at its call sites (5 files: `grep -rlw ArrayFact dace tests`); `describe()` moves to
a function. Same tests as 22-B plus `tests/passes/canonicalize/value_range_premises_test.py`. ault tests, push.

**22-D**: in `specialize_loop_under_condition`, when the caller passes the claim it tests (new optional parameter
`premise: tuple[str, DataFact] | None = None`, container name and claim), record it on the fast arm with
`source=CHECKED` so `data_facts_at` returns it for blocks inside that arm only. Pass the claim from
`parallelization/contracts/disjoint_segments.py` first. Test: a loop nest versioned twice on the same claim tests it
once (count the `ConditionalBlock`s). ault tests, push. Task 16's `Contract` rows then pass their claim the same way.

**22-E (rename)**: `DataFact` to `Premise`, `DataFactKind` to `PremiseKind`, in one commit, every file
(`grep -rlw "DataFact\|DataFactKind" dace tests doc`), no alias left behind. `dace/symbolic_facts.py` keeps its file
name (main has none of it, but the move is cosmetic: skip it). Run the files of 22-B and 22-C, then ault tests, push.
Stop if: any name is reachable from serialized SDFG JSON (grep the to/from-JSON code for the class names): report.

## Done when

One claim type with a `source`, `ArrayFact` gone, CHECKED premises visible inside their arm, "fact" no longer used
for the concept in `premises.md` or the cleanup docs, all tests green on ault.
