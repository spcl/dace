<!-- Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved. -->

# 02: how to fuse a family of passes

Read this before any family task (10-19). It is the method; the family files only add what is specific.

## Why the families exist

Canonicalization grew one pass per kernel. Each pass re-implements the same three things: find a candidate (walk
loops or states), analyse it (accumulator, guard, affine access, liveness), and rewrite it. The 12-08 report counted
42 accumulator detectors in 25 files, 101 guard and premise helpers in 45 files, 28 affine-access helpers in 16 files
and 21 loop-carried analyses in 14 files. A family task replaces N passes by one pass with three parts:

```
analysis  ->  normal form  ->  cases (data, not code paths)
```

1. **One analysis** computes the fact every member needs, once per run, for every candidate: the carried value of a
   loop (reduce, scan), the reaching write of a read (forwarding), the liveness of an element (dead stores), the
   access functions of a nest (contraction), the dependence graph of a body (fusion, distribution).
2. **One normal form** the family rewrites INTO, stated in the module docstring as a property a test can check
   ("every reduction is a `Reduce` node with an identity and a mask", "no transient element is written that no read
   observes").
3. **Cases as data.** What distinguished the old passes becomes a row in a table: an operator, a seed kind, a
   guard kind, a premise. The rewrite is one function over the row. A new kernel adds a row, never a pass.

## Steps for a family task

1. **Inventory.** For every member: what pattern it matches (copy its docstring), its call sites in
   `canonicalize/pipeline.py` and `idiom_recognition/recognize.py`, its tests, the kernels it serves (grep commit
   messages: `git log --format=%s -- <file>` names them), and its fires on the full sweep.
2. **Write the shared analysis** in the family's module as a pure function over the SDFG that returns a dataclass
   per candidate. No rewriting. Unit-test it on the members' test programs: it must find every candidate each member
   finds today. Reuse before writing:
   - perfect nests and loop ranges: `loop_iteration_value.perfect_nest`, `loop_analysis.loop_range`,
     `idiom_recognition/candidates.py` (`candidate_loops`, `index_loops`);
   - accumulators: `loop_to_reduce.chase_forward_to_accum`, `only_read_modify_written`;
   - tasklet shape: `dace.sdfg.tasklet_utils.tasklet_assignment`, `split_statements.value_edges`;
   - zero/identity seeds: `zero_prior.py` (`ZeroStore`, `zero_before_block`);
   - scoped symbols: `passes.analysis.scopes.state_scope_symbol_tables` (once per state, never
     `symbols_defined_at` per node), `enclosing_loop_iterators`, `map_parameters_around`.
3. **Write the single rewrite** over (candidate, case row). Keep each member's refusal conditions as explicit
   predicates in one place, named after what they protect (`writes_outside_nest`, `carried_through_control_flow`).
4. **Switch over in one commit per member**: the new pass handles member X's cases, X's call site is removed, X's
   tests run unchanged through `canonicalize`. A member test that calls the old pass class directly is re-pointed at
   the new pass with the same assertions.
5. **Delete the member** once its tests pass through the new pass. Delete helpers that only it used (check with
   `doc/design/cleanup/tools/unused.py`).
6. **Equivalence sweep on ault** (full set): per kernel, same library nodes and same fire count of the family before
   and after, and equal outputs. Report gains and losses per kernel in the commit body.

## Rules

- Pass structure: a `ppl.Pass` whose `apply_pass` returns the number of rewrites or `None`; a pass that does not
  apply leaves the SDFG bit-identical (decide on the analysis, never on a deepcopy and rewrite).
- Collect scoped symbols and parent scopes once per state (dace skill, "Scope symbols are never SDFG symbols").
- `OrderedSet` or `dict`, never `set`, wherever the result is iterated. `PYTHONHASHSEED=0` on every run.
- Empty memlets are ordering edges; WCR memlets read and write. Every analysis handles both explicitly.
- No kernel names in code. A case row names the pattern, the comment may name the kernel that first showed it.
- Size target: a family module plus its analysis should be about a third of the members' summed lines. If it is not,
  the cases are still code paths; turn them into rows.

## Ticket templates (families 10-19 refer to these)

Every family file lists its tickets as `NN-A` (analysis), `NN-S<k>` (switch one member over) and `NN-D` (delete the
leftovers). Each ticket is one commit. [00-agent-guide.md](00-agent-guide.md) gives the commands.

### Template A: write the shared analysis (no rewriting)

Files: the family module named in the ticket (new), and a new test file `tests/passes/canonicalize/<module>_test.py`.

1. Create the module with the copyright header, a module docstring that states the family's normal form (copy it from
   the family file's "Normal form" section), the dataclasses the ticket names (`@dataclass(frozen=True)`, typed
   fields), and the analysis function with the ticket's signature. Skeleton:

   ```python
   # Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
   """<normal form, one paragraph>."""
   from dataclasses import dataclass

   from dace import SDFG
   from dace.sdfg.state import LoopRegion


   @dataclass(frozen=True)
   class Candidate:
       """One <thing> the family rewrites."""
       loop: LoopRegion
       container: str
       # ... the fields the ticket lists


   def analysis_name(sdfg: SDFG) -> list[Candidate]:
       """Return every candidate in ``sdfg``, in a deterministic order. Reads only."""
       found: list[Candidate] = []
       for region in sdfg.all_control_flow_regions(recursive=True):
           ...
       return found
   ```
2. Fill the function by MOVING the matching code out of the member passes the ticket names (copy now, the switch-over
   tickets delete the original). Do not invent new matching logic: if two members disagree, keep both conditions and
   write the disagreement in a comment `# member X refuses this, member Y accepts it`.
3. Tests: for every test program the ticket lists (import the `@dace.program` from the member's test file, or copy
   it), build the SDFG, run the same canonicalize prefix the member's test runs, call the analysis and assert the
   candidate the member rewrites is found with the expected fields. Add one negative test per refusal the ticket
   names. `__main__` block calls all.
4. Run the new test file and each member test file listed (they must still pass: nothing was switched yet). Commit.

Stop if: a member's test program yields no candidate (the analysis misses a case): report which program and member.

### Template S: switch member X over to the family pass

Files: the family module, `canonicalize/pipeline.py` (and `idiom_recognition/recognize.py` when X runs there), X's
test files.

1. Add X's case to the family pass as a ROW (a new enum value or table entry, plus the rewrite branch for that row if
   no existing row covers it). Move X's rewrite code; keep its refusal checks as named predicates.
2. The family pass now runs where the ticket says. Delete X's call sites in `pipeline.py` / `recognize.py` (the ticket
   gives the lines). Do not delete X's file yet.
3. X's tests: run every file from `grep -rln "\bX\b" tests`. A test that calls `X()` directly: re-point it to the
   family pass with the SAME assertions. A test that runs `canonicalize`: unchanged.
4. All those files pass: delete X's file and its import. `grep -rn "\bX\b" dace tests` shows nothing but docs.
5. Commit locally, run tests.sbatch and sweep.sbatch on ault with `--passes X,<FamilyPass>` (guide section 4). Push
   only when tests show no new failure and `fire_compare.py` exits 0.

Stop if: a test of X fails after re-pointing (X had a case the row misses: report the test), or fire_compare lists a
kernel that lost a lift.

### Template D: delete leftovers

After the last switch-over: run `python doc/design/cleanup/tools/unused.py` (or grep each helper name) and delete helpers
that only the deleted members used. Check the family's "Done when". Commit, ault tests, push.
