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
   `~/Work/Plans/debloat/unused.py`).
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
