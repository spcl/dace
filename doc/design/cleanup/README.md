<!-- Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved. -->

# Canonicalization cleanup: handoffs

Status 2026-12-09, extended at 8fe99a5296. Each file below is one task an agent can take alone. The owner rules on
scope. A task's file states the goal, the passes it touches, the design, the steps, the tests and when it is done.

| File | Task | Size |
|---|---|---|
| [01-small-items.md](01-small-items.md) | Two deletions, one unlink, one placement fix, one firing investigation, SignPremises into facts | small |
| [02-how-to-fuse-passes.md](02-how-to-fuse-passes.md) | The method every family task follows: shared analysis, one normal form, cases as data | read first |
| [10-value-forwarding.md](10-value-forwarding.md) | One reaching-write forwarder | small |
| [11-dead-stores.md](11-dead-stores.md) | One liveness analysis and one deleter | medium |
| [12-reduce.md](12-reduce.md) | One reduction recognizer (incl. argmax, find-first as variants) | large |
| [13-scan.md](13-scan.md) | One scan recognizer over a carried value | large |
| [14-contraction.md](14-contraction.md) | One einsum recognizer, specialization picks the BLAS node | large |
| [15-induction-variables.md](15-induction-variables.md) | Symbol SSA plus closed forms, one stage | medium |
| [16-premise-versioning.md](16-premise-versioning.md) | One table of (premise, check, rewrite) | large |
| [17-conditionals.md](17-conditionals.md) | If-conversion and guard motion with one invariance test | medium |
| [18-loop-shape.md](18-loop-shape.md) | One iteration-domain normal form; end the map-loop round trip | medium |
| [19-fusion-and-distribution.md](19-fusion-and-distribution.md) | One dependence test for fusion and distribution | medium |
| [20-sympy-printers.md](20-sympy-printers.md) | One SymPy printer family for C++, Python and tile DSLs | medium |
| [22-premises.md](22-premises.md) | One premise concept with three sources: inferred, declared, checked at run time | medium |
| [21-tile-backends.md](21-tile-backends.md) | Tile backend leftovers (CUDA Tile C++ placement, Triton BLAS, cuTile agreement) | medium |

Suggested order: 01, then 10 and 11 (smallest, clearest normal forms), 15, 17, 18, 19, then the three recognizers
12, 13, 14, then 16. 20 and 21 are independent of the rest.

## Owner rulings that bind every task

- Debloat rule (12-08): a pass that looks unneeded is checked statically (who produces its premise, who calls it,
  does it fire on the full sweep, which tests need it) and then deleted. No per-pass approval needed.
- Fire counts are only valid on the FULL set: `loop_level_reasoning,scientific_computing` plus the corpus. The 12-08
  sweep (job 933302) covered 80 of 446 kernels and failed on 13, among them ICON velocity, warpx esirkepov and cloudsc,
  so its zero-fire list misses passes those kernels need (FoldCombineIntoReduce serves ICON velocity,
  FillThroughCopies serves warpx esirkepov).
- Kept on purpose: ZeroTailLoopBound, SymmetricScatterToGather, EqualityGuardedAxisToIndex, ConjugateSymmetricFFT,
  UntileMaps and UntileLoops (dace-tactics needs both), WhileToFor. They move into their family, never out of the code.
- 15% rule: an optimization that is not expected to gain 15% is not implemented; correctness fixes are exempt.
- Idiom recognizers live in `dace/transformation/passes/canonicalize/idiom_recognition/`. Premises are documented in
  [../premises.md](../premises.md); every new fact kind gets a section there (meaning, producer, consumers, run-time
  check).

## Shared workflow

Agents read [00-agent-guide.md](00-agent-guide.md) (setup in `~/Work/dace`, test commands, ault commands, commit
template, code and test rules, stop rules) and then ONE ticket of one task file. Tools in [tools/](tools/):

| Tool | Use |
|---|---|
| `fire_profile.py` | counts calls, fires and seconds per pass while canonicalizing a kernel set |
| `sweep.sbatch` | the full fire sweep on ault25 (env `TREE`, `LABEL`), writes `fire-$LABEL/all.json` |
| `fire_compare.py` | base vs change sweep: exit 1 when a kernel lost a lift or newly fails |
| `tests.sbatch` | the CI test legs on base and change (env `BASE`, `NEW`, `LABEL`), prints new failures |
| `unused.py` | definitions no other code names (deletion candidates after a switch-over) |

Equivalence for a merge: full sweep before and after, per kernel (a) same family fires, (b) same library nodes after
canonicalize, (c) equal outputs. Gaining a lift is fine, losing one is a regression. Commits go straight to
`extended` (no PR), body Improves / Affects / Evidence, pushed after a green ault run.
