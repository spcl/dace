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

1. Read the task file, then [02-how-to-fuse-passes.md](02-how-to-fuse-passes.md).
2. Work in a worktree of extended: `git worktree add ~/.cache/wt-<task> origin/extended`, then copy
   `dace/external/moodycamel` (and `cub` for GPU tests) from `~/Work/dace` and remove their `.git`.
3. Local runs: one small test file at a time, `-x`, under `nice`, with `PYTHONHASHSEED=0` and the MPI env of the dace
   skill. Suites and sweeps go to ault (read `~/Work/ault-nodes.md` first; GPU on ault25 `amda100`).
4. Before every commit: `SKIP=pyright,mypy ~/Work/dace/.venv/bin/pre-commit run --files <changed files>`. Every file
   carries `# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.` (dace stays BSD-3).
5. Never weaken, skip or xfail a test. A test that asserts the SHAPE a deleted pass produced is cut to its value check
   and the commit says why. Every bug found gets a reproducer test.
6. Equivalence check for a merge: the full sweep before and after, per kernel: (a) same fires of the family, (b) same
   library nodes after canonicalize, (c) numerically equal outputs. A kernel that gains a lift is fine; one that loses a
   lift is a regression to fix before merging.
7. Commits go straight to `extended` (no PR), body with Improves / Affects / Evidence, no Claude attribution, batch
   pushes after a green ault run.
