# Prompt for the local Claude Code session

Paste everything below the line into Claude Code, started in the root of your DaCe clone after fetching the bundle
(`git fetch /path/to/dace-fix-branches.bundle 'refs/heads/fix/*:refs/heads/fix/*' && git switch fix/integrated`).

---

You are continuing a large fix effort on DaCe pull request #2352 ("STree-based Python Frontend"): a new Python
frontend (`dace/frontend/python/nextgen`, on by default through `frontend.use_nextgen`) next to the classic one
(`newast.py`). I am the maintainer of DaCe and the author of that pull request. The branch `fix/integrated`, checked
out here, holds 22 work packages of fixes on top of the pull request's head `73d56b1f8`. They were produced and
verified in a cloud workspace and are not pushed anywhere. Two items remain before I consider this work done.

Read these first, in this order, before touching code:

1. `reports/DECISIONS.md`: my rules, by topic. They are binding and override the plan, the reports and your own
   preferences. `reports/RULINGS.md` has the same decisions in my words, in the order I gave them; read it when a rule
   is unclear.
2. `reports/HANDOFF.md`: the state of the branch, where things are, how to run the probe suite and the test suites,
   the two remaining items with their causes and acceptance criteria, and the list of known defects that are NOT part
   of this task.
3. For each item, the report it points to (`reports/wp20.md`, `reports/wp22.md`) and the code it names.

Your task: the two items under "Remaining work" in `reports/HANDOFF.md`.

1. A run-time slice check inside a loop must not prevent `LoopToMap`; SpMV must stay parallelizable. Reproduce with
   `python reports/handoff/spmv_looptomap.py`.
2. With `frontend.function_call_regions=False`, a function with a callback and a `return` inside a loop, called through
   one more function, gives wrong results. Reproduce with `python reports/handoff/fcr_false_repro.py`.

How to work:

- First make sure the environment is sound: submodules initialised, this checkout is the `dace` that Python imports,
  both reproduction scripts run and show the defect. Then run the probe suite once in strict mode and compare with
  `reports/verification/reference/probes_strict.jsonl` (the command is in the handoff). This machine differs from the
  one the reference lists come from, which had no GPU, MPI, BLAS or LAPACK: if results differ before you change
  anything, tell me what differs and take your own run as the baseline; do not start fixing unrelated differences.
- Reproduce, find the cause in the code yourself (the causes in the handoff are an agent's findings; item 2's was
  confirmed only by monkeypatching one script), write the failing regression test, then fix the cause. No fix shaped
  to one program.
- Do not edit anything that exists on `main` under `dace/transformation/`. If you conclude that the right fix for
  item 1 is in `LoopToMap` itself, or that item 2 is best fixed in shared code (`dace/sdfg/utils.py`), stop and show me
  the diff you propose and why, before applying it. Everything else in DECISIONS.md applies as well: misuse raises
  `DaceUsageError`, strict mode in tests, no new configuration entries or public API, keep the change small.
- Do not make callbacks or checks stricter to get a test to pass, and do not weaken or delete an existing test to get
  it to pass. If an existing test must change, say which and why.
- Testing: targeted tests while you work. When both items are done, run once: the probe suite (strict), and the five
  suites listed in the handoff under "How to run things", and compare the failing ids with your baseline or with
  `reports/verification/reference/*_fails.txt`. Give each long run its own build folder, or clear `.dacecache`
  between runs with different commits or frontends. Report numbers you measured, and say plainly what you did not run.
- Commit in small commits on `fix/integrated` with clear messages. Do not push, do not open or update a pull request,
  and do not rebase or merge `main`; I do that.
- Keep the records current: update the two "Open" entries in `reports/DECISIONS.md`, the "Remaining work" and
  "Verified state" sections of `reports/HANDOFF.md`, and the reference lists if your final run replaces them. If you
  find a new defect on the way, add it to the table of known defects with a minimal reproduction; do not fix it
  unless it blocks one of the two items.
- Ask me when a decision is mine: a rule in DECISIONS.md does not cover the case, two rules conflict, or a fix needs a
  change outside the frontend. Otherwise decide, and tell me what you decided.

When you are done, give me a short report: for each item the cause, the fix and its tests; the verification numbers
against the reference; files changed outside `dace/frontend`; anything you decided on my behalf; anything left.

After that I will ask you for a separate document on splitting pull request #2352 into several pull requests. Do not
start on it now.
