<!-- Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved. -->

# 00: agent guide (read first, follow exactly)

You implement ONE ticket from one task file. A ticket is one commit. Do the ticket's steps in order; do not do more.
If a step's check fails and the ticket's "Stop if" does not tell you what to do, STOP and report (section 7).

## 1. Setup (once per ticket)

Work in `~/Work/dace` (the `extended` checkout). This folder (`doc/design/cleanup/`) and its `tools/` are all you need:
every fact a ticket uses is written here, nothing outside the repository is required.

```bash
cd ~/Work/dace
git status --short            # untracked files there belong to others: never add, move or delete them
git checkout extended && git pull --ff-only origin extended
```

- One ticket at a time in `~/Work/dace`. If `git status` shows MODIFIED tracked files you did not make, another agent is
  working: stop and report.
- Stage only the files your ticket changes (`git add <files>`, never `git add -A` or `git add .` here).
- Every command below runs from `~/Work/dace`.

## 2. Run one test file locally

```bash
export PYTHONHASHSEED=0 OMP_NUM_THREADS=4 OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader,tcp PMIX_MCA_gds=hash \
       UCX_VFS_ENABLE=n HWLOC_COMPONENTS=-gl MPI4PY_RC_INITIALIZE=0 DACE_default_build_folder=$PWD/.dacecache
nice python -m pytest -x -p no:cacheprovider tests/<path>/<file>_test.py
```

- One file at a time. Never `pytest tests/` or a whole directory on the laptop (12 GB RAM). Never `-n`.
- No GPU on the laptop: GPU tests are skipped there; they run on ault (section 4).
- `python -m pytest` from `~/Work/dace` is required: it makes that checkout's `dace` the one imported.

## 3. Find things

```bash
grep -rn "class <Name>\b" dace                           # where a pass is defined
grep -rn "<Name>(" dace/transformation/passes/canonicalize/pipeline.py dace/transformation/passes/canonicalize/idiom_recognition/recognize.py   # where it runs
grep -rln "\b<Name>\b" tests                              # which tests use it
git log --format="%h %s" -- <file> | head                 # which kernels it was written for
```

## 4. Run on ault (only when the ticket says so)

ault facts you need (no other file): login `ssh ault`, account `-A g34`, work folder `/scratch/ybudanaz/cloudsc-fix`
(it holds `.venv` with dace's dependencies, `env-ci.sh`, and the clone `dace-cl14`). Node: ault25, partition
`amda100` (256 cores, 4x A100, CUDA 12.8 driver, 4 h limit); the two `.sbatch` files in `tools/` already request it
whole (`--exclusive --mem=0`). Compute nodes refuse ssh: only `sbatch`/`squeue`/`sacct` from the login node. A job of
yours that ends kills every process of yours on that node, so never run anything else on ault25 while a ticket job
runs, and never touch a job you did not submit.

Ship the commit, make two checkouts (base and change), submit:

```bash
git bundle create /tmp/<task>.bundle origin/extended..HEAD    # <task> = ticket id, e.g. 01-a
scp /tmp/<task>.bundle ault:/scratch/ybudanaz/cloudsc-fix/
ssh ault 'set -e; B=/scratch/ybudanaz/cloudsc-fix; cd $B/dace-cl14; git fetch -q origin extended; \
  git fetch -q ../<task>.bundle HEAD:<task>; \
  for t in <task>-base:origin/extended <task>-new:<task>; do n=${t%%:*}; c=${t#*:}; rm -rf $B/dace-$n; git worktree prune; \
    git worktree add -q -f --detach $B/dace-$n $c; cp -r dace/external/moodycamel $B/dace-$n/dace/external/; \
    rm -rf $B/dace-$n/dace/external/moodycamel/.git; done'
# tests, base vs change (about 1-2 h):
ssh ault 'cd /scratch/ybudanaz/cloudsc-fix && sbatch --export=ALL,BASE=$PWD/dace-<task>-base,NEW=$PWD/dace-<task>-new,LABEL=<task> dace-<task>-new/doc/design/cleanup/tools/tests.sbatch'
# fire sweep, once per side (about 1-3 h each):
ssh ault 'cd /scratch/ybudanaz/cloudsc-fix && for s in base new; do sbatch --export=ALL,TREE=$PWD/dace-<task>-$s,LABEL=<task>-$s dace-<task>-new/doc/design/cleanup/tools/sweep.sbatch; done'
```

Wait with ONE background loop: `ssh ault 'until ! squeue -h -j <id> | grep -q .; do sleep 120; done'`. Then:

```bash
ssh ault 'tail -20 /scratch/ybudanaz/cloudsc-fix/tests-<jobid>.out'        # must list no NEW failures
ssh ault 'cd /scratch/ybudanaz/cloudsc-fix && .venv/bin/python dace-<task>-new/doc/design/cleanup/tools/fire_compare.py \
  fire-<task>-base/all.json fire-<task>-new/all.json --passes <OldPass1>,<OldPass2>,<NewPass>'   # exit 0 required
```

Never touch jobs you did not submit. Never submit anywhere but ault (and Daint for GH200 work, not these tickets).

## 5. Commit

```bash
git add -A <changed files>
~/Work/dace/.venv/bin/pre-commit run --files <changed files>    # re-run until it changes nothing
git add -A <changed files>
git commit -F- <<'EOF'
<Area>: <what changed, one line>

Improves: <what is simpler or faster now>
Affects: <passes, stages, tests touched>
Evidence: <local tests run; ault job ids and their result when the ticket required them>
EOF
```

- Every new or edited file starts with `# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.`
  (Markdown: the same text in `<!-- -->`). New files: the year range is still `2019-2026`.
- No `Co-Authored-By`, no "Generated with" line. No `git stash`, no `--amend`, no force push.
- Push only when the ticket says "push", after its ault check passed:
  `git fetch origin extended && git rebase origin/extended && git push origin HEAD:extended`.
- No skips: run every hook, never `SKIP=`. Follow mypy/pyright suggestions; if a hook is unavailable locally,
  note it in the commit body, never skip silently.

## 6. Code rules (checked in review)

- Typed Python (annotate every function), no `getattr`/`hasattr`, no names starting with `_`, no bare `_` variable.
- `OrderedSet` (`from ordered_set import OrderedSet`) or `dict`, never `set`, when the result is iterated.
- Keep this cleanup to canonicalization/vectorization passes, tile library nodes, new Python backends/codegens and their
  directly related extensions/tests. Do not migrate or redesign core DaCe serialization or other core features. A necessary
  core bug fix is a separate, narrowly scoped ticket, not incidental cleanup.
- Do not reinvent generic algorithms or data structures: prefer a suitable existing dependency before adding bespoke
  graph, ordering, numerical or serialization code. Any replacement must preserve exact semantics and pass equivalence tests; benchmark
  hot paths. Check current upstream maintenance and support, dependency costs and container/runtime impact first. Do not add a dependency
  merely to save a few lines; a new dependency must be required by the ticket and declared in the correct runtime or development extra.
- Top-level imports only. A lazy (in-function) import only for a real import cycle, with a WHY comment citing the
  modules involved; typing-only imports go under `TYPE_CHECKING`.
- Code must pass mypy and pyright: follow their suggestions, never silence them with `# type: ignore` or
  `# pyright: ignore`. No dynamic attributes on nodes or other objects; declare members.
- No silent fallbacks: catch-all, unrecognized-op and missing-toolchain paths must raise an explicit runtime error
  naming op, shapes, dtypes and the action; an intentional fallback is explicit and loud.
- Names and wording must say what the code does. Fix a misleading name, docstring or comment when you see one.
- A pass: subclass `ppl.Pass`, `CATEGORY = "Canonicalization"`, `modifies()`, `should_reapply()`,
  `apply_pass(sdfg, pipeline_results) -> int | None` returning the rewrite count or `None`. Copy the shape of
  `dace/transformation/passes/canonicalize/fill_through_copies.py`.
- A pass that does nothing must leave the SDFG unchanged (decide first, then rewrite).
- Empty memlets (`edge.data.is_empty()`) are ordering edges: never read their fields, keep them when you rewire.
  WCR memlets (`edge.data.wcr is not None`) read their destination: never treat them as plain writes.
- Never hardcode a symbol dtype in pass code. Use `dace.symbolic.pystr_to_symbolic`, never `sympy.sympify`.
- Short comments that say WHY. Docstring on every class and function.

## 7. Tests rules

- Never delete, skip, xfail or loosen a test to make it pass. A failing test means your change is wrong, unless the
  ticket explicitly says that test checks a shape the change removes; then reduce it to its VALUE check and say so in
  the commit body.
- Every test file ends with `if __name__ == "__main__":` calling every test function (parametrized ones once per
  case).
- A bug you find gets a new test that fails before your fix and passes after.
- FUSE = DELETE: a family switch deletes the member file, its import and its direct tests in the same commit.
  Exceptions need owner sign-off; current ones: BranchElimination, UntileLoops/Maps, WhileToFor, MapFusionVertical
  surgery, FuseMaps driver.

## 8. When to stop and report

Stop, write what you did and what failed (command, last 20 lines of output) and do not commit when:
- a test fails and the ticket does not name it;
- `fire_compare.py` exits 1 (a kernel lost a lift);
- you need to change a file the ticket does not list;
- a step is ambiguous.
Report format: ticket id, files changed, commands run with results, the exact blocker.
