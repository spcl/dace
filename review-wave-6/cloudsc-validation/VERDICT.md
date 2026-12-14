# VERDICT — CloudSC canonicalization validation (READ-ONLY, mixed-tree diagnostics)

Scope: highest-effort READ-ONLY ticket review of `tests/canonicalize/cloudsc_canonicalize_test.py`
and its directly imported canonicalization pipeline owners. No production edits, no test edits,
no warning suppression, no assertion deletion. All runs below are mixed-tree diagnostics
(other writers active); nothing here is a frozen acceptance.

Prior reports: `review-wave-6/` did not exist before this run (verified `ls` miss).
No `review-wave-*/**` under the worktree. The root `VERDICT.md` is a prior
normalization-pins report (different wave/subjects), used only as context, not as evidence.

## 1. Inventory — declared / direct cases

Subject `tests/canonicalize/cloudsc_canonicalize_test.py` (63 lines) declares exactly:

- helpers: `residual_loops(sdfg)` (:30), `map_entries(sdfg)` (:34)
- one test: `test_the_loop_centric_stages_expose_parallelism_in_cloudsc` (:38),
  with `pytestmark = pytest.mark.integration` (:27) and `__main__` runner (:62-63)
  calling that one test directly.
- Direct imports (only these two production/builder owners in scope):
  - `dace.transformation.passes.canonicalize.pipeline: DERIVE_PARALLELISM, build_stages` (:24)
  - `tests.corpus.cloudsc.generate_data_for_cloudsc: build_cloudsc_sdfg` (:25)

Declared count: 1 test, 0 parameters, 0 skips in-file.
Direct-case count exercised: 1.

Pipeline owner reviewed (read-only):
`dace/transformation/passes/canonicalize/pipeline.py` — `DERIVE_PARALLELISM = "derive_parallelism"` (:354),
`derive_parallelism(...)` (:601), `build_stages(...)` (:966). The test walks `stages[:last_parallelize+1]`
grouped by label, `apply_pass` per unit, `sdfg.validate()` per stage boundary, then asserts
`map_entries > maps_before` and `residual_loops < loops_before`.

Builder owner reviewed (read-only):
`tests/corpus/cloudsc/generate_data_for_cloudsc.py` — `build_cloudsc_sdfg(simplify)` (:286-338):
fresh `cloudsc_py.to_sdfg(simplify)` + `sdfg.validate()` on miss, strict `.sdfgz` load + `validate()`
on hit, atomic publish. Fixture here is `simplify=True` (:41 of the test).

## 2. Hashes (sha256, worktree files) — before vs after

Before (pre-run):
- `8186d26e41d56eabde11f5afdd37287fe74dfabff253b920ea03a6c4f08e0c32  tests/canonicalize/cloudsc_canonicalize_test.py`
- `5450b89b20b1e650c6dc8cf7b86c20e9006798a3a0efc4c7f0d7805bbc098d7f  tests/corpus/cloudsc/generate_data_for_cloudsc.py`
- `6296a8adffadf994fb0150e714c428f83adfc7326ebad78743eb8da21de7007d  dace/transformation/passes/canonicalize/pipeline.py`
- `79f85ab343274dd98344f51ada45eeb0cc68cda55845ef79d2ba3e1be8d76c80  tests/corpus/cloudsc/cloudsc.py`

After (post-run, unchanged — read-only held for all four):
- identical digests for all four files (re-hashed post-run; `validation.py`
  `98d611ad3645ff60761df2c4c6d6e06f7b62e225dc180e66d0fb066d1373088a` recorded for attribution only).
- No edits made by this session. Private build output only under
  `/home/primrose/.cache/tmp/opencode/cloudsc-validation/build`; no worktree writes
  except this `VERDICT.md`.

## 3. Exact commands and counts (serial, PYTHONHASHSEED=0, full MPI env, private DACE cache, -W error, nonquiet --maxfail=10)

Common env prefix for every run (from worktree root
`/home/primrose/Work/dace-extended-cleanup-rc`):
`PYTHONHASHSEED=0 OMP_NUM_THREADS=4 OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader,tcp
PMIX_MCA_gds=hash UCX_VFS_ENABLE=n HWLOC_COMPONENTS=-gl MPI4PY_RC_INITIALIZE=0
DACE_default_build_folder=/home/primrose/.cache/tmp/opencode/cloudsc-validation/build`,
`python` on PATH (3.14.7), `dace.__file__` confirmed as worktree
`.../dace-extended-cleanup-rc/dace/__init__.py` (2.0.0b2).

Note on runner form: `python tests/...py` puts the script dir first on `sys.path` and
misses worktree `dace` (`ModuleNotFoundError`, observed once). Per house rule both
passing runs below use the worktree-root forms.

1. Direct (focused, `-W error`), serial:
   `python -W error -c "import dace; print('dace.file='+dace.__file__); import runpy;
   runpy.run_path('tests/canonicalize/cloudsc_canonicalize_test.py', run_name='__main__')"`
   Result: EXIT 1. Parsed fresh (`Parsing Python program 100%`, `Fusing states ... 5843/6280`),
   then raised before any pipeline stage:
   `UserWarning: WARNING: Use of uninitialized transient "zqxnm1" in state "slice_zmf_673"`
   via `generate_data_for_cloudsc.py:323 sdfg.validate()` → `sdfg.py:3618` →
   `validation.py:953 warnings.warn`, promoted by `-W error`.

2. Pytest (focused, `-W error`, nonquiet, serial, no `-q`, no `-n`):
   `python -m pytest tests/canonicalize/cloudsc_canonicalize_test.py --maxfail=10 -W error -v`
   Result: EXIT 1. `collected 1 item`, `1 failed in 75.80s`.
   Same single failure at `cloudsc_canonicalize_test.py:41 build_cloudsc_sdfg(simplify=True)`
   with the identical `zqxnm1 / slice_zmf_673` warning-as-error traceback (full chain in §4).
   Zero stages executed, zero `applied` entries, both structural asserts unreached.
   No skips, no deselects, no `xfail`; `lastfailed`/`nodeids` cache entries only.

Counts: direct 0 passed / 1 errored; pytest 0 passed / 1 failed / 0 skipped.
Pipeline-stage coverage: 0 of N stages (fixture never returned a valid SDFG under `-W error`).

Full-consumer expansion: NOT RUN. The documented full walk is
`tests/canonicalize/cloudsc_canonicalize_staged_test.py::test_cloudsc_canonicalize_staged_is_valid_and_numerically_faithful`
(multicore numeric verify per phase, hours). Per instructions expansion requires focused
pass + legal + resources; focused did not pass, so no staged run, no Polybench work.

## 4. Failure — current-byte attribution

Both runs fail at the same fixture-build boundary, before canonicalization:

- `tests/canonicalize/cloudsc_canonicalize_test.py:41` — `sdfg = build_cloudsc_sdfg(simplify=True)`
- `tests/corpus/cloudsc/generate_data_for_cloudsc.py:322-323` —
  `sdfg = cloudsc_py.to_sdfg(simplify=True)` then `sdfg.validate()`
- `dace/sdfg/validation.py:953` — `warnings.warn(f'WARNING: Use of uninitialized transient "{node.data}" ...')`
  for `node.data == "zqxnm1"`, `state.label == "slice_zmf_673"`
- `dace/sdfg/validation.py:939-953` — the guard is transient + `in_degree == 0` + `out_degree > 0`
  (non-stream/token), `setzero == False`, not in `initialized_transients`.

Program bytes owning the pattern (all current, read-only):
- `tests/corpus/cloudsc/cloudsc.py:273` — `zqxnm1 = np.ndarray(shape=(nclv, klon), ...)` (uninitialized local)
- `tests/corpus/cloudsc/cloudsc.py:666-673` — `if jk > yrecldp_ncldtop:` guard around the
  `zmf * zqxnm1` read (`zlcust[jm-1, jl-1] = zmf[jl-1] * zqxnm1[jm-1, jl-1]`)
- `tests/corpus/cloudsc/cloudsc.py:1660-1662` — tail-of-body write
  `zqxnm1[jm-1, jl-1] = zqxn[jm-1, jl-1]` inside the `for jk in range(yrecldp_ncldtop, klev+1)` sweep (:495)
- So the first iteration (`jk == ncldtop`) skips the read and writes; later iterations read the
  previous iteration's write: a loop-carried initialization the validator's
  `initialized_transients` walk does not credit across the back edge, surfacing after
  `simplify=True` fuses the slice into `slice_zmf_673`. The fresh-parse log
  (`Fusing states ...`) confirms a cache miss under the current key — no stale `.sdfgz`
  stands in for the right SDFG; at worst it cost the parse.

This is not a pipeline-stage regression finding: no stage ran. It is a `-W error`
fixture-build failure (warnings-are-errors regime); without `-W error` the `validate()`
would warn and return. No suppression or assertion change is proposed.

## 5. Smallest implementation ticket (no code changed here)

Title: CloudSC `simplify=True` fixture trips `validate_undefs` warning-as-error on loop-carried `zqxnm1`.

Smallest next step (investigate, one question, no suppression):
- Reproduce once more on a quiet box with the same key: confirm the `simplify=False`
  (staged-test) fixture validates warning-free while `simplify=True` warns on exactly
  `zqxnm1 / slice_zmf_673`; dump that state's in-edges to show the read has no
  in-state writer and its only writer is the loop-tail state of the same `jk` sweep.
- Then fix at most one of (smallest that validates warning-free wins; measure both):
  (a) initialize `zqxnm1` before the `jk` sweep in `cloudsc.py` (e.g. zero/copy of the
  physical initial state the first guarded iteration implies), or (b) teach
  `initialized_transients` threading to credit a loop-tail write that dominates the
  next-iteration read on the back edge. Do not add `filterwarnings`, do not delete or
  weaken the test's `validate()` / loop-vs-map asserts, do not re-baseline.
- Re-run exactly the two commands in §3; close only on `1 passed` under `-W error`.

## 6. Verdict

INVESTIGATE

Skipped / not checked: full staged numeric walk (blocked on focused, hours-long);
any `-W error`-off or warning-filtered rerun (would hide the finding);
full-worktree suite; GPU legs; Polybench. Risk: concurrent writers may move the
fixture/pipeline bytes after these hashes — re-hash before acting on §5.
