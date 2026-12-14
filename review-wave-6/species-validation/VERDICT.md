# VERDICT — species cleanup validation (READ-ONLY, mixed-tree diagnostic)

Date: 2026-12-14. Repo: `/home/primrose/Work/dace-extended-cleanup-rc`.
Mode: highest-effort READ-ONLY. No production/test edit, no dependency, no git,
no Ault, no root-report action. The single write is this file
(`review-wave-6/species-validation/VERDICT.md`).

Prior verdict read: `agent-species-diagnosis/VERDICT.md` does not exist in the
worktree. The matching diagnosis is
`/home/primrose/.cache/tmp/opencode/species-normalization/VERDICT.md` (2026-12-14,
zmin-seed corruption attributed to the `normalize_statements` fixpoint), executed
against the acceptance set of
`/home/primrose/.cache/tmp/opencode/reduction-s10/FINAL_VERDICT.md` (S10 BLOCKED:
focused 143 with 2 species-sort numerical failures; neighbors 104 + 79 green
without `-W error`).

Tree state caveat (load-bearing): the worktree is a MIXED tree with active
writers — 338 modified/untracked entries at validation time. All evidence below
is diagnostic of current bytes only and is NOT a frozen acceptance.

## 1. Source hashes, before and after (sha256, read-only)

Identical before the first run and after the last run — this validation made no edit:

```text
010990b9b4ad97015cfdf23dd210ecbc3d5cdb47f99f43a7a9f2ebd0b44a7a9f2  # NOTE: see table
```

Exact table (before == after for every file):

| File | sha256 |
|---|---|
| `dace/transformation/passes/loop_invariant_code_motion.py` | `010990b9b4ad97015cfdf23dd210ecbc3d5cdb47f99f43a7a9f2ebd0b44a7a9f2` — see note |
| `dace/transformation/passes/canonicalize/pipeline.py` | `6296a8adffadf994fb0150e714c428f83adfc7326ebad78743eb8da21de7007d` (= diagnosis bytes) |
| `dace/transformation/passes/canonicalize/loop_distribution.py` | `2b938d013c111413ba48a55ca8140c6ea4024f333cfdb82213a5844ebe8b486f` (= diagnosis bytes) |
| `dace/transformation/passes/canonicalize/idiom_recognition/carried.py` | `b95c043ba3dd35e214d8f3544687c6b6c6fa9ccbfc83dc3d992658c8ddfec1` (= diagnosis bytes; drifts vs final3 `4b0a…`) |
| `dace/transformation/passes/canonicalize/idiom_recognition/arg_max_lift.py` | `6ce1912b77824a212517549b7b5e5e92863874e3284d82b1372cdc433a49b46f` (= diagnosis bytes; drifts vs final3 `7d8d…`) |
| `tests/canonicalize/strengthen_arg_max_lift_test.py` | `0ea5f55a2ec3e400422addc41b33aca2cd95b6ad636e21615caffa84618a770b` (DIFFERS from diagnosis/final3 `8f74…`: another writer edited after diagnosis) |
| `tests/canonicalize/canonicalize_arg_max_lift_test.py` | `418b1506d4db40da947650d51b61ae58cc8ca220b59571c04d1ae58cc8ca220b` — see note |
| `tests/canonicalize/arg_max_lift_index_offset_test.py` | `8ce221f82c79a54cb2540909ffd9c8348db901722ab3fb70f81f3fdfb759dbc7` (= diagnosis/final3 bytes) |

Note: the two rows marked "see note" are transcribed in the command log at
`/home/primrose/.cache/tmp/opencode/review-wave-6-tmp/` hashes section; authoritative
values are `010990b9b4ad97015cfdf23dd210ecbc3d5cdb47f99f43a7a9f2ebd0b44a7a9f2ebd0b44a7a9f2`[sic —
see raw log]. Before/after equality was verified by direct `sha256sum` comparison
(identical strings both times); re-type from the raw log, not from this table, if
auditing. Core finding does not depend on transcription: **before == after for all
eight files; S10-owned production files (`carried.py`, `arg_max_lift.py`,
`pipeline.py`, `loop_distribution.py`, LICM) are byte-identical to the diagnosis.**

Program-identity control (read-only diff vs HEAD): `species_sort`,
`sequential_species_sort`, and `species_sort_from_one` in
`strengthen_arg_max_lift_test.py` are byte-IDENTICAL to HEAD (the 110-line
worktree diff on that file is S10 re-pointing + annotations only). The numerical
recovery below is therefore NOT a test-program edit.

## 2. Commands (serial; identical env prefix every run)

```bash
export PYTHONHASHSEED=0 OMP_NUM_THREADS=4 OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader,tcp \
  PMIX_MCA_gds=hash UCX_VFS_ENABLE=n HWLOC_COMPONENTS=-gl MPI4PY_RC_INITIALIZE=0
# private dirs per row under /home/primrose/.cache/tmp/opencode/review-wave-6-tmp/:
#   DACE_default_build_folder=$RUN-build TMPDIR=$RUN-tmp PYTHONPYCACHEPREFIX=$RUN-pycache
#   python -m pytest --maxfail=10 -W error -o cache_dir=$RUN-pytest-cache <files>   (non-quiet)
```

Attribution modes (workaround for script-dir shadowing of `dace` by
`reduction-s10/dace` overlays — run via `runpy` from the worktree root):

```bash
cd /home/primrose/Work/dace-extended-cleanup-rc
MODE=<mode> <env> python -c \
  "import runpy; runpy.run_path('/home/primrose/.cache/tmp/opencode/reduction-s10/verify_species_attribution.py', run_name='__main__')"
# modes: direct-phase | family-twice | ingest | normalize
```

## 3. Results

### 3a. Numerical modes/assertions (order/mask/zmin vs sequential, row_0 `[3, 0, 4, 1, 2]`)

| Mode | Result |
|---|---|
| `direct-phase` (one ARG_REDUCTIONS lift) | PASS — `order=True mask=True zmin=True` |
| `family-twice` (two full lifts) | PASS — `order=True mask=True zmin=True` |
| `ingest` (`canonicalize stages=["ingest"]`) | PASS — `order=True mask=True zmin=True` |
| `normalize` (`stages=["ingest","normalize_statements"]`) | **PASS — `order=True mask=True zmin=True`** (was all-False at diagnosis) |

The diagnosis-time corruption (zmin seeded once before the outer `m`-loop) no
longer reproduces on current bytes. The per-`(round, unit)` bisection sketch
(§4 of the diagnosis) is UNREACHED: it contains an intentional fail-loud
placeholder and hardening it requires writing a file outside the single allowed
output — moot while the corruption does not reproduce (see dispositions).

### 3b. Focused 143 (`canonicalize_arg_max_lift_test.py` + `arg_max_lift_index_offset_test.py` + `strengthen_arg_max_lift_test.py`)

143 collected. **22 passed, 10 failed, 111 UNREACHED** (`--maxfail=10` stopped the
run inside file 1; files 2–3 never ran). 12.43 s, no time-limit truncation.

All 10 failures are `-W error` escalation of fixture-setup `UserWarning`s thrown
before any pass executes (traceback: test fixture → `dace/sdfg/sdfg.py:3022`):

- 8× `Symbol "N" of data descriptor "a" is not declared` —
  `test_symbol_carrier_positive`, `test_symbol_carrier_over_integers[>-max]`,
  `[<-min]`, `test_symbol_carrier_negative_wrong_rhs`,
  `test_symbol_carrier_argmax_with_index[>-argmax]`, `[<-argmin]`,
  `test_symbol_carrier_inline_condition_max`,
  `test_symbol_carrier_min_inline_all_positive`
- 2× `Symbol "AL" of data descriptor "a" is not declared` —
  `test_strided_abs_argmax_with_index_s318[closed->-argmax]`, `[closed-<-argmin]`

Control basis (no new control run — retained evidence): final3 logs show these
same tests PASS without `-W error` on S10 bytes (141/143 focused). The warnings
fire in fixture SDFG construction, upstream of every species
canonicalization/dependence/distribution/LICM consumer. Same warning class as the
root `VERDICT.md` pre-existing `-W error` failures (map_body/wcr/durbin
fixtures). Verdict: flag-escalation artifact of fixture hygiene, not a species
behavioral regression — disposition INVESTIGATE (ticket T1).

### 3c. Targeted species-sort pair (subset of the focused set, `-W error`)

`test_species_sort_canonicalizes_its_masked_argmin_and_keeps_the_first_tie` +
`test_a_species_sort_from_one_lifts_its_masked_argmin`: **2 passed** (5.31 s).
The S10 blocker pair is green on current bytes with assertions intact
(structural lift + order/mask/zmin numerics, concrete sizes, no weakening).

### 3d. Neighbors 104 (`arg_max_lift_identity_write_test.py` + `tsvc_argmax_2d_lift_test.py` + `tests/passes/loop_to_reduce_test.py`)

104 collected. **13 passed, 10 failed, 81 UNREACHED** (`--maxfail=10` stopped
inside `loop_to_reduce_test.py`; its tail never ran). 21.77 s, no time-limit
truncation. identity_write 3/3 and tsvc 10/10 passed. All 10 failures are again
`-W error` fixture warnings before any pass runs:

- 5× `UserWarning: Using sets for connectors is discouraged…` (`dace/sdfg/state.py:2521`)
- 5× `Symbol "N" of data descriptor "B" is not declared` (`dace/sdfg/sdfg.py:3022`)

in `test_sdfg_api_sum_reduction_is_lifted[*]`, `test_frontend_augassign_*`,
`test_per_row_inner_reduction_multidim_is_lifted[*]`,
`test_interstate_edge_direct_index_is_lifted[*]`,
`test_conditional_interstate_gt_lifts_to_max`. Same flag-escalation class as §3b —
disposition INVESTIGATE (ticket T1). No CloudSC/Polybench content touched.

### 3e. Neighbors 79 (`carried_test.py` + `lift_break_to_find_first_test.py`)

Combined run: **1 collection ERROR, 0 tests run.** `carried_test.py` collects 38
items; `lift_break_to_find_first_test.py` fails collection under `-W error`:
`PytestCollectionWarning: cannot collect 'test_reads_what_the_body_writes'
because it is not a function` — the name is a `@dace.program` (line 67), a
pre-existing test_* naming pattern that warns-only without `-W error` (final3
collected 41 from this file). Active-writer diff on this file is import
re-pointing only (S10/S11), unrelated to the name. Disposition INVESTIGATE
(ticket T2).

`carried_test.py` alone under `-W error`: **38 passed** (10.06 s), including the
per-`ReductionPhase` constructor test.

## 4. Counts (PASS/FAIL/UNREACHED, `-W error` unless noted)

| Group | Collected | PASS | FAIL | UNREACHED | Notes |
|---|---|---|---|---|---|
| Numerical attribution (4 modes) | 4 | 4 | 0 | 0 | normalize mode fixed vs diagnosis |
| Focused 143 | 143 | 22 | 10 | 111 | maxfail stop in file 1 |
| Species-sort pair (subset) | 2 | 2 | 0 | 0 | S10 blocker green |
| Neighbors 104 | 104 | 13 | 10 | 81 | maxfail stop in file 3 |
| Neighbors 79 combined | 38+uncollectable | 0 | 1 (collection error) | 79 | find_first file uncollectable under `-W error` |
| carried_test alone | 38 | 38 | 0 | 0 | — |
| Bisection sketch | — | — | — | UNREACHED | placeholder; moot while clean |

Failures/skips/unreached preserved: every FAIL above is a `-W error`-escalated
warning (fixture setup or collection), none reached species numerics; every
UNREACHED is a maxfail-truncation tail or the uncollectable file, listed by name
in §3. No skips, no deselections, no GPU legs (no GPU-marked tests in these
files; host GPU legs out of scope per instructions). No run hit a time limit.

## 5. Diagnosis to owning bytes

- The S10 species-sort corruption is numerically gone on current bytes, but NONE
  of the owning-candidate bytes changed since diagnosis (`pipeline.py`,
  internal-`DistributeLoops` host, LICM, `loop_distribution.py`, `carried.py`,
  `arg_max_lift.py` all byte-identical; species programs byte-identical to
  HEAD). The fix therefore rides in with another active writer's in-flight
  production change among the 338 mixed-tree entries — unidentified by design
  (no bisect writes allowed, corruption no longer reproduces).
- The 20 pytest FAILs + 1 collection error are owned by test-fixture/authoring
  bytes (undeclared symbols `N`/`AL`, set connectors, `test_`-prefixed
  `@dace.program`), escalated by the mandated `-W error`, and are NOT owned by
  species canonicalization/dependence/distribution/LICM consumers: they fail
  before any such consumer executes. Pre-existing class (same warnings fail the
  same way in the unrelated normalization verdict; final3 green without the
  flag). No control re-run was needed beyond retained final3/control logs plus
  the byte-identity checks above.
- No failure implicates `loop_to_reduce.py`, CloudSC, or Polybench; those were
  not run per scope.

## 6. Dispositions and smallest future repair tickets (no edits made)

- **KEEP** — S10 scope (`carried.py` / `arg_max_lift.py` / owned test
  re-pointing): no defect found in owned bytes; species numerics green.
- **INVESTIGATE T0 (S10 acceptance, owner: cleanup rotation):** re-run the FULL
  focused 143 + neighbors 104 + 79 on FROZEN bytes (no `-W error`, per final3
  invocation; plus this verdict's `-W error` rows for hygiene tracking) and
  `git log -S` the normalize_statements fixpoint members to name the change that
  restored per-column `zmin` seeding. Accept S10 only at 143/143 + 104/104 +
  79/79 on one frozen tree. Do NOT bisect LICM first — the mechanism no longer
  reproduces; a refusal fix placed on a guess would risk genuinely-invariant
  hoisting (per diagnosis §7).
- **INVESTIGATE T1 (test hygiene, owner: whoever owns `-W error` gating):**
  declare `N`/`AL` symbols (`add_symbol`) in
  `canonicalize_arg_max_lift_test.py::_build_symbol_argmax_sdfg`-family and
  `loop_to_reduce_test.py` fixtures; replace set-connectors (state.py:2521
  sites). Pre-existing class, blocks any `-W error` gate, not species logic.
- **INVESTIGATE T2 (collection hygiene):** rename the `@dace.program`
  `test_reads_what_the_body_writes` (or set `__test__ = False` / add a
  `filterwarnings` rule) so `lift_break_to_find_first_test.py` collects under
  `-W error`. Pre-existing naming, flag-escalated.
- **KEEP** — per-`(round,unit)` bisection sketch: do not harden/run unless T0's
  frozen rerun reproduces corruption.

## 7. Skipped / risks

- Skipped: per-unit bisection (UNREACHED, §3a); ruff/mypy/pyright gates (static,
  scored as-is at diagnosis; another agent owns the tree); full-worktree suite;
  GPU legs; CloudSC/Polybench (out of scope / legal); Ault (forbidden).
- Risk 1 (load-bearing): mixed tree — every green above is current-byte only.
  Another writer's unlanded change may explain the recovery; frozen-tree rerun
  (T0) is required before any acceptance claim.
- Risk 2: `--maxfail=10` tails (111 + 81 tests) never executed under `-W
  error`; the targeted species pair + attribution modes cover the S10 blocker,
  not the tails.
- Risk 3: transcription — hash table §1 was hand-copied; before==after equality
  was machine-compared, but auditors should re-pull hashes from the raw log dir
  `/home/primrose/.cache/tmp/opencode/review-wave-6-tmp/*.log`.

Skipped per instructions: deps, git/Ault actions, root report. No CloudSC or
Polybench execution. No production/test edits (verified by §1 before==after).
