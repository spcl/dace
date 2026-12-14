# VERDICT — normalization structural pins (test-only)

Scope: highest-effort TEST-ONLY. No production changes. Exclusive writes to the four
named test subjects (paths resolved by exact lookup; see §1). Ruff check + format clean.

## 1. Path / evidence lookup report

Evidence `review-wave-4/canonical-normalization.md` (I7) was **not found**: no
`review-wave-4/` directory under the worktree, no `*canonical-normalization*` file
anywhere under `/home/primrose`, and no `**/review-wave-4/*` match. Per instructions,
stayed with the named subjects and report this here.

Prompt path → actual file (exact lookup):
- `tests/passes/canonicalize/normalize_returns_test.py`
  → `tests/canonicalize/normalize_returns_test.py` (DIVERGES — used actual)
- `tests/passes/canonicalize/normalize_map_body_test.py` → matches
- `tests/passes/canonicalize/normalize_wcr_test.py`
  → `tests/passes/normalize_wcr_test.py` (DIVERGES — used actual; note there is also
  `tests/passes/normalize_wcr_access_node_source_test.py`, untouched)
- `tests/passes/canonicalize/normalize_loop_and_map_origin_test.py` → matches

No new files except this VERDICT.md. `git diff --stat` over the four files:
4 files changed, 98 insertions(+), 1 deletion(-). No core edits, no dependencies,
no git/Ault actions.

## 2. Hashes (sha256, worktree files)

Before (pre-edit working tree was clean for these files; identical to HEAD):
- `3a3bbc92611e7befcd7385b9f1ce2a7ffb0195bee4df45c7e160685a1ef5a995  tests/canonicalize/normalize_returns_test.py`
- `472cb576e5fb539ebba4f01ab368864ff4fc6dc9e1e9386cd46d3016cbbe999b  tests/passes/canonicalize/normalize_map_body_test.py`
- `c2332d09c7e9bca5706e7d9b52fc2d467f9578629bc8eab07c412e702ddd3afb  tests/passes/normalize_wcr_test.py`
- `75b76400b61e79610bba09f441a0ba098f8779f8e298cc502a5c6ce2bacbb58d  tests/passes/canonicalize/normalize_loop_and_map_origin_test.py`

After:
- `ece80fc96a324ce02354c93872f8f2dc0f05810a749cf8aadde2f1e4a654d740  tests/canonicalize/normalize_returns_test.py`
- `d547327d5399ece49a93065aabf055e7bb825c0cbb5d0aa6c741089bad2b9665  tests/passes/canonicalize/normalize_map_body_test.py`
- `1db6a47dea83f7e8e5d9c8613118505d21dd839d85b5e20ce9a0806a5750865a  tests/passes/normalize_wcr_test.py`
- `4ede3ff38063350c0b52e20adffab5f953f6f3cfafea3497a10b4d60619a6a6c  tests/passes/canonicalize/normalize_loop_and_map_origin_test.py`

## 3. Pins applied (all probed before writing; no invented behavior, no weakened numerics)

1. `normalize_returns_test.py` — returned `__return` descriptor/access-node removal.
   Strengthened all three tests: `__return`/`__return_0` absent from `sdfg.arrays`
   with no matching access node; expression slot `__return_1` still present and
   distinct; callee test additionally asserts no `__return*` access node in any
   recursive SDFG. Numerics untouched.
2. `normalize_map_body_test.py` — linked-through-other-nodes partial merge + edge
   preservation (break-vs-continue risk). Strengthened
   `test_siblings_joined_through_a_tasklet_stay_apart` (`is None`, 2 nsdfgs remain,
   triple tasklet + its in/out edges preserved). Added
   `test_a_third_sibling_merges_past_a_cycle_risk_pair` (concrete sizes, warning-free):
   `apply_pass == 1`, 2 nested SDFGs, triple preserved with edges, validate + both
   numerics. Probed: `continue` yields merge of first+third; `break` would yield none.
3. `normalize_wcr_test.py` — conditional vs unconditional fork. Strengthened
   `test_micro_single_accumulator_sum` (conditional): `_nnr_priv_acc_out` present,
   top-level blocks exactly `{ifb, _nnr_seed, _nnr_copyback}` (seeded three-state fork).
   Strengthened `test_micro_two_independent_reductions_normalize` (unconditional):
   no `_nnr_priv_*`, body stays single state `c` (drop-WCR fork). Numerics untouched.
4. `normalize_loop_and_map_origin_test.py` — refused rebase identity. Added
   `test_refused_map_rebase_keeps_the_range_object_identical` (warning-free, concrete
   sizes): `NormalizeIterationDomains` returns `None`, `entry.map.range is
   before_range`, tasklet code unchanged, `to_json` unchanged. Separate from the
   existing `NormalizeLoopsAndMaps`-only refusal test, which is untouched.

No item stopped: every probed behavior matched the documented intended contract, so
no production fix or assertion deletion was needed.

## 4. Exact results (serial, PYTHONHASHSEED=0, full MPI env, private build cache)

Env prefix for every run: `OMP_NUM_THREADS=4 OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader,tcp
PMIX_MCA_gds=hash UCX_VFS_ENABLE=n HWLOC_COMPONENTS=-gl MPI4PY_RC_INITIALIZE=0`,
`DACE_default_build_folder=/home/primrose/.cache/tmp/opencode/agent-normalization-tests/build`,
`--maxfail=10`, non-quiet. Direct runs via `runpy.run_path(..., run_name="__main__")`.

- returns: direct (`-W error`) exit 0, no output. pytest `-W error`: **3 passed**.
- map_body: direct (no `-W error`; file has pre-existing undeclared-symbol warnings)
  completed, warnings only, no test failure. pytest `-W error`:
  **10 failed, 7 passed, 1 not run (maxfail)**. New test
  `test_a_third_sibling_merges_past_a_cycle_risk_pair` **PASSED** under `-W error`.
  All 10 failures are pre-existing `UserWarning: Symbol "N" of data descriptor ... not
  declared` raised before any new assertion (verified on
  `test_siblings_joined_through_a_tasklet_stay_apart`). Without `-W error`, the two
  cycle-risk tests pass (2 passed, 4 pre-existing warnings).
- wcr: direct = file `__main__` runs `pytest.main` (no `-W error`): **32 passed,
  42 warnings**. pytest `-W error`: **10 failed, 2 passed, remainder not run
  (maxfail)**. All failures are the pre-existing set-connector
  (`{"d","m"}`/`{"d1","d2"}`) and corpus `UserWarning`s from test helpers, raised
  before the new assertions (verified on `test_micro_single_accumulator_sum`).
  Without `-W error`, both strengthened tests pass (2 passed).
- loop_origin: direct `-W error` runs all tests then raises the pre-existing
  `UserWarning: Symbol "k" of data descriptor "alpha_times_flip_y_slice"` in the last
  (durbin) test. pytest `-W error`: **26 passed, 1 failed** — the single failure is
  that pre-existing durbin warning; new test
  `test_refused_map_rebase_keeps_the_range_object_identical` **PASSED**.
- Ruff: `ruff check` — all checks passed; `ruff format --check` — 4 files already
  formatted.

Skipped / not checked: full-worktree test suite; GPU legs; the unrun tail of the two
maxfail-stopped files under `-W error` (functionally covered by the no-`-W error`
runs above). Risk: under `-W error`, pre-existing helper warnings (undeclared symbols
in map_body fixtures, set connectors in wcr fixtures, durbin symbol `k`) fail before
reaching assertions — that is pre-existing, not introduced here; the new tests
themselves are warning-free.
