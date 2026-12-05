<!-- Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved. -->

# Canonicalization audit and performance-review handoff

Status: active audit, 2026-11-30. The review plan is below; the measured outcomes section records completed fixes and unresolved cases.

## Objective

Audit the path from a Python program through `canonicalize`, target finalization, multidimensional vectorization, and code generation. Canonicalization should expose every provably independent axis and recognize general computation patterns. Target specialization should then select schedules, implementations, storage, and vector widths using general rules.

Treat a slow generated program as a possible pipeline defect. For CPU code, compare against an appropriately implemented Numba baseline. For GPU tile programs, inspect the generated Triton, cuTile, TileLang, or CUDA Tile C++ source whenever canonicalization plus `VectorizeGPU` produces an unexpectedly slow kernel. Common root causes are missed fusion, surviving temporary arrays or copies, loops left sequential without a proven dependence, and target-specialization decisions that discard available parallelism.

Fix the earliest general stage that fails. Do not recognize a benchmark by name, add a shape-specific rewrite, or compensate for a canonicalization defect with a kernel-specific emitter special case. A measured loss is acceptable when the implementation follows a sound general heuristic and the remaining gap has no justified general fix.

## Non-negotiable rules

- Preserve numerical behavior and data-race freedom. Parallelize only independence that the analysis proves; a symbolic parallel check such as `assume_parallel_guards=True` requires its runtime guard.
- Reproduce every correctness issue before changing production code. Keep the failing test and add structural assertions where structure is the feature under test.
- Benchmark before and after on the same source identity, inputs, presets, target, compiler, and machine. Report run counts and variation; do not promote one timing into a performance claim.
- Keep CPU and GPU results separate. Do not compare host-side setup with steady-state device kernels without labeling both.
- Run small, focused local tests. Use the repository virtual environment for pre-commit on changed files only. Submit cluster jobs only within the approved Ault or short Daint debug workflows.
- Preserve unrelated edits in `dace/sdfg/sdfg.py`, the deletion of `tests/sdfg/frontend_metadata_test.py`, and unrelated untracked files. Do not include them in this work.
- Keep HPCAgent-Bench improvements in focused pull requests against its `main`. Batch validated DaCe-extended fixes separately. Request confirmation before each commit or push.

## Source map

Start with these files rather than assuming that a generated-kernel symptom belongs to its emitter:

| Concern | Files and entry points |
| --- | --- |
| Pipeline and stage order | `dace/transformation/passes/canonicalize/pipeline.py`: `canonicalize`, `CanonicalizationPipeline`, `stage_labels` |
| Target policy | `dace/transformation/passes/canonicalize/finalize.py`: `finalize_for_target`, `offload_to_gpu` |
| Numerical stage bisection | `dace/transformation/passes/canonicalize/debug.py`: `first_failing_stage` |
| Loop outcomes and solver cost | `dace/transformation/passes/analysis/canon_stats.py`; pass a `stats` dictionary or JSON-lines path to `canonicalize` |
| Parallelism proofs | `dace/transformation/interstate/loop_to_map.py`; dependence and privatization passes reached by `derive_parallelism` |
| Statement normalization | Passes used by `normalize_statements` in `pipeline.py`: loop rerolling, induction substitution, fission, privatization, invariant motion, and loop permutation |
| Fusion | Passes used by `recompose` and `fuse` in `pipeline.py`, including map/state and subgraph fusion |
| Temporary cleanup | `finish` in `pipeline.py`, dead-state/dataflow elimination, array elimination, copy elimination, and allocation-lifetime decisions in target finalization |
| GPU vectorization | `dace/transformation/passes/vectorization/vectorize_multi_dim.py`, `vectorize_gpu.py`, and `config.py` |
| Tile admission and load/store formation | `dace/transformation/passes/vectorization/convert_tasklets_to_tile_ops.py`, `insert_tile_load_store.py`, and `utils/` |
| Python tile emitters | `dace/codegen/python/kernel.py` and `dace/codegen/python/dialects/` |
| Native GPU preprocessing | `dace/transformation/passes/gpu_specialization/`, `dace/codegen/targets/experimental_cuda.py`, and `move_array_out_of_kernel.py` |
| GPU collectives | `dace/libraries/tileops/`, `dace/libraries/standard/nodes/reduce.py`, `scan.py`, `arg_reduce.py`, and `argminmax.py` |
| User-facing contract and stage descriptions | `doc/sdfg/canonicalize.rst` |

## Review tasks

### 1. Freeze a reproducible baseline

Record the DaCe commit and diff hash, benchmark source identity, preset and explicit extents, dtype, device, compiler versions, environment, and exact command. Save the input SDFG, canonical SDFG, finalized SDFG, generated source, correctness result, and timing record under one run directory.

For a regression, retain a known-good source identity as well. Compare structures before comparing timings so that a compiler or machine change is not mistaken for a canonicalization change.

### 2. Establish the reference and the measured interval

Use a Numba CPU implementation with equivalent parallelism, dtype, memory layout, and numerical semantics. Include compilation only in a separately labeled cold-start measurement. Warm up both implementations and measure repeated steady-state calls.

For GPU programs, separate generation, compilation, host/device transfers, synchronization, scratch growth, and device execution. Inspect a generated Triton program even when its numerical result is correct: unexpected temporary traffic or serialization begins in the SDFG and may remain visible in the generated source.

### 3. Audit parallel coverage before tuning

Inspect remaining `LoopRegion` objects and their canonical statistics. Classify each as:

1. `sequential_witness`: retain it unless the reported carrying access is disproved;
2. `guarded_fallback`: check the runtime guard and whether specialization legitimately selects it;
3. `unknown` or `never_examined`: investigate a missed proof or an earlier normalization failure;
4. removed by lifting or restructuring: verify that the resulting library node or map has a suitable target implementation.

Assert the structural expectation in a focused test. Do not convert a genuinely carried recurrence into a map to improve a timing.

### 4. Find the first stage that loses the useful form

Run canonicalization with `stats`, `dump_dir`, and, for a small reproducer, `validate_all=True`. Compare stage dumps around `normalize_statements`, `lift_semantics`, `derive_parallelism`, `recompose`, `fuse`, and `finish`.

If a loop reaches `LoopToMap` in a form its analyses cannot handle, repair the earlier normalizer. If a recognized reduction, scan, contraction, copy, or fill later reappears as tasklets, find the pass that broke the lifted node. Use `first_failing_stage` when numerics or validation fail; it does not diagnose performance by itself.

### 5. Review normalization and failed proof preconditions

For each unexpected sequential or scalar path, check whether rerolling, statement fission, induction-variable substitution, scalar/array privatization, invariant motion, and contiguous-axis permutation had a chance to apply. Record the exact refusal or surviving non-affine expression.

A general fix should improve a family of affine or dependence patterns and include at least two representative cases where useful. Preserve dependence witnesses, empty ordering memlets, WCR semantics, view bindings, and scoped symbol types.

### 6. Review fusion eligibility and refusal

Trace why compatible producer/consumer maps or states remain separate through `recompose` and `fuse`. Check map ranges, connector subsets, access-node degrees, WCR edges, views, nested regions, empty ordering edges, and conflicting symbolic extents. Determine whether fusion is unsafe, unimplemented, or blocked by an avoidable intermediate access node.

Add a numerical reproducer that also asserts the expected fused map/state count. Fix the shared eligibility or rewiring code, then rerun the fusion pass's focused tests. Do not force fusion across a dependence or introduce recomputation silently.

### 7. Review temporary arrays, copies, and allocation lifetimes

List every transient remaining after `finish` and again after target finalization. For each, record shape, storage, allocation lifetime, producer, consumers, last use, and generated allocation/copy sites. Investigate transients that are unreferenced, single-use and forwardable, scalarizable, or cause a full-array producer/consumer round trip.

Distinguish required storage from failed cleanup. Register tiles, distributed arrays, masked tails, reductions, and snapshots can require storage. Remove only a temporary whose value and ordering behavior are preserved. Tests must check both values and the intended removal of the allocation, copy, or access node.

### 8. Review target finalization as a separate stage

Once the canonical form is structurally sound, inspect CPU schedules, GPU maps, library implementations, memory storage, and block dimensions. A parallel canonical map intentionally remains target-neutral until finalization.

For CPU regressions, check accidental sequential scheduling, nested OpenMP regions, tiny-trip parallel overhead, reduction implementation selection, and whether vectorization receives contiguous accesses. For GPU regressions, check missing device maps, unexpected thread-only maps, excessive kernel launches, global temporaries, and unselected library fast paths.

### 9. Audit multidimensional tile admission and emitted structure

For a slow tile program, identify the first map that fails to tile or falls back to scalar code. Check width scaling for `BLOCK` versus `THREAD`, explicit versus default remainder strategy, masks, gathers/scatters, symbolic casts, nested maps, WCR handling, and whether every intended library node remains available to the dialect emitter.

Assert generated structure only where emitted text is the product of the backend. Always include numerical execution on real hardware for a native or GPU lowering change. Reject unsupported WARP execution rather than emulating it with an invalid register or storage model.

### 10. Keep library-operator work downstream of canonicalization

Audit CUB reuse, thread-block collectives, indexed extrema, scans, and reductions after the canonical shape and target schedule are understood. Prefer the existing CUB/hipCUB wrappers, gather iterators, pair reductions, scratch ownership, and block-combine helpers.

Runtime unit-stride scan dispatch and scan-planner choices require their own A/B benchmark matrix. Include literal and symbolic strides around 1, 2, 63, 64, 65, 65535, and 65536; short and long inputs; ragged tails; relevant dtypes; initialization and steady-state timings; and generated-plan assertions. Do not attribute an operator-lowering gain to canonicalization.

### 11. Classify each measured gap

Use one of these outcomes for every reviewed case:

- **Correctness defect:** add the reproducer and fix the earliest incorrect stage.
- **Canonicalization defect:** a safe, applicable normalization, proof, fusion, lift, or cleanup did not occur.
- **Target-specialization defect:** the canonical form is sound but scheduling, storage, implementation, or vectorization selection is wrong under a general rule.
- **Operator-lowering defect:** the selected library implementation is incorrect or misses an existing suitable fast path.
- **Accepted heuristic loss:** the pipeline is structurally sound, the remaining general alternative has no measured benefit, or its benefit is limited to an unjustified special case.
- **Unresolved:** record the missing experiment or evidence instead of guessing.

### 12. Land changes in reviewable units

A canonicalization fix belongs with its pass tests, pipeline regression, numerical checks, and before/after measurements. An emitter or collective fix belongs with backend and hardware tests. An HPCAgent-Bench kernel improvement belongs in its own focused pull request and must not carry DaCe submodule or unrelated source changes.

Before requesting commit/push confirmation, review the complete owned diff, run pre-commit on exactly those files, rerun focused tests, and execute the required Ault or local GPU validation. Update this handoff with measured outcomes and remaining cases.

## Minimal local workflow

Run DaCe with deterministic hashing and a separate build directory for each invocation. The MPI environment prevents local launcher hangs even for non-MPI tests.

```bash
cd /home/primrose/Work/dace
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=4 OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader,tcp
export PMIX_MCA_gds=hash UCX_VFS_ENABLE=n HWLOC_COMPONENTS=-gl MPI4PY_RC_INITIALIZE=0
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export DACE_default_build_folder=$PWD/.dacecache/opencode/<case>
export TMPDIR=$PWD/.dacecache/opencode/tmp
mkdir -p "$TMPDIR"
```

Inspect a single case without compiling:

```bash
python <<'PY'
import dace
from dace.transformation.passes.canonicalize.pipeline import CanonicalizationPipeline, stage_labels

sdfg = ...  # Parse the smallest reproducer with simplify=False first.
stats = {}
labels = stage_labels()
CanonicalizationPipeline(dump_dir='/tmp/opencode/canon-stages', validate_all=True).apply_pass(sdfg, {'stats': stats})
print(labels)
print(stats)
sdfg.validate()
PY
```

Prefer the public convenience API for an ordinary run:

```python
canonicalize(sdfg, target='cpu', stats=stats)
finalize_for_target(sdfg, 'cpu')
```

For GPU tile inspection, use the same canonicalization and offload sequence as the failing path before `VectorizeGPU`. Keep the exact configuration; default and explicit remainder strategies are separate behaviors.

Run a focused test with visible failures:

```bash
python -m pytest -p timeout --maxfail=10 tests/path/to/test_file.py -k '<case>' --tb=short
python tests/path/to/test_file.py  # Required standalone-invocation coverage where applicable.
```

## Cluster and resource limits

- Use local single-file tests and at most a small number of compiler jobs. The laptop has 12 GiB RAM; large suites and benchmark matrices belong on CI or a cluster.
- Keep compiler scratch and build outputs on the project disk when `/tmp` or `/dev/shm` pressure affects NVCC. A compiler crash accompanied by `Disk quota exceeded` is a resource failure, not a source verdict.
- Use Ault for the established CI/GPU and tournament workflows without duplicate submissions.
- Use Daint only for short scan A/B jobs on debug nodes, account `g34`, with a maximum wall time of 30 minutes. Submit one small matrix first, inspect its receipt and output, and avoid overlapping performance jobs.

## Initial evidence and immediate resume point

Before this handoff, CUDA Tile C++ preprocessing incorrectly expanded tile-owned library nodes, privatized block tile values into per-thread global arrays, and emitted ternaries between tile values. Focused native cases for ragged tails, indexed accesses, multidimensional gathers, and masked multidimensional remainders passed after local fixes. A separate explicit-versus-default remainder issue was reproduced: the GPU wrapper could not honor an explicit `MASKED_TAIL` request because it used the same enum value as its implicit-default marker.

The two-kernel CUDA Tile C++ regression passed after moving NVCC scratch from a pressured `/tmp` to the project disk:

```text
1 passed, 13 deselected in 13.19s
```

These results do not complete the full tile audit. Resume by running the complete focused CUDA Tile C++ file and related Python/native regressions on the project-disk build directories, then add reproducers for the reduction/scan correctness findings before changing those implementations. Keep the canonicalization review above downstream of that correctness work but ahead of any benchmark-specific tuning.

## Measured outcomes

### CPU consumer regressions, 2026-11-30

At source identity `af1d79ce929a90d2b61b778319352ffbf1002a27` plus the uncommitted audit diff, four consumer files passed under `PYTHONHASHSEED=0` with the MPI environment above and build folder `/tmp/opencode/dace-audit/cpu-consumers-fused-fill-20261130`:

| Test file | Result | Wall time |
| --- | ---: | ---: |
| `tests/canonicalize/canonicalize_real_world_patterns_test.py` | 18 passed | 14.57 s |
| `tests/canonicalize/sequential_maps_survive_finalize_test.py` | 6 passed | 4.58 s |
| `tests/canonicalize/canonicalize_focus40_parallel_form_test.py` | 82 passed, 1 xfailed | 36.60 s |
| `tests/passes/assignment_and_copy_kernel_to_memset_and_memcpy_test.py` | 84 passed | 275.29 s |

The expected failures and warnings remain visible in the saved pytest output. The transfer tests include pure, CPU, and CUDA expansion-order cases; those CUDA cases check generated structure without establishing a device performance result.

Final post-visibility reruns replaced the earlier counts: `canonicalize_real_world_patterns_test.py` passed 18 cases, `sequential_maps_survive_finalize_test.py` passed 6 cases in 4.47 s, `canonicalize_focus40_parallel_form_test.py` passed all 83 cases without an XFAIL in 48.27 s, and `assignment_and_copy_kernel_to_memset_and_memcpy_test.py` passed 84 cases in 253.26 s. The focus40 run retains its existing NumPy overflow warning in the independent `s232_d_single` reference; the transfer run retains its existing refusal and block-size warnings.

Direct invocation of `tests/canonicalize/canonicalize_sink_last_only_scan_store_test.py` and `tests/passes/dead_fill_elimination_test.py` also passed. These runs require `runpy.run_path(..., run_name='__main__')` from the repository root: invoking `python tests/path/to/test.py` imported the installed DaCe copy and failed in older scan-sinking code. The working-tree standalone run asserted `dace.__file__` before each file. Its scan tests retained their existing warnings for set-based connectors and an uninitialized `acc` refusal case.

The former `s323_d_single` scan-lifting gap is closed in the working tree. `ForwardStoreToLoad` exposes the computed recurrence, `LoopToScan` emits a CPU `Scan`, and no sequential loop remains. One map builds the scan deltas and coupled `a` output; another writes the seeded `b` result. These maps cannot fuse across the scan. The standalone structural test and the finalized numerical oracle pass, so the obsolete one-map XFAIL now asserts this strict two-phase form without an expected failure.

The later runtime-guard consumer run exposed three `s1232_d_single` compilation failures: an OpenMP `if` clause referred to a triangular map's iterator before the loop declared it. A triangular-map reproducer failed with the same undeclared identifier before the fix. Guards now use only expressions whose free symbols are SDFG arguments visible at region entry. The reproducer, both `s1232_d_single` consumer selections, and the final 103 scheduling, range-privatization, and property tests pass. A separate test confirms that a zero threshold disables the guard.

### TRS4-S OpenMP overhead, 2026-11-30

Fused-fill cleanup removed every remaining `prefix` array and reduced the generated OpenMP region count from 69 to 64, but the earlier gap remained. Attribution on that artifact counted 187 region entries, including 27 range-private scatter regions, and 684 `2 x 2` DGEMM calls per invocation. CPU sampling assigned 53.51% of samples to `libgomp` and 1.23% to BLAS, making OpenMP orchestration the first target.

`DecideCpuParallelAxes` now keeps a symbolically sized map `CPU_Multicore` and records a runtime work condition in `Map.omp_parallel_if`. Ordinary and range-private CPU lowerings emit that condition as an OpenMP `if` clause. The range-private lowering also sizes its bookkeeping team to one on the serial branch. `compiler.cpu.parallel_min_work_per_region=0` disables the guard; the default threshold is 256 iterations. Boolean-relation support in `SymbolicProperty` preserves the condition through JSON serialization.

The final matched eight-thread TRS4-S A/B artifacts are `/tmp/opencode/dace-audit/cpu-s-r5-8t-runtime-if-final-local-20261130` and `/tmp/opencode/dace-audit/cpu-s-r5-8t-runtime-if-final-off-local-20261130`. They include the iterator-visibility restriction, use the same source, and record five steady-state repetitions. Generated code contains 43 conditional OpenMP regions with the guard enabled and zero with it disabled. Every implementation passed initial and later-call numerical validation.

| Implementation | Repetitions (ms) | Median (ms) |
| --- | --- | ---: |
| DaCe, guard threshold 256 | 0.850041, 0.932577, 0.843019, 0.853328, 0.850623 | 0.850623 |
| DaCe, guard disabled | 1.364400, 1.338582, 1.330717, 1.395710, 1.338532 | 1.338582 |
| Numba | 0.768759, 0.616411, 0.440350, 0.423398, 0.461059 | 0.461059 |

The guard reduced DaCe's median by 36.5% in this matched pair. Numba's repetition range was 0.423398--0.768759 ms, so its median is not a stable target. At this point, the remaining DaCe gap included small-GEMM dispatch and serial-branch range-privatization bookkeeping. The follow-up fixes below improved both paths without closing the whole gap.

### Range-private serial reuse, 2026-11-30

Cached range-private spans now restart their ordering before serial reuse. An actual one-thread team updates the shared rows directly, while multithread association and scheduling retain their existing behavior. Standalone C and C++ lowering propagates `omp_parallel_if` and uses the actual team size around the pre-pass, fold, cache maintenance, and cleanup. A serial call preserves cached spans and stale flags for a later multithread call; body pointers fall back to shared storage without dereferencing the cache.

The numerical reproducers cover cached reuse and donor transfers in both standalone languages. Both failed before the standalone lowering fix. All 53 regular and standalone CPF range-privatization tests pass after the shared fix, including all 8 cases in `tests/codegen/cpf/test_range_private_c.py`.

### OpenBLAS small-GEMM dispatch, 2026-11-30

The OpenBLAS expansion now inlines a product only when every matrix dimension is at most 16 and `M*N*K <= 16`. The dimension tests short-circuit the work product before it can overflow. The small arm preserves operand strides, sequential-K `i-k-j` updates, and beta-zero initialization; every other shape takes the unchanged CBLAS call. This runtime policy is separate from the compile-time `SpecializeSmallGEMMs` policy.

Both A/B matrices used eight OpenMP threads, 13 interleaved steady-state samples per arm, direct calls to the generated C ABI, and numerical validation. The baseline was a copy of the same generated source with only `__bmm_small = false`. Artifacts and all samples are in `/tmp/opencode/dace-audit/bmm-dispatch-ab-20261130` and `/tmp/opencode/dace-audit/bmm-work-guard-ab-20261130`. The local OpenBLAS is the pthreads build and warns about nested oversubscription; these ratios describe this machine and configuration.

The former dimension-only `M,N,K <= 32` rule produced the following regression matrix against its BLAS-only source copy:

| Batch, M, N, K | Dispatch median (ms) | BLAS median (ms) | Ratio |
| --- | ---: | ---: | ---: |
| 684, 2, 2, 2 | 0.003450 | 0.003921 | 0.880 |
| 684, 4, 4, 4 | 0.007973 | 0.005639 | 1.414 |
| 684, 4, 8, 8 | 0.021421 | 0.006351 | 3.373 |
| 256, 8, 8, 8 | 0.014531 | 0.003665 | 3.965 |
| 64, 16, 16, 16 | 0.010763 | 0.003956 | 2.720 |
| 16, 32, 32, 32 | 0.020948 | 0.004690 | 4.466 |
| 64, 33, 5, 4 | 0.003782 | 0.003822 | 0.990 |
| 8, 64, 64, 64 | 0.012688 | 0.012683 | 1.000 |

The final 16-MAC guard retained the small-case gains and restored BLAS parity above the cutoff:

| Batch, M, N, K | Dispatch median (ms) | BLAS median (ms) | Ratio |
| --- | ---: | ---: | ---: |
| 684, 2, 2, 2 | 0.003550 | 0.004021 | 0.883 |
| 684, 4, 4, 1 | 0.003814 | 0.005066 | 0.753 |
| 684, 1, 4, 4 | 0.003359 | 0.003855 | 0.871 |
| 684, 2, 3, 3 | 0.004223 | 0.004178 | 1.011 |
| 684, 4, 4, 4 | 0.005584 | 0.005535 | 1.009 |
| 256, 8, 8, 8 | 0.003897 | 0.003875 | 1.006 |
| 64, 16, 16, 16 | 0.003759 | 0.003748 | 1.003 |
| 16, 32, 32, 32 | 0.004656 | 0.004696 | 0.991 |
| 8, 64, 64, 64 | 0.012764 | 0.012794 | 0.998 |

The symbolic boundary reproducer failed against the dimension-only condition and passes with the work guard. The final post-format run passed 19 parameterized OpenBLAS cases plus 6 focused scheduling/dispatch cases in `tests/library/batched_matmul_test.py`, and all 14 cases in `tests/library/matmul_trans_test.py`. The runs retain the known local pthread-OpenBLAS warning. Pre-commit on the owned GEMM and range-private files passes after its automatic formatting edits.

### Final TRS4-S check after both fixes, 2026-11-30

The final matched eight-thread artifacts are `/tmp/opencode/dace-audit/cpu-s-r5-8t-final-gemm-20261130`. The run used the working-tree DaCe and HPCAgent-Bench sources, five steady-state repetitions, and the benchmark's compiled numerical oracle without changing HPCAgent-Bench. Its generated source contains the 16-MAC dispatch and 43 conditional ordinary OpenMP regions. Initial and later-call validation passed for both implementations.

| Implementation | Repetitions (ms) | Median (ms) |
| --- | --- | ---: |
| DaCe, final source | 0.868498, 0.889738, 0.844362, 0.840936, 0.857897 | 0.857897 |
| Numba | 0.665084, 0.804648, 0.703607, 0.412808, 2.219936 | 0.703607 |

The preceding final-dispatch run independently measured DaCe at 0.857185 ms and Numba at 0.558312 ms, also with successful initial and later-call validation. Numba's five-repetition spread is large in both runs. The persistent DaCe time makes the remaining CPU orchestration gap an open investigation, not a stable Numba ratio or a completed performance fix.

The corresponding TRS4-M run is `/tmp/opencode/dace-audit/cpu-m-r3-8t-final-gemm-20261130`, again with eight threads and successful initial and later-call validation. DaCe's repetitions were 0.986490, 0.970179, and 0.929202 ms (median 0.970179 ms); Numba's were 0.725819, 0.896731, and 0.870511 ms (median 0.870511 ms). This size previously took 1.551288 ms under the dimension-only inline rule, so the 16-MAC cutoff removes a substantial larger-input regression, but an 11.4% median gap remains in this three-repetition comparison.

### Post-expansion OpenMP work guards, 2026-11-30

Copy/fill library nodes expand after `DecideCpuParallelAxes`, so their new symbolic CPU maps missed the existing `parallel_min_work_per_region` guard. The shared expansion postprocessing hook now computes the same total work, including pinned inner trips, and calls the same extracted guard-policy helper before small-axis restructuring. This does not change transfer implementation selection, thresholds, or map schedules.

The first fix guarded eight of the 13 remaining TRS4 copies. The others come from `lower_implicit_copies`, which inserted and expanded copy nodes before resolving their schedules. Those nodes were still `Default` during expansion postprocessing and became `CPU_Multicore` only later. Schedule inference now resolves the inserted library nodes before their expansion; the existing post-expansion inference remains in place. The final TRS4-S source has runtime `if` clauses on all 64 emitted OpenMP parallel regions, including the 13 formerly unguarded copies.

The direct symbolic copy and fill reproducers failed with `omp_parallel_if=None`; the implicit symbolic copy reproducer emitted an unguarded pragma. All pass now. The implicit-copy test also executes below and above the 256-element threshold (12 and 4096 elements) and checks every copied value. Twelve distinct guard, threshold, small-axis, copy, and fill cases pass, including both zero-threshold behavior and rejection of an iterator-dependent guard. Seven explicit-copy codegen cases and four targeted CUDA copy cases pass after the inference-order change. The CUDA cases emitted two existing `gpu_block_size` fallback warnings. Changed-file pre-commit passes.

The final matched eight-thread TRS4-S artifacts are `/tmp/opencode/dace-audit/cpu-s-r5-8t-all-expansion-guards-20261130`, with five steady-state repetitions and successful initial and later-call validation:

| Implementation | Repetitions (ms) | Median (ms) |
| --- | --- | ---: |
| DaCe, all expanded maps guarded | 0.758289, 0.803064, 0.701843, 0.699478, 0.705851 | 0.705851 |
| Numba | 0.942967, 0.529598, 0.604159, 0.862245, 0.647631 | 0.647631 |

Against the preceding final-GEMM DaCe run, the median falls by 17.7%. The first three final DaCe repetitions are close to the Numba median, but repetition variation still prevents assigning the residual gap to one stable Numba ratio. Artifacts from the intermediate fix are `/tmp/opencode/dace-audit/cpu-s-r5-8t-expansion-guards-20261130`; they are superseded by the all-guarded run above.

The corresponding M artifacts are `/tmp/opencode/dace-audit/cpu-m-r3-8t-all-expansion-guards-20261130`. DaCe's repetitions were 0.999594, 0.971070, and 0.976360 ms (median 0.976360 ms); Numba's were 0.889567, 0.972413, and 1.096126 ms (median 0.972413 ms), with successful initial and later-call validation. This is consistent with the preceding DaCe M median of 0.970179 ms: the larger copies remain above the threshold and retain their teams.

TRS4-L still needs a separate explanation. Its final-GEMM run in `/tmp/opencode/dace-audit/cpu-l-r3-8t-final-gemm-20261130` measured DaCe at 13.390815 ms and Numba at 6.679503 ms over three validated repetitions. L's expanded copies are above the work threshold, so these grounds do not claim that runtime guards address the L gap.

A static review identified the remaining CBLAS calls at `4 x 4 x 4` as a possible cause. A whole-framework experiment changing only `OPENBLAS_MAX_INLINE_WORK` from 16 to 64 was inconclusive because the two five-repetition distributions overlapped widely. A corrected direct-C-ABI A/B called both generated L libraries in one process, alternated their order for 21 samples per arm, used the benchmark's deterministic seed-19 initializer, and supplied the six non-transient `arange(3)` arguments explicitly. Both arms passed cross-arm numerical checks and took the same ten purification iterations. Their generated C++ differs only at the six dispatch conditions. Artifacts and every sample are in `/tmp/opencode/dace-audit/trs4-l-inline-work-paired-20261130`.

The paired timings do not support the initially recorded direction. With OpenBLAS threading unset, the medians were 13.845013 ms at work 16 and 11.425774 ms at work 64 (64/16 = 0.825). With `OPENBLAS_NUM_THREADS=1` at launch, they were 11.467756 ms and 12.931056 ms (64/16 = 1.128). Per-pair ratios and launch-order subsets also disagree. Thus this whole-program experiment is inconclusive, not evidence for either dispatch rule; the earlier median table quoting 13.182084 ms and 16.586371 ms was incorrect and is withdrawn. The temporary edit was reverted and the production cutoff remains 16 without claiming an L improvement. Use the existing isolated dispatch A/B for the cutoff decision and treat candidate filtering, temporary-producing dataflow, and scatter reductions as separate investigations.

A separate matched DaCe/Numba harness alternated both implementations for 21 samples per arm with eight threads at `OPENBLAS_NUM_THREADS=1`, Numba's workqueue layer, and seed 19. Both passed initial and later-call cross-validation and took ten iterations. Artifacts are in `/tmp/opencode/dace-audit/trs4-l-numba-dace-paired-20261130`; DaCe's median was 14.346432 ms and Numba's 9.447575 ms (DaCe/Numba = 1.519). Timing still varies substantially within the run, so this is evidence of a residual gap, not a stable deployment ratio. The clean baseline-only profile in `/tmp/opencode/dace-audit/trs4-l-baseline-openblas1-perf-20261130` concentrates samples in the sparse scatter regions, OpenMP waits/order discovery, and small GEMMs. It does not isolate one dominant routine or justify changing the dispatch cutoff.

### Range-private ownership discovery, 2026-11-30

`Order::own()` now uses the key bounds already computed by `Order::note()` when the chosen order is unsorted. The final `ckmin/ckmax` scan is skipped only when that unsorted chunk was not moved; sorted orders and moved cuts still rescan their actual selected iterations. No sentinel, sampling, sorting, scheduling, privatization, or fold-order rule changed.

The standalone driver in `/tmp/opencode/dace-audit/range-private-own-bounds-20261130` compiles the saved pre-change header and the new header separately. Their per-thread chunk bounds, iteration-order hashes, spans, update counts, and ownership flags are identical for an unsorted unmoved order, an unsorted moved cut, a sorted order, and an all-keyless order. The sanitized new run is also identical. The focused range-privatization file passes all 45 cases and its eight plain-C/C++ standalone cases pass. Changed-file pre-commit passes.

The TRS4-L A/B uses two freshly compiled libraries with byte-identical generated C++ and only that header different; the pre-change header is saved under the same artifact directory. Both arms passed initial and later-call numerical validation against Numba and took ten iterations. Each arm has 36 samples with eight OpenMP/Numba threads and one OpenBLAS thread. With Numba's workqueue layer, the before/after/Numba medians were 12.452030/11.589320/9.558971 ms (after/before = 0.931, after/Numba = 1.212). An independent TBB-layer run measured 14.442003/14.079871/8.593532 ms (after/before = 0.975, after/Numba = 1.638). Timing remains highly variable: the corresponding medians of the per-cycle after/before ratios are 0.938 and 0.988, with 24/36 and 19/36 pairs faster after the change. These runs support a modest ownership-discovery saving, not a guaranteed 3–7% whole-kernel gain; TRS4-L remains above Numba and the separate product-recomputation and masked-candidate investigations remain open.

### GPU scheduling regressions, 2026-11-30

A fresh local GPU run with build folder `/tmp/opencode/dace-audit/gpu-finalization-recheck-20261130` passed `tests/gpu_specialization/coarsen_kernel_threads_test.py` (9 passed, 60.39 s) and `tests/gpu_specialization/tile_kernels_coalesced_test.py` (8 passed, 42.47 s). These tests cover internal thread-block scheduling and coalesced lowering on the working-tree pipeline. They are correctness and structural results; no new GPU timing comparison was made.

### Open investigations

Mixed producer-plus-library CTA lowering remains limited by the absence of an expansion-aware lane scope and barrier design. The intermittent CUDA Tile abort still lacks a stable reproducer; the isolated ragged, non-divisible-extent case passed with launch blocking. These are unresolved investigations, not correctness or performance verdicts.
