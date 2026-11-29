# Handoff: StateScan chunking (kmp), 2026-11-29

Status: open. kmp was dropped from the E3 A/A study for this. The study runs gem + qe_addusxx_g instead.
The short entry is in `canon_perf_gaps.md` ("State scan: a fixed 256 chunks").

## What is wrong

`LoopToStateScan` (`dace/transformation/passes/loop_to_state_scan.py`, run at `canonicalize/pipeline.py:761,777`)
turns kmp's text loop into a `StateScan` of kind `FINITE`. The node is defined in
`dace/libraries/standard/nodes/state_scan.py`, and its expansion runs in three phases:

1. Each chunk tabulates its end state for every start state. This is `count` (= M) runs per chunk, done in
   parallel.
2. One thread composes the tables from `_init` into the start state of each chunk.
3. Each chunk reruns from its start state and records every state.

That is `(count + 1) * N` steps against `N` for the sequential loop (module docstring).

The chunk count is `StateScan.chunks = SymbolicProperty(default=256)` (`state_scan.py:573`). No pass sets it from
the device. The only override is `ExpandCUDABlock` (`block_chunks`, `state_scan.py:499`), for a scan that runs
inside a kernel.

Measured and read on the renders made with dace extended 5b74516f7 / 2cc1c41b5 (cache
`cpf-workspace/.cache/runs-dace-aa-106/cpf`):

- **C:** verify at preset S gives 1.25-1.28x. Phases 1 and 3 are `omp parallel for` over 256 chunks, and phase 1
  does M-fold work. At preset XL (N = 520M, M = 20) the extra work is 21x.
- **lean HIP:** phase 1 is 256 x M lanes, and phase 3 is 256 threads that each step about N/256 symbols in
  sequence (500k at preset M, 2M at XL). The GPU stays nearly idle. Not yet graded on a GPU; expected to lose to
  the reference.
- The judge grades at preset `XL+fuzz` (`config.yaml` `preset`), so XL is the size that counts.

## Example: the kmp text loop

The kernel is `hpcagent_bench/benchmarks/scientific_computing/finite_state_machine/kmp/kmp_numpy.py` (HB). Its text
loop is the recurrence that becomes the `StateScan`. The state `q` takes `M` values, and one step reads one symbol:

```python
count = 0
q = 0
for i in range(N):
    while q > 0 and pattern[q] != text[i]:
        q = fail[q - 1]
    if pattern[q] == text[i]:
        q += 1
    if q == M:
        count += 1
        q = fail[q - 1]
matches[0] = count
```

`LoopToStateScan` splits this into the scan of `q` (kind `FINITE`, `count = M`) and a parallel `+` reduction of
`count` over the recorded states.

## Sample: the rendered forms

Both forms are in `cpf-workspace/.cache/runs-dace-aa-106/cpf` (rendered at dace extended 5b74516f7):

- C: `73/73dcdc51.../kmp_fp64_cpf.c` (`verified-2.json`: ok, 1.25x at preset S).
- lean HIP: `48/483559ec.../kmp_fp64_cpf.hip` (not graded).

C driver, `kmp_fp64_cpf.c:248-276`. Every `256` is the default `StateScan.chunks`:

```c
// state scan: a finite-state or linear recurrence run as a parallel prefix over blocks
#pragma omp parallel for
for (int64_t c = 0; c < 256; c += 1) {          // phase 1: one end-state table per chunk
    for (int64_t j = 0; j < M; j += 1) {        //   M start states: M-fold work
        f0(&fail[0], &pattern[0], &text[0], &arr9[0], M, N, c, j);
    }
}
arr10[0] = arr1;
// sequential -- proven dependence on arr10[c3]
for (int64_t c3 = 0; (c3 < 256); c3 = (c3 + 1)) {   // phase 2: compose the chunk tables
    arr10[(c3 + 1)] = arr9[((c3 * M) + arr10[c3])];
}
arr0[N] = arr10[256];
#pragma omp parallel for
for (int64_t c2 = 0; c2 < 256; c2 += 1) {        // phase 3: rerun each chunk, record every state
    f1(&fail[0], &pattern[0], &arr10[0], &text[0], &arr0[0], M, N, c2);
}
```

`f0` and `f1` step `i` over `[c * ceil(N/256), min((c+1) * ceil(N/256), N))` (`kmp_fp64_cpf.c:62,106`).

lean HIP launches, `kmp_fp64_cpf.hip:494-502`:

```cpp
kmp_fp64_block_table_0_6_7<<<dim3(int_ceil(M, 128), 256, 1), dim3(128, 1, 1), 0>>>(...);  // phase 1: 256 x M lanes
kmp_fp64_compose_0_7_7<<<dim3(1, 1, 1), dim3(1, 1, 1), 0>>>(...);                         // phase 2: one thread
kmp_fp64_block_states_0_8_8<<<dim3(2, 1, 1), dim3(128, 1, 1), 0>>>(...);                  // phase 3: 256 threads in all
kmp_fp64_single_state_body_map_0_3_24<<<dim3(cpf_min(880, int_ceil(N, 256)), ...), dim3(256, 1, 1), 0>>>(...);
```

The `880` in the count reduction comes from the device's resident blocks, which is the machine fact fix (a) needs.
Phase 3 runs on 2 blocks of 128 threads, and each thread steps `ceil(N/256)` symbols in sequence.

What fix (b) would emit instead, with `W = M - 1` and `C` chunks taken from the device:

```c
#pragma omp parallel for
for (int64_t c = 0; c < C; c += 1) {
    int64_t begin = c * ceil(N, C), end = min(begin + ceil(N, C), N);
    int64_t q = 0;                                   // the initial state
    for (int64_t i = max(begin - W, 0); i < end; i += 1) {
        q = step(q, text[i]);                        // the loop body above
        if (i >= begin) states[i] = q;               // the halo's W states are discarded
    }
}
```

The halo start is only correct for `c = 0` or `begin >= W`, and for a history proven bounded by `W`.

## Fix (a): chunk count from the device (small, general)

Choose `chunks` where the node is created (`loop_to_state_scan.py:88,93`), or in the CPU/GPU expansions, from
machine facts. There must be no new hard-coded device constant (rule: GPU passes stay general across GPUs; compute
the resident CTA count).

- **CPU:** `cores * ITERATIONS_PER_THREAD` (`cpu_specialization/machine.py:42`), capped so that a chunk holds
  at least a few thousand iterations.
- **GPU:** enough chunks to fill the resident threads of the device (resident CTAs x `GPU_BLOCK_THREADS`, from
  the device query the GPU passes already use), capped by `ceil(N / min_chunk)`.
- **Phase 2:** with many chunks, the sequential compose (`counted_loop("compose_blocks", ...)`,
  `state_scan.py:140,271`) becomes a cost of `chunks` table lookups. That is still cheap for ~1e5 chunks. If it
  shows up, compose hierarchically (a second StateScan over the chunk tables).
- **Effect:** the GPU form becomes parallel. The CPU form still does M-fold work.
- **Test:** a FINITE scan's expansion takes its chunk count from the machine model, not 256.

## Fix (b): bounded-history halo chunks (work-optimal)

A FINITE recurrence whose state after step k depends only on the inputs `k-W+1..k` (bounded history W) needs no
tables. Each chunk starts from the initial state W iterations before its own begin, runs the step sequentially,
and keeps the states from its begin on. That is `N + chunks * W` steps, it scales to any chunk count, and it has no
phase 2.

- **KMP:** the automaton state is the length of the longest pattern prefix that is a suffix of the text read so far,
  so it is at most M - 1 and depends only on the last M - 1 symbols. W = M - 1, with initial state 0.
- **Needs:** a proof that the history is bounded, i.e. that running from any state over the same W inputs
  synchronizes to one state. For a FINITE step this can be checked on the step tables. The analysis is in
  `dace/transformation/passes/analysis/finite_state.py`: check that the W-fold composition of the per-symbol
  transition is constant in the start state. A symbolic W needs care; M is a kernel argument.
- **Design decision:** a new `StateScanKind` (for example `BOUNDED_HISTORY` with a `history` property) versus an
  expansion choice on `FINITE`. Per the standing rule, first check whether a small SDFG pass can do it.
- **Test:** for kmp-style steps, the expansion runs `N + chunks * W` steps and matches the sequential loop on random
  texts, including matches that straddle chunk boundaries.

## How to check a fix

Render on login with the workspace `.venv`, which uses the dace submodule. Use the `CXX`/`CC`/`OPENBLAS_DIR`
environment from the A/A renders:

    python -m hpcagent_bench.cpf.prerender render --kernels scientific_computing/finite_state_machine/kmp/kmp --cache <C> --target cpu
    python -m hpcagent_bench.cpf.prerender render --kernels scientific_computing/finite_state_machine/kmp/kmp --cache <C> --target gpu --form lean
    HPCAGENT_BENCH_SERVICE_PRESET=S python -m hpcagent_bench.cpf.verify --cache <C> --kernels kmp --language c

Grade HIP on a GPU node (a `prepare.sbatch --steps cpf --language hip --cpf-form lean` line). Preset S is too
small to show the chunking. Time preset M or XL against the reference.
