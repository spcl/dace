# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Regression tests for the (numerically verified) canonicalization/frontend fixes
landed for the npbench+polybench corpus.

Only the fixes confirmed value-preserving are pinned here:

* generic-name mints dodge tasklet connectors (fixed symm) -- pinned in
  ``tests/sdfg/find_new_name_connectors_test.py`` since the opt-in
  ``find_new_name_avoiding_connectors`` redesign.
* bare-name dtype casts (``f32(0)`` where ``f32 = dace.float32``) parse
  (newast.py) -- fixed azimint_naive/resnet parsing.

NOTE: three earlier fix attempts (expand_nested_sdfg_inputs WCR handling,
split_tasklets symbol-only-substatement anchoring, isolate_nested_sdfg re-clone
guard) were REVERTED -- they let canonicalization *complete* but produced silent
miscompiles (atax/cholesky/correlation/covariance numerically wrong, correlation
-inf). Loud failure beats a silent wrong answer; those kernels canon-fail again
until a value-preserving fix is found. Do not re-add their tests without a numeric
(canon-output == baseline-output) assertion.
"""

import os

os.environ.setdefault("MPI4PY_RC_INITIALIZE", "0")
os.environ.setdefault("OMPI_MCA_pml", "ob1")
os.environ.setdefault("OMPI_MCA_btl", "self,vader")
os.environ.setdefault("UCX_VFS_ENABLE", "n")

import numpy as np

import dace


# Reproducer: fix(canonicalize): REVERT 3 numerically-unsound fixes (silent miscompiles); keep verified... (b81ad9d538)
def test_bare_name_dtype_cast_parses():
    """A dtype typeclass bound to a plain name and used as a cast (``f32(0)``)
    must parse like the attribute form ``dace.float32(0)`` (regression: npbench
    ``dc_float(0)`` -> 'Unexpected call expression type Constant: float')."""
    N = dace.symbol("N")
    f32 = dace.float32

    @dace.program
    def caster(a: dace.float64[N]):
        return a + f32(0)

    sdfg = caster.to_sdfg()  # used to raise TypeError during parsing
    a = np.ones(8, dtype=np.float64)
    assert np.allclose(sdfg(a=a, N=8), a)


def test_finalize_does_not_persist_reduction_scalar():
    """``finalize_for_target`` must not leave a scalar / length-1 array in persistent
    storage. A size-1 WCR accumulator made persistent lands in the state struct
    (``__state->x``) and breaks the OpenMP ``reduction(op:var)`` clause -- the go_fast
    ``trace`` failure (``reduction(+:__state->__0_trace)`` did not compile). The
    accumulator must stay a non-persistent (register) local."""
    from dace.transformation.passes.canonicalize.finalize import finalize_for_target
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    Nsym = dace.symbol("N", dtype=dace.int64)

    @dace.program
    def reduce_prog(a: dace.float64[Nsym]):
        s = 0.0
        for i in range(Nsym):
            s += a[i]
        return a + s

    sdfg = reduce_prog.to_sdfg(simplify=False)
    sdfg = canonicalize(
        sdfg,
        validate=True,
        target="cpu",
        peel_limit=4,
        interchange_carry_with_map=True,
        scatter_to_guarded_maps=True,
    )
    finalize_for_target(sdfg, "cpu")

    persistent_scalars = [
        f"{sd.label}:{nm}"
        for sd in sdfg.all_sdfgs_recursive()
        for nm, desc in sd.arrays.items()
        if desc.transient and desc.total_size == 1 and desc.lifetime == dace.dtypes.AllocationLifetime.Persistent
    ]
    assert not persistent_scalars, f"finalize left size-1 transient(s) persistent: {persistent_scalars}"

    # And it compiles: the reduction accumulator is a local lvalue, not __state->.
    csdfg = sdfg.compile()
    n = 256
    rng = np.random.default_rng(0)
    a = rng.random(n)
    assert np.allclose(csdfg(a=a, N=n), a + a.sum())


# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_finalize_selects_openmp_for_reduce():
    """``finalize_for_target`` must select the ``OpenMP`` implementation for a lifted ``Reduce``
    library node on CPU -- never the default ``pure`` (which builds a single-scalar WCR map that
    lowers to a serialized ``omp critical`` for min/max or a contended ``omp atomic`` for sum,
    100-3000x slower).

    ``ExpandReduceOpenMP`` lowers onto the ``dace::reduce`` runtime facility, so a full reduction
    is ONE ``::dace::reduce::<op>(base, count, stride, seed)`` call and the ``reduction`` clause
    lives in ``dace/reduction.h``. Both halves are pinned here -- the PARALLEL entry point in the
    generated file (the ``seq::`` one is for a call re-entered by an enclosing parallel scope, and
    would serialize this reduction) and the clause at its home -- plus no ``omp atomic`` /
    ``omp critical`` / per-element ``reduce_atomic`` on the accumulator, and bit-exactness vs
    numpy."""
    import numpy as np

    from dace.libraries.standard.nodes.reduce import Reduce
    from dace.transformation.passes.canonicalize.finalize import finalize_for_target
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    header = os.path.join(os.path.dirname(os.path.abspath(dace.__file__)), "runtime", "include", "dace", "reduction.h")
    with open(header) as f:
        header_src = f.read()

    Nsym = dace.symbol("N", dtype=dace.int64)

    for op, npfn, clause_op in (("sum", np.sum, "+"), ("max", np.max, "max")):

        @dace.program
        def reducer(a: dace.float64[Nsym]):
            return npfn(a)

        sdfg = reducer.to_sdfg(simplify=False)
        sdfg = canonicalize(
            sdfg,
            validate=True,
            target="cpu",
            peel_limit=4,
            interchange_carry_with_map=True,
            scatter_to_guarded_maps=True,
        )
        finalize_for_target(sdfg, "cpu")

        reduces = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Reduce)]
        assert reduces, f"{op}: canonicalize should lift the loop-reduction to a Reduce library node"
        assert all(n.implementation == "CPU" for n in reduces), (
            f"{op}: Reduce must be CPU, got {[n.implementation for n in reduces]}"
        )

        code = sdfg.generate_code()[0].clean_code
        assert f"::dace::reduce::{op}(" in code, (
            f"{op}: no ::dace::reduce::{op}() call -- the reduce did not lower through the runtime facility"
        )
        assert f"::dace::reduce::seq::{op}(" not in code, (
            f"{op}: sequential entry point emitted for a reduction that is the outermost parallel work"
        )
        assert f"reduction({clause_op} : acc)" in header_src, (
            f"{op}: reduction({clause_op}:...) clause dropped from dace/reduction.h"
        )
        assert "reduce_atomic" not in code, f"{op}: reduction must not fall back to a per-element atomic"
        assert "#pragma omp atomic" not in code, f"{op}: reduction must not fall back to omp atomic"
        assert "#pragma omp critical" not in code, f"{op}: reduction must not fall back to omp critical"

        rng = np.random.default_rng(0)
        a = rng.random(4096)
        got = np.asarray(sdfg.compile()(a=a, N=4096)).reshape(())
        assert np.allclose(got, npfn(a)), f"{op}: reduction not bit-exact vs numpy"


# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_finalize_selects_openmp_scan_for_prefix_scan():
    """``finalize_for_target`` must lower a lifted prefix ``Scan`` to the parallel ``CPU``
    expansion (OpenMP 5.0 ``reduction(inscan, ...)`` + ``#pragma omp scan``), never the serial
    ``pure`` loop. Bit-exact vs ``np.cumsum``."""
    import numpy as np

    from dace.libraries.standard.nodes.scan import Scan
    from dace.transformation.passes.canonicalize.finalize import finalize_for_target
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    Nsym = dace.symbol("N", dtype=dace.int64)

    @dace.program
    def prefix_sum(a: dace.float64[Nsym], out: dace.float64[Nsym]):
        out[0] = a[0]
        for i in range(1, Nsym):
            out[i] = out[i - 1] + a[i]

    sdfg = prefix_sum.to_sdfg(simplify=False)
    sdfg = canonicalize(
        sdfg,
        validate=True,
        target="cpu",
        peel_limit=4,
        interchange_carry_with_map=True,
        scatter_to_guarded_maps=True,
    )
    finalize_for_target(sdfg, "cpu")

    scans = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Scan)]
    assert scans, "canonicalize should lift the prefix-sum loop to a Scan library node"
    assert all(n.implementation == "CPU" for n in scans), (
        f"Scan must use the parallel CPU (OpenMP-scan) expansion, got {[n.implementation for n in scans]}"
    )

    rng = np.random.default_rng(0)
    a = rng.random(4096)
    out = np.zeros(4096)
    sdfg.compile()(a=a, out=out, N=4096)
    assert np.allclose(out, np.cumsum(a)), "prefix scan not bit-exact vs np.cumsum"


# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_finalize_nested_reduction_stays_sequential():
    """A reduction NESTED inside a parallel map (per-row sum) must lower to the sequential ``pure``
    accumulate -- adhering to its ``Sequential`` schedule -- NOT ``OpenMP``. An ``OpenMP`` reduction
    here would open a nested ``#pragma omp parallel`` per outer iteration (the "constant parallel
    reductions" slowdown). The generated code must contain exactly one parallel region (the outer
    map), and the result stays bit-exact."""
    import numpy as np

    from dace.libraries.standard.nodes.reduce import Reduce
    from dace.transformation.passes.canonicalize.finalize import finalize_for_target
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    Nsym = dace.symbol("N", dtype=dace.int64)

    @dace.program
    def rowsum(A: dace.float64[Nsym, Nsym], y: dace.float64[Nsym]):
        for i in range(Nsym):
            acc = 0.0
            for j in range(Nsym):
                acc += A[i, j]
            y[i] = acc

    sdfg = rowsum.to_sdfg(simplify=False)
    sdfg = canonicalize(
        sdfg,
        validate=True,
        target="cpu",
        peel_limit=4,
        interchange_carry_with_map=True,
        scatter_to_guarded_maps=True,
    )
    finalize_for_target(sdfg, "cpu")

    reduces = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Reduce)]
    assert all(n.implementation != "CPU" for n in reduces), (
        f"a nested (Sequential-scheduled) Reduce must not be CPU, got {[n.implementation for n in reduces]}"
    )
    code = sdfg.generate_code()[0].clean_code
    assert code.count("#pragma omp parallel") == 1, (
        f"expected one parallel region (outer map), got {code.count('#pragma omp parallel')} (nested reduction?)"
    )

    rng = np.random.default_rng(0)
    A = rng.random((256, 256))
    y = np.zeros(256)
    sdfg.compile()(A=A, y=y, N=256)
    assert np.allclose(y, A.sum(axis=1)), "nested row-sum not bit-exact"


#: Fork/join break-even pinned for the reduction below, in iterations. Deliberately NOT the schema
#: default: ``CalibrateCpuThresholds`` rescales the threshold to the host's physical core count (64
#: on a two-core runner, 2304 on a 72-core node) and writes it to the PROCESS config, but only while
#: the key still equals the default -- so a non-default pin is also what stops the ``canonicalize``
#: call inside the block from moving the threshold out from under the assertion.
REDUCTION_BREAK_EVEN = 512

#: Extent of the nussinov-shaped nest below. Its k-reduction runs REDUCTION_EXTENT iterations, a literal below
#: ``SMALL_CONSTANT_EXTENT``: too few to share out. At 128 the few-trip wavefront map around it hands the team to it
#: (``DecideCpuParallelAxes`` rule 1), as ``finalize_for_target`` already did before it.
REDUCTION_EXTENT = 32


# Reproducer: canon: pin nested-in-sequential-loop reductions sequential (fix nussinov 344x regression) (086c089fc3)
def test_reduction_in_sequential_loop_is_not_parallelized():
    """The k-reduction re-entered once per ``(i, j)`` must not open an OpenMP region of its own.

    This is polybench ``nussinov``'s ``table[i,j] = max(..., table[i,k] + table[k+1,j])`` shape, and
    lifting its k-reduction to a parallel map forks once per outer iteration. Measured on this nest
    at 8 threads: 180.4 ms parallel against 37.1 ms sequential at N=400, a 4.9x loss.

    Asserted as the two stages it is: ``canonicalize`` takes PARALLEL wherever the choice is open,
    so the k-reduction comes out of it holding a region, and ``cpu_specialize`` is what takes the
    region away. Checking only the end state would pass just as well if canonicalization had made
    the CPU's decision for it, which is the thing the split exists to prevent.

    The extent is a CONSTANT below ``SMALL_CONSTANT_EXTENT`` because that is the only input the decision
    reads: the few-trip wavefront map around the reduction hands the team only to a wider body map (rules 1
    and 3 of :mod:`~dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes`, which compare
    a map's OWN iteration count against it and assume a SYMBOLIC count
    is big enough) -- correctly so: the same nest measured 2526 ms parallel against 2744 ms
    sequential at N=1400. Both enclosing loops carry the dependence and stay loops; neither is
    ``pinned_sequential``, that pin having been retired with ``PinNestedSequentialLoops`` -- the
    schedule below is the assertion, not the flag.
    """
    from dace.sdfg import nodes as nd
    from dace.sdfg.state import LoopRegion
    from dace.transformation.passes.canonicalize.finalize import finalize_for_target
    from dace.transformation.passes.canonicalize.pipeline import canonicalize
    from dace.transformation.passes.cpu_specialization.pipeline import cpu_specialize

    @dace.program
    def nussinov_shaped(
        A: dace.float64[REDUCTION_EXTENT, REDUCTION_EXTENT], out: dace.float64[REDUCTION_EXTENT, REDUCTION_EXTENT]
    ):
        for i in range(1, REDUCTION_EXTENT):
            for j in range(1, REDUCTION_EXTENT):
                out[i, j] = out[i, j - 1] + out[i - 1, j]  # carried on BOTH i and j -> both sequential
                for k in range(REDUCTION_EXTENT):
                    # in-place compute-then-accumulate max-reduction over k (nussinov's shape)
                    out[i, j] = max(out[i, j], A[i, k] + A[k, j])

    with dace.config.set_temporary("compiler", "cpu", "parallel_min_work_per_region", value=REDUCTION_BREAK_EVEN):
        assert int(dace.Config.get("compiler", "cpu", "parallel_min_work_per_region")) == REDUCTION_BREAK_EVEN, (
            "DACE_compiler_cpu_parallel_min_work_per_region overrides the pin, so the reduction no "
            "longer sits below the break-even; unset it to run this test"
        )
        sdfg = nussinov_shaped.to_sdfg(simplify=False)
        sdfg = canonicalize(
            sdfg,
            validate=True,
            target="cpu",
            peel_limit=4,
            interchange_carry_with_map=True,
            scatter_to_guarded_maps=True,
        )

        assert any(isinstance(c, LoopRegion) for c in sdfg.all_control_flow_regions(recursive=True)), (
            "the carried nest collapsed entirely; this test no longer exercises the cost model"
        )

        # The k axis is the only map spanning the whole extent -- a wavefront map, where WavefrontSkew
        # made one, spans a diagonal whose length is symbolic in the skew step.
        def reduction_map():
            over_k = [
                n.map
                for n, _ in sdfg.all_nodes_recursive()
                if isinstance(n, nd.MapEntry) and n.map.range.num_elements() == REDUCTION_EXTENT
            ]
            assert len(over_k) == 1, (
                f"expected exactly one map over the k axis, got {[(m.params, str(m.range)) for m in over_k]}"
            )
            return over_k[0]

        assert reduction_map().schedule != dace.dtypes.ScheduleType.Sequential, (
            "canonicalization decided the CPU's fork/join question; it must leave the choice parallel"
        )

        cpu_specialize(sdfg)
        assert reduction_map().schedule == dace.dtypes.ScheduleType.Sequential, (
            f"the k-reduction kept its own region per (i, j): {reduction_map().schedule}"
        )

        finalize_for_target(sdfg, "cpu")
        code = sdfg.generate_code()[0].clean_code
        assert "reduction(max:" not in code, (
            "codegen emitted a per-(i, j) OpenMP max reduction despite the Sequential schedule"
        )

        csdfg = sdfg.compile()

    rng = np.random.default_rng(0)
    A = rng.random((REDUCTION_EXTENT, REDUCTION_EXTENT))
    out = rng.random((REDUCTION_EXTENT, REDUCTION_EXTENT))
    # max is associative and exact, so the oracle may take the k axis as one numpy reduction; only
    # the carried (i, j) recurrence has to run element by element.
    best = np.max(A[:, :, None] + A[None, :, :], axis=1)
    ref = out.copy()
    for i in range(1, REDUCTION_EXTENT):
        for j in range(1, REDUCTION_EXTENT):
            ref[i, j] = max(ref[i, j - 1] + ref[i - 1, j], best[i, j])
    got = out.copy()
    csdfg(A=A, out=got)
    assert np.array_equal(got, ref), "nested sequential reduction not bit-exact"


# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_finalize_never_selects_mkl_prefers_openblas():
    """The canonicalize perf tail must never pick ``MKL`` -- it prefers OpenBLAS (and OpenMP /
    HPTT / cuBLAS). A large matmul lowers to OpenBLAS, and no library node is left on ``MKL``."""
    from dace.sdfg import nodes
    from dace.transformation.passes.canonicalize.finalize import canonicalize_fast_library_priority, finalize_for_target

    assert "MKL" not in canonicalize_fast_library_priority(dace.dtypes.DeviceType.CPU)

    Nsym = dace.symbol("N")

    @dace.program
    def gemm(a: dace.float64[Nsym, Nsym], b: dace.float64[Nsym, Nsym], c: dace.float64[Nsym, Nsym]):
        c[:] = a @ b

    sdfg = gemm.to_sdfg(simplify=True)
    finalize_for_target(sdfg, "cpu", validate=False)
    lib_impls = [n.implementation for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.LibraryNode)]
    assert "MKL" not in lib_impls, f"MKL must never be selected, got {lib_impls}"
    assert "Planned" in lib_impls, f"large matmul should lower to OpenBLAS (its shape-planned call), got {lib_impls}"


# Reproducer: Split the index set at a range guard, and retarget four stale canonicalize tests (12a26a39fe)
def test_offload_to_gpu_sets_domain_matched_block_and_finalize_generates_cuda():
    """``offload_to_gpu`` must move the nest onto the device and choose a thread-block matching the
    iteration domain (an ``N x N`` map -> one warp wide and several warps deep, not the ``32,1,1``
    default), after which ``finalize_for_target(sdfg, 'gpu')`` generates CUDA. The device move is a
    step of its own -- finalize refuses an SDFG that has not had it. Codegen-only (no device
    needed); idempotent."""
    from dace.codegen.common import gpu_warp_size
    from dace.sdfg import nodes
    from dace.transformation.passes.canonicalize.finalize import finalize_for_target, offload_to_gpu
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    Nsym = dace.symbol("N", dtype=dace.int64)

    @dace.program
    def madd(a: dace.float64[Nsym, Nsym], b: dace.float64[Nsym, Nsym], c: dace.float64[Nsym, Nsym]):
        for i in range(Nsym):
            for j in range(Nsym):
                c[i, j] = a[i, j] + b[i, j]

    sdfg = madd.to_sdfg(simplify=False)
    canonicalize(sdfg, validate=True, target="gpu")
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu", validate=True)

    gpu_maps = [
        n
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.MapEntry) and n.map.schedule == dace.dtypes.ScheduleType.GPU_Device
    ]
    assert gpu_maps, "offload_to_gpu should move the loop nest to a GPU_Device map"
    # Both extents are symbolic, so the domain counts as square: 256 threads, half a warp on the contiguous axis.
    lanes = gpu_warp_size() // 2
    want = [lanes, 256 // lanes, 1]
    assert any(n.map.gpu_block_size == want for n in gpu_maps), (
        f"N x N map should get a {want[0]}x{want[1]} block, got {[n.map.gpu_block_size for n in gpu_maps]}"
    )
    titles = [c.title for c in sdfg.generate_code()]
    assert any("cuda" in t.lower() for t in titles), f"expected CUDA codegen, got {titles}"

    # Idempotent: offloading and finalizing again does not double-offload / crash.
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu", validate=True)


def test_a_buffer_only_a_guard_admits_is_persistent_and_sized_at_least_zero():
    """``tmp`` (``N - 4`` elements) exists only under ``N > 4``: it is Persistent, allocated with ``Max(0, N - 4)``
    elements, so an ``N`` the guard rejects allocates nothing and an ``N`` it admits computes."""
    from dace.transformation.passes.canonicalize.finalize import finalize_transient_storage

    N = dace.symbol("N")

    @dace.program
    def guarded(A: dace.float64[N], B: dace.float64[N]):
        if N > 4:
            tmp = np.ndarray([N - 4], dtype=np.float64)
            for i in dace.map[0 : N - 4]:
                tmp[i] = A[i + 4] * 2.0
            for i in dace.map[0 : N - 4]:
                B[i + 4] = tmp[N - 5 - i] + 1.0

    sdfg = guarded.to_sdfg(simplify=True)
    finalize_transient_storage(sdfg, dace.dtypes.DeviceType.CPU)
    (tmp,) = [d for sd in sdfg.all_sdfgs_recursive() for n, d in sd.arrays.items() if n == "tmp"]
    assert tmp.lifetime == dace.dtypes.AllocationLifetime.Persistent
    assert "Max" in str(tmp.total_size)
    for n in (2, 9):
        A, B = np.arange(n, dtype=np.float64), np.zeros(n)
        sdfg(A=A, B=B, N=n)
        expected = np.zeros(n)
        if n > 4:
            expected[4:] = (A[4:] * 2.0)[::-1] + 1.0
        assert np.array_equal(B, expected)


def test_a_persistent_accumulator_of_a_parallel_map_is_reduced_through_a_local_alias():
    """A column sum into a transient of a size fixed for the run: the accumulator stays Persistent, and the map reduces
    into it with an OpenMP clause on a local pointer to the state-struct member rather than atomically. Every output
    reads ``acc[0]``, so no consumer iteration holds one column's finished sum and the sum is not fused into it."""
    from dace.transformation.passes.canonicalize.finalize import finalize_for_target
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    N = dace.symbol("N")

    @dace.program
    def column_sum(A: dace.float64[N, 8], out: dace.float64[8]):
        acc = np.zeros(8)
        for i in dace.map[0:N]:
            acc += A[i]
        out[:] = acc * 2.0 + acc[0]

    sdfg = column_sum.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True, validate_all=False, target="cpu", nonnegative_symbols=["N"])
    finalize_for_target(sdfg, "cpu", validate=True)
    accumulators = [
        d for sd in sdfg.all_sdfgs_recursive() for d in sd.arrays.values() if d.transient and d.total_size == 8
    ]
    assert accumulators and all(d.lifetime == dace.dtypes.AllocationLifetime.Persistent for d in accumulators)
    code = sdfg.generate_code()[0].clean_code
    assert "reduction(+:__rd_" in code, code

    A = np.random.default_rng(7).random((1000, 8))
    out = np.zeros(8)
    sdfg(A=A, out=out, N=1000)
    assert np.allclose(out, A.sum(axis=0) * 2.0 + A[:, 0].sum())


# Reproducer: canon+vectorizer: masked-reduce/s212/s279 fixes, fast-canon removal, finalize_transient_st... (a5f9a5a828)
def test_finalize_transient_storage_converts_len1_transient_array_to_scalar():
    """``finalize_transient_storage`` converts every length-1 *transient* array to a Scalar
    (a single internal value belongs in a scalar, not a heap array), while leaving a
    length-1 *non-transient* array (an SDFG-external return / handle) as an Array."""
    from dace import data as ddata
    from dace.transformation.passes.canonicalize.finalize import finalize_transient_storage

    sdfg = dace.SDFG("fin_len1")
    sdfg.add_array("A", [4], dace.float64)  # non-transient input
    sdfg.add_array("keep", [1], dace.float64)  # non-transient len-1 -> stays an Array
    sdfg.add_array("acc", [1], dace.float64, transient=True)  # transient len-1 -> becomes a Scalar
    st = sdfg.add_state()
    a, acc, keep = st.add_access("A"), st.add_access("acc"), st.add_access("keep")
    t = st.add_tasklet("t", {"x"}, {"y"}, "y = x")
    st.add_edge(a, None, t, "x", dace.Memlet("A[0]"))
    st.add_edge(t, "y", acc, None, dace.Memlet("acc[0]"))
    t2 = st.add_tasklet("t2", {"x"}, {"y"}, "y = x")
    st.add_edge(acc, None, t2, "x", dace.Memlet("acc[0]"))
    st.add_edge(t2, "y", keep, None, dace.Memlet("keep[0]"))
    sdfg.validate()

    finalize_transient_storage(sdfg, dace.dtypes.DeviceType.CPU)

    assert isinstance(sdfg.arrays["acc"], ddata.Scalar), "len-1 transient array must become a Scalar"
    assert isinstance(sdfg.arrays["keep"], ddata.Array), "non-transient len-1 array must stay an Array"
    leftover = [
        f"{sd.label}:{n}"
        for sd in sdfg.all_sdfgs_recursive()
        for n, d in sd.arrays.items()
        if d.transient and isinstance(d, ddata.Array) and d.total_size == 1
    ]
    assert not leftover, f"len-1 transient arrays left unconverted: {leftover}"
    sdfg.validate()
