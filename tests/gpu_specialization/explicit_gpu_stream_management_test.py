# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for explicit GPU stream assignment and stream sync insertion."""

import numpy as np
import pytest
from ordered_set import OrderedSet

import dace
from dace.codegen import common
from dace.libraries.blas.nodes.matmul import MatMul
from dace.libraries.linalg.nodes.cholesky import Cholesky
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.libraries.standard.nodes.fill import FillLibraryNode
from dace.transformation.interstate import StateFusionExtended
from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.gpu_specialization.gpu_stream_scheduling import (
    AutoGPUStreamScheduler,
    PerComponentGPUStreamScheduler,
    allocate_stream_array,
    insert_state_end_syncs,
)
from dace.transformation.passes.gpu_specialization.gpu_stream_wiring import GPUStreamWiring
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import (
    GPU_STREAM_ARRAY,
    STREAM_CONNECTOR,
    is_already_lowered_gpu_runtime_call,
)
from dace.transformation.passes.insert_explicit_copies import InsertExplicitCopies
from dace.transformation.passes.move_array_out_of_kernel import MoveArrayOutOfKernel
from tests.utils import GPUStreamPipeline, stream_syncs, synced_streams

# :class:`PerComponentGPUStreamScheduler`: one stream per weakly connected component, stream syncs at the state end
gpu_stream_pipeline = GPUStreamPipeline(scheduling_strategy=PerComponentGPUStreamScheduler())

backend = common.get_gpu_backend()


@pytest.mark.gpu
@pytest.mark.new_gpu_codegen_only
def test_basic():
    """Single-component GPU program: one stream, one end-of-state stream sync
    that is a sink with correct input wiring."""

    @dace.program
    def simple_copy(
        A: dace.uint32[128] @ dace.dtypes.StorageType.GPU_Global,
        B: dace.uint32[128] @ dace.dtypes.StorageType.GPU_Global,
    ):
        for i in dace.map[0:128:1] @ dace.dtypes.ScheduleType.GPU_Device:
            B[i] = A[i]

    sdfg = simple_copy.to_sdfg()
    gpu_stream_pipeline.apply_pass(sdfg, {})

    state = next(iter(sdfg.states()))

    syncs = stream_syncs(state)
    assert len(syncs) == 1, f"Expected exactly one end-of-state stream sync; got {len(syncs)}"
    sync = syncs[0]

    assert sync.has_side_effects(sdfg)
    assert state.out_degree(sync) == 0, "The stream sync must be a sink (no outgoing edges)"

    # The sync's one stream in-edge comes from a gpu_streams AccessNode
    (stream_in_edge,) = [e for e in state.in_edges(sync) if e.dst_conn is not None]
    src = stream_in_edge.src
    assert isinstance(src, dace.nodes.AccessNode) and src.data == GPU_STREAM_ARRAY
    assert synced_streams(state, sync) == [0]

    sdfg.compile()


@pytest.mark.gpu
@pytest.mark.new_gpu_codegen_only
def test_extended():
    """Two independent components -> two streams -> one stream sync on both;
    memcpy tasklets are stream-wired too."""

    @dace.program
    def independent_copies(A: dace.uint32[128], B: dace.uint32[128], C: dace.uint32[128], D: dace.uint32[128]):
        for i in dace.map[0:128:1]:
            B[i] = A[i]
        for i in dace.map[0:128:1]:
            D[i] = C[i]

    sdfg = independent_copies.to_sdfg()
    sdfg.apply_gpu_transformations()
    gpu_stream_pipeline.apply_pass(sdfg, {})

    state = next(iter(sdfg.states()))

    # One sync at the state end waits for both streams, the offsets into ``gpu_streams``
    syncs = stream_syncs(state)
    assert len(syncs) == 1, f"Expected one stream sync on two streams; got {len(syncs)}"
    sync = syncs[0]
    assert sync.has_side_effects(sdfg)
    assert state.out_degree(sync) == 0
    assert list(sync.in_connectors.values()) == [dace.dtypes.gpuStream_t] * 2
    assert sorted(synced_streams(state, sync)) == [0, 1]

    # Memcpy tasklets emitted by the non-library GPU transformation still
    # need a stream connector (the library-node expansion handles its own
    # during codegen).
    memcopy_tasklets = [
        n for n in state.nodes() if isinstance(n, dace.nodes.Tasklet) and f"{backend}MemcpyAsync(" in n.code.as_string
    ]
    for tasklet in memcopy_tasklets:
        assert len(tasklet.in_connectors) == 2, (
            "Memcpy tasklets must have one connector for the GPU stream and one for the copy source/destination."
        )

    sdfg.compile()


@pytest.mark.gpu
@pytest.mark.new_gpu_codegen_only
def test_stream_count_read_at_apply():
    """A strategy built before ``set_temporary`` still honors the stream count active at apply time."""

    @dace.program
    def independent_copies(A: dace.uint32[128], B: dace.uint32[128], C: dace.uint32[128], D: dace.uint32[128]):
        for i in dace.map[0:128:1]:
            B[i] = A[i]
        for i in dace.map[0:128:1]:
            D[i] = C[i]

    sdfg = independent_copies.to_sdfg()
    sdfg.apply_gpu_transformations()
    with dace.config.set_temporary("compiler", "cuda", "max_concurrent_streams", value=1):
        gpu_stream_pipeline.apply_pass(sdfg, {})
    stream_ids = {n.gpu_stream_id for n in next(iter(sdfg.states())).nodes() if n.gpu_stream_id is not None}
    assert stream_ids == {0}, f"One concurrent stream allowed, got stream ids {stream_ids}."


@pytest.mark.gpu
@pytest.mark.new_gpu_codegen_only
def test_numerical_correctness_complex():
    """Two dependent maps: CPU vs. GPU parity including the intermediate array."""

    @dace.program
    def complex_compute(A: dace.float64[128], B: dace.float64[128], C: dace.float64[128], D: dace.float64[128]):
        for i in dace.map[0:128:1]:
            C[i] = A[i] * B[i]
        for i in dace.map[0:128:1]:
            D[i] = C[i] + A[i]

    rng = np.random.default_rng(123)
    A = rng.random(128, dtype=np.float64)
    B = rng.random(128, dtype=np.float64)
    C_cpu = np.zeros(128, dtype=np.float64)
    D_cpu = np.zeros(128, dtype=np.float64)
    C_gpu = np.zeros(128, dtype=np.float64)
    D_gpu = np.zeros(128, dtype=np.float64)

    sdfg_cpu = complex_compute.to_sdfg()
    sdfg_cpu(A=A.copy(), B=B.copy(), C=C_cpu, D=D_cpu)

    sdfg_gpu = complex_compute.to_sdfg()
    sdfg_gpu.apply_gpu_transformations()
    gpu_stream_pipeline.apply_pass(sdfg_gpu, {})
    sdfg_gpu(A=A.copy(), B=B.copy(), C=C_gpu, D=D_gpu)

    assert np.allclose(C_cpu, C_gpu, rtol=1e-12, atol=1e-14)
    assert np.allclose(D_cpu, D_gpu, rtol=1e-12, atol=1e-14)
    expected_C = A * B
    expected_D = expected_C + A
    assert np.allclose(D_cpu, expected_D, rtol=1e-12, atol=1e-14)
    assert np.allclose(D_gpu, expected_D, rtol=1e-12, atol=1e-14)


def test_three_kernels_dependent_and_independent():
    """
    K1:  B = A * 2        -- produces B
    K2:  C = B + 1        -- depends on K1 through B
    K3:  E = D * 3        -- independent of K1 and K2

    K1 and K2 share one GPU stream (same weakly connected component via B);
    K3 gets its own stream; the state end synchronizes both streams.
    """
    N = dace.symbol("N")

    @dace.program
    def three_kernels(
        A: dace.float64[N], B: dace.float64[N], C: dace.float64[N], D: dace.float64[N], E: dace.float64[N]
    ):
        for i in dace.map[0:N]:
            B[i] = A[i] * 2.0
        for i in dace.map[0:N]:
            C[i] = B[i] + 1.0
        for i in dace.map[0:N]:
            E[i] = D[i] * 3.0

    with dace.config.set_temporary("compiler", "cuda", "max_concurrent_streams", value=0):
        sdfg = three_kernels.to_sdfg(simplify=True)
        sdfg.apply_transformations_repeated(StateFusionExtended)
        sdfg.apply_gpu_transformations()
        sdfg.apply_transformations_repeated(StateFusionExtended)
        # Explicit GPU copies first
        Pipeline([MoveArrayOutOfKernel(), InsertExplicitCopies()]).apply_pass(sdfg, {})

        # Then stream scheduling and wiring
        strategy = PerComponentGPUStreamScheduler()
        Pipeline(
            [
                strategy,
                GPUStreamWiring(strategy),
            ]
        ).apply_pass(sdfg, {})

        kernel_states = []
        for state in sdfg.states():
            maps = [
                n
                for n in state.nodes()
                if isinstance(n, dace.nodes.MapEntry) and n.map.schedule == dace.dtypes.ScheduleType.GPU_Device
            ]
            if maps:
                kernel_states.append((state, maps))
        assert len(kernel_states) == 1
        kernel_state, kernels = kernel_states[0]
        assert len(kernels) == 3

        def stream_id_of(map_entry):
            """Read the stream id from the wired ``gpu_streams[<i>]`` memlet
            on the kernel's stream connector. The connector name is
            uniformly ``__stream``; the id rides on the memlet subset."""
            stream_inputs = [e for e in kernel_state.in_edges(map_entry) if e.dst_conn == STREAM_CONNECTOR]
            assert len(stream_inputs) == 1
            return int(stream_inputs[0].data.subset[0][0])

        by_stream = {}
        for ker in kernels:
            by_stream.setdefault(stream_id_of(ker), []).append(ker)
        assert len(by_stream) == 2
        assert sorted(len(g) for g in by_stream.values()) == [1, 2]

        # One stream sync on every stream, one connector and in-edge per stream
        syncs = stream_syncs(kernel_state)
        assert len(syncs) == 1
        sync = syncs[0]
        assert sync.has_side_effects(sdfg)
        assert kernel_state.out_degree(sync) == 0, "The stream sync must be a sink under the path-based chain"
        assert list(sync.in_connectors.values()) == [dace.dtypes.gpuStream_t] * len(by_stream)
        assert sorted(synced_streams(kernel_state, sync)) == sorted(by_stream.keys())

        gpu = dace.dtypes.StorageType.GPU_Global
        cpu_like = {
            dace.dtypes.StorageType.Default,
            dace.dtypes.StorageType.CPU_Heap,
            dace.dtypes.StorageType.CPU_Pinned,
            dace.dtypes.StorageType.CPU_ThreadLocal,
        }
        # The host-level copies are the transfers; an in-kernel copy (an element read into a register) stays on the
        # device.
        copy_nodes = [
            n for n in kernel_state.nodes() if isinstance(n, CopyLibraryNode) and kernel_state.entry_node(n) is None
        ]
        assert copy_nodes
        for c in copy_nodes:
            src = c.src_storage(kernel_state)
            dst = c.dst_storage(kernel_state)
            crosses = (src == gpu and dst in cpu_like) or (src in cpu_like and dst == gpu)
            assert crosses


# Structural sanity tests (no compile / run).


def stream_layout(sdfg: dace.SDFG) -> list[tuple[str, str, str]]:
    """Every node of ``sdfg`` with its state and stream id."""
    return sorted(
        (state.label, str(node), str(node.gpu_stream_id))
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.Node)
    )


@pytest.mark.parametrize("strategy", [AutoGPUStreamScheduler, PerComponentGPUStreamScheduler])
def test_rerun_after_sync_expansion_keeps_streams_and_syncs(strategy):
    """The pipeline on a wired SDFG whose syncs are expanded adds no sync, state or stream id."""

    @dace.program
    def two_copies(A: dace.uint32[128], B: dace.uint32[128], C: dace.uint32[128], D: dace.uint32[128]):
        for i in dace.map[0:128:1]:
            B[i] = A[i]
        for i in dace.map[0:128:1]:
            D[i] = C[i]

    sdfg = two_copies.to_sdfg()
    sdfg.apply_gpu_transformations()
    GPUStreamPipeline(scheduling_strategy=strategy()).apply_pass(sdfg, {})
    sdfg.expand_library_nodes(recursive=True)
    expanded = stream_layout(sdfg)
    assert not any(stream_syncs(state) for state in sdfg.states())

    GPUStreamPipeline(scheduling_strategy=strategy()).apply_pass(sdfg, {})

    assert stream_layout(sdfg) == expanded


def test_empty_state():
    """An SDFG with a single empty state must pass through the pipeline without crashing."""
    sdfg = dace.SDFG("empty_sdfg")
    sdfg.add_state("empty_state")

    gpu_stream_pipeline.apply_pass(sdfg, {})

    # No stream users: no stream syncs and no nodes in the state.
    assert sdfg.num_states() == 1
    state = next(iter(sdfg.states()))
    assert state.number_of_nodes() == 0
    assert stream_syncs(state) == []


def test_single_copy_library_node():
    """Single CopyLibraryNode (CPU->GPU) in one state: wired stream chain + stream sync."""
    sdfg = dace.SDFG("single_copy_node")
    sdfg.add_array("A", [128], dace.uint32, storage=dace.dtypes.StorageType.CPU_Heap)
    sdfg.add_array("B", [128], dace.uint32, storage=dace.dtypes.StorageType.GPU_Global)
    state = sdfg.add_state("copy_state")

    a = state.add_access("A")
    b = state.add_access("B")
    cp = CopyLibraryNode(name="copy_A_to_B")
    state.add_node(cp)
    state.add_edge(a, None, cp, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("A[0:128]"))
    state.add_edge(cp, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, b, None, dace.Memlet("B[0:128]"))

    strategy = PerComponentGPUStreamScheduler()
    Pipeline(
        [
            strategy,
            GPUStreamWiring(strategy),
        ]
    ).apply_pass(sdfg, {})

    assert GPU_STREAM_ARRAY in sdfg.arrays
    assert STREAM_CONNECTOR in cp.in_connectors, "CopyLibraryNode must have its STREAM_CONNECTOR in-connector wired"

    stream_inputs = [e for e in state.in_edges(cp) if e.dst_conn == STREAM_CONNECTOR]
    assert len(stream_inputs) == 1
    assert isinstance(stream_inputs[0].src, dace.nodes.AccessNode)
    assert stream_inputs[0].src.data == GPU_STREAM_ARRAY

    # One stream sync, and it must be a sink.
    syncs = stream_syncs(state)
    assert len(syncs) == 1
    assert syncs[0].has_side_effects(sdfg)
    assert state.out_degree(syncs[0]) == 0


def test_single_fill_library_node():
    """Single FillLibraryNode over a GPU buffer in one state."""
    sdfg = dace.SDFG("single_fill_node")
    sdfg.add_array("B", [128], dace.uint32, storage=dace.dtypes.StorageType.GPU_Global)
    state = sdfg.add_state("fill_state")

    b = state.add_access("B")
    ms = FillLibraryNode(name="fill_B")
    state.add_node(ms)
    state.add_edge(ms, FillLibraryNode.OUTPUT_CONNECTOR_NAME, b, None, dace.Memlet("B[0:128]"))

    strategy = PerComponentGPUStreamScheduler()
    Pipeline(
        [
            strategy,
            GPUStreamWiring(strategy),
        ]
    ).apply_pass(sdfg, {})

    assert GPU_STREAM_ARRAY in sdfg.arrays
    assert STREAM_CONNECTOR in ms.in_connectors, "FillLibraryNode must have its STREAM_CONNECTOR in-connector wired"

    stream_inputs = [e for e in state.in_edges(ms) if e.dst_conn == STREAM_CONNECTOR]
    assert len(stream_inputs) == 1
    assert isinstance(stream_inputs[0].src, dace.nodes.AccessNode)
    assert stream_inputs[0].src.data == GPU_STREAM_ARRAY

    syncs = stream_syncs(state)
    assert len(syncs) == 1
    assert syncs[0].has_side_effects(sdfg)
    assert state.out_degree(syncs[0]) == 0


def test_conditional_gpu_kernel_in_sequential_map():
    """Conditional GPU kernel under an outer Sequential map (kernel ends up in
    a nested SDFG): the stream pipeline must propagate ``gpu_streams`` into
    the nested SDFG, assign the inner GPU map a stream, and add a stream sync."""

    @dace.program
    def conditional_gpu(A: dace.float64[10], B: dace.float64[128]):
        for i in dace.map[0:10] @ dace.dtypes.ScheduleType.Sequential:
            if A[i] > 0.0:
                for j in dace.map[0:128]:
                    B[j] = B[j] + 1.0

    sdfg = conditional_gpu.to_sdfg(simplify=True)
    sdfg.apply_gpu_transformations()
    gpu_stream_pipeline.apply_pass(sdfg, {})

    # Stream array must be present at the top level.
    assert GPU_STREAM_ARRAY in sdfg.arrays

    # Locate the GPU kernel MapEntry wherever it ended up (top level or nested).
    gpu_maps = [
        (sub_sdfg, state, node)
        for sub_sdfg in sdfg.all_sdfgs_recursive()
        for state in sub_sdfg.states()
        for node in state.nodes()
        if isinstance(node, dace.nodes.MapEntry) and node.map.schedule == dace.dtypes.ScheduleType.GPU_Device
    ]
    assert gpu_maps, "Expected at least one GPU_Device MapEntry after apply_gpu_transformations"

    # Any SDFG that contains a GPU kernel must have the stream array declared.
    for sub_sdfg, _state, me in gpu_maps:
        assert GPU_STREAM_ARRAY in sub_sdfg.arrays, (
            f"Nested SDFG containing a GPU kernel must have '{GPU_STREAM_ARRAY}' declared"
        )
        stream_conns = [c for c in me.in_connectors if c.startswith(STREAM_CONNECTOR)]
        assert len(stream_conns) == 1, f"GPU MapEntry must have exactly one stream connector, got {stream_conns}"

    # At least one stream sync was inserted somewhere in the hierarchy.
    any_sync = False
    for sub_sdfg in sdfg.all_sdfgs_recursive():
        for state in sub_sdfg.states():
            for sync in stream_syncs(state):
                any_sync = True
                assert sync.has_side_effects(sub_sdfg)
                assert state.out_degree(sync) == 0
    assert any_sync, "Expected at least one stream sync across the SDFG hierarchy"


def test_libnode_expansion_propagates_stream_to_child_libnode():
    """A library node whose expansion produces another library node
    (``MatMul`` -> ``Gemm`` via ``SpecializeMatMul``) must propagate its
    stream binding to the child: after the pipeline plus one expansion the
    child has the same ``stream`` in-connector wiring as the parent.
    """

    M, K, N = 8, 8, 8
    sdfg = dace.SDFG("matmul_to_gemm_stream_propagation")
    sdfg.add_array("A", [M, K], dace.float64, storage=dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("B", [K, N], dace.float64, storage=dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("C", [M, N], dace.float64, storage=dace.dtypes.StorageType.GPU_Global)
    state = sdfg.add_state("matmul_state")
    a = state.add_access("A")
    b = state.add_access("B")
    c = state.add_access("C")
    matmul = MatMul("matmul")
    state.add_node(matmul)
    state.add_edge(a, None, matmul, "_a", dace.Memlet(f"A[0:{M}, 0:{K}]"))
    state.add_edge(b, None, matmul, "_b", dace.Memlet(f"B[0:{K}, 0:{N}]"))
    state.add_edge(matmul, "_c", c, None, dace.Memlet(f"C[0:{M}, 0:{N}]"))

    # Run the GPU stream pipeline on the un-expanded SDFG.
    strategy = PerComponentGPUStreamScheduler()
    Pipeline(
        [
            strategy,
            GPUStreamWiring(strategy),
        ]
    ).apply_pass(sdfg, {})

    assert GPU_STREAM_ARRAY in sdfg.arrays, "Stream array must be present after the pipeline runs"
    # The MatMul itself must have been wired with a ``stream`` in-connector
    # from a ``gpu_streams`` AccessNode (currently fails: scheduler ignores
    # generic GPU library nodes).
    assert STREAM_CONNECTOR in matmul.in_connectors, (
        "MatMul (a GPU library node) should be wired with a ``stream`` connector "
        "by the stream pipeline before it is expanded"
    )
    matmul_stream_in = [e for e in state.in_edges(matmul) if e.dst_conn == STREAM_CONNECTOR]
    assert len(matmul_stream_in) == 1
    assert isinstance(matmul_stream_in[0].src, dace.nodes.AccessNode)
    assert matmul_stream_in[0].src.data == GPU_STREAM_ARRAY

    # Expand exactly one level so MatMul -> Gemm (via SpecializeMatMul).
    matmul.expand(state)

    # Find the child library node that replaced MatMul.
    children = [n for n in state.nodes() if isinstance(n, dace.nodes.LibraryNode)]
    assert len(children) == 1, f"Expected exactly one child library node after MatMul.specialize, got {len(children)}"
    child = children[0]
    assert type(child).__name__.endswith("Gemm"), f"Expected Gemm-family child, got {type(child).__name__}"

    # The child must have inherited the parent's stream wiring.
    assert STREAM_CONNECTOR in child.in_connectors, (
        f"Child library node {type(child).__name__} (produced by expanding MatMul) "
        f"must have a ``stream`` in-connector inherited from the parent"
    )
    child_stream_in = [e for e in state.in_edges(child) if e.dst_conn == STREAM_CONNECTOR]
    assert len(child_stream_in) == 1
    assert isinstance(child_stream_in[0].src, dace.nodes.AccessNode)
    assert child_stream_in[0].src.data == GPU_STREAM_ARRAY


def test_libnode_expansion_to_nested_sdfg_wires_inner_libnodes():
    """A library node whose expansion produces a nested SDFG of more library
    nodes (``Cholesky`` cuSolverDn -> NestedSDFG{Potrf, Transpose, Transpose})
    must propagate stream wiring to every nested runtime call after the
    unified recursive-expand + stream-scheduler pipeline.
    """

    N = 8
    sdfg = dace.SDFG("cholesky_stream_propagation")
    sdfg.add_array("A", [N, N], dace.float64, storage=dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("B", [N, N], dace.float64, storage=dace.dtypes.StorageType.GPU_Global)
    state = sdfg.add_state("s")
    a = state.add_access("A")
    b = state.add_access("B")
    chol = Cholesky("chol", lower=True)
    chol.implementation = "cuSolverDn"
    state.add_node(chol)
    state.add_edge(a, None, chol, "_a", dace.Memlet(f"A[0:{N}, 0:{N}]"))
    state.add_edge(chol, "_b", b, None, dace.Memlet(f"B[0:{N}, 0:{N}]"))

    # Recursive expand first (the unified pipeline does this), then run the
    # scheduler on the post-expansion shape.
    sdfg.expand_library_nodes(recursive=True)
    strategy = PerComponentGPUStreamScheduler()
    Pipeline(
        [
            strategy,
            GPUStreamWiring(strategy),
        ]
    ).apply_pass(sdfg, {})

    # Every runtime Tasklet (post-expansion) that takes a stream must have
    # its ``__stream`` connector wired to ``gpu_streams[<i>]``.

    runtime_tasklets = [
        n
        for nsdfg in sdfg.all_sdfgs_recursive()
        for st in nsdfg.states()
        for n in st.nodes()
        if is_already_lowered_gpu_runtime_call(n)
    ]
    assert runtime_tasklets, "Cholesky cuSolverDn expansion should leave at least one runtime call Tasklet."
    for t in runtime_tasklets:
        assert STREAM_CONNECTOR in t.in_connectors, (
            f"Runtime tasklet {t.label} must have its ``__stream`` in-connector wired by the unified pipeline"
        )


def test_preexpanded_legacy_ambient_stream_tasklet_is_wired():
    """A tasklet that baked ``__dace_current_stream`` with no stream connector
    (a libnode expanded before stream scheduling) gets an in-connector of that
    exact name wired, so the new GPU codegen does not see an undeclared
    identifier."""
    sdfg = dace.SDFG("legacy_ambient_stream")
    sdfg.add_array("A", [128], dace.uint32, dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("B", [128], dace.uint32, dace.dtypes.StorageType.GPU_Global)
    state = sdfg.add_state("s")
    a = state.add_read("A")
    b = state.add_write("B")
    in_conn = CopyLibraryNode.INPUT_CONNECTOR_NAME
    out_conn = CopyLibraryNode.OUTPUT_CONNECTOR_NAME
    cp = state.add_tasklet(
        "copy_A_to_B",
        {in_conn: None},
        {out_conn: None},
        f"{common.get_gpu_backend()}MemcpyAsync({out_conn}, {in_conn}, 128 * sizeof(dace::uint), "
        f"{common.get_gpu_backend()}MemcpyDeviceToDevice, __dace_current_stream);",
        language=dace.Language.CPP,
    )
    cp.in_connectors = {in_conn: dace.pointer(dace.uint32)}
    cp.out_connectors = {out_conn: dace.pointer(dace.uint32)}
    state.add_edge(a, None, cp, in_conn, dace.Memlet("A[0:128]"))
    state.add_edge(cp, out_conn, b, None, dace.Memlet("B[0:128]"))
    sdfg.validate()

    gpu_stream_pipeline.apply_pass(sdfg, {})

    assert cp.in_connectors.get("__dace_current_stream") == dace.dtypes.gpuStream_t, (
        f"expected a ``__dace_current_stream`` gpuStream_t in-connector, got {dict(cp.in_connectors)}"
    )
    assert any(e.dst_conn == "__dace_current_stream" for e in state.in_edges(cp)), (
        "the ``__dace_current_stream`` connector must be fed by a wired gpu_streams edge"
    )


def test_state_end_sync_refuses_a_stream_sink_without_an_assigned_writer():
    """A ``gpu_streams`` sink whose writer has no stream cannot be ordered before the state's sync."""
    sdfg = dace.SDFG("unassigned_stream_sink")
    allocate_stream_array(sdfg, 1)
    state = sdfg.add_state("s")
    writer = state.add_tasklet("unassigned", {}, {"stream_out"}, "")
    state.add_edge(
        writer, "stream_out", state.add_access(GPU_STREAM_ARRAY), None, dace.Memlet(f"{GPU_STREAM_ARRAY}[0]")
    )

    with pytest.raises(NotImplementedError, match="not written by a node with an assigned stream"):
        insert_state_end_syncs(sdfg, {state: OrderedSet([0])}, {})


if __name__ == "__main__":
    test_three_kernels_dependent_and_independent()
    test_empty_state()
    test_single_copy_library_node()
    test_single_fill_library_node()
    test_conditional_gpu_kernel_in_sequential_map()
    test_libnode_expansion_propagates_stream_to_child_libnode()
    test_libnode_expansion_to_nested_sdfg_wires_inner_libnodes()
    test_preexpanded_legacy_ambient_stream_tasklet_is_wired()
    test_basic()
    test_extended()
    test_stream_count_read_at_apply()
    test_numerical_correctness_complex()
    test_state_end_sync_refuses_a_stream_sink_without_an_assigned_writer()
