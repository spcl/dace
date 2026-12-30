# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for explicit GPU stream assignment and stream sync insertion."""

import pytest

import dace
from dace.codegen import common
from dace.libraries.blas.nodes.matmul import MatMul
from dace.libraries.linalg.nodes.cholesky import Cholesky
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.libraries.standard.nodes.fill import FillLibraryNode
from dace.libraries.standard.nodes.sync import Sync
from dace.transformation.interstate import StateFusionExtended
from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import (
    GPU_STREAM_ARRAY,
    STREAM_CONNECTOR,
    is_already_lowered_gpu_runtime_call,
)
from dace.transformation.passes.insert_explicit_copies import InsertExplicitCopies
from dace.transformation.passes.move_array_out_of_kernel import MoveArrayOutOfKernel
from tests.utils import stream_syncs, stream_waits, synced_streams, wire_gpu_stream

backend = common.get_gpu_backend()


def test_three_kernels_dependent_and_independent():
    """
    K1:  B = A * 2        -- produces B
    K2:  C = B + 1        -- depends on K1 through B
    K3:  E = D * 3        -- independent of K1 and K2

    All run on stream 0, which orders K2 after K1, and the program ends with one wait.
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

    sdfg = three_kernels.to_sdfg(simplify=True)
    sdfg.apply_transformations_repeated(StateFusionExtended)
    sdfg.apply_gpu_transformations()
    sdfg.apply_transformations_repeated(StateFusionExtended)
    # Explicit GPU copies first
    Pipeline([MoveArrayOutOfKernel(), InsertExplicitCopies()]).apply_pass(sdfg, {})

    # Then stream scheduling and wiring
    wire_gpu_stream(sdfg)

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

    assert [stream_id_of(kernel) for kernel in kernels] == [0, 0, 0]

    waits = stream_waits(sdfg)
    assert len(waits) == 1
    wait_state, sync = waits[0]
    assert sync.has_side_effects(sdfg)
    assert wait_state.out_degree(sync) == 0 and sdfg.out_degree(wait_state) == 0
    assert list(sync.in_connectors.values()) == [dace.dtypes.gpuStream_t]
    assert synced_streams(wait_state, sync) == [0]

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
    """Every node of ``sdfg`` with its state and the stream it takes."""
    return sorted(
        (state.label, str(node), str([str(edge.data) for edge in state.in_edges_by_connector(node, STREAM_CONNECTOR)]))
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.Node)
    )


def test_rerun_after_sync_expansion_keeps_streams_and_syncs():
    """The pipeline on a wired SDFG whose syncs are expanded adds no sync, state or stream."""

    @dace.program
    def two_copies(A: dace.uint32[128], B: dace.uint32[128], C: dace.uint32[128], D: dace.uint32[128]):
        for i in dace.map[0:128:1]:
            B[i] = A[i]
        for i in dace.map[0:128:1]:
            D[i] = C[i]

    sdfg = two_copies.to_sdfg()
    sdfg.apply_gpu_transformations()
    wire_gpu_stream(sdfg)
    sdfg.expand_library_nodes(recursive=True)
    expanded = stream_layout(sdfg)
    assert not any(stream_syncs(state) for state in sdfg.states())

    wire_gpu_stream(sdfg)

    assert stream_layout(sdfg) == expanded


def test_empty_state():
    """An SDFG with a single empty state must pass through the pipeline without crashing."""
    sdfg = dace.SDFG("empty_sdfg")
    sdfg.add_state("empty_state")

    wire_gpu_stream(sdfg)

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

    wire_gpu_stream(sdfg)

    assert GPU_STREAM_ARRAY in sdfg.arrays
    assert STREAM_CONNECTOR in cp.in_connectors, "CopyLibraryNode must have its STREAM_CONNECTOR in-connector wired"

    stream_inputs = [e for e in state.in_edges(cp) if e.dst_conn == STREAM_CONNECTOR]
    assert len(stream_inputs) == 1
    assert isinstance(stream_inputs[0].src, dace.nodes.AccessNode)
    assert stream_inputs[0].src.data == GPU_STREAM_ARRAY

    waits = stream_waits(sdfg)
    assert len(waits) == 1
    assert waits[0][1].has_side_effects(sdfg)
    assert sdfg.out_degree(waits[0][0]) == 0, "the program ends with the wait"


def test_single_fill_library_node():
    """Single FillLibraryNode over a GPU buffer in one state."""
    sdfg = dace.SDFG("single_fill_node")
    sdfg.add_array("B", [128], dace.uint32, storage=dace.dtypes.StorageType.GPU_Global)
    state = sdfg.add_state("fill_state")

    b = state.add_access("B")
    ms = FillLibraryNode(name="fill_B")
    state.add_node(ms)
    state.add_edge(ms, FillLibraryNode.OUTPUT_CONNECTOR_NAME, b, None, dace.Memlet("B[0:128]"))

    wire_gpu_stream(sdfg)

    assert GPU_STREAM_ARRAY in sdfg.arrays
    assert STREAM_CONNECTOR in ms.in_connectors, "FillLibraryNode must have its STREAM_CONNECTOR in-connector wired"

    stream_inputs = [e for e in state.in_edges(ms) if e.dst_conn == STREAM_CONNECTOR]
    assert len(stream_inputs) == 1
    assert isinstance(stream_inputs[0].src, dace.nodes.AccessNode)
    assert stream_inputs[0].src.data == GPU_STREAM_ARRAY

    waits = stream_waits(sdfg)
    assert len(waits) == 1
    assert waits[0][1].has_side_effects(sdfg)
    assert sdfg.out_degree(waits[0][0]) == 0, "the program ends with the wait"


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
    wire_gpu_stream(sdfg)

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
    wire_gpu_stream(sdfg)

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

    # The program ends with a wait after the unexpanded GPU library node
    assert len(stream_waits(sdfg)) == 1

    # Expand exactly one level so MatMul -> Gemm (via SpecializeMatMul).
    matmul.expand(state)

    # Find the child library node that replaced MatMul (excluding any Sync).
    children = [n for n in state.nodes() if isinstance(n, dace.nodes.LibraryNode) and not isinstance(n, Sync)]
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
    wire_gpu_stream(sdfg)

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
    exact name wired, so the experimental codegen does not see an undeclared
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

    wire_gpu_stream(sdfg)

    assert cp.in_connectors.get("__dace_current_stream") == dace.dtypes.gpuStream_t, (
        f"expected a ``__dace_current_stream`` gpuStream_t in-connector, got {dict(cp.in_connectors)}"
    )
    assert any(e.dst_conn == "__dace_current_stream" for e in state.in_edges(cp)), (
        "the ``__dace_current_stream`` connector must be fed by a wired gpu_streams edge"
    )


@pytest.mark.parametrize(
    "schedule,storage",
    [
        (dace.dtypes.ScheduleType.GPU_Persistent, dace.dtypes.StorageType.GPU_Global),
        (dace.dtypes.ScheduleType.GPU_Device, dace.dtypes.StorageType.CPU_Pinned),
    ],
)
def test_kernel_gets_a_stream_and_a_wait(schedule, storage):
    """Reproducer: a persistent kernel got no stream, and a kernel writing pinned host memory got no state-end sync."""
    sdfg = dace.SDFG(f"kernel_sync_{schedule.name}_{storage.name}")
    sdfg.add_array("A", [16], dace.float32, storage=storage)
    state = sdfg.add_state("s")
    _, entry, _ = state.add_mapped_tasklet(
        "k", dict(i="0:16"), {}, "_a = 1", {"_a": dace.Memlet("A[i]")}, schedule=schedule, external_edges=True
    )

    wire_gpu_stream(sdfg)

    assert [str(e.data) for e in state.in_edges_by_connector(entry, STREAM_CONNECTOR)] == ["gpu_streams[0]"]
    waits = stream_waits(sdfg)
    assert len(waits) == 1
    assert synced_streams(*waits[0]) == [0]


def build_h2d_d2h_pre_expanded_sdfg():
    """Build an SDFG with ``CopyLibraryNode`` H2D + D2H, then pre-expand."""
    sdfg = dace.SDFG("preexpanded_h2d_d2h")
    sdfg.add_array("host_in", [16], dace.float64, dace.dtypes.StorageType.CPU_Heap)
    sdfg.add_array("host_out", [16], dace.float64, dace.dtypes.StorageType.CPU_Heap)
    sdfg.add_array("dev", [16], dace.float64, dace.dtypes.StorageType.GPU_Global, transient=True)

    state = sdfg.add_state("s")
    a = state.add_access("host_in")
    d = state.add_access("dev")
    b = state.add_access("host_out")
    h2d = CopyLibraryNode(name="copy_h2d")
    h2d.implementation = "MemcpyCUDA1D"
    state.add_node(h2d)
    d2h = CopyLibraryNode(name="copy_d2h")
    d2h.implementation = "MemcpyCUDA1D"
    state.add_node(d2h)
    state.add_edge(a, None, h2d, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("host_in[0:16]"))
    state.add_edge(h2d, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, d, None, dace.Memlet("dev[0:16]"))
    state.add_edge(d, None, d2h, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("dev[0:16]"))
    state.add_edge(d2h, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, b, None, dace.Memlet("host_out[0:16]"))

    sdfg.expand_library_nodes()
    return sdfg


def runtime_tasklets(sdfg):
    return [
        (n, state)
        for nsdfg in sdfg.all_sdfgs_recursive()
        for state in nsdfg.states()
        for n in state.nodes()
        if is_already_lowered_gpu_runtime_call(n)
    ]


def test_expanded_copies_get_the_stream_and_a_wait():
    sdfg = build_h2d_d2h_pre_expanded_sdfg()
    assert len(runtime_tasklets(sdfg)) == 2
    wire_gpu_stream(sdfg)
    for tasklet, _ in runtime_tasklets(sdfg):
        assert tasklet.in_connectors.get(STREAM_CONNECTOR) == dace.dtypes.gpuStream_t, tasklet.label
    assert len(stream_waits(sdfg)) == 1


if __name__ == "__main__":
    test_three_kernels_dependent_and_independent()
    test_empty_state()
    test_single_copy_library_node()
    test_single_fill_library_node()
    test_conditional_gpu_kernel_in_sequential_map()
    test_libnode_expansion_propagates_stream_to_child_libnode()
    test_libnode_expansion_to_nested_sdfg_wires_inner_libnodes()
    test_preexpanded_legacy_ambient_stream_tasklet_is_wired()
    test_rerun_after_sync_expansion_keeps_streams_and_syncs()
    test_kernel_gets_a_stream_and_a_wait(dace.dtypes.ScheduleType.GPU_Persistent, dace.dtypes.StorageType.GPU_Global)
    test_kernel_gets_a_stream_and_a_wait(dace.dtypes.ScheduleType.GPU_Device, dace.dtypes.StorageType.CPU_Pinned)
    test_expanded_copies_get_the_stream_and_a_wait()
