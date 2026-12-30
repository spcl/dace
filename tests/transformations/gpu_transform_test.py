# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Unit tests for the GPU to-device transformation."""

import networkx as nx
import numpy as np
import pytest

import dace
from dace.transformation.dataflow import GPUTransformLocalStorage, GPUTransformMap


@pytest.mark.gpu
def test_scalar_to_symbol_in_nested_sdfg():
    """
    Offloading automatically creates copy-out states for GPU scalars that are used in host-side interstate
    edges. However, this process may only be applied in top-level SDFGs and not in NestedSDFGs that have GPU-device
    schedule but are not part of a single GPU kernel, leading to illegal memory accesses.
    """

    @dace.program
    def nested_program(a: dace.int32, out: dace.int32[10]):
        for i in range(10):
            if a < 5:
                out[i] = 0
                a *= 2
            else:
                out[i] = 10
                a /= 2

    @dace.program
    def main_program(a: dace.int32):
        out = np.ndarray((10,), dtype=np.int32)
        nested_program(a, out)
        return out

    sdfg = main_program.to_sdfg(simplify=False)
    sdfg.apply_gpu_transformations(simplify=False)
    out = sdfg(a=4)
    assert np.array_equal(out, np.array([0, 10] * 5, dtype=np.int32))


@pytest.mark.gpu
def test_write_subset():

    @dace.program
    def write_subset(A: dace.int32[20, 20]):
        for i, j in dace.map[2:18, 2:18]:
            A[i, j] = i + j

    sdfg = write_subset.to_sdfg(simplify=True)
    sdfg.apply_gpu_transformations(simplify=False)

    ref = np.ones((20, 20), dtype=np.int32)
    val = np.copy(ref)

    write_subset.f(ref)
    sdfg(A=val)

    assert np.array_equal(ref, val)


def test_write_full():
    """An array nothing reads, that a map overwrites entirely, needs no host-to-device copy; the copy-out remains."""
    M, N = dace.symbol("M"), dace.symbol("N")

    @dace.program
    def write_full(A: dace.int32[M, N]):
        for i, j in dace.map[0:M, 0:N]:
            A[i, j] = i + j

    sdfg = write_full.to_sdfg(simplify=True)
    sdfg.apply_gpu_transformations(simplify=False)

    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, dace.nodes.AccessNode) and node.data == "A":
                assert state.out_degree(node) == 0, (
                    f'"A" is read in {state.label!r}: the host array is still staged down before the map overwrites it'
                )
    assert any(
        isinstance(node, dace.nodes.AccessNode) and node.data == "A" and state.in_degree(node) > 0
        for state in sdfg.states()
        for node in state.nodes()
    ), "the result never reaches the caller's array"


def test_a_partially_written_array_keeps_its_copy_in():
    """A map covering only part of the array is staged down: the copy-out returns the whole device buffer, so the
    elements the map skips must be the caller's."""

    M = dace.symbol("M")

    @dace.program
    def write_interior(A: dace.int32[M]):
        for i in dace.map[1 : M - 1]:
            A[i] = i

    sdfg = write_interior.to_sdfg(simplify=True)
    sdfg.apply_gpu_transformations(simplify=False)

    assert any(
        isinstance(node, dace.nodes.AccessNode) and node.data == "A" and state.out_degree(node) > 0
        for state in sdfg.states()
        for node in state.nodes()
    ), "a partially written array lost its copy-in; the elements the map skips would come back as garbage"


def test_an_indirect_write_keeps_its_copy_in():
    """``A[x[i], y[j]]`` carries the whole array as its subset while writing 256 of the 400 elements: a covering
    subset is not proof of a full write, the volume is, so the copy-in stays."""

    @dace.program
    def write_subset_dynamic(A: dace.int32[20, 20], x: dace.int32[20], y: dace.int32[20]):
        for i, j in dace.map[2:18, 2:18]:
            A[x[i], y[j]] = i + j

    sdfg = write_subset_dynamic.to_sdfg(simplify=True)
    writes = [
        (e.data.subset, e.data.volume)
        for state in sdfg.states()
        for node in state.data_nodes()
        if node.data == "A"
        for e in state.in_edges(node)
    ]
    assert writes, 'no write to "A" to inspect'
    assert any(str(subset) == "0:20, 0:20" and volume != 400 for subset, volume in writes), (
        f"the indirect write no longer over-approximates its subset: {writes}"
    )

    sdfg.apply_gpu_transformations(simplify=False)
    assert any(
        isinstance(node, dace.nodes.AccessNode) and node.data == "A" and state.out_degree(node) > 0
        for state in sdfg.states()
        for node in state.nodes()
    ), "the indirect write lost its copy-in"


@pytest.mark.gpu
def test_write_subset_dynamic():

    @dace.program
    def write_subset_dynamic(A: dace.int32[20, 20], x: dace.int32[20], y: dace.int32[20]):
        for i, j in dace.map[2:18, 2:18]:
            A[x[i], y[j]] = i + j

    sdfg = write_subset_dynamic.to_sdfg(simplify=True)
    sdfg.apply_gpu_transformations(simplify=False)

    ref = np.ones((20, 20), dtype=np.int32)
    val = np.copy(ref)

    x = np.random.permutation(20).astype(np.int32)
    y = np.random.permutation(20).astype(np.int32)

    write_subset_dynamic.f(ref, x, y)
    sdfg(A=val, x=x, y=y)

    assert np.array_equal(ref, val)


def _sdfg_with_view_in_map(write: str) -> dace.SDFG:
    """Every iteration of a map writes two elements of ``A`` through a view."""
    sdfg = dace.SDFG(f"view_in_map_{write}")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_view("V", [2], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("outer", dict(i="0:4"))
    inner_entry, inner_exit = state.add_map("inner", dict(j="0:1" if write == "partial" else "0:2"))
    tasklet = state.add_tasklet("tasklet", {}, {"out"}, "if i > 1: out = 1" if write == "dynamic" else "out = 1")
    view = state.add_access("V")
    state.add_nedge(entry, inner_entry, dace.Memlet())
    state.add_nedge(inner_entry, tasklet, dace.Memlet())
    wcr = "lambda a, b: a + b" if write == "reduction" else None
    memlet = dace.Memlet("V[j]", wcr=wcr, dynamic=write == "dynamic")
    state.add_memlet_path(tasklet, inner_exit, view, src_conn="out", memlet=memlet)
    state.add_memlet_path(view, exit_node, state.add_write("A"), src_conn="views", memlet=dace.Memlet("A[2*i:2*i + 2]"))
    return sdfg


def _copied_to_gpu(sdfg: dace.SDFG) -> set[str]:
    """The names of the arrays that are copied to the GPU."""
    return {
        edge.src.data
        for state in sdfg.states()
        for edge in state.edges()
        if isinstance(edge.src, dace.nodes.AccessNode)
        and isinstance(edge.dst, dace.nodes.AccessNode)
        and edge.dst.data == f"gpu_{edge.src.data}"
    }


@pytest.mark.parametrize("write", ("reduction", "dynamic", "partial", "full"))
def test_write_through_view(write):
    """An array is only not copied to the GPU if the map overwrites all of its elements, also through a view."""
    sdfg = _sdfg_with_view_in_map(write)
    sdfg.apply_gpu_transformations(simplify=False)
    assert _copied_to_gpu(sdfg) == (set() if write == "full" else {"A"})


def test_copy_view_to_output():
    """A copy through a view that no kernel uses stays on the host."""
    sdfg = dace.SDFG("copy_view_to_output")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("B", [2, 2], dace.float64)
    sdfg.add_view("V", [2, 2], dace.float64)
    state = sdfg.add_state()
    view = state.add_access("V")
    state.add_edge(state.add_read("A"), None, view, "views", dace.Memlet("A[0:4]"))
    state.add_nedge(view, state.add_write("B"), dace.Memlet("V[0:2, 0:2] -> [0:2, 0:2]"))
    sdfg.apply_gpu_transformations(simplify=False)
    assert _copied_to_gpu(sdfg) == set()


@pytest.mark.gpu
def test_reduction_through_view():
    sdfg = _sdfg_with_view_in_map("reduction")
    sdfg.name = "reduction_through_view"
    sdfg.apply_gpu_transformations(simplify=False)
    result = np.arange(8, dtype=np.float64)
    sdfg(A=result)
    assert np.array_equal(result, np.arange(8) + 1)


@pytest.mark.parametrize(["transient", "scalar"], [[False, False], [False, True], [True, False], [True, True]])
def test_free_tasklet(transient, scalar):
    sdfg = dace.SDFG("assign")

    state = sdfg.add_state("main")
    if scalar:
        arr_name, arr = sdfg.add_scalar("A", dace.float32, transient=transient)
    else:
        arr_name, arr = sdfg.add_array("A", (4,), dace.float32, transient=transient)

    an = state.add_access(arr_name)

    t = state.add_tasklet("assign", {}, {"_out"}, "_out = 2.0")
    state.add_edge(t, "_out", an, None, dace.memlet.Memlet("A" if scalar else "A[0]"))

    sdfg.validate()

    sdfg.apply_gpu_transformations(simplify=False)

    sdfg.validate()


def test_an_ordering_edge_between_wrapped_tasklets_keeps_its_order():
    """Host code writes ``A`` beside a kernel that reads it, so each tasklet gets a kernel of its own."""
    sdfg = dace.SDFG("ordered_host_tasklets")
    for name in "AB":
        sdfg.add_array(name, [4], dace.float64)
    state = sdfg.add_state()
    seed = state.add_tasklet("seed", {}, {"o"}, "o = 1.0")
    state.add_edge(seed, "o", state.add_write("A"), None, dace.Memlet("A[0]"))
    follow = state.add_tasklet("follow", {}, {"o"}, "o = 2.0")
    written = state.add_access("A")
    state.add_edge(follow, "o", written, None, dace.Memlet("A[0]"))
    state.add_nedge(seed, follow, dace.Memlet())
    state.add_mapped_tasklet(
        "kernel",
        {"i": "0:4"},
        {"a": dace.Memlet("A[i]")},
        "o = a",
        {"o": dace.Memlet("B[i]")},
        input_nodes={"A": written},
        external_edges=True,
    )

    sdfg.apply_gpu_transformations(simplify=False)
    scopes = state.scope_dict()
    assert all(scopes[tasklet].map.schedule == dace.ScheduleType.GPU_Device for tasklet in (seed, follow))
    assert nx.has_path(state.nx, seed, follow)


def _row_doubling_body(shape):
    """``b[0, j] = 2 * a[0, j]``, with both connectors describing the whole container."""
    sdfg = dace.SDFG("body")
    sdfg.add_array("a", shape, dace.float64)
    sdfg.add_array("b", shape, dace.float64)
    sdfg.add_symbol("j", dace.int64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("t", {"x"}, {"y"}, "y = x * 2")
    state.add_edge(state.add_read("a"), None, tasklet, "x", dace.Memlet("a[0, j]"))
    state.add_edge(tasklet, "y", state.add_write("b"), None, dace.Memlet("b[0, j]"))
    return sdfg


def test_gpu_local_storage_of_a_nested_sdfg_row():
    """The copy on the device holds one row, so the connectors describe a row rather than a matrix.

    ``GPUTransformLocalStorage`` copies only the part of each array the map reads, dropping the
    dimensions the copy is a single index of. Under the nested SDFG contract (see
    ``dace.sdfg.dealias.integrate_nested_sdfg``) a connector is the container it is connected to,
    so the connectors below have to be restated the same way.
    """
    shape = (4, 5)
    sdfg = dace.SDFG("gpu_local_storage_nested")
    sdfg.add_array("A", shape, dace.float64)
    sdfg.add_array("B", shape, dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", dict(j="0:%d" % shape[1]))
    node = state.add_nested_sdfg(_row_doubling_body(shape), {"a"}, {"b"}, {"j": "j"})
    state.add_memlet_path(state.add_read("A"), entry, node, dst_conn="a", memlet=dace.Memlet("A[0, j]"))
    state.add_memlet_path(node, exit_, state.add_write("B"), src_conn="b", memlet=dace.Memlet("B[0, j]"))
    sdfg.validate()

    assert sdfg.apply_transformations(GPUTransformLocalStorage) == 1

    for edge in state.all_edges(node):
        connector = edge.dst_conn if edge.dst is node else edge.src_conn
        assert len(node.sdfg.arrays[connector].shape) == 1
        assert node.sdfg.arrays[connector].is_equivalent(sdfg.arrays[edge.data.data])
    sdfg.validate()


def test_interstate_condition_reads_a_host_copy_of_a_gpu_map_output():
    sdfg = dace.SDFG("gpu_output_read_by_a_condition")
    sdfg.add_array("flag", [4], dace.int32, transient=True)
    first = sdfg.add_state("first", is_start_block=True)
    first.add_mapped_tasklet("set", {"i": "0:4"}, {}, "o = 1", {"o": dace.Memlet("flag[i]")}, external_edges=True)
    sdfg.add_edge(first, sdfg.add_state("second"), dace.InterstateEdge("flag[0] > 0"))
    sdfg.apply_gpu_transformations(simplify=False)
    sdfg.validate()


# Reproducer (never remove): each thread took a tile of its own in memory the block shares (test_gpu_2shared_for, #2553)
def test_the_maps_in_a_transformed_map_run_on_the_threads_of_a_block():
    sdfg = dace.SDFG("tile_in_shared_memory")
    sdfg.add_array("A", [64], dace.float64)
    state = sdfg.add_state()
    body = dace.SDFG("body")
    body.add_array("A", [64], dace.float64)
    body.add_symbol("b", dace.int64)
    body.add_transient("tile", [32], dace.float64, storage=dace.StorageType.GPU_Shared)
    work = body.add_state()
    tile = work.add_access("tile")
    work.add_nedge(work.add_read("A"), tile, dace.Memlet("A[b:b + 32] -> [0:32]"))
    work.add_mapped_tasklet(
        "threads",
        {"i": "0:32"},
        {"t": dace.Memlet("tile[i]")},
        "o = 2 * t",
        {"o": dace.Memlet("A[b + i]")},
        input_nodes={"tile": tile},
        external_edges=True,
    )
    entry, exit_node = state.add_map("blocks", {"b": "0:64:32"})
    call = state.add_nested_sdfg(body, {"A"}, {"A"}, symbol_mapping={"b": "b"})
    state.add_memlet_path(state.add_read("A"), entry, call, dst_conn="A", memlet=dace.Memlet("A[0:64]"))
    state.add_memlet_path(call, exit_node, state.add_write("A"), src_conn="A", memlet=dace.Memlet("A[0:64]"))
    assert sdfg.apply_transformations(GPUTransformMap) == 1
    schedules = {
        node.map.label: node.map.schedule
        for node, _ in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.MapEntry)
    }
    assert schedules == {"blocks": dace.ScheduleType.GPU_Device, "threads_map": dace.ScheduleType.GPU_ThreadBlock}


if __name__ == "__main__":
    test_scalar_to_symbol_in_nested_sdfg()
    test_write_subset()
    test_write_full()
    test_a_partially_written_array_keeps_its_copy_in()
    test_an_indirect_write_keeps_its_copy_in()
    test_write_subset_dynamic()
    for kind in ("reduction", "dynamic", "partial", "full"):
        test_write_through_view(kind)
    test_copy_view_to_output()
    test_reduction_through_view()
    test_an_ordering_edge_between_wrapped_tasklets_keeps_its_order()
    for scalar in [False, True]:
        for transient in [False, True]:
            test_free_tasklet(transient, scalar)
    test_the_maps_in_a_transformed_map_run_on_the_threads_of_a_block()
    test_gpu_local_storage_of_a_nested_sdfg_row()
    test_interstate_condition_reads_a_host_copy_of_a_gpu_map_output()
