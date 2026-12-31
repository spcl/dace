# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for the GPU to-device transformation."""

import numpy as np
import pytest

import dace
from dace.transformation.dataflow import GPUTransformLocalStorage, GPUTransformMap
from dace.transformation.interstate import GPUTransformSDFG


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


def test_a_fully_overwritten_array_is_not_staged_down_first():
    """An array nothing reads, that a map overwrites entirely, needs no host-to-device copy.

    Its entry value cannot be observed, so staging it down transfers the whole array on every call
    and then discards it. The copy-out still has to happen, which is what makes the elision safe
    only when the device writes ALL of it.
    """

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
    """The control for the elision above: a map covering only part of the array must still be staged
    down, because the copy-out sends the whole device buffer back and the untouched elements have to
    be the ones the caller passed in, not whatever the allocation held."""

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
    """``A[x[i], y[j]]`` carries the WHOLE array as its subset -- that is where it might land -- while
    writing 256 of the 400 elements. A covering subset is therefore not proof the array is fully
    written, and the volume is what says so; without that second test the copy-in is dropped and the
    144 elements the scatter misses come back as whatever the allocation held."""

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


def sdfg_with_view_in_map(write: str) -> dace.SDFG:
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


def copied_to_gpu(sdfg: dace.SDFG) -> set[str]:
    """The names of the arrays that are copied to the GPU."""
    return {
        edge.src.data
        for state in sdfg.states()
        for edge in state.edges()
        if isinstance(edge.src, dace.nodes.AccessNode)
        and isinstance(edge.dst, dace.nodes.AccessNode)
        and not edge.src.desc(sdfg).transient
        and edge.dst.desc(sdfg).storage == dace.StorageType.GPU_Global
    }


@pytest.mark.parametrize("write", ("reduction", "dynamic", "partial", "full"))
def test_write_through_view(write):
    """An array is only not copied to the GPU if the map overwrites all of its elements, also through a view."""
    sdfg = sdfg_with_view_in_map(write)
    assert sdfg.apply_transformations(GPUTransformSDFG) == 1
    assert copied_to_gpu(sdfg) == (set() if write == "full" else {"A"})


def test_copy_view_to_output():
    """A view of an input is not a view of the output that it is copied to."""
    sdfg = dace.SDFG("copy_view_to_output")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("B", [2, 2], dace.float64)
    sdfg.add_view("V", [2, 2], dace.float64)
    state = sdfg.add_state()
    view = state.add_access("V")
    state.add_edge(state.add_read("A"), None, view, "views", dace.Memlet("A[0:4]"))
    state.add_nedge(view, state.add_write("B"), dace.Memlet("V[0:2, 0:2] -> [0:2, 0:2]"))
    sdfg.apply_transformations(GPUTransformSDFG)
    # Nothing to run on the GPU: the copy stays on the host, and reads A
    assert not copied_to_gpu(sdfg)
    source, target = np.arange(8, dtype=np.float64), np.zeros((2, 2))
    sdfg(A=source, B=target)
    assert np.array_equal(target, source[:4].reshape(2, 2))


@pytest.mark.gpu
def test_reduction_through_view():
    sdfg = sdfg_with_view_in_map("reduction")
    sdfg.name = "reduction_through_view"
    assert sdfg.apply_transformations(GPUTransformSDFG) == 1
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

    sdfg.apply_gpu_transformations(validate=True, validate_all=True, simplify=False)

    sdfg.validate()


def test_free_tasklet_connectorless_dependency_edge():
    """A global-code tasklet with a connector-less (empty-memlet) dependency in-edge --
    e.g. an edge sequencing a reduction-init tasklet -- must wrap in the GPU_Device map
    without crashing. Pre-fix the connector rebuild did ``'IN_' + e.dst_conn`` and threw
    ``TypeError`` when ``dst_conn`` is None; the edge is now threaded through the map as a
    dependency edge with no IN_/OUT_ connector."""
    sdfg = dace.SDFG("gcode_depedge")
    arr_name, _ = sdfg.add_array("A", (4,), dace.float32, transient=False)
    state = sdfg.add_state("main")

    seed = state.add_tasklet("seed", {}, {"_o"}, "_o = 0.0")
    state.add_edge(seed, "_o", state.add_access(arr_name), None, dace.memlet.Memlet("A[0]"))

    follow = state.add_tasklet("follow", {}, {"_o2"}, "_o2 = 1.0")
    state.add_edge(follow, "_o2", state.add_access(arr_name), None, dace.memlet.Memlet("A[1]"))

    # Connector-less empty-memlet dependency edge: seed must run before follow.
    state.add_nedge(seed, follow, dace.memlet.Memlet())

    sdfg.validate()
    sdfg.apply_gpu_transformations(validate=True, validate_all=True, simplify=False)
    sdfg.validate()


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
    sdfg.apply_gpu_transformations(validate=True, validate_all=True, simplify=False)
    sdfg.validate()


def test_gpu_transform_sdfg_offloads_like_apply_gpu_transformations():
    """The old ``GPUTransformSDFG`` entry point runs the same offloading as ``apply_gpu_transformations``."""

    @dace.program
    def scale(a: dace.float64[20], b: dace.float64[20]):
        for i in dace.map[0:20]:
            b[i] = 2 * a[i]

    from dace.transformation.interstate import GPUTransformSDFG

    old, new = scale.to_sdfg(), scale.to_sdfg()
    assert old.apply_transformations(GPUTransformSDFG) == 1
    new.apply_gpu_transformations()
    schedules = [
        sorted(str(n.map.schedule) for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry))
        for sdfg in (old, new)
    ]
    assert schedules[0] == schedules[1] and str(dace.ScheduleType.GPU_Device) in schedules[0]


def blocks_reversed_through_a_buffer(sequential_innermaps: bool) -> dace.SDFG:
    """``B[b + i] = 2 * (A[b + 7 - i] + 1)`` in blocks of eight: one map fills ``buf``, another drains it reversed."""
    sdfg = dace.SDFG(f"shared_buffer_{sequential_innermaps}")
    sdfg.add_array("A", [64], dace.float64)
    sdfg.add_array("B", [64], dace.float64)
    sdfg.add_transient("buf", [8], dace.float64)
    state = sdfg.add_state()
    entry, leave = state.add_map("blocks", {"b": "0:64:8"})
    fill_entry, fill_exit = state.add_map("fill", {"i": "0:8"})
    drain_entry, drain_exit = state.add_map("drain", {"i": "0:8"})
    fill = state.add_tasklet("fill", {"a"}, {"o"}, "o = a + 1")
    drain = state.add_tasklet("drain", {"a"}, {"o"}, "o = a * 2")
    buf = state.add_access("buf")
    state.add_memlet_path(state.add_read("A"), entry, fill_entry, fill, dst_conn="a", memlet=dace.Memlet("A[b + i]"))
    state.add_memlet_path(fill, fill_exit, buf, src_conn="o", memlet=dace.Memlet("buf[i]"))
    state.add_memlet_path(buf, drain_entry, drain, dst_conn="a", memlet=dace.Memlet("buf[7 - i]"))
    state.add_memlet_path(drain, drain_exit, leave, state.add_write("B"), src_conn="o", memlet=dace.Memlet("B[b + i]"))
    options = {"sequential_innermaps": sequential_innermaps}
    assert sdfg.apply_transformations(GPUTransformMap, options=options) == 1
    return sdfg


# Reproducer (never remove): GPUTransformMap put a buffer that two thread-block maps share in registers, one copy per
# thread, and the kernel wrote zeros (1.2.0 too)
@pytest.mark.parametrize("sequential_innermaps", (False, True))
def test_a_buffer_is_a_register_only_if_one_thread_walks_it(sequential_innermaps):
    sdfg = blocks_reversed_through_a_buffer(sequential_innermaps)
    maps = {n.map.schedule for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)}
    storages = {d.storage for s in sdfg.all_sdfgs_recursive() for name, d in s.arrays.items() if name.endswith("buf")}
    inner = dace.ScheduleType.Sequential if sequential_innermaps else dace.ScheduleType.GPU_ThreadBlock
    assert maps == {dace.ScheduleType.GPU_Device, inner}
    assert (storages == {dace.StorageType.Register}) == sequential_innermaps, storages


@pytest.mark.gpu
@pytest.mark.parametrize("sequential_innermaps", (False, True))
def test_a_buffer_shared_by_the_maps_in_a_kernel_keeps_its_values(sequential_innermaps):
    sdfg = blocks_reversed_through_a_buffer(sequential_innermaps)
    a, b = np.arange(64.0), np.zeros(64)
    sdfg(A=a, B=b)
    assert np.array_equal(b, 2 * (a.reshape(8, 8)[:, ::-1].ravel() + 1))


if __name__ == "__main__":
    test_scalar_to_symbol_in_nested_sdfg()
    test_write_subset()
    test_a_fully_overwritten_array_is_not_staged_down_first()
    test_a_partially_written_array_keeps_its_copy_in()
    test_an_indirect_write_keeps_its_copy_in()
    test_write_subset_dynamic()
    test_free_tasklet_connectorless_dependency_edge()
    for kind in ("reduction", "dynamic", "partial", "full"):
        test_write_through_view(kind)
    test_copy_view_to_output()
    test_reduction_through_view()
    for scalar in [False, True]:
        for transient in [False, True]:
            test_free_tasklet(transient, scalar)
    test_gpu_local_storage_of_a_nested_sdfg_row()
    test_interstate_condition_reads_a_host_copy_of_a_gpu_map_output()
    test_gpu_transform_sdfg_offloads_like_apply_gpu_transformations()
    for sequential in [False, True]:
        test_a_buffer_is_a_register_only_if_one_thread_walks_it(sequential)
        test_a_buffer_shared_by_the_maps_in_a_kernel_keeps_its_values(sequential)
