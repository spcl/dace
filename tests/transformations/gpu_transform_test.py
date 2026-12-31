# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Unit tests for the GPU to-device transformation."""

import re
import warnings

import numpy as np
import pytest

import dace
from dace.transformation.dataflow import GPUTransformLocalStorage
from dace.transformation.interstate import GPUTransformSDFG


def test_toplevel_transient_lifetime():
    N = dace.symbol("N")

    @dace.program
    def program(A: dace.float64[20, 20]):
        for i in range(20):
            tmp = A[:i, :i]
            tmp2 = A[:5, :N]
            tmp *= 5
            tmp2 *= 10

    sdfg = program.to_sdfg()
    sdfg.apply_transformations(GPUTransformSDFG, options=dict(toplevel_trans=True))

    for name, desc in sdfg.arrays.items():
        if name == "tmp2" and type(desc) is dace.data.Array:
            assert desc.lifetime.is_region and desc.lifetime.levels_up == -1
        else:
            assert not desc.lifetime.is_region


@pytest.mark.gpu
def test_scalar_to_symbol_in_nested_sdfg():
    """
    GPUTransformSDFG will automatically create copy-out states for GPU scalars that are used in host-side interstate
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
    sdfg.apply_transformations(GPUTransformSDFG)
    out = sdfg(a=4)
    assert np.array_equal(out, np.array([0, 10] * 5, dtype=np.int32))


@pytest.mark.gpu
def test_write_subset():

    @dace.program
    def write_subset(A: dace.int32[20, 20]):
        for i, j in dace.map[2:18, 2:18]:
            A[i, j] = i + j

    sdfg = write_subset.to_sdfg(simplify=True)
    sdfg.apply_transformations(GPUTransformSDFG)

    ref = np.ones((20, 20), dtype=np.int32)
    val = np.copy(ref)

    write_subset.f(ref)
    sdfg(A=val)

    assert np.array_equal(ref, val)


def test_write_full():

    M, N = dace.symbol("M"), dace.symbol("N")

    @dace.program
    def write_full(A: dace.int32[M, N]):
        for i, j in dace.map[0:M, 0:N]:
            A[i, j] = i + j

    sdfg = write_full.to_sdfg(simplify=True)
    sdfg.apply_transformations(GPUTransformSDFG)

    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, dace.nodes.AccessNode) and node.data == "A":
                assert state.out_degree(node) == 0


@pytest.mark.gpu
def test_write_subset_dynamic():

    @dace.program
    def write_subset_dynamic(A: dace.int32[20, 20], x: dace.int32[20], y: dace.int32[20]):
        for i, j in dace.map[2:18, 2:18]:
            A[x[i], y[j]] = i + j

    sdfg = write_subset_dynamic.to_sdfg(simplify=True)
    sdfg.apply_transformations(GPUTransformSDFG)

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
    assert sdfg.apply_transformations(GPUTransformSDFG) == 1
    assert _copied_to_gpu(sdfg) == (set() if write == "full" else {"A"})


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
    assert sdfg.apply_transformations(GPUTransformSDFG) == 1
    assert _copied_to_gpu(sdfg) == {"A"}


@pytest.mark.gpu
def test_reduction_through_view():
    sdfg = _sdfg_with_view_in_map("reduction")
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

    sdfg.apply_gpu_transformations(
        validate=True,
        validate_all=True,
        permissive=True,
        sequential_innermaps=True,
        register_transients=False,
        simplify=False,
    )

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
    sdfg.apply_transformations(GPUTransformSDFG, options=dict(simplify=False))
    sdfg.validate()


# Reproducer (never remove): GPUTransformSDFG failed with a TypeError on a tasklet with an ordering edge (#2259)
def test_a_free_tasklet_keeps_its_ordering_edges():
    sdfg = dace.SDFG("ordered_free_tasklet")
    sdfg.add_array("A", [1], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    first, second = state.add_access("A"), state.add_access("A")
    set_one = state.add_tasklet("set_one", {}, {"o"}, "o = 1.0")
    set_two = state.add_tasklet("set_two", {}, {"o"}, "o = 2.0")
    state.add_edge(set_one, "o", first, None, dace.Memlet("A[0]"))
    state.add_nedge(first, set_two, dace.Memlet())
    state.add_edge(set_two, "o", second, None, dace.Memlet("A[0]"))
    sdfg.apply_transformations(GPUTransformSDFG, options=dict(simplify=False))
    sdfg.validate()

    kernel = next(
        n for n in state.nodes() if isinstance(n, dace.nodes.MapEntry) and state.out_edges(n)[0].dst is set_two
    )
    assert [(e.src, e.dst_conn, e.data.is_empty()) for e in state.in_edges(kernel)] == [(first, None, True)]


def filter_into(stream_is_argument: bool) -> dace.SDFG:
    """A map pushes elements of ``A`` onto a stream, which is an argument or goes on into the array ``out``."""
    sdfg = dace.SDFG("filter_into_argument" if stream_is_argument else "filter_into_array")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_stream("S", dace.float64, buffer_size=20, transient=not stream_is_argument)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("select", {"i": "0:20"})
    push = state.add_tasklet("push", {"a"}, {"s"}, "if a > 0.5:\n    s = a")
    queue = state.add_access("S")
    state.add_memlet_path(state.add_read("A"), entry, push, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(push, exit_node, queue, src_conn="s", memlet=dace.Memlet("S[0]", dynamic=True))
    if not stream_is_argument:
        sdfg.add_array("out", [20], dace.float64)
        state.add_nedge(queue, state.add_write("out"), dace.Memlet("out[0:20]"))
    return sdfg


# Reproducer (never remove): the queue of a stream argument was copied to the device like an array (#2259, sample
# explicit/fibonacci.py)
def test_a_stream_argument_stays_on_the_host():
    assert filter_into(stream_is_argument=True).apply_transformations(GPUTransformSDFG) == 0


# Reproducer (never remove): a program with a stream argument stayed on the CPU without a word (#2259 review 8, G4)
def test_a_stream_argument_is_reported():
    sdfg = filter_into(stream_is_argument=True)
    sdfg.add_state_after(sdfg.start_state)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sdfg.apply_gpu_transformations()
    assert [str(w.message).count("stream arguments ['S']") for w in caught] == [1], [str(w.message) for w in caught]


# Reproducer (never remove): the new generator refused a queue that lies over an array (#2259, sample explicit/filter.py)
@pytest.mark.parametrize("implementation", ("old", "new"))
def test_a_stream_into_an_array_is_not_copied(implementation: str):
    sdfg = filter_into(stream_is_argument=False)
    assert sdfg.apply_transformations(GPUTransformSDFG) == 1
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        code = "\n".join(obj.clean_code for obj in sdfg.generate_code())
    assert re.search(r"__dace_alloc_\w+\(gpu_out", code), "the queue has memory of its own"


if __name__ == "__main__":
    test_toplevel_transient_lifetime()
    test_scalar_to_symbol_in_nested_sdfg()
    test_write_subset()
    test_write_full()
    test_write_subset_dynamic()
    for kind in ("reduction", "dynamic", "partial", "full"):
        test_write_through_view(kind)
    test_copy_view_to_output()
    test_reduction_through_view()
    for scalar in [False, True]:
        for transient in [False, True]:
            test_free_tasklet(transient, scalar)
    test_gpu_local_storage_of_a_nested_sdfg_row()
    test_interstate_condition_reads_a_host_copy_of_a_gpu_map_output()
    test_a_free_tasklet_keeps_its_ordering_edges()
    test_a_stream_argument_stays_on_the_host()
    test_a_stream_argument_is_reported()
    for implementation in ("old", "new"):
        test_a_stream_into_an_array_is_not_copied(implementation)
