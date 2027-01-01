# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests the pass that flattens all maps of an SDFG."""

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.sdfg import nodes
from dace.transformation.auto.auto_optimize import auto_optimize
from dace.transformation.dataflow import MapFlattening
from dace.transformation.passes import FlattenMaps

M, N = (dace.symbol(name, positive=True) for name in "MN")


def _map_params(sdfg: dace.SDFG) -> list[list[str]]:
    return sorted(n.map.params for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))


def _scale_state(sdfg: dace.SDFG, label: str, source: str, target: str, index: str = "i, j") -> dace.SDFGState:
    state = sdfg.add_state(label)
    state.add_mapped_tasklet(
        label,
        {"i": "0:4", "j": "0:6"},
        {"a": dace.Memlet(f"{source}[i, j]")},
        "b = a * 2",
        {"b": dace.Memlet(f"{target}[{index}]")},
        external_edges=True,
    )
    return state


def test_flatten_maps_in_all_states():
    """Every map is flattened, except for one that does not traverse its containers contiguously."""
    sdfg = dace.SDFG("flatten_maps_in_all_states")
    sdfg.add_array("A", [4, 6], dace.float64)
    sdfg.add_transient("T", [4, 6], dace.float64)
    sdfg.add_array("B", [4, 6], dace.float64)
    sdfg.add_array("C", [6, 4], dace.float64)
    first = _scale_state(sdfg, "first", "A", "T")
    second = _scale_state(sdfg, "second", "T", "B")
    third = _scale_state(sdfg, "third", "T", "C", "j, i")
    sdfg.add_edge(first, second, dace.InterstateEdge())
    sdfg.add_edge(second, third, dace.InterstateEdge())

    assert FlattenMaps().apply_pass(sdfg, {}) == 2
    sdfg.validate()
    assert _map_params(sdfg) == [["i", "j"], ["i_j"], ["i_j"]]
    assert FlattenMaps().apply_pass(sdfg, {}) is None

    A = np.random.rand(4, 6)
    B, C = np.zeros([4, 6]), np.zeros([6, 4])
    sdfg(A=A, B=B, C=C)
    assert np.array_equal(B, A * 4)
    assert np.array_equal(C, (A * 4).T)


def test_flatten_nested_maps():
    """Both an outer map and the map in its scope are flattened."""
    sdfg = dace.SDFG("flatten_nested_maps")
    sdfg.add_array("A", [4, 5, 6, 7], dace.float64)
    sdfg.add_array("B", [4, 5, 6, 7], dace.float64)
    state = sdfg.add_state()
    outer_entry, outer_exit = state.add_map("outer", {"i": "0:4", "j": "0:5"})
    inner_entry, inner_exit = state.add_map("inner", {"k": "0:6", "l": "0:7"})
    tasklet = state.add_tasklet("compute", {"a"}, {"b"}, "b = a + 1")
    state.add_memlet_path(
        state.add_read("A"), outer_entry, inner_entry, tasklet, dst_conn="a", memlet=dace.Memlet("A[i, j, k, l]")
    )
    state.add_memlet_path(
        tasklet, inner_exit, outer_exit, state.add_write("B"), src_conn="b", memlet=dace.Memlet("B[i, j, k, l]")
    )

    assert FlattenMaps().apply_pass(sdfg, {}) == 2
    sdfg.validate()
    assert _map_params(sdfg) == [["i_j"], ["k_l"]]

    A, B = np.random.rand(4, 5, 6, 7), np.zeros([4, 5, 6, 7])
    sdfg(A=A, B=B)
    assert np.array_equal(B, A + 1)


def test_nested_sdfg_with_renamed_symbols():
    """A nested SDFG in the map uses other names for the map parameters, which flattening alone does not support."""
    nested = dace.SDFG("nested")
    sdfg = dace.SDFG("flatten_maps_renamed_symbols")
    for name in "AB":
        nested.add_array(name, [4, 6], dace.float64)
        sdfg.add_array(name, [4, 6], dace.float64)
    for name in ("row", "column"):
        nested.add_symbol(name, dace.int64)
    body = nested.add_state()
    tasklet = body.add_tasklet("compute", {"a"}, {"b"}, "b = a * 2")
    body.add_edge(body.add_read("A"), None, tasklet, "a", dace.Memlet("A[row, column]"))
    body.add_edge(tasklet, "b", body.add_write("B"), None, dace.Memlet("B[row, column]"))
    state = sdfg.add_state()
    entry, exit_node = state.add_map("outer", {"i": "0:4", "j": "0:6"})
    node = state.add_nested_sdfg(nested, {"A"}, {"B"}, {"row": "i", "column": "j"})
    state.add_memlet_path(state.add_read("A"), entry, node, dst_conn="A", memlet=dace.Memlet("A[0:4, 0:6]"))
    state.add_memlet_path(node, exit_node, state.add_write("B"), src_conn="B", memlet=dace.Memlet("B[0:4, 0:6]"))

    assert sdfg.apply_transformations(MapFlattening) == 0
    assert FlattenMaps().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert _map_params(sdfg) == [["i_j"]]

    A, B = np.random.rand(4, 6), np.zeros([4, 6])
    sdfg(A=A, B=B)
    assert np.array_equal(B, A * 2)


@pytest.mark.parametrize("device", (dtypes.DeviceType.CPU, dtypes.DeviceType.GPU))
def test_flatten_maps_in_auto_optimize(device):
    """Automatic optimization flattens maps on both devices, also after fusing them."""

    @dace.program
    def flatten_maps_auto_optimize(A: dace.float64[N, M, 3], B: dace.float64[N, M, 3]):
        T = A * 2
        B[:] = T + 1

    sdfg = auto_optimize(flatten_maps_auto_optimize.to_sdfg(), device)
    maps = [
        n.map
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.MapEntry) and n.map.schedule != dtypes.ScheduleType.Sequential
    ]
    assert maps and all(len(m.params) == 1 for m in maps)

    if device == dtypes.DeviceType.CPU:
        A, B = np.random.rand(4, 5, 3), np.zeros([4, 5, 3])
        sdfg(A=A, B=B, N=4, M=5)
        assert np.allclose(B, A * 2 + 1)


if __name__ == "__main__":
    test_flatten_maps_in_all_states()
    test_flatten_nested_maps()
    test_nested_sdfg_with_renamed_symbols()
    test_flatten_maps_in_auto_optimize(dtypes.DeviceType.CPU)
    test_flatten_maps_in_auto_optimize(dtypes.DeviceType.GPU)
