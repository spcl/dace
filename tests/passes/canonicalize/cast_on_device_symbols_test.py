# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Cast-on-device inner SDFG declares parent symbols with their dtype and predicates."""

import warnings

import dace
from dace import dtypes
from dace.libraries.standard.nodes.copy.expansions.cast_on_device import ExpandCastOnDevice
from dace.libraries.standard.nodes.copy.node import CopyLibraryNode
from dace.sdfg import nodes as sdfg_nodes


def make_cast_sdfg_1d_to_device():
    sdfg = dace.SDFG("cast_sym_1d_to_device")
    sdfg.add_symbol("N", dace.int64, predicates=frozenset({dace.symbolic.Predicate.NONNEGATIVE}))
    sdfg.add_array("h", ["N"], dace.float32, storage=dtypes.StorageType.CPU_Heap)
    sdfg.add_array("d", ["N"], dace.float64, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state("s", is_start_block=True)
    node = CopyLibraryNode("cp")
    state.add_node(node)
    state.add_edge(state.add_read("h"), None, node, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("h[0:N]"))
    state.add_edge(node, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_write("d"), None, dace.Memlet("d[0:N]"))
    return sdfg, state, node


def make_cast_sdfg_1d_to_host():
    sdfg = dace.SDFG("cast_sym_1d_to_host")
    sdfg.add_symbol("N", dace.int64, predicates=frozenset({dace.symbolic.Predicate.NONNEGATIVE}))
    sdfg.add_array("d", ["N"], dace.float32, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("h", ["N"], dace.float64, storage=dtypes.StorageType.CPU_Heap)
    state = sdfg.add_state("s", is_start_block=True)
    node = CopyLibraryNode("cp")
    state.add_node(node)
    state.add_edge(state.add_read("d"), None, node, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("d[0:N]"))
    state.add_edge(node, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_write("h"), None, dace.Memlet("h[0:N]"))
    return sdfg, state, node


def make_cast_sdfg_2d():
    sdfg = dace.SDFG("cast_sym_2d_parent")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64, predicates=frozenset({dace.symbolic.Predicate.POSITIVE}))
    sdfg.add_array("h", ["N", "M"], dace.float32, storage=dtypes.StorageType.CPU_Heap)
    sdfg.add_array("d", ["N", "M"], dace.float64, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state("s", is_start_block=True)
    node = CopyLibraryNode("cp2")
    state.add_node(node)
    state.add_edge(state.add_read("h"), None, node, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("h[0:N, 0:M]"))
    state.add_edge(node, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_write("d"), None, dace.Memlet("d[0:N, 0:M]"))
    return sdfg, state, node


def make_cast_sdfg_in_map():
    sdfg = dace.SDFG("cast_scope_parent")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("h", ["N"], dace.float32, storage=dtypes.StorageType.CPU_Heap)
    sdfg.add_array("d", ["N"], dace.float64, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state("s", is_start_block=True)
    me, mx = state.add_map("m", {"i": "0:N"})
    node = CopyLibraryNode("cp_map")
    state.add_node(node)
    state.add_memlet_path(
        state.add_read("h"), me, node, dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME, memlet=dace.Memlet("h[0:N]")
    )
    state.add_memlet_path(
        node, mx, state.add_write("d"), src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME, memlet=dace.Memlet("d[0:N]")
    )
    return sdfg, state, node


def get_inner(expanded):
    for state in expanded.states():
        for node in state.nodes():
            if isinstance(node, sdfg_nodes.NestedSDFG) and node.sdfg.name.endswith("_cast"):
                return node.sdfg
    raise AssertionError("inner cast SDFG not found")


def test_cast_declares_symbolic_extent_with_parent_dtype():
    sdfg, state, node = make_cast_sdfg_1d_to_device()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        expanded = ExpandCastOnDevice.expansion(node, state, sdfg)
    assert expanded.symbols["N"] == dace.int64
    inner = get_inner(expanded)
    assert inner.symbols["N"] == dace.int64
    assert dace.symbolic.Predicate.NONNEGATIVE in inner.symbol_repo.params.predicates.get("N", frozenset())
    assert tuple(map(str, inner.arrays["src"].shape)) == ("N",)
    assert tuple(map(str, inner.arrays["src"].strides)) == ("1",)
    assert tuple(map(str, inner.arrays["stage"].shape)) == ("N",)
    assert inner.arrays["src"].dtype == dace.float32
    assert inner.arrays["dst"].dtype == dace.float64
    assert inner.arrays["stage"].dtype == dace.float32
    assert inner.arrays["stage"].storage == dtypes.StorageType.GPU_Global
    assert inner.arrays["stage"].pool is True
    inner.validate()
    expanded.validate()


def test_cast_declares_symbolic_extent_and_stride():
    sdfg, state, node = make_cast_sdfg_2d()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        expanded = ExpandCastOnDevice.expansion(node, state, sdfg)
    inner = get_inner(expanded)
    assert inner.symbols["N"] == dace.int64
    assert inner.symbols["M"] == dace.int64
    assert dace.symbolic.Predicate.POSITIVE in inner.symbol_repo.params.predicates.get("M", frozenset())
    assert dace.symbolic.Predicate.POSITIVE not in inner.symbol_repo.params.predicates.get("N", frozenset())
    assert tuple(map(str, inner.arrays["src"].shape)) == ("N", "M")
    assert tuple(map(str, inner.arrays["src"].strides)) == ("M", "1")
    assert tuple(map(str, inner.arrays["stage"].shape)) == ("N", "M")
    assert tuple(map(str, inner.arrays["stage"].strides)) == ("M", "1")
    assert inner.arrays["stage"].dtype == dace.float32
    assert inner.arrays["stage"].storage == dtypes.StorageType.GPU_Global
    inner.validate()
    expanded.validate()


def test_cast_device_to_host_uses_host_dtype():
    sdfg, state, node = make_cast_sdfg_1d_to_host()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        expanded = ExpandCastOnDevice.expansion(node, state, sdfg)
    inner = get_inner(expanded)
    assert inner.symbols["N"] == dace.int64
    assert dace.symbolic.Predicate.NONNEGATIVE in inner.symbol_repo.params.predicates.get("N", frozenset())
    assert inner.arrays["src"].dtype == dace.float32
    assert inner.arrays["dst"].dtype == dace.float64
    assert inner.arrays["stage"].dtype == dace.float64
    assert inner.arrays["stage"].storage == dtypes.StorageType.GPU_Global
    assert inner.arrays["stage"].pool is True
    assert inner.arrays["src"].storage == dtypes.StorageType.GPU_Global
    assert inner.arrays["dst"].storage == dtypes.StorageType.CPU_Heap
    inner.validate()
    expanded.validate()


def test_cast_never_declares_enclosing_map_param():
    sdfg, state, node = make_cast_sdfg_in_map()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        expanded = ExpandCastOnDevice.expansion(node, state, sdfg)
    assert "N" in expanded.symbols
    assert "i" not in expanded.symbols
    inner = get_inner(expanded)
    assert "N" in inner.symbols
    assert "i" not in inner.symbols
    assert inner.symbols["N"] == dace.int64
    inner.validate()
    expanded.validate()


if __name__ == "__main__":
    test_cast_declares_symbolic_extent_with_parent_dtype()
    test_cast_declares_symbolic_extent_and_stride()
    test_cast_device_to_host_uses_host_dtype()
    test_cast_never_declares_enclosing_map_param()
    print("OK")
