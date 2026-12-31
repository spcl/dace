# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A masked copy's tile-kernel statement gates its lanes by ``_mask`` only when it has one."""

import dace
from dace.codegen.python.dialects.triton import Triton
from dace.codegen.python.kernel import KernelEmitter, TileStatement, node_has_mask
from dace.libraries.standard.nodes.copy.common import INPUT_CONNECTOR_NAME, OUTPUT_CONNECTOR_NAME
from dace.libraries.tileops import MaskedCopyLibraryNode

WIDTHS = (8,)


def masked_load_sdfg(name: str, has_mask: bool) -> tuple[dace.SDFG, dace.SDFGState, MaskedCopyLibraryNode]:
    """``A[0:8]`` loaded into a register tile, under ``M`` when ``has_mask`` holds."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", (8,), dace.float64)
    sdfg.add_array("TILE", (8,), dace.float64, transient=True, storage=dace.StorageType.Register)
    state = sdfg.add_state()
    node = MaskedCopyLibraryNode("mcopy", widths=WIDTHS, has_mask=has_mask)
    state.add_node(node)
    state.add_edge(state.add_read("A"), None, node, INPUT_CONNECTOR_NAME, dace.Memlet("A[0:8]"))
    if has_mask:
        sdfg.add_array("M", (8,), dace.bool_)
        sdfg.add_array("MASKT", (8,), dace.bool_, transient=True, storage=dace.StorageType.Register)
        mask = state.add_access("MASKT")
        state.add_edge(state.add_read("M"), None, mask, None, dace.Memlet("M[0:8]"))
        state.add_edge(mask, None, node, "_mask", dace.Memlet("MASKT[0:8]"))
    state.add_edge(node, OUTPUT_CONNECTOR_NAME, state.add_access("TILE"), None, dace.Memlet("TILE[0:8]"))
    return sdfg, state, node


def lane_mask_of(sdfg: dace.SDFG, state: dace.SDFGState, node: MaskedCopyLibraryNode) -> str | None:
    """The lane mask the tile kernel statement of ``node`` loads and stores under."""
    return TileStatement(KernelEmitter(sdfg, Triton()), sdfg, state, node).lane_mask()


def test_a_masked_copy_with_a_mask_loads_under_it() -> None:
    sdfg, state, node = masked_load_sdfg("masked_copy_with_mask", True)
    assert node_has_mask(node) is True
    mask = lane_mask_of(sdfg, state, node)
    assert mask is not None and "MASKT" in mask


def test_a_masked_copy_without_a_mask_loads_every_lane() -> None:
    sdfg, state, node = masked_load_sdfg("masked_copy_without_mask", False)
    assert node_has_mask(node) is False
    assert lane_mask_of(sdfg, state, node) is None


if __name__ == "__main__":
    test_a_masked_copy_with_a_mask_loads_under_it()
    test_a_masked_copy_without_a_mask_loads_every_lane()
