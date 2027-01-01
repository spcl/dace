# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A ``block_size`` of the user next to the sizes of ``GPU_ThreadBlock`` maps."""

import pytest

import dace
from dace.transformation import gpu_helpers
from dace.transformation.passes.gpu_specialization.codegen_preprocess_passes import AddThreadBlockMaps


def kernel_with_nested_threadblock(user_block_size, tb_extent: int) -> tuple:
    sdfg = dace.SDFG("infer_block")
    sdfg.add_array("A", [tb_extent], dace.float64, storage=dace.dtypes.StorageType.GPU_Global, transient=False)
    state = sdfg.add_state("s")

    dev_me, dev_mx = state.add_map("kernel", dict(i="0:1"), schedule=dace.dtypes.ScheduleType.GPU_Device)
    dev_me.map.schedule = dev_me.map.schedule.replace(block_size=user_block_size)
    tb_me, tb_mx = state.add_map("tb", dict(j=f"0:{tb_extent}"), schedule=dace.dtypes.ScheduleType.GPU_ThreadBlock)
    t = state.add_tasklet("w", {}, {"o": None}, "o = 1.0")
    a = state.add_write("A")

    tb_mx.add_scope_connectors("A")
    dev_mx.add_scope_connectors("A")
    state.add_nedge(dev_me, tb_me, dace.Memlet())
    state.add_nedge(tb_me, t, dace.Memlet())
    state.add_edge(t, "o", tb_mx, "IN_A", dace.Memlet("A[j]"))
    state.add_edge(tb_mx, "OUT_A", dev_mx, "IN_A", dace.Memlet(f"A[0:{tb_extent}]"))
    state.add_edge(dev_mx, "OUT_A", a, None, dace.Memlet(f"A[0:{tb_extent}]"))
    return sdfg, state, dev_me


def test_infer_block_size_conflict_with_larger_threadblock_map():
    """A ``block_size`` below the size of a thread-block map must raise, not be overridden."""
    sdfg, _state, _dev = kernel_with_nested_threadblock([32, 1, 1], tb_extent=64)
    with pytest.raises(ValueError, match="conflicts with its thread-block maps"):
        AddThreadBlockMaps().apply_pass(sdfg, {})


@pytest.mark.parametrize("user_block_size", ([64, 1, 1], [64]))
def test_infer_block_size_matching_user_and_threadblock_no_conflict(user_block_size):
    sdfg, state, dev = kernel_with_nested_threadblock(user_block_size, tb_extent=64)
    AddThreadBlockMaps().apply_pass(sdfg, {})
    block = gpu_helpers.kernel_dimensions(dev, state.scope_subgraph(dev)).block_size
    assert [int(b) for b in block] == [64, 1, 1], block


def test_infer_block_size_of_a_threadblock_map_in_a_nested_sdfg_uses_outer_symbols():
    """A nested ``M`` of 32 gives a block of 32. The host sizes the launch and does not know ``M``."""
    inner = dace.SDFG("inner")
    inner.add_symbol("M", dace.int64)
    inner.add_array("a", [64], dace.float64, storage=dace.dtypes.StorageType.GPU_Global)
    inner_state = inner.add_state("s", is_start_block=True)
    inner_state.add_mapped_tasklet(
        "tb",
        {"j": "0:M"},
        {},
        "o = 1.0",
        {"o": dace.Memlet("a[j]")},
        schedule=dace.dtypes.ScheduleType.GPU_ThreadBlock,
        external_edges=True,
    )

    sdfg = dace.SDFG("infer_block_nested")
    sdfg.add_array("A", [64], dace.float64, storage=dace.dtypes.StorageType.GPU_Global)
    state = sdfg.add_state("s")
    dev_me, dev_mx = state.add_map("kernel", dict(i="0:1"), schedule=dace.dtypes.ScheduleType.GPU_Device)
    nsdfg = state.add_nested_sdfg(inner, {}, {"a": None}, symbol_mapping={"M": 32})
    state.add_nedge(dev_me, nsdfg, dace.Memlet())
    state.add_memlet_path(nsdfg, dev_mx, state.add_write("A"), src_conn="a", memlet=dace.Memlet("A[0:64]"))
    sdfg.validate()

    AddThreadBlockMaps().apply_pass(sdfg, {})
    block = gpu_helpers.kernel_dimensions(dev_me, state.scope_subgraph(dev_me)).block_size
    assert [int(b) for b in block] == [32, 1, 1], block


if __name__ == "__main__":
    test_infer_block_size_conflict_with_larger_threadblock_map()
    for size in ([64, 1, 1], [64]):
        test_infer_block_size_matching_user_and_threadblock_no_conflict(size)
    test_infer_block_size_of_a_threadblock_map_in_a_nested_sdfg_uses_outer_symbols()
