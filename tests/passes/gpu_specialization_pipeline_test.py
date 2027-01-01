# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The passes before GPU code generation."""

import pytest

import dace
from dace import SDFG, dtypes
from dace.memlet import Memlet
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.gpu_specialization.gpu_stream_wiring import allocate_stream_array
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import GPU_STREAM_ARRAY
from dace.transformation.passes.gpu_specialization.stride_unsized_thread_block_maps import StrideUnsizedThreadBlockMaps
from tests.utils import wire_gpu_stream


def build_simple_gpu_copy_sdfg() -> SDFG:
    """A host array goes to the device and back."""
    sdfg = SDFG("idem_pipeline")
    sdfg.add_array("A", [16], dace.float32)
    sdfg.add_array("B", [16], dace.float32)
    sdfg.add_array("G", [16], dace.float32, storage=dtypes.StorageType.GPU_Global, transient=True)

    state = sdfg.add_state("s0")
    a = state.add_access("A")
    g1 = state.add_access("G")
    g2 = state.add_access("G")
    b = state.add_access("B")
    state.add_edge(a, None, g1, None, Memlet("G[0:16]"))
    state.add_edge(g1, None, g2, None, Memlet("G[0:16]"))
    state.add_edge(g2, None, b, None, Memlet("B[0:16]"))
    return sdfg


@pytest.mark.parametrize("stream", (None, 0, 1))
def test_a_node_may_only_ask_for_stream_0(stream):
    sdfg = build_simple_gpu_copy_sdfg()
    next(iter(next(iter(sdfg.states())).data_nodes())).gpu_stream_id = stream
    if stream:
        with pytest.raises(NotImplementedError, match="gpu_stream_id"):
            wire_gpu_stream(sdfg)
    else:
        wire_gpu_stream(sdfg)


def test_an_array_of_the_user_may_not_have_the_name_of_the_streams():
    sdfg = SDFG("reserved_name_collision")
    sdfg.add_array(GPU_STREAM_ARRAY, [4], dace.float64)
    with pytest.raises(NameError):
        allocate_stream_array(sdfg)


@pytest.mark.parametrize("size, is_strided", (("M", False), ("k + 1", True), ("count", True)))
def test_a_thread_block_map_strides_if_only_the_kernel_knows_its_size(size, is_strided):
    """``M`` comes from outside the kernel. The kernel itself sets ``k`` and ``count``."""
    body = SDFG("body")
    body.add_array("A", [64], dace.float64, storage=dtypes.StorageType.GPU_Global)
    for symbol in ("M", "k", "count"):
        body.add_symbol(symbol, dace.int32)
    loop = LoopRegion("loop", "k < 4", "k", "k = 0", "k = k + 1")
    body.add_edge(body.add_state(is_start_block=True), loop, dace.InterstateEdge(assignments={"count": "M / 2"}))
    _, entry, _ = loop.add_state(is_start_block=True).add_mapped_tasklet(
        "threads",
        {"t": f"0:{size}"},
        {},
        "o = t",
        {"o": Memlet("A[t]")},
        schedule=dtypes.ScheduleType.GPU_ThreadBlock,
        external_edges=True,
    )
    sdfg = SDFG("unknown_size")
    sdfg.add_symbol("M", dace.int32)
    sdfg.add_array("A", [64], dace.float64, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state()
    kernel, kernel_exit = state.add_map("kernel", {"i": "0:4"}, schedule=dtypes.ScheduleType.GPU_Device)
    call = state.add_nested_sdfg(body, {}, {"A"}, symbol_mapping={"M": "M", "k": 0, "count": 0})
    state.add_nedge(kernel, call, Memlet())
    state.add_memlet_path(call, kernel_exit, state.add_write("A"), src_conn="A", memlet=Memlet("A[0:64]"))

    assert StrideUnsizedThreadBlockMaps().apply_pass(sdfg, {}) == (1 if is_strided else None)
    assert entry.map.schedule.strided == is_strided


# Reproducer (never remove): `new` refused a register array that two kernels use, which main declares (#2259 review 9)
def test_a_register_array_that_cannot_leave_its_kernels_stays():
    sdfg = SDFG("register_in_two_kernels")
    sdfg.add_array("A", [32], dace.float32, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_transient("tmp", [32], dace.float32, storage=dtypes.StorageType.Register)
    first = sdfg.add_state()
    for state in (first, sdfg.add_state_after(first)):
        entry, exit_node = state.add_map("kernel", {"i": "0:32"}, schedule=dtypes.ScheduleType.GPU_Device)
        load, store = (state.add_tasklet(name, {"x"}, {"y"}, "y = x") for name in ("load", "store"))
        tmp = state.add_access("tmp")
        state.add_memlet_path(state.add_read("A"), entry, load, dst_conn="x", memlet=Memlet("A[i]"))
        state.add_edge(load, "y", tmp, None, Memlet("tmp[i]"))
        state.add_edge(tmp, None, store, "x", Memlet("tmp[i]"))
        state.add_memlet_path(store, exit_node, state.add_write("A"), src_conn="y", memlet=Memlet("A[i]"))
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="new"):
        with pytest.warns(UserWarning, match="Not moving 'tmp' out of its GPU kernel"):
            sdfg.generate_code()


def test_an_unknown_code_generator_is_an_error():
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="newest"):
        with pytest.raises(ValueError, match="'old' or 'new'"):
            build_simple_gpu_copy_sdfg().generate_code()


if __name__ == "__main__":
    test_a_register_array_that_cannot_leave_its_kernels_stays()
    test_an_array_of_the_user_may_not_have_the_name_of_the_streams()
    for stream_id in (None, 0, 1):
        test_a_node_may_only_ask_for_stream_0(stream_id)
    for extent, strides in (("M", False), ("k + 1", True), ("count", True)):
        test_a_thread_block_map_strides_if_only_the_kernel_knows_its_size(extent, strides)
    test_an_unknown_code_generator_is_an_error()
