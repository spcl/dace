# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The passes before GPU code generation: run twice, with stream numbers on nodes, and with maps of unknown size."""

import pytest

import dace
from dace import SDFG, dtypes
from dace.memlet import Memlet
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.gpu_specialization.gpu_stream_wiring import allocate_stream_array
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import (
    GPU_STREAM_ARRAY,
    is_stream_wiring_applied,
)
from dace.transformation.passes.gpu_specialization.stride_unsized_thread_block_maps import StrideUnsizedThreadBlockMaps
from tests.utils import wire_gpu_stream


def build_simple_gpu_copy_sdfg() -> SDFG:
    """Tiny CPU->GPU->CPU pipeline: a host array staged into a GPU_Global transient and copied back,
    enough to trigger the full gpu_specialization pipeline."""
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


def topology_signature(sdfg: SDFG):
    """A coarse but stable signature: array names + per-state node count."""
    arrays = tuple(sorted(sdfg.arrays.keys()))
    state_sizes = tuple((s.label, len(s.nodes()), len(list(s.edges()))) for s in sdfg.states())
    return arrays, state_sizes


def test_pipeline_idempotent_on_simple_sdfg():
    """Re-applying the pipeline leaves the SDFG untouched, also after it was saved and loaded."""
    sdfg = build_simple_gpu_copy_sdfg()

    wire_gpu_stream(sdfg)
    assert is_stream_wiring_applied(sdfg), "first pass must mark wiring as applied"
    assert GPU_STREAM_ARRAY in sdfg.arrays
    sig_after_first = topology_signature(sdfg)

    sdfg = SDFG.from_json(sdfg.to_json())
    wire_gpu_stream(sdfg)

    assert topology_signature(sdfg) == sig_after_first, "re-application must not mutate topology"
    # Defensive: still exactly one ``gpu_streams`` array.
    assert sum(1 for k in sdfg.arrays if k == GPU_STREAM_ARRAY) == 1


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
    """``M`` comes from outside the kernel. A loop in the kernel sets ``k``, and a transition in it sets ``count``."""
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


def test_an_unknown_code_generator_is_an_error():
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="newest"):
        with pytest.raises(ValueError, match="'old' or 'new'"):
            build_simple_gpu_copy_sdfg().generate_code()


if __name__ == "__main__":
    test_an_array_of_the_user_may_not_have_the_name_of_the_streams()
    test_pipeline_idempotent_on_simple_sdfg()
    for stream_id in (None, 0, 1):
        test_a_node_may_only_ask_for_stream_0(stream_id)
    for extent, strides in (("M", False), ("k + 1", True), ("count", True)):
        test_a_thread_block_map_strides_if_only_the_kernel_knows_its_size(extent, strides)
    test_an_unknown_code_generator_is_an_error()
