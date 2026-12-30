# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The wiring of the GPU stream: run twice, and with stream numbers on nodes."""

import pytest

import dace
from dace import SDFG, dtypes
from dace.memlet import Memlet
from dace.transformation.passes.gpu_specialization.gpu_stream_wiring import allocate_stream_array
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import (
    GPU_STREAM_ARRAY,
    is_stream_wiring_applied,
)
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


if __name__ == "__main__":
    test_an_array_of_the_user_may_not_have_the_name_of_the_streams()
    test_pipeline_idempotent_on_simple_sdfg()
    for stream_id in (None, 0, 1):
        test_a_node_may_only_ask_for_stream_0(stream_id)
