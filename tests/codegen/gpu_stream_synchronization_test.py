# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""State-boundary synchronization of the GPU streams a state actually used.

A stream-unaware GPU callback is pinned to the legacy default stream. DaCe's own streams are
``StreamNonBlocking``, which opts them out of that stream's implicit serialization, so it needs
synchronizing at the end of a state like any other -- otherwise the host reads the callback's output
as soon as ``__program_*`` returns, whatever the device is still doing.

These assert on emitted code, so they need a GPU for neither compilation nor a run.
"""

import re
import warnings

import numpy as np

import dace
from dace import SDFG, InterstateEdge, Memlet
from dace.sdfg.state import LoopRegion
from dace.transformation.dataflow import GPUTransformMap


def dace_inhibitor(f):
    """Keeps the frontend from inlining the function, so it becomes a callback tasklet."""
    return f


@dace_inhibitor
def scale_on_its_own_stream(arr):
    arr *= 2


def generated_code_for(program, *args) -> str:
    """Every generated file for ``program`` after GPU transformation, joined."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sdfg = program.to_sdfg(*args)
        sdfg.apply_gpu_transformations()
        return "\n".join(code.clean_code for code in sdfg.generate_code())


def callback_code() -> str:
    """A GPU array handed to a callback that never names ``__dace_current_stream``."""

    @dace.program
    def gpucallback(A: dace.float64[20]):
        tmp = dace.ndarray([20], dace.float64, storage=dace.StorageType.GPU_Global)
        tmp[:] = A
        scale_on_its_own_stream(tmp)
        A[:] = tmp

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sdfg = gpucallback.to_sdfg()
        return "\n".join(code.clean_code for code in sdfg.generate_code())


def test_the_default_stream_is_synchronized_at_the_end_of_its_state():
    """Nothing else orders it: DaCe's streams are non-blocking, and the host returns right after."""
    code = callback_code()
    assert re.search(r"StreamSynchronize\(nullptr\)", code), (
        "the state pinned to the default stream ends without synchronizing it, so the host reads the "
        "callback output while the device may still be writing it"
    )


def test_the_synchronization_fences_the_callback_rather_than_preceding_it():
    """A sync emitted before the work it guards orders nothing.

    Anchored on the callback, the one thing both simplification settings emit alike: with
    ``optimizer.automatic_simplification`` off the callback gets its own state and the copies around
    it sit on a created stream, so there is no null-stream copy here to anchor on.
    """
    code = callback_code()
    callback = re.search(r"scale_on_its_own_stream\([A-Za-z_]\w*\);", code)
    assert callback, "the callback tasklet was not emitted, so this test is anchored on nothing"
    sync = re.search(r"StreamSynchronize\(nullptr\)", code)
    assert sync, "no default-stream synchronization was emitted"
    assert sync.start() > callback.start(), "the default-stream synchronization precedes the callback it guards"
    assert not re.search(r"Async\([^;]*nullptr\)", code[sync.end() :]), (
        "work is queued on the default stream after the last synchronization of it"
    )


def test_the_default_stream_is_never_rendered_as_an_array_index():
    """``nullptr`` names the stream directly; the context's array holds only the created streams."""
    code = callback_code()
    bad = re.findall(r"\w+\[nullptr\]", code)
    assert not bad, f"the default stream is used to index an array, which does not compile: {bad}"


def test_a_state_on_a_created_stream_still_synchronizes_that_stream():
    """The default stream is an addition, not a replacement -- the indexed streams still sync."""

    @dace.program
    def doubler(a: dace.float64[64], b: dace.float64[64]):
        b[:] = a * 2

    code = generated_code_for(doubler, np.zeros(64), np.zeros(64))
    assert re.search(r"StreamSynchronize\(__state->gpu_context->streams\[\d+\]\)", code), (
        "a state whose work runs on a created stream no longer synchronizes it"
    )


def test_the_synchronization_before_a_host_node_names_the_state_in_its_region():
    """
    A host access node that a GPU map writes and a host map reads waits for the stream of the GPU map. The line
    that does so names its state by the position of the state in its control flow region, which is not its position
    in the SDFG.
    """
    sdfg = SDFG("gpu_stream_synchronization_in_region")
    for name in "ABC":
        sdfg.add_array(name, [20], dace.float64)
    sdfg.add_symbol("step", dace.int64)
    before = sdfg.add_state("before", is_start_block=True)
    loop = LoopRegion("loop", "step < 4", "step", "step = 0", "step = step + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(before, loop, InterstateEdge())
    first = loop.add_state("first", is_start_block=True)
    second = loop.add_state_after(first, "second")
    _, map_entry, map_exit = second.add_mapped_tasklet(
        "double", {"i": "0:20"}, {"a": Memlet("A[i]")}, "b = 2 * a", {"b": Memlet("B[i]")}, external_edges=True
    )
    written = next(edge.dst for edge in second.out_edges(map_exit))
    second.add_mapped_tasklet(
        "triple",
        {"i": "0:20"},
        {"b": Memlet("B[i]")},
        "c = 3 * b",
        {"c": Memlet("C[i]")},
        external_edges=True,
        input_nodes={"B": written},
    )
    GPUTransformMap.apply_to(sdfg, map_entry=map_entry)
    sdfg.validate()

    code = "\n".join(generated.clean_code for generated in sdfg.generate_code())
    assert "StreamSynchronize" in code


if __name__ == "__main__":
    test_the_default_stream_is_synchronized_at_the_end_of_its_state()
    test_the_synchronization_fences_the_callback_rather_than_preceding_it()
    test_the_default_stream_is_never_rendered_as_an_array_index()
    test_a_state_on_a_created_stream_still_synchronizes_that_stream()
    test_the_synchronization_before_a_host_node_names_the_state_in_its_region()
