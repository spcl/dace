# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Names and stream declarations in the code that all code generators share. Codegen only."""

import re

import dace
from dace import dtypes
from dace.codegen.targets.cpp import current_stream_declaration


# Reproducer (never remove): two program-long register arrays of nested SDFGs got one name and one buffer (second #2259 review, 8)
def test_program_long_register_arrays_of_two_nested_sdfgs_have_two_names():
    sdfg = dace.SDFG("two_register_buffers")
    sdfg.add_array("A", [8], dace.float64)
    previous = None
    for size in (4, 8):
        inner = dace.SDFG(f"inner_{size}")
        inner.add_array("A", [8], dace.float64)
        inner.add_transient(
            "tmp", [size], dace.float64, dtypes.StorageType.Register, lifetime=dtypes.AllocationLifetime.Global
        )
        body = inner.add_state()
        tmp = body.add_access("tmp")
        body.add_edge(body.add_tasklet("first", {}, {"o"}, "o = 1"), "o", tmp, None, dace.Memlet("tmp[0]"))
        body.add_nedge(tmp, body.add_write("A"), dace.Memlet("tmp[0] -> [0]"))
        state = sdfg.add_state(f"call_{size}")
        if previous is not None:
            sdfg.add_edge(previous, state, dace.InterstateEdge())
        previous = state
        node = state.add_nested_sdfg(inner, {}, {"A"})
        node.no_inline = True
        state.add_edge(node, "A", state.add_write("A"), None, dace.Memlet("A[0:8]"))
    code = sdfg.generate_code()[0].clean_code
    assert len(set(re.findall(r"\b__\d+_tmp\b", code))) == 2, code


# Reproducer (never remove): the old generator named an undeclared stream in a tasklet without GPU memory (second #2259 review, 7)
def test_a_tasklet_with_a_stream_declares_it_without_gpu_memory():
    sdfg = dace.SDFG("stream_without_gpu_memory")
    sdfg.add_array("A", [1], dace.float64, storage=dtypes.StorageType.CPU_Pinned)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("host", {}, {"o"}, "o = 1;", language=dtypes.Language.CPP)
    state.add_edge(tasklet, "o", state.add_write("A"), None, dace.Memlet("A[0]"))
    assert current_stream_declaration(sdfg, state, tasklet, old_gpu=True) is None
    tasklet._cuda_stream = 0  # As the old generator assigns it
    assert "__dace_current_stream = " in current_stream_declaration(sdfg, state, tasklet, old_gpu=True)


if __name__ == "__main__":
    test_program_long_register_arrays_of_two_nested_sdfgs_have_two_names()
    test_a_tasklet_with_a_stream_declares_it_without_gpu_memory()
