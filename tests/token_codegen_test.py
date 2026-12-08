# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import copy

import numpy as np
import pytest

import dace
from dace.codegen import codegen
from dace.libraries.standard.nodes.copy.node import CopyLibraryNode
from dace.memlet import Memlet
from dace.transformation.passes.insert_explicit_copies import InsertExplicitCopies


def build_war_sdfg() -> dace.SDFG:
    sdfg = dace.SDFG("token_codegen_war")
    sdfg.add_array("A", [1], dace.int32)
    sdfg.add_array("B", [1], dace.int32)
    token = dace.data.Token()
    sdfg.add_datadesc("ordering_token", token)
    state = sdfg.add_state("war")

    reader = state.add_tasklet(
        "reader",
        {"value_in": dace.int32},
        {"value_out": dace.int32, "token_from_reader": dace.int32},
        "value_out = value_in",
    )
    writer = state.add_tasklet("writer", {"token_to_writer": dace.int32}, {"new_value": dace.int32}, "new_value = 42")
    a_read = state.add_read("A")
    a_write = state.add_write("A")
    b_write = state.add_write("B")
    token_access = state.add_access("ordering_token")

    state.add_edge(a_read, None, reader, "value_in", Memlet("A[0]"))
    state.add_edge(reader, "value_out", b_write, None, Memlet("B[0]"))
    state.add_edge(reader, "token_from_reader", token_access, None, Memlet("ordering_token[0]"))
    state.add_edge(token_access, None, writer, "token_to_writer", Memlet("ordering_token[0]"))
    state.add_edge(writer, "new_value", a_write, None, Memlet("A[0]"))
    return sdfg


def test_war_token_generates_no_code_and_preserves_ordering() -> None:
    sdfg = build_war_sdfg()
    sdfg.validate()
    assert "ordering_token" not in sdfg.arglist()
    assert "ordering_token" not in sdfg.signature()

    generated_source = "\n".join(code_object.code for code_object in codegen.generate_code(sdfg))
    for identifier in ("ordering_token", "token_from_reader", "token_to_writer"):
        assert identifier not in generated_source

    a = np.array([7], dtype=np.int32)
    b = np.array([0], dtype=np.int32)
    sdfg.compile()(A=a, B=b)
    assert b[0] == 7
    assert a[0] == 42


def token_in_a_map(storage: dace.StorageType, schedule: dace.ScheduleType) -> dace.SDFG:
    """``B[i] = A[i]`` then ``A[i] = 42`` in one map, the write ordered after the read by a token; data in
    ``storage``, the map scheduled ``schedule``."""
    sdfg = dace.SDFG(f"token_in_a_map_{schedule.name.lower()}")
    sdfg.add_array("A", [8], dace.int32, storage=storage)
    sdfg.add_array("B", [8], dace.int32, storage=storage)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", {"i": "0:8"}, schedule=schedule)
    reader = state.add_tasklet("reader", {"x"}, {"y"}, "y = x")
    writer = state.add_tasklet("writer", {}, {"z"}, "z = 42")
    state.add_memlet_path(state.add_read("A"), entry, reader, dst_conn="x", memlet=Memlet("A[i]"))
    state.add_memlet_path(reader, exit_node, state.add_write("B"), src_conn="y", memlet=Memlet("B[i]"))
    state.add_nedge(entry, writer, Memlet())
    state.add_memlet_path(writer, exit_node, state.add_write("A"), src_conn="z", memlet=Memlet("A[i]"))
    state.add_dependency(reader, writer)
    sdfg.validate()
    return sdfg


def copies_touching_tokens(sdfg: dace.SDFG) -> list:
    return [
        e
        for st in sdfg.states()
        for n in st.nodes()
        if isinstance(n, CopyLibraryNode)
        for e in st.all_edges(n)
        if isinstance(sdfg.arrays.get(e.data.data), dace.data.NonMaterial)
    ]


# Reproducer (never remove): copy insertion and the copy dispatcher skipped only empty memlets, so an edge to or from
# a token (non-material data) inside a map could get a copy node or copy code (review of #2812)
def test_a_token_in_a_map_gets_no_copy_and_no_code():
    sdfg = token_in_a_map(dace.StorageType.Default, dace.ScheduleType.Default)
    InsertExplicitCopies().apply_pass(sdfg, {})
    assert copies_touching_tokens(sdfg) == []
    sdfg.validate()
    tokens = [name for name, desc in sdfg.arrays.items() if isinstance(desc, dace.data.NonMaterial)]
    source = "\n".join(code_object.code for code_object in codegen.generate_code(sdfg))
    assert tokens and not any(name in source for name in tokens)

    a = np.arange(8, dtype=np.int32)
    b = np.zeros(8, dtype=np.int32)
    sdfg(A=a, B=b)
    assert np.array_equal(b, np.arange(8)) and np.all(a == 42)


@pytest.mark.gpu
def test_a_token_in_a_gpu_kernel_gets_no_copy_and_no_code():
    import cupy

    sdfg = token_in_a_map(dace.StorageType.GPU_Global, dace.ScheduleType.GPU_Device)
    InsertExplicitCopies().apply_pass(sdfg, {})
    assert copies_touching_tokens(sdfg) == []
    tokens = [name for name, desc in sdfg.arrays.items() if isinstance(desc, dace.data.NonMaterial)]
    # A copy: CUDA stream assignment is not idempotent, a second code generation of one SDFG fails (also untokened)
    source = "\n".join(code_object.code for code_object in codegen.generate_code(copy.deepcopy(sdfg)))
    assert tokens and not any(name in source for name in tokens)

    a = cupy.arange(8, dtype=cupy.int32)
    b = cupy.zeros(8, dtype=cupy.int32)
    sdfg(A=a, B=b)
    assert cupy.array_equal(b, cupy.arange(8)) and bool(cupy.all(a == 42))


if __name__ == "__main__":
    test_war_token_generates_no_code_and_preserves_ordering()
    test_a_token_in_a_map_gets_no_copy_and_no_code()
    test_a_token_in_a_gpu_kernel_gets_no_copy_and_no_code()
