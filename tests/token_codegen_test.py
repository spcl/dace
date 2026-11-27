# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import numpy as np

import dace
from dace.codegen import codegen
from dace.memlet import Memlet


def build_war_sdfg() -> dace.SDFG:
    sdfg = dace.SDFG("token_codegen_war")
    sdfg.add_array("A", [1], dace.int32)
    sdfg.add_array("B", [1], dace.int32)
    token = dace.data.Token(of="A", reason=dace.data.TokenReason.WAR)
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


if __name__ == "__main__":
    test_war_token_generates_no_code_and_preserves_ordering()
