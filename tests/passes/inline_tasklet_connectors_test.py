# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the InlineTaskletConnectors pass."""

import functools

import numpy as np

import dace
from dace.codegen import codegen
from dace.sdfg import nodes as dnodes
from dace.transformation.passes.inline_tasklet_connectors import InlineTaskletConnectors

N, M = dace.symbol("N"), dace.symbol("M")


def readable_cpu_generator(test):
    """Only the readable generator emits a tasklet whose connectors the pass inlined."""

    @functools.wraps(test)
    def run(*args, **kwargs):
        with dace.config.set_temporary("compiler", "cpu", "implementation", value="experimental_readable"):
            return test(*args, **kwargs)

    return run


def tasklets(sdfg):
    return [n for st in sdfg.states() for n in st.nodes() if isinstance(n, dnodes.Tasklet)]


@readable_cpu_generator
def test_elementwise_inlined_and_valid():

    @dace.program
    def ew_elementwise_inlined_and_valid(A: dace.float64[M, N], B: dace.float64[M, N], C: dace.float64[M, N]):
        C[:] = A + B

    sdfg = ew_elementwise_inlined_and_valid.to_sdfg(simplify=True)
    changed = InlineTaskletConnectors().apply_pass(sdfg, {})
    assert changed  # at least one tasklet rewritten
    tk = tasklets(sdfg)[0]
    body = tk.code.as_string
    # Connectors are gone from the body; arrays are referenced directly.
    assert "__in1" not in body and "__in2" not in body and "__out" not in body
    assert "A[" in body and "B[" in body and "C[" in body
    # Array names are excluded from the tasklet's free symbols.
    assert {"A", "B", "C"} <= set(tk.ignored_symbols)
    sdfg.validate()


@readable_cpu_generator
def test_stencil_offsets():

    @dace.program
    def stencil(A: dace.float64[N], B: dace.float64[N]):
        B[1 : N - 1] = A[0 : N - 2] + A[2:N]

    sdfg = stencil.to_sdfg(simplify=True)
    InlineTaskletConnectors().apply_pass(sdfg, {})
    body = tasklets(sdfg)[0].code.as_string
    # The two distinct reads of A keep their distinct per-element offsets.
    assert "A[__i0]" in body.replace(" ", "") or "A[(__i0)]" in body.replace(" ", "")
    assert "__i0+2" in body.replace(" ", "")
    sdfg.validate()


@readable_cpu_generator
def test_idempotent():

    @dace.program
    def ew_idempotent(A: dace.float64[N], B: dace.float64[N], C: dace.float64[N]):
        C[:] = A + B

    sdfg = ew_idempotent.to_sdfg(simplify=True)
    first = InlineTaskletConnectors().apply_pass(sdfg, {})
    assert first
    second = InlineTaskletConnectors().apply_pass(sdfg, {})
    assert second is None  # nothing left to inline


@readable_cpu_generator
def test_wcr_output_not_inlined():
    # A WCR output connector is not inlined
    @dace.program
    def red(A: dace.float64[N], s: dace.float64[1]):
        s[0] = np.sum(A)

    sdfg = red.to_sdfg(simplify=True)
    InlineTaskletConnectors().apply_pass(sdfg, {})
    sdfg.validate()
    # The reducing tasklet still names its output connector
    for st in sdfg.states():
        for n in st.nodes():
            if isinstance(n, dnodes.Tasklet):
                for e in st.out_edges(n):
                    if e.data.wcr is not None and e.src_conn:
                        assert e.src_conn in n.code.as_string


@readable_cpu_generator
# Reproducer: fix: keep shadowed connectors out of tasklet inlining (037f790973)
def test_shadowed_connector_not_inlined():

    # A connector named like a lambda parameter is not inlined
    @dace.program
    def lamb(A: dace.float64[N], B: dace.float64[N], C: dace.float64[N]):
        for i in dace.map[0:N]:
            with dace.tasklet:
                a >> A[i]
                b << B[i]
                c << C[i]
                f = lambda a, b: a + b
                a = f(b, c)

    sdfg = lamb.to_sdfg(simplify=True)
    InlineTaskletConnectors().apply_pass(sdfg, {})
    tk = tasklets(sdfg)[0]
    body = tk.code.as_string
    assert "A[" not in body and "B[" not in body
    assert "a" in body and "b" in body
    # The unshadowed connector is still inlined.
    assert "C[" in body and "c" not in body
    assert not ({"A", "B"} & set(tk.ignored_symbols))
    assert "C" in set(tk.ignored_symbols)
    sdfg.validate()


def read_after_write_sdfg(name: str, read_index: str, body: str = "o_x = x_in + 1.0\no_y = x_in * 2.0") -> dace.SDFG:
    """``o_x`` writes ``X[2 * i]``, then ``o_y`` reads ``X[<read_index>]`` through ``x_in``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("X", [2 * N], dace.float64)
    sdfg.add_array("Y", [N], dace.float64)
    state = sdfg.add_state()
    me, mx = state.add_map("m", dict(i="0:N"))
    tasklet = state.add_tasklet("rw", {"x_in": None}, {"o_x": None, "o_y": None}, body)
    state.add_memlet_path(state.add_read("X"), me, tasklet, dst_conn="x_in", memlet=dace.Memlet(f"X[{read_index}]"))
    state.add_memlet_path(tasklet, mx, state.add_write("X"), src_conn="o_x", memlet=dace.Memlet("X[2 * i]"))
    state.add_memlet_path(tasklet, mx, state.add_write("Y"), src_conn="o_y", memlet=dace.Memlet("Y[i]"))
    sdfg.validate()
    return sdfg


@readable_cpu_generator
def test_a_read_of_an_element_another_output_writes_keeps_its_copy():
    """Inlined, ``o_y`` would read the ``X[2i]`` that ``o_x`` just wrote."""
    sdfg = read_after_write_sdfg("inline_aliased_read", "2 * i")
    InlineTaskletConnectors().apply_pass(sdfg, {})
    assert "x_in" in tasklets(sdfg)[0].code.as_string

    n = 5
    X = np.random.default_rng(3).standard_normal(2 * n)
    x_inout = X.copy()
    Y = np.zeros(n)
    sdfg(X=x_inout, Y=Y, N=n)
    assert np.array_equal(x_inout[0::2], X[0::2] + 1.0)
    assert np.array_equal(Y, X[0::2] * 2.0)


@readable_cpu_generator
def test_a_read_disjoint_from_another_outputs_write_is_inlined():
    sdfg = read_after_write_sdfg("inline_disjoint_read", "2 * i + 1")
    InlineTaskletConnectors().apply_pass(sdfg, {})
    body = tasklets(sdfg)[0].code.as_string
    assert "x_in" not in body and "o_x" not in body

    n = 5
    X = np.random.default_rng(4).standard_normal(2 * n)
    x_inout = X.copy()
    Y = np.zeros(n)
    sdfg(X=x_inout, Y=Y, N=n)
    assert np.array_equal(x_inout[0::2], X[1::2] + 1.0)
    assert np.array_equal(Y, X[1::2] * 2.0)


@readable_cpu_generator
def test_a_read_that_precedes_the_aliased_write_is_inlined():
    sdfg = read_after_write_sdfg("inline_read_before_write", "2 * i", body="o_y = x_in * 2.0\no_x = x_in + 1.0")
    InlineTaskletConnectors().apply_pass(sdfg, {})
    body = tasklets(sdfg)[0].code.as_string
    assert "x_in" not in body and "o_x" not in body and "o_y" not in body

    n = 5
    X = np.random.default_rng(5).standard_normal(2 * n)
    x_inout = X.copy()
    Y = np.zeros(n)
    sdfg(X=x_inout, Y=Y, N=n)
    assert np.array_equal(x_inout[0::2], X[0::2] + 1.0)
    assert np.array_equal(Y, X[0::2] * 2.0)


@readable_cpu_generator
def test_a_read_after_the_aliased_write_inside_one_branch_keeps_its_copy():
    branch = "if x_in > -1e300:\n    o_x = x_in + 1.0\n    o_y = x_in * 2.0\nelse:\n    o_x = x_in\n    o_y = x_in"
    sdfg = read_after_write_sdfg("inline_branch_read_after_write", "2 * i", body=branch)
    InlineTaskletConnectors().apply_pass(sdfg, {})
    assert "x_in" in tasklets(sdfg)[0].code.as_string

    n = 5
    X = np.random.default_rng(6).standard_normal(2 * n)
    x_inout = X.copy()
    Y = np.zeros(n)
    sdfg(X=x_inout, Y=Y, N=n)
    assert np.array_equal(x_inout[0::2], X[0::2] + 1.0)
    assert np.array_equal(Y, X[0::2] * 2.0)


def keyword_named_input_sdfg():
    """A writer and a reader of a length-1 transient, with the input array named ``in``."""
    sdfg = dace.SDFG("keyword_named_input")
    state = sdfg.add_state()
    sdfg.add_array("in", [1], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_transient("A", [1], dace.float64)
    read, mid, write = state.add_access("in"), state.add_access("A"), state.add_access("out")
    writer = state.add_tasklet("comp1", {"x"}, {"a"}, "a = x + 1")
    reader = state.add_tasklet("comp2", {"a"}, {"y"}, "y = a * 2")
    state.add_edge(read, None, writer, "x", dace.Memlet("in[0]"))
    state.add_edge(writer, "a", mid, None, dace.Memlet("A[0]"))
    state.add_edge(mid, None, reader, "a", dace.Memlet("A[0]"))
    state.add_edge(reader, "y", write, None, dace.Memlet("out[0]"))
    sdfg.validate()
    return sdfg


@readable_cpu_generator
def test_a_container_named_like_a_python_keyword_is_not_inlined():
    """A connector reading the container ``in`` is not inlined; the transient beside it is."""
    sdfg = keyword_named_input_sdfg()
    InlineTaskletConnectors().apply_pass(sdfg, {})
    bodies = {tk.label: tk.code.as_string for tk in tasklets(sdfg)}
    assert "in[" not in bodies["comp1"], bodies["comp1"]
    assert "x" in bodies["comp1"], "the connector reading `in` must stay classic"
    assert "A" in bodies["comp1"], "the transient is still inlinable"
    sdfg.validate()


@readable_cpu_generator
def test_the_writer_and_the_reader_of_a_transient_agree():
    """A container is inlined in its reader only if its writer is inlined too, checked on the generated code."""

    sdfg = keyword_named_input_sdfg()
    code = [obj for obj in codegen.generate_code(sdfg) if obj.language == "cpp"][0].clean_code
    body = code.split("_internal(")[1].split("DACE_EXPORTED")[0]
    assert "A" in body, body
    declares = [line for line in body.splitlines() if "A" in line and ("double A" in line or "A[" in line)]
    assert declares, f"the transient A is used but never declared:\n{body}"


@readable_cpu_generator
def test_the_keyword_named_program_still_computes():
    sdfg = keyword_named_input_sdfg()
    out = np.array([0.0])
    sdfg(**{"in": np.array([3.0]), "out": out})
    assert out[0] == 8.0, out


@readable_cpu_generator
def test_a_read_after_a_dynamic_write_of_its_element_keeps_its_copy():
    """A dynamic output stores where it is assigned, before ``o_y`` reads ``x_in``."""
    sdfg = read_after_write_sdfg("inline_read_after_dynamic_write", "2 * i")
    state = sdfg.start_state
    rw = tasklets(sdfg)[0]
    for edge in state.memlet_path(next(e for e in state.out_edges(rw) if e.src_conn == "o_x")):
        edge.data.dynamic = True
    InlineTaskletConnectors().apply_pass(sdfg, {})
    assert "x_in" in rw.code.as_string

    values = np.arange(10, dtype=np.float64)
    x_inout, y = values.copy(), np.zeros(5)
    sdfg(X=x_inout, Y=y, N=5)
    assert np.array_equal(x_inout[0::2], values[0::2] + 1.0) and np.array_equal(y, values[0::2] * 2.0), (x_inout, y)


if __name__ == "__main__":
    test_elementwise_inlined_and_valid()
    test_stencil_offsets()
    test_idempotent()
    test_wcr_output_not_inlined()
    test_shadowed_connector_not_inlined()
    test_a_container_named_like_a_python_keyword_is_not_inlined()
    test_the_writer_and_the_reader_of_a_transient_agree()
    test_the_keyword_named_program_still_computes()
    test_a_read_of_an_element_another_output_writes_keeps_its_copy()
    test_a_read_disjoint_from_another_outputs_write_is_inlined()
    test_a_read_that_precedes_the_aliased_write_is_inlined()
    test_a_read_after_the_aliased_write_inside_one_branch_keeps_its_copy()
    test_a_read_after_a_dynamic_write_of_its_element_keeps_its_copy()
    print("ok")
