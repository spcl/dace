# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the InlineTaskletConnectors pass."""

import copy
import functools

import numpy as np
import pytest

import dace
import dace.sdfg.infer_types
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
    """The transient is declared although its writer keeps the copy of another connector."""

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


def argument_with_a_cpp_reader(transient: bool) -> tuple[dace.SDFG, dnodes.Tasklet]:
    """``B = 2 * A`` in Python next to ``C = A`` in C++, and that Python tasklet."""
    sdfg = dace.SDFG(f"cpp_reader_{transient}")
    for name in "ABCD":
        sdfg.add_array(name, [8], dace.complex128, transient=transient and name == "A")
    first = sdfg.add_state()
    first.add_mapped_tasklet(
        "fill", {"i": "0:8"}, {"d": dace.Memlet("D[i]")}, "a = d", {"a": dace.Memlet("A[i]")}, external_edges=True
    )
    state = sdfg.add_state_after(first)
    double, _, _ = state.add_mapped_tasklet(
        "double", {"i": "0:8"}, {"a": dace.Memlet("A[i]")}, "b = 2 * a", {"b": dace.Memlet("B[i]")}, external_edges=True
    )
    state.add_mapped_tasklet(
        "copy",
        {"i": "0:8"},
        {"a": dace.Memlet("A[i]")},
        "c = a;",
        {"c": dace.Memlet("C[i]")},
        language=dace.Language.CPP,
        external_edges=True,
    )
    return sdfg, double


@readable_cpu_generator
def test_a_cpp_reader_keeps_no_copy_of_an_argument_in_other_tasklets():
    sdfg, double = argument_with_a_cpp_reader(transient=False)
    InlineTaskletConnectors().apply_pass(sdfg, {})
    assert "A[i]" in double.code.as_string, double.code.as_string


@readable_cpu_generator
def test_a_cpp_reader_keeps_no_copy_of_a_transient_in_other_tasklets():
    sdfg, double = argument_with_a_cpp_reader(transient=True)
    InlineTaskletConnectors().apply_pass(sdfg, {})
    assert "A[i]" in double.code.as_string, double.code.as_string


@pytest.mark.parametrize("python_writes", [False, True])
def test_a_scalar_between_a_cpp_and_a_python_tasklet_is_declared_before_both(python_writes):
    """The first tasklet declares the scalar whether it accesses it directly or through a copy."""
    sdfg = dace.SDFG(f"scalar_between_languages_{python_writes}")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("B", [8], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", {"i": "0:8"})
    s = state.add_access("s")
    languages = [dace.Language.Python, dace.Language.CPP]
    if not python_writes:
        languages.reverse()
    first = state.add_tasklet("first", {"a"}, {"o"}, "o = a + 1;", language=languages[0])
    second = state.add_tasklet("second", {"p"}, {"b"}, "b = p * 2;", language=languages[1])
    state.add_memlet_path(state.add_read("A"), entry, first, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_edge(first, "o", s, None, dace.Memlet("s[0]"))
    state.add_edge(s, None, second, "p", dace.Memlet("s[0]"))
    state.add_memlet_path(second, exit_node, state.add_write("B"), src_conn="b", memlet=dace.Memlet("B[i]"))
    a, b = np.arange(8.0), np.zeros(8)
    with dace.config.set_temporary("compiler", "cpu", "implementation", value="experimental_readable"):
        sdfg(A=a, B=b)
    assert np.array_equal(b, 2 * (a + 1))


@readable_cpu_generator
def test_an_argument_inlined_next_to_a_cpp_reader_computes():
    for transient in (False, True):
        sdfg, _ = argument_with_a_cpp_reader(transient)
        values = np.arange(8) + 1j
        a, b, c = np.zeros(8, complex), np.zeros(8, complex), np.zeros(8, complex)
        sdfg(D=values.copy(), B=b, C=c, **({} if transient else {"A": a}))
        assert np.array_equal(b, 2 * values) and np.array_equal(c, values), (transient, b, c)


@readable_cpu_generator
def test_a_value_read_before_a_cpp_tasklet_overwrites_its_element_stays_the_old_one():
    sdfg = dace.SDFG("old_value_next_to_cpp_writer")
    sdfg.add_array("A", [8], dace.complex128)
    sdfg.add_array("B", [8], dace.complex128)
    sdfg.add_transient("old", [1], dace.complex128)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("overwrite", {"i": "0:8"})
    keep = state.add_tasklet("keep", {"a"}, {"o"}, "o = a")
    overwrite = state.add_tasklet("overwrite", {"o"}, {"a"}, "a = 10.0 * o;", language=dace.Language.CPP)
    use = state.add_tasklet("use", {"o"}, {"b"}, "b = o")
    old = state.add_access("old")
    state.add_memlet_path(state.add_read("A"), entry, keep, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_edge(keep, "o", old, None, dace.Memlet("old[0]"))
    state.add_edge(old, None, overwrite, "o", dace.Memlet("old[0]"))
    state.add_edge(old, None, use, "o", dace.Memlet("old[0]"))
    state.add_nedge(overwrite, use, dace.Memlet())
    state.add_memlet_path(overwrite, exit_node, state.add_write("A"), src_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(use, exit_node, state.add_write("B"), src_conn="b", memlet=dace.Memlet("B[i]"))
    planned = copy.deepcopy(sdfg)
    InlineTaskletConnectors().apply_pass(planned, {})
    assert "A[i]" in next(t for t in tasklets(planned) if t.label == "keep").code.as_string
    values = np.arange(8) + 1j
    a, b = values.copy(), np.zeros(8, complex)
    sdfg(A=a, B=b)
    assert np.array_equal(b, values) and np.array_equal(a, 10 * values), (a, b)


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


def stored_then_read_sdfg(name: str, language: dace.Language, through_view: bool) -> dace.SDFG:
    """The tasklet stores ``X[0] + 1`` to ``X[0]`` and then computes ``Y[0]`` from the old ``X[0]``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("X", [8], dace.float64)
    sdfg.add_array("Y", [8], dace.float64)
    state = sdfg.add_state()
    code = "o = x + 1\ny = x * 2" if language == dace.Language.Python else "o = x + 1; y = x * 2;"
    tasklet = state.add_tasklet("body", {"x": None}, {"o": None, "y": None}, code, language=language)
    state.add_edge(state.add_read("X"), None, tasklet, "x", dace.Memlet("X[0]"))
    state.add_edge(tasklet, "y", state.add_write("Y"), None, dace.Memlet("Y[0]"))
    if through_view:
        sdfg.add_view("V", [8], dace.float64)
        view = state.add_access("V")
        state.add_edge(tasklet, "o", view, None, dace.Memlet("V[0]"))
        state.add_edge(view, "views", state.add_write("X"), None, dace.Memlet("X[0:8]"))
    else:
        state.add_edge(tasklet, "o", state.add_write("X"), None, dace.Memlet("X[0]"))
    return sdfg


# Reproducer (never remove): Y was computed from the X just stored, through a view or in C++ (4386076e5f)
@pytest.mark.parametrize("language", [dace.Language.Python, dace.Language.CPP], ids=str)
@pytest.mark.parametrize("through_view", [False, True])
def test_a_read_after_a_store_to_the_same_memory_sees_the_old_value(language, through_view):
    name = f"stored_then_read_{str(language).rsplit('.', 1)[-1]}_{through_view}"
    x, y = np.full(8, 3.0), np.zeros(8)
    stored_then_read_sdfg(name, language, through_view)(X=x, Y=y)
    assert (x[0], y[0]) == (4.0, 6.0)


@readable_cpu_generator
def test_a_direct_access_has_the_index_that_code_generation_lowered():
    """Powers and divisions of a memlet become integer operations before the body names the element."""
    sdfg = dace.SDFG("direct_access_lowered_index")
    sdfg.add_array("A", [16], dace.float64)
    sdfg.add_array("B", [4], dace.float64)
    sdfg.add_state().add_mapped_tasklet(
        "read",
        {"k": "0:4"},
        {"a": dace.Memlet("A[2**k + k // 2]")},
        "b = a",
        {"b": dace.Memlet("B[k]")},
        external_edges=True,
    )
    code = next(o for o in codegen.generate_code(copy.deepcopy(sdfg)) if o.language == "cpp").clean_code
    line = next(line for line in code.splitlines() if "B[" in line and "=" in line)
    assert "ipow(" in line and "py_floor" not in line, line
    a, b, k = np.arange(16.0), np.zeros(4), np.arange(4)
    sdfg(A=a, B=b)
    assert np.array_equal(b, a[2**k + k // 2])


def test_a_conditional_store_through_a_dynamic_memlet_is_direct():
    """The store stays where the body makes it: an element the condition skips keeps its value."""
    sdfg = dace.SDFG("direct_dynamic_store")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("B", [8], dace.float64)
    tasklet, _, _ = sdfg.add_state().add_mapped_tasklet(
        "store",
        {"i": "0:8"},
        {"a": dace.Memlet("A[i]")},
        "if a > 3:\n    b = a",
        {"b": dace.Memlet("B[i]", dynamic=True)},
        external_edges=True,
    )
    dace.sdfg.infer_types.infer_connector_types(sdfg)
    direct = copy.deepcopy(sdfg)
    InlineTaskletConnectors().apply_pass(direct, {})
    body = next(t for t in tasklets(direct) if t.label == tasklet.label).code.as_string
    assert "B[i] = A[i]" in body, body
    a, b = np.arange(8.0), np.full(8, -1.0)
    with dace.config.set_temporary("compiler", "cpu", "implementation", value="experimental_readable"):
        sdfg(A=a, B=b)
    assert np.array_equal(b, np.where(a > 3, a, -1.0))


@pytest.mark.parametrize("second", ["A", "B"])
def test_an_element_read_through_a_reference_is_direct(second):
    """The reference points to ``A`` or to ``B``, which only the generated code knows."""
    sdfg = dace.SDFG(f"direct_reference_{second}")
    for name in ("A", "B", "C"):
        sdfg.add_array(name, [8], dace.float64)
    sdfg.add_reference("ref", [8], dace.float64)
    bind = sdfg.add_state()
    bind.add_edge(bind.add_read(second), None, bind.add_write("ref"), "set", dace.Memlet(f"{second}[0:8]"))
    use = sdfg.add_state_after(bind)
    tasklet, _, _ = use.add_mapped_tasklet(
        "use",
        {"i": "0:8"},
        {"r": dace.Memlet("ref[i]")},
        "c = r + 1",
        {"c": dace.Memlet("C[i]")},
        external_edges=True,
    )
    direct = copy.deepcopy(sdfg)
    InlineTaskletConnectors().apply_pass(direct, {})
    body = next(t for t in tasklets(direct) if t.label == tasklet.label).code.as_string
    assert "ref[i]" in body, body
    a, b, c = np.arange(8.0), np.arange(8.0) * 10, np.zeros(8)
    with dace.config.set_temporary("compiler", "cpu", "implementation", value="experimental_readable"):
        sdfg(A=a, B=b, C=c)
    assert np.array_equal(c, (a if second == "A" else b) + 1)


@pytest.mark.parametrize("may_alias", [False, True])
def test_a_read_after_a_store_to_an_array_that_may_alias_keeps_its_copy(may_alias):
    sdfg = dace.SDFG("stored_then_read_alias")
    for name in ("X", "O"):
        sdfg.add_array(name, [8], dace.float64, may_alias=may_alias)
    sdfg.add_array("Y", [8], dace.float64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("body", {"x"}, {"o", "y"}, "o = x + 1\ny = x * 2")
    state.add_edge(state.add_read("X"), None, tasklet, "x", dace.Memlet("X[0]"))
    state.add_edge(tasklet, "o", state.add_write("O"), None, dace.Memlet("O[0]"))
    state.add_edge(tasklet, "y", state.add_write("Y"), None, dace.Memlet("Y[0]"))
    sdfg.validate()
    InlineTaskletConnectors().apply_pass(sdfg, {})
    assert ("X[0]" in tasklet.code.as_string) == (not may_alias), tasklet.code.as_string


# Reproducer (never remove): a tasklet local named like the container it reads did not compile (4386076e5f)
def test_a_local_named_like_the_container_keeps_the_copy():
    sdfg = dace.SDFG("local_named_like_container")
    sdfg.add_array("X", [8], dace.float64)
    sdfg.add_array("Y", [8], dace.float64)
    sdfg.add_state().add_mapped_tasklet(
        "body",
        dict(i="0:8"),
        dict(x=dace.Memlet("X[i]")),
        "X = 2 * x\ny = X + x",
        dict(y=dace.Memlet("Y[i]")),
        external_edges=True,
    )
    x, y = np.arange(8.0), np.zeros(8)
    sdfg(X=x, Y=y)
    assert np.array_equal(x, np.arange(8.0)) and np.array_equal(y, 3 * np.arange(8.0))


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
    test_a_cpp_reader_keeps_no_copy_of_an_argument_in_other_tasklets()
    test_a_cpp_reader_keeps_no_copy_of_a_transient_in_other_tasklets()
    test_a_scalar_between_a_cpp_and_a_python_tasklet_is_declared_before_both(False)
    test_a_scalar_between_a_cpp_and_a_python_tasklet_is_declared_before_both(True)
    test_an_argument_inlined_next_to_a_cpp_reader_computes()
    test_a_value_read_before_a_cpp_tasklet_overwrites_its_element_stays_the_old_one()
    test_a_read_after_a_dynamic_write_of_its_element_keeps_its_copy()
    for through_view in (False, True):
        test_a_read_after_a_store_to_the_same_memory_sees_the_old_value(dace.Language.Python, through_view)
        test_a_read_after_a_store_to_the_same_memory_sees_the_old_value(dace.Language.CPP, through_view)
    test_a_direct_access_has_the_index_that_code_generation_lowered()
    test_a_conditional_store_through_a_dynamic_memlet_is_direct()
    test_an_element_read_through_a_reference_is_direct("A")
    test_an_element_read_through_a_reference_is_direct("B")
    test_a_read_after_a_store_to_an_array_that_may_alias_keeps_its_copy(False)
    test_a_read_after_a_store_to_an_array_that_may_alias_keeps_its_copy(True)
    test_a_local_named_like_the_container_keeps_the_copy()
    print("ok")
