# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A write-conflict resolution on the edge leaving a nested SDFG takes effect."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

import dace
from dace.codegen.exceptions import CodegenError
from dace.sdfg import dealias

ADD = "lambda a, b: a + b"


def accumulate_two(inner_wcr: str | None, through_map: bool, body_code: str | None = None) -> dace.SDFG:
    """``A[0]`` receives 2.0 from a nested SDFG, over an edge that sums, once or in each of three map iterations.
    With ``body_code``, a C++ tasklet in the body writes the target through a pointer."""
    body = dace.SDFG("body")
    body.add_array("o", [1], dace.float64)
    state = body.add_state()
    if body_code is None:
        tasklet = state.add_tasklet("two", {}, {"v"}, "v = 2.0")
    else:
        outputs = {"v": dace.pointer(dace.float64)}
        tasklet = state.add_tasklet("two", {}, outputs, body_code, language=dace.Language.CPP)
    state.add_edge(tasklet, "v", state.add_write("o"), None, dace.Memlet("o[0]", wcr=inner_wcr))

    sdfg = dace.SDFG(f"nested_output_wcr_{int(inner_wcr is not None)}_{int(through_map)}_{int(body_code is not None)}")
    sdfg.add_array("A", [1], dace.float64)
    state = sdfg.add_state()
    node = state.add_nested_sdfg(body, {}, {"o"})
    exits = []
    if through_map:
        entry, exit_node = state.add_map("thrice", {"i": "0:3"})
        state.add_nedge(entry, node, dace.Memlet())
        exits = [exit_node]
    state.add_memlet_path(node, *exits, state.add_write("A"), src_conn="o", memlet=dace.Memlet("A[0]", wcr=ADD))
    sdfg.validate()
    return sdfg


def run_on_ten(sdfg: dace.SDFG) -> float:
    value = np.array([10.0])
    sdfg(A=value)
    return value[0]


# Reproducer (never remove): a WCR only on a nested SDFG's output edge was dropped, the body overwrote the target
@pytest.mark.parametrize("implementation", ["legacy", "experimental_readable"])
@pytest.mark.parametrize("through_map, expected", [(False, 12.0), (True, 16.0)])
def test_a_resolution_on_the_output_edge_alone_accumulates(through_map, expected, implementation):
    with dace.config.set_temporary("compiler", "cpu", "implementation", value=implementation):
        assert run_on_ten(accumulate_two(None, through_map)) == expected


@pytest.mark.parametrize("through_map, expected", [(False, 12.0), (True, 16.0)])
def test_a_resolution_on_the_write_and_on_the_output_edge_accumulates(through_map, expected):
    assert run_on_ten(accumulate_two(ADD, through_map)) == expected


def test_a_cpp_tasklet_that_updates_the_target_itself_is_accepted():
    assert run_on_ten(accumulate_two(None, through_map=False, body_code="v[0] += 2.0;")) == 12.0


def with_custom_wcr(sdfg: dace.SDFG) -> dace.SDFG:
    """``sdfg`` with every resolution replaced by one that has no identity."""
    for edge, _ in sdfg.all_edges_recursive():
        if isinstance(edge.data, dace.Memlet) and edge.data.wcr is not None:
            edge.data.wcr = "lambda a, b: a + 2 * b"
    return sdfg


@pytest.mark.parametrize("through_map, expected", [(False, 14.0), (True, 22.0)])
def test_a_resolution_without_identity_folds_a_value_the_body_always_writes(through_map, expected):
    assert run_on_ten(with_custom_wcr(accumulate_two(None, through_map))) == expected


def test_a_resolution_without_identity_is_refused_where_the_body_may_write_nothing():
    sdfg = with_custom_wcr(nest_over(8, body_of("if v < 4:\n    o = v"), "custom_conditional"))
    with pytest.raises(CodegenError, match="Put the resolution on the memlet of the write inside"):
        sdfg.generate_code()


def nest_over(n: int, body: dace.SDFG, name: str, consume_pes: int = 0) -> dace.SDFG:
    """``R[0]`` sums what ``body`` writes to ``y`` from each ``x`` of ``0..n-1``, in a map or a consume scope."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("R", [1], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    if consume_pes:
        sdfg.add_stream("S", dace.float64, transient=True)
        state.add_mapped_tasklet("fill", {"k": f"0:{n}"}, {}, "o = k", {"o": dace.Memlet("S[0]")}, external_edges=True)
        stream = state.sink_nodes()[0]
        entry, exit_node = state.add_consume("consume", ("p", str(consume_pes)))
        state.add_edge(stream, None, entry, "IN_stream", dace.Memlet("S[0]"))
        node = state.add_nested_sdfg(body, {"x"}, {"y"})
        state.add_edge(entry, "OUT_stream", node, "x", dace.Memlet("S[0]"))
    else:
        sdfg.add_array("V", [n], dace.float64)
        entry, exit_node = state.add_map("each", {"i": f"0:{n}"})
        node = state.add_nested_sdfg(body, {"x"}, {"y"})
        state.add_memlet_path(state.add_read("V"), entry, node, dst_conn="x", memlet=dace.Memlet("V[i]"))
    state.add_memlet_path(node, exit_node, state.add_write("R"), src_conn="y", memlet=dace.Memlet("R[0]", wcr=ADD))
    # The body is built with connectors that hold the one element it is given
    dealias.convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()
    return sdfg


def body_of(code: str, staged: bool = False) -> dace.SDFG:
    """A body with ``code`` from ``v`` to ``o``. ``staged`` copies ``y`` in, adds into the copy and copies it out, the
    form that staging a target in a scalar leaves."""
    body = dace.SDFG("body")
    body.add_array("x", [1], dace.float64)
    body.add_array("y", [1], dace.float64)
    state = body.add_state(is_start_block=True)
    tasklet = state.add_tasklet("use", {"v"}, {"o"}, code)
    state.add_edge(state.add_read("x"), None, tasklet, "v", dace.Memlet("x[0]"))
    if not staged:
        state.add_edge(tasklet, "o", state.add_write("y"), None, dace.Memlet("y[0]", dynamic="if" in code))
        return body
    body.add_scalar("held", dace.float64, transient=True)
    held = state.add_access("held")
    state.add_edge(tasklet, "o", held, None, dace.Memlet("held[0]", wcr=ADD))
    copy_in = body.add_state_before(state, is_start_block=True)
    copy_in.add_nedge(copy_in.add_read("y"), copy_in.add_write("held"), dace.Memlet("y[0]"))
    copy_out = body.add_state_after(state)
    copy_out.add_nedge(copy_out.add_read("held"), copy_out.add_write("y"), dace.Memlet("held[0]"))
    return body


@pytest.mark.parametrize("implementation", ["legacy", "experimental_readable"])
@pytest.mark.parametrize("consume_pes", [0, 4])
@pytest.mark.parametrize("staged", [False, True])
def test_every_iteration_of_a_parallel_scope_is_added(staged, consume_pes, implementation):
    n = 1000
    sdfg = nest_over(n, body_of("o = v", staged), f"sum_{int(staged)}_{consume_pes}", consume_pes)
    result = np.zeros(1)
    arguments = {} if consume_pes else {"V": np.arange(n, dtype=np.float64)}
    with dace.config.set_temporary("compiler", "cpu", "implementation", value=implementation):
        sdfg(R=result, **arguments)
    assert result[0] == n * (n - 1) / 2


# Reproducer (never remove): the output WCR of a body that reduces into its array connector was refused, codegen
# stopped (tests/autodiff/torch_backward/test_pytorch.py::test_layernorm)
@pytest.mark.parametrize("implementation", ["legacy", "experimental_readable"])
def test_a_resolution_on_the_output_of_a_reducing_body_accumulates(implementation):
    body = dace.SDFG("body")
    body.add_array("x", [2, 3], dace.float64)
    body.add_array("o", [3], dace.float64)
    state = body.add_state()
    reduce = state.add_reduce(ADD, [0], identity=0)
    state.add_edge(state.add_read("x"), None, reduce, "_in", dace.Memlet("x[0:2, 0:3]"))
    state.add_edge(reduce, "_out", state.add_write("o"), None, dace.Memlet("o[0:3]"))

    sdfg = dace.SDFG("nested_output_wcr_reducing_body")
    sdfg.add_array("X", [2, 3], dace.float64)
    sdfg.add_array("B", [3], dace.float64)
    state = sdfg.add_state()
    node = state.add_nested_sdfg(body, {"x"}, {"o"})
    state.add_edge(state.add_read("X"), None, node, "x", dace.Memlet("X[0:2, 0:3]"))
    state.add_edge(node, "o", state.add_write("B"), None, dace.Memlet("B[0:3]", wcr=ADD))
    sdfg.validate()

    values = np.arange(6, dtype=np.float64).reshape(2, 3)
    result = np.full(3, 10.0)
    with dace.config.set_temporary("compiler", "cpu", "implementation", value=implementation):
        sdfg(X=values, B=result)
    assert np.array_equal(result, 10.0 + values.sum(axis=0))


def test_an_iteration_that_writes_nothing_adds_nothing():
    n = 100
    sdfg = nest_over(n, body_of("if v < 10:\n    o = v"), "sum_below_ten")
    result = np.full(1, 7.0)
    sdfg(V=np.arange(n, dtype=np.float64), R=result)
    assert result[0] == 7.0 + 45.0


def test_a_staged_target_that_no_other_write_meets_is_left_as_it_is():
    sdfg = dace.SDFG("staged_once")
    sdfg.add_array("V", [1], dace.float64)
    sdfg.add_array("R", [1], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    node = state.add_nested_sdfg(body_of("o = v", staged=True), {"x"}, {"y"})
    state.add_edge(state.add_read("V"), None, node, "x", dace.Memlet("V[0]"))
    state.add_edge(node, "y", state.add_write("R"), None, dace.Memlet("R[0]", wcr=ADD))
    assert "_wcr_priv" not in sdfg.generate_code()[0].clean_code
    result = np.full(1, 10.0)
    sdfg(V=np.full(1, 2.0), R=result)
    assert result[0] == 12.0


def test_the_adaptive_quadrature_sample_integrates():
    path = Path(__file__).parents[2] / "samples" / "simple" / "adaptive_quadrature.py"
    spec = importlib.util.spec_from_file_location("adaptive_quadrature", path)
    sample = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sample)
    result = np.zeros(1)
    sample.integrate.to_sdfg(simplify=True)(result=result, seed_depth=6, NUM_SEEDS=64)
    assert result[0] == pytest.approx(sample.exact(), rel=1e-12)


if __name__ == "__main__":
    for implementation in ("legacy", "experimental_readable"):
        test_a_resolution_on_the_output_edge_alone_accumulates(False, 12.0, implementation)
        test_a_resolution_on_the_output_edge_alone_accumulates(True, 16.0, implementation)
        test_a_resolution_on_the_output_of_a_reducing_body_accumulates(implementation)
        for consume_pes in (0, 4):
            test_every_iteration_of_a_parallel_scope_is_added(False, consume_pes, implementation)
            test_every_iteration_of_a_parallel_scope_is_added(True, consume_pes, implementation)
    test_a_resolution_on_the_write_and_on_the_output_edge_accumulates(False, 12.0)
    test_a_resolution_on_the_write_and_on_the_output_edge_accumulates(True, 16.0)
    test_a_cpp_tasklet_that_updates_the_target_itself_is_accepted()
    test_a_resolution_without_identity_folds_a_value_the_body_always_writes(True, 22.0)
    test_a_resolution_without_identity_is_refused_where_the_body_may_write_nothing()
    test_an_iteration_that_writes_nothing_adds_nothing()
    test_a_staged_target_that_no_other_write_meets_is_left_as_it_is()
    test_the_adaptive_quadrature_sample_integrates()
