# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``FloatToDiscreteFlow`` names each reassociated float result (a summing Reduce or Scan, a WCR sum out of a map)
that reaches an integer or boolean container, a symbol, or a branch or loop condition."""

import dace
from dace.codegen import cpf_summary
from dace.libraries.standard.nodes.reduce import Reduce
from dace.transformation.passes.analysis.float_to_discrete import FloatToDiscreteFlow

N = dace.symbol("N")


def reduce_into(sdfg: dace.SDFG, wcr: str) -> dace.SDFGState:
    """``s = reduce(wcr, a)`` in a new start state."""
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state("reduce", is_start_block=True)
    node = Reduce("total", wcr=wcr, identity=0)
    state.add_node(node)
    state.add_edge(state.add_read("a"), None, node, None, dace.Memlet("a[0:N]"))
    state.add_edge(node, None, state.add_write("s"), None, dace.Memlet("s[0]"))
    return state


def copy_through_tasklet(sdfg: dace.SDFG, after: dace.SDFGState, code: str, out: str) -> None:
    """A state after ``after`` that computes ``out[0]`` from ``s`` with ``code`` (inputs ``x``, output ``y``)."""
    state = sdfg.add_state_after(after)
    tasklet = state.add_tasklet("use", {"x"}, {"y"}, code)
    state.add_edge(state.add_read("s"), None, tasklet, "x", dace.Memlet("s[0]"))
    state.add_edge(tasklet, "y", state.add_write(out), None, dace.Memlet(f"{out}[0]"))


def test_a_sum_compared_into_a_boolean_is_reported():
    sdfg = dace.SDFG("float_to_bool")
    reduced = reduce_into(sdfg, "lambda x, y: x + y")
    sdfg.add_array("positive", [1], dace.bool_)
    copy_through_tasklet(sdfg, reduced, "y = x > 0", "positive")

    (flow,) = FloatToDiscreteFlow().apply_pass(sdfg, {})
    assert flow.source == "s" and flow.sinks == ["positive (bool)"]


def test_a_sum_deciding_a_branch_is_reported():
    sdfg = dace.SDFG("float_branch")
    reduced = reduce_into(sdfg, "lambda x, y: x + y")
    sdfg.add_array("out", [1], dace.float64)
    taken = sdfg.add_state("taken")
    sdfg.add_edge(reduced, taken, dace.InterstateEdge("s > 0"))
    sdfg.add_edge(reduced, sdfg.add_state("skipped"), dace.InterstateEdge("s <= 0"))

    (flow,) = FloatToDiscreteFlow().apply_pass(sdfg, {})
    assert flow.source == "s" and flow.sinks == ["the branch reduce -> taken", "the branch reduce -> skipped"]


def test_a_sum_cast_through_a_map_wcr_into_an_integer_is_reported():
    sdfg = dace.SDFG("float_wcr_to_int")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    sdfg.add_array("n", [1], dace.int64)
    state = sdfg.add_state("sum", is_start_block=True)
    state.add_mapped_tasklet(
        "acc",
        {"i": "0:N"},
        {"x": dace.Memlet("a[i]")},
        "y = x",
        {"y": dace.Memlet("s[0]", wcr="lambda p, q: p + q")},
        external_edges=True,
    )
    copy_through_tasklet(sdfg, state, "y = int(x)", "n")

    (flow,) = FloatToDiscreteFlow().apply_pass(sdfg, {})
    assert flow.source == "s" and flow.sinks == ["n (int64)"]


def test_an_exact_or_float_only_reduction_is_not_reported():
    """A max reassociates exactly, and a sum that only flows into floats differs in rounding only."""
    sdfg = dace.SDFG("float_exact")
    reduced = reduce_into(sdfg, "lambda x, y: max(x, y)")
    sdfg.add_array("n", [1], dace.int64)
    copy_through_tasklet(sdfg, reduced, "y = int(x)", "n")
    assert FloatToDiscreteFlow().apply_pass(sdfg, {}) == []

    sdfg = dace.SDFG("float_only")
    reduced = reduce_into(sdfg, "lambda x, y: x + y")
    sdfg.add_array("mean", [1], dace.float64)
    copy_through_tasklet(sdfg, reduced, "y = x / N", "mean")
    assert FloatToDiscreteFlow().apply_pass(sdfg, {}) == []


def test_the_cpf_header_names_each_flow():
    code = "// Rendered by DaCe\nint main() {}\n"
    header = cpf_summary.with_summary(code, ("// Rendered by DaCe",), ["s -> positive (bool)"])
    assert "caller asserts the outcome does not depend on the summation order): s -> positive (bool)" in header
    assert "summation order" not in cpf_summary.with_summary(code, ("// Rendered by DaCe",))


if __name__ == "__main__":
    test_a_sum_compared_into_a_boolean_is_reported()
    test_a_sum_deciding_a_branch_is_reported()
    test_a_sum_cast_through_a_map_wcr_into_an_integer_is_reported()
    test_an_exact_or_float_only_reduction_is_not_reported()
    test_the_cpf_header_names_each_flow()
