# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``FloatToDiscreteFlow`` names each reassociated float result (a summing Reduce or Scan, a WCR sum out of a map)
that reaches an integer or boolean container, a symbol, or a branch or loop condition; ``optimizer.canonicalization.
fp_stable`` rules what happens then -- a warning by default (the lift stays permitted), a refusal when false."""

import warnings

import pytest

import dace
from dace.codegen import cpf_summary
from dace.config import set_temporary
from dace.libraries.standard.nodes.reduce import Reduce
from dace.transformation.passes.analysis.float_to_discrete import FloatToDiscreteFlow
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N", dtype=dace.int64)


def reduce_into(sdfg: dace.SDFG, wcr: str) -> dace.SDFGState:
    """``s = reduce(wcr, a)`` in a new start state."""
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state("reduce", is_start_block=True)
    node = Reduce("total", wcr=wcr, identity=0)
    state.add_node(node)
    state.add_edge(state.add_read("a"), None, node, "_in", dace.Memlet("a[0:N]"))
    state.add_edge(node, "_out", state.add_write("s"), None, dace.Memlet("s[0]"))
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

    with pytest.warns(UserWarning, match="summation order"):
        (flow,) = FloatToDiscreteFlow().apply_pass(sdfg, {})
    assert flow.source == "s" and flow.sinks == ["positive (bool)"]


def test_a_sum_deciding_a_branch_is_reported():
    sdfg = dace.SDFG("float_branch")
    reduced = reduce_into(sdfg, "lambda x, y: x + y")
    sdfg.add_array("out", [1], dace.float64)
    taken = sdfg.add_state("taken")
    sdfg.add_edge(reduced, taken, dace.InterstateEdge("s > 0"))
    sdfg.add_edge(reduced, sdfg.add_state("skipped"), dace.InterstateEdge("s <= 0"))

    with pytest.warns(UserWarning, match="summation order"):
        (flow,) = FloatToDiscreteFlow().apply_pass(sdfg, {})
    assert flow.source == "s" and flow.sinks == ["the branch reduce -> taken", "the branch reduce -> skipped"]


def test_a_sum_cast_through_a_map_wcr_into_an_integer_is_reported():
    sdfg = dace.SDFG("float_wcr_to_int")
    sdfg.add_symbol("N", dace.int64)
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

    with pytest.warns(UserWarning, match="summation order"):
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


def flipped_outcome() -> dace.SDFG:
    """The B10e reproducer: a summed float reaching an int64 container through a cast tasklet."""
    sdfg = dace.SDFG("fp_flip")
    sdfg.add_array("n", [1], dace.int64)
    reduced = reduce_into(sdfg, "lambda x, y: x + y")
    copy_through_tasklet(sdfg, reduced, "y = int(x)", "n")
    return sdfg


def struct_flipped_outcome() -> dace.SDFG:
    """The B10e struct reproducer: a summed float reaching a struct container through a copy edge."""
    record = dace.struct("myrec", f=dace.float64, i=dace.int32)
    sdfg = dace.SDFG("struct_sink")
    sdfg.add_array("rec", [1], record)
    reduced = reduce_into(sdfg, "lambda x, y: x + y")
    state = sdfg.add_state_after(reduced)
    state.add_edge(state.add_read("s"), None, state.add_write("rec"), None, dace.Memlet("rec[0]"))
    return sdfg


def test_pinned_true_warns_continues_and_the_lift_happens():
    """fp_stable pinned true: canonicalization warns, continues, and the graph really changed (B10e)."""
    sdfg = flipped_outcome()
    before = len(list(sdfg.states()))
    with set_temporary("optimizer", "canonicalization", "fp_stable", value=True):
        with pytest.warns(UserWarning, match="summation order"):
            canonicalize(sdfg, validate=True)
    assert len(list(sdfg.states())) < before
    assert sum(isinstance(node, Reduce) for state in sdfg.states() for node in state.nodes()) == 1


def test_the_ambient_default_warns():
    """Unpinned, the schema default is true, so the very first canonicalize of a flow warns (B10e)."""
    sdfg = flipped_outcome()
    with pytest.warns(UserWarning, match="summation order"):
        canonicalize(sdfg)


def test_pinned_false_refuses_to_continue():
    """fp_stable false: canonicalization raises a clear error at the boundary, refusing to continue (B10e)."""
    sdfg = flipped_outcome()
    with set_temporary("optimizer", "canonicalization", "fp_stable", value=False):
        with pytest.raises(RuntimeError, match="refusing to continue"):
            canonicalize(sdfg)


def test_the_analysis_pass_warns_when_pinned_true():
    """The analysis channel CPF renders through warns on its own, pinned true, no canonicalization needed."""
    sdfg = flipped_outcome()
    with set_temporary("optimizer", "canonicalization", "fp_stable", value=True):
        with pytest.warns(UserWarning, match="summation order"):
            FloatToDiscreteFlow().apply_pass(sdfg, {})


def test_safe_flows_stay_silent_under_true_and_false():
    """A float-only or exact-reduction program neither warns nor raises, under both fp_stable settings."""
    for name, wcr, code, out, out_type in (
        ("float_only", "lambda x, y: x + y", "y = x / N", "mean", dace.float64),
        ("float_exact", "lambda x, y: max(x, y)", "y = int(x)", "n", dace.int64),
    ):
        sdfg = dace.SDFG(name)
        sdfg.add_array(out, [1], out_type)
        reduced = reduce_into(sdfg, wcr)
        copy_through_tasklet(sdfg, reduced, code, out)
        for pinned in (True, False):
            with set_temporary("optimizer", "canonicalization", "fp_stable", value=pinned):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    canonicalize(sdfg)
                assert not [w for w in caught if "summation order" in str(w.message)]


def test_a_struct_sink_does_not_crash_the_boundary():
    """A struct dtype is numpy-incompatible: the default warns instead of crashing, false raises (B10e)."""
    sdfg = struct_flipped_outcome()
    with pytest.warns(UserWarning, match="summation order"):
        canonicalize(sdfg, validate=True)
    with set_temporary("optimizer", "canonicalization", "fp_stable", value=False):
        with pytest.raises(RuntimeError, match="refusing to continue"):
            canonicalize(sdfg)


def test_an_access_copy_reports_flow_but_an_empty_ordering_edge_does_not():
    """AccessNode->AccessNode with data carries the reassociation; an empty memlet is ordering only."""
    for empty in (True, False):
        sdfg = dace.SDFG("empty_ordering" if empty else "access_copy")
        sdfg.add_symbol("N", dace.int64)
        reduced = reduce_into(sdfg, "lambda x, y: x + y")
        sdfg.add_array("n", [1], dace.int64)
        state = sdfg.add_state_after(reduced)
        reader, writer = state.add_read("s"), state.add_write("n")
        state.add_edge(reader, None, writer, None, dace.Memlet() if empty else dace.Memlet("n[0]"))
        sdfg.validate()
        if empty:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                assert FloatToDiscreteFlow().apply_pass(sdfg, {}) == []
            assert not [w for w in caught if "summation order" in str(w.message)]
        else:
            with pytest.warns(UserWarning, match="summation order"):
                (flow,) = FloatToDiscreteFlow().apply_pass(sdfg, {})
            assert flow.source == "s" and flow.sinks == ["n (int64)"]


if __name__ == "__main__":
    test_a_sum_compared_into_a_boolean_is_reported()
    test_a_sum_deciding_a_branch_is_reported()
    test_a_sum_cast_through_a_map_wcr_into_an_integer_is_reported()
    test_an_exact_or_float_only_reduction_is_not_reported()
    test_the_cpf_header_names_each_flow()
    test_pinned_true_warns_continues_and_the_lift_happens()
    test_the_ambient_default_warns()
    test_pinned_false_refuses_to_continue()
    test_the_analysis_pass_warns_when_pinned_true()
    test_safe_flows_stay_silent_under_true_and_false()
    test_a_struct_sink_does_not_crash_the_boundary()
    test_an_access_copy_reports_flow_but_an_empty_ordering_edge_does_not()
