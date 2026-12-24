# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Scalar SDFG constants read as their literals after normalization; values without a faithful literal stay."""

import numpy as np
import pytest

import dace
from dace.codegen import cpf
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion
from dace.transformation.passes.canonicalize.inline_scalar_constants import InlineScalarConstants
from dace.transformation.passes.canonicalize.pipeline import INGEST, canonicalize


def constant_sdfg(name: str, scale: np.generic) -> dace.SDFG:
    """``y[i] = x[i + off] * scale`` over ``0:n``, then ``m = n + off`` on an edge into a state that writes ``z[0]``
    through a nested SDFG that reads ``scale`` too."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_constant("scale", scale)
    sdfg.add_constant("off", np.int64(2))
    dtype = dace.dtypes.dtype_to_typeclass(type(scale))
    sdfg.add_array("x", ["n + 2"], dtype)
    sdfg.add_array("y", ["n"], dtype)
    sdfg.add_array("z", [1], dtype)
    first = sdfg.add_state("first")
    first.add_mapped_tasklet(
        "mul",
        {"i": "0:n"},
        {"a": dace.Memlet("x[i + off]")},
        "b = a * scale",
        {"b": dace.Memlet("y[i]")},
        external_edges=True,
    )
    inner = dace.SDFG(f"{name}_inner")
    inner.add_array("w", [1], dtype)
    inner.add_constant("scale", scale)
    istate = inner.add_state()
    tasklet = istate.add_tasklet("put", {}, {"o"}, "o = scale + 1")
    istate.add_edge(tasklet, "o", istate.add_write("w"), None, dace.Memlet("w[0]"))
    second = sdfg.add_state("second")
    nested = second.add_nested_sdfg(inner, {}, {"w"})
    second.add_edge(nested, "w", second.add_write("z"), None, dace.Memlet("z[0]"))
    sdfg.add_edge(first, second, dace.InterstateEdge(assignments={"m": "n + off"}))
    sdfg.validate()
    return sdfg


def run(sdfg: dace.SDFG, dtype: type) -> tuple[np.ndarray, np.ndarray]:
    n = 5
    x = np.arange(n + 2, dtype=dtype)
    y, z = np.zeros(n, dtype=dtype), np.zeros(1, dtype=dtype)
    sdfg(x=x, y=y, z=z, n=n)
    return y, z


def test_a_double_and_an_integer_constant_read_as_literals():
    sdfg = constant_sdfg("inline_double", np.float64(0.25))
    assert InlineScalarConstants().apply_pass(sdfg, {}) == {"scale": "0.25", "off": "2"}
    assert not sdfg.constants and all(not nd.sdfg.constants for nd in sdfg.all_sdfgs_recursive())
    sdfg.validate()
    code = cpf.render(sdfg, language="c").code
    assert "constexpr" not in code, code
    y, z = run(sdfg, np.float64)
    np.testing.assert_array_equal(y, np.arange(2, 7) * 0.25)
    np.testing.assert_array_equal(z, [1.25])


def test_a_float_constant_keeps_its_declaration():
    """A ``float32`` literal would read as a double; only the integer offset inlines."""
    sdfg = constant_sdfg("inline_float", np.float32(0.1))
    assert InlineScalarConstants().apply_pass(sdfg, {}) == {"off": "2"}
    assert set(sdfg.constants) == {"scale"}
    y, z = run(sdfg, np.float32)
    np.testing.assert_array_equal(y, np.arange(2, 7, dtype=np.float32) * np.float32(0.1))
    np.testing.assert_array_equal(z, [np.float32(0.1) + np.float32(1)])


def flag_sdfg(name: str, dtype: dace.typeclass, stores: tuple[str, ...]) -> dace.SDFG:
    """Each of ``stores`` into the scalar ``flag`` in turn, then ``cond = flag != 0`` on an edge, then ``y[0] = 1`` if
    ``cond`` and ``y[0] = 2`` otherwise."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("y", [1], dace.float64)
    sdfg.add_array("x", [1], dtype)
    sdfg.add_scalar("flag", dtype, transient=True)
    sdfg.add_symbol("cond", dace.bool_)
    last = None
    for index, value in enumerate(stores):
        state = sdfg.add_state(f"set_{index}")
        reads = {"i"} if value == "i" else {}
        tasklet = state.add_tasklet(f"set_{index}", reads, {"o"}, f"o = {value}")
        if reads:
            state.add_edge(state.add_read("x"), None, tasklet, "i", dace.Memlet("x[0]"))
        state.add_edge(tasklet, "o", state.add_write("flag"), None, dace.Memlet("flag[0]"))
        if last is not None:
            sdfg.add_edge(last, state, dace.InterstateEdge())
        last = state
    branch = ConditionalBlock("branch")
    sdfg.add_node(branch)
    sdfg.add_edge(last, branch, dace.InterstateEdge(assignments={"cond": "(flag != 0)"}))
    for value, condition in ((1, "cond"), (2, None)):
        region = ControlFlowRegion(f"arm_{value}", sdfg=sdfg)
        state = region.add_state(f"put_{value}", is_start_block=True)
        tasklet = state.add_tasklet(f"put_{value}", {}, {"o"}, f"o = {value}")
        state.add_edge(tasklet, "o", state.add_write("y"), None, dace.Memlet("y[0]"))
        branch.add_branch(condition, region)
    sdfg.validate()
    return sdfg


def branches(sdfg: dace.SDFG) -> int:
    return sum(1 for region in sdfg.all_control_flow_regions() if isinstance(region, ConditionalBlock))


# Reproducer: QE newdxx_g's ``add_complex = .TRUE.`` (``flag == 'c'`` of an inlined call) guarded a dead arm for good, and
# the scratch the arms fill looked carried over the bands: a scalar no longer promoted to a symbol never folded
@pytest.mark.parametrize("dtype", [dace.bool_, dace.int32])
@pytest.mark.parametrize("value, want", [("True", 1), ("False", 2)])
def test_a_branch_on_a_scalar_that_holds_one_literal_folds(dtype: dace.typeclass, value: str, want: int):
    sdfg = flag_sdfg(f"literal_flag_{dtype.to_string()}_{value}", dtype, (value, value))
    canonicalize(sdfg, validate=True, stages=(INGEST,))
    assert branches(sdfg) == 0
    y = np.zeros(1)
    sdfg(x=np.zeros(1, dtype.type), y=y)
    assert y[0] == want


@pytest.mark.parametrize("stores", [("1", "0"), ("1", "i"), ("i",)])
def test_a_scalar_that_can_hold_another_value_keeps_its_branch(stores: tuple[str, ...]):
    sdfg = flag_sdfg("varying_flag", dace.int32, stores)
    assert InlineScalarConstants().apply_pass(sdfg, {}) is None
    assert branches(sdfg) == 1


if __name__ == "__main__":
    test_a_double_and_an_integer_constant_read_as_literals()
    test_a_float_constant_keeps_its_declaration()
    for flag_type in (dace.bool_, dace.int32):
        for literal, arm in (("True", 1), ("False", 2)):
            test_a_branch_on_a_scalar_that_holds_one_literal_folds(flag_type, literal, arm)
    for writes in (("1", "0"), ("1", "i"), ("i",)):
        test_a_scalar_that_can_hold_another_value_keeps_its_branch(writes)
