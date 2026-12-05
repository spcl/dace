# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Scalar SDFG constants read as their literals after normalization; values without a faithful literal stay."""

import numpy as np

import dace
from dace.codegen import cpf
from dace.transformation.passes.canonicalize.inline_scalar_constants import InlineScalarConstants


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


if __name__ == "__main__":
    test_a_double_and_an_integer_constant_read_as_literals()
    test_a_float_constant_keeps_its_declaration()
