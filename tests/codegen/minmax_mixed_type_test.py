# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests that the C++ ``Min``/``Max`` templates reject mixing floating-point and
integer arguments.

Background: a symbolic ``Min(1, x)`` (where ``x`` is a double) used to compile to
a template whose return type was deduced from the first argument, silently
truncating the double result to an integer. We now make that a hard compile-time
error instead of producing wrong numbers, while still allowing all-integer and
all-floating-point ``Min``/``Max``.
"""

import numpy as np
import pytest

import dace
from dace import subsets, symbolic
from dace.codegen.exceptions import CompilationError
from dace.sdfg import SDFG, InterstateEdge

# Substring of the static_assert message emitted by the C++ templates; used to
# confirm the compile error came from our guard and not some unrelated failure.
_MIXED_TYPE_ERROR_FRAGMENT = "mixing floating-point with integer, or signed with unsigned"
_MIXED_TYPE_ERROR = "{}: integer and floating-point arguments mixed"


def _build_minmax_interstate_sdfg(rhs: str) -> SDFG:
    """Build an SDFG whose only work is a ``zanew = <rhs>`` interstate assignment.

    The double symbol ``zanew`` is seeded to ``0.375`` (a cloud fraction in
    ``[0, 1]``), the assignment ``rhs`` is applied on the next edge, and the
    result is written to the single-element output array.

    :param rhs: the right-hand side of the ``zanew`` interstate assignment.
    :return: the constructed SDFG.
    """
    sdfg = SDFG("minmax_interstate")
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_symbol("zanew", dace.float64)
    init = sdfg.add_state("init", is_start_block=True)
    middle = sdfg.add_state("middle")
    final = sdfg.add_state("final")
    sdfg.add_edge(init, middle, InterstateEdge(assignments={"zanew": "0.375"}))
    sdfg.add_edge(middle, final, InterstateEdge(assignments={"zanew": rhs}))
    write = final.add_write("out")
    tasklet = final.add_tasklet("write_zanew", {}, {"o"}, "o = zanew")
    final.add_edge(tasklet, "o", write, None, dace.Memlet("out[0]"))
    return sdfg


# Reproducer: fix(codegen): make Min/Max type-strict (reject mixed int/float) (2e38612c3e)
def test_min_mixed_int_double_is_compile_error():
    """A ``Min`` mixing an integer literal with a double must fail to compile."""
    sdfg = _build_minmax_interstate_sdfg("Min(1, zanew)")
    out = np.zeros(1, dtype=np.float64)
    with pytest.raises(CompilationError) as excinfo:
        sdfg(out=out)
    assert _MIXED_TYPE_ERROR_FRAGMENT in str(excinfo.value)
    assert _MIXED_TYPE_ERROR.format("Min") in str(excinfo.value)


# Reproducer: fix(codegen): make Min/Max type-strict (reject mixed int/float) (2e38612c3e)
def test_max_mixed_int_double_is_compile_error():
    """A ``Max`` mixing an integer literal with a double must fail to compile."""
    sdfg = _build_minmax_interstate_sdfg("Max(0, zanew)")
    out = np.zeros(1, dtype=np.float64)
    with pytest.raises(CompilationError) as excinfo:
        sdfg(out=out)
    assert _MIXED_TYPE_ERROR_FRAGMENT in str(excinfo.value)
    assert _MIXED_TYPE_ERROR.format("Max") in str(excinfo.value)


# Reproducer: fix(codegen): make Min/Max type-strict (reject mixed int/float) (2e38612c3e)
def test_min_all_double_compiles_and_runs():
    """``Min`` over doubles compiles and keeps full precision (no truncation)."""
    sdfg = _build_minmax_interstate_sdfg("Min(1.0, zanew)")
    out = np.zeros(1, dtype=np.float64)
    sdfg(out=out)
    assert out[0] == pytest.approx(0.375)


# Reproducer: fix(codegen): make Min/Max type-strict (reject mixed int/float) (2e38612c3e)
def test_max_all_double_compiles_and_runs():
    """``Max`` over doubles compiles and keeps full precision (no truncation)."""
    sdfg = _build_minmax_interstate_sdfg("Max(0.0, zanew)")
    out = np.zeros(1, dtype=np.float64)
    sdfg(out=out)
    assert out[0] == pytest.approx(0.375)


# Reproducer: fix(codegen): make Min/Max type-strict (reject mixed int/float) (2e38612c3e)
def test_min_all_integer_range_compiles_and_runs():
    """``Min`` over integer arguments (the common tiling case) is allowed.

    The map range ``0:Min(N, 4)`` mixes an ``int`` literal with an ``int64``
    symbol; this is legitimate integral math and must keep compiling.
    """
    n_symbol = dace.symbol("N", dace.int64)
    sdfg = SDFG("int_range_min")
    sdfg.add_array("A", [n_symbol], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", {"i": subsets.Range([(0, symbolic.pystr_to_symbolic("Min(N, 4) - 1"), 1)])})
    read = state.add_read("A")
    write = state.add_write("A")
    tasklet = state.add_tasklet("double_it", {"a"}, {"b"}, "b = a * 2.0")
    state.add_memlet_path(read, entry, tasklet, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(tasklet, exit_node, write, src_conn="b", memlet=dace.Memlet("A[i]"))

    data = np.ones(10, dtype=np.float64)
    sdfg(A=data, N=10)
    # Only the first 4 elements (range 0:Min(10, 4)) are doubled.
    assert np.allclose(data[:4], 2.0)
    assert np.allclose(data[4:], 1.0)


def _minmax_tasklet_sdfg(code: str, a_type, b_type, out_type) -> SDFG:
    """``out[0] = <code>`` in one C++ tasklet over the scalars ``a`` and ``b``."""
    sdfg = SDFG("minmax_tasklet")
    sdfg.add_scalar("a", a_type)
    sdfg.add_scalar("b", b_type)
    sdfg.add_array("out", [1], out_type)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("pick", {"x", "y"}, {"o"}, f"o = {code};", language=dace.Language.CPP)
    state.add_edge(state.add_read("a"), None, tasklet, "x", dace.Memlet("a[0]"))
    state.add_edge(state.add_read("b"), None, tasklet, "y", dace.Memlet("b[0]"))
    state.add_edge(tasklet, "o", state.add_write("out"), None, dace.Memlet("out[0]"))
    return sdfg


@pytest.mark.parametrize("call", ["min(x, y)", "max(x, y)", "Min(x, y)", "Max(x, y)"])
@pytest.mark.parametrize(
    "a_type, b_type", [(dace.int32, dace.float64), (dace.float32, dace.int64), (dace.int64, dace.uint64)]
)
def test_a_min_or_max_mixing_integer_with_floating_point_or_signed_with_unsigned_does_not_compile(call, a_type, b_type):
    sdfg = _minmax_tasklet_sdfg(call, a_type, b_type, dace.float64)
    with pytest.raises(CompilationError) as excinfo:
        sdfg.compile()
    assert _MIXED_TYPE_ERROR_FRAGMENT in str(excinfo.value)


@pytest.mark.parametrize("call", ["min(x, y)", "max(x, y)", "Min(x, y)", "Max(x, y)"])
@pytest.mark.parametrize(
    "a_type, b_type, a, b, expected",
    [(dace.float32, dace.float64, 0.5, 0.25, (0.25, 0.5)), (dace.int32, dace.int64, 3, -(2**40), (-(2**40), 3))],
)
def test_a_min_or_max_of_one_kind_widens_to_the_wider_type(call, a_type, b_type, a, b, expected):
    sdfg = _minmax_tasklet_sdfg(call, a_type, b_type, b_type)
    out = np.zeros(1, dtype=b_type.type)
    sdfg(a=a_type.type(a), b=b_type.type(b), out=out)
    assert out[0] == expected[call.lower().startswith("max")]


def test_min_and_max_are_constant_expressions():
    # The ``<array>_idx`` helpers are constexpr, and a stride may take a Max (ICON's
    # ``nlev - Max(3, nrdmax - 2)``): GCC 11 rejects the helper unless Max is constexpr too
    sdfg = SDFG("minmax_constexpr")
    sdfg.add_array("out", [2], dace.int64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet(
        "fold",
        {},
        {"lo", "hi"},
        "constexpr int64_t a = Min(int64_t(3), int64_t(5));\n"
        "constexpr int64_t b = Max(int64_t(3), int64_t(5));\n"
        "lo = a;\nhi = b;",
        language=dace.Language.CPP,
    )
    write = state.add_write("out")
    state.add_edge(tasklet, "lo", write, None, dace.Memlet("out[0]"))
    state.add_edge(tasklet, "hi", write, None, dace.Memlet("out[1]"))
    out = np.zeros(2, dtype=np.int64)
    sdfg(out=out)
    assert list(out) == [3, 5]


def test_max_keeps_the_wider_integer():
    sdfg = dace.SDFG("max_int64")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("result", [1], dace.int64)
    state = sdfg.add_state(is_start_block=True)
    tasklet = state.add_tasklet("wide", {}, {"o": None}, "o = Max(1, N)")
    state.add_edge(tasklet, "o", state.add_write("result"), None, dace.Memlet("result[0]"))

    result = np.zeros(1, dtype=np.int64)
    sdfg(result=result, N=3000000000)

    assert result[0] == 3000000000


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
