# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Regression tests for negative-index shape wrapping in ``astrange_to_symrange``.

Python-style negative indices (``A[-1]``) are translated by adding the array's dimension
size. That rewrite must only apply to negative integer *literals*: an index expression
that merely folds to a negative value (for example ``(-1) + (-9)``, produced when constant
or symbol propagation substitutes values into Fortran-style offset arithmetic) is an
ordinary index and must be left alone. Broadening the check to "any expression whose
folded value is negative" miscompiles such reads by shifting them by the array shape.
"""

import ast

import numpy as np
import pytest

import dace
from dace.frontend.python.astutils import _negative_index_literal, astrange_to_symrange
from dace.sdfg.utils import specialize_scalar
from dace.transformation.passes.constant_propagation import ConstantPropagation
from dace.transformation.passes.symbol_propagation import SymbolPropagation


def _parse_index(src: str) -> ast.AST:
    return ast.parse(f"A[{src}]", mode="eval").body.slice


def _array_desc(shape, strides):
    return dace.data.Array(dtype=dace.int32, shape=list(shape), strides=list(strides))


LITERAL_CASES = [
    ("-1", True),
    ("-2", True),
    ("(-1)", True),
    ("(- 1)", True),  # astunparse renders negative literals this way
    ("-7", True),
    ("0", False),
    ("1", False),
    ("(-1) + (-9)", False),  # folded-negative BinOp: must NOT wrap
    ("-offset + i", False),  # symbolic, may later fold negative: must NOT wrap
    ("True", False),  # bool is an int subclass, but not an index
    ("False", False),
    ("(-1) * 2", False),
    ("-(1 + 2)", False),
]


@pytest.mark.parametrize("src, expected", LITERAL_CASES)
def test_negative_index_literal_detection(src, expected):
    assert _negative_index_literal(_parse_index(src)) is expected


def test_negative_literal_indices_are_wrapped():
    """``A[-2, -1]`` on a (25, 2) array still wraps both indices by the shape."""
    arrays = {"A": _array_desc((25, 2), (1, 25))}

    begin, end, _ = astrange_to_symrange([_parse_index("-2"), _parse_index("-1")], arrays, "A")[0]
    assert begin == 23  # 25 - 2
    assert end == 23

    begin, end, _ = astrange_to_symrange([_parse_index("-2"), _parse_index("-1")], arrays, "A")[1]
    assert begin == 1  # 2 - 1
    assert end == 1


def test_folded_negative_expression_is_not_wrapped():
    """``A[(-1) + (-9), 0]`` folds to -10 and must stay -10, not become 15."""
    arrays = {"A": _array_desc((25, 2), (1, 25))}

    begin, end, _ = astrange_to_symrange([_parse_index("(-1) + (-9)"), _parse_index("0")], arrays, "A")[0]
    assert begin == -10
    assert end == -10

    begin, _, _ = astrange_to_symrange([_parse_index("(-1) + (-9)"), _parse_index("0")], arrays, "A")[1]
    assert begin == 0


def test_negative_constant_slice_bounds_still_wrap():
    """Slice syntax keeps Python semantics: both bounds are negative literals."""
    arrays = {"A": _array_desc((25, 2), (1, 25))}

    sl = _parse_index("-5:-1")
    begin, end, _ = astrange_to_symrange([(sl.lower, sl.upper, sl.step), _parse_index("0")], arrays, "A")[0]
    assert begin == 20  # -5 + 25
    assert end == 23  # (-1 + 25) - 1


def _make_offset_sdfg(name: str) -> dace.SDFG:
    """Builds an SDFG whose interstate edge indexes an array with offset arithmetic.

    Emulates Fortran offset-based addressing: ``p[-offset_d0 + i_rlend, ...]`` refers to a
    logical index that is negative before the offset symbol is specialised. Symbol and
    constant propagation fold ``i_rlend`` (and later ``offset_d0``) into the assignment,
    turning the index into a BinOp that folds to a negative constant, which must not be
    re-interpreted as a Python negative index.
    """
    sdfg = dace.SDFG(name)
    sdfg.add_array("p", shape=(25, 2), strides=(1, 25), dtype=dace.int32)
    sdfg.add_array("out", shape=(1,), dtype=dace.int32)
    for sym in ("offset_d0", "offset_d1", "n_childdom", "i_rlend", "i_endblk"):
        sdfg.add_symbol(sym, dace.int32)

    first = sdfg.add_state("first", is_start_block=True)
    second = sdfg.add_state_after(first, "second")
    third = sdfg.add_state_after(second, "third")
    for edge in sdfg.edges():
        if edge.src is first and edge.dst is second:
            edge.data.assignments["i_rlend"] = "-9"
        elif edge.src is second and edge.dst is third:
            edge.data.assignments["i_endblk"] = (
                "p[-offset_d0 + i_rlend, -offset_d1 + ((1) if (n_childdom < 1) else (n_childdom))]"
            )

    tasklet = third.add_tasklet("write_result", {}, {"o"}, "o = i_endblk")
    third.add_edge(tasklet, "o", third.add_write("out"), None, dace.Memlet("out[0]"))
    return sdfg


def _run_offset_sdfg(transform: bool, build_folder) -> int:
    """Compiles and runs the offset SDFG, optionally after propagation passes."""
    sdfg = _make_offset_sdfg("offset_index_negative" if not transform else "offset_index_negative_transformed")
    if transform:
        SymbolPropagation().apply_pass(sdfg, {})
        ConstantPropagation().apply_pass(sdfg, {})
    sdfg.validate()
    for sym, value in (("offset_d0", 1), ("offset_d1", 1), ("n_childdom", 0)):
        specialize_scalar(sdfg, sym, value)

    sdfg.build_folder = str(build_folder)
    compiled = sdfg.compile()

    # A fortran-ordered view starting at row 17 emulates the shifted base pointer that
    # Fortran offset-based addressing produces, so the negative (pre-offset) index lands
    # in valid memory. Kept identical to the original failing reproducer.
    base = np.empty((42, 2), dtype=np.int32, order="F")
    base[:, 0] = 2 * np.arange(42, dtype=np.int32)
    base[:, 1] = 2 * np.arange(42, dtype=np.int32) + 1
    view = base[17:, :]
    out = np.zeros(1, dtype=np.int32)
    with dace.config.set_temporary("compiler", "allow_view_arguments", value=True):
        compiled(p=view, out=out)
    return int(out[0])


def test_offset_index_without_transformations(tmp_path):
    """Baseline: the untransformed SDFG already reads the right element (14)."""
    assert _run_offset_sdfg(False, tmp_path / "baseline") == 14


@pytest.mark.parametrize("pass_cls", [SymbolPropagation, ConstantPropagation], ids=["symbol", "constant"])
def test_offset_index_after_propagation(pass_cls, tmp_path):
    """Propagation folds the index to ``(-1) + (-9)``; it must still read element 14.

    Before the fix, the folded negative constant was treated as a Python negative index and
    shifted by the array shape (25), producing 64 instead of 14.
    """
    sdfg = _make_offset_sdfg(f"offset_index_{pass_cls.__name__.lower()}")
    pass_cls().apply_pass(sdfg, {})
    sdfg.validate()
    for sym, value in (("offset_d0", 1), ("offset_d1", 1), ("n_childdom", 0)):
        specialize_scalar(sdfg, sym, value)

    sdfg.build_folder = str(tmp_path / pass_cls.__name__)
    compiled = sdfg.compile()

    base = np.empty((42, 2), dtype=np.int32, order="F")
    base[:, 0] = 2 * np.arange(42, dtype=np.int32)
    base[:, 1] = 2 * np.arange(42, dtype=np.int32) + 1
    out = np.zeros(1, dtype=np.int32)
    with dace.config.set_temporary("compiler", "allow_view_arguments", value=True):
        compiled(p=base[17:, :], out=out)
    assert int(out[0]) == 14


if __name__ == "__main__":
    for case_src, case_expected in LITERAL_CASES:
        test_negative_index_literal_detection(case_src, case_expected)
    test_negative_literal_indices_are_wrapped()
    test_folded_negative_expression_is_not_wrapped()
    test_negative_constant_slice_bounds_still_wrap()

    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        test_offset_index_without_transformations(tmp / "no_transform")
        test_offset_index_after_propagation(SymbolPropagation, tmp / "symbol")
        test_offset_index_after_propagation(ConstantPropagation, tmp / "constant")
