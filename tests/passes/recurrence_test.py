# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The carried-update model classifies an update by its value, not by how the tasklet spells it."""

import ast

import dace
from dace import symbolic
from dace.libraries.standard.nodes.scan import ScanOp
from dace.transformation.passes.analysis.recurrence import carried_fold, guarded_update, reduction_fold, scan_update


def tasklet(code: str) -> dace.nodes.Tasklet:
    state = dace.SDFG("recurrence_model").add_state()
    return state.add_tasklet("update", {"a": None, "b": None, "c": None}, {"o": None}, code)


def test_scan_update_reads_the_operator_from_the_value():
    assert scan_update(tasklet("o = max(a, b)")) == (ScanOp.MAX, "o", ("a", "b"), None)
    assert scan_update(tasklet("o = a - 0.5")) == (ScanOp.SUM, "o", ("a",), "-0.5")
    assert scan_update(tasklet("o = 2 * a")) == (ScanOp.PRODUCT, "o", ("a",), "2")


def test_scan_update_refuses_what_the_rewrite_cannot_replace_by_its_delta():
    for code in ("o = a - b", "o = a / b", "o = a + b + c", "o = int(a) + b", "o = max(a, 1)"):
        assert scan_update(tasklet(code)) is None, code


# Reproducer (never remove): carried_fold read ``s / y`` as a product scan (recurrence model, 1fe46d55d4)
def test_carried_fold_takes_the_carry_as_one_bare_argument():
    y = symbolic.symbol("y")
    assert carried_fold(symbolic.pystr_to_symbolic("s - y"), "s") == (ScanOp.SUM, -y)
    assert carried_fold(symbolic.pystr_to_symbolic("max(s, y)"), "s") == (ScanOp.MAX, y)
    for text in ("y - s", "s * s", "s + s * y", "s / y"):
        assert carried_fold(symbolic.pystr_to_symbolic(text), "s") is None, text


# Reproducer (never remove): reduction_fold missed bitwise or/and, whose dace heads are per-type subclasses matched
# only by isinstance (loop_to_reduce interstate path, 05ae04e3f3)
def test_reduction_fold_takes_the_operators_that_reduce_but_do_not_scan():
    a = symbolic.pystr_to_symbolic("A[i]")
    assert reduction_fold(symbolic.pystr_to_symbolic("s | A[i]"), "s") == ("lambda a, b: a | b", a)
    assert reduction_fold(symbolic.pystr_to_symbolic("s and A[i]"), "s") == ("lambda a, b: a & b", a)
    assert reduction_fold(symbolic.pystr_to_symbolic("max(s, A[i])"), "s") == ("lambda a, b: max(a, b)", a)
    for text in ("s / A[i]", "A[i] - s", "s ^ A[i]"):
        assert reduction_fold(symbolic.pystr_to_symbolic(text), "s") is None, text


def test_guarded_update_reads_the_guard_as_value_op_carry():
    def is_value(node: ast.expr) -> bool:
        return isinstance(node, ast.Subscript)

    def is_carry(node: ast.expr) -> bool:
        return isinstance(node, ast.Name) and node.id == "s"

    def read(text: str):
        found = guarded_update(ast.parse(text, mode="eval").body, is_value, is_carry)
        return None if found is None else (found.op, found.strict, ast.unparse(found.value))

    assert read("a[i] > s") == (dace.dtypes.ReductionType.Max, True, "a[i]")
    assert read("s > a[i]") == (dace.dtypes.ReductionType.Min, True, "a[i]")
    assert read("s <= a[i]") == (dace.dtypes.ReductionType.Max, False, "a[i]")
    for text in ("a[i] == s", "a[i] > b[i]", "s > t", "a[i] > s > 0"):
        assert read(text) is None, text


if __name__ == "__main__":
    test_scan_update_reads_the_operator_from_the_value()
    test_scan_update_refuses_what_the_rewrite_cannot_replace_by_its_delta()
    test_carried_fold_takes_the_carry_as_one_bare_argument()
    test_reduction_fold_takes_the_operators_that_reduce_but_do_not_scan()
    test_guarded_update_reads_the_guard_as_value_op_carry()
