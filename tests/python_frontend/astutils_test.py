# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for the helpers that analyze and rewrite Python ASTs."""

import ast

import pytest

from dace import dtypes
from dace.frontend.python import astutils
from dace.properties import CodeBlock


def _expression(code: str) -> ast.expr:
    return ast.parse(code, mode="eval").body


@pytest.mark.parametrize(
    "code, negate, clauses",
    [
        ("a and (b or not c < d)", False, [["a", "b"], ["a", "c >= d"]]),
        ("a and b == 1", True, [["not a"], ["b != 1"]]),
        ("0 <= i < N", False, [["0 <= i", "i < N"]]),
        ("True or a", False, [[], ["a"]]),
        ("False", False, []),
    ],
)
def test_disjunctive_normal_form(code: str, negate: bool, clauses: list[list[str]]) -> None:
    result = astutils.disjunctive_normal_form(_expression(code), negate)
    assert [[ast.unparse(atom) for atom in clause] for clause in result] == clauses


def test_disjunctive_normal_form_gives_up() -> None:
    condition = " and ".join(f"(a{k} or b{k})" for k in range(4))
    assert len(astutils.disjunctive_normal_form(_expression(condition), max_clauses=16)) == 16
    assert astutils.disjunctive_normal_form(_expression(condition), max_clauses=15) is None


def test_find_replace_does_not_share_nodes() -> None:
    result = astutils.ASTFindReplace({"a": _expression("x + 1")}).visit(_expression("a * a"))
    assert ast.unparse(result) == "(x + 1) * (x + 1)"
    assert result.left is not result.right


def test_replace_nodes_by_identity() -> None:
    tree = _expression("a[i] + a[a[i]]")
    inner = tree.right.slice
    replaced = astutils.ReplaceNodes({id(inner): ast.Name(id="t", ctx=ast.Load())}).visit(tree)
    assert ast.unparse(replaced) == "a[i] + a[t]"


def test_replace_nodes_inside_replacement() -> None:
    tree = _expression("a[b[i], j]")
    index = tree.slice.elts[0]
    outer = ast.Subscript(value=tree.value, slice=index, ctx=ast.Load())
    replacer = astutils.ReplaceNodes({id(tree): outer, id(index): ast.Name(id="t", ctx=ast.Load())})
    assert ast.unparse(replacer.visit(tree)) == "a[t]"


def test_replace_scalar_reads() -> None:
    replacer = astutils.ReplaceScalarReads("t", _expression("x < 2"))
    result = replacer.visit(_expression("t and t[0] and t[0, 0] and t[1] and u[t]"))
    assert ast.unparse(result) == "x < 2 and x < 2 and (x < 2) and t[1] and u[x < 2]"
    assert replacer.replace_count == 4


@pytest.mark.parametrize(
    "code, expression",
    [
        (CodeBlock("i < 5"), "i < 5"),
        (CodeBlock([_expression("i < 5")]), "i < 5"),  # Not wrapped in a statement
        (CodeBlock(""), None),
        (CodeBlock("a\nb"), None),
        (CodeBlock("a = 5"), None),
        (CodeBlock("i < 5", dtypes.Language.CPP), None),
    ],
)
def test_code_block_as_expression(code: str, expression: str | None) -> None:
    result = code.as_expression
    assert (None if result is None else ast.unparse(result)) == expression


if __name__ == "__main__":
    test_disjunctive_normal_form("a and (b or not c < d)", False, [["a", "b"], ["a", "c >= d"]])
    test_disjunctive_normal_form("a and b == 1", True, [["not a"], ["b != 1"]])
    test_disjunctive_normal_form("0 <= i < N", False, [["0 <= i", "i < N"]])
    test_disjunctive_normal_form("True or a", False, [[], ["a"]])
    test_disjunctive_normal_form("False", False, [])
    test_disjunctive_normal_form_gives_up()
    test_find_replace_does_not_share_nodes()
    test_replace_nodes_by_identity()
    test_replace_nodes_inside_replacement()
    test_replace_scalar_reads()
    test_code_block_as_expression(CodeBlock("i < 5"), "i < 5")
    test_code_block_as_expression(CodeBlock("a\nb"), None)
