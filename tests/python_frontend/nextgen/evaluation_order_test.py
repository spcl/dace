# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Canonicalization keeps the order of evaluation, and evaluates each expression once.

The first part runs the canonical form of functions in Python, without compiling them, and compares the result and the
order of all function calls with the original function. The second part compiles programs.
"""

import ast

import numpy as np
import pytest

import dace
from dace.frontend.python.nextgen.canonical import cpa
from dace.frontend.python.nextgen.canonical.effects import ARRAY, SHADOWED, is_settled, may_have_effects
from dace.frontend.python.nextgen.canonical.passes import default_passes
from dace.frontend.python.nextgen.pipeline import CanonicalizationPipeline, PipelineContext

LOG = []


def log(value):
    LOG.append(value)
    return value


class Item:
    """An object that records accesses to its attributes and elements."""

    def __init__(self):
        self.n = 1
        self.values = [1, 2, 3]
        self.inner = self

    def __repr__(self):
        return f"Item({self.n})"

    def bump(self, value=0):
        LOG.append("bump")
        self.n += 10
        self.values = [each + 100 for each in self.values]
        return value


def bump(A):
    """Changes its argument."""
    LOG.append("bump")
    A[0] += 10
    return 1


class _Restorer(ast.NodeTransformer):
    """Turns the markers of canonicalization into Python code."""

    def visit(self, node):
        node = super().visit(node)
        if isinstance(node, cpa.OpaqueStmt):
            return [self.visit(each) for each in node.originals]
        if isinstance(node, cpa.NamedRegionStmt):
            return node.body or [ast.Pass()]
        return node


def _canonical(source: str, global_vars: dict) -> ast.Module:
    tree = ast.parse(source)
    arguments = {argument.arg: None for argument in tree.body[0].args.args}
    context = PipelineContext("f", "<test>", global_vars, arguments)
    tree.body[0] = CanonicalizationPipeline(default_passes()).run(tree.body[0], context)
    return ast.fix_missing_locations(_Restorer().visit(tree))


def _outcome(tree: ast.Module, arguments: list) -> tuple:
    LOG.clear()
    global_vars = _global_vars()
    exec(compile(tree, "<test>", "exec"), global_vars)
    try:
        result = global_vars["f"](*arguments)
    except (ValueError, TypeError) as error:
        result = type(error)
    result = repr([each.n if isinstance(each, Item) else each for each in [result, *arguments]])
    return result, repr(LOG)


def _global_vars() -> dict:
    return {"log": log, "bump": bump, "dace": dace, "np": np, "numpy": np, "Item": Item}


CASES = {
    # Arguments of inlined functions
    "lambda_repeated": "def f():\n    sq = lambda v: v * v\n    return sq(log(3))",
    "lambda_unused": "def f():\n    first = lambda a, b: a\n    return first(log(1), log(2))",
    "lambda_order": "def f():\n    def sub(a, b):\n        return b - a\n    return sub(log(5), log(7))",
    "lambda_capture": "def f():\n    i = 100\n    add = lambda x: x + i\n    return sum(add(1) for i in range(3))",
    "lambda_argument_capture": (
        "def f():\n    i = 5\n    scale = lambda x: sum(x * i for i in range(3))\n    return scale(i)"
    ),
    "lambda_effect_in_body": "def f(A):\n    g = lambda a, b: a + log(b)\n    return g(A[0], bump(A))",
    "lambda_nested": "def f():\n    g = lambda a: a + a\n    h = lambda b: g(b) * g(b)\n    return h(log(2)) + h(log(3))",
    "lambda_walrus": "def f():\n    y = 1\n    g = lambda a: (y := a) + y\n    return g(log(2)) + y",
    "lambda_conditional": "def f(A):\n    g = lambda a: a + a\n    return A[0] > 5 and g(log(2)) > 1",
    "lambda_parameter_shadows": "def f(A):\n    g = lambda a: a + 1\n    h = lambda g: g + 1\n    return g(1) + h(2)",
    "lambda_in_nested_function": (
        "def f():\n    i = 1\n    g = lambda a: a + i\n    def h(i):\n        x = i\n        return g(x)\n    return h(5)"
    ),
    # Operands
    "binop": "def f(A):\n    return A[0] + bump(A)",
    "binop_right": "def f(A):\n    return bump(A) + A[0]",
    "binop_nested": "def f(A):\n    return (A[0] * 2 + log(3)) * (A[1] + bump(A)) + A[0]",
    "binop_negative": "def f(A):\n    return -A[0] + bump(A)",
    "attribute": "def f(o):\n    return o.n + o.bump()",
    "attribute_argument": "def f(o):\n    return max(o.n, o.bump(3), o.n)",
    "attribute_receiver": "def f(o):\n    return o.values.index(o.bump(2))",
    "attribute_base": "def f(o):\n    return o.values[o.bump(1)]",
    "return_tuple": "def f(o):\n    return o.n, o.bump(), o.n",
    "keywords": "def f():\n    return dict(b=log(1), a=log(2))",
    "compare": "def f(A):\n    return A[0] < bump(A)",
    "compare_chain": "def f(A):\n    return A[0] < log(5) < A[0] + bump(A) < log(100)",
    "compare_chain_stops": "def f(A):\n    return log(5) < log(3) < log(4)",
    "condition": "def f(A):\n    if A[0] > bump(A):\n        return 1\n    return 2",
    "boolean": "def f(A):\n    return A[0] and bump(A) and A[0]",
    "boolean_test": "def f(A):\n    if A[0] > 5 or bump(A) + A[0] > 12:\n        return 1\n    return 2",
    "conditional": "def f(A):\n    return A[0] + (bump(A) if log(True) else log(2)) + A[0]",
    "while_test": "def f(A):\n    n = 0\n    while A[0] + bump(A) < 50:\n        n += 1\n    return n",
    "index": "def f():\n    B = np.arange(20)\n    return int(B[B[2] + bump(B)] + B[B[0] - bump(B)])",
    "index_tuple": "def f():\n    A = np.arange(100).reshape(10, 10)\n    B = np.arange(5)\n    return int(A[B[1], B[0] + bump(B)])",
    "index_slice": "def f():\n    A = np.arange(100)\n    B = np.arange(5)\n    return A[B[1]:B[0] + 5 + bump(B)].sum()",
    "slice_is_view": "def f():\n    A = np.arange(4)\n    return A[0:2] + bump(A)",
    "walrus": "def f(A):\n    return A[0] + (y := bump(A)) + y",
    "dict_display": "def f():\n    return {log(1): log(2), log(3): log(4)}",
    "list_display": "def f(A):\n    return [A[0], bump(A), A[0]]",
    "comprehension_argument": "def f():\n    return np.multiply(log(2), np.array([log(i) for i in range(3)])).sum()",
    "zip": "def f(A):\n    s = 0\n    for a, b in zip(range(log(3)), [log(4), log(5)]):\n        s += a * b\n    return s",
    # Assignments
    "assign_index": "def f(A):\n    A[log(1)] = log(7)",
    "assign_value_first": "def f(A):\n    A[bump(A)] = A[0]",
    "assign_expression_first": "def f(A):\n    A[bump(A)] = A[0] + A[1]",
    "augmented_index": "def f(A):\n    A[log(1)] += log(5)",
    "augmented_value": "def f(A):\n    A[0] += bump(A)",
    "augmented_slice": "def f():\n    A = np.arange(4)\n    A[0:2] += bump(A)\n    return A",
    "augmented_index_array": "def f():\n    A = np.arange(4)\n    A[[0, 1]] += bump(A)\n    return A",
    "augmented_nested_index": "def f(A, B):\n    B[A[1]] += bump(A)",
    "augmented_attribute": "def f(o):\n    o.n += o.bump(3)",
    "augmented_attribute_chain": "def f(o):\n    o.inner.n += o.bump(3)",
    "augmented_call": "def f(o):\n    log(o).n += 1\n    return o.n",
    "augmented_like": "def f(A):\n    A[log(0)] = A[log(1)] + 1",
    "augmented_same_text": "def f(A):\n    A[log(1)] = A[log(1)] + 1",
    "accumulation": "def f(A):\n    A[0] = A[0] + bump(A)",
    "accumulation_right": "def f(A):\n    A[0] = bump(A) + A[0]",
    "chained": "def f(A, B):\n    A[log(0)] = B[log(1)] = log(9)",
    "chained_name": "def f(A):\n    A[0] = x = log(7)\n    A[1] = 5\n    return x",
    "chained_name_first": "def f(A):\n    x = A[0] = A[1] = log(7)\n    return x",
    "chained_rebinds": "def f(A):\n    i = 0\n    i = A[i] = i + 1\n    return i",
    "chained_tuple": "def f(A):\n    a = b, c = 1, log(2)\n    return a, b, c",
    # Unpacking
    "unpack_dictionary": "def f():\n    a, b = {1: 10, 0: 20}\n    return a, b",
    "unpack_dictionary_name": "def f():\n    d = {1: 10, 0: 20}\n    a, b = d\n    return a, b",
    "unpack_generator": "def f():\n    g = (log(k) for k in range(2))\n    a, b = g\n    return a, b",
    "unpack_too_many": "def f(A):\n    a, b = A\n    return a",
    "unpack_too_few": "def f(A):\n    a, b, c, d, e, g = A\n    return a",
    "unpack_nested": "def f():\n    v = (1, (2, 3))\n    a, (b, c) = v\n    return a, b, c",
    "unpack_elements": "def f(A):\n    A[2], A[1], A[0] = A\n",
    "unpack_reversed": "def f():\n    A = np.arange(3)\n    A[0], A[1], A[2] = A[::-1]\n    return A",
    "unpack_own_name": "def f(A):\n    b, A, c = A\n    return b, A, c",
    "unpack_index": "def f(A):\n    b = 0\n    A[b], b, c = [3, 2, 1]\n    return b",
    "unpack_order": "def f(A, B):\n    A[log(0)], A[log(1)], A[log(2)] = B",
    "unpack_exchanged_tuple": "def f(A):\n    a, b, c = A\n    a, (b, c) = b, (c, a)\n    return a, b, c",
    "unpack_starred": "def f(A):\n    a, *b = A\n    return a, b",
    "unpack_swap": "def f(A):\n    A[0], A[1] = A[1], A[0]",
    "unpack_loop": "def f():\n    s = 0\n    for a, b in [(1, 2), (3, 4)]:\n        s += a * b\n    return s",
    # Control flow
    "break_in_handler": (
        "def f(A):\n    for i in range(3):\n        try:\n            if A[i] == 1:\n                raise ValueError\n"
        "        except ValueError:\n            break\n    else:\n        return -1\n    return i"
    ),
    "break_in_nested_else": (
        "def f(A):\n    for i in range(3):\n        for j in range(2):\n            pass\n        else:\n            break\n"
        "    else:\n        return -1\n    return i"
    ),
    "break_in_case": (
        "def f(A):\n    for i in range(3):\n        match {'k': A[i]}:\n            case {'k': 1}:\n                break\n"
        "    else:\n        return -1\n    return i"
    ),
    "break_in_region": (
        "def f(A):\n    for i in range(3):\n        with dace.named('r'):\n            if A[i] == 1:\n                break\n"
        "    else:\n        return -1\n    return i"
    ),
    "no_break": (
        "def f(A):\n    for i in range(3):\n        try:\n            pass\n        finally:\n            log(i)\n"
        "    else:\n        return -1\n    return i"
    ),
    "region_loop_variable": (
        "def f(A):\n    with dace.named('r'):\n        for i in range(3):\n            A[i] = i\n        A[0] = i\n    return i"
    ),
    "region_lambda": "def f(A):\n    g = lambda v: v + v\n    with dace.named('r'):\n        A[0] = g(log(4))",
    # Patterns
    "guard_capture": "def f(A):\n    y = -1\n    match A[1]:\n        case y if y > 5:\n            return 100\n    return y",
    "guard_capture_tuple": (
        "def f(A):\n    y = z = -1\n    match A[0], A[1]:\n        case 0, y if y > 5:\n            return 100\n"
        "        case 7, z:\n            return 200\n        case _:\n            return y, z"
    ),
    "guard_exchanged_names": (
        "def f(A):\n    a, b = 1, 2\n    match a, b:\n        case b, a if a > 5:\n            return 100\n"
        "        case 1, 2:\n            return a, b\n    return 0"
    ),
    "guard_evaluated_once": (
        "def f(A):\n    match log(3):\n        case 1 if log(4):\n            return 1\n        case x if log(x + 1):\n"
        "            return x\n    return 0"
    ),
    # Names of built-in functions
    "shadowed_sum": "def f(A, sum=log):\n    return sum(3) + sum([i for i in range(3)])[1]",
    "shadowed_range": "def f(A):\n    range = lambda n: [4, 2, n]\n    s = []\n    for i in range(3):\n        s.append(i)\n    return s",
    "shadowed_in_nested_scope": "def f(A):\n    sum = log\n    g = [sum(sum(a) + 1) for a in A]\n    return g, sum(5)",
    "shadowed_enumerate": "def f(A, enumerate=reversed):\n    return [i for i in enumerate(A)]",
    "chain_in_generator": "def f(A):\n    return sum(1 for a in A if 0 < a < 5), any(0 < a < 5 for a in A)",
}


@pytest.mark.parametrize("name", CASES)
def test_canonical_form(name):
    source = CASES[name]

    def arguments():
        available = {"A": [0, 1, 2], "B": [2, 1, 0], "o": Item()}
        names = [argument.arg for argument in ast.parse(source).body[0].args.args]
        return [available[each] for each in names if each in available]

    canonical = _canonical(source, _global_vars())
    expected = _outcome(ast.parse(source), arguments())
    assert _outcome(canonical, arguments()) == expected, ast.unparse(canonical)


def test_effects():
    global_vars = {"np": np, "log": log, "dace": dace, "sum": SHADOWED, "range": SHADOWED, "x": ARRAY}

    def check(source):
        return may_have_effects(ast.parse(source, mode="eval").body, global_vars)

    for source in (
        "a + b[c].d",
        "abs(a)",
        "np.sqrt(a)",
        "np.sum(a, axis=0)",
        "max(a, b)",
        "dace.float32(a)",
        "np.pi",
        "x.sum()",
    ):
        assert not check(source), source
    for source in (
        "log(a)",
        "a.pop()",
        "np.sqrt(a, b)",
        "np.add(a, 1, out=b)",
        "np.copyto(a, b)",
        "np.random.rand()",
        "x.sort()",
    ):
        assert check(source), source
    for source in (
        "(a := 1)",
        "range(3)",
        "sum(a)",
        "next(a)",
        "max(a)",
        "abs(*a)",
        "a[log(1)]",
        "[log(x) for x in y]",
    ):
        assert check(source), source

    for source in ("a", "-1", "np.pi", "a.T", "x.shape", "x.shape[0]"):
        assert is_settled(ast.parse(source, mode="eval").body, global_vars), source
    for source in ("a.n", "sum.n", "a[0]", "-a", "a + 1", "a.shape", "x[0]"):
        assert not is_settled(ast.parse(source, mode="eval").body, global_vars), source


if __name__ == "__main__":
    pytest.main([__file__])
