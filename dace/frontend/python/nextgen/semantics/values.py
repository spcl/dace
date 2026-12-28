# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Python sequences that are known at compile time.

Lists and tuples are not containers. Operations on them (concatenation, repetition, indexing, and slicing) are evaluated
by the frontend, and they are only stored in a container if an array operation or library function uses them. The
elements are canonical atoms, which can also refer to data that is only known at runtime. The names in them must keep
their value while a sequence is in use (see ``lowering.mechanisms.static_values.with_current_values``).

Lists that a program modifies are Python objects instead (see :mod:`.list_ownership`).
"""

import ast
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy
import sympy

from dace import dtypes, symbolic
from dace.frontend.python import astutils
from dace.frontend.python.nextgen.common import UnsupportedFeatureError


@dataclass
class StaticSequence:
    """
    A list or tuple whose elements are canonical atoms.

    :param is_node_result: Whether the elements are the outputs of one node of the program. An assignment of an element to
        a name copies it, because inlining the node would otherwise lose the order of its writes and of later writes to
        parts of the element (``InlineSDFG`` only keeps the order of nodes that use the same output).
    """

    elements: list[ast.expr] = field(default_factory=list)
    kind: str = "list"  #: ``'list'`` or ``'tuple'``
    is_node_result: bool = False

    def __len__(self) -> int:
        return len(self.elements)

    def concat(self, other: "StaticSequence") -> "StaticSequence":
        """Python ``+`` on sequences."""
        result_kind = self.kind if self.kind == other.kind else "list"
        return StaticSequence(elements=list(self.elements) + list(other.elements), kind=result_kind)

    def repeat(self, count: int) -> "StaticSequence":
        """Python ``*`` on sequences."""
        return StaticSequence(elements=list(self.elements) * count, kind=self.kind)

    def getitem(self, index: int) -> ast.expr:
        """Python integer indexing, including negative indices."""
        return self.elements[index]

    def getslice(self, lower, upper, step) -> "StaticSequence":
        """Python slicing semantics."""
        return StaticSequence(elements=self.elements[slice(lower, upper, step)], kind=self.kind)


#: Evaluates a canonical atom to a compile-time integer, or returns None.
ConstantResolver = Callable[[ast.expr], int | None]


def fold_subscript(
    sequence: StaticSequence, node: ast.Subscript, constant_of: ConstantResolver
) -> ast.expr | StaticSequence:
    """
    Evaluates a subscript of a sequence.

    :param sequence: The sequence.
    :param node: The canonical subscript.
    :param constant_of: Evaluates an atom to a compile-time integer, or returns None.
    :return: The selected element, or a sequence for slices.
    :raises UnsupportedFeatureError: If the index is out of range or not known at compile time.
    """
    index_node = node.slice
    if isinstance(index_node, ast.Slice):
        parts = []
        for part in (index_node.lower, index_node.upper, index_node.step):
            if part is None:
                parts.append(None)
            else:
                constant = constant_of(part)
                if constant is None:
                    raise UnsupportedFeatureError(
                        "Slicing a Python sequence requires compile-time bounds", node=node, category="static-sequence"
                    )
                parts.append(constant)
        return sequence.getslice(*parts)
    constant = constant_of(index_node)
    if constant is None:
        raise UnsupportedFeatureError(
            "Indexing a Python sequence requires a compile-time index", node=node, category="static-sequence"
        )
    try:
        return sequence.getitem(constant)
    except IndexError:
        raise UnsupportedFeatureError(
            f"Static sequence index {constant} out of range (length {len(sequence)})",
            node=node,
            category="static-sequence",
        )


def fold_binop(
    node: ast.BinOp, left: StaticSequence | None, right: StaticSequence | None, constant_of: ConstantResolver
) -> StaticSequence:
    """
    Evaluates the concatenation (``+``) or repetition (``*``) of sequences.

    :raises UnsupportedFeatureError: If the operator or the operands are not supported.
    """
    if isinstance(node.op, ast.Add) and left is not None and right is not None:
        return left.concat(right)
    if isinstance(node.op, ast.Mult):
        sequence, count_node = (left, node.right) if left is not None else (right, node.left)
        if sequence is not None:
            count = constant_of(count_node)
            if count is not None:
                return sequence.repeat(count)
    raise UnsupportedFeatureError(
        f"Unsupported operation on a Python sequence: {type(node.op).__name__}", node=node, category="static-sequence"
    )


def evaluate_operator(node: ast.BinOp | ast.Compare, operands: list[Any]) -> Any:
    """
    Evaluates an operator on values that are known at compile time, as Python does.

    :param node: The operation.
    :param operands: The values of the operands.
    :raises UnsupportedFeatureError: If Python raises an error, which the program then does when it runs.
    """
    names = [f"operand{index}" for index in range(len(operands))]
    expressions = [ast.Name(id=name, ctx=ast.Load()) for name in names]
    if isinstance(node, ast.BinOp):
        operation = ast.BinOp(left=expressions[0], op=node.op, right=expressions[1])
    else:
        operation = ast.Compare(left=expressions[0], ops=node.ops, comparators=expressions[1:])
    code = compile(ast.fix_missing_locations(ast.Expression(operation)), "<operator>", "eval")
    try:
        return eval(code, {"__builtins__": {}}, dict(zip(names, operands)))
    except (TypeError, ValueError, ArithmeticError) as error:
        raise UnsupportedFeatureError(f"Python cannot evaluate the operator: {error}", node=node, category="operator")


def value_expression(value: Any) -> ast.expr | None:
    """
    Creates an expression for a compile-time value.

    :param value: The value.
    :return: An expression that generated code can use, or None if there is none for this type of value.
    """
    if isinstance(value, numpy.generic):
        dtype = dtypes.dtype_to_typeclass(type(value)).to_string()
        if isinstance(value, numpy.complexfloating):
            return ast.parse(f"dace.{dtype}({value.real!s}, {value.imag!s})", mode="eval").body
        return ast.parse(f"dace.{dtype}({value.item()!r})", mode="eval").body
    if isinstance(value, complex):
        # Python prints this as a sum, which has operands of different types in generated code
        return ast.parse(f"dace.complex128({value.real!r}, {value.imag!r})", mode="eval").body
    if isinstance(value, (str, int, float)):
        return ast.Constant(value=value)
    if isinstance(value, (tuple, list)):
        elements = [value_expression(element) for element in value]
        return None if None in elements else ast.Tuple(elts=elements, ctx=ast.Load())
    if symbolic.issymbolic(value) or isinstance(value, sympy.Basic):
        return astutils.symbolic_ast(value)
    return None
