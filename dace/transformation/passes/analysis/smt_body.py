# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Symbolic execution of a straight-line tasklet body into SMT bitvector terms.

:mod:`~dace.transformation.passes.analysis.smt_dependence` answers questions about the INDEX
domain: which elements a read and a write touch, and whether an iteration order separates them.
Some loop-carried dependences do not live there. A CRC's carried word decides its own next value,
so no subset test can see it; the question is what the body computes, not where it reads.

This module is the encoder for that second domain. It runs a tasklet body over z3 bitvectors
instead of over numbers, so one body yields either a concrete value (substitute constants) or a
formula quantified over the state (substitute variables), which a proof then reads.

Only straight-line code plus ``if``/``else`` is accepted. Branches are merged into ``z3.If`` rather
than explored, so the result is one term per assigned name whatever path the body would take. A
loop, a call other than a cast or a subscript makes the whole body unsupported and the encoder returns
``None``: this is an oracle, and refusing is always a correct answer.

The semantics are those of the generated C++. Every value has an integer type (:class:`CInt`), operands take the
usual arithmetic conversions, and every result wraps at its own type: ``(c << 8) >> 8`` clears the top byte of a
``uint32``, and ``>>`` copies the sign bit of a signed operand only.
"""

import ast
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from dace.frontend.python import astutils
from dace.optionals import required
from dace.transformation.passes.analysis.smt_dependence import has_z3, z3

#: Encoding width. Wide enough that a body masking to 8, 16 or 32 bits never overflows into it.
DEFAULT_WIDTH = 64

BINOPS = {
    ast.BitAnd: lambda a, b: a & b,
    ast.BitOr: lambda a, b: a | b,
    ast.BitXor: lambda a, b: a ^ b,
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
}

#: Integer casts a tasklet may spell, as ``dace.int64(x)`` or ``int64(x)``: name -> (bits, signed).
INTEGER_CASTS = {
    **{f"int{bits}": (bits, True) for bits in (8, 16, 32, 64)},
    **{f"uint{bits}": (bits, False) for bits in (8, 16, 32, 64)},
}


def fit(term: Any, bits: int, signed: bool, width: int) -> Any:
    """``term`` truncated to ``bits`` and extended back to ``width`` the way a ``bits``-wide value converts."""
    if bits >= width:
        return term
    low = required(z3).Extract(bits - 1, 0, term)
    return required(z3).SignExt(width - bits, low) if signed else required(z3).ZeroExt(width - bits, low)


@dataclass(frozen=True, slots=True)
class CInt:
    """A C++ integer: ``term`` holds the value of a ``bits``-wide type extended to the encoding width."""

    term: Any
    bits: int
    signed: bool


#: The type an operand narrower than ``int`` or a truth value has in an expression.
INT = (32, True)

#: Comparisons on operands of one type, by its signedness.
COMPARES = {
    True: {
        ast.Eq: lambda a, b: a == b,
        ast.NotEq: lambda a, b: a != b,
        ast.Lt: lambda a, b: a < b,
        ast.LtE: lambda a, b: a <= b,
        ast.Gt: lambda a, b: a > b,
        ast.GtE: lambda a, b: a >= b,
    },
    False: {
        ast.Eq: lambda a, b: a == b,
        ast.NotEq: lambda a, b: a != b,
        ast.Lt: lambda a, b: required(z3).ULT(a, b),
        ast.LtE: lambda a, b: required(z3).ULE(a, b),
        ast.Gt: lambda a, b: required(z3).UGT(a, b),
        ast.GtE: lambda a, b: required(z3).UGE(a, b),
    },
}


def convert(value: Any, bits: int, signed: bool, width: int) -> CInt:
    """``value``, a :class:`CInt` or a truth value, converted to a C++ integer type."""
    term = value.term if isinstance(value, CInt) else required(z3).If(value, constant(1, width), constant(0, width))
    return CInt(fit(term, bits, signed, width), bits, signed)


def promoted_type(value: Any) -> tuple[int, bool]:
    return INT if not isinstance(value, CInt) or value.bits < INT[0] else (value.bits, value.signed)


def common_type(left: Any, right: Any) -> tuple[int, bool]:
    """The type the usual arithmetic conversions give two operands."""
    (bits, signed), (other_bits, other_signed) = promoted_type(left), promoted_type(right)
    if bits == other_bits:
        return bits, signed and other_signed
    return (bits, signed) if bits > other_bits else (other_bits, other_signed)


def c_literal(value: int, width: int) -> CInt | None:
    """``value`` at the type of the literal :mod:`~dace.codegen.cppunparse` prints for it."""
    size = value.bit_length()
    if value < 0 or size > 64:
        return None
    bits, signed = (32, size < 32) if size <= 32 else (64, size < 64)
    return CInt(constant(value, width), bits, signed)


def c_binary(op: ast.operator, left: Any, right: Any, width: int) -> CInt | None:
    if isinstance(op, (ast.LShift, ast.RShift)):
        bits, signed = promoted_type(left)
        count = required(z3).simplify(convert(right, *promoted_type(right), width).term)
        # A count outside the type is undefined in C++, and an unknown one may be
        if not required(z3).is_bv_value(count) or not 0 <= count.as_signed_long() < bits:
            return None
        term = convert(left, bits, signed, width).term
        if isinstance(op, ast.LShift):
            shifted = term << count
        else:
            shifted = term >> count if signed else required(z3).LShR(term, count)
        return CInt(fit(shifted, bits, signed, width), bits, signed)
    apply = BINOPS.get(type(op))
    if apply is None:
        return None
    kind = common_type(left, right)
    return CInt(fit(apply(convert(left, *kind, width).term, convert(right, *kind, width).term), *kind, width), *kind)


def encode_expr(node: ast.AST, env: Mapping[str, Any], width: int) -> Any | None:
    """The :class:`CInt` or truth value of one expression as the generated C++ computes it, or ``None``."""
    if isinstance(node, ast.Constant):
        return c_literal(node.value, width) if type(node.value) is int else None
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.BoolOp):
        parts = [encode_expr(value, env, width) for value in node.values]
        if any(part is None for part in parts):
            return None
        joiner = required(z3).And if isinstance(node.op, ast.And) else required(z3).Or
        return joiner([truth(part) for part in parts])
    if isinstance(node, ast.Call):
        kind = cast_target(node)
        operand = None if kind is None else encode_expr(node.args[0], env, width)
        return None if kind is None or operand is None else convert(operand, *kind, width)
    if isinstance(node, ast.UnaryOp):
        operand = encode_expr(node.operand, env, width)
        if operand is None:
            return None
        if isinstance(node.op, ast.Not):
            return required(z3).Not(truth(operand))
        if not isinstance(node.op, (ast.Invert, ast.USub)):
            return None
        kind = promoted_type(operand)
        term = convert(operand, *kind, width).term
        return CInt(fit(~term if isinstance(node.op, ast.Invert) else -term, *kind, width), *kind)
    if isinstance(node, ast.BinOp):
        operands = (node.left, node.right)
    elif isinstance(node, ast.Compare) and len(node.ops) == 1:
        operands = (node.left, node.comparators[0])
    elif isinstance(node, ast.IfExp):
        operands = (node.body, node.orelse)
    else:
        return None
    left, right = (encode_expr(operand, env, width) for operand in operands)
    if left is None or right is None:
        return None
    if isinstance(node, ast.BinOp):
        return c_binary(node.op, left, right, width)
    kind = common_type(left, right)
    first, second = (convert(operand, *kind, width).term for operand in (left, right))
    if isinstance(node, ast.Compare):
        compare = COMPARES[kind[1]].get(type(node.ops[0]))
        return None if compare is None else compare(first, second)
    cond = encode_expr(node.test, env, width)
    return None if cond is None else CInt(required(z3).If(truth(cond), first, second), *kind)


def merge_branches(cond: Any, then_env: Mapping[str, CInt], else_env: Mapping[str, CInt]) -> dict[str, CInt] | None:
    """One environment from two, selecting per name on ``cond``. A name only one side assigns has no value after the
    branch and is dropped. ``None`` when the sides type a name differently."""
    merged = {}
    for name in then_env.keys() & else_env.keys():
        then_val, else_val = then_env[name], else_env[name]
        if (then_val.bits, then_val.signed) != (else_val.bits, else_val.signed):
            return None
        same = then_val.term is else_val.term
        term = then_val.term if same else required(z3).If(cond, then_val.term, else_val.term)
        merged[name] = CInt(term, then_val.bits, then_val.signed)
    return merged


def encode_statements(
    body: list[ast.stmt], env: dict[str, CInt], types: Mapping[str, tuple[int, bool]], width: int
) -> dict[str, CInt] | None:
    """Run a statement list over ``env``. A name keeps the type of its declaration: ``types``, else its first value."""
    for stmt in body:
        if isinstance(stmt, ast.Pass):
            continue
        if isinstance(stmt, ast.If):
            cond = encode_expr(stmt.test, env, width)
            then_env = encode_statements(stmt.body, env, types, width)
            else_env = encode_statements(stmt.orelse, env, types, width)
            if cond is None or then_env is None or else_env is None:
                return None
            merged = merge_branches(truth(cond), then_env, else_env)
            if merged is None:
                return None
            env = merged
            continue
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target, expr = stmt.targets[0], stmt.value
        elif isinstance(stmt, ast.AugAssign):
            target = stmt.target
            expr = ast.BinOp(left=target, op=stmt.op, right=stmt.value)
        else:
            return None
        value = encode_expr(expr, env, width)
        if not isinstance(target, ast.Name) or value is None:
            return None
        held = env.get(target.id)
        kind = types.get(target.id) or ((held.bits, held.signed) if held is not None else None)
        if kind is None:
            if not isinstance(value, CInt):
                return None  # a ``bool`` local
            kind = (value.bits, value.signed)
        env = {**env, target.id: convert(value, *kind, width)}
    return env


def encode_body(
    code: str,
    env: dict[str, CInt],
    width: int = DEFAULT_WIDTH,
    types: Mapping[str, tuple[int, bool]] | None = None,
) -> dict[str, CInt] | None:
    """Symbolically execute ``code`` over ``env``.

    :param code: the tasklet body, as Python source.
    :param env: input name to typed value. Names the body reads but ``env`` lacks make it unsupported.
    :param width: bitvector width to encode in, at least that of every type.
    :param types: the ``(bits, signed)`` type of each name the code generator declares, such as an output connector.
    :returns: the environment after the body, or ``None`` if any construct is unsupported.
    """
    if not has_z3():
        return None
    try:
        module = ast.parse(astutils._remove_outer_indentation(code))
    except SyntaxError:
        return None
    return encode_statements(module.body, env, types or {}, width)


def cast_target(node: ast.Call) -> tuple[int, bool] | None:
    """The ``(bits, signed)`` of an integer cast call, or ``None``."""
    func = node.func
    name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else None
    return INTEGER_CASTS.get(name) if name is not None and len(node.args) == 1 else None


def bitvec(name: str, width: int = DEFAULT_WIDTH) -> Any:
    """A fresh bitvector variable to stand for one input of the body."""
    return required(z3).BitVec(name, width)


def constant(value: int, width: int = DEFAULT_WIDTH) -> Any:
    """``value`` as a bitvector literal of ``width`` bits."""
    return required(z3).BitVecVal(value, width)


def truth(value: Any) -> Any:
    """The truth value of a :class:`CInt`, non-zero; a truth value is its own."""
    return value.term != 0 if isinstance(value, CInt) else value
