# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Type inference: traverses code and returns types for all undefined symbols according to C semantics
infer() has a lenient implementation: if something it not inferred (for example an unsupported construct) it will not
    return anything and it will not produce errors

This module is inspired by astunparse: https://github.com/simonpercivall/astunparse
"""

import ast
import copy
import sys
from collections.abc import Callable, Iterator

import numpy as np
import sympy

import dace.frontend.python.astutils
from dace import data, dtypes, symbolic
from dace.symbolic import MODULO_FUNCTIONS, SymExpr, symbol, symstr


def magnitude_type(arg_types: list[dtypes.typeclass]) -> dtypes.typeclass:
    """``abs`` of a complex operand is its real magnitude; any other operand keeps its type."""
    from dace.frontend.python.replacements.utils import complex_to_scalar  # Avoid import loop

    return complex_to_scalar(arg_types[0])


# Additional function names that can be used to infer types
KNOWN_FUNCTIONS: dict[str, Callable[[list[dtypes.typeclass]], dtypes.typeclass]] = {
    "abs": magnitude_type,
    # sympy's spellings, which an interstate assignment printed from a symbolic expression carries
    "Abs": magnitude_type,
    "Min": lambda arg_types: dtypes.result_type_of(arg_types[0], *arg_types),
    "Max": lambda arg_types: dtypes.result_type_of(arg_types[0], *arg_types),
    "log": lambda arg_types: arg_types[0],
    "min": lambda arg_types: dtypes.result_type_of(arg_types[0], *arg_types),
    "max": lambda arg_types: dtypes.result_type_of(arg_types[0], *arg_types),
    "round": lambda arg_types: dtypes.typeclass(int),
    "ROUND": lambda arg_types: dtypes.typeclass(int),
    **{name: lambda arg_types: dtypes.result_type_of(arg_types[0], *arg_types) for name in MODULO_FUNCTIONS},
    # Symbolic functions (as they appear in subsets and range bounds), typed like their C++ runtime counterparts
    "int_floor": lambda arg_types: dtypes.result_type_of(arg_types[0], *arg_types),
    "py_floor": lambda arg_types: dtypes.result_type_of(arg_types[0], *arg_types),
    "int_ceil": lambda arg_types: dtypes.result_type_of(arg_types[0], *arg_types),
    "PyMod": lambda arg_types: dtypes.result_type_of(arg_types[0], *arg_types),
    "CMod": lambda arg_types: dtypes.result_type_of(arg_types[0], *arg_types),
    "PyFloor": lambda arg_types: dtypes.result_type_of(arg_types[0], *arg_types),
    # The Python printer's lowercase spellings of the modulo pair (a ``CMod`` prints as ``c_mod(...)``)
    "py_mod": lambda arg_types: dtypes.result_type_of(arg_types[0], *arg_types),
    "c_mod": lambda arg_types: dtypes.result_type_of(arg_types[0], *arg_types),
    # ``dace::math::ipow(T a, unsigned b)`` returns T
    "ipow": lambda arg_types: arg_types[0],
}

_cmpops = {
    "Eq": "==",
    "NotEq": "!=",
    "Lt": "<",
    "LtE": "<=",
    "Gt": ">",
    "GtE": ">=",
    "Is": "==",
    "IsNot": "!=",
    # "In":"in", "NotIn":"not in"
}

_funcops = {
    "FloorDiv": (" /", "dace::math::ifloor"),
    "MatMult": (",", "dace::gemm"),
}

_py2c_reserved = {
    "True": "true",
    "False": "false",
    "None": "nullptr",
    "inf": "INFINITY",
    "nan": "NAN",
}

#: The Python value each reserved name spells; ``None`` has no type.
_py2c_reserved_values = {"True": True, "False": False, "inf": float("inf"), "nan": float("nan")}

_py2c_typeconversion = {
    "uint": dace.dtypes.typeclass(np.uint32),
    "int": dace.dtypes.typeclass(int),
    "float": dace.dtypes.typeclass(float),
    "float64": dace.dtypes.typeclass(np.float64),
    "str": dace.dtypes.pointer(dace.dtypes.int8),
}


def infer_types(code, symbols=None):
    """
    Perform type inference on the given code.

    :param code: a string, AST, or symbolic expression
    :param symbols: optional,  already known symbols with their types. This is a dictionary "symbol name" -> dytpes.typeclass:
    :return: a dictionary "symbol name" -> dtypes.typeclass of inferred symbols
    """
    symbols = symbols or {}
    inferred_symbols = {}
    if isinstance(code, str):
        _dispatch(ast.parse(code), symbols, inferred_symbols)
    elif isinstance(code, ast.AST):
        _dispatch(code, symbols, inferred_symbols)
    elif isinstance(code, symbol):
        if code.name in symbols:
            inferred_symbols[code.name] = symbols[code.name]
    elif isinstance(code, sympy.Basic) or isinstance(code, SymExpr):
        _dispatch(ast.parse(symstr(code)), symbols, inferred_symbols)
    elif isinstance(code, list):
        # call infer for any code elements, maintaining a list of inferred_symbols so far
        # defined symbols get updated with newly inferred symbols
        defined_symbols = symbols.copy()
        for c in code:
            defined_symbols.update(inferred_symbols)
            inf_symbols = infer_types(c, defined_symbols)
            inferred_symbols.update(inf_symbols)
    return inferred_symbols


def infer_expr_type(code, symbols=None):
    """
    Return inferred type of a given expression.

    :param code: code string (an expression), expression AST, or symbolic expression
    :param symbols: already defined symbols (if any) in a dictionary "symbol name" -> dytpes.typeclass:
    :return: inferred type
    """
    symbols = symbols or {}
    inferred_symbols = {}
    if isinstance(code, (str, float, int, complex)):
        parsed_ast = ast.parse(str(code))
    elif isinstance(code, symbol):
        return symbols.get(code.name)
    elif isinstance(code, symbolic.TypedConstant):
        return code.dtype
    elif isinstance(code, ast.expr):
        return _dispatch(code, symbols, inferred_symbols)
    elif isinstance(code, sympy.Basic):
        has_typed_constant = any(isinstance(node, symbolic.TypedConstant) for node in sympy.preorder_traversal(code))
        if has_typed_constant:
            parsed_ast = ast.parse(symstr(code))
        else:
            parsed_ast = ast.parse(symstr(code, cpp_mode=False))
    elif isinstance(code, SymExpr):
        has_typed_constant = any(
            isinstance(node, symbolic.TypedConstant) for node in sympy.preorder_traversal(code.expr)
        )
        if has_typed_constant:
            parsed_ast = ast.parse(symstr(code.expr))
        else:
            parsed_ast = ast.parse(symstr(code.expr, cpp_mode=False))
    else:
        raise TypeError(f"Cannot convert type {type(code)} to a Python AST.")

    # The parsed AST must only contain one expression
    if hasattr(parsed_ast, "body") and isinstance(parsed_ast.body[0], ast.Expr):
        return _dispatch(parsed_ast.body[0], symbols, inferred_symbols)
    else:
        raise TypeError(f"Expected expression, got: {type(code)}")


def is_integer_expression(node: ast.expr, types: dict[str, dtypes.typeclass]) -> bool:
    """Whether C computes ``node`` in an integer type, with the names in ``types`` of these types."""
    dtype = infer_expr_type(dace.frontend.python.astutils.unparse(node), types)
    return isinstance(dtype, dtypes.typeclass) and np.issubdtype(dtype.type, np.integer)


#: ``(w, a, b)`` for the value ``w + a / b`` on integers; ``w`` is ``None`` for zero.
IntegerParts = tuple[ast.expr | None, ast.expr, ast.expr]


class TrueIntegerDivision(ast.NodeTransformer):
    """Spells a condition's ``a / b`` on two integers as Python's true division, where C truncates.

    The passes read a condition as a symbolic expression, in which ``/`` is exact. An integer that is compared with a
    quotient is compared with its floor or ceiling, so that the bound of a loop stays an integer (``i < n / 2 + 1`` is
    ``i < 1 + int_ceil(n, 2)``). Any other quotient is computed in double precision. The index of an array element
    divides as C does.
    """

    #: For ``x <op> quotient`` with an integer ``x``: whether the quotient rounds up.
    ROUNDS_UP = {ast.Lt: True, ast.GtE: True, ast.LtE: False, ast.Gt: False}
    MIRRORED = {ast.Lt: ast.Gt, ast.Gt: ast.Lt, ast.LtE: ast.GtE, ast.GtE: ast.LtE}

    def __init__(self, types: dict[str, dtypes.typeclass]) -> None:
        self.types = types

    def divides_integers(self, node: ast.AST) -> bool:
        """Whether ``node`` is ``a / b`` on two integers. A quotient inside ``a`` or ``b`` makes it a float."""
        return (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Div)
            and all(not has_division(n) and is_integer_expression(n, self.types) for n in (node.left, node.right))
        )

    def rounded(self, node: ast.expr, up: bool) -> ast.expr:
        """The ceiling (``up``) or floor of ``node``, as an integer: in integer arithmetic if ``node`` is made of
        integers, else from its value in double precision."""
        parts = (None, node.left, node.right) if self.divides_integers(node) else self.integer_parts(node)
        if parts is None:
            return call_expression("int64", call_expression("ceil" if up else "floor", self.visit(node)))
        whole, over, divisor = parts
        quotient = call_expression("int_ceil", over, divisor) if up else binary(over, ast.FloorDiv(), divisor)
        return quotient if whole is None else binary(whole, ast.Add(), quotient)

    def integer_parts(self, node: ast.expr) -> IntegerParts | None:
        """``(w, a, b)`` with ``node`` equal to ``w + a / b`` for integers ``w`` (``None`` for zero), ``a``, and ``b``.
        ``None`` if ``node`` has other operators than the four arithmetic ones, or a value that is no signed integer
        (an unsigned ``n / 2 - 1`` would wrap around)."""
        if not has_division(node):
            signed = is_integer_expression(node, self.types) and not any(
                isinstance(self.types.get(name.id), dtypes.typeclass)
                and np.issubdtype(self.types[name.id].type, np.unsignedinteger)
                for name in ast.walk(node)
                if isinstance(name, ast.Name)
            )
            return (node, integer(0), integer(1)) if signed else None
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            parts = self.integer_parts(node.operand)
            return None if parts is None else self.scaled(parts, integer(-1))
        if not isinstance(node, ast.BinOp):
            return None
        left, right = self.integer_parts(node.left), self.integer_parts(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, (ast.Add, ast.Sub)):
            if isinstance(node.op, ast.Sub):
                right = self.scaled(right, integer(-1))
            return self.added(left, right)
        if isinstance(node.op, ast.Mult):
            if has_division(node.left) and has_division(node.right):
                return None
            return self.scaled(left, node.right) if has_division(node.left) else self.scaled(right, node.left)
        if isinstance(node.op, ast.Div) and not has_division(node.right):
            whole, over, divisor = left
            if is_literal(over, 0):
                return None, node.left, node.right
            if whole is not None:
                over = binary(self.product(whole, divisor), ast.Add(), over)
            return None, over, self.product(divisor, node.right)
        return None

    def scaled(self, parts: IntegerParts, factor: ast.expr) -> IntegerParts:
        """``parts`` of :meth:`integer_parts` times an integer."""
        whole, over, divisor = parts
        return (
            None if whole is None else self.product(whole, factor),
            over if is_literal(over, 0) else self.product(over, factor),
            divisor,
        )

    def added(self, left: IntegerParts, right: IntegerParts) -> IntegerParts:
        """The sum of two ``parts`` of :meth:`integer_parts`."""
        wholes = [whole for whole in (left[0], right[0]) if whole is not None]
        whole = binary(wholes[0], ast.Add(), wholes[1]) if len(wholes) == 2 else wholes[0] if wholes else None
        (over, divisor), (other_over, other_divisor) = left[1:], right[1:]
        if is_literal(over, 0):
            return whole, other_over, other_divisor
        if is_literal(other_over, 0):
            return whole, over, divisor
        if ast.dump(divisor) == ast.dump(other_divisor):
            return whole, binary(over, ast.Add(), other_over), divisor
        over = binary(self.product(over, other_divisor), ast.Add(), self.product(other_over, divisor))
        return whole, over, self.product(divisor, other_divisor)

    def product(self, left: ast.expr, right: ast.expr) -> ast.expr:
        """``left * right``, in 64 bits: the bound itself fits its type, a product of its parts may not."""
        if is_literal(left, 1):
            return right
        if is_literal(right, 1):
            return left
        wide = infer_expr_type(dace.frontend.python.astutils.unparse(binary(left, ast.Mult(), right)), self.types)
        return binary(left if wide.bytes == 8 else call_expression("int64", left), ast.Mult(), right)

    def visit_Compare(self, node: ast.Compare) -> ast.expr:
        if len(node.ops) == 1 and type(node.ops[0]) in self.ROUNDS_UP:
            left, op, right = node.left, type(node.ops[0]), node.comparators[0]
            left_is_integer, right_is_integer = (
                not has_division(side) and is_integer_expression(side, self.types) for side in (left, right)
            )
            if left_is_integer and any(map(self.divides_integers, outside_subscripts(right))):
                node.comparators[0] = self.rounded(right, self.ROUNDS_UP[op])
                return node
            if right_is_integer and any(map(self.divides_integers, outside_subscripts(left))):
                node.left = self.rounded(left, self.ROUNDS_UP[self.MIRRORED[op]])
                return node
        return self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
        return node

    def visit_BinOp(self, node: ast.BinOp) -> ast.expr:
        if self.divides_integers(node):
            node.left = call_expression("float64", node.left)
            return node
        return self.generic_visit(node)


def binary(left: ast.expr, op: ast.operator, right: ast.expr) -> ast.BinOp:
    return ast.BinOp(left=left, op=op, right=right)


def integer(value: int) -> ast.expr:
    constant = ast.Constant(value=abs(value))
    return ast.UnaryOp(op=ast.USub(), operand=constant) if value < 0 else constant


def is_literal(node: ast.expr, value: int) -> bool:
    return isinstance(node, ast.Constant) and node.value == value


def outside_subscripts(node: ast.AST) -> Iterator[ast.AST]:
    """``node`` and the nodes below it, without the parts of an array element: its index divides as C does."""
    yield node
    if not isinstance(node, ast.Subscript):
        for child in ast.iter_child_nodes(node):
            yield from outside_subscripts(child)


def has_division(node: ast.AST) -> bool:
    """Whether ``node`` contains a ``/`` outside of the index of an array element."""
    return any(isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div) for n in outside_subscripts(node))


def call_expression(function: str, *arguments: ast.expr) -> ast.Call:
    return ast.Call(func=ast.Name(id=function, ctx=ast.Load()), args=list(arguments), keywords=[])


def condition_types(sdfg, symbols: dict[str, dtypes.typeclass] | None = None) -> dict[str, dtypes.typeclass]:
    """The types of the names a condition in ``sdfg`` can read: its symbols, loop variables and data, and ``symbols``."""
    # A code generator's table can hold C type names, which the loops' own types below replace
    known = {name: dtype for name, dtype in (symbols or {}).items() if isinstance(dtype, dtypes.typeclass)}
    types = {**known, **sdfg.symbols, **{name: desc.dtype for name, desc in sdfg.arrays.items()}}
    for region in sdfg.all_control_flow_regions():
        types.update({name: dtype for name, dtype in region.new_symbols(types).items() if name not in types})
    return types


class CommonMinMaxType(ast.NodeTransformer):
    """Gives the arguments of a ``min`` or ``max`` that mixes floating-point and integer, or signed and unsigned, values
    their common type, which the C++ runtime asks for."""

    FUNCTIONS = ("min", "max", "Min", "Max")

    def __init__(self, types: dict[str, dtypes.typeclass]) -> None:
        self.types = types

    def visit_Call(self, node: ast.Call) -> ast.expr:
        self.generic_visit(node)
        if not (is_minmax(node) and len(node.args) > 1 and not node.keywords):
            return node
        dtypes_of = [infer_expr_type(dace.frontend.python.astutils.unparse(arg), self.types) for arg in node.args]
        if not all(type(dtype) is dtypes.typeclass and np.dtype(dtype.type).kind in "fiu" for dtype in dtypes_of):
            return node
        # An integer literal has every type: it is not to widen ``min(x, 1)`` on a 32-bit ``x``
        literal = [isinstance(arg, ast.Constant) and isinstance(arg.value, int) for arg in node.args]
        typed = [dtype for dtype, plain in zip(dtypes_of, literal, strict=True) if not plain] or dtypes_of
        if len({np.dtype(dtype.type).kind for dtype in dtypes_of}) == 1:
            return node
        common = dtypes.result_type_of(typed[0], *typed[1:])
        node.args = [
            arg if dtype == common else call_expression(common.to_string(), arg)
            for arg, dtype in zip(node.args, dtypes_of, strict=True)
        ]
        return node


def is_minmax(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in CommonMinMaxType.FUNCTIONS


def common_minmax_types(expression: ast.AST, types: dict[str, dtypes.typeclass]) -> ast.AST:
    """A copy of ``expression`` in which the arguments of every ``min`` and ``max`` have a common type."""
    return ast.fix_missing_locations(CommonMinMaxType(types).visit(copy.deepcopy(expression)))


def true_integer_divisions(condition: ast.AST, types: dict[str, dtypes.typeclass]) -> ast.AST:
    """``condition`` with every ``/`` between two integers spelled as a true division (a copy if anything changes)."""
    if not has_division(condition):
        return condition
    return ast.fix_missing_locations(TrueIntegerDivision(types).visit(copy.deepcopy(condition)))


def _range_bound_type(bound, symbols) -> dtypes.typeclass:
    """The dtype a single range bound contributes; see :func:`infer_iteration_symbol_type`."""
    try:
        expr = symbolic.pystr_to_symbolic(bound)
    except Exception:
        expr = None
    # A SymExpr (e.g., the end of a tiled range) is emitted as its exact expression
    if isinstance(expr, SymExpr):
        expr = expr.expr
    # Range bounds are integers, but the Python frontend may produce integral floats for them (``2**3`` is
    # ``8.0``, as in NumPy); type those as the integer literals they equal
    if isinstance(expr, sympy.Basic):
        integral_floats = {a: sympy.Integer(int(a)) for a in expr.atoms(sympy.Float) if float(a).is_integer()}
        if integral_floats:
            expr = bound = expr.xreplace(integral_floats)
    # sympy.Integer holds exactly the untyped integer literals: a TypedConstant declares its own
    # dtype and is not one. Each literal is typed as the corresponding C literal would be: the
    # default type if it fits, otherwise 64-bit signed (``sym2cpp`` prints it with ``LL``). This
    # keeps the inclusive end ``N - 1`` a range stores for ``0:N`` as wide as ``N``, and a large
    # literal from turning the iterate unsigned.
    if isinstance(expr, sympy.Basic):
        literal_types = {a: _literal_type(int(a)) for a in expr.atoms(sympy.Integer)}
        if None not in literal_types.values():
            if isinstance(expr, sympy.Integer):
                return literal_types[expr]
            if literal_types:
                # Unevaluated: rebuilding ``int_floor(x, 512)`` over a typed ``512`` hangs sympy's ``cancel``
                with sympy.evaluate(False):
                    typed = expr.xreplace({a: symbolic.TypedConstant(a, t) for a, t in literal_types.items()})
                return infer_expr_type(typed, symbols)
    return infer_expr_type(bound, symbols)


def _literal_type(value: int) -> dtypes.typeclass | None:
    """The narrowest of the default symbol type and ``int64`` that holds ``value``, or None if neither does."""
    for dtype in (symbolic.DEFAULT_SYMBOL_TYPE, dtypes.int64):
        info = np.iinfo(dtype.type)
        if info.min <= value <= info.max:
            return dtype
    return None


def infer_iteration_symbol_type(*bounds, symbols=None) -> dtypes.typeclass:
    """
    Return the dtype to declare an iteration symbol (map parameter, loop variable, PE index) with,
    given the bounds of the range it iterates over.

    An integer literal, bare or within a bound expression, carries no width of its own, so it only
    promotes the result when it does not fit in :data:`~dace.symbolic.DEFAULT_SYMBOL_TYPE`, and then
    to a signed 64-bit type as its C counterpart would. Inferring each bound in isolation instead
    maps a Python ``int`` to 64 bits, which declares ``0:N`` 64-bit on account of the literal alone
    and leaves the declaration disagreeing with every symbol instance the IR builds for that name.

    :param bounds: Range bounds, as strings or symbolic expressions; ``None`` bounds are skipped.
    :param symbols: Already-declared symbols, as a mapping from name to dtype.
    :return: The dtype to declare the iteration symbol with.
    """
    inferred = [_range_bound_type(b, symbols or {}) for b in bounds if b is not None]
    if not inferred:
        return symbolic.DEFAULT_SYMBOL_TYPE
    return dtypes.result_type_of(inferred[0], *inferred)


def _dispatch(tree, symbols, inferred_symbols):
    """Dispatcher function, dispatching tree type T to method _T."""
    try:
        tree = iter(tree)
        for t in tree:
            _dispatch(t, symbols, inferred_symbols)
    except TypeError:
        current_module = sys.modules[__name__]
        meth = getattr(current_module, "_" + tree.__class__.__name__)
        return meth(tree, symbols, inferred_symbols)


def _Module(tree, symbols, inferred_symbols):
    for stmt in tree.body:
        _dispatch(stmt, symbols, inferred_symbols)


def _Interactive(tree, symbols, inferred_symbols):
    for stmt in tree.body:
        _dispatch(stmt, symbols, inferred_symbols)


def _Expression(tree, symbols, inferred_symbols):
    return _dispatch(tree.body, symbols, inferred_symbols)


def _Expr(tree, symbols, inferred_symbols):
    return _dispatch(tree.value, symbols, inferred_symbols)


def _dispatch_lhs_tuple(targets, symbols, inferred_symbols):
    for target in targets:
        _dispatch(target, symbols, inferred_symbols)


def _Assign(t, symbols, inferred_symbols):
    # A chained assignment (``a = b = value``) assigns the value to the last target, then each target to the one
    # before it (as the C++ unparser emits it)
    if len(t.targets) > 1:
        _Assign(ast.Assign(targets=[t.targets[-1]], value=t.value), symbols, inferred_symbols)
        for target, source in zip(reversed(t.targets[:-1]), reversed(t.targets[1:])):
            _Assign(ast.Assign(targets=[target], value=source), symbols, inferred_symbols)
        return
    target = t.targets[0]
    if isinstance(target, ast.Tuple):
        if len(target.elts) > 1:
            _dispatch_lhs_tuple(target.elts, symbols, inferred_symbols)
        target = target.elts[0]

    if (
        not isinstance(target, (ast.Subscript, ast.Attribute))
        and not target.id in symbols
        and not target.id in inferred_symbols
    ):
        # the target is not already defined: we should try to infer the type looking at the value
        inferred_type = _dispatch(t.value, symbols, inferred_symbols)
        inferred_symbols[target.id] = inferred_type

    inferred_type = _dispatch(target, symbols, inferred_symbols)
    _dispatch(t.value, symbols, inferred_symbols)


def _AugAssign(t, symbols, inferred_symbols):
    _dispatch(t.target, symbols, inferred_symbols)
    # Operations that require a function call
    if t.op.__class__.__name__ in _funcops:
        separator, func = _funcops[t.op.__class__.__name__]
        if not t.target.id in symbols and not t.target.id in inferred_symbols:
            _dispatch(t.target, symbols, inferred_symbols)
            inferred_type = _dispatch(t.value, symbols, inferred_symbols)
            inferred_symbols[t.target.id] = inferred_type
    elif not t.target.id in symbols and not t.target.id in inferred_symbols:
        inferred_type = _dispatch(t.value, symbols, inferred_symbols)
        inferred_symbols[t.target.id] = inferred_type


def _AnnAssign(t, symbols, inferred_symbols):
    if isinstance(t.target, ast.Tuple):
        if len(t.target.elts) > 1:
            _dispatch_lhs_tuple(t.target.elts, symbols, inferred_symbols)
        else:
            target = t.target.elts[0]
    else:
        target = t.target

    # Assignment of the form x: int = 0 is converted to int x = (int)0;
    if not target.id in symbols and not target.id in inferred_symbols:
        # get the type indicated into the annotation
        inferred_type = _infer_dtype(t.annotation)
        if not inferred_type:
            inferred_type = _dispatch(t.annotation, symbols, inferred_symbols)
        inferred_symbols[target.id] = inferred_type

        _dispatch(t.annotation, symbols, inferred_symbols)

    _dispatch(t.target, symbols, inferred_symbols)

    if t.value:
        _dispatch(t.annotation, symbols, inferred_symbols)
        _dispatch(t.value, symbols, inferred_symbols)


def _Return(t, symbols, inferred_symbols):
    if t.value:
        _dispatch(t.value, symbols, inferred_symbols)


def _generic_FunctionDef(t, symbols, inferred_symbols):
    for deco in t.decorator_list:
        _dispatch(deco, symbols, inferred_symbols)

    if getattr(t, "returns", False):
        # A ``-> None`` annotation has no type to infer.
        if not (isinstance(t.returns, ast.Constant) and t.returns.value is None):
            _dispatch(t.returns, symbols, inferred_symbols)

    _dispatch(t.args, symbols, inferred_symbols)
    _dispatch(t.body, symbols, inferred_symbols)


def _FunctionDef(t, symbols, inferred_symbols):
    _generic_FunctionDef(t, symbols, inferred_symbols)


def _AsyncFunctionDef(t, symbols, inferred_symbols):
    _generic_FunctionDef(t, symbols, inferred_symbols)


def _generic_For(t, symbols, inferred_symbols):
    if isinstance(t.target, ast.Tuple):
        if len(t.target.elts) == 1:
            (elt,) = t.target.elts
            if elt.id not in symbols and elt not in inferred_symbols:
                inferred_type = _dispatch(elt, symbols, inferred_symbols)
                inferred_symbols[elt] = inferred_type
        else:
            for elt in t.target.elts:
                if elt.id not in symbols and elt not in inferred_symbols:
                    inferred_type = _dispatch(elt, symbols, inferred_symbols)
                    inferred_symbols[elt] = inferred_type
    else:
        inferred_type = _dispatch(t.target, symbols, inferred_symbols)
        if t.target.id not in symbols and t.target.id not in inferred_symbols:
            inferred_symbols[t.target.id] = inferred_type

    _dispatch(t.iter, symbols, inferred_symbols)
    _dispatch(t.body, symbols, inferred_symbols)


def _For(t, symbols, inferred_symbols):
    _generic_For(t, symbols, inferred_symbols)


def _AsyncFor(t, symbols, inferred_symbols):
    _generic_For(t, symbols, inferred_symbols)


def _If(t, symbols, inferred_symbols):
    _dispatch(t.test, symbols, inferred_symbols)
    _dispatch(t.body, symbols, inferred_symbols)

    while t.orelse and len(t.orelse) == 1 and isinstance(t.orelse[0], ast.If):
        t = t.orelse[0]
        _dispatch(t.test, symbols, inferred_symbols)
        _dispatch(t.body, symbols, inferred_symbols)

    # final else
    if t.orelse:
        _dispatch(t.orelse, symbols, inferred_symbols)


def _While(t, symbols, inferred_symbols):
    _dispatch(t.test, symbols, inferred_symbols)
    _dispatch(t.body, symbols, inferred_symbols)


def _Str(t, symbols, inferred_symbols):
    return dtypes.pointer(dtypes.int8)


def _is_str_constant(node: ast.AST) -> bool:
    # ``ast.Str`` was removed in Python 3.14; it matched a string ``ast.Constant``.
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _FormattedValue(t, symbols, inferred_symbols):
    # FormattedValue(expr value, int? conversion, expr? format_spec)
    _dispatch(t.value, symbols, inferred_symbols)

    if t.format_spec is not None:
        if not _is_str_constant(t.format_spec):
            _dispatch(t.format_spec, symbols, inferred_symbols)


def _JoinedStr(t, symbols, inferred_symbols):
    for value in t.values:
        if not _is_str_constant(value):
            _dispatch(value, symbols, inferred_symbols)
    return dtypes.pointer(dtypes.int8)


def _Name(t, symbols, inferred_symbols):
    if t.id in _py2c_reserved:
        value = _py2c_reserved_values.get(t.id)
        return None if value is None else dtypes.typeclass(type(value))
    else:
        # check if this name is a python type, it is in defined_symbols or in local symbols.
        # If yes, take the type
        inferred_type = None

        # if this is a statement generated from a tasklet with a dynamic memlet, it could have a leading * (pointer)
        t_id = t.id.removeprefix("*")
        # Code generation also replaces subscripts of connectors with names of the form "a[i]"; an access typed by its
        # own text (an inlined connector) is looked up whole
        subscripted = t_id.endswith("]") and t_id not in symbols and t_id.split("[", 1)[0] in symbols
        if subscripted:
            t_id = t_id.split("[", 1)[0]
        if t_id.strip("()") in _py2c_typeconversion and not subscripted:
            inferred_type = _py2c_typeconversion[t_id.strip("()")]
        elif t_id in symbols:
            # defined symbols could have dtypes, in case convert it to typeclass
            inferred_type = symbols[t_id]
            if isinstance(inferred_type, np.dtype):
                inferred_type = dtypes.typeclass(inferred_type.type)
            elif isinstance(inferred_type, symbolic.symbol):
                inferred_type = inferred_type.declaration.dtype
            elif isinstance(inferred_type, data.Data):
                inferred_type = inferred_type.dtype
            if subscripted and isinstance(inferred_type, dtypes.pointer):
                inferred_type = inferred_type.base_type
        elif t_id in inferred_symbols:
            inferred_type = inferred_symbols[t_id]
        return inferred_type


def _NameConstant(t, symbols, inferred_symbols):
    return dtypes.result_type_of(dtypes.typeclass(type(t.value)), dtypes.typeclass(np.min_scalar_type(t.value).name))


def _Constant(t, symbols, inferred_symbols):
    # String value
    if isinstance(t.value, (str, bytes)):
        return dtypes.pointer(dtypes.int8)

    # Numeric value
    return dtypes.result_type_of(dtypes.typeclass(type(t.value)), dtypes.typeclass(np.min_scalar_type(t.value).name))


def _Num(t, symbols, inferred_symbols):
    # ``ast.Num`` was removed in Python 3.14; treat like an ``ast.Constant``.
    value = getattr(t, "value", getattr(t, "n", None))
    return dtypes.result_type_of(dtypes.typeclass(type(value)), dtypes.typeclass(np.min_scalar_type(value).name))


def _IfExp(t, symbols, inferred_symbols):
    _dispatch(t.test, symbols, inferred_symbols)
    type_body = _dispatch(t.body, symbols, inferred_symbols)
    type_orelse = _dispatch(t.orelse, symbols, inferred_symbols)
    return dtypes.result_type_of(type_body, type_orelse)


def _Tuple(t, symbols, inferred_symbols):
    for elt in t.elts:
        _dispatch(elt, symbols, inferred_symbols)


def _UnaryOp(t, symbols, inferred_symbols):
    return _dispatch(t.operand, symbols, inferred_symbols)


def _BinOp(t, symbols, inferred_symbols):
    # Operations that require a function call
    if t.op.__class__.__name__ in _funcops:
        separator, func = _funcops[t.op.__class__.__name__]

        # get the type of left and right operands for type inference
        type_left = _dispatch(t.left, symbols, inferred_symbols)
        type_right = _dispatch(t.right, symbols, inferred_symbols)
        # infer type and returns
        return dtypes.result_type_of(type_left, type_right)
    # Special case for integer power
    elif t.op.__class__.__name__ == "Pow":
        if isinstance(t.right, ast.Constant) and int(t.right.value) == t.right.value and t.right.value >= 0:
            if t.right.value != 0:
                type_left = _dispatch(t.left, symbols, inferred_symbols)
                for i in range(int(t.right.value) - 1):
                    _dispatch(t.left, symbols, inferred_symbols)
            return dtypes.result_type_of(type_left, dtypes.typeclass(np.uint32))
        else:
            type_left = _dispatch(t.left, symbols, inferred_symbols)
            type_right = _dispatch(t.right, symbols, inferred_symbols)
            return dtypes.result_type_of(type_left, type_right)
    else:
        # get left and right types for type inference
        type_left = _dispatch(t.left, symbols, inferred_symbols)
        type_right = _dispatch(t.right, symbols, inferred_symbols)
        return dtypes.result_type_of(type_left, type_right)


def _Compare(t, symbols, inferred_symbols):
    # If any vector occurs in the comparision, the inferred type is a bool vector
    inf_type = _dispatch(t.left, symbols, inferred_symbols)
    vec_len = None
    if isinstance(inf_type, dtypes.vector):
        vec_len = inf_type.veclen
    for o, e in zip(t.ops, t.comparators):
        if o.__class__.__name__ not in _cmpops:
            continue
        if isinstance(e, ast.Constant) and e.value is None:
            continue
        inf_type = _dispatch(e, symbols, inferred_symbols)
        if isinstance(inf_type, dtypes.vector):
            # Make sure all occuring vectors are of same size
            if vec_len is not None and vec_len != inf_type.veclen:
                raise SyntaxError("Inconsistent vector lengths in Compare")
            vec_len = inf_type.veclen
    return dtypes.vector(dace.bool, vec_len) if vec_len is not None else dtypes.bool


def _BoolOp(t, symbols, inferred_symbols):
    # If any vector occurs in the bool op, the inferred type is also a bool vector
    vec_len = None
    for v in t.values:
        inf_type = _dispatch(v, symbols, inferred_symbols)
        if isinstance(inf_type, dtypes.vector):
            # Make sure all occuring vectors are of same size
            if vec_len is not None and vec_len != inf_type.veclen:
                raise SyntaxError("Inconsistent vector lengths in BoolOp")
            vec_len = inf_type.veclen
    return dtypes.vector(dace.bool, vec_len) if vec_len is not None else dtypes.bool


def _infer_dtype(t: ast.Name | ast.Attribute):
    name = dace.frontend.python.astutils.rname(t)
    # Python (``dace.float64``) or, in code that is already translated to C++, C++ (``dace::float64``) qualified names
    dtype_str = name.rsplit(".", 1)[-1].rsplit("::", 1)[-1]

    dtype = getattr(dtypes, dtype_str, False)
    if isinstance(dtype, dtypes.typeclass):
        return dtype
    if isinstance(dtype, np.dtype):
        return dtypes.typeclass(dtype.type)

    # C / numpy dtype aliases that are not attributes of ``dtypes`` (``double``,
    # ``single``, ``short``, ...) still name a concrete type. ``typeclass`` resolves
    # them and raises for a non-dtype name (a math function like ``sqrt``), so a
    # cast call ``double(N)`` types as its target rather than falling to ``None``.
    try:
        return dtypes.typeclass(dtype_str)
    except (ValueError, KeyError, TypeError):
        return None


def _Attribute(t, symbols, inferred_symbols):
    inferred_type = _dispatch(t.value, symbols, inferred_symbols)
    if (
        isinstance(inferred_type, dtypes.pointer)
        and isinstance(inferred_type.base_type, dtypes.struct)
        and t.attr in inferred_type.base_type.fields
    ):
        return inferred_type.base_type.fields[t.attr]
    if isinstance(inferred_type, dtypes.typeclass) and inferred_type.is_complex() and t.attr in ("real", "imag"):
        # The real and imaginary parts of a complex number
        return dtypes.typeclass(np.finfo(inferred_type.type).dtype.type)
    return inferred_type


def _Call(t, symbols, inferred_symbols):
    inf_type = _dispatch(t.func, symbols, inferred_symbols)

    # Dispatch the arguments and determine their types
    arg_types = [_dispatch(e, symbols, inferred_symbols) for e in t.args]

    for e in t.keywords:
        _dispatch(e, symbols, inferred_symbols)

    # If the function symbol is known, always return the defined type
    if inf_type:
        return inf_type

    # A subscripted callee, e.g. a C++ template (``static_cast[double](x)``), has no name to look a type up by
    if isinstance(t.func, ast.Subscript):
        return None

    # In case of a typeless math function, determine the return type based on the arguments
    name = dace.frontend.python.astutils.rname(t)
    idx = name.rfind(".")
    if idx > -1:
        module = name[: name.rfind(".")]
    else:
        module = ""
    if module == "math":
        return dtypes.result_type_of(arg_types[0], *arg_types)

    # Check in known functions
    if name in KNOWN_FUNCTIONS:
        return KNOWN_FUNCTIONS[name](arg_types)

    # dtypes (dace.int32, np.float64) can be used as functions
    inf_type = _infer_dtype(t)
    if inf_type:
        return inf_type

    # In any other case simply return None
    return None


def _Subscript(t, symbols, inferred_symbols):
    value_type = _dispatch(t.value, symbols, inferred_symbols)
    slice_type = _dispatch(t.slice, symbols, inferred_symbols)

    if isinstance(slice_type, dtypes.pointer):
        raise SyntaxError("Invalid syntax (pointer given as slice)")

    # A slice as subscript (e.g. [0:N]) returns a pointer
    if isinstance(t.slice, ast.Slice):
        return value_type

    # A vector as subscript of a pointer returns a vector of the base type
    if isinstance(value_type, dtypes.pointer) and isinstance(slice_type, dtypes.vector):
        if not np.issubdtype(slice_type.type, np.integer):
            raise SyntaxError("Subscript must be some integer type")
        return dtypes.vector(value_type.base_type, slice_type.veclen)

    # Otherwise (some index as subscript) we return the base type
    if isinstance(value_type, dtypes.typeclass):
        return value_type.base_type

    return value_type


def _Index(t, symbols, inferred_symbols):
    return _dispatch(t.value, symbols, inferred_symbols)


def _Slice(t, symbols, inferred_symbols):
    if t.lower:
        _dispatch(t.lower, symbols, inferred_symbols)
    if t.upper:
        _dispatch(t.upper, symbols, inferred_symbols)
    if t.step:
        _dispatch(t.step, symbols, inferred_symbols)


def _ExtSlice(t, symbols, inferred_symbols):
    for d in t.dims:
        _dispatch(d, symbols, inferred_symbols)


# argument
def _arg(t, symbols, inferred_symbols):
    if t.annotation:
        # argument with annotation, we can derive the type
        inferred_type = _dispatch(t.annotation, symbols, inferred_symbols)
        inferred_symbols[t.arg] = inferred_type


# others
def _arguments(t, symbols, inferred_symbols):
    first = True
    # normal arguments
    defaults = [None] * (len(t.args) - len(t.defaults)) + t.defaults
    for a, d in zip(t.args, defaults):
        _dispatch(a, symbols, inferred_symbols)
        if d:
            _dispatch(d, symbols, inferred_symbols)

        # varargs, or bare '*' if no varargs but keyword-only arguments present
        if t.vararg or getattr(t, "kwonlyargs", False):
            raise SyntaxError("Invalid C++")

        # keyword-only arguments
        if getattr(t, "kwonlyargs", False):
            raise SyntaxError("Invalid C++")

        # kwargs
        if t.kwarg:
            raise SyntaxError("Invalid C++")


def _Lambda(t, symbols, inferred_symbols):
    _dispatch(t.args, symbols, inferred_symbols)
    _dispatch(t.body, symbols, inferred_symbols)


#####################################################
# Constructs that are not involved in type inference
#####################################################


def _Pass(t, symbols, inferred_symbols):
    pass


def _Break(t, symbols, inferred_symbols):
    pass


def _Continue(t, symbols, inferred_symbols):
    pass


def _Assert(t, symbols, inferred_symbols):
    # Nothing to infer
    pass


def _Print(t, symbols, inferred_symbols):
    # Nothing to infer
    pass


def _Raise(t, symbols, inferred_symbols):
    pass


def _Try(t, symbols, inferred_symbols):
    pass


def _TryExcept(t, symbols, inferred_symbols):
    pass


def _TryFinally(t, symbols, inferred_symbols):
    pass


def _ExceptHandler(t, symbols, inferred_symbols):
    pass


def _Bytes(t, symbols, inferred_symbols):
    pass


def _Ellipsis(t, symbols, inferred_symbols):
    pass


def _alias(t, symbols, inferred_symbols):
    pass


###########################################
# Invalid C/C++ will do not infer anything
##########################################


def _Import(t, symbols, inferred_symbols):
    # Nothing to infer
    pass


def _ImportFrom(t, symbols, inferred_symbols):
    # Nothing to infer
    pass


def _Delete(t, symbols, inferred_symbols):
    # Nothing to infer
    pass


def _Exec(t, symbols, inferred_symbols):
    # Nothing to infer
    pass


def _Global(t, symbols, inferred_symbols):
    # Nothing to infer
    pass


def _Nonlocal(t, symbols, inferred_symbols):
    # Nothing to infer
    pass


def _Yield(t, symbols, inferred_symbols):
    # Nothing to infer
    pass


def _YieldFrom(t, symbols, inferred_symbols):
    # Nothing to infer
    pass


def _ClassDef(t, symbols, inferred_symbols):
    pass


def _generic_With(t, symbols, inferred_symbols):
    pass


def _With(t, symbols, inferred_symbols):
    pass


def _AsyncWith(t, symbols, inferred_symbols):
    pass


def _Repr(t, symbols, inferred_symbols):
    pass


def _List(t, symbols, inferred_symbols):
    pass


def _ListComp(t, symbols, inferred_symbols):
    pass


def _GeneratorExp(t, symbols, inferred_symbols):
    pass


def _SetComp(t, symbols, inferred_symbols):
    pass


def _DictComp(t, symbols, inferred_symbols):
    pass


def _comprehension(t, symbols, inferred_symbols):
    pass


def _Set(t, symbols, inferred_symbols):
    pass


def _Dict(t, symbols, inferred_symbols):
    pass


def _Starred(t, symbols, inferred_symbols):
    pass


def _keyword(t, symbols, inferred_symbols):
    pass


def _withitem(t, symbols, inferred_symbols):
    pass


def _Await(t, symbols, inferred_symbols):
    pass
