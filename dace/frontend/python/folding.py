# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Records what preprocessing evaluates while it parses a program, so that a cached program is only used again if all of
these expressions still have the same value.

For example, the loop ``for w in weights`` over a global list is replaced by one copy of its body for each element, and
the condition ``if len(pending) > 0`` by one of its branches. Both depend on more than the constants in the final
program. Each such evaluation adds a :class:`FoldedValue` to the closure, whose *fingerprint* is part of the cache key.
Computing a fingerprint evaluates a short expression and compares types, lengths and identities. The contents of arrays
are never part of it, since programs refer to the memory of arrays.
"""

import ast
import builtins
import collections
import enum
import functools
import numbers
import sys
import types
from collections.abc import Callable, Hashable, Iterable, Iterator
from typing import Any

import numpy
import sympy

from dace.frontend.python import astutils

_MISSING = object()

#: Containers that programs can change
_CONTAINERS = (list, tuple, dict, set, frozenset, collections.deque)
_VIEWS = (type({}.keys()), type({}.values()), type({}.items()))

#: How many levels of containers within containers are compared by their elements
_MAX_DEPTH = 4

# ---- Fingerprints


class Identity:
    """Compares an object by identity. The object stays alive, so that no other one can have the same address."""

    __slots__ = ("value",)

    def __init__(self, value: Any) -> None:
        self.value = value

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Identity) and self.value is other.value

    def __hash__(self) -> int:
        return id(self.value)

    def __repr__(self) -> str:
        return f"<{type(self.value).__name__} at {id(self.value):#x}>"

    def __deepcopy__(self, memo: dict) -> "Identity":
        return self


def fingerprint(value: Any) -> Hashable:
    """
    Identifies a value that is a part of a program: numbers and strings by type and value, functions by their code, and
    other objects by identity, unless their class defines equality for objects that cannot change.
    """
    if value is None or isinstance(value, (bool, int, str, bytes)) and not isinstance(value, enum.Enum):
        return type(value), value
    if isinstance(value, (float, complex, numpy.generic)):
        return type(value), repr(value)  # ``0.0 == -0.0``, and NaN is not equal to itself
    if isinstance(value, types.FunctionType):
        return Identity(value), Identity(value.__code__)
    if isinstance(value, types.MethodType):  # Python creates a new object for each access
        return Identity(value.__self__), fingerprint(value.__func__)
    if isinstance(value, types.BuiltinFunctionType):
        owner = value.__self__
        return value.__name__, Identity(value if owner is None else owner)
    program = _program_of(value)
    if program is not None:  # Preprocessing copies programs
        return Identity(type(value)), fingerprint(program.f), Identity(program.methodobj)
    if type(value) is tuple:
        return tuple, tuple(map(fingerprint, value))
    if isinstance(value, ast.AST):  # The elements of ``*args``
        return type(value), ast.dump(value)
    if isinstance(value, (*_CONTAINERS, numpy.ndarray, types.ModuleType, type)):
        return Identity(value)
    if type(value).__eq__ is not object.__eq__:
        try:
            hash(value)
            return type(value), value
        except TypeError:
            pass
    return Identity(value)


def contents_fingerprint(value: Any, depth: int = 0) -> Hashable:
    """Like :func:`fingerprint`, but identifies lists and other containers by their elements."""
    if depth < _MAX_DEPTH and isinstance(value, (*_CONTAINERS, *_VIEWS)):
        elements = value.items() if isinstance(value, dict) else value
        return type(value), tuple(contents_fingerprint(each, depth + 1) for each in elements)
    return fingerprint(value)


def iterable_fingerprint(value: Any) -> Hashable:
    """Identifies the elements of an iterable, of which a program contains one copy of the loop each."""
    return contents_fingerprint(value if isinstance(value, (*_CONTAINERS, *_VIEWS)) else list(value))


def length_fingerprint(value: Any) -> Hashable:
    """Identifies a container by its type and length. Its elements are other entries of the cache key."""
    return (type(value), len(value)) if isinstance(value, _CONTAINERS) else fingerprint(value)


def truth_fingerprint(value: Any) -> Hashable:
    """Identifies the result of a condition."""
    return fingerprint(value) if isinstance(value, sympy.Basic) else bool(value)


def _program_of(value: Any) -> Any:
    from dace.frontend.python.parser import DaceProgram  # Avoid import loop

    return value if isinstance(value, DaceProgram) else None


# ---- Values that are looked up when a program is called


class Namespace:
    """The names that a function can use outside of its body, with their current values."""

    def __init__(
        self,
        function: types.FunctionType,
        values: dict[str, Any],
        parameters: Iterable[str],
        current: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        """
        :param function: The function.
        :param values: The values of all names when the program is parsed.
        :param parameters: The names of parameters, which hide global variables.
        :param current: Returns the current values of parameters that are compile-time constants, if the function is the
                        program itself. The caller of another function defines these values.
        """
        self.function = function
        self.values = values
        self.parameters = frozenset(parameters)
        self.current = current
        self.cells = dict(zip(function.__code__.co_freevars, function.__closure__ or ()))
        self.kept: dict[str, Any] = {}  #: Objects to which preprocessing gave a name
        self.imported: dict[str, Callable[[], Any]] = {}  #: Names that the function imports

    def __deepcopy__(self, memo: dict) -> "Namespace":
        return self

    def _source_of(self, name: str) -> tuple[Any, Any]:
        """Where the value of a name is stored: an object that identifies this place, and the key in it."""
        if name in self.kept:
            return self.kept, name
        if name in self.imported:
            return self.imported, name
        if name in self.parameters:
            return self.values, name
        if name in self.cells:
            return self.cells[name], None
        if name in self.function.__globals__:
            return self.function.__globals__, name
        if name in self.values:
            return self.values, name
        return (sys.modules, name) if name in sys.modules and not hasattr(builtins, name) else (builtins, name)

    def lookup(self, name: str, constants: dict[str, Any] | None = None) -> Any:
        """
        The current value of a name.

        :param constants: The compile-time arguments of the program.
        :raises KeyError: If the name is not defined.
        """
        if constants and name in constants and name not in self.kept:
            return constants[name]
        source, key = self._source_of(name)
        if source is self.imported:
            return source[key]()
        if source is self.values and name in self.parameters and self.current is not None:
            current = self.current()
            return current[name] if name in current else source[key]
        if isinstance(source, types.CellType):
            try:
                return source.cell_contents
            except ValueError:
                raise KeyError(name)
        if source is builtins:
            return vars(builtins)[name]
        return source[key]

    def evaluate(self, source: str, constants: dict[str, Any] | None = None) -> Any:
        """Evaluates an expression."""
        code, names = compile_expression(source)
        values = {}
        for name in names:
            try:
                values[name] = self.lookup(name, constants)
            except KeyError:
                pass  # Evaluation raises an error if the name is used
        return eval(code, values)

    def origin_of(self, source: str) -> Hashable:
        """Identifies where the names of an expression are stored."""
        return self.origin(compile_expression(source)[1])

    def origin(self, names: Iterable[str]) -> Hashable:
        """
        Identifies where names are stored. This is the same if the program is parsed again, and for all functions of one
        module.
        """
        result: list[Hashable] = []
        for name in names:
            source, key = self._source_of(name)
            if source is self.values and name in self.parameters and self.current is not None:
                result.append((name, "constant"))
            elif source is self.imported:
                result.append((name, "import", id(self.function.__code__)))
            elif source is self.values and name not in source:
                result.append((name, "parameter"))  # A parameter without a value when the program is parsed
            elif source is self.values or source is self.kept:
                result.append((name, "value", id(source[name])))
            else:
                result.append((name, id(source), key))
        return tuple(result)


@functools.lru_cache(maxsize=4096)
def compile_expression(source: str) -> tuple[types.CodeType, tuple[str, ...]]:
    """
    Compiles an expression.

    :return: The code, and the names that it uses.
    :raises SyntaxError: If the source code is not valid.
    """
    tree = ast.parse(source, mode="eval")
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    return compile(tree, f"<{source}>", "eval"), tuple(sorted(names))


class FoldedValue:
    """An expression that was evaluated when a program was parsed."""

    def __init__(self, source: str, namespace: Namespace, identify: Callable[[Any], Hashable] = fingerprint) -> None:
        """
        :param source: The source code of the expression.
        :param namespace: The names that it can use.
        :param identify: Computes the fingerprint of its value.
        :raises SyntaxError: If the source code is not valid.
        """
        self.source = source
        self.namespace = namespace
        self.identify = identify
        self.key = source, identify.__name__, namespace.origin_of(source)

    def __deepcopy__(self, memo: dict) -> "FoldedValue":
        return self

    def __repr__(self) -> str:
        return f"FoldedValue({self.source!r}, {self.identify.__name__})"

    def fingerprint(self, constants: dict[str, Any] | None = None) -> Hashable:
        """
        Identifies the current value.

        :param constants: The compile-time arguments of the program, if the expression belongs to it.
        """
        try:
            return self.identify(self.namespace.evaluate(self.source, constants))
        except Exception as error:  # The expression can run code of the user, such as properties
            return "error", type(error)


# ---- Expressions of a program


class _SourceRestorer(ast.NodeTransformer):
    """Replaces what preprocessing changed in an expression by the original source code."""

    def __init__(self, arrays: dict[str, str]) -> None:
        self.arrays = arrays

    def visit_Constant(self, node: ast.Constant) -> ast.expr:
        name = getattr(node, "qualname", None)
        if name is None or isinstance(node.value, (bool, int, float, complex, str, bytes, type(None))):
            return node  # The constant is another entry of the cache key
        if isinstance(getattr(node, "oldnode", None), ast.Call):  # A function, whose name is that of the entire call
            return node.oldnode.func
        return ast.parse(name, mode="eval").body

    def visit_Name(self, node: ast.Name) -> ast.expr:
        original = getattr(node, "oldnode", None)
        if original is not None:
            return original.func if isinstance(original, ast.Call) else original
        if node.id in self.arrays:
            return ast.parse(self.arrays[node.id], mode="eval").body
        return node


def original_source(node: ast.expr, arrays: dict[str, str]) -> str:
    """
    The source code of an expression, without the names and objects that preprocessing inserted.

    :param node: The expression, which is not modified.
    :param arrays: The expressions that refer to arrays of the closure, by the name of the array.
    :raises SyntaxError: If there is no such source code.
    """
    return astutils.unparse(_SourceRestorer(arrays).visit(astutils.copy_tree(node))).strip()


#: Built-in functions without side effects that do not run other code of the user than special methods
_PURE_BUILTINS = frozenset(
    {abs, all, any, callable, chr, divmod, getattr, hasattr, isinstance, issubclass, len, max, min, ord, pow, repr}
    | {round, sorted, sum}
)
_PURE_METHODS = frozenset(
    {"copy", "count", "difference", "get", "index", "intersection", "isdisjoint", "issubset", "issuperset", "items"}
    | {"keys", "symmetric_difference", "union", "values"}
)
_PURE_MODULES = ("dace", "math", "cmath", "numpy", "sympy", "operator", "enum")
_IMPURE_MODULES = ("numpy.random", "numpy.lib._npyio_impl", "numpy.lib.npyio")


def _is_pure(function: Any) -> bool:
    """Whether a function always returns the same result for the same arguments, and does nothing else."""
    if isinstance(function, numpy.ufunc):
        return True
    if isinstance(function, type):
        if function.__module__ == "builtins" or issubclass(function, (enum.Enum, numbers.Number, tuple, numpy.generic)):
            return True
        return _is_in_modules(function.__module__, _PURE_MODULES)
    if isinstance(function, types.BuiltinFunctionType) and not isinstance(
        function.__self__, (types.ModuleType, type(None))
    ):
        owner = function.__self__
        if isinstance(owner, _CONTAINERS):
            return function.__name__ in _PURE_METHODS
        return isinstance(owner, (str, bytes, numbers.Number, type, numpy.ndarray, numpy.generic))
    try:
        if function in _PURE_BUILTINS:
            return True
    except TypeError:  # Not hashable
        return False
    if _program_of(function) is not None:
        return False
    module = getattr(function, "__module__", None)
    if isinstance(function, types.FunctionType):  # Decorators copy the attribute
        module = function.__globals__.get("__name__", module)
    if module is None:
        module = getattr(type(function), "__module__", None)
    return _is_in_modules(module, _PURE_MODULES) and not _is_in_modules(module, _IMPURE_MODULES)


def _is_in_modules(name: Any, modules: Iterable[str]) -> bool:
    return isinstance(name, str) and any(name == each or name.startswith(f"{each}.") for each in modules)


def _calls(node: ast.AST) -> Iterator[ast.Call]:
    return (each for each in ast.walk(node) if isinstance(each, ast.Call))


_PATHS = (ast.Name, ast.Attribute, ast.Subscript)
#: Built-in functions that do not use special methods of their arguments
_INSPECTING_BUILTINS = (callable, getattr, hasattr, isinstance, issubclass, type)


def _calls_and_operands(node: ast.AST) -> tuple[list[ast.Call], list[ast.expr]]:
    """
    Finds the calls in an expression, and the operands of all operators that are not the result of another operator.

    :raises SyntaxError: If the expression contains ``await``, ``yield``, or an assignment.
    """
    calls: list[ast.Call] = []
    operands: list[ast.expr] = []
    for each in ast.walk(node):
        if isinstance(each, ast.Call):
            calls.append(each)
        elif isinstance(each, ast.BinOp):
            operands += [operand for operand in (each.left, each.right) if isinstance(operand, _PATHS)]
        elif isinstance(each, ast.UnaryOp):
            if isinstance(each.operand, _PATHS):
                operands.append(each.operand)
        elif isinstance(each, ast.BoolOp):
            operands += [operand for operand in each.values if isinstance(operand, _PATHS)]
        elif isinstance(each, ast.Compare):
            if not all(isinstance(op, (ast.Is, ast.IsNot)) for op in each.ops):
                operands += [operand for operand in (each.left, *each.comparators) if isinstance(operand, _PATHS)]
        elif isinstance(each, (ast.Await, ast.Yield, ast.YieldFrom, ast.NamedExpr)):
            raise SyntaxError
    return calls, operands


#: The special methods of operators and conditions
_OPERATOR_METHODS = frozenset(
    {f"__{prefix}{name}__" for prefix in ("", "r") for name in ("add", "sub", "mul", "matmul", "truediv", "floordiv")}
    | {f"__{prefix}{name}__" for prefix in ("", "r") for name in ("mod", "pow", "lshift", "rshift", "and", "or", "xor")}
    | {"__bool__", "__len__", "__neg__", "__pos__", "__invert__", "__contains__", "__iter__", "__getitem__"}
    | {"__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__"}
)


def has_special_methods(value: Any) -> bool:
    """Whether operators or conditions with an object run a method that the user wrote."""
    for cls in type(value).__mro__:
        if _is_in_modules(cls.__module__, ("builtins", "typing", *_PURE_MODULES)):
            continue
        for name in _OPERATOR_METHODS & vars(cls).keys():
            method = vars(cls)[name]
            # The module ``dataclasses`` creates methods without a source file
            if isinstance(method, types.FunctionType) and not method.__code__.co_filename.startswith("<"):
                return True
    return False


def evaluate_pure(node: ast.AST, values: dict[str, Any]) -> Any:
    """
    Like :func:`dace.frontend.python.astutils.evalnode`, but does not call functions that could have side effects or
    another result when the program runs.

    :param node: The expression.
    :param values: The values of names.
    :raises SyntaxError: If the expression cannot be evaluated.
    """
    owner = node
    while isinstance(owner, ast.Attribute):  # Most expressions are names and their attributes, which need no checks
        owner = owner.value
    if isinstance(node, ast.AST) and not isinstance(owner, (ast.Name, ast.Constant)):
        calls, operands = _calls_and_operands(node)
        for call in calls:
            # The function itself can be the result of a call, which is checked as well
            if next(_calls(call.func), None) is not None or not _is_pure(astutils.evalnode(call.func, values)):
                raise SyntaxError
            arguments = [*call.args, *(each.value for each in call.keywords)]
            if astutils.evalnode(call.func, values) not in _INSPECTING_BUILTINS:
                for argument in arguments:
                    if isinstance(argument, _PATHS) and has_special_methods(astutils.evalnode(argument, values)):
                        raise SyntaxError
        for operand in operands:
            if has_special_methods(astutils.evalnode(operand, values)):
                raise SyntaxError
    return astutils.evalnode(node, values)
