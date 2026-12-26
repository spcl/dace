# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Finds out from the source code of Python functions which attributes, global variables and arrays they use.

The analysis follows calls to other functions, and resolves expressions such as ``self.model.scale`` to the objects that
exist when a program is parsed. It never runs code of these objects. Anything that it does not understand makes a
function *opaque*, i.e., the function could change everything: functions without Python source code, calls of objects that
are only known at run time, and functions such as ``setattr`` and ``globals``.

Python can also run code implicitly, e.g., for operators, iteration and ``__getattr__``. This is not taken into account.
"""

import ast
import builtins
import collections
import contextlib
import functools
import inspect
import numbers
import sys
import types
import weakref
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy

from dace.frontend.python import astutils

#: Modules whose functions do not assign attributes or global variables that programs use
_LIBRARIES = (sys.stdlib_module_names | {"cupy", "dace", "mpi4py", "numpy", "scipy", "sympy", "torch"}) - {
    "ctypes",
    "gc",
    "importlib",
    "inspect",
    "runpy",
}

#: Modules whose functions never return an object that belongs to the program
_VALUE_LIBRARIES = _LIBRARIES - {
    "asyncio",
    "builtins",
    "collections",
    "concurrent",
    "contextlib",
    "copy",
    "functools",
    "itertools",
    "operator",
    "queue",
    "threading",
    "types",
    "weakref",
}

#: Functions that can access anything
_OPAQUE_FUNCTIONS = (setattr, delattr, globals, locals, vars, exec, eval, __import__)
_OPAQUE_METHODS = frozenset({"__setattr__", "__delattr__", "__setstate__", "__dict__"})

#: Built-in functions that return one of their arguments, or something that they contain
_SELECTING_FUNCTIONS = (enumerate, filter, iter, map, max, min, next, reversed, sorted, zip)

#: Built-in containers, and those of their methods that do not change them
CONTAINERS = (list, dict, set, collections.deque)
_READONLY_METHODS = frozenset(
    {"copy", "count", "difference", "get", "index", "intersection", "isdisjoint", "issubset", "issuperset", "items"}
    | {"keys", "symmetric_difference", "union", "values"}
)

#: Types of class members that can be accessed without running other code, apart from ``@dace.method``
_METHODS = (
    types.FunctionType,
    types.BuiltinFunctionType,
    types.MethodType,
    types.MethodDescriptorType,
    types.WrapperDescriptorType,
    types.ClassMethodDescriptorType,
    types.GetSetDescriptorType,
    types.MemberDescriptorType,
    staticmethod,
    classmethod,
)

#: Limits of the analysis. Whatever exceeds them is unknown.
_MAX_CANDIDATES = 256  #: Objects that one expression can refer to, such as the variable of a loop over a list
_MAX_CALLEES = 20000  #: Functions that one function can call


class _Marker:
    """A value without a known object."""

    def __init__(self, description: str) -> None:
        self.description = description

    def __repr__(self) -> str:
        return f"<{self.description}>"


#: An object that could be anything
UNKNOWN = _Marker("unknown object")
#: A number, array, file, or another object of a library, whose methods do not change the objects of a program
PLAIN = _Marker("value")
#: A function that is defined within the analyzed function, whose contents are part of the latter
_LOCAL_FUNCTION = _Marker("local function")
_MARKERS = (UNKNOWN, PLAIN, _LOCAL_FUNCTION)

_MISSING = object()


class _Instance:
    """An object that a function creates, so that the rest of the program does not know it."""

    def __init__(self, cls: type) -> None:
        self.cls = cls


class _Super:
    """The result of ``super()``."""

    def __init__(self, cls: type, owner: Any) -> None:
        self.cls = cls
        self.owner = owner


class _Contents(ast.expr):
    """The elements of an iterable, for the variable of a loop."""

    _fields = ("value",)

    def __init__(self, value: ast.expr | None = None) -> None:
        self.value = value


class _Entered(_Contents):
    """The variable of a ``with`` statement."""


@dataclass(frozen=True, eq=False)
class ReboundValue:
    """An attribute, a global variable, or an item of a container. Owners are compared by identity."""

    owner: Any  #: The object, the global variables of a module, the cell of a nonlocal variable, or the container
    #: The name of the attribute or global variable, the index of the item, or None for a cell and any item of a container
    name: str | int | None = None

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ReboundValue) and self.owner is other.owner and self.name == other.name

    def __hash__(self) -> int:
        return hash((id(self.owner), self.name))


#: Stands for all attributes and global variables, which opaque functions may assign
ANYTHING = ReboundValue(_Marker("anything"))

#: Stands for the index of an item in a container that changes, to find programs that use the entire container
SOME_ITEM = "[...]"


def _item_of(container: Any, index: str | int | None) -> ReboundValue:
    """An item of a container, or any item if the index is not known."""
    if isinstance(index, int) and index < 0 and isinstance(container, (list, tuple, collections.deque)):
        index += len(container)
    return ReboundValue(container, index)


def _member_of(owner: Any, name: str) -> ReboundValue:
    # Functions refer to the attributes of their module as global variables
    return ReboundValue(vars(owner) if isinstance(owner, types.ModuleType) else owner, name)


def is_array(value: Any) -> bool:
    """Like :func:`dace.dtypes.is_array`, but does not access attributes of the object, which could run other code."""
    if isinstance(value, (numpy.ndarray, numpy.generic)):
        return isinstance(value, numpy.ndarray)
    interfaces = ("__array_interface__", "__cuda_array_interface__", "data_ptr")
    return any(hasattr(type(value), name) for name in interfaces)


def _module_of(value: Any) -> str:
    if isinstance(value, types.FunctionType):  # Decorators copy ``__module__`` from the function that they wrap
        return str(value.__globals__.get("__name__", "")).partition(".")[0]
    module = value.__module__ if isinstance(value, type) else getattr(value, "__module__", None)
    return module.partition(".")[0] if isinstance(module, str) else ""


def _belongs_to_library(value: Any, libraries: frozenset[str] = _LIBRARIES) -> bool:
    """Whether an object is a function, class, module, or instance of a library."""
    if isinstance(value, types.ModuleType):
        return value.__name__.partition(".")[0] in libraries
    if isinstance(value, types.BuiltinFunctionType):  # Functions and bound methods
        owner = value.__self__
        if owner is None:
            return _module_of(value) in libraries
        return _belongs_to_library(owner, libraries)
    if isinstance(value, (types.MethodDescriptorType, types.WrapperDescriptorType)):
        return _module_of(value.__objclass__) in libraries
    if isinstance(value, types.MethodWrapperType):
        return True
    if isinstance(value, types.MethodType):
        return _belongs_to_library(value.__func__, libraries)
    if isinstance(value, (type, types.FunctionType, numpy.ufunc)):
        return isinstance(value, numpy.ufunc) or _module_of(value) in libraries
    return _module_of(type(value)) in libraries


@dataclass
class Source:
    """What the source code of a function contains, regardless of the objects that it refers to."""

    parameters: set[str] = field(default_factory=set)
    variadic: str | None = None  #: The name of the ``*args`` parameter
    #: Names that the function assigns, and the expressions that they can refer to. None is an unknown value.
    assigned: dict[str, list[ast.expr | None]] = field(default_factory=dict)
    #: The number of assignments to each name
    assignments: collections.Counter = field(default_factory=collections.Counter)
    outer_names: set[str] = field(default_factory=set)  #: Names in ``global`` and ``nonlocal`` statements

    @staticmethod
    def of(function: ast.FunctionDef, code: types.CodeType) -> "Source":
        result = Source()
        result.parameters = {node.arg for node in ast.walk(function.args) if isinstance(node, ast.arg)}
        result.variadic = function.args.vararg.arg if function.args.vararg is not None else None
        recorded: set[ast.Name] = set()
        for node in (each for statement in function.body for each in ast.walk(statement)):
            result._add_bindings(node, recorded)
            if isinstance(node, ast.Global):
                result.outer_names.update(node.names)
            elif isinstance(node, ast.Nonlocal):  # Nested functions can also assign variables of this function
                result.outer_names.update(name for name in node.names if name in code.co_freevars)
        for name in result.outer_names:
            result.assigned.pop(name, None)
        return result

    def _bind(self, target: ast.expr, value: ast.expr | None, recorded: set[ast.Name]) -> None:
        if isinstance(target, ast.Name):
            recorded.add(target)
            self.assigned.setdefault(target.id, []).append(value)
            self.assignments[target.id] += 1
        elif isinstance(target, (ast.Tuple, ast.List)):
            is_matching = isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == len(target.elts)
            if is_matching and not any(isinstance(each, ast.Starred) for each in (*value.elts, *target.elts)):
                for element, element_value in zip(target.elts, value.elts):
                    self._bind(element, element_value, recorded)
            else:
                for element in target.elts:
                    element = element.value if isinstance(element, ast.Starred) else element
                    self._bind(element, _Contents(value) if value is not None else None, recorded)

    def _bind_name(self, name: str, value: ast.expr | None) -> None:
        self.assigned.setdefault(name, []).append(value)
        self.assignments[name] += 1

    def _add_bindings(self, node: ast.AST, recorded: set[ast.Name]) -> None:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                self._bind(target, node.value, recorded)
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)):
            if node.value is not None:
                self._bind(node.target, node.value, recorded)
            elif isinstance(node.target, ast.Name):
                recorded.add(node.target)  # Only declares a type
        elif isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Name):
                self._bind(node.target, ast.BinOp(node.target, node.op, node.value), recorded)
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            self._bind(node.target, _Contents(node.iter), recorded)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    self._bind(item.optional_vars, _Entered(item.context_expr), recorded)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self._bind_name(node.name, ast.Constant(value=_LOCAL_FUNCTION))
        elif isinstance(node, ast.ClassDef):
            self._bind_name(node.name, None)
        elif isinstance(node, ast.arg):  # The parameters of nested functions
            self._bind_name(node.arg, None)
        elif isinstance(node, ast.ExceptHandler) and node.name is not None:
            self._bind_name(node.name, ast.Constant(value=PLAIN))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                module = sys.modules.get(alias.name if alias.asname else alias.name.partition(".")[0])
                value = ast.Constant(value=module) if module is not None else None
                self._bind_name(alias.asname or alias.name.partition(".")[0], value)
        elif isinstance(node, ast.ImportFrom):
            module = sys.modules.get(node.module) if node.level == 0 else None
            for alias in node.names:
                value = vars(module).get(alias.name, _MISSING) if module is not None else _MISSING
                self._bind_name(alias.asname or alias.name, ast.Constant(value) if value is not _MISSING else None)
        elif isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load) and node not in recorded:
            self._bind_name(node.id, None)


#: The syntax trees of functions, which are the same for all objects
_FUNCTIONS: "weakref.WeakKeyDictionary[types.CodeType, tuple[ast.FunctionDef, Source] | None]" = (
    weakref.WeakKeyDictionary()
)


def source_of(function: types.FunctionType) -> tuple[ast.FunctionDef, Source] | None:
    """The syntax tree of a function, or None if there is none."""
    code = function.__code__
    if code not in _FUNCTIONS:
        try:
            # The source code of a wrapper is not that of the function that it wraps
            own = types.FunctionType(code, function.__globals__, function.__name__, None, function.__closure__)
            tree = astutils.function_to_ast(own)[0].body[0]
            is_function = isinstance(tree, (ast.FunctionDef, ast.AsyncFunctionDef))
            _FUNCTIONS[code] = (tree, Source.of(tree, code)) if is_function else None
        except (TypeError, SyntaxError, OSError, IndexError, AttributeError):
            _FUNCTIONS[code] = None
    return _FUNCTIONS[code]


def static_attribute(owner: Any, name: str, default: Any = None) -> Any:
    """An attribute as it is stored in an object or its class. This does not run any other code."""
    result = _static_attribute(owner, name)
    return default if result is _MISSING else result


def _static_attribute(owner: Any, name: str) -> Any:
    try:
        return inspect.getattr_static(owner, name, _MISSING)
    except TypeError:
        return _MISSING


def _attribute(owner: Any, name: str) -> Any:
    """
    The value of an attribute, which is unknown if finding out could run other code. Properties, for example, can compute
    their value when they are used for the first time.
    """
    if isinstance(owner, _Marker):
        return PLAIN if owner is PLAIN else UNKNOWN
    if isinstance(owner, types.ModuleType):
        return vars(owner).get(name, UNKNOWN)
    if isinstance(owner, _Instance):
        static, receiver = _static_attribute(owner.cls, name), owner
    elif isinstance(owner, _Super):
        receiver = owner.owner
        classes = (receiver.cls if isinstance(receiver, _Instance) else type(receiver)).__mro__
        parents = classes[classes.index(owner.cls) + 1 :] if owner.cls in classes else ()
        static = next((vars(cls)[name] for cls in parents if name in vars(cls)), _MISSING)
    else:
        static, receiver = _static_attribute(owner, name), None
    if static is _MISSING:
        return PLAIN if receiver is None and _is_plain(owner) else UNKNOWN  # For example, ``(1).name`` raises an error
    if receiver is not None:
        if isinstance(static, types.FunctionType):
            return types.MethodType(static, receiver)
        if isinstance(static, staticmethod):
            return static.__func__
        return static if isinstance(static, (types.WrapperDescriptorType, types.MethodDescriptorType)) else UNKNOWN
    if not hasattr(type(static), "__get__"):
        return static
    if isinstance(static, _METHODS) or type(static).__module__ == "dace.frontend.python.interface":
        try:
            # In contrast to ``getattr``, this does not call ``__getattribute__`` of the class
            return static.__get__(None, owner) if isinstance(owner, type) else static.__get__(owner, type(owner))
        except (AttributeError, TypeError):  # For example, a slot without a value
            return UNKNOWN
    # Extension modules can have their own types of methods
    return PLAIN if not isinstance(owner, type) and _belongs_to_library(owner, _VALUE_LIBRARIES) else UNKNOWN


class Scope:
    """Finds the objects that the expressions of a function refer to."""

    def __init__(
        self,
        function: types.FunctionType,
        source: Source,
        values: dict[str, tuple[Any, ...]],
        analysis: "CallAnalysis",
        is_program: bool = False,
    ) -> None:
        """
        :param function: The function.
        :param source: What its source code contains.
        :param values: The objects that names can refer to, such as arguments. They precede global variables.
        :param analysis: The analysis that uses this scope.
        :param is_program: Whether this is the program that is parsed.
        """
        self.function = function
        self.globals = function.__globals__
        self.source = source
        self.values = values
        self.analysis = analysis
        self.is_program = is_program
        self.cells = dict(zip(function.__code__.co_freevars, function.__closure__ or ()))
        self._active: set[str] = set()

    def objects(self, node: ast.expr | None) -> tuple[Any, ...]:
        """All objects that an expression can refer to, which can include :data:`UNKNOWN` and :data:`PLAIN`."""
        if isinstance(node, ast.Constant):
            return (node.value,)
        if isinstance(node, ast.Name):
            return self._objects_of_name(node)
        if isinstance(node, ast.Attribute):
            result = [_attribute(owner, node.attr) for owner in self.objects(node.value)]
        elif isinstance(node, ast.Subscript):
            result = [value for owner in self.objects(node.value) for value in self._items(owner, node.slice)]
        elif isinstance(node, ast.IfExp):
            result = [*self.objects(node.body), *self.objects(node.orelse)]
        elif isinstance(node, ast.BoolOp):
            result = [value for each in node.values for value in self.objects(each)]
        elif isinstance(node, (ast.BinOp, ast.UnaryOp)):
            operands = [node.left, node.right] if isinstance(node, ast.BinOp) else [node.operand]
            values = [value for each in operands for value in self.objects(each)]
            result = [PLAIN if all(map(_is_plain, values)) else UNKNOWN]
        elif isinstance(node, (ast.Compare, ast.JoinedStr, ast.FormattedValue, ast.Slice)):
            result = [PLAIN]
        elif isinstance(node, ast.Lambda):
            result = [_LOCAL_FUNCTION]
        elif isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            result = [self._literal(node, [value for each in node.elts for value in self.objects(each)])]
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            result = [self._literal(node, self.objects(node.elt))]
        elif isinstance(node, (ast.Dict, ast.DictComp)):
            values = node.values if isinstance(node, ast.Dict) else [node.value]
            result = [self._literal(node, [value for each in values for value in self.objects(each)])]
        elif isinstance(node, ast.Starred):
            result = list(self.objects(node.value))
        elif isinstance(node, _Entered):
            result = [PLAIN if value is PLAIN else UNKNOWN for value in self.objects(node.value)]
        elif isinstance(node, _Contents):
            result = self._elements(node.value)
        elif isinstance(node, ast.Call):
            result = self._results(node)
        else:
            result = [UNKNOWN]
        if len(result) > _MAX_CANDIDATES:
            return (UNKNOWN,)
        return tuple({id(value): value for value in result}.values()) or (UNKNOWN,)

    def _objects_of_name(self, node: ast.Name) -> tuple[Any, ...]:
        original = getattr(node, "oldnode", None)  # Preprocessing renames functions that run in Python
        if original is not None:
            return self.objects(original.func if isinstance(original, ast.Call) else original)
        name = node.id
        if name in self.source.assigned:
            if name in self._active:
                return ()  # The other assignments define what ``x = x + 1`` can refer to
            self._active.add(name)
            try:
                values = [value for each in self.source.assigned[name] for value in self.objects(each)]
            finally:
                self._active.discard(name)
            if name in self.source.parameters:  # The function assigns its own parameter
                values += self.values.get(name, (UNKNOWN,))
            return tuple(values) if len(values) <= _MAX_CANDIDATES else (UNKNOWN,)
        if name in self.values:
            return self.values[name]
        if name in self.source.parameters:
            return (UNKNOWN,)
        if name in self.cells:
            try:
                return (self.cells[name].cell_contents,)
            except ValueError:  # Not assigned yet
                return (UNKNOWN,)
        for names in (self.globals, vars(builtins)):
            if name in names:
                return (names[name],)
        return (UNKNOWN,)

    def _literal(self, node: ast.expr, values: Iterable[Any]) -> list[Any]:
        """A list, tuple, or another container that the function creates. The same expression has the same object."""
        return self.analysis.literal(node, tuple(values))

    def _items(self, owner: Any, index: ast.expr) -> Iterable[Any]:
        if isinstance(owner, dict) or type(owner) in (list, tuple, collections.deque):
            if self.analysis.is_literal(owner):  # Only the possible elements are known
                return owner or (PLAIN,)
            position = self.constant_index(index)
            if position is None:  # Any of them
                return owner.values() if isinstance(owner, dict) else owner
            try:
                return (owner[position],)
            except (IndexError, KeyError, TypeError):
                return (UNKNOWN,)
        return (PLAIN if _is_plain(owner) else UNKNOWN,)

    def constant_index(self, index: ast.expr) -> int | str | None:
        """The value of an index if it is known, or None."""
        if isinstance(index, ast.UnaryOp) and isinstance(index.op, ast.USub):
            value = self.constant_index(index.operand)
            return -value if isinstance(value, int) else None
        values = self.objects(index)
        return values[0] if len(values) == 1 and isinstance(values[0], (int, str)) else None

    def _elements(self, node: ast.expr | None) -> list[Any]:
        """The objects in an iterable."""
        result: list[Any] = []
        for value in self.objects(node):
            if isinstance(value, dict):
                result += value.values()  # The keys are values that cannot change
            elif isinstance(value, (list, tuple, set, frozenset, collections.deque)):
                result += value
            else:
                result.append(PLAIN if _is_plain(value) else UNKNOWN)
        return result or [PLAIN]

    def _results(self, node: ast.Call) -> list[Any]:
        """The objects that a call can return."""
        from dace.frontend.python.parser import DaceProgram  # Avoid import loop

        if isinstance(node.func, ast.Name) and node.func.id == "super" and not node.args:
            cell, first = self.cells.get("__class__"), next(iter(self.values.values()), ())
            try:
                return [_Super(cell.cell_contents, value) for value in first] if cell is not None else [UNKNOWN]
            except ValueError:
                return [UNKNOWN]

        result: list[Any] = []
        for function in self.objects(node.func):
            if function is PLAIN or isinstance(function, DaceProgram):
                result.append(PLAIN)
            elif isinstance(function, _Marker):
                result.append(UNKNOWN)
            elif function is getattr:
                name = self.constant_index(node.args[1]) if len(node.args) == 2 else None
                owners = self.objects(node.args[0]) if isinstance(name, str) else ()
                result += [_attribute(owner, name) for owner in owners] or [UNKNOWN]
            elif any(function is each for each in _OPAQUE_FUNCTIONS):
                result.append(UNKNOWN)
            elif isinstance(function, type) and function in _FRESH_CONTAINERS:
                result.append(self._literal(node, [value for each in node.args for value in self._elements(each)]))
            elif any(function is each for each in _SELECTING_FUNCTIONS):
                values = [value for each in node.args for value in (*self._elements(each), *self.objects(each))]
                is_iterator = not any(function is each for each in (max, min, next))
                result += [self._literal(node, values)] if is_iterator else values
            elif isinstance(function, type) and not _belongs_to_library(function):
                result.append(self.analysis.instance(function))
            elif isinstance(function, types.BuiltinMethodType) and isinstance(function.__self__, CONTAINERS):
                owner = function.__self__  # For example, ``self.fields.values()`` or ``self.fields.get(name)``
                values = owner.values() if isinstance(owner, dict) else owner
                is_iterator = function.__name__ in ("copy", "items", "values")
                result += [self._literal(node, values)] if is_iterator else [*values, PLAIN]
            elif _belongs_to_library(function, _VALUE_LIBRARIES) or _is_plain_builtin(function):
                result.append(PLAIN)
            elif isinstance(function, types.FunctionType) and function.__globals__ is vars(contextlib):
                result.append(PLAIN)  # The result of a ``@contextlib.contextmanager``
            elif isinstance(function, (types.FunctionType, types.MethodType)):
                result += self.analysis.returned(function, node, self)
            else:
                result.append(UNKNOWN)
        return result

    def value_of_name(self, name: str) -> ReboundValue | None:
        """What an assignment to a variable outside of the function changes, or None for other names."""
        if name in self.source.assigned or name in self.source.parameters:
            return None
        if name in self.cells:
            return ReboundValue(self.cells[name])
        return ReboundValue(self.globals, name) if name in self.globals or name in self.source.outer_names else None


_FRESH_CONTAINERS = (list, tuple, set, frozenset, dict, collections.deque)


def _is_plain(value: Any) -> bool:
    """Whether operators, items, and methods of an object do not lead to objects of the program."""
    if value is None or value is PLAIN or isinstance(value, (numbers.Number, str, bytes, range, slice)):
        return True
    if isinstance(value, _Marker) or isinstance(value, (list, tuple, dict, set, frozenset, collections.deque)):
        return False
    return is_array(value) or _belongs_to_library(value, _VALUE_LIBRARIES)


def _is_plain_builtin(function: Any) -> bool:
    """Whether a built-in function or method returns a number, string, or another value of its own."""
    if isinstance(function, types.BuiltinFunctionType):
        owner = function.__self__
        return owner is builtins if isinstance(owner, types.ModuleType) else _is_plain(owner)
    if isinstance(function, type):
        return function.__module__ == "builtins" and function not in (object, type, super)
    return False


@dataclass(frozen=True)
class _Callee:
    """A function and the objects that its parameters refer to."""

    function: types.FunctionType
    values: dict[str, tuple[Any, ...]]

    def key(self) -> tuple:
        return id(self.function), tuple((name, *map(id, values)) for name, values in self.values.items())


@dataclass
class Uses:
    """What a part of a program assigns and reads. The values of the dictionary describe where it is assigned."""

    assigned: dict[ReboundValue, str] = field(default_factory=dict)
    read: set[ReboundValue] = field(default_factory=set)
    arrays: dict[int, Any] = field(default_factory=dict)  #: Arrays whose contents may be used, by their ``id``
    callees: list[_Callee] = field(default_factory=list)  #: Functions that are not part of the other fields

    def include(self, other: "Uses") -> None:
        """Adds everything but the called functions."""
        for value, place in other.assigned.items():
            self.assigned.setdefault(value, place)
        self.read |= other.read
        self.arrays |= other.arrays


class CallAnalysis:
    """
    Finds what functions assign and read, including the functions that they call.

    The results are only valid as long as the attributes of objects do not change, so that an instance can be used for all
    functions that are parsed for one program.
    """

    def __init__(self) -> None:
        # The callees are stored as well, which keeps the objects alive whose ``id`` is in the key
        self._uses: dict[tuple, tuple[_Callee, Uses]] = {}
        self._totals: dict[tuple, Uses] = {}
        self._instances: dict[type, _Instance] = {}
        self._literals: dict[tuple, tuple[ast.expr, tuple, Any]] = {}
        self._literal_ids: set[int] = set()
        self._returned: dict[tuple, tuple[_Callee, tuple[Any, ...]]] = {}

    # Objects that functions create. Using the same object each time ends the analysis of recursive functions.

    def instance(self, cls: type) -> _Instance:
        return self._instances.setdefault(cls, _Instance(cls))

    def literal(self, node: ast.expr, values: tuple[Any, ...]) -> list[Any]:
        key = id(node), *map(id, values)
        if key not in self._literals:
            result = list(values)
            self._literals[key] = node, values, result
            self._literal_ids.add(id(result))
        return self._literals[key][2]

    def is_literal(self, value: Any) -> bool:
        return id(value) in self._literal_ids

    def returned(self, function: Callable[..., Any], call: ast.Call, scope: Scope) -> tuple[Any, ...]:
        """The objects that a Python function can return."""
        receiver: tuple[Any, ...] = ()
        if isinstance(function, types.MethodType):
            receiver, function = (function.__self__,), function.__func__
        if not isinstance(function, types.FunctionType) or _belongs_to_library(function):
            return (UNKNOWN,)
        parsed = source_of(function)
        generators = inspect.CO_GENERATOR | inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR
        if parsed is None or function.__code__.co_flags & generators:
            return (UNKNOWN,)
        callee = self._bind(function, receiver, call, scope)
        key = callee.key()
        if key not in self._returned:
            self._returned[key] = callee, ()  # The other results define what a recursive function returns
            tree, source = parsed
            inner = Scope(function, source, callee.values, self)
            results = [value for each in _return_values(tree) for value in inner.objects(each)]
            self._returned[key] = callee, tuple(results) if len(results) <= _MAX_CANDIDATES else (UNKNOWN,)
        return self._returned[key][1]

    # Uses

    def uses(self, node: ast.AST, scope: Scope) -> Uses:
        """What the code in a syntax tree assigns, reads, and calls."""
        result = Uses()
        receivers: set[ast.expr] = set()
        updated: set[ast.expr] = set()
        for each in ast.walk(node) if not scope.is_program else self._walk_program(node, scope):
            if isinstance(each, ast.AugAssign):
                values = scope.objects(each.target)
                for value in values:
                    if isinstance(value, CONTAINERS) and not self.is_literal(value):
                        self._assign(ReboundValue(value), each, scope, result)
                if all(map(is_array, values)):
                    updated.add(each.target)  # ``self.array += 1`` changes the same array
                    result.arrays.update((id(value), value) for value in values)
            elif isinstance(each, ast.Call):
                self.add_call(each, scope, result)
                if isinstance(each.func, ast.Attribute):
                    receivers.add(each.func.value)
            elif isinstance(each, (ast.With, ast.AsyncWith)):
                for item in each.items:
                    self._add_context_manager(item.context_expr, scope, result)
            elif isinstance(each, (ast.Attribute, ast.Subscript, ast.Name)):
                if isinstance(each, ast.Subscript):
                    receivers.add(each.value)
                if isinstance(each.ctx, ast.Load):
                    # ``values.append`` and ``values[0]`` do not use all contents of ``values``
                    self.add_read(each, scope, result, contents=each not in receivers)
                elif each not in updated:
                    self._add_assignment(each, scope, result)
        return result

    def _walk_program(self, node: ast.AST, scope: Scope) -> Iterator[ast.AST]:
        """Like :func:`ast.walk`, without the calls that are evaluated when the program is parsed."""
        remaining = collections.deque([node])
        while remaining:
            each = remaining.popleft()
            if isinstance(each, ast.Call) and is_evaluated_when_parsing(each, scope):
                continue
            remaining.extend(ast.iter_child_nodes(each))
            yield each

    def total(self, uses: Uses) -> Uses:
        """Adds what all called functions assign and read."""
        result = Uses()
        result.include(uses)
        for callee in uses.callees:
            result.include(self._total_of_function(callee))
        return result

    def _total_of_function(self, function: _Callee) -> Uses:
        """What a function assigns and reads, including the functions that it calls, which can call each other."""
        key = function.key()
        result = self._totals.get(key)
        if result is not None:
            return result
        result = Uses()
        remaining, visited = [(key, function)], {key}
        while remaining:
            each, callee = remaining.pop()
            called = self._totals.get(each)
            if called is None:
                if each not in self._uses:
                    self._uses[each] = callee, self._uses_of_function(callee)
                called = self._uses[each][1]
            result.include(called)
            for other in called.callees:
                other_key = other.key()
                if other_key not in visited:
                    visited.add(other_key)
                    remaining.append((other_key, other))
            if len(visited) > _MAX_CALLEES:
                result.assigned.setdefault(ANYTHING, f'"{function.function.__qualname__}" calls too many functions')
                break
        self._totals[key] = result
        return result

    def _uses_of_function(self, callee: _Callee) -> Uses:
        function = callee.function
        parsed = source_of(function)
        if parsed is None:
            result = Uses()
            if not (function.__code__.co_filename.startswith("<") and function.__name__ == "__init__"):
                # Otherwise, the module ``dataclasses`` created the constructor, for example
                result.assigned[ANYTHING] = f'the source code of "{function.__qualname__}" is not available'
            return result
        tree, source = parsed
        body = ast.Module(body=tree.body, type_ignores=[])
        return self.uses(body, Scope(function, source, callee.values, self))

    def _assign(self, value: ReboundValue, node: ast.AST, scope: Scope, result: Uses) -> None:
        """Records an assignment, or that it is not known what the function assigns."""
        name, code = scope.function.__qualname__, ast.unparse(node).partition("\n")[0]
        if value == ANYTHING:
            place = f'"{code}" in "{name}" could change any of them'
        else:
            place = f'"{name}" assigns "{code}"'
        result.assigned.setdefault(value, place)

    def add_read(self, node: ast.expr, scope: Scope, result: Uses, contents: bool = True) -> None:
        """
        Adds what the last part of an attribute, subscript or name reads.

        :param node: The expression.
        :param scope: The scope of the expression.
        :param result: The object to modify.
        :param contents: Whether to include the contents of a list or another container that the expression refers to.
        """
        if contents:
            for value in scope.objects(node):
                if isinstance(value, CONTAINERS):
                    if not self.is_literal(value):
                        result.read |= {ReboundValue(value), ReboundValue(value, SOME_ITEM)}
                elif is_array(value):
                    result.arrays[id(value)] = value
        if isinstance(node, ast.Name):
            variable = scope.value_of_name(node.id)
            if variable is not None:
                result.read.add(variable)
        elif isinstance(node, ast.Subscript):
            index = scope.constant_index(node.slice)
            for owner in scope.objects(node.value):
                if isinstance(owner, CONTAINERS) and not self.is_literal(owner):
                    result.read |= {ReboundValue(owner), _item_of(owner, SOME_ITEM if index is None else index)}
                elif is_array(owner):
                    result.arrays[id(owner)] = owner
        elif isinstance(node, ast.Attribute):
            for owner in scope.objects(node.value):
                if isinstance(owner, (_Marker, _Super)):
                    continue
                if not isinstance(owner, _Instance):
                    result.read.add(_member_of(owner, node.attr))
                    # The value can also be an attribute of the class
                    classes = type(owner).__mro__
                    result.read.update(ReboundValue(cls, node.attr) for cls in classes if node.attr in vars(cls))
                if not scope.is_program and node.attr == "__dict__":
                    self._assign(ANYTHING, node, scope, result)
                self._add_descriptor(owner, node, "fget", scope, result)

    def _add_descriptor(self, owner: Any, node: ast.Attribute, kind: str, scope: Scope, result: Uses) -> None:
        """Adds the function that runs if a property or another descriptor is read (``fget``) or assigned (``fset``)."""
        if isinstance(owner, types.ModuleType):
            return
        cls = owner.cls if isinstance(owner, _Instance) else type(owner)
        static = static_attribute(cls, node.attr)
        if isinstance(static, property):
            function = static.fget if kind == "fget" else static.fset
        elif isinstance(static, functools.cached_property):
            function = static.func if kind == "fget" else None
        elif _belongs_to_library(cls):
            return  # Extension modules can have their own types of descriptors
        else:
            method = "__get__" if kind == "fget" else "__set__"
            is_known = isinstance(static, _METHODS) or _belongs_to_library(static)
            # The values of attributes in a program are looked up when it is parsed
            if hasattr(type(static), method) and not is_known and not scope.is_program:
                self._assign(ANYTHING, node, scope, result)
            return
        if isinstance(function, types.FunctionType):
            self._add_function(types.MethodType(function, owner), node, scope, result)

    def _add_assignment(self, node: ast.expr, scope: Scope, result: Uses) -> None:
        if isinstance(node, ast.Name):
            value = scope.value_of_name(node.id)
            if value is not None:
                self._assign(value, node, scope, result)
            return
        owners = scope.objects(node.value) if isinstance(node, (ast.Attribute, ast.Subscript)) else ()
        for owner in owners:
            if owner is UNKNOWN:
                if not scope.is_program:  # Programs compile assignments to local arrays
                    self._assign(ANYTHING, node, scope, result)
            elif isinstance(owner, _Marker) or isinstance(owner, _Instance) or self.is_literal(owner):
                if isinstance(owner, _Instance) and isinstance(node, ast.Attribute):
                    self._add_descriptor(owner, node, "fset", scope, result)
            elif isinstance(node, ast.Attribute):
                self._assign(_member_of(owner, node.attr), node, scope, result)
                self._add_descriptor(owner, node, "fset", scope, result)
                self._add_method(owner, "__setattr__", node, scope, result)
            elif is_array(owner):
                result.arrays[id(owner)] = owner  # Programs refer to its memory, and do not read it again
            else:
                self._assign(_item_of(owner, scope.constant_index(node.slice)), node, scope, result)
                self._assign(ReboundValue(owner, SOME_ITEM), node, scope, result)
                self._add_method(owner, "__setitem__", node, scope, result)

    def _add_method(self, owner: Any, name: str, node: ast.AST, scope: Scope, result: Uses) -> None:
        """Adds a special method that runs implicitly, if a class defines it in Python."""
        static = static_attribute(owner.cls if isinstance(owner, _Instance) else type(owner), name)
        if isinstance(static, types.FunctionType):
            self._add_function(types.MethodType(static, owner), node, scope, result)

    def _add_context_manager(self, node: ast.expr, scope: Scope, result: Uses) -> None:
        for value in scope.objects(node):
            if value is UNKNOWN:
                self._assign(ANYTHING, node, scope, result)
            elif not isinstance(value, _Marker) and not _belongs_to_library(value):
                for name in ("__enter__", "__exit__"):
                    self._add_method(value, name, node, scope, result)

    def add_call(self, node: ast.Call, scope: Scope, result: Uses) -> None:
        """Adds a call, without its arguments."""
        if hasattr(node.func, "rebound_value"):
            return  # The frontend added this call
        for function in scope.objects(node.func):
            self._add_function(function, node, scope, result)
        # The function can call the functions that it receives, and use the arrays
        for argument in (*node.args, *(keyword.value for keyword in node.keywords)):
            for value in scope.objects(argument):
                if isinstance(value, (types.FunctionType, types.MethodType)):
                    self._add_function(value, argument, scope, result)
                elif is_array(value):
                    result.arrays[id(value)] = value

    def _add_function(self, function: Any, node: ast.AST, scope: Scope, result: Uses) -> None:
        """
        Adds what runs if an object is called.

        :param function: The object.
        :param node: The call, or another expression that runs the function.
        :param scope: The scope of the expression.
        :param result: The object to modify.
        """
        from dace.frontend.python.parser import DaceProgram  # Avoid import loop

        call = node if isinstance(node, ast.Call) else None
        if isinstance(function, _Marker):
            if function is UNKNOWN:
                self._assign(ANYTHING, node, scope, result)
            return
        if any(function is each for each in _OPAQUE_FUNCTIONS):
            self._assign(ANYTHING, node, scope, result)
            return
        if isinstance(function, functools.partial):
            self._add_function(function.func, node.func if call is not None else node, scope, result)
            return
        if isinstance(function, functools._lru_cache_wrapper):
            function = function.__wrapped__

        receiver: tuple[Any, ...] = ()
        if isinstance(function, DaceProgram):
            receiver = () if function.methodobj is None else (function.methodobj,)
            function = function.f
        elif isinstance(function, type):
            constructor = static_attribute(function, "__init__")
            if _belongs_to_library(function) or not isinstance(constructor, types.FunctionType):
                return
            receiver, function = (self.instance(function),), constructor
        if isinstance(function, types.MethodType):
            receiver, function = (function.__self__,), function.__func__
        if isinstance(function, types.FunctionType):
            if not _belongs_to_library(function):
                result.callees.append(self._bind(function, receiver, call, scope))
                return
            # Decorators of the standard library, such as ``contextlib.contextmanager`` and ``functools.singledispatch``
            registered = vars(function).get("registry", {})
            wrapped = [vars(function).get("__wrapped__"), *(registered.values() if registered else ())]
            for each in wrapped:
                if isinstance(each, types.FunctionType):
                    each = types.MethodType(each, receiver[0]) if receiver else each
                    self._add_function(each, node, scope, result)
            return

        if isinstance(function, types.BuiltinMethodType) and isinstance(function.__self__, CONTAINERS):
            if function.__name__ not in _READONLY_METHODS and not self.is_literal(function.__self__):
                self._assign(ReboundValue(function.__self__), node, scope, result)
        elif getattr(function, "__name__", None) in _OPAQUE_METHODS:  # For example, ``object.__setattr__``
            self._assign(ANYTHING, node, scope, result)
        elif not _belongs_to_library(function) and static_attribute(type(function), "__sdfg__") is None:
            method = _attribute(function, "__call__")
            if isinstance(method, (types.MethodType, DaceProgram)):
                self._add_function(method, node, scope, result)
            else:
                self._assign(ANYTHING, node, scope, result)

    def _bind(
        self, function: types.FunctionType, receiver: tuple[Any, ...], call: ast.Call | None, scope: Scope
    ) -> _Callee:
        """Finds the objects that the parameters of a called function refer to."""
        code = function.__code__
        positional = code.co_varnames[: code.co_argcount]
        names = code.co_varnames[: code.co_argcount + code.co_kwonlyargcount]
        defaults = function.__defaults__ or ()
        values: dict[str, tuple[Any, ...]] = {}
        given = [receiver] if receiver else []
        is_complete = call is not None
        for argument in call.args if call is not None else ():
            if isinstance(argument, ast.Starred):
                forwarded = scope.analysis.variadic_arguments(scope, argument.value)
                if forwarded is None:
                    is_complete = False
                    break
                given += forwarded
            else:
                given.append(scope.objects(argument))
        values.update(zip(positional, given))
        if code.co_flags & inspect.CO_VARARGS and is_complete:
            name = code.co_varnames[code.co_argcount + code.co_kwonlyargcount]
            values[name] = (_Variadic.of(self, given[len(positional) :]),)
        for keyword in call.keywords if call is not None else ():
            if keyword.arg is None:
                is_complete = False
            elif keyword.arg in names:
                values[keyword.arg] = scope.objects(keyword.value)
        if is_complete:
            omitted = dict(zip(positional[len(positional) - len(defaults) :], defaults))
            omitted.update(function.__kwdefaults__ or {})
            for name, value in omitted.items():
                values.setdefault(name, (value,))
        return _Callee(function, values)

    def variadic_arguments(self, scope: Scope, node: ast.expr) -> "list[tuple[Any, ...]] | None":
        """The arguments that a function passes on as ``*args``, or None if they are not known."""
        if isinstance(node, ast.Name) and node.id == scope.source.variadic and node.id not in scope.source.assigned:
            values = scope.values.get(node.id, ())
            if len(values) == 1 and isinstance(values[0], _Variadic):
                return values[0].arguments
        return None


class _Variadic(tuple):
    """The value of ``*args``: all objects in it, and those of each argument."""

    arguments: list[tuple[Any, ...]]

    @staticmethod
    def of(analysis: CallAnalysis, arguments: list[tuple[Any, ...]]) -> "_Variadic":
        key = "variadic", *(tuple(map(id, each)) for each in arguments)
        if key not in analysis._literals:
            result = _Variadic(value for each in arguments for value in each)
            result.arguments = arguments
            analysis._literals[key] = None, tuple(arguments), result
        return analysis._literals[key][2]


def is_evaluated_when_parsing(node: ast.Call, scope: Scope) -> bool:
    """Whether a call in a program is replaced by its result, because the user asks for it."""
    from dace.frontend.python.interface import in_program, inline, is_always_inline  # Avoid import loop

    functions = scope.objects(node.func)
    return any(function is inline or function is in_program or is_always_inline(function) for function in functions)


def _return_values(function: ast.FunctionDef) -> list[ast.expr]:
    """The expressions in the ``return`` statements of a function, without those of nested functions."""
    result: list[ast.expr] = []
    remaining: list[ast.AST] = list(function.body)
    while remaining:
        node = remaining.pop()
        if isinstance(node, ast.Return) and node.value is not None:
            result.append(node.value)
        elif not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            remaining += ast.iter_child_nodes(node)
    return result or [ast.Constant(value=None)]
