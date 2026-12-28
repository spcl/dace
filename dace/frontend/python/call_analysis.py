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
import collections.abc
import contextlib
import functools
import inspect
import numbers
import sys
import types
import typing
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

#: Types whose values never change
_IMMUTABLE_TYPES = (bool, bytes, complex, float, int, range, slice, str)
#: Type hints of containers that do not change either, if their elements do not
_READONLY_CONTAINERS = (
    tuple,
    frozenset,
    typing.Optional,
    typing.Union,
    types.UnionType,
    collections.abc.Collection,
    collections.abc.Iterable,
    collections.abc.Iterator,
    collections.abc.Mapping,
    collections.abc.Sequence,
    collections.abc.Set,
)

#: Limits of the analysis. Whatever exceeds them is unknown.
_MAX_ROUNDS = 20  #: How often variables that depend on each other are evaluated
_MAX_DEPTH = 4  #: Objects that a function creates within other such objects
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
#: The result of an expression that raises an error, such as an element of None, so that the code around it never runs
NOTHING = _Marker("nothing")
#: An array that could be any of those that the program uses
SOME_ARRAY = _Marker("unknown array")
#: A lambda expression, or a function that is defined within a program. Its contents are part of the analyzed function.
_LOCAL_FUNCTION = _Marker("local function")
_MARKERS = (UNKNOWN, PLAIN, NOTHING, SOME_ARRAY, _LOCAL_FUNCTION)

_MISSING = object()


class _Instance:
    """
    An object that a function creates, so that the rest of the program does not know it. Its attributes can refer to
    objects of the program.
    """

    def __init__(self, cls: "type | _LocalClass", constructor: "_Callee | None" = None) -> None:
        self.cls = cls
        self.constructor = constructor  #: The function that initializes it, with its arguments
        self.depth = 0  #: How many objects are nested in it


class _LocalClass:
    """A class that is defined within an analyzed function."""

    def __init__(self, name: str, members: "dict[str, _LocalFunction]") -> None:
        self.name = name
        self.members = members


class _LocalFunction:
    """A function that is defined within an analyzed function, possibly as a method."""

    def __init__(
        self, function: types.FunctionType, captured: dict[str, tuple[Any, ...]], receiver: tuple[Any, ...] = ()
    ) -> None:
        self.function = function
        self.captured = captured  #: What the variables of the outer function can refer to
        self.receiver = receiver


class _Super:
    """The result of ``super()``."""

    def __init__(self, cls: type, owner: Any) -> None:
        self.cls = cls
        self.owner = owner


class _Definition(ast.expr):
    """The object that a ``def`` or ``class`` statement creates."""

    _fields = ("definition",)

    def __init__(self, definition: ast.stmt | None = None) -> None:
        self.definition = definition


class _Contents(ast.expr):
    """The elements of an iterable, for the variable of a loop."""

    _fields = ("value",)

    def __init__(self, value: ast.expr | None = None) -> None:
        self.value = value


class _Element(ast.expr):
    """The element at one position of a tuple or another container, for the assignment ``a, b = value``."""

    _fields = ("value",)

    def __init__(self, value: ast.expr | None = None, position: int = 0) -> None:
        self.value = value
        self.position = position


class _Row(list):
    """A tuple that a function creates. The objects that each of its elements can refer to are known."""

    def __init__(self, positions: Iterable[tuple[Any, ...]]) -> None:
        self.positions = list(positions)
        super().__init__(value for each in self.positions for value in each)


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
    return is_array_type(type(value))


def is_array_type(cls: type) -> bool:
    """Whether the objects of a class are arrays."""
    interfaces = ("__array_interface__", "__cuda_array_interface__", "data_ptr")
    return any(hasattr(cls, name) for name in interfaces)


def _module_of(value: Any) -> str:
    if isinstance(value, types.FunctionType):  # Decorators copy ``__module__`` from the function that they wrap
        return str(value.__globals__.get("__name__", "")).partition(".")[0]
    module = value.__module__ if isinstance(value, type) else getattr(value, "__module__", None)
    return module.partition(".")[0] if isinstance(module, str) else ""


def _belongs_to_library(value: Any, libraries: frozenset[str] = _LIBRARIES) -> bool:
    """Whether an object is a function, class, module, or instance of a library."""
    if isinstance(value, _Instance):
        return isinstance(value.cls, type) and _belongs_to_library(value.cls, libraries)
    if isinstance(value, (_LocalClass, _LocalFunction, _Super)):
        return False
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
    #: What is added to a list or another container after creating it, e.g., with ``values.append(x)``
    added: dict[str, list[ast.expr]] = field(default_factory=dict)
    hints: dict[str, ast.expr] = field(default_factory=dict)  #: The type hints of parameters
    #: What is assigned to an attribute, by the target of the assignment
    attribute_values: dict[ast.Attribute, ast.expr | None] = field(default_factory=dict)
    is_program: bool = False  #: Whether functions within this function are a part of it

    @staticmethod
    def of(function: ast.FunctionDef, code: types.CodeType, is_program: bool = True) -> "Source":
        """
        :param function: The syntax tree of the function.
        :param code: The compiled function.
        :param is_program: Whether this is a program, whose syntax tree can differ from the compiled function.
        """
        result = Source(is_program=is_program)
        result.parameters = {node.arg for node in ast.walk(function.args) if isinstance(node, ast.arg)}
        result.variadic = function.args.vararg.arg if function.args.vararg is not None else None
        parameters = (*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs)
        result.hints = {node.arg: node.annotation for node in parameters if node.annotation is not None}
        recorded: set[ast.Name] = set()
        for node in walk_function(function.body, is_program):
            result._add_bindings(node, recorded)
            result._add_contents(node)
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
        elif isinstance(target, ast.Attribute):
            self.attribute_values[target] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            is_matching = isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == len(target.elts)
            if is_matching and not any(isinstance(each, ast.Starred) for each in (*value.elts, *target.elts)):
                for element, element_value in zip(target.elts, value.elts):
                    self._bind(element, element_value, recorded)
            else:
                is_starred = any(isinstance(each, ast.Starred) for each in target.elts)
                for position, element in enumerate(target.elts):
                    element = element.value if isinstance(element, ast.Starred) else element
                    part = _Contents(value) if is_starred else _Element(value, position)
                    self._bind(element, part if value is not None else None, recorded)

    def _add_contents(self, node: ast.AST) -> None:
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
        ):
            if node.func.attr in ("append", "appendleft", "add", "insert", "setdefault"):
                self.added.setdefault(node.func.value.id, []).extend(node.args)
            elif node.func.attr in ("extend", "extendleft", "update"):
                contents = [_Contents(each) for each in (*node.args, *(each.value for each in node.keywords))]
                self.added.setdefault(node.func.value.id, []).extend(contents)
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)) and node.value is not None:
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                    is_slice = isinstance(target.slice, ast.Slice)
                    self.added.setdefault(target.value.id, []).append(_Contents(node.value) if is_slice else node.value)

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
            elif isinstance(node.target, ast.Attribute):
                self._bind(node.target, ast.BinOp(astutils.as_load(node.target), node.op, node.value), recorded)
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            self._bind(node.target, _Contents(node.iter), recorded)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    self._bind(item.optional_vars, _Entered(item.context_expr), recorded)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not self.is_program:
                self._bind_name(node.name, _Definition(node))
                for each in ast.walk(node):
                    if isinstance(each, ast.Nonlocal):  # The inner function can assign any value
                        for name in each.names:
                            self._bind_name(name, None)
            else:
                is_function = not isinstance(node, ast.ClassDef)
                self._bind_name(node.name, ast.Constant(value=_LOCAL_FUNCTION) if is_function else None)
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


def walk_function(body: list[ast.stmt], is_program: bool) -> Iterator[ast.AST]:
    """
    Like :func:`ast.walk`, for the body of a function.

    :param body: The statements.
    :param is_program: Whether to include the bodies of functions and classes that are defined within the function.
    """
    remaining = collections.deque(body)
    while remaining:
        node = remaining.popleft()
        yield node
        if not is_program and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            remaining.extend(node.decorator_list)
            if isinstance(node, ast.ClassDef):
                remaining.extend((*node.bases, *node.keywords))
            else:
                remaining.extend(each for each in (*node.args.defaults, *node.args.kw_defaults) if each is not None)
        else:
            remaining.extend(ast.iter_child_nodes(node))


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
            _FUNCTIONS[code] = (tree, Source.of(tree, code, is_program=False)) if is_function else None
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
    if owner is SOME_ARRAY:
        return SOME_ARRAY if name in ("T", "data", "flat", "imag", "real") else PLAIN
    if isinstance(owner, (_Marker, _LocalFunction, _LocalClass)):
        return owner if owner in (NOTHING, PLAIN) else UNKNOWN
    if name == "__class__":
        return owner.cls if isinstance(owner, _Instance) else type(owner)
    if isinstance(owner, types.ModuleType):
        return vars(owner).get(name, UNKNOWN)
    if isinstance(owner, _Instance) and isinstance(owner.cls, _LocalClass):
        method = owner.cls.members.get(name)
        return UNKNOWN if method is None else _LocalFunction(method.function, method.captured, (owner,))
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
        # Reading an attribute that an object cannot have raises an error, for example ``(1).name``
        is_error = receiver is None and (_is_plain(owner) or type(owner) in (*_FRESH_CONTAINERS, _Row))
        return PLAIN if is_error else UNKNOWN
    if receiver is not None:
        if isinstance(static, types.FunctionType):
            return types.MethodType(static, receiver)
        if isinstance(static, staticmethod):
            return static.__func__
        return static if isinstance(static, (types.WrapperDescriptorType, types.MethodDescriptorType)) else UNKNOWN
    if not hasattr(type(static), "__get__"):
        return static
    if isinstance(static, functools._lru_cache_wrapper) and isinstance(static.__wrapped__, types.FunctionType):
        return static.__wrapped__ if isinstance(owner, type) else types.MethodType(static.__wrapped__, owner)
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
        self.is_unchanged = not is_program  #: Whether the syntax tree stays the same, so that results can be reused
        self._objects: dict[ast.expr | None, tuple[Any, ...]] = {}  #: Results of :meth:`objects`
        self.decorator_calls: dict[ast.expr, ast.Call] = {}  #: The calls of decorators of inner functions
        self._variables: dict[str, tuple[Any, ...]] = {}  #: Results of :meth:`_variable`
        # The state while evaluating variables: what is known so far, and which of them were already visited this time
        self._approximations: dict[str, tuple[Any, ...]] = {}
        self._visited: set[str] | None = None
        self._has_changed = False

    def objects(self, node: ast.expr | None) -> tuple[Any, ...]:
        """All objects that an expression can refer to, which can include :data:`UNKNOWN` and :data:`PLAIN`."""
        if not self.is_unchanged or self._visited is not None or isinstance(node, ast.Constant):
            return self._find_objects(node)
        if node not in self._objects:
            self._objects[node] = self._find_objects(node)
        return self._objects[node]

    @contextlib.contextmanager
    def unchanged(self) -> Iterator[None]:
        """Reuses results while the syntax tree does not change, which preprocessing of a program does otherwise."""
        previous, self.is_unchanged = self.is_unchanged, True
        try:
            yield
        finally:
            self.is_unchanged = previous
            if not previous:
                self._objects.clear()
                self._variables.clear()

    def _find_objects(self, node: ast.expr | None) -> tuple[Any, ...]:
        if isinstance(node, ast.Constant):
            return (node.value,)
        if isinstance(node, ast.Name):
            return self._objects_of_name(node)
        if isinstance(node, ast.Attribute):
            owners = self.objects(node.value)
            if self.is_program:  # Its attributes are evaluated later
                result = [self.analysis.stored_attribute(owner, node.attr) for owner in owners]
            else:
                result = [value for owner in owners for value in self.analysis.attribute(owner, node.attr)]
        elif isinstance(node, ast.Subscript):
            result = [value for owner in self.objects(node.value) for value in self._items(owner, node.slice)]
        elif isinstance(node, ast.IfExp):
            result = [*self.objects(node.body), *self.objects(node.orelse)]
        elif isinstance(node, ast.BoolOp):
            result = [value for each in node.values for value in self.objects(each)]
        elif isinstance(node, (ast.BinOp, ast.UnaryOp)):
            operands = [node.left, node.right] if isinstance(node, ast.BinOp) else [node.operand]
            values = [value for each in operands for value in self.objects(each)]
            if any(isinstance(value, (list, tuple)) for value in values):  # ``[x] * n`` or ``values + [x]``
                result = [self._literal(node, [element for each in operands for element in self._elements(each)])]
            else:
                result = [PLAIN if all(value is SOME_ARRAY or _is_plain(value) for value in values) else UNKNOWN]
        elif isinstance(node, (ast.Compare, ast.JoinedStr, ast.FormattedValue, ast.Slice)):
            result = [PLAIN]
        elif isinstance(node, ast.Lambda):
            result = [_LOCAL_FUNCTION]
        elif isinstance(node, ast.Tuple) and not any(isinstance(each, ast.Starred) for each in node.elts):
            result = [self._row(node, [self.objects(each) for each in node.elts])]
        elif isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            result = [self._literal(node, [value for each in node.elts for value in self.objects(each)])]
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            result = [self._literal(node, self.objects(node.elt))]
        elif isinstance(node, (ast.Dict, ast.DictComp)):
            values = [node.value] if isinstance(node, ast.DictComp) else node.values
            merged = (
                [node.values[i] for i, key in enumerate(node.keys) if key is None] if isinstance(node, ast.Dict) else []
            )
            contents = [value for each in values if each not in merged for value in self.objects(each)]
            contents += [value for each in merged for value in self._elements(each)]
            result = [self._literal(node, contents, is_dictionary=True)]
        elif isinstance(node, ast.Starred):
            result = list(self.objects(node.value))
        elif isinstance(node, _Entered):
            result = [PLAIN if value is PLAIN else UNKNOWN for value in self.objects(node.value)]
        elif isinstance(node, _Contents):
            result = self._elements(node.value)
        elif isinstance(node, _Element):
            result = self._element(node)
        elif isinstance(node, _Definition):
            result = self._definition(node.definition)
        elif isinstance(node, ast.Call):
            result = self._results(node)
        else:
            result = [UNKNOWN]
        if len(result) > _MAX_CANDIDATES:
            return (UNKNOWN,)
        # Nothing, if a variable has no value yet (see :meth:`_variable`)
        return tuple({id(value): value for value in result}.values())

    def _objects_of_name(self, node: ast.Name) -> tuple[Any, ...]:
        original = getattr(node, "oldnode", None)  # Preprocessing renames functions that run in Python
        if original is not None:
            return self.objects(original.func if isinstance(original, ast.Call) else original)
        name = node.id
        if name in self.source.assigned:
            return self._variable(name)
        if name in self.source.parameters:
            return self._parameter(name)
        if name in self.values:
            return self.values[name]
        if name in self.cells:
            try:
                return (self.cells[name].cell_contents,)
            except ValueError:  # Not assigned yet
                return (UNKNOWN,)
        for names in (self.globals, vars(builtins)):
            if name in names:
                return (names[name],)
        return (UNKNOWN,)

    def _variable(self, name: str) -> tuple[Any, ...]:
        """
        The objects that a variable of the function can refer to.

        Variables can depend on each other, also in cycles such as ``x = x.next``. All variables that are found on the way
        are evaluated again until none of them changes.
        """
        if name in self._variables:
            return self._variables[name]
        if self._visited is not None:  # Evaluating another variable
            if name not in self._visited:
                self._visited.add(name)
                self._evaluate(name)
            return self._approximations.get(name, ())

        self._approximations = {}
        try:
            for _ in range(_MAX_ROUNDS):
                self._visited, self._has_changed, additions = {name}, False, self.analysis.additions
                self._evaluate(name)
                if not self._has_changed and self.analysis.additions == additions:
                    break
            else:
                self._approximations = dict.fromkeys(self._approximations, (UNKNOWN,))
        finally:
            self._visited = None
        result = {each: values or (UNKNOWN,) for each, values in self._approximations.items()}
        if self.is_unchanged:
            self._variables.update(result)
        return result[name]

    def _evaluate(self, name: str) -> None:
        values = [value for each in self.source.assigned[name] for value in self.objects(each)]
        if name in self.source.parameters:  # The function assigns its own parameter
            values += self._parameter(name)
        self._add_contents(name, values)
        # Values are only added, so that the evaluation ends
        objects = {id(value): value for value in (*self._approximations.get(name, ()), *values)}
        if len(objects) > _MAX_CANDIDATES:
            objects = {id(UNKNOWN): UNKNOWN}
        self._has_changed |= objects.keys() != set(map(id, self._approximations.get(name, ())))
        self._approximations[name] = tuple(objects.values())

    def _parameter(self, name: str) -> tuple[Any, ...]:
        """The objects that a parameter can refer to. Python does not check type hints, so they are only a fallback."""
        values = self.values.get(name, (UNKNOWN,))
        if name in self.source.hints and any(value is UNKNOWN for value in values):
            hinted = self._object_of_type(self.source.hints[name])
            if hinted is not UNKNOWN:
                return tuple(hinted if value is UNKNOWN else value for value in values)
        return values

    def _object_of_type(self, hint: ast.expr) -> _Marker:
        """
        What is known about an object from its type hint: that it is an array, or a value that nothing can change, such as
        a string or a tuple of numbers. Everything else is unknown.
        """
        if isinstance(hint, ast.Constant):
            return self._object_of_evaluated_type(hint.value)
        if isinstance(hint, ast.BinOp) and isinstance(hint.op, ast.BitOr):
            return _any_type([self._object_of_type(hint.left), self._object_of_type(hint.right)])
        if isinstance(hint, (ast.Name, ast.Attribute)):
            values = self.objects(hint)
            return self._object_of_evaluated_type(values[0]) if len(values) == 1 else UNKNOWN
        if isinstance(hint, ast.Subscript):
            values = self.objects(hint.value)
            if len(values) != 1 or not _is_readonly_container(values[0]):
                return UNKNOWN
            arguments = hint.slice.elts if isinstance(hint.slice, ast.Tuple) else [hint.slice]
            return _any_type([self._object_of_type(each) for each in arguments])
        return UNKNOWN

    def _object_of_evaluated_type(self, hint: Any) -> _Marker:
        if hint is None or hint is type(None) or hint is Ellipsis:
            return PLAIN
        if isinstance(hint, typing.ForwardRef):
            hint = hint.__forward_arg__
        if isinstance(hint, str):
            try:
                return self._object_of_type(ast.parse(hint, mode="eval").body)
            except SyntaxError:
                return UNKNOWN
        if typing.get_origin(hint) is not None:
            is_known = _is_readonly_container(hint) and typing.get_args(hint)
            return (
                _any_type([self._object_of_evaluated_type(each) for each in typing.get_args(hint)])
                if is_known
                else UNKNOWN
            )
        if isinstance(hint, type):
            if hint in _IMMUTABLE_TYPES or issubclass(hint, numpy.generic):
                return PLAIN
            is_protocol = vars(hint).get("_is_protocol", False)  # Not other classes, which can have more attributes
            if (hint.__name__ == "ndarray" or is_protocol) and is_array_type(hint):
                return SOME_ARRAY
        return UNKNOWN

    def _add_contents(self, name: str, values: list[Any]) -> None:
        """Adds what the function puts into a container that it created."""
        added = self.source.added.get(name, ())
        containers = [value for value in values if self.analysis.is_literal(value)] if added else []
        if not containers:
            return
        elements = [value for each in added for value in self.objects(each)]
        for container in containers:
            self.analysis.add_elements(container, elements)

    def _definition(self, node: ast.stmt) -> list[Any]:
        """The function or class that a statement creates."""
        code = _nested_code(self.function.__code__, node)
        if code is None:
            return [UNKNOWN]
        if isinstance(node, ast.ClassDef):
            if node.decorator_list or node.keywords or any(self.objects(each) != (object,) for each in node.bases):
                return [UNKNOWN]
            members: dict[str, _LocalFunction] = {}
            for statement in node.body:
                if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    method_code = _nested_code(code, statement)
                    if method_code is None:
                        return [UNKNOWN]
                    functions = self._decorated(self._local_function(method_code), statement.decorator_list)
                    if len(functions) != 1 or not isinstance(functions[0], _LocalFunction):
                        return [UNKNOWN]
                    members[statement.name] = functions[0]
            return [self.analysis.local_class(code, node.name, members)]
        return self._decorated(self._local_function(code), node.decorator_list)

    def _local_function(self, code: types.CodeType) -> _LocalFunction:
        captured = {name: self.objects(ast.Name(name, ast.Load())) for name in code.co_freevars}
        return self.analysis.local_function(code, self.globals, captured)

    def _decorated(self, function: Any, decorators: list[ast.expr]) -> list[Any]:
        values = [function]
        for each in reversed(decorators):
            call = ast.Call(func=each, args=[ast.Constant(value) for value in values], keywords=[])
            self.decorator_calls[each] = call
            values = [
                value
                for decorator in self.objects(each)
                for value in (
                    self.analysis.returned(decorator, call, self)
                    if isinstance(decorator, (types.FunctionType, _LocalFunction))
                    else (UNKNOWN,)
                )
            ]
        return values

    def _literal(
        self, node: ast.expr, values: Iterable[Any], is_dictionary: bool = False
    ) -> list[Any] | dict[int, Any]:
        """
        A list, tuple, or another container that the function creates. The same expression has the same object. The keys
        of dictionaries are not known.
        """
        return self.analysis.literal(node, tuple({id(value): value for value in values}.values()), is_dictionary)

    def _row(self, node: ast.expr, positions: list[tuple[Any, ...]]) -> _Row:
        return self.analysis.row(node, positions)

    def _element(self, node: _Element) -> list[Any]:
        """The element at one position of a container."""
        result: list[Any] = []
        for value in self.objects(node.value):
            if isinstance(value, _Row):
                result += value.positions[node.position] if node.position < len(value.positions) else ()
            elif isinstance(value, (list, tuple)) and not self.analysis.is_literal(value):
                result += value[node.position : node.position + 1]
            else:
                result += self._elements(ast.Constant(value))
        return result

    def _items(self, owner: Any, index: ast.expr) -> Iterable[Any]:
        if isinstance(owner, _Row):
            position = self.constant_index(index)
            is_known = isinstance(position, int) and -len(owner.positions) <= position < len(owner.positions)
            return owner.positions[position] if is_known else owner
        if isinstance(owner, dict) or type(owner) in (list, tuple, collections.deque):
            if self.analysis.is_literal(owner):  # Only the possible elements are known
                return (owner.values() if isinstance(owner, dict) else owner) or (PLAIN,)
            position = self.constant_index(index)
            if position is None:  # Any of them
                return owner.values() if isinstance(owner, dict) else owner
            try:
                return (owner[position],)
            except (IndexError, KeyError, TypeError):
                return (UNKNOWN,)
        if owner is SOME_ARRAY or _is_plain(owner):
            return (owner if owner is SOME_ARRAY else PLAIN,)
        method = None if isinstance(owner, _Marker) else self.analysis.special_method(owner, "__getitem__")
        if method is None:
            cls = type(owner) if not isinstance(owner, (_Marker, _Instance, _Super)) else None
            is_error = cls is not None and _static_attribute(cls, "__getitem__") is _MISSING
            return (NOTHING if is_error else UNKNOWN,)
        call = ast.Call(func=ast.Constant(None), args=[index], keywords=[])
        return self.analysis.returned(method, call, self)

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
        values = self.objects(node)
        for value in values:
            if value is None or value is NOTHING:
                continue
            if isinstance(value, dict):
                result += value.values()  # The keys are values that cannot change
            elif isinstance(value, (list, tuple, set, frozenset, collections.deque)):
                result += value
            else:
                result.append(SOME_ARRAY if value is SOME_ARRAY else PLAIN if _is_plain(value) else UNKNOWN)
        return result or [NOTHING if values and all(value is None for value in values) else PLAIN]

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
            elif function is getattr and len(node.args) in (2, 3):
                names = [name for name in self.objects(node.args[1]) if name is not NOTHING]
                if not all(isinstance(name, str) for name in names):
                    return [UNKNOWN]
                for owner in self.objects(node.args[0]):
                    result += [value for name in names for value in self.analysis.attribute(owner, name)]
                if len(node.args) == 3:
                    result += self.objects(node.args[2])
                result = result or [NOTHING]
            elif any(function is each for each in _OPAQUE_FUNCTIONS):
                result.append(UNKNOWN)
            elif isinstance(function, type) and function in _FRESH_CONTAINERS:
                result.append(self._literal(node, [value for each in node.args for value in self._elements(each)]))
            elif (function is max or function is min) and len(node.args) > 1:
                result += [value for each in node.args for value in self.objects(each)]
            elif any(function is each for each in _SELECTING_FUNCTIONS):
                values = [value for each in node.args for value in (*self._elements(each), *self.objects(each))]
                if function in (enumerate, zip) and not any(isinstance(each, ast.Starred) for each in node.args):
                    positions = [tuple(self._elements(each)) for each in node.args]
                    positions = [(PLAIN,), positions[0]] if function is enumerate and positions else positions
                    result.append(self._literal(node, [self._row(node, positions)]))
                else:
                    is_iterator = function not in (max, min, next)
                    result += [self._literal(node, values)] if is_iterator else values
            elif isinstance(function, types.MethodWrapperType) and function.__name__ == "__getattribute__":
                names = self.objects(node.args[0]) if len(node.args) == 1 else (UNKNOWN,)
                names = [name for name in names if name is not NOTHING]
                if not all(isinstance(name, str) for name in names):
                    return [UNKNOWN]
                values = [value for name in names for value in self.analysis.attribute(function.__self__, name)]
                result += values or [NOTHING]
            elif isinstance(function, _LocalClass):
                result.append(self.analysis.construct(function, node, self)[0])
            elif isinstance(function, type) and not _belongs_to_library(function):
                result.append(self.analysis.construct(function, node, self)[0])
            elif isinstance(function, types.BuiltinMethodType) and isinstance(function.__self__, CONTAINERS):
                owner = function.__self__  # For example, ``self.fields.values()`` or ``self.fields.get(name)``
                values = owner.values() if isinstance(owner, dict) else owner
                if function.__name__ == "items" and isinstance(owner, dict):
                    values = [self._row(node, [(key,), (value,)]) for key, value in owner.items()]
                is_iterator = function.__name__ in ("copy", "items", "values")
                result += [self._literal(node, values)] if is_iterator else [*values, PLAIN]
            elif _belongs_to_library(function, _VALUE_LIBRARIES) or _is_plain_builtin(function):
                result.append(PLAIN)
            elif isinstance(function, types.FunctionType) and function.__globals__ is vars(contextlib):
                result.append(PLAIN)  # The result of a ``@contextlib.contextmanager``
            elif isinstance(function, (types.FunctionType, types.MethodType, _LocalFunction)):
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
    if (
        value is None
        or value is PLAIN
        or value is NOTHING
        or isinstance(value, (numbers.Number, str, bytes, range, slice))
    ):
        return True
    if isinstance(value, (_Marker, _Instance, _Super, _LocalClass, _LocalFunction)):
        return False
    if isinstance(value, (list, tuple, dict, set, frozenset, collections.deque)):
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
    any_array: bool = False  #: Whether other arrays may be used as well
    callees: list[_Callee] = field(default_factory=list)  #: Functions that are not part of the other fields

    def include(self, other: "Uses") -> None:
        """Adds everything but the called functions."""
        for value, place in other.assigned.items():
            self.assigned.setdefault(value, place)
        self.read |= other.read
        self.arrays |= other.arrays
        self.any_array |= other.any_array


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
        self._instances: dict[tuple, _Instance] = {}
        self._attributes: dict[tuple[int, str], tuple[Any, ...]] = {}
        #: Objects and their attributes, which are valid as long as this object is used
        self._stored: dict[tuple[int, str], tuple[Any, Any]] = {}
        self._outside: dict[tuple[int, str], dict[int, Any]] = {}
        self._local: dict[tuple, Any] = {}
        self._scopes: dict[tuple, Scope] = {}
        self._literals: dict[tuple, tuple[ast.expr, tuple, Any]] = {}
        self._creators: dict[int, ast.expr] = {}  #: The expressions that create containers, by the ``id`` of the latter
        self.additions = 0  #: The number of objects that were added to existing containers
        self._returned: dict[tuple, tuple[_Callee, tuple[Any, ...]]] = {}

    # Objects that functions create. Using the same object each time ends the analysis of recursive functions.

    def construct(self, cls: type | _LocalClass, call: ast.Call | None, scope: Scope) -> tuple[_Instance, Any]:
        """
        Creates an object of a class.

        :return: The object, and its constructor with its arguments, or None if it is not written in Python.
        """
        if isinstance(cls, _LocalClass):
            method = cls.members.get("__init__")
            constructor = _LocalFunction(method.function, method.captured) if method is not None else None
        else:
            constructor = static_attribute(cls, "__init__")
        if not isinstance(constructor, (types.FunctionType, _LocalFunction)):
            return self._instances.setdefault((id(cls),), _Instance(cls)), None
        # The object itself is the first argument
        callee = self._bind(constructor, (None,), call, scope)
        depth = max(
            (value.depth for values in callee.values.values() for value in values if _is_instance(value)), default=0
        )
        key = (id(cls), *callee.key()) if depth < _MAX_DEPTH else (id(cls), "nested")
        if key not in self._instances:
            instance = _Instance(cls, callee if depth < _MAX_DEPTH else None)
            instance.depth = depth + 1
            callee.values[callee.function.__code__.co_varnames[0]] = (instance,)
            self._instances[key] = instance
        instance = self._instances[key]
        return instance, instance.constructor or self._bind(constructor, (instance,), None, scope)

    def local_function(
        self, code: types.CodeType, global_values: dict[str, Any], captured: dict[str, tuple[Any, ...]]
    ) -> _LocalFunction:
        key = id(code), tuple((name, *map(id, values)) for name, values in captured.items())
        if key not in self._local:
            cells = tuple(types.CellType() for _ in code.co_freevars)
            function = types.FunctionType(code, global_values, code.co_name, None, cells)
            self._local[key] = _LocalFunction(function, captured)
        return self._local[key]

    def local_class(self, code: types.CodeType, name: str, members: dict[str, _LocalFunction]) -> _LocalClass:
        key = id(code), tuple((name, id(member)) for name, member in members.items())
        return self._local.setdefault(key, _LocalClass(name, members))

    def stored_attribute(self, owner: Any, name: str) -> Any:
        """
        Like :func:`_attribute`, but returns the same object each time. Python creates a new one for methods and values
        such as the shape of an array.
        """
        key = id(owner), name
        if key not in self._stored:
            self._stored[key] = owner, _attribute(owner, name)
        return self._stored[key][1]

    def attribute(self, owner: Any, name: str) -> tuple[Any, ...]:
        """The objects that an attribute can refer to, without running other code."""
        if isinstance(owner, (_Marker, _Super, _LocalFunction, _LocalClass, types.ModuleType)):
            return (self.stored_attribute(owner, name),)
        key = id(owner), name
        if isinstance(owner, _Instance) and key in self._attributes:
            return self._attributes[key]
        cls = owner.cls if isinstance(owner, _Instance) else type(owner)
        static = static_attribute(cls, name) if isinstance(cls, type) else None
        if isinstance(static, (property, functools.cached_property)) and not isinstance(owner, type):
            getter = static.fget if isinstance(static, property) else static.func
            if isinstance(getter, types.FunctionType) and not _belongs_to_library(cls):
                return self.returned(types.MethodType(getter, owner), None, None)
        value = self.stored_attribute(owner, name)
        if not isinstance(owner, _Instance) or value is not UNKNOWN:
            return (value,)
        self._attributes[key] = ()  # The other assignments define the value of ``self.x = self.x + 1``
        values = self._assigned_attribute(owner, name)
        if static is not None and not hasattr(type(static), "__get__"):
            values.append(static)
        self._attributes[key] = tuple({id(value): value for value in values}.values()) or (UNKNOWN,)
        return self._attributes[key]

    def _assign_outside(self, owner: _Instance, node: ast.Attribute, scope: Scope) -> bool:
        """
        Records an assignment to an attribute of a new object that is not in a method of its class.

        :return: False if other functions were already analyzed without this value.
        """
        value = scope.source.attribute_values.get(node)
        values = scope.objects(value) if value is not None else (UNKNOWN,)
        known = self._outside.setdefault((id(owner), node.attr), {})
        added = {id(each): each for each in values if id(each) not in known}
        known.update(added)
        current = self._attributes.get((id(owner), node.attr))
        if current is None:
            return True
        current = set(map(id, current))
        return all(each in current or _is_plain(value) for each, value in added.items())

    def _assigned_attribute(self, owner: _Instance, name: str) -> list[Any]:
        """What the methods of a class assign to an attribute (``self.name = value``)."""
        result: list[Any] = list(self._outside.get((id(owner), name), {}).values())
        if owner.constructor is None:
            return [UNKNOWN]
        constructor = owner.constructor.function
        if isinstance(owner.cls, _LocalClass):
            methods = [(method.function, method.captured) for method in owner.cls.members.values()]
        else:
            if name in getattr(owner.cls, "__dataclass_fields__", {}) and source_of(constructor) is None:
                return result + list(owner.constructor.values.get(name, (UNKNOWN,)))
            members = [
                member for cls in owner.cls.__mro__ if not _belongs_to_library(cls) for member in vars(cls).values()
            ]
            methods = [(member, {}) for member in members if isinstance(member, types.FunctionType)]
        for method, captured in methods:
            parsed = source_of(method)
            if parsed is None or not method.__code__.co_argcount:
                continue
            tree, source = parsed
            receiver = method.__code__.co_varnames[0]
            values = {**captured, receiver: (owner,)}
            scope = Scope(method, source, owner.constructor.values if method is constructor else values, self)
            for node in ast.walk(tree):
                if not isinstance(node, ast.Attribute) or node.attr != name or isinstance(node.ctx, ast.Load):
                    continue
                if isinstance(node.value, ast.Name) and node.value.id == receiver:
                    value = source.attribute_values.get(node)
                    result += scope.objects(value) if value is not None else (UNKNOWN,)
        return result

    def literal(
        self, node: ast.expr, values: tuple[Any, ...], is_dictionary: bool = False
    ) -> list[Any] | dict[int, Any]:
        key = id(node), *map(id, values)
        if key not in self._literals:
            earlier = next(
                (each for each in values if self._creators.get(id(each)) is node and type(each) is not _Row), None
            )
            if earlier is not None:  # For example, ``x = [x]``, whose contents would grow forever
                self.add_elements(earlier, values)
                return earlier
            result = dict(enumerate(values)) if is_dictionary else list(values)
            self._literals[key] = node, values, result
            self._creators[id(result)] = node
        return self._literals[key][2]

    def row(self, node: ast.expr, positions: list[tuple[Any, ...]]) -> _Row:
        key = id(node), "row", *(tuple(map(id, each)) for each in positions)
        if key not in self._literals:
            values = [value for each in positions for value in each]
            earlier = next(
                (each for each in values if self._creators.get(id(each)) is node and type(each) is _Row), None
            )
            if earlier is not None:  # See above
                self.add_elements(earlier, values)
                for i, each in enumerate(positions):
                    known = {id(value): value for value in (*earlier.positions[i], *each)}
                    earlier.positions[i] = tuple(known.values())
                return earlier
            result = _Row(positions)
            self._literals[key] = node, tuple(positions), result
            self._creators[id(result)] = node
        return self._literals[key][2]

    def add_elements(self, container: list[Any] | dict[int, Any], values: Iterable[Any]) -> None:
        """Adds objects to a container that a function created, if it does not contain them already."""
        known = set(map(id, container.values() if isinstance(container, dict) else container))
        new = [value for value in {id(each): each for each in values}.values() if id(value) not in known]
        self.additions += len(new)
        if isinstance(container, dict):
            container.update(enumerate(new, len(container)))
        else:
            container += new

    def is_literal(self, value: Any) -> bool:
        return id(value) in self._creators

    def returned(self, function: Callable[..., Any], call: ast.Call, scope: Scope) -> tuple[Any, ...]:
        """The objects that a Python function can return."""
        receiver: tuple[Any, ...] = ()
        if isinstance(function, types.MethodType):
            receiver, function = (function.__self__,), function.__func__
        python_function = function.function if isinstance(function, _LocalFunction) else function
        if not isinstance(python_function, types.FunctionType) or _belongs_to_library(python_function):
            return (UNKNOWN,)
        parsed = source_of(python_function)
        generators = inspect.CO_GENERATOR | inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR
        if parsed is None or python_function.__code__.co_flags & generators:
            return (UNKNOWN,)
        callee = self._bind(function, receiver, call, scope)
        function = python_function
        key = callee.key()
        if key not in self._returned:
            self._returned[key] = callee, ()  # The other results define what a recursive function returns
            tree, _ = parsed
            inner = self._scope_of(callee, parsed[1])
            results = [value for each in _return_values(tree) for value in inner.objects(each)]
            self._returned[key] = callee, tuple(results) if len(results) <= _MAX_CANDIDATES else (UNKNOWN,)
        return self._returned[key][1]

    # Uses

    def assigned(self, body: Iterable[ast.AST], scope: Scope) -> Uses:
        """What the statements of a program assign, and the functions that they call. The result has no reads."""
        with scope.unchanged():
            return self.uses(ast.Module(body=list(body), type_ignores=[]), scope, with_reads=False)

    def uses(self, node: ast.AST, scope: Scope, with_reads: bool = True) -> Uses:
        """
        What the code in a syntax tree assigns, reads, and calls.

        :param node: The syntax tree, whose ``body`` is a list of statements.
        :param scope: The scope of the code.
        :param with_reads: Whether to include what the code itself reads.
        """
        result = Uses()
        receivers: set[ast.expr] = set()
        updated: set[ast.expr] = set()
        called: set[ast.expr] = set()
        for each in walk_function(node.body, False) if not scope.is_program else self._walk_program(node, scope):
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
                called.add(each.func)
                if isinstance(each.func, ast.Attribute):
                    receivers.add(each.func.value)
            elif isinstance(each, (ast.FunctionDef, ast.AsyncFunctionDef)) and not scope.is_program:
                scope.objects(ast.Name(each.name, ast.Load()))
                for decorator in each.decorator_list:
                    called.add(decorator)
                    if decorator in scope.decorator_calls:
                        self.add_call(scope.decorator_calls[decorator], scope, result)
                    else:
                        self._add_function(UNKNOWN, decorator, scope, result)
            elif isinstance(each, (ast.With, ast.AsyncWith)):
                for item in each.items:
                    self._add_context_manager(item.context_expr, scope, result)
            elif isinstance(each, (ast.Attribute, ast.Subscript, ast.Name)):
                if isinstance(each, ast.Subscript):
                    receivers.add(each.value)
                if isinstance(each.ctx, ast.Load) and not with_reads:
                    continue
                if isinstance(each.ctx, ast.Load):
                    # ``values.append`` and ``values[0]`` do not use all contents of ``values``
                    self.add_read(each, scope, result, contents=each not in receivers)
                    if each not in called and not scope.is_program:
                        for value in scope.objects(each):
                            if isinstance(value, _LocalFunction):  # Other functions can call it
                                self._add_function(value, each, scope, result)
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
        return self.uses(body, self._scope_of(callee, source))

    def _scope_of(self, callee: _Callee, source: Source) -> Scope:
        key = callee.key()
        if key not in self._scopes:
            self._scopes[key] = Scope(callee.function, source, callee.values, self)
        return self._scopes[key]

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
                elif value is SOME_ARRAY:
                    result.any_array = True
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
                if not isinstance(owner, (_Marker, _Super, _LocalClass, _LocalFunction)) and not scope.is_program:
                    self._add_method(owner, "__getitem__", node, scope, result)
        elif isinstance(node, ast.Attribute):
            for owner in scope.objects(node.value):
                if isinstance(owner, (_Marker, _Super, _LocalClass, _LocalFunction)):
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
        if isinstance(cls, _LocalClass):
            return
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
            elif owner is SOME_ARRAY:
                result.any_array = True
            elif isinstance(owner, (_Marker, _LocalClass, _LocalFunction)) or self.is_literal(owner):
                continue
            elif isinstance(owner, _Instance):
                if isinstance(node, ast.Attribute):
                    self._add_descriptor(owner, node, "fset", scope, result)
                    is_method = isinstance(node.value, ast.Name) and any(
                        owner is each for each in scope.values.get(node.value.id, ())
                    )
                    if not is_method and not self._assign_outside(owner, node, scope):
                        self._assign(ANYTHING, node, scope, result)
            elif isinstance(owner, types.CellType):  # Functions refer to it as a nonlocal variable
                self._assign(ReboundValue(owner), node, scope, result)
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

    def special_method(self, owner: Any, name: str) -> "types.MethodType | _LocalFunction | None":
        """A method that Python calls implicitly, such as ``__enter__``, if a class defines it in Python."""
        cls = owner.cls if isinstance(owner, _Instance) else type(owner)
        if isinstance(cls, _LocalClass):
            return _attribute(owner, name) if name in cls.members else None
        static = static_attribute(cls, name)
        return types.MethodType(static, owner) if isinstance(static, types.FunctionType) else None

    def _add_method(self, owner: Any, name: str, node: ast.AST, scope: Scope, result: Uses) -> None:
        method = self.special_method(owner, name)
        if method is not None:
            self._add_function(method, node, scope, result)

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
                if isinstance(value, (types.FunctionType, types.MethodType, _LocalFunction)):
                    self._add_function(value, argument, scope, result)
                elif is_array(value):
                    result.arrays[id(value)] = value
                elif value is SOME_ARRAY:
                    result.any_array = True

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
        if isinstance(function, _LocalFunction):
            result.callees.append(self._bind(function, (), call, scope))
            return
        if isinstance(function, _LocalClass) or isinstance(function, type) and not _belongs_to_library(function):
            constructor = self.construct(function, call, scope)[1]
            if constructor is not None:
                result.callees.append(constructor)
            return

        receiver: tuple[Any, ...] = ()
        if isinstance(function, DaceProgram):
            receiver = () if function.methodobj is None else (function.methodobj,)
            function = function.f
        elif isinstance(function, type):
            return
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
        self,
        function: types.FunctionType | _LocalFunction,
        receiver: tuple[Any, ...],
        call: ast.Call | None,
        scope: Scope,
    ) -> _Callee:
        """Finds the objects that the parameters of a called function refer to."""
        captured: dict[str, tuple[Any, ...]] = {}
        if isinstance(function, _LocalFunction):
            captured, receiver, function = function.captured, receiver or function.receiver, function.function
        code = function.__code__
        positional = code.co_varnames[: code.co_argcount]
        names = code.co_varnames[: code.co_argcount + code.co_kwonlyargcount]
        defaults = function.__defaults__ or ()
        values: dict[str, tuple[Any, ...]] = {}
        given = [tuple(receiver)] if receiver else []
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
        others: list[Any] = []  # The contents of ``**kwargs``
        for keyword in call.keywords if call is not None else ():
            if keyword.arg is None:
                is_complete = False
                others += scope._elements(keyword.value)
            elif keyword.arg in names:
                values[keyword.arg] = scope.objects(keyword.value)
            else:
                others += scope.objects(keyword.value)
        if code.co_flags & inspect.CO_VARKEYWORDS and call is not None:
            name = code.co_varnames[len(names) + bool(code.co_flags & inspect.CO_VARARGS)]
            values[name] = (scope._literal(call, others, is_dictionary=True),)
        if is_complete:
            omitted = dict(zip(positional[len(positional) - len(defaults) :], defaults))
            omitted.update(function.__kwdefaults__ or {})
            for name, value in omitted.items():
                values.setdefault(name, (value,))
        return _Callee(function, {**captured, **values})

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


def _is_readonly_container(hint: Any) -> bool:
    container = typing.get_origin(hint) or hint
    return any(container is each for each in _READONLY_CONTAINERS)


def _any_type(objects: list[_Marker]) -> _Marker:
    """What is known about an object that has one of several types."""
    if not objects or UNKNOWN in objects:
        return UNKNOWN
    return SOME_ARRAY if SOME_ARRAY in objects else PLAIN


def _is_instance(value: Any) -> bool:
    return isinstance(value, _Instance)


def _nested_code(outer: types.CodeType, node: ast.stmt) -> types.CodeType | None:
    """The code of a function or class that is defined in another one, or None if it is not certain which one it is."""
    codes = [each for each in outer.co_consts if isinstance(each, types.CodeType) and each.co_name == node.name]
    return codes[0] if len(codes) == 1 else None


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
