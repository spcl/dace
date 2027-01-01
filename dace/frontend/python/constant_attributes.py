# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Finds attributes and global variables that keep their value after an object is created, such as those of configurations.

Programs often use such values in conditions (``if self.config.is_periodic``) and as sizes. If a program calls a function
that could change anything (see :mod:`dace.frontend.python.call_analysis`), they remain compile-time constants, so that
the program can still be optimized. A check after the call ensures that they did not change.

A value counts as constant if

- it belongs to a frozen dataclass or a named tuple,
- its type hint is ``typing.Final`` or ``dace.compiletime``, or it is an attribute of an object with the latter hint, or
- its class only assigns it in the constructor. Global variables must not be named in a ``global`` statement.
"""

import ast
import functools
import inspect
import sys
import textwrap
import types
import typing
from collections.abc import Iterable
from typing import Any

from dace import dtypes
from dace.frontend.python import astutils
from dace.frontend.python.call_analysis import ReboundValue, source_of, static_attribute

#: Methods that create an object or restore its contents
_CONSTRUCTORS = frozenset({"__init__", "__new__", "__post_init__", "__setstate__"})


def is_compiletime_hint(hint: Any) -> bool:
    """Whether a type hint is ``dace.compiletime``, or contains it as in ``Annotated[Config, dace.compiletime]``."""
    if typing.get_origin(hint) is typing.Annotated:
        return any(is_compiletime_hint(each) for each in hint.__metadata__)
    return hint is dtypes.compiletime


def _is_final_hint(hint: Any) -> bool:
    return hint is typing.Final or typing.get_origin(hint) is typing.Final


def constructor_hints(cls: type) -> dict[str, Any]:
    """The type hints of attributes in the constructor of a class (``self.scale: float = 1``)."""
    result: dict[str, Any] = {}
    constructor = cls.__init__
    parsed = source_of(constructor) if isinstance(constructor, types.FunctionType) else None
    if parsed is None or not constructor.__code__.co_argcount:
        return result
    receiver = constructor.__code__.co_varnames[0]
    for node in ast.walk(parsed[0]):
        if not isinstance(node, ast.AnnAssign) or not isinstance(node.target, ast.Attribute):
            continue
        if not isinstance(node.target.value, ast.Name) or node.target.value.id != receiver:
            continue
        try:
            hint = astutils.evalnode(node.annotation, constructor.__globals__)
            if isinstance(hint, str):
                hint = eval(hint, constructor.__globals__)
        except Exception:  # The annotations of attributes do not run in Python either
            continue
        result[node.target.attr] = hint
    return result


@functools.cache
def _hints_of_class(cls: type) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for each in reversed(cls.__mro__):
        if each is object:
            continue
        result.update(_own_hints(each))
        if "__init__" in vars(each):
            result.update(constructor_hints(each))
    return result


def _own_hints(owner: type | types.ModuleType) -> dict[str, Any]:
    """The hints of a class or module. Those that refer to undefined names are left out."""
    try:
        hints = dict(inspect.get_annotations(owner))
    except Exception:  # Python 3.14 evaluates them here
        return {}
    namespace = vars(owner) if isinstance(owner, types.ModuleType) else vars(sys.modules.get(owner.__module__, types))
    for name, hint in hints.items():
        if isinstance(hint, str):
            try:
                hints[name] = eval(hint, dict(namespace))
            except Exception:
                hints[name] = None
    return hints


def _hint_of(value: ReboundValue) -> Any:
    """The type hint of an attribute or global variable, or None."""
    owner, name = value.owner, value.name
    if not isinstance(name, str):
        return None
    if isinstance(owner, dict):
        module = _module_of(owner)
        return _own_hints(module).get(name) if module is not None else None
    return _hints_of_class(owner if isinstance(owner, type) else type(owner)).get(name)


def _module_of(global_values: dict[str, Any]) -> types.ModuleType | None:
    """The module with the given global variables."""
    module = sys.modules.get(global_values.get("__name__"))
    return module if module is not None and vars(module) is global_values else None


def _assigned_names(functions: Iterable[ast.AST]) -> set[str]:
    return {
        node.attr
        for function in functions
        for node in ast.walk(function)
        if isinstance(node, ast.Attribute) and not isinstance(node.ctx, ast.Load)
    }


@functools.cache
def _assigned_after_construction(cls: type) -> frozenset[str] | None:
    """The attributes that the methods of a class assign, apart from constructors, or None if this is not known."""
    result: set[str] = set()
    for each in cls.__mro__:
        if each is object:
            continue
        functions: list[ast.AST] = []
        try:
            tree = ast.parse(textwrap.dedent(inspect.getsource(each)))
            functions = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
            nested = {id(inner) for node in functions for inner in ast.walk(node) if inner is not node}
            functions = [node for node in functions if id(node) not in nested]
        except (OSError, TypeError, SyntaxError):  # For example, a class that was created with ``type(...)``
            for member in vars(each).values():
                if isinstance(member, types.FunctionType) and not member.__code__.co_filename.startswith("<"):
                    parsed = source_of(member)
                    if parsed is None:
                        return None
                    functions.append(parsed[0])
        result |= _assigned_names(node for node in functions if node.name not in _CONSTRUCTORS)
    return frozenset(result)


@functools.cache
def _reassigned_globals(module: types.ModuleType) -> frozenset[str] | None:
    """The names in ``global`` statements of a module, or None if its source code is not available."""
    try:
        source = inspect.getsource(module)
    except (OSError, TypeError):
        return None
    if "global " not in source:
        return frozenset()
    nodes = ast.walk(ast.parse(source))
    return frozenset(name for node in nodes if isinstance(node, ast.Global) for name in node.names)


def is_annotated_as_constant(value: ReboundValue) -> bool:
    """Whether the type hint of an attribute or global variable is ``dace.compiletime``."""
    return is_compiletime_hint(_hint_of(value))


def is_constant(value: ReboundValue) -> bool:
    """
    Whether an attribute or global variable is not expected to change (see above).

    :param value: The attribute or global variable. Items of lists and dictionaries are never constant.
    """
    owner, name = value.owner, value.name
    if not isinstance(name, str) or isinstance(owner, (list, set, types.CellType)):
        return False
    hint = _hint_of(value)
    if is_compiletime_hint(hint) or _is_final_hint(hint):
        return True
    if isinstance(owner, dict):
        module = _module_of(owner)
        reassigned = _reassigned_globals(module) if module is not None else None
        return reassigned is not None and name not in reassigned
    cls = owner if isinstance(owner, type) else type(owner)
    parameters = static_attribute(cls, "__dataclass_params__")
    if parameters is not None and parameters.frozen:
        return True
    if issubclass(cls, tuple):
        return True
    assigned = _assigned_after_construction(cls)
    return assigned is not None and name not in assigned
