# Copyright 2019-2022 ETH Zurich and the DaCe authors. All rights reserved.
import ast
import asyncio
import builtins
import copy
import fnmatch
import functools
import importlib
import inspect
import itertools
import math
import numbers
import re
import sys
import threading
import types
import warnings
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy
import sympy

import dace
from dace import data, dtypes, symbolic, utils
from dace.attr_enum import ExtensibleAttributeEnum
from dace.config import Config
from dace.frontend.python import astutils, folding, parse_session
from dace.frontend.python.call_analysis import CallAnalysis, ReboundValue, is_array
from dace.frontend.python.common import DaceSyntaxError, DaceUsageError, SDFGClosure, SDFGConvertible, StringLiteral
from dace.frontend.python.constant_attributes import is_compiletime_hint
from dace.frontend.python.rebound_values import ReboundValueReader, describe_fixed_value
from dace.sdfg import SDFG


class DaceRecursionError(Exception):
    """
    Exception that indicates a recursion in a data-centric parsed context.
    The exception includes the id of the topmost function as a stopping
    condition for parsing.
    """

    def __init__(self, fid: int):
        self.fid = fid

    def __str__(self) -> str:
        return "Non-analyzable recursion detected, function cannot be parsed as data-centric"


@dataclass
class PreprocessedAST:
    """
    Python AST and metadata of a preprocessed @dace.program/method, for use
    in parsing.
    """

    filename: str
    src_line: int
    src: str
    preprocessed_ast: ast.AST
    program_globals: dict[str, Any]


TypeAlias = getattr(ast, "TypeAlias", type(None))


def _bind_local_functions(body: ast.FunctionDef, cells: tuple[str, ...]) -> None:
    """Substitute single, unconditional function bindings used only as call arguments.

    For example, the two statements::

        add = lambda x, y: x + y
        result = dace.reduce(add, values)

    become ``result = dace.reduce(lambda x, y: x + y, values)``.
    """
    definitions = {}
    for index, stmt in enumerate(body.body):
        if isinstance(stmt, ast.FunctionDef) and not stmt.decorator_list:
            definitions[stmt.name] = (index, ast.Constant(value=stmt))
        elif (
            isinstance(stmt, ast.Assign)
            and isinstance(stmt.value, ast.Lambda)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            definitions[stmt.targets[0].id] = (index, stmt.value)
    if not definitions:
        return

    def in_scope(node):
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            # Defaults and decorators are evaluated in the enclosing scope.
            children = [*node.args.defaults, *filter(None, node.args.kw_defaults)]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                children.extend(node.decorator_list)
        else:
            children = ast.iter_child_nodes(node)
        for child in children:
            yield from in_scope(child)

    stores, loads, passed = Counter(), Counter(), Counter()
    calls = []
    for index, stmt in enumerate(body.body):
        for node in in_scope(stmt):
            if isinstance(node, ast.Name):
                counter = loads if isinstance(node.ctx, ast.Load) else stores
                counter[node.id] += 1
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                stores[node.name] += 1
            elif isinstance(node, ast.Call):
                calls.append(node)
                for arg in [*node.args, *(kw.value for kw in node.keywords)]:
                    if isinstance(arg, ast.Name) and arg.id in definitions and definitions[arg.id][0] < index:
                        passed[arg.id] += 1

    # Cell variables have other users in nested scopes. A local with the same
    # spelling in a sibling function, however, is an independent binding.
    values = {
        name: value
        for name, (_, value) in definitions.items()
        if stores[name] == 1 and name not in cells and passed[name] and passed[name] == loads[name]
    }
    declarations = {body.body[definitions[name][0]] for name in values}
    body.body = [stmt for stmt in body.body if stmt not in declarations]

    def substitute(arg):
        if isinstance(arg, ast.Name) and arg.id in values:
            return ast.copy_location(astutils.copy_tree(values[arg.id]), arg)
        return arg

    for call in calls:
        call.args = [substitute(arg) for arg in call.args]
        for kw in call.keywords:
            kw.value = substitute(kw.value)


class StructTransformer(ast.NodeTransformer):
    """
    A Python AST transformer that replaces ``Call`` nodes to create structs with
    the custom ``StructInitializer`` AST node.
    """

    def __init__(self, gvars):
        super().__init__()
        self._structs = {k: v for k, v in gvars.items() if isinstance(v, dtypes.struct)}

    def visit_Call(self, node: ast.Call):
        # Struct initializer
        name = astutils.unparse(node.func)
        if name not in self._structs:
            return self.generic_visit(node)

        # Parse name and fields
        struct = self._structs[name]
        name = struct.name
        fields = {astutils.rname(arg.arg): arg.value for arg in node.keywords}
        if tuple(sorted(fields.keys())) != tuple(sorted(struct.fields.keys())):
            raise DaceUsageError(None, node, "Mismatch in fields in struct definition")

        # Create custom node
        # new_node = astutils.StructInitializer(name, fields)
        # return ast.copy_location(new_node, node)

        node.func = ast.copy_location(ast.Name(id="__DACESTRUCT_" + name, ctx=ast.Load()), node.func)

        return node


# Replaces instances of modules Y imported with "import X as Y" by X
class ModuleResolver(ast.NodeTransformer):
    def __init__(self, modules: dict[str, str], always_replace=False):
        self.modules = modules
        self.should_replace = False
        self.always_replace = always_replace

    def visit_Call(self, node) -> Any:
        self.should_replace = True
        node.func = self.visit(node.func)
        self.should_replace = False
        return self.generic_visit(node)

    def visit_Attribute(self, node):
        if not self.should_replace and not self.always_replace:
            return self.generic_visit(node)
        # Traverse AST until reaching the top-level value (could be a name
        # or a function)
        cnode = node
        while isinstance(cnode.value, ast.Attribute):
            cnode = cnode.value

        if isinstance(cnode.value, ast.Name) and cnode.value.id in self.modules:
            cnode.value.id = self.modules[cnode.value.id]

        return self.generic_visit(node)


class TypeAliasResolver(ast.NodeTransformer):
    """Resolve compile-time-only ``type`` aliases inside function bodies."""

    class _AnnotationRewriter(ast.NodeTransformer):
        def __init__(self, aliases: dict[str, ast.AST]) -> None:
            self.aliases = aliases

        def visit_Name(self, node: ast.Name) -> ast.AST:
            if isinstance(node.ctx, ast.Load) and node.id in self.aliases:
                return ast.copy_location(astutils.copy_tree(self.aliases[node.id]), node)
            return node

    def __init__(self, filename: str) -> None:
        super().__init__()
        self.filename = filename
        self._alias_scopes: list[dict[str, ast.AST]] = [dict()]

    def _current_aliases(self) -> dict[str, ast.AST]:
        return self._alias_scopes[-1]

    def _rewrite_annotation(self, node: ast.AST | None) -> ast.AST | None:
        if node is None:
            return None
        rewritten = self._AnnotationRewriter(self._current_aliases()).visit(astutils.copy_tree(node))
        return ast.fix_missing_locations(ast.copy_location(rewritten, node))

    def _visit_body(self, body: list[ast.AST]) -> list[ast.AST]:
        new_body: list[ast.AST] = []
        for stmt in body:
            if isinstance(stmt, TypeAlias):
                self._bind_type_alias(stmt)
                continue

            visited = self.visit(stmt)
            if visited is None:
                continue
            if isinstance(visited, list):
                new_body.extend(value for value in visited if value is not None)
            else:
                new_body.append(visited)
        return new_body

    def _bind_type_alias(self, node: TypeAlias) -> None:
        if getattr(node, "type_params", None):
            raise DaceSyntaxError(self, node, "Generic type aliases are unsupported in @dace.program preprocessing")

        if not isinstance(getattr(node, "name", None), ast.Name):
            return

        self._current_aliases()[node.name.id] = self._rewrite_annotation(node.value)

    def visit_Module(self, node: ast.Module) -> ast.Module:
        node.body = self._visit_body(node.body)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        node.decorator_list = [self.visit(decorator) for decorator in node.decorator_list]
        node.args = self.visit(node.args)
        node.returns = self._rewrite_annotation(node.returns)
        if hasattr(node, "type_params"):
            node.type_params = []

        self._alias_scopes.append(dict(self._current_aliases()))
        try:
            node.body = self._visit_body(node.body)
        finally:
            self._alias_scopes.pop()
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AsyncFunctionDef:
        return self.visit_FunctionDef(node)

    def visit_arg(self, node: ast.arg) -> ast.arg:
        node.annotation = self._rewrite_annotation(node.annotation)
        return node

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AnnAssign:
        node.annotation = self._rewrite_annotation(node.annotation)
        node.target = self.visit(node.target)
        if node.value is not None:
            node.value = self.visit(node.value)
        return node


class RewriteSympyEquality(ast.NodeTransformer):
    """
    Replaces symbolic equality checks by ``sympy.{Eq,Ne}``.
    This is done because a test ``if x == 0`` where ``x`` is a symbol would
    result in False, even in indeterminate cases.
    """

    def __init__(self, globals: dict[str, Any]) -> None:
        super().__init__()
        self.globals = globals

    def visit_Compare(self, node: ast.Compare) -> Any:
        if len(node.comparators) != 1:
            return self.generic_visit(node)
        left = astutils.evalnode(self.visit(node.left), self.globals)
        right = astutils.evalnode(self.visit(node.comparators[0]), self.globals)
        if isinstance(left, sympy.Basic) or isinstance(right, sympy.Basic):
            if isinstance(node.ops[0], ast.Eq):
                return sympy.Eq(left, right)
            elif isinstance(node.ops[0], ast.NotEq):
                return sympy.Ne(left, right)
        return self.generic_visit(node)

    def visit_Constant(self, node):
        if isinstance(node.value, numpy.bool_):
            node.value = bool(node.value)
        elif isinstance(node.value, numpy.number):
            node.value = node.value.item()
        return self.generic_visit(node)


class ConditionalCodeResolver(ast.NodeTransformer):
    """
    Replaces if conditions by their bodies if can be evaluated at compile time.
    """

    def __init__(self, globals: dict[str, Any], closure_resolver: "GlobalResolver | None" = None):
        super().__init__()
        self.globals_and_locals = copy.copy(globals)
        self.resolver = closure_resolver or GlobalResolver(globals)

    def visit_Name(self, node: ast.Name):
        if isinstance(node.ctx, ast.Store):
            self.globals_and_locals[node.id] = SyntaxError
        return self.generic_visit(node)

    def visit_If(self, node: ast.If) -> Any:
        node = self.generic_visit(node)
        try:
            original = astutils.copy_tree(node.test)
            self.resolver.evaluate(original, self.globals_and_locals)  # Fails if the condition calls other functions
            test = RewriteSympyEquality(self.globals_and_locals).visit(node.test)
            result = astutils.evalnode(test, self.globals_and_locals)
            if self.resolver.only_pure_calls and folding.has_special_methods(result):
                # ``__bool__`` can have another result when the program runs
                node.test = self.resolver.condition_callback(original)
                return node
            self.resolver.record(original, folding.truth_fingerprint)

            # Check symbolic conditions separately
            if isinstance(result, sympy.Basic):
                if result == True:
                    # Only return "if" body
                    return node.body
                elif result == False:
                    # Only return "else" body
                    return node.orelse
                else:
                    # Any other case is indeterminate, fall back to generic visit
                    return node
            elif result:
                # Only return "if" body
                return node.body
            elif not result:
                # Only return "else" body
                return node.orelse

        except SyntaxError:
            # Cannot evaluate if condition at compile time
            pass

        return node

    def visit_IfExp(self, node: ast.IfExp) -> Any:
        return self.visit_If(node)


class _FindBreakContinueStmts(ast.NodeVisitor):
    """
    Find control statements in the given loop (break / continue), without
    traversing into nested loops.
    """

    def __init__(self) -> None:
        super().__init__()
        self.has_cflow = False

    def visit_For(self, node):
        # Skip visiting contents
        return

    def visit_AsyncFor(self, node):
        # Skip visiting contents
        return

    def visit_While(self, node):
        # Skip visiting contents
        return

    def visit_Break(self, node):
        self.has_cflow = True
        return self.generic_visit(node)

    def visit_Continue(self, node):
        self.has_cflow = True
        return self.generic_visit(node)


class DeadCodeEliminator(ast.NodeTransformer):
    """Removes any code within scope after return/break/continue/raise."""

    def generic_visit(self, node: ast.AST):
        for field, old_value in ast.iter_fields(node):
            if isinstance(old_value, list):
                # Scope fields
                scope_field = field in ("body", "orelse")

                new_values = []
                for value in old_value:
                    if isinstance(value, ast.AST):
                        value = self.visit(value)
                        if value is None:
                            continue
                        elif not isinstance(value, ast.AST):
                            new_values.extend(value)
                            continue
                        elif scope_field and isinstance(value, (ast.Return, ast.Break, ast.Continue, ast.Raise)):
                            # Any AST node after this one is unreachable and
                            # not parsed by this transformer
                            new_values.append(value)
                            break
                    new_values.append(value)
                old_value[:] = new_values
            elif isinstance(old_value, ast.AST):
                new_node = self.visit(old_value)
                if new_node is None:
                    delattr(node, field)
                else:
                    setattr(node, field, new_node)
        return node


def is_replaced_by_name(name: str, function: Any) -> bool:
    """
    Checks whether the replacement registry contains a function under the name that a program calls it by.

    DaCe registers some functions of Python, ``math`` and NumPy without their module, such as ``log`` and ``sum``. A
    user can give these names to any other function or callable object, which is then not replaced.

    :param name: The name in the program.
    :param function: The function or callable object that the name stands for.
    """
    from dace.frontend.common import op_repository as oprepo

    implementation = oprepo.Replacements.get(name)
    if implementation is None:
        return False
    if "." in name or not implementation.__module__.startswith("dace."):
        return True
    if any(getattr(module, name, None) is function for module in (builtins, math, numpy)):
        return True
    module = getattr(function, "__module__", None) or type(function).__module__
    return module.split(".")[0] == "dace"


def has_replacement(callobj: Callable, parent_object: Any | None = None, node: ast.AST | None = None) -> bool:
    """
    Returns True if the function/operator replacement repository
    has a registered replacement for the called function described by
    a live object.
    """
    from dace.frontend.common import op_repository as oprepo

    # Nothing from the `dace` namespace needs preprocessing
    mod = None
    try:
        mod = callobj.__module__
    except AttributeError:
        try:
            mod = parent_object.__module__
        except AttributeError:
            pass
    if mod and (mod == "dace" or mod.startswith("dace.") or mod == "math" or mod.startswith("math.")):
        return True

    # Attributes and methods
    classname = None
    if parent_object is not None:
        classname = type(parent_object).__name__
        attrname = callobj.__name__
        repl = oprepo.Replacements.get_attribute(classname, attrname)
        if repl is not None:
            return True
        repl = oprepo.Replacements.get_method(classname, attrname)
        if repl is not None:
            return True

    # NumPy ufuncs
    if isinstance(callobj, numpy.ufunc) or isinstance(parent_object, numpy.ufunc):
        return True

    # Functions
    # Special case: Constructor method (e.g., numpy.ndarray)
    if classname == "type":
        if is_replaced_by_name(astutils.rname(node), parent_object):
            return True
    full_func_name = callobj.__module__ + "." + callobj.__qualname__
    if oprepo.Replacements.get(full_func_name) is not None:
        return True

    # Also try the function as it is called in the AST
    called = parent_object if callobj.__name__ == "__call__" else callobj
    return is_replaced_by_name(astutils.rname(node), called)


def is_forced_callback(names: Iterable[str], is_undecorated: bool = False) -> bool:
    """
    Checks whether the configuration entry ``frontend.force_callbacks`` selects a function to run in the Python
    interpreter.

    :param names: The names of the function: qualified, and as it is called.
    :param is_undecorated: Whether the function is neither a DaCe program nor has a replacement.
    """
    entries = [entry.strip() for entry in Config.get("frontend", "force_callbacks").split(",") if entry.strip()]
    if is_undecorated and "undecorated" in entries:
        return True
    return any(fnmatch.fnmatchcase(name, entry) for entry in entries for name in names)


def _create_unflatten_instruction(
    arg: ast.AST, global_vars: dict[str, Any], evaluate: Callable[[ast.AST, dict[str, Any]], Any]
) -> tuple[Callable, int]:
    """
    Creates a lambda function for recreating the original Python object and returns the number of
    arguments to increment.
    """
    try:
        # Constant-valued arguments stay as-is
        val = evaluate(arg, global_vars)
        if not symbolic.issymbolic(val):
            return (lambda *args: val), 0, True
    except SyntaxError:
        pass

    if isinstance(arg, ast.List):
        return (list, len(arg.elts), False)
    elif isinstance(arg, ast.Tuple):
        return (tuple, len(arg.elts), False)
    elif isinstance(arg, ast.Set):
        return (set, len(arg.elts), False)
    elif isinstance(arg, ast.Dict):
        # Use two levels of functions to preserve keyword names
        def make_remake(kwnames):

            def remake_dict(args):
                return dict(zip(kwnames, args))

            return remake_dict

        # Remake keyword argument names from AST
        kwarg_names = []
        for kw in arg.keys:
            if not isinstance(kw, ast.Constant):
                raise NotImplementedError(f"Key type {type(kw).__name__} is not supported")

            kwarg_names.append(kw.value)

        return (make_remake(kwarg_names), len(arg.keys), False)
    return (None, 1, False)


def _constructor(function: Callable, created_class: type) -> Callable:
    """
    Creates a callback that creates an object.

    :param function: The function that creates the object, given flattened arguments.
    :param created_class: The class of the object, which callbacks that contain the original call use.
    """

    def construct(*args, **kwargs):
        return function(*args, **kwargs)

    construct.__dace_unflattened__ = created_class
    return construct


def flatten_callback(
    func: Callable,
    node: ast.Call,
    global_vars: dict[str, Any],
    evaluate: Callable[[ast.AST, dict[str, Any]], Any] = astutils.evalnode,
    run_coroutines: bool = True,
):
    """
    Creates a version of the function that has only marshallable arguments and no keyword arguments.
    Arguments in callback matches the number of arguments used exactly.
    Used for creating callbacks from C to Python with keyword arguments or other Pythonic structures
    (such as literal lists).

    :param func: The function.
    :param node: The call.
    :param global_vars: The values of global names.
    :param evaluate: Evaluates an argument, or raises a ``SyntaxError`` if it is only known when the program runs.
    :param run_coroutines: If True, calls to ``async`` functions run until they end. Otherwise, as in Python, they
                           return a coroutine.
    """

    # Find out if any Python arguments should be flattened
    unflatten_instructions: list[tuple[int, Callable, int, bool]] = []
    curarg = 0
    instructions_exist = False

    # Constant [keyword] arguments to remove
    args_to_remove = []
    kwargs_to_remove = []

    for i, arg in enumerate(node.args):
        call, inc, constant = _create_unflatten_instruction(arg, global_vars, evaluate)
        if call is not None:
            instructions_exist = True
        else:
            call = lambda x: x[0]
        if constant:
            args_to_remove.append(i)
        unflatten_instructions.append((curarg, call, inc, constant))
        curarg += inc
    for i, kw in enumerate(node.keywords):
        call, inc, constant = _create_unflatten_instruction(kw.value, global_vars, evaluate)
        if call is not None:
            instructions_exist = True
        else:
            call = lambda x: x[0]
        if constant:
            kwargs_to_remove.append(i)
        unflatten_instructions.append((curarg, call, inc, constant))
        curarg += inc

    # Filter arguments from AST
    poscount = len(node.args)

    def _wrap_async_callback(callback: Callable) -> Callable:
        if not run_coroutines or not inspect.iscoroutinefunction(func):
            return callback

        @functools.wraps(callback)
        def _wrapped(*all_args):
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                return asyncio.run(callback(*all_args))

            holder: dict[str, Any] = {}

            def _runner() -> None:
                try:
                    holder["result"] = asyncio.run(callback(*all_args))
                except BaseException as ex:
                    holder["error"] = ex

            worker = threading.Thread(target=_runner)
            worker.start()
            worker.join()
            if "error" in holder:
                raise holder["error"]
            return holder.get("result")

        return _wrapped

    # The callable a caller should use when it does NOT need flattening --
    # a frontend that runs the original call source in the interpreter rather
    # than marshalling arguments one by one across the C ABI. Async wrapping
    # still applies: that is about awaiting the result, not about argument
    # shape. Reachable as ``__dace_unflattened__`` on the returned wrapper.
    unflattened = _wrap_async_callback(func)

    # Nothing to do, early exit
    if not node.keywords and not instructions_exist:
        return unflattened

    keywords = [kw.arg for kw in node.keywords]

    # Annotate that these arguments should not be visited during callback generation
    node.skip_args = args_to_remove
    node.skip_keywords = kwargs_to_remove

    # Using two levels of functions to ensure keywords are stored with the callback
    if instructions_exist:
        # If unflattening is necessary, have one version of the callback
        def make_cb(keywords, poscount, instructions):

            def cb_func(*all_args):
                # Create an unflattened version of the original arguments
                unflattened = []
                for i, unflatten, skip, constant in instructions:
                    if constant:
                        unflattened.append(unflatten())
                    else:
                        unflattened.append(unflatten(all_args[i : i + skip]))

                args = unflattened[:poscount]
                kwargs = dict(zip(keywords, unflattened[poscount:]))
                return func(*args, **kwargs)

            return cb_func
    else:

        def make_cb(keywords, poscount, _):

            def cb_func(*all_args):
                args = all_args[:poscount]
                kwargs = dict(zip(keywords, all_args[poscount:]))
                return func(*args, **kwargs)

            return cb_func

    flattened = _wrap_async_callback(make_cb(keywords, poscount, unflatten_instructions))
    flattened.__dace_unflattened__ = unflattened
    return flattened


class GlobalResolver(astutils.ExtNodeTransformer, astutils.ASTHelperMixin):
    """Resolves global constants and lambda expressions if not
    already defined in the given scope."""

    def __init__(
        self,
        globals: dict[str, Any],
        resolve_functions: bool = False,
        default_args: set[str] = None,
        preserve_raises: bool = False,
        preserve_fstrings: bool = False,
        preserve_attribute_targets: bool = False,
        namespace: folding.Namespace | None = None,
        only_pure_calls: bool = False,
        run_coroutines: bool = True,
        preserve_assigned_values: bool = False,
    ):
        """
        :param namespace: The current values of names, with which the closure records what it evaluates.
        :param only_pure_calls: If True, does not evaluate an expression if it calls a function that could have side
                                effects or another result when the program runs.
        :param preserve_attribute_targets: If True, does not replace the target of ``self.array = value`` by the array,
                                           as the attribute refers to another array afterwards.
        :param run_coroutines: See :func:`flatten_callback`.
        :param preserve_assigned_values: If True, does not replace attributes and items of objects by their values if the
                                         program assigns them (``self.count += 1``), so that it can change the object.
        """
        self._globals = globals
        self.resolve_functions = resolve_functions
        self.default_args = default_args or set()
        self.preserve_raises = preserve_raises
        self.preserve_fstrings = preserve_fstrings
        self.preserve_attribute_targets = preserve_attribute_targets
        self.run_coroutines = run_coroutines
        self.preserve_assigned_values = preserve_assigned_values
        self.current_scope = set()
        self.toplevel_function = True
        self.do_not_detect_callables = False
        self.ignore_node_ctx = False
        self._declared_globals: list[set[str]] = []
        self._declared_nonlocals: list[set[str]] = []
        self.only_pure_calls = only_pure_calls

        self.closure = SDFGClosure()
        self.closure.namespace = namespace

    def evaluate(self, node: ast.AST, values: dict[str, Any]) -> Any:
        """
        Evaluates an expression that the user did not explicitly mark as constant.

        :raises SyntaxError: If this is not possible.
        """
        return folding.evaluate_pure(node, values) if self.only_pure_calls else astutils.evalnode(node, values)

    def condition_callback(self, node: ast.expr) -> ast.expr:
        """Creates a call to a function that evaluates a condition with a global object when the program runs."""
        source = folding.original_source(node, {})
        namespace = self.closure.namespace

        def condition() -> bool:
            return bool(namespace.evaluate(source))

        name = utils.find_new_name("__condition", self.closure.callbacks)
        self.closure.callbacks[name] = (source, condition, False)
        result = ast.Call(func=ast.Name(id=name, ctx=ast.Load()), args=[], keywords=[])
        return ast.fix_missing_locations(ast.copy_location(result, node))

    def record(self, node: ast.expr | str, identify: Callable[[Any], Any] = folding.fingerprint) -> None:
        """
        Records that the program depends on the value of an expression, which becomes a part of the cache key.

        :param node: The expression, or its source code.
        :param identify: Computes what the program depends on from the value.
        """
        if self.closure.namespace is None:
            return
        try:
            arrays = {name: each[0] for name, each in self.closure.closure_arrays.items()}
            source = node if isinstance(node, str) else folding.original_source(node, arrays)
            folded = folding.FoldedValue(source, self.closure.namespace, identify)
        except SyntaxError:  # The program contains objects without source code. Their origin was recorded already
            return
        self.closure.folded.setdefault(folded.key, folded)

    @property
    def globals(self):
        return {k: v for k, v in self._globals.items() if k not in self.current_scope}

    def generic_visit(self, node: ast.AST):
        if hasattr(node, "body") or hasattr(node, "orelse"):
            oldscope = self.current_scope
            self.current_scope = set()
            self.current_scope.update(oldscope)
            result = super().generic_visit(node)
            self.current_scope = oldscope
            return result
        else:
            return super().generic_visit(node)

    def _qualname_to_array_name(self, qualname: str, prefix: str = "__g_") -> str:
        """Converts a Python qualified attribute name to an SDFG array name."""
        # We only support attributes and subscripts for now
        sanitized = re.sub(r"[\.\[\]\'\",]", "_", qualname)
        if not dtypes.validate_name(sanitized):
            raise NameError(
                f'Variable name "{sanitized}" is not sanitized properly during parsing. Please report this issue.'
            )
        return f"{prefix}{sanitized}"

    def global_value_to_node(
        self, value, parent_node, qualname, recurse=False, detect_callables=False, keep_object=False
    ):
        # if recurse is false, we don't allow recursion into lists
        # this should not happen anyway; the globals dict should only contain
        # single "level" lists
        if not recurse and isinstance(value, (list, tuple)):
            # bail after more than one level of lists
            return None

        if isinstance(value, list):
            elts = [
                self.global_value_to_node(v, parent_node, qualname + f"[{i}]", detect_callables=detect_callables)
                for i, v in enumerate(value)
            ]
            if any(e is None for e in elts):
                return None
            self.record(qualname, folding.length_fingerprint)
            newnode = ast.List(elts=elts, ctx=parent_node.ctx)
        elif isinstance(value, tuple):
            elts = [
                self.global_value_to_node(v, parent_node, qualname + f"[{i}]", detect_callables=detect_callables)
                for i, v in enumerate(value)
            ]
            if any(e is None for e in elts):
                return None
            self.record(qualname, folding.length_fingerprint)
            newnode = ast.Tuple(elts=elts, ctx=parent_node.ctx)
        elif isinstance(value, symbolic.symbol):
            # Symbols resolve to the symbol name
            self.record(qualname)
            newnode = ast.Name(id=value.name, ctx=ast.Load())
        elif isinstance(value, sympy.Basic):  # Symbolic or constant expression
            self.record(qualname)
            newnode = astutils.symbolic_ast(value)
        elif isinstance(value, ast.Name):
            newnode = ast.Name(id=value.id, ctx=ast.Load())
        elif dtypes.isconstant(value) or isinstance(value, (StringLiteral, SDFG)) or hasattr(value, "__sdfg__"):
            # Could be a constant, an SDFG, or SDFG-convertible object
            if isinstance(parent_node, ast.Call) and hasattr(parent_node, "rebound_values"):
                from dace.frontend.python.parser import DaceProgram  # Avoid import loop

                if isinstance(value, DaceProgram):
                    value = value.with_rebound_values(parent_node.rebound_values)
            if isinstance(value, SDFG) or hasattr(value, "__sdfg__"):
                self.closure.closure_sdfgs[id(value)] = (qualname, value)
            elif isinstance(value, StringLiteral):
                self.record(qualname)
                value = value.value
            else:
                # If this is a function call to a None function, do not add its result to the closure
                if isinstance(parent_node, ast.Call):
                    fqname = getattr(parent_node.func, "qualname", astutils.rname(parent_node.func))
                    if fqname in self.closure.closure_constants and self.closure.closure_constants[fqname] is None:
                        return None
                    if hasattr(parent_node.func, "n") and parent_node.func.n is None:
                        return None

                self.closure.closure_constants[qualname] = value
                self.record(qualname)

            # Compatibility check since Python changed their AST nodes
            newnode = astutils.create_constant(value)
            newnode.qualname = qualname

        elif detect_callables and hasattr(value, "__call__") and hasattr(value.__call__, "__sdfg__"):
            return self.global_value_to_node(value.__call__, parent_node, qualname, recurse, detect_callables)
        elif dtypes.is_array(value):
            # Arrays need to be stored as a new name and fed as an argument
            if id(value) in self.closure.array_mapping:
                arrname = self.closure.array_mapping[id(value)]
                known = self.closure.closure_arrays[arrname][0]
                if known != qualname and not keep_object:
                    self.record(f"({known}) is ({qualname})")
            else:
                arrname = base_name = "__g_" + re.sub(r"\W", "_", qualname)
                # Different expressions can have the same name, such as ``grid[0:n + 1]`` and ``grid[0:n - 1]``
                suffixes = itertools.count()
                while arrname in self.closure.closure_arrays and self.closure.closure_arrays[arrname][0] != qualname:
                    arrname = f"{base_name}_{next(suffixes)}"
                desc = data.create_datadescriptor(value)
                if keep_object:
                    self.closure.closure_arrays[arrname] = (qualname, desc, lambda: value, False)
                else:
                    # The default argument keeps temporary arrays alive (``grid[0:3]``), as the mapping below uses their id
                    evaluate = functools.partial(_array_of_closure, self.closure.namespace, qualname, value)
                    self.closure.closure_arrays[arrname] = (qualname, desc, evaluate, False)
                self.closure.array_mapping[id(value)] = arrname

            newnode = ast.Name(id=arrname, ctx=ast.Load())
        elif detect_callables and callable(value):
            # Try parsing the function as a dace function/method
            newnode = None
            try:
                from dace.frontend.python import parser  # Avoid import loops

                parent_object = None
                creates_object = inspect.isclass(value)
                if hasattr(value, "__self__"):
                    parent_object = value.__self__

                # If it is a callable object
                # NumPy array dispatchers have an _implementation field and are NOT regarded as functions by Python
                if (
                    not inspect.isfunction(value)
                    and not inspect.ismethod(value)
                    and not inspect.isbuiltin(value)
                    and hasattr(value, "__call__")
                    and not hasattr(value, "_implementation")
                ):
                    parent_object = value
                    value = value.__call__

                # Replacements take precedence over auto-parsing
                try:
                    if has_replacement(value, parent_object, parent_node):
                        return None
                except Exception:
                    pass

                # Store the handle to the original callable, in case parsing fails
                if isinstance(parent_node, ast.Call):
                    if hasattr(parent_node, "qualname") and parent_node.qualname in self.closure.callbacks:
                        # Already parsed
                        return None

                    cbqualname = astutils.unparse(parent_node.func)
                else:
                    cbqualname = astutils.rname(parent_node)
                cbname = self._qualname_to_array_name(cbqualname, prefix="")

                # Make a version of the callback without keyword arguments or Python literal objects (list, tuple, ...)
                cb_func = flatten_callback(value, parent_node, self.globals, self.evaluate, self.run_coroutines)
                if creates_object:
                    cb_func = _constructor(cb_func, parent_object)

                # If the callback already exists, and the details differ (e.g., different kwarg names), make new
                if cbname in self.closure.callbacks and cb_func is not self.closure.callbacks[cbname][1]:
                    cbname = utils.find_new_name(cbname, self.closure.callbacks)

                self.closure.callbacks[cbname] = (cbqualname, cb_func, False)
                parent_node.qualname = cbname

                # From this point on, any failure will result in a callback
                newnode = ast.Name(id=cbname, ctx=ast.Load())
                if isinstance(parent_node, ast.Call):
                    newnode.oldnode = parent_node.func

                if inspect.isclass(parent_object) or inspect.iscoroutinefunction(value):
                    return newnode  # Creates an object, or is a class method
                if is_forced_callback([cbqualname, f"{value.__module__}.{value.__qualname__}"], is_undecorated=True):
                    return newnode

                # Decorated or functions with missing source code
                sast, _, _, _ = astutils.function_to_ast(value)
                if len(sast.body[0].decorator_list) > 0:
                    return newnode
                if find_disallowed_statements(sast, CALLEE_DISALLOWED_STATEMENTS if self.preserve_raises else None):
                    return newnode

                if self.only_pure_calls and _uses_caller_scope(sast):
                    return newnode

                parsed = parser.DaceProgram(value, [], {}, False, dtypes.DeviceType.CPU, ignore_type_hints=True)
                # If method, add the first argument (which disappears due to
                # being a bound method) and the method's object
                if parent_object is not None:
                    parsed.methodobj = parent_object
                    parsed.objname = inspect.getfullargspec(value).args[0]

                res = self.global_value_to_node(parsed, parent_node, qualname, recurse, detect_callables)

                res.oldnode = astutils.copy_tree(parent_node)
                res.cbname = cbname

                # Keep callback in callbacks in case of parsing failure
                # del self.closure.callbacks[cbname]
                return res
            except Exception:  # Parsing failed (almost any exception can occur)
                return newnode
        elif (
            getattr(parent_node, "is_call_argument", False)
            and (inspect.isfunction(value) or inspect.isbuiltin(value) or isinstance(value, numpy.ufunc))
            and qualname == astutils.rname(parent_node)
        ):
            newnode = astutils.create_constant(value)
            newnode.qualname = qualname
        elif keep_object:
            # General object, keep in globals and give a unique name
            objname = self._qualname_to_array_name(qualname, prefix="")
            objname = utils.find_new_name(objname, self._globals.keys())
            self._globals[objname] = value
            if self.closure.namespace is not None:
                self.closure.namespace.kept[objname] = value
            newnode = ast.Name(id=objname, ctx=ast.Load())
        else:
            return None

        if parent_node is not None:
            return ast.copy_location(newnode, parent_node)
        else:
            return newnode

    def _current_declared_globals(self) -> set[str]:
        if not self._declared_globals:
            return set()
        return self._declared_globals[-1]

    def _current_declared_nonlocals(self) -> set[str]:
        if not self._declared_nonlocals:
            return set()
        return self._declared_nonlocals[-1]

    def _is_declared_global(self, name: str) -> bool:
        return bool(self._declared_globals) and name in self._declared_globals[-1]

    def _is_declared_nonlocal(self, name: str) -> bool:
        return bool(self._declared_nonlocals) and name in self._declared_nonlocals[-1]

    def visit_FunctionDef(self, node: ast.FunctionDef) -> Any:
        # Skip the top function definition (handled outside of the resolver)
        if self.toplevel_function:
            self.toplevel_function = False
            node.decorator_list = []  # Skip decorators
            self._declared_globals.append(set())
            self._declared_nonlocals.append(set())
            try:
                return self.generic_visit(node)
            finally:
                self._declared_globals.pop()
                self._declared_nonlocals.pop()

        if isinstance(node, ast.FunctionDef):
            self.current_scope.add(node.name)
        oldscope = self.current_scope
        self.current_scope = oldscope.copy()
        self._declared_globals.append(set())
        self._declared_nonlocals.append(set())
        try:
            for arg in ast.walk(node.args):
                if isinstance(arg, ast.arg):
                    # Skip unspecified default arguments
                    if arg.arg in self.default_args:
                        continue

                    # Skip ``dace.compiletime``-annotated arguments
                    is_constant = False
                    if arg.annotation is not None:
                        try:
                            ann = astutils.evalnode(arg.annotation, self.globals)
                            if ann is dace.compiletime:
                                is_constant = True
                        except SyntaxError:
                            pass
                    if not is_constant:
                        self.current_scope.add(arg.arg)
            return self.generic_visit(node)
        finally:
            self.current_scope = oldscope
            self._declared_globals.pop()
            self._declared_nonlocals.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> Any:
        return self.visit_FunctionDef(node)

    def visit_Lambda(self, node: ast.Lambda) -> Any:
        return self.visit_FunctionDef(node)

    def visit_Global(self, node: ast.Global) -> Any:
        self._current_declared_globals().update(node.names)
        for name in node.names:
            self.current_scope.discard(name)
        return node

    def visit_Nonlocal(self, node: ast.Nonlocal) -> Any:
        self._current_declared_nonlocals().update(node.names)
        for name in node.names:
            self.current_scope.discard(name)
        return node

    def visit_alias(self, node: ast.alias) -> ast.alias:
        """An import that remains in the program defines a local variable."""
        name = node.asname or node.name.partition(".")[0]
        if not self._is_declared_global(name) and not self._is_declared_nonlocal(name):
            self.current_scope.add(name)
        return node

    def visit_AugAssign(self, node: ast.AugAssign):
        # Node target in augassign is ast.Store, even though it is updating an existing value
        oldvalue = self.ignore_node_ctx
        self.ignore_node_ctx = True
        node.target = self.visit(node.target)
        self.ignore_node_ctx = oldvalue

        # Parse the rest of the fields
        return self.generic_visit_filtered(node, {"target"})

    def visit_Name(self, node: ast.Name):
        if not self.ignore_node_ctx and isinstance(node.ctx, ast.Store):
            if not self._is_declared_global(node.id) and not self._is_declared_nonlocal(node.id):
                self.current_scope.add(node.id)
        else:
            if not self._is_declared_global(node.id) and node.id in self.current_scope:
                return node
            if node.id in self.globals:
                global_val = self.globals[node.id]
                newnode = self.global_value_to_node(global_val, parent_node=node, qualname=node.id, recurse=True)
                if newnode is None:
                    return node
                return newnode
        return node

    def visit_keyword(self, node: ast.keyword):
        if node.arg in self.globals and isinstance(self.globals[node.arg], symbolic.symbol):
            node.arg = self.globals[node.arg].name
        return self.generic_visit(node)

    def _visit_potential_constant(self, node: ast.AST, recurse_on_fail: bool) -> ast.AST | None:
        # Try to evaluate the expression with only the globals
        try:
            global_val = self.evaluate(node, self.globals)
        except SyntaxError:
            return self.generic_visit(node)

        if not isinstance(global_val, dtypes.typeclass):
            newnode = self.global_value_to_node(
                global_val, parent_node=node, qualname=astutils.unparse(node), recurse=True
            )
            if newnode is not None:
                return newnode

        # Failure
        if recurse_on_fail:
            return self.generic_visit(node)
        return node

    def _is_assigned_value(self, node: ast.Attribute | ast.Subscript) -> bool:
        """
        Whether a node is the target of an assignment that replaces an attribute or item of an object, see
        ``preserve_assigned_values``. Elements of arrays, and arrays that ``self.array += 1`` updates, are not included.
        """
        if not self.preserve_assigned_values or isinstance(node.ctx, ast.Load):
            return False
        try:
            if dtypes.is_array(self.evaluate(node.value, self.globals)):
                return False
        except SyntaxError:  # Not a compile-time object
            return False
        try:
            return not (self.ignore_node_ctx and dtypes.is_array(self.evaluate(node, self.globals)))
        except SyntaxError:  # Does not exist yet
            return True

    def visit_Attribute(self, node: ast.Attribute) -> Any:
        if self.preserve_attribute_targets and isinstance(node.ctx, ast.Store) and not self.ignore_node_ctx:
            try:
                if dtypes.is_array(self.evaluate(node, self.globals)):
                    return node
            except SyntaxError:
                pass
        if self._is_assigned_value(node):
            return node
        # Do not visit node recursilve on fail, it may modify the attribute value too soon
        return self._visit_potential_constant(node, False)

    def visit_Subscript(self, node: ast.Subscript) -> Any:
        if self._is_assigned_value(node):
            ignore_node_ctx, self.ignore_node_ctx = self.ignore_node_ctx, False
            node.slice = self.visit(node.slice)
            self.ignore_node_ctx = ignore_node_ctx
            return node
        # First visit the subscripted value alone, then the whole subscript
        node.value = self.visit(node.value)

        # Try to evaluate literal lists/dicts/tuples directly
        if isinstance(node.value, (ast.List, ast.Dict, ast.Tuple)):
            # First evaluate key
            try:
                gslice = self.evaluate(node.slice, self.globals)
            except SyntaxError:
                return self.generic_visit(node)

            # Then query for the right value
            if isinstance(node.value, ast.Dict):  # Dict
                for k, v in zip(node.value.keys, node.value.values):
                    try:
                        gkey = self.evaluate(k, self.globals)
                    except SyntaxError:
                        continue
                    if gkey == gslice:
                        return self._visit_potential_constant(v, True)
            elif isinstance(node.value, (ast.List, ast.Tuple)):  # List & Tuple
                # Loop over the list if slicing makes it a list
                if isinstance(node.value.elts[gslice], list):
                    visited_list = astutils.copy_tree(node.value)
                    visited_list.elts.clear()
                    for v in node.value.elts[gslice]:
                        visited_cst = self._visit_potential_constant(v, True)
                        visited_list.elts.append(visited_cst)
                    # The sliced list IS the result: returning the subscript
                    # with its slice still attached leaves the slice to be
                    # applied again on re-visit. A non-negative bound hides
                    # that, being idempotent (``[1,2,0][0:3]`` is itself), but
                    # one counted from the end shrinks every time --
                    # ``[1,2,0,100][0:-1]`` walking down to ``[]``.
                    return visited_list
                else:
                    return self._visit_potential_constant(node.value.elts[gslice], True)
            else:  # Catch-all
                return self._visit_potential_constant(node, True)

        return self._visit_potential_constant(node, True)

    def visit_Call(self, node: ast.Call) -> Any:
        from dace.frontend.python.interface import in_program, inline, is_always_inline  # Avoid import loop

        node.keywords = [each for keyword in node.keywords for each in self._expand_variadic(keyword)]
        for arg in [*node.args, *(kw.value for kw in node.keywords)]:
            if isinstance(arg, (ast.Name, ast.Attribute)):
                arg.is_call_argument = True

        if hasattr(node.func, "value") and isinstance(node.func.value, SDFGConvertible):
            # Skip already-parsed calls
            return self.generic_visit(node)

        # Callees marked with ``@dace.always_inline`` are folded regardless of the ``resolve_functions`` setting
        always_inline = False
        try:
            global_func = self.evaluate(node.func, self.globals)

            # Built-in functions are resolved directly
            if global_func is in_program:
                return self.global_value_to_node(True, parent_node=node, qualname=astutils.unparse(node), recurse=True)
            # Inline contents are kept as-is
            if global_func is inline:
                return node

            always_inline = is_always_inline(global_func)
            # The program contains the function or its result
            if not inspect.ismodule(getattr(global_func, "__self__", None)) and not isinstance(node.func, ast.Constant):
                self.record(node.func)
            if self.resolve_functions or always_inline or is_value_type(global_func):
                global_val = astutils.evalnode(node, self.globals)
            else:
                global_val = node
        except SyntaxError:
            if always_inline:
                raise DaceUsageError(
                    None,
                    node,
                    f'Cannot evaluate the call to "{astutils.unparse(node.func)}" at compile time, '
                    "even though it is annotated with @dace.always_inline. Make sure all of its arguments are "
                    "compile-time constants.",
                )
            return self.generic_visit(node)

        newnode = None
        if global_val is not node:
            # Without this check, casts don't generate code
            if not isinstance(global_val, dtypes.typeclass):
                # Values that are not literals (e.g., attribute enum members) are kept in the globals
                newnode = self.global_value_to_node(
                    global_val,
                    parent_node=node,
                    qualname=astutils.unparse(node.func if is_value_type(global_func) else node),
                    recurse=True,
                    keep_object=is_value_type(global_func),
                )
                if newnode is not None:
                    return newnode
                if always_inline:
                    raise DaceUsageError(
                        None,
                        node,
                        f'The result of "{astutils.unparse(node.func)}" (of type '
                        f"{type(global_val).__name__}) cannot be inlined into the program, even though the "
                        "function is annotated with @dace.always_inline.",
                    )
        elif not isinstance(global_func, dtypes.typeclass) and not any(k.arg is None for k in node.keywords):
            callables = not self.do_not_detect_callables
            newnode = self.global_value_to_node(
                global_func, parent_node=node, qualname=astutils.unparse(node), recurse=True, detect_callables=callables
            )
            if newnode is not None:
                node.func = newnode
                if hasattr(newnode, "oldnode"):
                    node.oldnode = newnode.oldnode
                return self.generic_visit(node)
        return self.generic_visit(node)

    def _expand_variadic(self, keyword: ast.keyword) -> list[ast.keyword]:
        """Replaces ``**kwargs`` by its contents if it is the parameter of the program for other arguments."""
        if keyword.arg is not None:
            return [keyword]
        try:
            value = self.evaluate(keyword.value, self.globals)
        except SyntaxError:
            return [keyword]
        if not isinstance(value, dict) or not all(isinstance(each, ast.Name) for each in value.values()):
            return [keyword]
        result = [ast.keyword(name, ast.Name(each.id, ast.Load())) for name, each in value.items()]
        return [ast.fix_missing_locations(ast.copy_location(each, keyword)) for each in result]

    def visit_For(self, node: ast.For):
        # Special case: for loop generators cannot be dace programs
        oldval = self.do_not_detect_callables
        self.do_not_detect_callables = True
        self.generic_visit_field(node, "target")
        self.generic_visit_field(node, "iter")
        self.do_not_detect_callables = oldval
        self.generic_visit_field(node, "body")
        self.generic_visit_field(node, "orelse")
        return node

    def visit_TopLevelExpr(self, node: ast.Expr):
        # Ignore memlet targets in tasklets
        if isinstance(node.value, ast.BinOp):
            if isinstance(node.value.op, (ast.LShift, ast.RShift)):
                # Not the name of a connector, but a shift outside of a tasklet, which the classic frontend does not have
                if self.only_pure_calls and not isinstance(node.value.left, ast.Name):
                    node.value.left = self.visit(node.value.left)
                node.value.right = self.visit(node.value.right)
                return node
        return self.generic_visit(node)

    def visit_Assert(self, node: ast.Assert) -> Any:
        # Try to evaluate assertion statically
        try:
            global_val = self.evaluate(node.test, self.globals)
            try:
                if global_val:  # Check condition the same way as assert does
                    self.record(node.test, folding.truth_fingerprint)
                    return None
            except TypeError as ex:  # The value depends on a symbol (``assert N > 7``)
                raise SyntaxError("The condition is only known at run time") from ex
            try:
                msg = astutils.evalnode(node.msg, self.globals)
                if msg is not None:
                    msg = ". Message: " + msg
                else:
                    msg = "."
            except SyntaxError:
                msg = " (ERROR: could not statically evaluate message)."

            raise AssertionError(
                f"Assertion failed statically at line {node.lineno} during compilation of DaCe program" + msg
            )
        except SyntaxError:
            if self.preserve_raises:
                error = ast.Call(ast.Name("AssertionError", ast.Load()), [node.msg] if node.msg is not None else [], [])
                check = ast.If(ast.UnaryOp(ast.Not(), node.test), [ast.Raise(error, None)], [])
                return self.visit(ast.fix_missing_locations(ast.copy_location(check, node)))
            warnings.warn(
                f"Runtime assertion at line {node.lineno} could not be checked in DaCe program, skipping check."
            )
        return None

    def visit_Raise(self, node: ast.Raise) -> Any:
        if self.preserve_raises:
            return self.generic_visit(node)
        warnings.warn(f"Runtime exception at line {node.lineno} is not supported and will be skipped.")
        return None

    def visit_JoinedStr(self, node: ast.JoinedStr) -> Any:
        try:
            global_val = self.evaluate(node, self.globals)
            self.record(node)
            return ast.copy_location(ast.Constant(kind="", value=global_val), node)
        except SyntaxError:
            if self.preserve_fstrings:
                return self.generic_visit(node)
            warnings.warn(
                f"f-string at line {node.lineno} could not "
                "be fully evaluated in DaCe program, converting to "
                "partially-evaluated string."
            )
            visited = self.generic_visit(node)
            parsed = [
                not isinstance(v, ast.FormattedValue) or isinstance(v.value, ast.Constant) for v in visited.values
            ]
            values = [astutils.unparse(v.value) for v in visited.values]
            return ast.copy_location(
                ast.Constant(kind="", value="".join((f"{{{v}}}") if not p else v for p, v in zip(parsed, values))), node
            )


class _NewContextManager:
    """
    Creates the context manager of ``with Timer(3.0):`` whenever the program reaches the statement. Parsing the program
    must not call ``Timer``, which can have effects, and many context managers can only be used once.
    """

    def __init__(self, expression: ast.expr, closure: SDFGClosure) -> None:
        """
        :raises SyntaxError: If the expression uses variables of the program, or if compiled code would not follow the
            settings of the context manager.
        """
        self._namespace = closure.namespace
        self._source = folding.original_source(expression, {name: a[0] for name, a in closure.closure_arrays.items()})
        used = set(folding.compile_expression(self._source)[1])
        code = self._namespace.function.__code__
        known = self._namespace.parameters | self._namespace.kept.keys() | self._namespace.imported.keys()
        if used & {*code.co_varnames, *code.co_cellvars} - known:
            raise SyntaxError("The context manager depends on variables of the program")
        function = folding.original_source(expression.func, {})
        if function.replace(".", "").isidentifier() and self._namespace.evaluate(function) is numpy.errstate:
            raise SyntaxError("The body raises errors or shows warnings, depending on the context manager")
        self._active: list[Any] = []

    def enter(self) -> Any:
        manager = self._namespace.evaluate(self._source)
        result = manager.__enter__()
        self._active.append(manager)
        return result

    def exit(self) -> None:
        self._active.pop().__exit__(None, None, None)


class ContextManagerInliner(ast.NodeTransformer, astutils.ASTHelperMixin):
    """
    Since exceptions are disabled in dace programs, AST with ``with`` statements
    can be replaced with appropriate calls to the ``__enter__``/``__exit__`` calls
    in the right places, i.e., at the end of the body or when the context is left due to
    a return statement, or top-level break/continue statements.
    """

    def __init__(
        self,
        globals: dict[str, Any],
        filename: str,
        closure_resolver: GlobalResolver,
        *,
        preserve_uninlinable_context_managers: bool = False,
    ) -> None:
        super().__init__()
        self.with_statements: list[ast.With] = []
        self.context_managers: dict[ast.With, list[tuple[str, Any]]] = {}
        self.globals: dict[str, Any] = globals
        self.filename = filename
        self.resolver = closure_resolver
        self.names: set[str] = set()
        self.preserve_uninlinable_context_managers = preserve_uninlinable_context_managers

    def _visit_node_with_body(self, node):
        node = self.generic_visit_filtered(node, {"body"})
        self.with_statements.append(node)
        node = self.generic_visit_field(node, "body")
        self.with_statements.pop()
        return node

    def _register_callback(self, node: ast.AST, callable: Callable[..., Any]):
        # Store the handle to the original callable, in case parsing fails
        if isinstance(node, ast.Call):
            cbqualname = astutils.unparse(node.func)
        else:
            cbqualname = astutils.rname(node)
        newnode = self.resolver.global_value_to_node(callable, node, cbqualname, detect_callables=True)
        if isinstance(node, ast.Call):
            node.func = newnode
            return node
        return newnode

    def _add_exits(self, until_loop_end: bool, only_one: bool = False) -> list[ast.AST]:
        result = []
        if len(self.with_statements) == 0:
            return result
        for stmt in reversed(self.with_statements):
            if until_loop_end and not isinstance(stmt, (ast.With, ast.AsyncWith)):
                break
            elif not until_loop_end and isinstance(stmt, (ast.For, ast.While)):
                break

            for mgrname, mgr in reversed(self.context_managers[stmt]):
                if isinstance(mgr, _NewContextManager):
                    result.append(ast.copy_location(ast.Expr(self._call(f"{mgrname}_exit", mgr.exit, stmt)), stmt))
                    continue
                # Call __exit__ (without exception management all three arguments are set to None)
                exit_call = ast.copy_location(ast.parse(f"{mgrname}.__exit__(None, None, None)").body[0], stmt)
                exit_call.value = self._register_callback(exit_call.value, mgr.__exit__)
                result.append(exit_call)
            if only_one:
                break

        return result

    def _call(self, name: str, function: Callable[..., Any], node: ast.With) -> ast.Call:
        """Creates a callback without arguments and a call to it."""
        name = utils.find_new_name(name, self.resolver.closure.callbacks)
        self.resolver.closure.callbacks[name] = (name, function, False)
        return ast.fix_missing_locations(ast.copy_location(ast.Call(ast.Name(name, ast.Load()), [], []), node))

    def _add_entries(self, node: ast.With) -> list[ast.AST]:
        result = []
        ctx_mgr_names = []
        for i, item in enumerate(node.items):
            # Check if manager is parse-time evaluatable
            try:
                if isinstance(item.context_expr, ast.Call):
                    ctxmgr = _NewContextManager(item.context_expr, self.resolver.closure)
                else:
                    ctxmgr = astutils.evalnode(item.context_expr, self.globals)
            except SyntaxError:
                raise ValueError(
                    f"Cannot create context manager at {self.filename}:{node.lineno} - only compile-time "
                    "evaluatable context managers are supported."
                )

            # Create manager as part of closure
            qualname = getattr(item.context_expr, "qualname", None) or astutils.rname(item.context_expr)
            mgr_name = utils.find_new_name("__with_" + re.sub(r"\W", "_", qualname), self.names)
            self.names.add(mgr_name)
            if isinstance(ctxmgr, _NewContextManager):
                ctx_mgr_names.append((mgr_name, ctxmgr))
                enter_call = ast.copy_location(ast.Expr(self._call(f"{mgr_name}_enter", ctxmgr.enter, node)), node)
            else:
                mgr = self.resolver.global_value_to_node(ctxmgr, node, mgr_name, keep_object=True)
                ctx_mgr_names.append((mgr.id, ctxmgr))

                # Call __enter__
                enter_call = ast.copy_location(ast.parse(f"{mgr.id}.__enter__()").body[0], node)
                enter_call.value = self._register_callback(enter_call.value, ctxmgr.__enter__)
            if item.optional_vars is not None:
                enter_call = ast.copy_location(
                    ast.Assign(targets=[item.optional_vars], value=enter_call.value, type_comment=None), node
                )
            result.append(enter_call)

        self.context_managers[node] = ctx_mgr_names

        return result

    def visit_With(self, node: ast.With):
        # Avoid parsing "with dace.tasklet"
        try:
            manager = node.items[0].context_expr
            if isinstance(manager, ast.Call):  # The arguments may be wrong, which is an error later on
                function = self.resolver.evaluate(manager.func, self.globals)
                if function is dace.tasklet or function is dace.named:
                    return self.generic_visit(node)
            evald = self.resolver.evaluate(manager, self.globals)
            if evald is dace.tasklet or evald is dace.named or isinstance(evald, (dace.tasklet, dace.named)):
                return self.generic_visit(node)
        except SyntaxError:
            pass

        # Beginning and end of body adds __enter__, __exit__ calls for each item
        self.with_statements.append(node)

        # Make empty block
        ifnode: ast.If = ast.parse("if True: pass").body[0]
        ifnode = ast.copy_location(ifnode, node)

        # Make enter calls
        try:
            entries = self._add_entries(node)
        except ValueError:
            if self.preserve_uninlinable_context_managers:
                self.with_statements.pop()
                return node
            raise
        ifnode.body = entries

        # Visit body
        node = self.generic_visit_field(node, "body")
        ifnode.body += node.body

        # Make exit calls
        ifnode.body += self._add_exits(True, True)

        # Pop context manager information
        self.with_statements.pop()
        del self.context_managers[node]
        return ifnode

    def visit_AsyncWith(self, node):
        return self.visit_With(node)

    def visit_For(self, node):
        return self._visit_node_with_body(node)

    def visit_AsyncFor(self, node):
        return self._visit_node_with_body(node)

    def visit_While(self, node):
        return self._visit_node_with_body(node)

    def visit_Break(self, node):
        node = self.generic_visit(node)
        return self._add_exits(True) + [node]

    def visit_Continue(self, node):
        node = self.generic_visit(node)
        return self._add_exits(True) + [node]

    def visit_Return(self, node):
        node = self.generic_visit(node)
        return self._add_exits(False) + [node]


def _changes_items(loop: ast.For) -> bool:
    """Whether a loop over a list or tuple (``for v in [x, y]:``) assigns a name that the list or tuple contains."""
    displays = [node for node in ast.walk(loop.iter) if isinstance(node, (ast.List, ast.Tuple))]
    items = {node.id for display in displays for node in ast.walk(display) if isinstance(node, ast.Name)}
    if not items:
        return False
    nodes = [node for statement in (loop.target, *loop.body) for node in ast.walk(statement)]
    return any(isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id in items for node in nodes)


class LoopUnroller(ast.NodeTransformer):
    """
    Replaces loops by their unrolled bodies if generator can be evaluated at
    compile time and one of the following conditions apply:

        1. `dace.unroll` was explicitly called
        2. looping over compile-time constant tuples/lists/dictionaries
        3. generator is one of the predetermined "stateless generators"
        4. any generator with compile-time size that is lower than the "unroll_threshold" configuration
    """

    STATELESS_GENERATORS = [
        enumerate,
        zip,
        reversed,
        dict.values,
        dict.keys,
        dict.items,
    ]

    THRESHOLD_GENERATORS = [
        range,
    ]

    def __init__(
        self, globals: dict[str, Any], filename: str, closure_resolver: GlobalResolver | None, keep_ranges: bool = False
    ):
        """
        :param keep_ranges: If True, does not unroll ``enumerate``, ``zip`` and ``reversed`` of ranges implicitly.
        """
        super().__init__()
        self.globals = globals
        self.filename = filename
        self.keep_ranges = keep_ranges
        self.threshold = int(Config.get("frontend", "unroll_threshold"))
        self.resolver = closure_resolver or GlobalResolver(globals)

    def visit_For(self, node: ast.For) -> Any:
        # Avoid import loops
        from dace.frontend.python.interface import MapGenerator

        EXPLICIT_GENERATORS = [
            range,  # Handled in ProgramVisitor
            dace.map,
            dace.consume,
            MapGenerator,
        ]

        node = self.generic_visit(node)

        # If this node was already designated as a no-unroll node, continue
        if getattr(node, "nounroll", False):
            return node

        # First, skip loops that contain break/continue that is part of this
        # for loop (rather than nested ones)
        cannot_unroll = False
        cflow_finder = _FindBreakContinueStmts()
        for stmt in node.body:
            cflow_finder.visit(stmt)
        if cflow_finder.has_cflow or node.orelse:
            cannot_unroll = True

        niter = node.iter

        # Find out if loop was explicitly requested to be unrolled with unroll,
        # and whether it should be done implicitly
        explicitly_requested = False
        if isinstance(niter, ast.Call):
            # Avoid import loop
            from dace.frontend.python.interface import nounroll, unroll

            try:
                genfunc = self.resolver.evaluate(niter.func, self.globals)
            except SyntaxError:
                genfunc = None

            if genfunc is unroll:
                explicitly_requested = True
                niter = niter.args[0]
            elif genfunc is nounroll:
                # Return the contents of the nounroll call
                node.nounroll = True
                node.iter = niter.args[0]
                return node

        if explicitly_requested and cannot_unroll:
            raise DaceUsageError(None, node, 'Cannot unroll loop due to "break", "continue", or "else" statements.')
        if node.orelse:
            return node

        if self.keep_ranges and not explicitly_requested and _changes_items(node):
            return node  # Each iteration would read the new value, but the items were evaluated before the loop

        # Find out if unrolling should be done implicitly
        implicit = True

        # An operator applied to an iteration construct (``dace.map[0:N] @
        # ScheduleType.Sequential``) evaluates to the construct itself, so the
        # loop is as explicit as the unannotated form. Unwrap to the construct's
        # own expression, which the generator check below recognizes.
        from dace.frontend.python import iterators

        while isinstance(niter, (ast.BinOp, ast.UnaryOp)):
            if iterators.iteration_object(niter, self.globals) is None:
                break
            niter = niter.left if isinstance(niter, ast.BinOp) else niter.operand

        # Anything not a call is implicitly allowed
        if isinstance(niter, (ast.Call, ast.Subscript)):
            if isinstance(niter, ast.Subscript):
                nfunc = niter.value
            else:
                nfunc = niter.func

            implicit = False
            # Try to see if it's one of the allowed stateless generators
            try:
                genfunc = self.resolver.evaluate(nfunc, self.globals)

                # If genfunc is a bound method, try to extract function from type
                if hasattr(genfunc, "__self__"):
                    genfunc = getattr(type(genfunc.__self__), genfunc.__name__, False)

                if self.threshold >= 0 and (
                    genfunc not in EXPLICIT_GENERATORS or genfunc in LoopUnroller.THRESHOLD_GENERATORS
                ):
                    implicit = True
                elif genfunc in LoopUnroller.STATELESS_GENERATORS:
                    implicit = True
                elif genfunc in EXPLICIT_GENERATORS:
                    implicit = False

            except SyntaxError:
                pass

        if self.keep_ranges and self.threshold < 0:
            source = niter.generators[0].iter if isinstance(niter, ast.GeneratorExp) else niter
            if iterators.is_position_based(source, self.globals):
                implicit = False

        # Loop will not be unrolled
        if not implicit and not explicitly_requested:
            return node

        # Check if loop target is supported
        if isinstance(node.target, ast.Tuple):
            to_replace = node.target.elts
        elif isinstance(node.target, ast.Name):
            to_replace = [node.target]
        else:
            # Unsupported loop target
            return node

        if isinstance(niter, (ast.Tuple, ast.List, ast.Set)):
            # Check if a literal tuple/list/set
            generator = niter.elts
        elif isinstance(niter, ast.Dict):
            # If dict, take keys (Python compatible)
            generator = niter.keys
        # elif isinstance(iter, (ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)):
        #     # Check if a comprehension or generator expression
        #     pass
        else:
            # Check if the generator is compile-time constant
            try:
                if explicitly_requested:
                    generator = astutils.evalnode(niter, self.globals)
                else:
                    generator = self.resolver.evaluate(niter, self.globals)
                if self.keep_ranges and isinstance(niter, ast.GeneratorExp):
                    generator = list(generator)
                self.resolver.record(niter, folding.iterable_fingerprint)
            except (NameError, SyntaxError):
                # Cannot evaluate generator at compile time
                return node

        if self.threshold == 0:  # Unroll any loop
            explicitly_requested = True
        elif self.threshold > 0:
            generator = list(generator)
            if len(generator) > self.threshold:
                return node
            explicitly_requested = True

        # Too verbose?
        if implicit and not explicitly_requested:
            warnings.warn(f"Loop at {self.filename}:{node.lineno} will be implicitly unrolled.")

        ##########################################
        # Unroll loop
        new_body = []
        for eid, elem in enumerate(generator):
            # Paste loop body with replaced elements
            if not isinstance(node.target, ast.Tuple):
                elem = [elem]
            elif isinstance(elem, (ast.Tuple, ast.List)):
                elem = list(elem.elts)
            elif not isinstance(elem, (list, tuple, set)):
                elem = [elem]
            else:
                elem = list(elem)

            # If an unknown/mutable object, add to closure
            for i, e in enumerate(elem):
                # Already AST
                if isinstance(e, ast.AST):
                    continue
                if isinstance(e, (numbers.Number, str)):
                    # Compatibility check since Python changed their AST nodes
                    newnode = astutils.create_constant(e)
                    elem[i] = newnode
                else:
                    # Augment closure with new value
                    eid_str = f"{eid}"
                    if len(elem) > 1:
                        eid_str = f"{eid}_{i}"
                    elem[i] = self.resolver.global_value_to_node(
                        e, node, f"gen{node.lineno}_{eid_str}", True, keep_object=True
                    )

            elembody = [astutils.copy_tree(stmt) for stmt in node.body]
            replace = astutils.ASTFindReplace(dict(zip(to_replace, elem)))
            new_body.extend(replace.visit(stmt) for stmt in elembody)

        if cannot_unroll:
            # Without the loop, ``break`` would leave the surrounding one. Conditions with the elements of the loop can
            # be known, so that no such statement remains (``for x in objects: if x.skip: break``)
            remaining = ast.Module([astutils.copy_tree(stmt) for stmt in new_body], [])
            cflow_finder = _FindBreakContinueStmts()
            cflow_finder.visit(ConditionalCodeResolver(self.globals, self.resolver).visit(remaining))
            if cflow_finder.has_cflow:
                return node

        return new_body

    def visit_AsyncFor(self, node) -> Any:
        return self.visit_For(node)


class ExpressionInliner(ast.NodeTransformer):
    """
    Replaces dace.inline() expressions by their bodies if they can be
    compile-time evaluated.
    """

    def __init__(self, globals: dict[str, Any], filename: str, closure_resolver: GlobalResolver):
        super().__init__()
        self.globals = globals
        self.filename = filename
        self.resolver = closure_resolver

    def visit_Call(self, node: ast.Call) -> Any:
        # Avoid import loop
        from dace.frontend.python.interface import inline

        node = self.generic_visit(node)

        try:
            nfunc = self.resolver.evaluate(node.func, self.globals)
        except SyntaxError:
            nfunc = None

        if nfunc is not inline:
            return node

        if len(node.args) != 1:
            raise DaceUsageError(None, node, "dace.inline must be called with one argument")

        # Try to inline the expression on the current AST
        try:
            contents = astutils.evalnode(node.args[0], self.globals)
            self.resolver.record(node.args[0], folding.contents_fingerprint)
        except SyntaxError:
            raise DaceUsageError(
                None, node, "Cannot inline expression with dace.inline, it cannot be evaluated at compile time."
            )

        ##########################################

        # Already AST
        def _convert_to_ast(contents: Any):
            if isinstance(contents, ast.AST):
                newnode = contents
            elif isinstance(contents, (numbers.Number, str)):
                # Compatibility check since Python changed their AST nodes
                newnode = astutils.create_constant(contents)
            elif isinstance(contents, (list, tuple, set)):
                newnode = ast.copy_location(
                    ast.Tuple(elts=[_convert_to_ast(c) for c in contents], ctx=ast.Load()), node
                )
            else:
                # Augment closure with new value
                newnode = self.resolver.global_value_to_node(
                    contents, node, f"inlined_{id(contents)}", True, keep_object=True
                )
            return newnode

        return _convert_to_ast(contents)


def is_value_type(func: Any) -> bool:
    """
    Returns True if ``func`` constructs an immutable value from constants, such as an attribute enum template
    (e.g., ``dace.StorageType.GPU_Shared``), so that calls to it can be evaluated at parse time.

    :param func: The evaluated callee.
    """
    return isinstance(func, ExtensibleAttributeEnum) and func.is_template


def python_function(program: Any) -> Any:
    """
    The original function of a DaCe program, which callbacks call instead of the compiled program: it accepts any
    argument, and does not need to be compiled. Other objects, and programs that Python cannot or must not run, are not
    changed. If the program has a return type hint, the function checks its result.
    """
    from dace.frontend.python.parser import DaceProgram  # Avoid import loop
    from dace.frontend.python.return_hints import CheckedFunction

    if not isinstance(program, DaceProgram) or program.no_callbacks or program.uses_explicit_dataflow:
        return program
    # The function of a method that preprocessing detected already contains its object
    is_bound = program.methodobj is None or getattr(program.f, "__self__", None) is not None
    function = program.f if is_bound else types.MethodType(program.f, program.methodobj)
    hint = program.return_hint()
    return function if hint is None else CheckedFunction(function, hint)


class CallTreeResolver(ast.NodeVisitor):
    def __init__(self, resolver: GlobalResolver, globals: dict[str, Any], native_callbacks: bool = False) -> None:
        """
        :param resolver: The resolver of the program, to whose closure the closures of called programs are added.
        :param globals: The global names of the program.
        :param native_callbacks: Whether calls to programs that cannot be parsed become callbacks.
        """
        self.native_callbacks = native_callbacks
        self.resolver = resolver
        self.closure = resolver.closure
        self.seen_calls: set[str] = set()
        self.globals = globals

    def _eval_args(self, node: ast.Call) -> dict[str, Any]:
        res = {}

        # Evaluate positional arguments
        for i, arg in enumerate(node.args):
            try:
                val = self.resolver.evaluate(arg, self.globals)
                res[i] = val
                self.resolver.record(arg)
            except SyntaxError:
                pass

        # Evaluate keyword arguments
        for kwarg in node.keywords:
            kwname = kwarg.arg
            kwval = kwarg.value
            try:
                val = self.resolver.evaluate(kwval, self.globals)
                res[kwname] = val
                self.resolver.record(kwval)
            except SyntaxError:
                pass

        return res

    def _get_given_args(self, node: ast.Call, function: "DaceProgram") -> set[str]:
        """Returns a set of names of the given arguments from the positional and keyword arguments"""
        from dace.frontend.python.parser import DaceProgram  # Avoid import loop

        posargs = node.args
        kwargs = [kwarg.arg for kwarg in node.keywords]
        result = set()

        # "objname" holds the name of the "self" argument, if any
        if not isinstance(function, DaceProgram):
            # Make set of parameters from __sdfg_signature__
            parameters = [(name, inspect.Parameter.POSITIONAL_OR_KEYWORD) for name in function.__sdfg_signature__()[0]]
            objname = False
        else:
            parameters = [(aname, arg.kind) for aname, arg in function.signature.parameters.items()]
            objname = function.objname

        nargs = len(posargs)
        arg_ind = 0
        # Track both positional arguments and function signature together
        for aname, sig_kind in parameters:
            if aname == objname:
                # Skip "self" argument
                continue

            # Variable-length arguments: obtain from the remainder of given_*
            if sig_kind is inspect.Parameter.VAR_POSITIONAL:
                vargs = posargs[arg_ind:]
                result.update({f"__arg{j}" for j, _ in enumerate(vargs)})
                # Shift arg_ind to the end
                arg_ind = len(posargs)
            elif sig_kind is inspect.Parameter.VAR_KEYWORD:
                vargs = {k for k in kwargs.keys() if k not in result}
                result.update({f"__kwarg_{k}" for k in vargs.keys()})
            # END OF VARIABLE-LENGTH ARGUMENTS
            elif sig_kind is inspect.Parameter.POSITIONAL_ONLY:
                if arg_ind < nargs:
                    result.add(aname)
                    arg_ind += 1
            elif sig_kind is inspect.Parameter.POSITIONAL_OR_KEYWORD:
                if arg_ind >= nargs:
                    if aname in kwargs:
                        result.add(aname)
                else:
                    result.add(aname)
                    arg_ind += 1
            elif sig_kind is inspect.Parameter.KEYWORD_ONLY:
                if aname in kwargs:
                    result.add(aname)

        return result

    def _function_argument(self, arg: ast.expr) -> None:
        """Include a statically resolved function operand in the ordinary call tree."""
        from dace.frontend.python.parser import DaceProgram  # parser imports preprocessing

        if not isinstance(arg, ast.Constant):
            return
        value = arg.value
        if isinstance(value, SDFG):
            self.closure.function_args.append(value.hash_sdfg())
            return
        if inspect.isbuiltin(value) or isinstance(value, numpy.ufunc):
            # Native functions have no Python body or closure to preprocess.
            self.closure.function_args.append(value)
            return
        if not (inspect.isfunction(value) or hasattr(value, "__sdfg__")):
            return
        try:
            program = DaceProgram._as_callback(value)
            names, _ = program.__sdfg_signature__()
            child = (
                program.closure_resolver({}, set(names), self.closure)
                if hasattr(program, "closure_resolver")
                else SDFGClosure()
            )
        except (TypeError, SyntaxError, OSError):
            # A replacement may consume the Python object directly. Graph conversion,
            # if requested by the replacement, reports its own source or syntax error.
            self.closure.function_args.append(value)
            return
        if not isinstance(program, DaceProgram):
            for name, array in program.__sdfg_closure__().items():
                child.closure_arrays[name] = (name, data.create_datadescriptor(array), lambda array=array: array, False)
        self.closure.depends_on_callers |= child.depends_on_callers
        self.closure.function_args.append((value, child.specialization()))
        self.closure.nested_closures.append((getattr(value, "__name__", type(value).__name__), child))

    def visit_Call(self, node: ast.Call):
        # Only parse calls to parsed SDFGConvertibles
        if not isinstance(node.func, ast.Constant):
            self.seen_calls.add(astutils.unparse(node.func))
            for arg in [*node.args, *(kw.value for kw in node.keywords)]:
                self._function_argument(arg)
            return self.generic_visit(node)
        if hasattr(node.func, "oldnode"):
            if isinstance(node.func.oldnode, ast.Call):
                self.seen_calls.add(astutils.unparse(node.func.oldnode.func))
            else:
                self.seen_calls.add(astutils.rname(node.func.oldnode))
        value = node.func.value

        if not hasattr(value, "__sdfg__") or isinstance(value, SDFG):
            return self.generic_visit(node)

        constant_args = self._eval_args(node)

        # Resolve nested closure as necessary
        qualname = None
        try:
            if id(value) in self.closure.closure_sdfgs:
                qualname, _ = self.closure.closure_sdfgs[id(value)]
            elif hasattr(node.func, "qualname"):
                qualname = node.func.qualname
            self.seen_calls.add(qualname)
            if hasattr(value, "closure_resolver"):
                # Get given arguments from signature and args/kwargs
                given_args = self._get_given_args(node, value)

                child = value.closure_resolver(constant_args, given_args, self.closure)
                self.closure.nested_closures.append((qualname, child))
                self.closure.callee_closures[id(value)] = (value, child)
                # The program uses these values as well, so that functions that ran before must not replace them
                self.closure.fixed_values.update(child.fixed_values)
                for guard, values in getattr(node, "rebound_guards", ()):
                    guard.values.update(child.fixed_values)
                    descriptions = ((each, describe_fixed_value(each)) for each in values)
                    guard.values.update((each, text) for each, text in descriptions if text is not None)
                self.closure.depends_on_callers |= child.depends_on_callers
            else:
                self.closure.nested_closures.append((qualname, SDFGClosure()))
        except (DaceRecursionError, DaceUsageError):  # Parsing failed in a nested context, raise
            raise
        except Exception as ex:  # Parsing failed (anything can happen here)
            optional_qname = ""
            if qualname is not None:
                optional_qname = f' ("{qualname}")'
            warnings.warn(
                f"Preprocessing SDFGConvertible {value}{optional_qname} failed with {type(ex).__name__}: {ex}"
            )
            if Config.get_bool("frontend", "raise_nested_parsing_errors"):
                raise
            if id(value) in self.closure.closure_sdfgs:
                del self.closure.closure_sdfgs[id(value)]
            # Return old call AST instead
            if not hasattr(node.func, "oldnode"):
                if not self.native_callbacks or not hasattr(value, "f"):
                    raise
                self._call_in_python(node, value)
                return self.generic_visit(node)

            # If callback exists, use callback name
            if hasattr(node.func, "cbname"):
                self.seen_calls.add(node.func.cbname)
                newnode = ast.Name(id=node.func.cbname, ctx=ast.Load())
                newnode.oldnode = node.func.oldnode
                node.func = ast.copy_location(newnode, node.func)
            else:
                # Revert to old call AST
                node.func = node.func.oldnode.func

        return self.generic_visit(node)

    def _call_in_python(self, node: ast.Call, program: Any) -> None:
        """Replaces a program in a call by its original function, which runs in a callback."""
        source = getattr(node.func, "qualname", None) or program.f.__name__
        try:
            original = ast.parse(source, mode="eval").body
        except SyntaxError:
            original = ast.Name(id=program.f.__name__, ctx=ast.Load())
        if isinstance(original, ast.Call):  # The name of an embedded callable can be the whole call
            original = original.func
        function = python_function(program)
        base = name = "__python_" + re.sub(r"\W+", "_", astutils.unparse(original)).strip("_")
        suffixes = itertools.count()
        while name in self.closure.callbacks and self.closure.callbacks[name][1] != function:
            name = f"{base}_{next(suffixes)}"
        self.closure.callbacks[name] = (astutils.unparse(original), function, False)
        self.seen_calls.add(name)
        replacement = ast.copy_location(ast.Name(id=name, ctx=ast.Load()), node.func)
        replacement.oldnode = original
        node.func = replacement


class ArrayClosureResolver(ast.NodeVisitor):
    def __init__(self, closure: SDFGClosure):
        self.closure = closure
        self.arrays: set[str] = set()
        self.names: set[str] = set()  #: All names in the program

    def visit_Name(self, node: ast.Name):
        if node.id in self.closure.closure_arrays:
            self.arrays.add(node.id)
        self.generic_visit(node)


class DisallowedAssignmentChecker(ast.NodeVisitor):
    """
    Tests a pre-processed program for disallowed assignments to compile-time constants, and raises a
    ``DaceSyntaxError`` exception if one is found.
    """

    def __init__(self, filename: str, allow_double_starred: bool = False, constants: Iterable[str] = ()) -> None:
        """
        :param filename: The name of the source file.
        :param allow_double_starred: Whether to allow calls with double-starred arguments.
        :param constants: The names of parameters that the user declared as constant.
        """
        super().__init__()
        self.constants = frozenset(constants)
        self.allow_double_starred = allow_double_starred
        self.visitor = NamedTuple("Visitor", [("filename", str)])
        self.visitor.filename = filename

    def _check_assignment_target(self, node: ast.expr, parent_node: ast.AST):
        if hasattr(node, "qualname"):
            error_type = DaceUsageError if node.qualname in self.constants else DaceSyntaxError
            raise error_type(
                self.visitor,
                parent_node,
                f'Trying to assign to a compile-time constant "{node.qualname}", which is '
                "disallowed. Refer to the Frequently Asked Questions in the documentation on how to avoid this issue.",
            )

    def visit_Assign(self, node: ast.Assign):
        for target in node.targets:
            self._check_assignment_target(target, node)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign):
        self._check_assignment_target(node.target, node)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign):
        self._check_assignment_target(node.target, node)
        self.generic_visit(node)

    def visit_NamedExpr(self, node):
        self._check_assignment_target(node.target, node)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call):
        if not self.allow_double_starred and any(k.arg is None for k in node.keywords):
            raise DaceSyntaxError(
                self.visitor,
                node,
                "Double-starred (dictionary unpacking, e.g., `**a`) arguments are currently unsupported.",
            )
        self.generic_visit(node)


class AugAssignExpander(ast.NodeTransformer):
    def visit_AugAssign(self, node: ast.AugAssign) -> ast.Assign:
        target = self.generic_visit(node.target)
        value = self.generic_visit(node.value)
        newvalue = ast.copy_location(ast.BinOp(left=astutils.copy_tree(target), op=node.op, right=value), value)
        return ast.copy_location(ast.Assign(targets=[target], value=newvalue), node)


#: Statements that the new frontend cannot run, not even in a callback, unless they belong to a nested function
DISALLOWED_STATEMENTS = frozenset({"Yield", "YieldFrom", "Await"})

#: Statements of functions without a decorator for which calling the entire function in a callback is preferable
CALLEE_DISALLOWED_STATEMENTS = DISALLOWED_STATEMENTS | {"ClassDef", "Try", "TryStar"}


def next_frontend_options() -> dict[str, Any]:
    """The arguments of :func:`preprocess_dace_program` with which the new frontend preprocesses programs."""
    return {
        "disallowed_stmts": DISALLOWED_STATEMENTS,
        "preserve_raises": Config.get("frontend", "raise_statements") != "ignore_all",
        "preserve_fstrings": True,
        "preserve_uninlinable_context_managers": True,
        "native_iterators": True,
        "read_rebound_values": True,
        "native_callbacks": True,
    }


class ImportResolver:
    """
    Runs the ``import`` statements of a program while it is parsed, and adds what they define to the global names.

    Only imports that always run and that are the only definition of their names are resolved. All others remain in the
    program, where they become callbacks: those in branches, loops and ``try`` statements, those that fail, and those
    whose names are also assigned elsewhere.
    """

    def __init__(
        self,
        tree: ast.FunctionDef,
        package: str | None,
        global_vars: dict[str, Any],
        modules: dict[str, str],
        namespace: folding.Namespace,
    ):
        """
        :param tree: The program.
        :param package: The package that contains the program, which relative imports refer to.
        :param global_vars: The global names of the program, which are extended.
        :param modules: A mapping from the names of modules to their real names, which is extended.
        :param namespace: Receives functions that look up the current values of imported names.
        """
        self.namespace = namespace
        self.package = package
        self.global_vars = global_vars
        self.modules = modules
        arguments = tree.args
        self.parameters = {each.arg for each in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)}
        nodes = list(ast.walk(tree))
        #: What each name can refer to after an import. Several imports of one package define the same name
        self.imports: dict[str, set[Any]] = {}
        for node in nodes:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias, name in zip(node.names, self._names(node)):
                    if node not in tree.body:
                        target = node  # It may not run
                    elif isinstance(node, ast.ImportFrom):
                        target = node.level, node.module, alias.name
                    else:
                        target = alias.name if alias.asname else name
                    self.imports.setdefault(name, set()).add(target)
        self.assigned = {node.id for node in nodes if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load)}
        self.assigned |= {node.arg for node in nodes if isinstance(node, ast.arg)}
        self.assigned |= {
            node.name for node in nodes if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        self.assigned |= {name for node in nodes if isinstance(node, (ast.Global, ast.Nonlocal)) for name in node.names}

    def resolve(self, body: list[ast.stmt]) -> list[ast.stmt]:
        """Resolves the imports in the body of the program."""
        result = [
            self._visit_import(statement) if isinstance(statement, (ast.Import, ast.ImportFrom)) else statement
            for statement in body
        ]
        # Names that the program imports when it runs are local variables, and hide global ones. A parameter with a
        # constant value has this value until the import runs (see :func:`_remove_assigned_names`)
        from dace.frontend.python.nextgen.canonical.name_flow import name_flow  # Avoid import loop

        remaining = {
            name
            for statement in result
            for node in ast.walk(statement)
            if isinstance(node, (ast.Import, ast.ImportFrom))
            for name in self._names(node)
        }
        for name in remaining:
            self.modules.pop(name, None)
        # The names that nested functions import are local to them (see :meth:`GlobalResolver.visit_alias`)
        for name in (remaining & name_flow(result).bound) - self.parameters:
            self.global_vars.pop(name, None)
        return result

    @staticmethod
    def _names(node: ast.Import | ast.ImportFrom) -> list[str]:
        """The names that an import defines."""
        if isinstance(node, ast.ImportFrom):
            return [alias.asname or alias.name for alias in node.names]
        return [alias.asname or alias.name.partition(".")[0] for alias in node.names]

    def _visit_import(self, node: ast.Import | ast.ImportFrom) -> ast.stmt:
        if any(name in self.assigned or len(self.imports[name]) > 1 for name in self._names(node)):
            return node
        try:
            values = self._import(node)
        except Exception:  # Importing a module can run any code. The program raises the exception as well
            return node
        for name, (value, evaluate) in values.items():
            self.global_vars[name] = value
            self.namespace.imported[name] = evaluate
            self.modules.pop(name, None)
            if isinstance(value, types.ModuleType):
                self.modules[name] = value.__name__
            elif isinstance(value, symbolic.symbol):
                self.global_vars[value.name] = value
        return ast.copy_location(ast.Pass(), node)

    def _import(self, node: ast.Import | ast.ImportFrom) -> dict[str, tuple[Any, Callable[[], Any]]]:
        """Returns the names that an import defines, their values, and functions that look up the current values."""
        result: dict[str, tuple[Any, Callable[[], Any]]] = {}
        if isinstance(node, ast.Import):
            for alias, defined in zip(node.names, self._names(node)):
                importlib.import_module(alias.name)
                evaluate = functools.partial(sys.modules.__getitem__, alias.name if alias.asname else defined)
                result[defined] = evaluate(), evaluate
            return result
        names = [alias.name for alias in node.names]
        module = __import__(node.module or "", {"__package__": self.package}, None, names, node.level)
        for alias in node.names:
            evaluate = functools.partial(_imported_attribute, module, alias.name)
            result[alias.asname or alias.name] = evaluate(), evaluate
        return result


def _imported_attribute(module: types.ModuleType, name: str) -> Any:
    """What ``from module import name`` currently defines."""
    return getattr(sys.modules.get(module.__name__, module), name)


def walk_own_scope(node: ast.AST) -> Iterator[ast.AST]:
    """Like :func:`ast.walk`, without the bodies of nested functions."""
    remaining = [node]
    while remaining:
        each = remaining.pop()
        yield each
        if isinstance(each, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            remaining += [each.args, *getattr(each, "decorator_list", ())]
        else:
            remaining += ast.iter_child_nodes(each)


def find_disallowed_statements(node: ast.AST, stmts=None, native_callbacks: bool = False):
    """
    Finds a statement that a frontend cannot run.

    :param node: The function.
    :param stmts: The names of the disallowed types of nodes.
    :param native_callbacks: Whether the frontend can run any statement in a callback, which includes calls with
                             double-starred arguments, and the definition of a nested function with any contents.
    :return: The name of the type of the first disallowed node, or None.
    """
    if stmts is None:
        from dace.frontend.python.newast import DISALLOWED_STMTS  # Avoid import loop

        stmts = DISALLOWED_STMTS
    # Skip everything until the function contents (in case there are disallowed statements in a decorator)
    if isinstance(node, ast.Module) and isinstance(node.body[0], ast.FunctionDef):
        nodes = node.body[0].body
    else:
        nodes = [node]

    for topnode in nodes:
        for subnode in walk_own_scope(topnode) if native_callbacks else ast.walk(topnode):
            # Found disallowed statement
            if type(subnode).__name__ in stmts:
                return type(subnode).__name__

            # Calls with double-starred arguments (**args)
            if isinstance(subnode, ast.Call) and not native_callbacks:
                if any(k.arg is None for k in subnode.keywords):
                    return type(subnode).__name__
    return None


@functools.lru_cache(maxsize=1, typed=True)
def mpi4py_is_usable() -> bool:
    """Whether ``mpi4py.MPI`` can actually be imported.

    Installed is not the same as usable. An mpi4py wheel carries no MPI of its own -- it ``dlopen``s
    ``libmpi`` when the ``MPI`` submodule is first imported -- so on a machine with the package but
    no MPI runtime that import raises ``RuntimeError: cannot load MPI library``, NOT ``ImportError``.
    A caller that only guards for ``ImportError`` then lets that escape, and every ``@dace.program``
    fails to parse on a machine that merely has a stray ``pip install mpi4py``. Both cases mean the
    same thing to DaCe -- there is no MPI -- so both answer False here.

    Importing the submodule does not initialize MPI, so this stays side-effect-free on the parse path.
    """
    try:
        from mpi4py import MPI  # noqa: F401
    except Exception:  # noqa: BLE001 -- any failure to reach MPI means it is unavailable
        return False
    return True


class MPIResolver(ast.NodeTransformer):
    """Resolves mpi4py-related constants, e.g., mpi4py.MPI.COMM_WORLD."""

    def __init__(self, globals: dict[str, Any]):
        from mpi4py import MPI

        self.globals = globals
        self.MPI = MPI
        self.parents = {}
        self.parent = None

    def visit(self, node):
        self.parents[node] = self.parent
        self.parent = node
        node = super().visit(node)
        if isinstance(node, ast.AST):
            self.parent = self.parents[node]
        return node

    def visit_Name(self, node: ast.Name) -> ast.Name | ast.Attribute:
        self.generic_visit(node)
        if node.id in self.globals:
            obj = self.globals[node.id]
            if isinstance(obj, self.MPI.Comm):
                lattr = ast.Attribute(ast.Name(id="mpi4py", ctx=ast.Load), attr="MPI")
                if obj is self.MPI.COMM_NULL:
                    newnode = ast.copy_location(ast.Attribute(value=lattr, attr="COMM_NULL"), node)
                    self.parents[newnode] = self.parents[node]
                    return newnode
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.Attribute:
        self.generic_visit(node)
        if isinstance(node.attr, str) and node.attr == "Request":
            try:
                val = astutils.evalnode(node, self.globals)
                if val is self.MPI.Request and not isinstance(self.parents[node], ast.Attribute):
                    newnode = ast.copy_location(
                        ast.Attribute(value=ast.Name(id="dace", ctx=ast.Load), attr="MPI_Request"), node
                    )
                    self.parents[newnode] = self.parents[node]
                    return newnode
            except SyntaxError:
                pass
        return node


class ReadonlyCallConverter(ast.NodeTransformer):
    """
    Replaces ``dace.readonly(f)(x)`` by ``f(x)``, with the attribute ``is_readonly`` on the call. The declaration only
    applies to this call, so ``f`` itself is not marked.
    """

    def __init__(self, global_vars: dict[str, Any]) -> None:
        self.global_vars = global_vars

    def visit_Call(self, node: ast.Call) -> ast.AST:
        node = self.generic_visit(node)
        declaration = node.func
        if not isinstance(declaration, ast.Call) or len(declaration.args) != 1 or declaration.keywords:
            return node
        if isinstance(declaration.args[0], ast.Starred) or not self._is_readonly(declaration.func):
            return node
        node.func = declaration.args[0]
        node.is_readonly = True
        return node

    def _is_readonly(self, function: ast.expr) -> bool:
        from dace.frontend.python.interface import readonly  # Avoid import loop

        if isinstance(function, ast.Name):
            return self.global_vars.get(function.id) is readonly
        if not isinstance(function, ast.Attribute) or not isinstance(function.value, ast.Name):
            return False
        module = self.global_vars.get(function.value.id)
        return isinstance(module, types.ModuleType) and vars(module).get(function.attr) is readonly


class ConsumeLoopConverter(ast.NodeTransformer):
    """Rewrites a consume loop into the consume scope it stands for.

    ``for element, pe in dace.consume(S, num_pes, ...): body`` becomes ``@dace.consumescope(S, num_pes, ...)``
    ``def consume_S(element, pe): body``.
    Runs after ``ModuleResolver``, so that the iterator reads ``dace.consume`` under any import name.
    """

    def visit_For(self, node: ast.For) -> ast.AST:
        node = self.generic_visit(node)
        if not isinstance(node.iter, ast.Call) or astutils.rname(node.iter.func) != "dace.consume":
            return node
        if node.orelse:
            raise DaceUsageError(None, node, "A consume loop cannot have an else clause")
        if not isinstance(node.target, ast.Tuple) or len(node.target.elts) != 2:
            raise DaceUsageError(
                None, node, "A consume loop iterates over an element and a processing element index: for x, pe in ..."
            )
        element, pe = node.target.elts
        if not isinstance(element, ast.Name) or not isinstance(pe, ast.Name):
            raise DaceUsageError(None, node, "The targets of a consume loop must be names")
        stream = node.iter.args[0] if node.iter.args else None
        label = f"consume_{stream.id}" if isinstance(stream, ast.Name) else f"consume_{node.lineno}"
        decorator = ast.Call(
            func=ast.Attribute(value=ast.Name(id="dace", ctx=ast.Load()), attr="consumescope", ctx=ast.Load()),
            args=node.iter.args,
            keywords=node.iter.keywords,
        )
        arguments = ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg=element.id), ast.arg(arg=pe.id)],
            kwonlyargs=[],
            kw_defaults=[],
            defaults=[],
        )
        function = ast.FunctionDef(name=label, args=arguments, body=node.body, decorator_list=[decorator], returns=None)
        function.type_params = []
        return ast.copy_location(ast.fix_missing_locations(ast.copy_location(function, node)), node)


class ModuloConverter(ast.NodeTransformer):
    """Rewrites Python's ``a % b`` to ``PyMod(a, b)``, since a bare ``%`` in an SDFG is C's."""

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        node = self.generic_visit(node)
        if not isinstance(node.op, ast.Mod):
            return node
        if isinstance(node.left, ast.JoinedStr) or (
            isinstance(node.left, ast.Constant) and isinstance(node.left.value, str)
        ):
            return node
        call = ast.Call(func=ast.Name(id="PyMod", ctx=ast.Load()), args=[node.left, node.right], keywords=[])
        return ast.copy_location(call, node)


@dataclass
class LocalNames:
    """
    New names for the local variables of a function, which avoid conflicts with names of the code that calls it.
    """

    #: The new name of each local variable or parameter to rename
    renamed: dict[str, str]
    #: Names of parameters that the function assigns, which become local variables that are initialized with the parameter
    assigned: dict[str, str]

    def parameter(self, name: str) -> str:
        """The new name of a parameter."""
        return self.assigned.get(name, self.renamed.get(name, name))

    def apply(self, function: ast.FunctionDef) -> None:
        """Renames the variables of a function in place."""
        arguments = function.args
        for argument in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs):
            argument.arg = self.parameter(argument.arg)
        for statement in function.body:
            for node in ast.walk(statement):
                if isinstance(node, ast.Name):
                    node.id = self.renamed.get(node.id, node.id)
                elif isinstance(node, ast.arg):
                    node.arg = self.renamed.get(node.arg, node.arg)
        copies = [
            ast.Assign(
                targets=[ast.Name(self.renamed.get(name, name), ast.Store())], value=ast.Name(parameter, ast.Load())
            )
            for name, parameter in self.assigned.items()
        ]
        for statement in copies:
            ast.fix_missing_locations(ast.copy_location(statement, function.body[0]))
        function.body[:0] = copies


def _check_constant_parameters(function: ast.FunctionDef, constants: set[str]) -> None:
    """
    Checks that a function does not assign parameters with the type hint ``dace.compiletime``. Other parameters whose
    value is known become local variables (see :func:`_remove_assigned_names`).

    :raises DaceUsageError: If there is such an assignment.
    """
    from dace.frontend.python.nextgen.canonical.name_flow import name_flow  # Avoid import loop

    for statement in function.body:
        assigned = name_flow(statement).bound & constants
        if assigned:
            raise DaceUsageError(
                None,
                statement,
                f'Trying to assign to a compile-time constant "{min(assigned)}". Remove the type hint '
                "``dace.compiletime``, or use another name for the new value.",
            )


def _remove_assigned_names(
    function: ast.FunctionDef, known_values: dict[str, Any], imported: Iterable[str]
) -> dict[str, Any]:
    """
    Removes the names that a function assigns from a dictionary of names with a known value. The value of a parameter,
    such as a default value or ``None``, is only valid until the first assignment, which may be in a branch or loop
    (``if x is None: x = 1``). A global variable with the same name as a local variable is never read.

    :param function: The function.
    :param known_values: The global variables and constant parameters of the function, which is modified.
    :param imported: Names from ``import`` statements that were resolved while parsing, which are not removed.
    :return: The values of the removed parameters.
    """
    from dace.frontend.python.nextgen.canonical.name_flow import name_flow  # Avoid import loop

    nodes = [node for statement in function.body for node in ast.walk(statement)]
    declared_global = {name for node in nodes if isinstance(node, ast.Global) for name in node.names}
    assigned = name_flow(function.body).bound - declared_global - set(imported)
    arguments = function.args
    parameters = [argument.arg for argument in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)]
    removed = {name: known_values.pop(name) for name in assigned & known_values.keys()}
    return {name: removed[name] for name in parameters if name in removed}


def _assign_initial_values(
    function: ast.FunctionDef, initial_values: dict[str, Any], closure_resolver: GlobalResolver
) -> None:
    """Assigns constant parameters to local variables at the start of a function (see :func:`_remove_assigned_names`)."""
    if not initial_values:
        return
    start = 1 if ast.get_docstring(function) is not None else 0
    location = function.body[0]
    assignments = []
    for name, value in initial_values.items():
        name_node = ast.copy_location(ast.Name(name, ast.Load()), location)
        node = closure_resolver.global_value_to_node(value, name_node, name, recurse=True, keep_object=True)
        if node is None:  # For example, a list with objects
            node = astutils.create_constant(value)
        assignment = ast.Assign(targets=[ast.Name(name, ast.Store())], value=node)
        assignments.append(ast.fix_missing_locations(ast.copy_location(assignment, location)))
    function.body[start:start] = assignments


def _uses_caller_scope(tree: ast.AST) -> bool:
    """Whether a function calls built-in functions that access the variables of the function that calls them."""
    names = {"globals", "locals", "vars", "dir", "exec", "eval"}
    calls = (node for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name))
    return any(call.func.id in names and not _is_closed_expression(call) for call in calls)


def _is_closed_expression(call: ast.Call) -> bool:
    """Whether a call evaluates a known expression without variables, such as ``eval("lambda x: x + 1")``."""
    if call.func.id != "eval" or len(call.args) != 1 or call.keywords or not isinstance(call.args[0], ast.Constant):
        return False
    try:
        tree = ast.parse(call.args[0].value, mode="eval")
    except (SyntaxError, TypeError, ValueError):
        return False
    used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    return used <= {node.arg for node in ast.walk(tree) if isinstance(node, ast.arg)}


def _array_of_closure(namespace: folding.Namespace | None, source: str, value: Any) -> Any:
    """
    The array that an expression refers to now.

    :param namespace: The current values of names.
    :param source: The expression.
    :param value: The array when the program was parsed, which stays alive because closures refer to it by its ``id``.
    """
    return value if namespace is None else namespace.evaluate(source)


def _record_names(
    names: Iterable[str], values: dict[str, Any], resolver: GlobalResolver, only_objects: bool = False
) -> None:
    """
    Records the global objects that a program refers to by name, since callbacks contain the objects themselves.

    :param names: The names.
    :param values: The values of global names.
    :param resolver: Collects what the program depends on.
    :param only_objects: If True, ignores containers and constants, which only matter if they are still used after
                         preprocessing.
    """
    namespace = resolver.closure.namespace
    code = namespace.function.__code__
    local = {*code.co_varnames, *code.co_cellvars} - values.keys()  # They hide global variables with the same name
    for name in names:
        if name in namespace.kept or name in local:
            continue
        if name not in values and name not in namespace.function.__globals__:
            continue
        # Names that are defined after the program are only looked up when it is lowered
        value = values.get(name, namespace.function.__globals__.get(name))
        if isinstance(value, (types.ModuleType, ast.AST)):
            continue
        # Other checks, such as ``dtypes.is_array``, could run ``__getattr__`` of the object
        if hasattr(builtins, name) and value is getattr(builtins, name) or is_array(value):
            continue
        plain_types = (
            bool,
            numbers.Number,
            str,
            bytes,
            type(None),
            list,
            tuple,
            dict,
            set,
            sympy.Basic,
            dtypes.typeclass,
        )
        is_plain = isinstance(value, plain_types)
        if not (only_objects and is_plain):
            resolver.record(name)


def preprocess_dace_program(
    f: Callable[..., Any],
    argtypes: dict[str, data.Data],
    global_vars: dict[str, Any],
    modules: dict[str, Any],
    resolve_functions: bool = False,
    parent_closure: SDFGClosure | None = None,
    default_args: set[str] | None = None,
    disallowed_stmts: set[str] | None = None,
    preserve_raises: bool = False,
    preserve_fstrings: bool = False,
    preserve_uninlinable_context_managers: bool = False,
    native_iterators: bool = False,
    local_names: "LocalNames | None" = None,
    read_rebound_values: bool = False,
    rebound_values: frozenset[ReboundValue] = frozenset(),
    constant_names: Iterable[str] = (),
    current_constants: Callable[[], dict[str, Any]] | None = None,
    native_callbacks: bool = False,
) -> tuple[PreprocessedAST, SDFGClosure]:
    """
    Preprocesses a ``@dace.program`` and all its nested functions, returning
    a preprocessed AST object and the closure of the resulting SDFG.

    :param f: A Python function to parse.
    :param argtypes: An dictionary of (name, type) for the given
                        function's arguments, which may pertain to data
                        nodes or symbols (scalars).
    :param global_vars: A dictionary of global variables in the closure
                        of ``f``.
    :param modules: A dictionary from an imported module name to the
                    module itself.
    :param constants: A dictionary from a name to a constant value.
    :param resolve_functions: If True, treats all global functions defined
                                outside of the program as returning constant
                                values.
    :param parent_closure: If not None, represents the closure of the parent of
                           the currently processed function.
    :param default_args: If not None, defines a list of unspecified default arguments.
    :param preserve_raises: If True, keep ``raise`` statements in the
                            preprocessed AST for downstream frontends to
                            handle explicitly.
    :param preserve_fstrings: If True, keep non-constant f-string AST nodes
                              in the preprocessed AST for downstream
                              frontends to handle explicitly.
    :param preserve_uninlinable_context_managers: If True, leave ``with`` /
                              ``async with`` statements in the AST when the
                              context manager cannot be created at compile
                              time, so downstream frontends can decide how to
                              handle them.
    :param native_iterators: If True, inline generator functions, and keep loops over ``enumerate``, ``zip`` and
                             ``reversed`` of ranges instead of unrolling them.
    :param local_names: If given, renames local variables and parameters of the function. ``argtypes``, ``global_vars``
                        and ``default_args`` must use the new names.
    :param read_rebound_values: If True, reads attributes and global variables at run time if a called function may have
                                assigned them, instead of replacing them by their values.
    :param rebound_values: Values that may have changed before a caller calls this function.
    :param constant_names: The names of parameters whose values are part of ``global_vars``.
    :param current_constants: Returns the values of these parameters in the current call, if the function is the program
                              itself.
    :param native_callbacks: If True, keeps statements that only the Python interpreter can run for the frontend, which
                             creates callbacks: assignments to variables of other scopes and to attributes of objects,
                             calls with double-starred arguments, and calls to programs that cannot be parsed. If there
                             is a caller, a function with such an assignment is not parsed, as the caller can call it in
                             a callback.
    :return: A 2-tuple of the AST and its reduced (used) closure.
    """
    src_ast, src_file, src_line, src = astutils.function_to_ast(f)
    constant_parameters = {
        name for name, hint in getattr(f, "__annotations__", {}).items() if is_compiletime_hint(hint)
    }
    if native_callbacks and constant_parameters:
        _check_constant_parameters(src_ast.body[0], constant_parameters)
    namespace = folding.Namespace(f, global_vars, constant_names, current_constants)
    original_names = {node.id for node in ast.walk(src_ast) if isinstance(node, ast.Name)}
    if local_names is not None:
        local_names.apply(src_ast.body[0])

    runs_assignments = native_callbacks and parent_closure is None
    if runs_assignments:
        from dace.frontend.python.nextgen.canonical.outer_variables import replace_outer_variables  # Avoid import loop

        src_ast, shared_objects = replace_outer_variables(src_ast, f)
        global_vars.update(shared_objects)
        namespace.kept.update(shared_objects)
    elif native_callbacks and any(
        isinstance(node, (ast.Global, ast.Nonlocal)) for each in src_ast.body[0].body for node in ast.walk(each)
    ):
        raise TypeError(f'"{f.__name__}" ({src_file}:{src_line}) assigns variables of another scope')

    if native_callbacks:
        src_ast = ReadonlyCallConverter(global_vars).visit(src_ast)

    # Resolve data structures
    src_ast = StructTransformer(global_vars).visit(src_ast)
    src_ast = TypeAliasResolver(src_file).visit(src_ast)

    if native_iterators:
        # The canonicalization of the new frontend imports this module
        from dace.frontend.python.nextgen.canonical.generators import GeneratorInliner

        src_ast = GeneratorInliner(global_vars, modules, argtypes).visit(src_ast)

    if disallowed_stmts is not None and "Import" not in disallowed_stmts:
        function = src_ast.body[0]
        imports = ImportResolver(function, f.__globals__.get("__package__"), global_vars, modules, namespace)
        function.body = imports.resolve(function.body)

    src_ast = ModuleResolver(modules).visit(src_ast)
    src_ast = ConsumeLoopConverter().visit(src_ast)
    # Convert modules after resolution
    for mod, modval in modules.items():
        if mod == "builtins":
            continue
        newmod = global_vars[mod]
        # del global_vars[mod]
        global_vars[modval] = newmod

    # Guard the availability check only, so a genuine error inside the visitor still surfaces.
    if mpi4py_is_usable():
        src_ast = MPIResolver(global_vars).visit(src_ast)

    # Resolve constants to their values (if they are not already defined in this scope)
    # and symbols to their names
    local_names = argtypes.keys() - (default_args or ())
    # A lambda can close over a local assigned later. A global with the same
    # spelling is shadowed throughout the function, even before the assignment.
    if f.__code__.co_cellvars:
        local_names.update(set(f.__code__.co_cellvars) - inspect.signature(f).parameters.keys())
    resolved = {k: v for k, v in global_vars.items() if k not in local_names and k != "_"}
    # In the new frontend, a name that the function assigns is always a local variable, and never the value of a global
    # variable or constant parameter
    initial_values = _remove_assigned_names(src_ast.body[0], resolved, namespace.imported) if native_iterators else {}
    closure_resolver = GlobalResolver(
        resolved,
        resolve_functions,
        default_args=default_args,
        preserve_raises=preserve_raises,
        preserve_fstrings=preserve_fstrings,
        preserve_attribute_targets=read_rebound_values,
        namespace=namespace,
        only_pure_calls=read_rebound_values,
        run_coroutines=not native_callbacks,
        preserve_assigned_values=runs_assignments,
    )
    _record_names(original_names, resolved, closure_resolver, only_objects=True)

    _assign_initial_values(src_ast.body[0], initial_values, closure_resolver)

    rebound_value_reader = None
    if read_rebound_values:
        session = parse_session.current_session()
        analysis = session.call_analysis if session is not None else CallAnalysis()
        objects = [name for name, desc in argtypes.items() if isinstance(desc.dtype, dtypes.pyobject)]
        rebound_value_reader = ReboundValueReader(
            f, resolved, closure_resolver.closure, rebound_values, analysis, objects
        )

    # Append element to call stack and handle max recursion depth
    if parent_closure is not None:
        fid = id(f)
        if fid in parent_closure.callstack:
            parent_closure.depends_on_callers = True
            raise DaceRecursionError(fid)
        if len(parent_closure.callstack) > Config.get("frontend", "implicit_recursion_depth"):
            parent_closure.depends_on_callers = True
            raise TypeError(
                "Implicit (automatically parsed) recursion depth "
                "exceeded. Functions below this call will not be "
                "parsed. To change this setting, modify the value "
                "`frontend.implicit_recursion_depth` in .dace.conf"
            )

        closure_resolver.closure.callstack = parent_closure.callstack + [fid]

    # Find disallowed AST nodes
    if disallowed_stmts is None:
        disallowed = find_disallowed_statements(src_ast)
    elif disallowed_stmts:
        disallowed = find_disallowed_statements(src_ast, disallowed_stmts, native_callbacks)
    else:
        disallowed = None  # Empty set means nothing is disallowed
    if disallowed and native_callbacks and parent_closure is None:
        raise TypeError(
            f'The function "{f.__name__}" ({src_file}:{src_line}) cannot be compiled, because it contains '
            f"an expression of type {disallowed}: only the Python interpreter can suspend a function"
        )
    if disallowed:
        raise TypeError(
            f'Converting function "{f.__name__}" ({src_file}:{src_line}) to callback due to disallowed '
            f"keyword: {disallowed}"
        )

    passes = int(Config.get("frontend", "preprocessing_passes"))
    if passes >= 0:
        gen = range(passes)
    else:  # Run until the code stops changing

        def check_code(src_ast):
            old_src = ast.dump(src_ast)
            i = 0
            while True:
                yield i
                new_src = ast.dump(src_ast)
                if new_src == old_src:
                    return
                old_src = new_src
                i += 1

        gen = check_code(src_ast)

    for pass_num in gen:
        try:
            if rebound_value_reader is not None:
                src_ast = rebound_value_reader.apply(src_ast)
            closure_resolver.toplevel_function = True
            src_ast = closure_resolver.visit(src_ast)
            DisallowedAssignmentChecker(src_file, native_callbacks, constant_parameters).visit(src_ast)
            src_ast = LoopUnroller(resolved, src_file, closure_resolver, keep_ranges=native_iterators).visit(src_ast)
            src_ast = ExpressionInliner(resolved, src_file, closure_resolver).visit(src_ast)
            src_ast = ContextManagerInliner(
                resolved,
                src_file,
                closure_resolver,
                preserve_uninlinable_context_managers=preserve_uninlinable_context_managers,
            ).visit(src_ast)
            src_ast = ConditionalCodeResolver(resolved, closure_resolver).visit(src_ast)
            src_ast = DeadCodeEliminator().visit(src_ast)
        except Exception:
            if Config.get_bool("frontend", "verbose_errors"):
                print(f"VERBOSE: Failed to preprocess (pass #{pass_num}) the following program:")
                print(astutils.unparse(src_ast))
            raise

    if rebound_value_reader is not None:
        src_ast = rebound_value_reader.insert_reads(src_ast)

    try:
        # Names that the function assigns are local variables, even if there is a global with the same name
        assigned = {
            node.id for node in ast.walk(src_ast) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
        }
        names = {k: v for k, v in resolved.items() if k not in assigned}
        ctr = CallTreeResolver(closure_resolver, names, native_callbacks)
        ctr.visit(src_ast)
    except DaceRecursionError as ex:
        if id(f) == ex.fid:
            raise TypeError("Parsing failed due to recursion in a data-centric context called from this function")
        else:
            raise ex
    if rebound_value_reader is not None:
        src_ast = rebound_value_reader.remove_unused_checks(src_ast)
    used_arrays = ArrayClosureResolver(closure_resolver.closure)
    used_arrays.visit(src_ast)

    _record_names(used_arrays.names, resolved, closure_resolver)

    # Filter out arrays that are not used after dead code elimination
    closure_resolver.closure.closure_arrays = {
        k: v for k, v in closure_resolver.closure.closure_arrays.items() if k in used_arrays.arrays
    }

    # Filter out callbacks that were removed after dead code elimination
    closure_resolver.closure.callbacks = {
        k: v for k, v in closure_resolver.closure.callbacks.items() if k in ctr.seen_calls
    }

    # Filter remaining global variables according to type and scoping rules
    program_globals = {k: v for k, v in global_vars.items() if k not in argtypes}

    # Objects kept by the resolver (``keep_object``) live only in the resolved globals
    program_globals.update({k: v for k, v in resolved.items() if k not in global_vars})

    # Fill in data descriptors from closure arrays
    argtypes.update({arrname: v[1] for arrname, v in closure_resolver.closure.closure_arrays.items()})

    # Combine nested closures with the current one
    closure_resolver.closure.combine_nested_closures((*f.__code__.co_varnames, *f.__code__.co_cellvars))

    _bind_local_functions(src_ast.body[0], f.__code__.co_cellvars)
    past = PreprocessedAST(src_file, src_line, src, src_ast, program_globals)

    return past, closure_resolver.closure
