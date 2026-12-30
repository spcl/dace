# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Canonicalization passes, which reduce a preprocessed Python AST to the Canonical Python AST (CPA) subset defined in
:mod:`~dace.frontend.python.nextgen.canonical.cpa`.

:func:`default_passes` fixes the order, which matters:

- :class:`RecognizeExplicitDataflow` runs before all passes that change expressions, so that no other pass rewrites the bodies of tasklets.
- :class:`DetectAccumulations` and :class:`NormalizeMapUpdates` precede the passes that move the read of ``b`` in
  ``b = b + x`` out of the statement.
- :class:`DesugarStatements` and :class:`NormalizeLoops` leave fewer forms of statements for :class:`ANFTransform`,
  which hoists compound subexpressions into temporaries.
- All of them keep the order of evaluation (see :mod:`~dace.frontend.python.nextgen.canonical.effects`).
- :class:`MarkOpaque` wraps whatever is still not canonical, which makes the stage total, and :class:`BatchOpaque`
  merges the results.
"""

import ast
import builtins
import copy
import sys
from collections.abc import Callable

import numpy

from dace import dtypes
from dace.frontend.common import op_repository as oprepo
from dace.frontend.python import astutils, iterators
from dace.frontend.python.common import DaceUsageError
from dace.frontend.python.nextgen import provenance
from dace.frontend.python.nextgen.canonical import cpa
from dace.frontend.python.nextgen.canonical.cpa import (
    CANONICAL_LEAVES,
    ExplicitConsume,
    ExplicitTasklet,
    NamedRegionStmt,
    OpaqueStmt,
)
from dace.frontend.python.nextgen.canonical.effects import ShadowedName, is_settled, let, let_parts, may_have_effects
from dace.frontend.python.nextgen.canonical.exits import extract_exits
from dace.frontend.python.nextgen.canonical.name_flow import name_flow
from dace.frontend.python.nextgen.semantics.calls import SYMBOLIC_INTRINSICS
from dace.frontend.python.replacements.array_creation import index_grid

_TERMINAL_STMTS = (ast.Break, ast.Continue, ast.Pass)


def _located(node: ast.AST, template: ast.AST) -> ast.AST:
    """Copy source location from a template node."""
    return ast.copy_location(node, template)


def _name_load(name: str, template: ast.AST) -> ast.Name:
    return _located(ast.Name(id=name, ctx=ast.Load()), template)


def _parallel_range_map(call: ast.Call) -> ast.Subscript:
    """
    Creates the ``dace.map[start:stop:step]`` for a ``prange``/``parrange`` call, which has the arguments of ``range``.
    """
    arguments = list(call.args)
    if len(arguments) == 1:
        arguments = [_located(ast.Constant(value=0), call), arguments[0]]
    lower, upper = arguments[0], arguments[1]
    step = arguments[2] if len(arguments) > 2 else None
    dimension = _located(ast.Slice(lower=lower, upper=upper, step=step), call)
    base = _located(ast.Attribute(value=_name_load("dace", call), attr="map", ctx=ast.Load()), call)
    return ast.fix_missing_locations(_located(ast.Subscript(value=base, slice=dimension, ctx=ast.Load()), call))


def _name_store(name: str, template: ast.AST) -> ast.Name:
    return _located(ast.Name(id=name, ctx=ast.Store()), template)


def _assign(target_name: str, value: ast.expr, template: ast.AST) -> ast.Assign:
    return _located(ast.Assign(targets=[_name_store(target_name, template)], value=value), template)


def _is_python_callback_callee(callee: ast.expr, global_vars: dict) -> bool:
    """
    Whether a call target is a plain Python function, which becomes a callback. Its result is an opaque object that
    cannot be unpacked by index.
    """
    import types

    if hasattr(callee, "oldnode") and isinstance(callee, ast.Name):
        return True  # Preprocessing already decided to use a callback
    resolved = None
    if isinstance(callee, ast.Constant):
        resolved = callee.value  # Preprocessing embeds resolved callees as constants
    else:
        root = callee
        while isinstance(root, ast.Attribute):
            root = root.value
        if isinstance(root, ast.Name):
            resolved = global_vars.get(root.id)
            if isinstance(callee, ast.Attribute) and resolved is not None:
                resolved = getattr(resolved, callee.attr, None)
    if not isinstance(resolved, types.FunctionType):
        return False
    return oprepo.Replacements.get(f"{resolved.__module__}.{resolved.__qualname__}") is None


class _BodyTransformer:
    """Base class for passes that rewrite statement lists. Subclasses override :meth:`transform_statement`."""

    name = "body-transform"

    def apply(self, tree: ast.FunctionDef, context) -> ast.FunctionDef:
        self.context = context
        tree.body = self._transform_body(tree.body)
        return tree

    def _transform_body(self, body: list[ast.stmt]) -> list[ast.stmt]:
        result: list[ast.stmt] = []
        for statement in body:
            replacement = self.transform_statement(statement)
            if replacement is None:
                continue
            if isinstance(replacement, list):
                result.extend(replacement)
            else:
                result.append(replacement)
        return result

    def _recurse(self, statement: ast.stmt) -> ast.stmt:
        """Transform nested statement bodies of a compound statement."""
        if isinstance(statement, ast.ClassDef):
            return statement  # The interpreter creates the class, and every name in its body is an attribute
        for field in ("body", "orelse"):
            child_body = getattr(statement, field, None)
            if child_body:
                setattr(statement, field, self._transform_body(child_body))
        return statement

    def transform_statement(self, statement: ast.stmt) -> ast.stmt | list[ast.stmt] | None:
        if isinstance(statement, CANONICAL_LEAVES):
            return statement
        return self._recurse(statement)


class RenameHiddenFunctions:
    """
    Renames variables that are called and have the name of a function that DaCe knows without a module, such as ``sum``
    or ``floor``. Lowering resolves such functions by name, and would otherwise call them instead of the variable.
    """

    name = "rename-hidden-functions"

    def apply(self, tree: ast.FunctionDef, context) -> ast.FunctionDef:
        nodes = [node for statement in tree.body for node in ast.walk(statement)]
        called = {node.func.id for node in nodes if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
        assigned = {node.id for node in nodes if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
        # Only assignments can be renamed, unlike parameters, nested functions, and names in ``global`` statements
        others = [node.arg for node in ast.walk(tree.args) if isinstance(node, ast.arg)]
        others += [name for node in nodes if not isinstance(node, (ast.Name, ast.arg)) for name in _bound_names(node)]
        names = {
            name: ast.Name(context.fresh_name(f"__{name}_"), ast.Load())
            for name in sorted(called & assigned - set(others))
            if hasattr(builtins, name) or name in SYMBOLIC_INTRINSICS or oprepo.Replacements.get(name) is not None
        }
        if names:
            tree.body = [_ScopedReplacer(names).visit(statement) for statement in tree.body]
            ast.fix_missing_locations(tree)
            context.hide_globals(tree)
        return tree


class RecognizeExplicitDataflow(_BodyTransformer):
    """
    Recognizes explicit dataflow syntax before any other normalization, so that the bodies of tasklets do not change:

    - ``with dace.tasklet:`` blocks and ``@dace.tasklet`` functions become :class:`ExplicitTasklet`.
    - ``@dace.map`` functions become ``for ... in dace.map[...]`` loops that contain one :class:`ExplicitTasklet`.
    - ``@dace.mapscope`` functions become the same loops, but their body is canonicalized as ordinary code.
    - ``@dace.consume(stream, num_pes[, condition, chunksize])`` functions become :class:`ExplicitConsume` with the body
      of a tasklet, and ``@dace.consumescope(...)`` functions with an ordinary body.
    - ``with dace.named("label"):`` becomes a :class:`NamedRegionStmt` with an ordinary body.

    :raises DaceUsageError: If the decorators of maps and consume scopes are malformed, or a statement leaves a map or
        consume scope.
    """

    name = "recognize-explicit-dataflow"

    def apply(self, tree: ast.FunctionDef, context) -> ast.FunctionDef:
        result = super().apply(tree, context)
        cpa.check_scope_exits(result.body, context.global_vars)
        return result

    def transform_statement(self, statement: ast.stmt) -> ast.stmt | list[ast.stmt] | None:
        if isinstance(statement, CANONICAL_LEAVES):
            return statement
        if isinstance(statement, ast.With) and len(statement.items) == 1:
            context_expr = statement.items[0].context_expr
            callee = context_expr.func if isinstance(context_expr, ast.Call) else context_expr
            if _refers_to(callee, "dace.tasklet", self.context.global_vars):
                return ExplicitTasklet(
                    label=f"tasklet_{statement.lineno}",
                    statements=statement.body,
                    location=statement,
                    original=statement,
                    **_tasklet_arguments(context_expr),
                )
            if _refers_to(callee, "dace.named", self.context.global_vars):
                region = NamedRegionStmt(
                    label=_named_region_label(context_expr, statement, self.context.global_vars),
                    body=statement.body,
                    location=statement,
                    original=statement,
                )
                return self._recurse(region)
        if isinstance(statement, ast.FunctionDef) and len(statement.decorator_list) == 1:
            decorator = statement.decorator_list[0]
            decorator_callee = decorator.func if isinstance(decorator, ast.Call) else decorator
            if _refers_to(decorator_callee, "dace.tasklet", self.context.global_vars):
                return ExplicitTasklet(
                    label=statement.name,
                    statements=statement.body,
                    location=statement,
                    original=statement,
                    **_tasklet_arguments(decorator),
                )
            if _refers_to(decorator_callee, "dace.map", self.context.global_vars):
                return self._desugar_map_function(statement, decorator)
            if _refers_to(decorator_callee, "dace.mapscope", self.context.global_vars):
                return self._desugar_mapscope_function(statement, decorator)
            if _refers_to(decorator_callee, "dace.consume", self.context.global_vars):
                return self._desugar_consume_function(statement, decorator, scope_body=False)
            if _refers_to(decorator_callee, "dace.consumescope", self.context.global_vars):
                return self._desugar_consume_function(statement, decorator, scope_body=True)
        return self._recurse(statement)

    def _extract_map_ranges(
        self, function: ast.FunctionDef, decorator: ast.expr
    ) -> tuple[list[str], list[ast.expr]] | None:
        """
        Returns the parameter names and ranges of a ``@dace.map`` or ``@dace.mapscope`` function, which are given in the
        decorator (``@dace.map(_[0:N, 0:M])``) or as annotations (``def f(i: _[0:N], j: _[0:M])``), or None if they do
        not match.
        """
        dimension_slices: list[ast.expr] = []
        if isinstance(decorator, ast.Call) and decorator.args:
            range_argument = decorator.args[0]
            if isinstance(range_argument, ast.Subscript):
                index = range_argument.slice
                dimension_slices = list(index.elts) if isinstance(index, ast.Tuple) else [index]
        else:
            for argument in function.args.args:
                if isinstance(argument.annotation, ast.Subscript):
                    dimension_slices.append(argument.annotation.slice)
        if len(dimension_slices) != len(function.args.args) or not dimension_slices:
            return None
        parameter_names = [argument.arg for argument in function.args.args]
        return parameter_names, dimension_slices

    def _build_map_for_loop(
        self,
        function: ast.FunctionDef,
        parameter_names: list[str],
        dimension_slices: list[ast.expr],
        body: list[ast.stmt],
    ) -> ast.For:
        """Builds the loop ``for <params> in dace.map[<ranges>]:``."""
        if len(parameter_names) == 1:
            loop_target = _name_store(parameter_names[0], function)
        else:
            loop_target = _located(
                ast.Tuple(elts=[_name_store(parameter, function) for parameter in parameter_names], ctx=ast.Store()),
                function,
            )
        map_attribute = _located(
            ast.Attribute(value=_name_load("dace", function), attr="map", ctx=ast.Load()), function
        )
        if len(dimension_slices) == 1:
            index: ast.expr = dimension_slices[0]
        else:
            index = _located(ast.Tuple(elts=dimension_slices, ctx=ast.Load()), function)
        iterator = _located(ast.Subscript(value=map_attribute, slice=index, ctx=ast.Load()), function)
        iterator.symbolic_range = True  # The range of a decorator or annotation (``_[0:N / 2]``) is not Python code
        return _located(ast.For(target=loop_target, iter=iterator, body=body, orelse=[]), function)

    def _desugar_map_function(self, function: ast.FunctionDef, decorator: ast.expr) -> ast.stmt:
        """Turns a ``@dace.map`` function into a loop over ``dace.map`` with a tasklet as its body."""
        extraction = self._extract_map_ranges(function, decorator)
        if extraction is None:
            raise _malformed_scope(function, "dace.map")
        parameter_names, dimension_slices = extraction
        tasklet = ExplicitTasklet(label=function.name, statements=function.body, location=function)
        return self._build_map_for_loop(function, parameter_names, dimension_slices, [tasklet])

    def _desugar_mapscope_function(self, function: ast.FunctionDef, decorator: ast.expr) -> ast.stmt:
        """Turns a ``@dace.mapscope`` function into a loop over ``dace.map`` with the same body."""
        extraction = self._extract_map_ranges(function, decorator)
        if extraction is None:
            raise _malformed_scope(function, "dace.mapscope")
        parameter_names, dimension_slices = extraction
        body = self._transform_body(function.body)
        return self._build_map_for_loop(function, parameter_names, dimension_slices, body)

    def _desugar_consume_function(self, function: ast.FunctionDef, decorator: ast.expr, scope_body: bool) -> ast.stmt:
        """
        Turns a ``@dace.consume`` or ``@dace.consumescope`` function into an :class:`ExplicitConsume` marker, if the
        decorator has at least two arguments (stream and number of processing elements) and the function has two
        parameters.
        """
        if not isinstance(decorator, ast.Call) or len(decorator.args) < 2 or len(function.args.args) != 2:
            raise DaceUsageError(
                None,
                function,
                f'The consume function "{function.name}" requires two parameters (the element and the index of the '
                "processing element), and a decorator with a stream and the number of processing elements",
            )
        element, pe_index = (argument.arg for argument in function.args.args)
        original = astutils.copy_tree(function)
        body = self._transform_body(function.body) if scope_body else function.body
        return ExplicitConsume(
            label=function.name,
            stream=decorator.args[0],
            num_pes_src=ast.unparse(decorator.args[1]),
            condition_src=ast.unparse(decorator.args[2]) if len(decorator.args) >= 3 else None,
            chunksize_src=ast.unparse(decorator.args[3]) if len(decorator.args) >= 4 else "1",
            element=element,
            pe_index=pe_index,
            statements=body,
            scope_body=scope_body,
            location=function,
            original=original,
        )


def _malformed_scope(function: ast.FunctionDef, construct: str) -> DaceUsageError:
    return DaceUsageError(
        None,
        function,
        f'The ranges of the {construct} function "{function.name}" do not match its parameters. Give one range for each '
        "parameter, either as its annotation (i: _[0:N]) or in the decorator",
    )


def _refers_to(node: ast.expr, qualified_name: str, global_vars: dict) -> bool:
    """
    Whether an expression refers to a DaCe built-in (e.g., ``dace.tasklet``), as opposed to an object with the same
    name.

    ``dace.mapscope`` and ``dace.consumescope`` only exist as syntax, so they must be written as attributes of ``dace``.
    """
    import dace  # Avoid import loop

    attribute_name = qualified_name.split(".", 1)[1]
    builtin = getattr(dace, attribute_name, None)
    if isinstance(node, ast.Name):
        if builtin is None:
            return False
        return global_vars.get(node.id) is builtin
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.attr == attribute_name:
        root = global_vars.get(node.value.id)
        if root is None:
            # Preprocessing replaces module aliases by the name of the module, which may not be in the globals
            return node.value.id == "dace"
        if builtin is None:
            return root is dace
        return getattr(root, attribute_name, None) is builtin
    return False


def _named_region_label(context_expr: ast.expr, statement: ast.stmt, global_vars: dict) -> str:
    """Returns the label of a ``with dace.named(...)`` region, or one with the line number if there is none."""
    try:
        evaluated = astutils.evalnode(context_expr, global_vars)
        label = getattr(evaluated, "name", None)
        if isinstance(label, str):
            return label
    except Exception:
        pass  # The region is valid without its label
    return f"Named Region {getattr(statement, 'lineno', 0)}"


def _tasklet_arguments(node: ast.expr) -> dict:
    """Extracts the keyword arguments of :class:`ExplicitTasklet` from a ``dace.tasklet(...)`` call."""
    arguments = {"language": None, "side_effects": None, "code_global": "", "code_init": "", "code_exit": ""}
    if isinstance(node, ast.Call):
        positional = [a for a in node.args if isinstance(a, ast.Constant)]
        if positional and isinstance(positional[0].value, str):
            arguments["language"] = positional[0].value
        for keyword in node.keywords:
            if keyword.arg in arguments and isinstance(keyword.value, ast.Constant):
                arguments[keyword.arg] = keyword.value.value
    return arguments


class InlineLambdas(_BodyTransformer):
    """
    Replaces calls to a locally bound lambda with its body: ``f = lambda a, b: a + b`` and ``f(B, C)`` become ``B + C``.

    Other calls to lambdas become callbacks, which dataflow scopes do not support. The name must be assigned once, and
    the lambda must only have plain positional parameters. Bindings that are not used anymore are removed.

    Arguments that cannot be moved or repeated are assigned to new names first (see
    :func:`~dace.frontend.python.nextgen.canonical.effects.let`), in the order of the call.
    """

    name = "inline-lambdas"

    def apply(self, tree: ast.FunctionDef, context) -> ast.FunctionDef:
        self.context = context
        tree.body = self._transform_body(tree.body)
        definitions = self._collect(tree)
        if not definitions:
            return tree
        _LambdaInliner(definitions, context).generic_visit(tree)
        _drop_unused_bindings(tree, definitions)
        return tree

    def transform_statement(self, statement: ast.stmt) -> ast.stmt:
        """Converts nested functions that only return an expression to lambda expressions."""
        if isinstance(statement, CANONICAL_LEAVES):
            return statement
        if not isinstance(statement, ast.FunctionDef):
            return self._recurse(statement)
        body = [each for each in statement.body if not _is_docstring(each)]
        if statement.decorator_list or len(body) != 1 or not isinstance(body[0], ast.Return) or body[0].value is None:
            return statement
        return _located(_assign(statement.name, ast.Lambda(statement.args, body[0].value), statement), statement)

    def _collect(self, tree: ast.FunctionDef) -> dict[str, ast.Lambda]:
        """Finds the names outside of classes that are bound once in all scopes, to a lambda that can be inlined."""
        counts: dict[str, int] = {}
        for node in cpa.walk(tree):
            for name in _bound_names(node):
                counts[name] = counts.get(name, 0) + 1

        attributes = {id(node) for each in cpa.walk(tree) if isinstance(each, ast.ClassDef) for node in ast.walk(each)}
        definitions: dict[str, ast.Lambda] = {}
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Assign)
                and id(node) not in attributes
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Lambda)
            ):
                continue
            name = node.targets[0].id
            is_recursive = name in name_flow(node.value).reads
            if counts.get(name) == 1 and not is_recursive and _is_inlinable_lambda(node.value):
                definitions[name] = node.value
        return definitions


def _bound_names(node: ast.AST) -> list[str]:
    """The names that a node binds in any scope, without its children."""
    if isinstance(node, ast.Name):
        return [] if isinstance(node.ctx, ast.Load) else [node.id]
    if isinstance(node, ast.arg):
        return [node.arg]
    if isinstance(node, ast.alias):
        return [node.asname or node.name.split(".")[0]]
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
        return [node.name] if node.name is not None else []
    if isinstance(node, ast.MatchMapping):
        return [node.rest] if node.rest is not None else []
    if isinstance(node, (ast.Global, ast.Nonlocal)):
        return node.names
    return []


def _is_docstring(statement: ast.stmt) -> bool:
    if not isinstance(statement, ast.Expr) or not isinstance(statement.value, ast.Constant):
        return False
    return isinstance(statement.value.value, str)


def _is_ellipsis(statement: ast.stmt) -> bool:
    """Whether a statement is ``...``, which does nothing."""
    return (
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Constant)
        and statement.value.value is Ellipsis
    )


def _is_inlinable_lambda(node: ast.Lambda) -> bool:
    """Whether a lambda takes only plain positional parameters."""
    arguments = node.args
    return not (
        arguments.posonlyargs
        or arguments.vararg
        or arguments.kwonlyargs
        or arguments.kwarg
        or arguments.defaults
        or arguments.kw_defaults
    )


def _drop_unused_bindings(tree: ast.FunctionDef, definitions: dict[str, ast.Lambda]) -> None:
    """Removes ``name = lambda ...`` statements if nothing reads the name anymore."""
    still_read = {node.id for node in cpa.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
    removable = {name for name in definitions if name not in still_read}
    if not removable:
        return

    class _Remover(ast.NodeTransformer):
        def visit_Assign(self, node: ast.Assign):
            if (
                len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in removable
                and isinstance(node.value, ast.Lambda)
            ):
                return None
            return node

    _Remover().visit(tree)


_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def _names_of_scope(node: ast.AST) -> set[str]:
    """The names that a function, class or comprehension defines for the code in it."""
    if isinstance(node, _COMPREHENSIONS):
        return set().union(*(name_flow(generator.target).bound for generator in node.generators))
    parameters = set() if isinstance(node, ast.ClassDef) else {each.arg for each in _parameters(node.args)}
    return parameters if isinstance(node, ast.Lambda) else parameters | name_flow(node.body).bound


def _parameters(arguments: ast.arguments) -> list[ast.arg]:
    result = [*arguments.posonlyargs, *arguments.args, arguments.vararg, *arguments.kwonlyargs, arguments.kwarg]
    return [parameter for parameter in result if parameter is not None]


class _ScopedReplacer(ast.NodeTransformer):
    """Replaces names by expressions, except where a nested scope defines another variable with the same name."""

    def __init__(self, replacements: dict[str, ast.expr]) -> None:
        self.replacements = replacements

    def visit_Name(self, node: ast.Name) -> ast.expr:
        replacement = self.replacements.get(node.id)
        if replacement is None:
            return node
        result = astutils.copy_tree(replacement)
        if isinstance(result, ast.Name):
            result.ctx = node.ctx
        return result

    def _visit_scope(self, node: ast.AST) -> ast.AST:
        inner = _names_of_scope(node)
        first = node.generators[0] if isinstance(node, _COMPREHENSIONS) else None
        if first is not None:  # Evaluated outside of the scope
            first.iter = self.visit(first.iter)
        outside, iterable = self.replacements, first.iter if first is not None else None
        self.replacements = {name: value for name, value in outside.items() if name not in inner}
        self.generic_visit(node)
        self.replacements = outside
        if first is not None:
            first.iter = iterable
        return node

    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = visit_Lambda = _visit_scope
    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _visit_scope


class _LambdaInliner(ast.NodeTransformer):
    """Replaces calls to the collected lambdas by their bodies."""

    def __init__(self, definitions: dict[str, ast.Lambda], context) -> None:
        self.definitions = {name: astutils.copy_tree(definition) for name, definition in definitions.items()}
        self.context = context
        self.active: list[str] = []  #: The lambdas that are currently inlined, which may call each other
        #: The names that each lambda uses from the scope that defines it
        self.free_names = {name: name_flow(definition).reads for name, definition in definitions.items()}
        self.hidden: list[set[str]] = []  #: The names that each scope around the current expression defines
        self.may_bind = True  #: Whether Python allows ``:=`` in the current expression

    def _visit_function(self, node: ast.AST) -> ast.AST:
        self.hidden.append(_names_of_scope(node))
        self.generic_visit(node)
        self.hidden.pop()
        return node

    visit_FunctionDef = visit_AsyncFunctionDef = visit_Lambda = _visit_function

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
        previous, self.may_bind = self.may_bind, False
        self._visit_function(node)
        self.may_bind = previous
        return node

    def _visit_comprehension(self, node: ast.expr) -> ast.expr:
        used = {each.id for each in ast.walk(node) if isinstance(each, ast.Name)} & self.definitions.keys()
        conflicts = _names_of_scope(node).intersection(*[set().union(*(self.free_names[name] for name in used))])
        if conflicts:
            # The lambda refers to a variable outside of the comprehension with the same name
            names = {name: ast.Name(self.context.fresh_name(f"__{name}_"), ast.Load()) for name in conflicts}
            node = self._rename_variables(node, names)
        for index, generator in enumerate(node.generators):
            previous, self.may_bind = self.may_bind, False
            generator.iter = self.visit(generator.iter)
            self.may_bind = previous
            generator.ifs = [self.visit(test) for test in generator.ifs]
        for field in ("elt", "key", "value"):
            if getattr(node, field, None) is not None:
                setattr(node, field, self.visit(getattr(node, field)))
        return node

    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = _visit_comprehension

    @staticmethod
    def _rename_variables(node: ast.expr, names: dict[str, ast.expr]) -> ast.expr:
        """Renames variables that a comprehension defines."""
        replacer = _ScopedReplacer(names)
        for index, generator in enumerate(node.generators):
            generator.target = replacer.visit(generator.target)
            if index > 0:
                generator.iter = replacer.visit(generator.iter)
            generator.ifs = [replacer.visit(test) for test in generator.ifs]
        for field in ("elt", "key", "value"):
            if getattr(node, field, None) is not None:
                setattr(node, field, replacer.visit(getattr(node, field)))
        return ast.fix_missing_locations(node)

    def visit_Call(self, node: ast.Call) -> ast.expr:
        self.generic_visit(node)
        if not isinstance(node.func, ast.Name) or node.func.id not in self.definitions:
            return node
        if node.func.id in self.active or node.keywords:
            return node
        if any(isinstance(argument, ast.Starred) for argument in node.args):
            return node
        definition = self.definitions[node.func.id]
        parameters = [argument.arg for argument in definition.args.args]
        if len(parameters) != len(node.args):
            return node
        if any(names & self.free_names[node.func.id] for names in self.hidden):
            return node  # The lambda refers to other variables with these names

        body, arguments = definition.body, dict(zip(parameters, node.args))
        global_vars = self.context.global_vars
        nested = [each for each in ast.walk(body) if isinstance(each, (*_COMPREHENSIONS, *_FUNCTIONS))]
        hidden = set().union(*(_names_of_scope(each) for each in nested))
        repeated = {each.id for scope in nested for each in ast.walk(scope) if isinstance(each, ast.Name)}
        uses = [each.id for each in ast.walk(body) if isinstance(each, ast.Name)]
        has_effects = any(may_have_effects(each, global_vars) for each in (body, *node.args))

        bindings = []
        for parameter, argument in arguments.items():
            if isinstance(argument, ast.Name):
                is_movable = argument.id not in hidden
            elif is_settled(argument, global_vars):
                is_movable = hidden.isdisjoint(name_flow(argument).reads)
            else:
                is_movable = not has_effects and parameter not in repeated and uses.count(parameter) <= 1
            if not is_movable:
                name = self.context.fresh_name("__argument")
                bindings.append((name, argument))
                arguments[parameter] = _name_load(name, node)
        if bindings and not self.may_bind:
            return node
        # The inlined body appears to be at the position of the call
        body = astutils.copy_tree(body)
        for each in ast.walk(body):
            ast.copy_location(each, node)
            if isinstance(each, ast.NamedExpr):  # Defines a variable of the lambda
                arguments.setdefault(each.target.id, _name_load(self.context.fresh_name(f"__{each.target.id}_"), node))
        self.active.append(node.func.id)
        body = self.visit(_ScopedReplacer(arguments).visit(body))
        self.active.pop()
        return let(bindings, body, node)


class SplitComparisonChains(_BodyTransformer):
    """Replaces comparisons with several operators, such as ``a < b < c``, by ``a < b and b < c``."""

    name = "split-comparison-chains"

    def transform_statement(self, statement: ast.stmt) -> ast.stmt:
        if isinstance(statement, CANONICAL_LEAVES):
            return statement
        for field, value in ast.iter_fields(statement):
            if isinstance(value, ast.expr):
                setattr(statement, field, _ChainSplitter(self.context).visit(value))
        return self._recurse(statement)


class _ChainSplitter(ast.NodeTransformer):
    def __init__(self, context):
        self.context = context

    def _skip(self, node: ast.expr) -> ast.expr:
        return node  # These expressions have their own names

    visit_Lambda = visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = _skip

    def visit_Compare(self, node: ast.Compare) -> ast.expr:
        self.generic_visit(node)
        if len(node.ops) == 1:
            return node
        comparisons = []
        left = node.left
        for index, (operation, right) in enumerate(zip(node.ops, node.comparators)):
            following = right
            is_last = index == len(node.ops) - 1
            has_calls = any(isinstance(child, ast.Call) for child in ast.walk(right))
            if not is_last and (has_calls or may_have_effects(right, self.context.global_vars)):
                # Evaluated only once
                name = self.context.fresh_name("__compared")
                right, following = ast.NamedExpr(_name_store(name, node), right), _name_load(name, node)
            comparisons.append(ast.Compare(left, [operation], [right]))
            left = astutils.copy_tree(following)
        return ast.fix_missing_locations(_located(ast.BoolOp(ast.And(), comparisons), node))


class DesugarMatch(_BodyTransformer):
    """
    Replaces ``match`` by ``if`` statements, if its patterns only consist of values, names, alternatives, and tuples
    that are written out in the subject as well (``match a, b:``).
    """

    name = "desugar-match"

    def transform_statement(self, statement: ast.stmt) -> ast.stmt | list[ast.stmt]:
        if isinstance(statement, CANONICAL_LEAVES):
            return statement
        if not isinstance(statement, ast.Match):
            return self._recurse(statement)
        captured = {
            node.name for case in statement.cases for node in ast.walk(case.pattern) if isinstance(node, ast.MatchAs)
        }
        setup, subject = self._name_subject(statement.subject, captured)
        cases = [(self._match(case.pattern, subject), case) for case in statement.cases]
        if any(match is None for match, _ in cases):
            return statement

        result: list[ast.stmt] = []
        for (tests, captures), case in reversed(cases):
            assignments = [_assign(name, astutils.copy_tree(value), case.pattern) for name, value in captures.items()]
            if case.guard is None or not assignments:
                tests = [*tests, case.guard] if case.guard is not None else tests
                result = self._branch(tests, [*assignments, *case.body], result, case)
            elif not tests:
                result = [*assignments, *self._branch([case.guard], case.body, result, case)]
            else:
                # The pattern binds its names even if the guard fails, after which the next case is tested
                name = self.context.fresh_name("__matched")
                matched = _assign(name, ast.Constant(True), case.pattern)
                result = [
                    _assign(name, ast.Constant(False), case.pattern),
                    *self._branch(tests, [*assignments, *self._branch([case.guard], [matched], [], case)], [], case),
                    *self._branch([_name_load(name, case.pattern)], case.body, result, case),
                ]
        return self._transform_body([ast.fix_missing_locations(each) for each in (*setup, *result)])

    @staticmethod
    def _branch(
        tests: list[ast.expr], body: list[ast.stmt], orelse: list[ast.stmt], case: ast.match_case
    ) -> list[ast.stmt]:
        """Creates the statements that run the body if all tests succeed."""
        if not tests:
            return body
        test = tests[0] if len(tests) == 1 else ast.BoolOp(ast.And(), tests)
        return [_located(ast.If(test, body, orelse), case.pattern)]

    def _name_subject(self, subject: ast.expr, captured: set[str | None]) -> tuple[list[ast.stmt], ast.expr]:
        """Assigns the subject to a name if evaluating it repeatedly matters, or if a pattern captures its name."""
        if isinstance(subject, ast.Constant) or (isinstance(subject, ast.Name) and subject.id not in captured):
            return [], subject
        if isinstance(subject, (ast.Tuple, ast.List)):
            elements = [self._name_subject(element, captured) for element in subject.elts]
            tree = ast.Tuple([element for _, element in elements], ast.Load())
            return [each for setup, _ in elements for each in setup], _located(tree, subject)
        name = self.context.fresh_name("__subject")
        return [_assign(name, subject, subject)], _name_load(name, subject)

    def _match(self, pattern: ast.pattern, subject: ast.expr) -> tuple[list[ast.expr], dict[str, ast.expr]] | None:
        """
        Creates the conditions under which a pattern matches.

        :return: A tuple of conditions and the names that the pattern defines, or None if the pattern is unsupported.
        """
        if isinstance(pattern, ast.MatchAs):
            inner = self._match(pattern.pattern, subject) if pattern.pattern is not None else ([], {})
            if inner is None or pattern.name is None:
                return inner
            return inner[0], {**inner[1], pattern.name: subject}
        if isinstance(pattern, ast.MatchOr):
            options = [self._match(option, subject) for option in pattern.patterns]
            if any(option is None or option[1] for option in options):
                return None
            if any(not tests for tests, _ in options):
                return [], {}
            tests = [tests[0] if len(tests) == 1 else ast.BoolOp(ast.And(), tests) for tests, _ in options]
            return [_located(ast.BoolOp(ast.Or(), tests), pattern)], {}
        if isinstance(pattern, ast.MatchSequence) and isinstance(subject, ast.Tuple):
            if any(isinstance(each, ast.MatchStar) for each in pattern.patterns):
                return None
            if len(pattern.patterns) != len(subject.elts):
                return [_located(ast.Constant(False), pattern)], {}
            elements = [self._match(each, element) for each, element in zip(pattern.patterns, subject.elts)]
            if None in elements:
                return None
            tests = [test for tests, _ in elements for test in tests]
            return tests, {name: value for _, captures in elements for name, value in captures.items()}
        if isinstance(subject, ast.Tuple):
            return None
        if isinstance(pattern, ast.MatchValue):
            operation, value = ast.Eq(), pattern.value
        elif isinstance(pattern, ast.MatchSingleton):
            operation, value = ast.Is(), ast.Constant(pattern.value)
        else:
            return None
        return [_located(ast.Compare(astutils.copy_tree(subject), [operation], [value]), pattern)], {}


class InlineGeneratorExpressions(_BodyTransformer):
    """Replaces ``for x in (f(y) for y in z if test)`` by ``for y in z``, ``if test``, and ``x = f(y)``."""

    name = "inline-generator-expressions"

    def transform_statement(self, statement: ast.stmt) -> ast.stmt:
        if isinstance(statement, CANONICAL_LEAVES):
            return statement
        while (
            isinstance(statement, ast.For)
            and isinstance(statement.iter, ast.GeneratorExp)
            and len(statement.iter.generators) == 1
        ):
            statement = self._inline_generator_expression(statement)
        return self._recurse(statement)

    def _inline_generator_expression(self, statement: ast.For) -> ast.For:
        generator = statement.iter.generators[0]
        # The names of the generator are not visible outside of it
        names = {node.id for node in ast.walk(generator.target) if isinstance(node, ast.Name)}
        rename = _ScopedReplacer({name: ast.Name(self.context.fresh_name(f"__{name}_"), ast.Load()) for name in names})
        target, value, *tests = (
            rename.visit(node) for node in (generator.target, statement.iter.elt, *reversed(generator.ifs))
        )
        for node in (target, value, *tests):
            ast.fix_missing_locations(_located(node, statement))
        body = [_located(ast.Assign(targets=[statement.target], value=value), statement), *statement.body]
        for test in tests:
            body = [_located(ast.If(test=test, body=body, orelse=[]), statement)]
        return _located(ast.For(target=target, iter=generator.iter, body=body, orelse=statement.orelse), statement)


class DesugarStatements(_BodyTransformer):
    """
    Replaces statements that have a direct canonical equivalent:

    - ``a = b = expr`` becomes ``a = expr; b = a``, or ``t = expr; a = t; b = t`` if ``a`` is not a plain name.
    - ``a, b = c, d`` becomes ``t0 = c; t1 = d; a = t0; b = t1``, as Python evaluates all values before it assigns.
    - ``a, b = value`` stays, as unpacking depends on the type of the value. Targets that are not names are assigned
      from temporaries: ``a[0], (b, c) = value`` becomes ``t0, t1 = value; a[0] = t0; b, c = t1``.
    - ``x += expr`` becomes ``x = x + expr``. Parts of the target that must only be evaluated once are named before.
    - ``x: T = expr`` becomes ``x = expr`` with the type in the ``annotation`` attribute of the node. Declarations
      without a value (``x: T``) stay, as they describe the first assignment to the name.
    - ``else`` clauses of loops become explicit flags.
    - Docstrings and ``...`` statements are removed, and ``return None`` becomes ``return``.
    - ``del a, b`` becomes ``del a; del b``.
    - ``b = np.empty(N) @ storage`` becomes ``b = np.empty(N); b = b @ storage``.
    - ``global`` declarations are removed (see :mod:`~dace.frontend.python.nextgen.canonical.outer_variables`).
    """

    name = "desugar-statements"

    #: How often each name of the program is bound
    _bindings: dict[str, int] = {}

    def apply(self, tree: ast.FunctionDef, context) -> ast.FunctionDef:
        self._bindings = {}
        for node in cpa.walk(tree):
            for name in _bound_names(node):
                self._bindings[name] = self._bindings.get(name, 0) + 1
        return super().apply(tree, context)

    def transform_statement(self, statement: ast.stmt) -> ast.stmt | list[ast.stmt] | None:
        if isinstance(statement, CANONICAL_LEAVES):
            return statement
        if _is_docstring(statement) or _is_ellipsis(statement) or isinstance(statement, ast.Global):
            return None
        if isinstance(statement, ast.Assign) and len(statement.targets) > 1:
            return self._transform_body(self._desugar_chain(statement))
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            unpacked = self._desugar_tuple_swap(statement)
            if unpacked is None:
                unpacked = self._name_unpacked_targets(statement)
            if unpacked is not None:
                return self._transform_body(unpacked)
            with_storage = self._separate_storage(statement)
            if with_storage is not None:
                return self._transform_body(with_storage)
        if isinstance(statement, ast.For):
            return self._transform_loop(statement)
        if isinstance(statement, ast.AugAssign):
            is_separate = may_have_effects(statement.value, self.context.global_vars)
            is_separate = is_separate and self._is_part_of_object(statement.target)
            setup = self._name_target_parts(statement)
            read_target = astutils.as_load(statement.target)
            if is_separate:
                previous = self.context.fresh_name("__anf")
                setup = [self._read_object(each) if self._is_part_of_object(each.value) else each for each in setup]
                setup.append(self._read_object(_assign(previous, read_target, statement)))
                read_target = _name_load(previous, statement)
            value = _located(ast.BinOp(left=read_target, op=statement.op, right=statement.value), statement)
            assign = _located(ast.Assign(targets=[statement.target], value=value), statement)
            if is_separate:
                assign.separate_update = statement.op
                return [*setup, assign]
            # Writes in dataflow scopes need the operator for conflict resolution
            assign.augmented_op = statement.op
            return [*setup, assign]
        if isinstance(statement, ast.AnnAssign):
            if statement.value is None:
                # Describes the first assignment to the name, e.g., as a reference
                return statement if isinstance(statement.target, ast.Name) else None
            assign = _located(ast.Assign(targets=[statement.target], value=statement.value), statement)
            # The declared type also covers results that inference cannot determine, such as those of callbacks
            assign.annotation = statement.annotation
            return assign
        if isinstance(statement, ast.Delete):
            return [_located(ast.Delete([target]), statement) for target in statement.targets]
        if isinstance(statement, (ast.For, ast.While)) and statement.orelse:
            return self._desugar_loop_else(statement)
        if isinstance(statement, ast.Return) and isinstance(statement.value, ast.Constant):
            if statement.value.value is None:
                statement.value = None
        return self._recurse(statement)

    def _transform_loop(self, loop: ast.For) -> ast.stmt | list[ast.stmt]:
        """Transforms a loop, and keeps track of whether statements run in a map."""
        was_in_dataflow_scope = self.context.in_dataflow_scope
        self.context.in_dataflow_scope |= _is_parallel_loop(loop, self.context.global_vars)
        result = self._desugar_loop_else(loop) if loop.orelse else self._recurse(loop)
        self.context.in_dataflow_scope = was_in_dataflow_scope
        return result

    def _desugar_chain(self, statement: ast.Assign) -> list[ast.stmt]:
        """Assigns one value to several targets from left to right."""
        value, targets = statement.value, statement.targets
        rebound = name_flow(targets).bound
        first, statements = targets[0], []
        if isinstance(first, ast.Name) and self._bindings.get(first.id) == 1:
            # The name has no other value that could determine its type
            statements.append(_located(ast.Assign(targets=[first], value=value), statement))
            value, targets = astutils.as_load(first), targets[1:]
        elif not isinstance(value, ast.Constant) and not (isinstance(value, ast.Name) and value.id not in rebound):
            name = self.context.fresh_name("__chained")
            statements.append(_assign(name, value, statement))
            value = _name_load(name, statement)
        for target in targets:
            statements.append(_located(ast.Assign(targets=[target], value=astutils.copy_tree(value)), statement))
        return statements

    def _is_part_of_object(self, node: ast.expr) -> bool:
        """Whether an expression is an attribute or item of an object outside of the program, such as ``self.count``."""
        root = node
        while isinstance(root, (ast.Attribute, ast.Subscript)):
            root = root.value
        if root is node:
            return False
        if isinstance(root, ast.Constant):
            return True
        known = self.context.global_vars.get(root.id) if isinstance(root, ast.Name) else None
        return known is not None and not isinstance(known, ShadowedName)

    def _read_object(self, assignment: ast.Assign) -> OpaqueStmt:
        """
        Reads a part of an object in the interpreter, before the value of ``self.count += self.next()`` is computed.
        Otherwise, inference would use the value that it has while the program is parsed.
        """
        reason = "[rebound-value] a function may change the value before the program assigns it"
        name, reads = assignment.targets[0].id, name_flow(assignment.value).reads
        return OpaqueStmt(assignment, reason, reads, {name})

    def _name_target_parts(self, statement: ast.AugAssign) -> list[ast.stmt]:
        """
        Assigns the parts of the target of an augmented assignment to names, if evaluating them for both the read and
        the write could matter: ``A[f()] += 1`` becomes ``t = f(); A[t] += 1``.

        Iterations of maps have no order, so that the value of the statement does not matter there. The target stays as
        it is, such that conflict resolution recognizes the update.
        """
        target, global_vars = statement.target, self.context.global_vars
        if isinstance(target, ast.Name):
            return []
        changes_after_read = may_have_effects(statement.value, global_vars) and not self.context.in_dataflow_scope
        if not changes_after_read and not may_have_effects(target, global_vars):
            return []
        result: list[ast.stmt] = []

        def name(part: ast.expr | None) -> ast.expr | None:
            if part is None or is_settled(part, global_vars):
                return part
            result.append(_assign(self.context.fresh_name("__anf"), part, part))
            return _name_load(result[-1].targets[0].id, part)

        def name_index(part: ast.expr | None) -> ast.expr | None:
            if isinstance(part, ast.Tuple):
                part.elts = [name_index(each) for each in part.elts]
                return part
            if isinstance(part, ast.Slice):
                part.lower, part.upper, part.step = name(part.lower), name(part.upper), name(part.step)
                return part
            return name(part)

        is_view = isinstance(target.value, ast.Subscript) and not may_have_effects(target.value, global_vars)
        target.value = name(target.value)
        for each in result:
            each.aliasing_required = is_view  # See ANFTransform._flatten_target
        if isinstance(target, ast.Subscript):
            count = len(result)
            target.slice = name_index(target.slice)
            for each in result[count:]:
                each.index_temporary = True
        return result

    def _separate_storage(self, statement: ast.Assign) -> list[ast.stmt] | None:
        """
        Rewrites ``b = np.empty(N) @ dace.StorageType.Register`` to ``b = np.empty(N)`` and
        ``b = b @ dace.StorageType.Register``, so that the array is called ``b`` from the start. Returns None for others.
        """
        target, value = statement.targets[0], statement.value
        if (
            not isinstance(target, ast.Name)
            or not isinstance(value, ast.BinOp)
            or not isinstance(value.op, ast.MatMult)
        ):
            return None
        if not isinstance(value.left, ast.Call):
            return None
        if not isinstance(iterators.closure_value(value.right, self.context.global_vars), dtypes.StorageType):
            return None
        creation = _located(ast.Assign(targets=[target], value=value.left), statement)
        value.left = astutils.as_load(target)
        return [creation, statement]

    def _desugar_tuple_swap(self, statement: ast.Assign) -> list[ast.stmt] | None:
        """
        Unpacks a tuple-to-tuple assignment (``a, b = c, d``) into temporaries, followed by one assignment per target.

        One starred target receives a list of the remaining values. Starred values are not supported, as their length is
        unknown. Nested targets become assignments such as ``(c, d) = __unpack1``, which the caller transforms again.

        :return: The new statements, or None if the statement has another form.
        """
        target = statement.targets[0]
        value = statement.value
        if not isinstance(target, (ast.Tuple, ast.List)) or not isinstance(value, (ast.Tuple, ast.List)):
            return None
        if any(isinstance(element, ast.Starred) for element in value.elts):
            return None
        starred = [index for index, element in enumerate(target.elts) if isinstance(element, ast.Starred)]
        if len(starred) > 1:
            # Python rejects this
            return None
        if not starred and len(target.elts) != len(value.elts):
            return None
        if starred and len(value.elts) < len(target.elts) - 1:
            # Too few values: Leave the error to later stages
            return None

        statements: list[ast.stmt] = []
        temporaries: list[str] = []
        for element in value.elts:
            statements += self._name_elements(element)
            temporaries.append(statements[-1].targets[0].id)

        # Tuples of target expression, temporaries that it binds, and whether it binds a list
        bindings: list[tuple[ast.expr, list[str], bool]] = []
        if starred:
            position = starred[0]
            # The starred target takes the values that the other targets leave
            end = len(temporaries) - (len(target.elts) - position - 1)
            bindings += [(element, [temp], False) for element, temp in zip(target.elts[:position], temporaries)]
            bindings.append((target.elts[position].value, temporaries[position:end], True))
            bindings += [
                (element, [temp], False) for element, temp in zip(target.elts[position + 1 :], temporaries[end:])
            ]
        else:
            bindings = [(element, [temp], False) for element, temp in zip(target.elts, temporaries)]

        for element, temps, as_list in bindings:
            if as_list:
                bound = _located(
                    ast.List(elts=[_name_load(temp, statement) for temp in temps], ctx=ast.Load()), statement
                )
            else:
                bound = _name_load(temps[0], statement)
            statements.append(_located(ast.Assign(targets=[element], value=bound), statement))
        return statements

    def _name_elements(self, value: ast.expr) -> list[ast.stmt]:
        """
        Assigns a value to a new name in the last statement. The elements of tuples and lists are assigned to names as
        well, since the following assignments can change the variables that they refer to.
        """
        statements: list[ast.stmt] = []
        if isinstance(value, (ast.Tuple, ast.List)):
            for index, element in enumerate(value.elts):
                if not isinstance(element, (ast.Constant, ast.Starred)):
                    statements += self._name_elements(element)
                    value.elts[index] = _name_load(statements[-1].targets[0].id, element)
        return [*statements, _assign(self.context.fresh_name("__unpack"), value, value)]

    def _name_unpacked_targets(self, statement: ast.Assign) -> list[ast.stmt] | None:
        """
        Unpacks a single value into temporaries, if a target is not a name (``a[0], (b, c) = value``) or if unpacking
        changes the name of the value (``a, b = a``). Python takes all elements out of the value before it assigns them.

        :return: The new statements, or None if the statement does not need to change.
        """
        target, value = statement.targets[0], statement.value
        if not isinstance(target, (ast.Tuple, ast.List)) or isinstance(value, (ast.Tuple, ast.List)):
            return None
        if any(isinstance(element, ast.Starred) for element in target.elts):
            return None
        names = {element.id for element in target.elts if isinstance(element, ast.Name)}
        if all(isinstance(element, ast.Name) for element in target.elts) and names.isdisjoint(name_flow(value).reads):
            return None
        temporaries = [self.context.fresh_name("__unpack") for _ in target.elts]
        elements = _located(ast.Tuple([_name_store(name, target) for name in temporaries], ast.Store()), target)
        result: list[ast.stmt] = [_located(ast.Assign(targets=[elements], value=value), statement)]
        for name, element in zip(temporaries, target.elts):
            result.append(_located(ast.Assign(targets=[element], value=_name_load(name, statement)), statement))
        return result

    def _desugar_loop_else(self, loop: ast.For | ast.While) -> list[ast.stmt]:
        """Rewrites the ``else`` clause of a loop using a flag that is set before each ``break``."""
        flag = self.context.fresh_name("__did_break")
        for block in list(cpa.loop_exit_lists(loop.body)):
            for index, statement in reversed(list(enumerate(block))):
                if isinstance(statement, ast.Break):
                    block.insert(index, _assign(flag, _located(ast.Constant(value=True), loop), loop))
        else_body = loop.orelse
        loop.orelse = []
        else_if = _located(
            ast.If(
                test=_located(ast.UnaryOp(op=ast.Not(), operand=_name_load(flag, loop)), loop),
                body=else_body,
                orelse=[],
            ),
            loop,
        )
        result: list[ast.stmt] = [
            _assign(flag, _located(ast.Constant(value=False), loop), loop),
            loop,
            else_if,
        ]
        return self._transform_body(result)


class DetectAccumulations(_BodyTransformer):
    """
    Annotates assignments that accumulate into their own target, such as ``b = b + x``, without changing them. Lowering
    needs this if the dataflow graph does not show which element is written, as in ``hist[bin] = hist[bin] + 1``.

    The pass must run before :class:`ANFTransform`, which can move the read of the target to another statement, and
    before :class:`DesugarStatements`, which annotates the statements that it creates itself. It sets:

    - ``augmented_op``: The operator.
    - ``accumulator_side``: ``'left'`` for ``b = b OP x``, or ``'right'`` for ``b = x OP b`` with a commutative
      operator. The other operand is the accumulated value.
    """

    name = "detect-accumulations"

    def transform_statement(self, statement: ast.stmt) -> ast.stmt | list[ast.stmt] | None:
        if isinstance(statement, CANONICAL_LEAVES):
            return statement
        if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
            return self._recurse(statement)

        value = statement.value
        key = _reference_key(statement.targets[0])
        if key is None or may_have_effects(statement.targets[0], self.context.global_vars):
            return statement
        # ``b = b`` is not an accumulation
        if _reference_key(value) == key or not _reads_reference(value, key):
            return statement

        if isinstance(value, ast.BinOp):
            if _reference_key(value.left) == key and not _reads_reference(value.right, key):
                statement.augmented_op = value.op
                statement.accumulator_side = "left"
                return statement
            if (
                isinstance(value.op, astutils.COMMUTATIVE_OPERATORS)
                and _reference_key(value.right) == key
                and not _reads_reference(value.left, key)
            ):
                statement.augmented_op = value.op
                statement.accumulator_side = "right"
                return statement

        return statement


class NormalizeMapUpdates(_BodyTransformer):
    """
    Rewrites updates in a map that would otherwise not become a conflict resolution.

    Updates of a minimum or maximum become ``T = max(T, x)``:

    - ``if x > T: T = x``, and the same with ``<``, ``>=``, or exchanged operands.
    - ``T = x if x > T else T`` and ``T = T if T > x else x``.
    - ``T = max(x, T, y)`` and ``T = max(max(T, x), y)`` become ``T = max(T, max(x, y))``.

    As in Python, a value that is not a number does not replace ``T`` in the first two forms. The pass sets
    ``accumulation_function`` of the assignment to the name of the function, which lowering needs if the dataflow graph
    does not show which element is written (``T`` is ``best[bins[i]]``).

    For such elements, and for slices, ``T = x + T - y`` becomes ``T = T + x`` and ``T = T - y``.
    ``ResolveWriteConflicts`` collects the operands of all other sums in the graph, where their types are known.
    """

    name = "normalize-map-updates"

    def apply(self, tree: ast.FunctionDef, context) -> ast.FunctionDef:
        self._in_map = False
        loop_variables = set().union(
            *(name_flow(node.target).bound for node in ast.walk(tree) if isinstance(node, ast.For))
        )
        self._variables = name_flow(tree.body).bound - loop_variables
        # The names may refer to something else in the program
        rebound = name_flow(tree.body).bound | {argument.arg for argument in tree.args.args}
        self._functions = {
            function.__name__
            for function in (min, max)
            if function.__name__ not in rebound and context.global_vars.get(function.__name__, function) is function
        }
        return super().apply(tree, context)

    def transform_statement(self, statement: ast.stmt) -> ast.stmt | list[ast.stmt] | None:
        if isinstance(statement, CANONICAL_LEAVES):
            return statement
        if isinstance(statement, ast.For) and not self._in_map:
            self._in_map = _is_parallel_loop(statement, self.context.global_vars)
            result = self._recurse(statement)
            self._in_map = False
            return result
        if self._in_map:
            if isinstance(statement, ast.If) and len(statement.body) == 1 and len(statement.orelse) <= 1:
                assignments = [*statement.body, *statement.orelse]
                if all(isinstance(node, ast.Assign) and len(node.targets) == 1 for node in assignments):
                    target = assignments[0].targets[0]
                    otherwise = assignments[-1] if statement.orelse else None
                    if otherwise is None or _reference_key(otherwise.targets[0]) == _reference_key(target):
                        orelse = otherwise.value if otherwise is not None else astutils.as_load(target)
                        update = self._selected(target, statement.test, assignments[0].value, orelse, statement)
                        return statement if update is None else update
            elif isinstance(statement, ast.Assign) and len(statement.targets) == 1:
                target, value = statement.targets[0], statement.value
                update = None
                if isinstance(value, ast.IfExp):
                    update = self._selected(target, value.test, value.body, value.orelse, statement)
                elif isinstance(value, ast.Call):
                    update = self._collected(target, value, statement)
                elif isinstance(value, ast.BinOp) and getattr(statement, "augmented_op", None) is None:
                    update = self._split(target, value, statement)
                return statement if update is None else update
        return self._recurse(statement)

    def _selected(
        self, target: ast.expr, test: ast.expr, body: ast.expr, orelse: ast.expr, template: ast.stmt
    ) -> ast.Assign | None:
        """Returns ``target = max(target, x)`` for ``target = body if test else orelse``, or None."""
        key = _reference_key(target)
        if key is None or not isinstance(test, ast.Compare) or len(test.ops) != 1:
            return None
        if not isinstance(test.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
            return None
        keeps_target = _reference_key(body) == key
        value = orelse if keeps_target else body
        if not keeps_target and _reference_key(orelse) != key:
            return None
        if _reads_reference(value, key) or not self._is_repeatable(value) or not self._is_repeatable(target):
            return None
        dumped = ast.dump(value)
        operands = [_reference_key(node) == key for node in (test.left, test.comparators[0])]
        others = [node for node, is_target in zip((test.left, test.comparators[0]), operands) if not is_target]
        if len(others) != 1 or ast.dump(others[0]) != dumped:
            return None
        value_is_larger = isinstance(test.ops[0], (ast.Gt, ast.GtE)) == operands[1]
        name = "max" if value_is_larger != keeps_target else "min"
        # ``max(a, b)`` returns ``a`` if it cannot compare them
        arguments = [value, astutils.as_load(target)] if keeps_target else [astutils.as_load(target), value]
        return self._update(target, name, arguments, template)

    def _collected(self, target: ast.expr, call: ast.Call, template: ast.stmt) -> ast.Assign | None:
        """Returns ``target = max(target, x)`` for a call of ``max`` that has ``target`` as one of its arguments."""
        key = _reference_key(target)
        if key is None or not isinstance(call.func, ast.Name):
            return None
        name = call.func.id

        def arguments_of(node: ast.expr) -> list[ast.expr]:
            is_same = isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name
            if not is_same or not _reads_reference(node, key) or node.keywords or len(node.args) < 2:
                return [node]
            return [argument for child in node.args for argument in arguments_of(child)]

        arguments = arguments_of(call)
        others = [argument for argument in arguments if _reference_key(argument) != key]
        if len(others) != len(arguments) - 1 or any(_reads_reference(argument, key) for argument in others):
            return None
        if any(isinstance(argument, ast.Starred) for argument in others) or not self._is_repeatable(target):
            return None
        value = others[0]
        for other in others[1:]:
            value = _located(ast.Call(func=_name_load(name, call), args=[value, other], keywords=[]), call)
        is_first = _reference_key(arguments[0]) == key
        element = astutils.as_load(target)
        return self._update(target, name, [element, value] if is_first else [value, element], template)

    def _split(self, target: ast.expr, value: ast.BinOp, template: ast.stmt) -> list[ast.stmt] | None:
        """Returns ``target = target + x`` and ``target = target - y`` for ``target = x + target - y``, or None."""
        if not self._needs_split(target) or not self._is_repeatable(target):
            return None
        keys = {_reference_key(target)}
        if ast.unparse(target.slice) in (":", "...", "Ellipsis"):
            keys.add(_reference_key(target.value))
        if isinstance(value.op, (ast.Add, ast.Sub)):
            operators = (ast.Add, ast.Sub)
        elif isinstance(value.op, astutils.COMMUTATIVE_OPERATORS):
            operators = (type(value.op),)
        else:
            return None

        array = astutils.rname(target)

        def is_other(node: ast.expr) -> bool:
            """An operand cannot read the array, because the first update would already have changed it."""
            return array not in name_flow([ast.copy_location(ast.Expr(value=node), node)]).reads

        def operands_of(node: ast.expr, is_added: bool) -> list[tuple[ast.expr, bool]]:
            if isinstance(node, ast.BinOp) and isinstance(node.op, operators) and not is_other(node):
                right_is_added = is_added != isinstance(node.op, ast.Sub)
                return operands_of(node.left, is_added) + operands_of(node.right, right_is_added)
            return [(node, is_added)]

        operands = operands_of(value, True)
        others = [(node, is_added) for node, is_added in operands if is_other(node)]
        elements = [is_added for node, is_added in operands if _reference_key(node) in keys]
        if elements != [True] or len(others) != len(operands) - 1:
            return None
        updates = []
        for operand, is_added in others:
            operator = operators[0]() if is_added else ast.Sub()
            update = _located(ast.BinOp(left=astutils.as_load(target), op=operator, right=operand), template)
            assignment = _located(ast.Assign(targets=[astutils.copy_tree(target)], value=update), template)
            assignment.augmented_op = operator
            assignment.accumulator_side = "left"
            updates.append(ast.fix_missing_locations(assignment))
        return updates

    def _needs_split(self, target: ast.expr) -> bool:
        """Whether a target is a slice, or its index may depend on data, i.e., it contains a subscript or a variable."""
        return isinstance(target, ast.Subscript) and any(
            isinstance(node, (ast.Subscript, ast.Slice)) or (isinstance(node, ast.Name) and node.id in self._variables)
            for node in ast.walk(target.slice)
        )

    def _update(self, target: ast.expr, name: str, arguments: list[ast.expr], template: ast.stmt) -> ast.Assign | None:
        if name not in self._functions:
            return None
        call = _located(ast.Call(func=_name_load(name, template), args=arguments, keywords=[]), template)
        assignment = _located(ast.Assign(targets=[target], value=call), template)
        assignment.accumulation_function = name
        assignment.accumulator_side = "left" if _reference_key(arguments[0]) == _reference_key(target) else "right"
        return ast.fix_missing_locations(assignment)

    def _is_repeatable(self, expression: ast.expr) -> bool:
        """Whether an expression has the same value and no other effects if it is evaluated once or several times."""
        return not may_have_effects(expression, self.context.global_vars)


def _is_parallel_loop(loop: ast.For, global_vars: dict) -> bool:
    """Whether a loop is a map, or one of the ranges that :class:`NormalizeLoops` turns into a map."""
    return _is_parallel_range(loop.iter, global_vars) or cpa.is_dace_map_iterator(loop.iter, global_vars)


def _is_parallel_range(node: ast.expr, global_vars: dict) -> bool:
    """
    Whether an expression is a call of ``prange`` or ``parrange``. DaCe does not define such objects, so that these names
    have a meaning of their own only if the program does not define them. Otherwise, they must refer to ``numba.prange``.
    """
    if not isinstance(node, ast.Call) or node.keywords or not 1 <= len(node.args) <= 3:
        return False
    function = iterators.closure_value(node.func, global_vars)
    if function is iterators.UNRESOLVED:
        return isinstance(node.func, ast.Name) and node.func.id in ("prange", "parrange")
    numba = sys.modules.get("numba")
    return numba is not None and function is getattr(numba, "prange", None)


def _reference_key(expression: ast.AST) -> str | None:
    """
    Returns a key that is equal for reads and writes of the same expression, or None if it does not refer to storage.
    """
    if not isinstance(expression, (ast.Name, ast.Subscript, ast.Attribute)):
        return None
    return ast.dump(astutils.as_load(expression))


def _reads_reference(expression: ast.AST, key: str) -> bool:
    """Whether any subexpression reads the storage identified by ``key``."""
    return any(_reference_key(node) == key for node in ast.walk(expression))


class CallIndexGrids(_BodyTransformer):
    """
    Rewrites ``numpy.mgrid[0:n, 1:m]``, which computes an array although it is a subscript, into a function call.
    """

    name = "call-index-grids"

    def apply(self, tree: ast.FunctionDef, context) -> ast.FunctionDef:
        return _IndexGridCaller(context.global_vars).visit(tree)


class _IndexGridCaller(ast.NodeTransformer):
    def __init__(self, global_vars: dict):
        self.global_vars = global_vars

    def _is_index_grid(self, node: ast.expr) -> bool:
        """Whether an expression refers to ``numpy.mgrid``."""
        if isinstance(node, ast.Name):
            return self.global_vars.get(node.id) is numpy.mgrid
        if isinstance(node, ast.Attribute) and node.attr == "mgrid" and isinstance(node.value, ast.Name):
            # Preprocessing replaces module aliases by the name of the module, which may not be in the globals
            return self.global_vars.get(node.value.id) is numpy or node.value.id == "numpy"
        return isinstance(node, ast.Constant) and node.value is numpy.mgrid

    def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
        self.generic_visit(node)
        if not self._is_index_grid(node.value):
            return node
        slices = node.slice.elts if isinstance(node.slice, ast.Tuple) else []  # One slice is the same as ``arange``
        if not slices or not all(isinstance(each, ast.Slice) and each.upper is not None for each in slices):
            return node
        if any(isinstance(part, ast.Constant) and isinstance(part.value, complex) for part in ast.walk(node.slice)):
            return node  # A number of points instead of a step
        starts = [each.lower or ast.Constant(value=0) for each in slices]
        steps = [each.step or ast.Constant(value=1) for each in slices]
        bounds = [starts, [each.upper for each in slices], steps]
        arguments = [ast.Tuple(elts=each, ctx=ast.Load()) for each in bounds]
        return _located(ast.Call(func=ast.Constant(value=index_grid), args=arguments, keywords=[]), node)


class FoldSliceCalls(_BodyTransformer):
    """
    Rewrites ``A[slice(2, 10, 2)]`` into ``A[2:10:2]``, if ``slice`` refers to the built-in.

    Otherwise, a later stage would interpret the call as an integer index, which removes the dimension from the result.
    """

    name = "fold-slice-calls"

    def apply(self, tree: ast.FunctionDef, context) -> ast.FunctionDef:
        self.context = context
        if context.global_vars.get("slice", builtins.slice) is not builtins.slice:
            return tree
        _SliceCallFolder().visit(tree)
        return tree


class _SliceCallFolder(ast.NodeTransformer):
    """Replaces ``slice(...)`` calls in the indices of subscripts by ``ast.Slice``."""

    def visit_Subscript(self, node: ast.Subscript) -> ast.Subscript:
        self.generic_visit(node)
        elements = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        folded = [_fold_slice_call(element) for element in elements]
        if all(new is old for new, old in zip(folded, elements)):
            return node
        if isinstance(node.slice, ast.Tuple):
            node.slice.elts = folded
        else:
            node.slice = folded[0]
        return ast.fix_missing_locations(node)


def _fold_slice_call(element: ast.expr) -> ast.expr:
    """Converts ``slice(a, b, c)`` to an :class:`ast.Slice`, or returns other elements unchanged."""
    if not (isinstance(element, ast.Call) and isinstance(element.func, ast.Name) and element.func.id == "slice"):
        return element
    if element.keywords or not 1 <= len(element.args) <= 3:
        return element

    def bound(argument: ast.expr | None) -> ast.expr | None:
        # ``slice(None, 5)`` is the same as ``[:5]``
        if argument is None or (isinstance(argument, ast.Constant) and argument.value is None):
            return None
        return argument

    if len(element.args) == 1:  # slice(stop)
        lower, upper, step = None, bound(element.args[0]), None
    else:
        lower, upper = bound(element.args[0]), bound(element.args[1])
        step = bound(element.args[2]) if len(element.args) > 2 else None
    return _located(ast.Slice(lower=lower, upper=upper, step=step), element)


class NormalizeLoops(_BodyTransformer):
    """
    Normalizes the headers of loops:

    - ``range(stop)`` and ``range(start, stop)`` become ``range(start, stop, step)``.
    - ``prange(...)`` and ``parrange(...)`` become one-dimensional ``dace.map[...]`` ranges.
    - ``while`` loops with complex tests become ``while True`` loops that start with ``if not <test>: break``. There,
      :class:`ANFTransform` can hoist parts of the test into the body, and ``continue`` still evaluates the test again.
    """

    name = "normalize-loops"

    def transform_statement(self, statement: ast.stmt) -> ast.stmt | list[ast.stmt] | None:
        if isinstance(statement, CANONICAL_LEAVES):
            return statement
        if isinstance(statement, ast.For) and _is_parallel_range(statement.iter, self.context.global_vars):
            statement.iter = _parallel_range_map(statement.iter)
            return self._recurse(statement)
        if isinstance(statement, ast.For):
            self._normalize_iterable(statement.iter)
            assignments = self._keep_bounds(statement)
            return [*assignments, self._recurse(statement)] if assignments else self._recurse(statement)
        if isinstance(statement, ast.While) and not cpa.is_test(statement.test):
            break_if = _located(
                ast.If(
                    test=_located(ast.UnaryOp(op=ast.Not(), operand=statement.test), statement.test),
                    body=[_located(ast.Break(), statement)],
                    orelse=[],
                ),
                statement,
            )
            statement.test = _located(ast.Constant(value=True), statement)
            statement.body.insert(0, break_if)
            return self._recurse(statement)
        return self._recurse(statement)

    def _keep_bounds(self, loop: ast.For) -> list[ast.stmt]:
        """Assigns the arguments of ``range`` that the body of a loop changes to temporaries, as they are read once."""
        if iterators.iteration_function(loop.iter, self.context.global_vars) is not range:
            return []
        changed = name_flow(loop.body).writes
        assignments = []
        for i, argument in enumerate(loop.iter.args):
            if name_flow(argument).reads & changed:
                name = self.context.fresh_name("__bound")
                # Adding zero creates a new value instead of another name for the same one
                value = ast.BinOp(argument, ast.Add(), ast.Constant(0))
                assignment = _located(_assign(name, value, loop), loop)
                assignments.append(assignment)
                loop.iter.args[i] = _name_load(name, loop)
                provenance.record_expression_source(argument, assignment.targets[0], loop.iter.args[i])
        return assignments

    def _normalize_iterable(self, node: ast.expr) -> None:
        """Completes the arguments of all ``range`` calls in an iterable expression."""
        function = iterators.iteration_function(node, self.context.global_vars)
        if function is range:
            if len(node.args) == 1:
                node.args.insert(0, _located(ast.Constant(value=0), node))
            if len(node.args) == 2:
                node.args.append(_located(ast.Constant(value=1), node))
        elif function is not None:
            for argument in node.args:
                self._normalize_iterable(argument)


class KeepLoopVariables:
    """
    Assigns the variables of loops to a name (``for j in range(N): i = j; f(j)``) if their value matters after the loop,
    or if the loop changes them, as generated code computes the next iteration from the variable.
    """

    name = "keep-loop-variables"

    def apply(self, tree: ast.FunctionDef, context) -> ast.FunctionDef:
        self.context = context
        self._visit_body(tree.body, set(), set(), change=True)
        return tree

    def _visit_body(self, body: list[ast.stmt], live: set[str], live_in_loop: set[str], change: bool) -> set[str]:
        """
        Computes the names whose value matters, and transforms loops.

        :param body: The statements.
        :param live: The names whose value is read after the statements.
        :param live_in_loop: The names whose value is read after a ``break`` or ``continue``.
        :param change: If False, does not transform the loops.
        :return: The names whose value is read by the statements, or after them.
        """
        for statement in reversed(body):
            if isinstance(statement, (ast.For, ast.While)):
                live = self._visit_loop(statement, live, live_in_loop, change)
                continue
            flow = name_flow(statement)
            if isinstance(statement, ast.If):
                branches = (statement.body, statement.orelse)
                reads = [self._visit_body(branch, live, live_in_loop, change) for branch in branches]
                live = name_flow(statement.test).reads.union(*reads)
            elif isinstance(statement, NamedRegionStmt):
                live = self._visit_body(statement.body, live, live_in_loop, change)
            elif isinstance(statement, (ast.Break, ast.Continue)):
                live = live_in_loop
            elif isinstance(statement, ast.Return):
                live = flow.reads
            elif isinstance(statement, (ast.Assign, ast.AnnAssign)):
                live = (live - flow.bound) | flow.reads
            else:
                live = live | flow.reads
                if isinstance(statement, (ast.With, ast.Try)):
                    handlers = [handler.body for handler in getattr(statement, "handlers", [])]
                    others = [getattr(statement, field, []) for field in ("body", "orelse", "finalbody")]
                    for each in (*others, *handlers):
                        self._visit_body(each, live, live | live_in_loop, change)
        return live

    def _visit_loop(self, loop: ast.For | ast.While, live: set[str], live_in_loop: set[str], change: bool) -> set[str]:
        """Transforms a loop (see :meth:`_visit_body`)."""
        after = self._visit_body(loop.orelse, live, live_in_loop, change) | live
        targets = name_flow(loop.target).bound if isinstance(loop, ast.For) else set()
        header = name_flow(loop.iter if isinstance(loop, ast.For) else loop.test).reads
        bound = name_flow(loop.body).bound
        before = after | header | (self._visit_body(loop.body, after, after, change=False) - targets)
        if not change:
            return before
        self._visit_body(loop.body, before, before, change=True)
        needed = targets & (after | _assigned_outside_loop_headers(loop.body))
        # The parameters of maps only exist inside the map
        if needed and iterators.iteration_object(loop.iter, self.context.global_vars) is None:
            for target in ast.walk(loop.target):
                if isinstance(target, ast.Name) and target.id in needed:
                    name, target.id = target.id, self.context.fresh_name(f"__{target.id}_")
                    if name not in bound:
                        rename = astutils.ASTFindReplace({name: target.id})
                        loop.body = [rename.visit(statement) for statement in loop.body]
                    loop.body.insert(0, _assign(name, _name_load(target.id, loop), loop))
        return before


def _assigned_outside_loop_headers(body: list[ast.stmt]) -> set[str]:
    """
    The names that statements assign, except for the variables of loops, for which generated code uses new symbols.
    """
    nodes = [node for statement in body for node in ast.walk(statement)]
    headers = {id(name) for node in nodes if isinstance(node, ast.For) for name in ast.walk(node.target)}
    return {
        node.id
        for node in nodes
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load) and id(node) not in headers
    }


class InlineRanges:
    """Replaces names that only refer to a ``range`` in the headers of loops (``r = range(N)``, ``for i in r``)."""

    name = "inline-ranges"

    def apply(self, tree: ast.FunctionDef, context) -> ast.FunctionDef:
        self.context = context
        names = [node for node in cpa.walk(tree) if isinstance(node, ast.Name)]
        assigned = [node.id for node in names if not isinstance(node.ctx, ast.Load)]
        assigned += [node.arg for node in cpa.walk(tree) if isinstance(node, ast.arg)]
        in_headers = [
            name for node in ast.walk(tree) if isinstance(node, ast.For) for name in self._iterable_names(node.iter)
        ]
        loaded = [node.id for node in names if isinstance(node.ctx, ast.Load)]
        self.ranges: dict[str, ast.Call] = {}
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and iterators.iteration_function(node.value, context.global_vars) is range
                and assigned.count(node.targets[0].id) == 1
                and loaded.count(node.targets[0].id) == in_headers.count(node.targets[0].id)
            ):
                self.ranges[node.targets[0].id] = node.value
        if self.ranges:
            _RangeInliner(self.ranges, context).visit(tree)
        return tree

    def _iterable_names(self, node: ast.expr) -> list[str]:
        """The names in the header of a loop that refer to an iterable object."""
        if isinstance(node, ast.Name):
            return [node.id]
        if iterators.iteration_function(node, self.context.global_vars) in (None, range):
            return []
        return [name for argument in node.args for name in self._iterable_names(argument)]


class _RangeInliner(ast.NodeTransformer):
    """Assigns the arguments of ranges to names, and creates the ranges where they are used."""

    def __init__(self, ranges: dict[str, ast.Call], context):
        self.ranges = ranges
        self.context = context

    def visit_Assign(self, node: ast.Assign) -> ast.Assign | list[ast.Assign]:
        if node.value not in self.ranges.values():
            return node
        assignments = []
        for i, argument in enumerate(node.value.args):
            if not isinstance(argument, ast.Constant):
                name = self.context.fresh_name("__range")
                assignments.append(_assign(name, argument, node))
                node.value.args[i] = _name_load(name, node)
        return assignments

    def visit_Name(self, node: ast.Name) -> ast.expr:
        if node.id in self.ranges and isinstance(node.ctx, ast.Load):
            return _located(astutils.copy_tree(self.ranges[node.id]), node)
        return node


def _expression_snapshot(statement: ast.stmt) -> list[tuple[str, ast.AST]]:
    """Copies the expression fields that ANF rewrites in place."""
    return [
        (field, astutils.copy_tree(getattr(statement, field)))
        for field in cpa.EXPRESSION_FIELDS.get(type(statement), ())
        if getattr(statement, field, None) is not None
    ]


def _restore_expressions(statement: ast.stmt, snapshot: list[tuple[str, ast.AST]]) -> None:
    """Undoes the changes to a statement since :func:`_expression_snapshot`."""
    for field, original in snapshot:
        setattr(statement, field, original)


class ANFTransform(_BodyTransformer):
    """
    Converts expressions to A-normal form: Compound subexpressions are assigned to new temporaries, such that all
    remaining expressions match the flat grammar of the CPA.

    Expressions that Python only evaluates under a condition (``a if test else b``, and ``b`` in ``a and b``) are
    assigned in the branches of an ``if`` statement. Statements without a canonical form do not change.

    Subexpressions that stay in the statement are evaluated after those that move out of it. If one of the latter may
    have effects, everything that Python evaluates before it has to move as well (see :meth:`_flatten_in_order`).
    """

    name = "anf"

    def transform_statement(self, statement: ast.stmt) -> ast.stmt | list[ast.stmt] | None:
        if isinstance(statement, CANONICAL_LEAVES) or isinstance(statement, _TERMINAL_STMTS):
            return statement
        if isinstance(statement, ast.Assign) and isinstance(statement.value, ast.IfExp) and len(statement.targets) == 1:
            branches = [statement.value.body, statement.value.orelse]
            body, orelse = ([_replace_value(statement, branch)] for branch in branches)
            return self.transform_statement(_located(ast.If(statement.value.test, body, orelse), statement))
        hoisted: list[ast.stmt] = []
        snapshot = _expression_snapshot(statement)
        try:
            _check_named_expressions(statement)
            if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
                self._flatten_assignment(statement, hoisted)
            elif cpa.has_annotated_memlet(statement):
                # The volume looks like a function call, but remains in the statement
                for operand in (statement.value.left, statement.value.right):
                    if isinstance(operand, ast.Subscript):
                        operand.slice = self._flatten_index(operand.slice, hoisted)
            elif isinstance(statement, ast.Expr) and (
                isinstance(statement.value, (ast.Call, ast.BinOp)) or let_parts(statement.value) is not None
            ):
                statement.value = self._flatten(statement.value, hoisted, level="flat")
            elif isinstance(statement, ast.If):
                statement.test = self._flatten_test(statement.test, hoisted)
                self._recurse(statement)
            elif isinstance(statement, ast.While):
                # Tests are already flat after NormalizeLoops
                self._recurse(statement)
            elif isinstance(statement, ast.For):
                if iterators.iteration_object(statement.iter, self.context.global_vars) is None:
                    statement.iter = self._flatten_iterable(statement.iter, hoisted)
                else:
                    # The subscript may be nested, as in ``dace.map[0:N] @ schedule``
                    for subscript in ast.walk(statement.iter):
                        if isinstance(subscript, ast.Subscript):
                            subscript.slice = self._flatten_index(subscript.slice, hoisted)
                was_in_dataflow_scope = self.context.in_dataflow_scope
                self.context.in_dataflow_scope |= cpa.is_dace_map_iterator(statement.iter, self.context.global_vars)
                self._recurse(statement)
                self.context.in_dataflow_scope = was_in_dataflow_scope
            elif isinstance(statement, ast.Return) and statement.value is not None:
                if isinstance(statement.value, ast.Tuple):
                    statement.value.elts = self._flatten_all(statement.value.elts, hoisted, "atom")
                else:
                    statement.value = self._flatten(statement.value, hoisted, level="atom")
            else:
                self._recurse(statement)
        except _ShortCircuitHazard:
            # The hoisted assignments are dropped, so the names that refer to them have to be replaced as well
            _restore_expressions(statement, snapshot)
            return statement  # MarkOpaque handles it
        return hoisted + [statement] if hoisted else statement

    def _flatten_assignment(self, statement: ast.Assign, hoisted: list[ast.stmt]) -> None:
        """Flattens an assignment. Python evaluates the value before the parts of the target."""
        target, value = statement.targets[0], statement.value
        if cpa.is_unpacking(statement):
            # A callback can call a Python function and unpack its result at once
            is_callback = isinstance(value, ast.Call) and _is_python_callback_callee(
                value.func, self.context.global_vars
            )
            value = self._flatten(value, hoisted, level="flat")
            if not is_callback and not cpa.is_atom(value):
                value = self._hoist(value, hoisted, "__unpack")
            statement.value = value
            return
        operator = getattr(statement, "augmented_op", None)
        if operator is not None and isinstance(value, ast.BinOp):
            # The operand that reads the target. In a map, conflict resolution applies the update to the latest value,
            # because its iterations have no order.
            side = getattr(statement, "accumulator_side", "left")
            later = [value.right] if side == "left" and not self.context.in_dataflow_scope else []
            is_separate = self._have_effects(later) and not is_settled(value.left, self.context.global_vars)
            value.left = self._flatten_part(value.left, hoisted, "operand", later)
            value.right = self._flatten(value.right, hoisted, level="operand")
            if is_separate:
                # The statement does not read its target anymore
                del statement.augmented_op
                if hasattr(statement, "accumulator_side"):
                    del statement.accumulator_side
                else:
                    statement.separate_update = operator
        else:
            statement.value = self._flatten_part(value, hoisted, "flat", [target])
        statement.targets[0] = self._flatten_target(target, hoisted)

    def _have_effects(self, expressions: list[ast.expr]) -> bool:
        return any(may_have_effects(expression, self.context.global_vars) for expression in expressions)

    def _keep_value(self, expr: ast.expr, hoisted: list[ast.stmt]) -> ast.expr:
        """Assigns a flat expression to a temporary, if effects of later expressions could change its value."""
        return expr if is_settled(expr, self.context.global_vars) else self._hoist(expr, hoisted)

    def _flatten_part(
        self, expr: ast.expr, hoisted: list[ast.stmt], level: str, later: list[ast.expr]
    ) -> ast.expr:
        """
        Flattens a part of an expression or statement.

        :param later: The original expressions of the other parts that Python evaluates after this one.
        """
        has_later_effects = self._have_effects(later)
        result = self._flatten(expr, hoisted, level)
        return self._keep_value(result, hoisted) if has_later_effects else result

    def _flatten_all(self, expressions: list[ast.expr], hoisted: list[ast.stmt], level: str) -> list[ast.expr]:
        """Flattens expressions that Python evaluates from left to right."""
        return self._flatten_in_order(expressions, hoisted, lambda expr: self._flatten(expr, hoisted, level))

    def _flatten_in_order(
        self, expressions: list[ast.expr], hoisted: list[ast.stmt], flatten: Callable[[ast.expr], ast.expr]
    ) -> list[ast.expr]:
        """
        Applies a function that flattens an expression to several expressions that Python evaluates from left to right.
        """
        has_effects = [self._have_effects([expression]) for expression in expressions]
        result = []
        for index, expression in enumerate(expressions):
            flat = flatten(expression)
            result.append(self._keep_value(flat, hoisted) if any(has_effects[index + 1 :]) else flat)
        return result

    def _hoist(self, expr: ast.expr, hoisted: list[ast.stmt], prefix: str = "__anf") -> ast.Name:
        """
        Assigns an expression to a new temporary and returns its name, on which the source of the expression is recorded
        for messages (see :mod:`dace.frontend.python.nextgen.provenance`).
        """
        temp = self.context.fresh_name(prefix)
        assignment = _assign(temp, expr, expr)
        hoisted.append(assignment)
        name_node = _name_load(temp, expr)
        provenance.record_expression_source(expr, name_node, assignment.targets[0])
        return name_node

    def _flatten(self, expr: ast.expr, hoisted: list[ast.stmt], level: str) -> ast.expr:
        """
        Flattens an expression to a canonical level, and hoists subexpressions as needed.

        :param expr: The expression, which may change in place.
        :param hoisted: The list to which the assignments of temporaries are added.
        :param level: ``'atom'``, ``'operand'`` (atoms and data subscripts), ``'atomexpr'``, or ``'flat'``.
        """
        if isinstance(expr, ast.IfExp):
            return self._hoist_conditional(expr.test, expr.body, expr.orelse, hoisted)
        bound = let_parts(expr)
        if bound is not None:
            for binding in bound[0]:
                self._flatten(binding, hoisted, level="atom")
            return self._flatten(bound[1], hoisted, level)
        if isinstance(expr, ast.NamedExpr):
            value = self._flatten(expr.value, hoisted, level="flat")
            hoisted.append(_assign(expr.target.id, value, expr))
            return _name_load(expr.target.id, expr)
        if isinstance(expr, ast.BoolOp):
            result = self._flatten_boolean(expr, hoisted, is_test=False)
            if level in ("atom", "operand") and not isinstance(result, ast.Name):
                return self._hoist(result, hoisted)
            return result
        if isinstance(expr, ast.UnaryOp):
            expr.operand = self._flatten(expr.operand, hoisted, level="atom" if level == "atom" else "operand")
            return expr
        if isinstance(expr, ast.BinOp):
            expr.left, expr.right = self._flatten_all([expr.left, expr.right], hoisted, "operand")
            return expr if level not in ("atom", "operand") else self._hoist(expr, hoisted)
        if isinstance(expr, ast.Compare):
            expr.left, *expr.comparators = self._flatten_all([expr.left, *expr.comparators], hoisted, "operand")
            return expr if level not in ("atom", "operand") else self._hoist(expr, hoisted)
        if isinstance(expr, ast.Subscript) and isinstance(expr.ctx, ast.Load):
            if not cpa.is_dataref(expr.value):
                # Also reduces nested structure members (``outer.inner.data``)
                expr.value = self._flatten(expr.value, hoisted, level="atom")
            if not cpa.is_dataref(expr.value):
                raise _ShortCircuitHazard
            if self._have_effects([expr.slice]):
                expr.value = self._keep_value(expr.value, hoisted)
            expr.slice = self._flatten_index(expr.slice, hoisted)
            return expr if level != "atom" else self._hoist(expr, hoisted)
        if isinstance(expr, ast.Call):
            reduction = self._hoist_reduction(expr, hoisted)
            if reduction is not None:
                return reduction
            if isinstance(expr.func, ast.Attribute) and not cpa.is_atom(expr.func):
                # Name the object (``numpy.arange(10).reshape(10, 1)``), which Python evaluates before the arguments
                expr.func = self._as_dataref(expr.func, hoisted)
            if not cpa.is_atom(expr.func):
                raise _ShortCircuitHazard
            if any(keyword.arg is None for keyword in expr.keywords):
                raise _ShortCircuitHazard
            accepts_sequences = astutils.rname(expr.func).startswith("numpy.")
            count = len(expr.args)

            def flatten_argument(argument: ast.expr) -> ast.expr:
                if accepts_sequences:
                    argument = self._hoist_comprehension(argument, hoisted)
                return self._flatten_call_argument(argument, hoisted)

            arguments = [*expr.args, *(keyword.value for keyword in expr.keywords)]
            is_nested = isinstance(expr.func, ast.Attribute) and not isinstance(expr.func.value, ast.Name)
            if is_nested and self._have_effects(arguments) and not is_settled(expr.func, self.context.global_vars):
                expr.func.value = self._keep_value(expr.func.value, hoisted)
            arguments = self._flatten_in_order(arguments, hoisted, flatten_argument)
            expr.args = arguments[:count]
            for keyword, value in zip(expr.keywords, arguments[count:]):
                keyword.value = value
            return expr if level == "flat" else self._hoist(expr, hoisted)
        if isinstance(expr, (ast.List, ast.Tuple)) and isinstance(getattr(expr, "ctx", ast.Load()), ast.Load):
            # Literals of sequences are compile-time values and only need a name if they are not assigned directly
            expr.elts = self._flatten_all(expr.elts, hoisted, "atom")
            return expr if level == "flat" else self._hoist(expr, hoisted)
        if isinstance(expr, ast.Dict):
            # A key that is None represents ``**expansion``
            if any(key is None for key in expr.keys):
                raise _ShortCircuitHazard
            # Python evaluates each value directly after its key
            items = self._flatten_all([each for item in zip(expr.keys, expr.values) for each in item], hoisted, "atom")
            expr.keys, expr.values = items[::2], items[1::2]
            return expr if level == "flat" else self._hoist(expr, hoisted)
        if isinstance(expr, ast.Attribute) and not cpa.is_dataref(expr):
            # Nested structure members (``outer.inner.leaf``)
            expr = self._as_dataref(expr, hoisted)
        if cpa.is_atom(expr):
            return expr
        raise _ShortCircuitHazard

    def _flatten_iterable(self, expr: ast.expr, hoisted: list[ast.stmt]) -> ast.expr:
        """Flattens the object that a loop iterates over (see ``cpa.is_iterable``)."""
        function = iterators.iteration_function(expr, self.context.global_vars)
        if function is None:
            return self._flatten(expr, hoisted, level="atom")
        if function is range:
            expr.args = self._flatten_all(expr.args, hoisted, "atom")
        else:
            has_effects = [self._have_effects([argument]) for argument in expr.args]
            for index, argument in enumerate(expr.args):
                flat = self._flatten_iterable(argument, hoisted)
                # Nested functions such as ``range`` stay in the loop header, and only have atoms as arguments
                is_object = iterators.iteration_function(flat, self.context.global_vars) is None
                keep = is_object and any(has_effects[index + 1 :])
                expr.args[index] = self._keep_value(flat, hoisted) if keep else flat
        for keyword in expr.keywords:
            keyword.value = self._flatten(keyword.value, hoisted, level="atom")
        return expr

    def _flatten_test(self, expr: ast.expr, hoisted: list[ast.stmt]) -> ast.expr:
        """Flattens an expression of which only the truth value matters (see ``cpa.is_test``)."""
        if isinstance(expr, ast.BoolOp):
            return self._flatten_boolean(expr, hoisted, is_test=True)
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
            expr.operand = self._flatten_test(expr.operand, hoisted)
            return expr
        return self._flatten(expr, hoisted, level="atomexpr")

    def _flatten_boolean(self, expr: ast.BoolOp, hoisted: list[ast.stmt], is_test: bool) -> ast.expr:
        """
        Flattens ``and`` and ``or``. The remaining operands move to a branch if evaluating them early could matter.

        :param is_test: Whether only the truth value of the result matters, and the result is evaluated lazily.
        """
        values: list[ast.expr] = []
        for index, value in enumerate(expr.values):
            operand_hoisted: list[ast.stmt] = []
            flat_value = astutils.copy_tree(value)
            if is_test or _is_boolean(value):
                flat_value = self._flatten_test(flat_value, operand_hoisted)
            else:
                flat_value = self._flatten(flat_value, operand_hoisted, level="atomexpr")
            must_be_lazy = _reads_element(value) if not operand_hoisted else not _is_simple_arithmetic(value)
            if index > 0 and must_be_lazy and (operand_hoisted or not is_test):
                return self._hoist_boolean(expr.op, values, expr.values[index:], hoisted, is_test)
            hoisted.extend(operand_hoisted)
            values.append(flat_value)
        expr.values = values
        return expr

    def _hoist_boolean(
        self, op: ast.boolop, first: list[ast.expr], rest: list[ast.expr], hoisted: list[ast.stmt], is_test: bool
    ) -> ast.Name:
        """Assigns the value of ``first and rest`` (or ``or``) to a new temporary, and returns its name."""
        operands = [
            _located(ast.BoolOp(op, values), values[0]) if len(values) > 1 else values[0] for values in (first, rest)
        ]
        if is_test:
            operands = [_truth_value(operand) for operand in operands]
        name = self.context.fresh_name("__value")
        hoisted.append(_assign(name, operands[0], operands[0]))
        result, test = _name_load(name, operands[0]), _name_load(name, operands[0])
        if isinstance(op, ast.Or):
            test = _located(ast.UnaryOp(ast.Not(), test), test)
        branch = _located(ast.If(test, [_assign(name, operands[1], operands[1])], []), result)
        hoisted.extend(self._transform_body([branch]))
        return result

    def _hoist_conditional(self, test: ast.expr, body: ast.expr, orelse: ast.expr, hoisted: list[ast.stmt]) -> ast.Name:
        """Assigns one of two expressions to a new temporary, and returns its name."""
        name = self.context.fresh_name("__value")
        branch = ast.If(test, [_assign(name, body, body)], [_assign(name, orelse, orelse)])
        hoisted.extend(self._transform_body([_located(branch, test)]))
        return _name_load(name, test)

    def _hoist_reduction(self, call: ast.Call, hoisted: list[ast.stmt]) -> ast.Name | None:
        """
        Computes ``sum``, ``any`` or ``all`` of a comprehension with a loop.

        :return: The name of the result, or None if the call is something else.
        """
        function = iterators.closure_value(call.func, self.context.global_vars)
        if function not in (sum, any, all) or call.keywords or len(call.args) != 1:
            return None
        if not isinstance(call.args[0], (ast.GeneratorExp, ast.ListComp)) or len(call.args[0].generators) != 1:
            return None
        name, item = self.context.fresh_name("__value"), self.context.fresh_name("__item")
        load, value = _name_load(name, call), _name_load(item, call)
        if function is sum:
            body = [_assign(name, ast.BinOp(load, ast.Add(), value), call)]
        else:
            test = value if function is any else ast.UnaryOp(ast.Not(), value)
            body = [ast.If(test, [_assign(name, ast.Constant(function is any), call), ast.Break()], [])]
        hoisted.append(_assign(name, ast.Constant(0 if function is sum else function is all), call))
        hoisted.extend(self._comprehension_loop(call.args[0], item, body))
        return load

    def _comprehension_loop(
        self, node: ast.GeneratorExp | ast.ListComp, item: str, body: list[ast.stmt]
    ) -> list[ast.stmt]:
        """Creates canonical statements that run a loop body for each item of a comprehension."""
        node = astutils.copy_tree(node)
        loop = ast.For(ast.Name(item, ast.Store()), ast.GeneratorExp(node.elt, node.generators), body, [])
        statements = [_located(loop, node)]
        for each in (InlineGeneratorExpressions(), SplitComparisonChains(), DesugarStatements(), NormalizeLoops()):
            each.context = self.context
            statements = each._transform_body(statements)
        return self._transform_body(statements)

    def _hoist_comprehension(self, argument: ast.expr, hoisted: list[ast.stmt]) -> ast.expr:
        """Assigns a list comprehension to a new temporary, if every iteration creates one item."""
        if not isinstance(argument, ast.ListComp) or len(argument.generators) != 1 or argument.generators[0].ifs:
            return argument
        name, item = self.context.fresh_name("__list"), self.context.fresh_name("__item")
        statements = self._comprehension_loop(argument, item, [ast.Pass()])
        reason = "[opaque-syntax:ListComp] list comprehension"
        marker = OpaqueStmt(_assign(name, argument, argument), reason, name_flow(argument).reads, {name})
        if not any(True for each in statements for _ in cpa._violations_in_statement(each, self.context.global_vars)):
            marker.native = cpa.CollectedItems(name, item, statements)
        hoisted.append(marker)
        return _name_load(name, argument)

    def _flatten_call_argument(self, argument: ast.expr, hoisted: list[ast.stmt]) -> ast.expr:
        """
        Flattens a call argument or keyword value to an atom, and hoists unary operations on names.

        Replacements take data operands by container name, so ``numpy.exp(-alpha)`` becomes
        ``b = -alpha; numpy.exp(b)``. Constant operands are compile-time values and stay.
        """
        if isinstance(argument, ast.Lambda):
            return argument  # Canonical as a call argument (see cpa.is_call_argument)
        flattened = self._flatten(argument, hoisted, level="atom")
        if isinstance(flattened, ast.UnaryOp) and not isinstance(flattened.operand, ast.Constant):
            return self._hoist(flattened, hoisted)
        return flattened

    def _flatten_target(self, target: ast.expr, hoisted: list[ast.stmt]) -> ast.expr:
        if isinstance(target, ast.Attribute) and not cpa.is_dataref(target):
            return self._as_dataref(target, hoisted)
        if isinstance(target, ast.Subscript):
            if not cpa.is_dataref(target.value):
                # Name the base of a chained target (``A[:, 1:5][:, 0:2] = ...``). This is only correct if the base is a
                # view, which lowering checks once types are known.
                already_hoisted = len(hoisted)
                target.value = self._flatten(target.value, hoisted, level="atom")
                for lifted in hoisted[already_hoisted:]:
                    lifted.aliasing_required = True
            elif self._have_effects([target.slice]):
                target.value = self._keep_value(target.value, hoisted)
            target.slice = self._flatten_index(target.slice, hoisted)
        return target

    def _as_dataref(self, node: ast.expr, hoisted: list[ast.stmt]) -> ast.expr:
        """
        Reduces a chain of attributes (``outer.inner.leaf``) to a name or an attribute of a name (``__anf0.leaf``), by
        assigning the intermediate objects to temporaries. The same applies to the base of a computed value
        (``(a @ b).T``).
        """
        if cpa.is_dataref(node) or not isinstance(node, ast.Attribute):
            return node
        root = node.value
        while isinstance(root, ast.Attribute):
            root = root.value
        if isinstance(root, ast.Constant):
            return node
        if not isinstance(root, ast.Name):
            node.value = self._flatten(node.value, hoisted, level="atom")
            return node
        base = self._as_dataref(node.value, hoisted)
        if not isinstance(base, ast.Name):
            base = self._hoist(base, hoisted)
        node.value = base
        return node

    def _flatten_index(self, index: ast.expr, hoisted: list[ast.stmt]) -> ast.expr:
        """
        Flattens a subscript index, and marks the temporaries that are created for it, since values in ranges have to be
        symbols instead of scalars.
        """
        already_hoisted = len(hoisted)
        result = self._flatten_index_parts(index, hoisted, [])
        for lifted in hoisted[already_hoisted:]:
            lifted.index_temporary = True
        return result

    def _flatten_index_parts(self, index: ast.expr, hoisted: list[ast.stmt], later: list[ast.expr]) -> ast.expr:
        """
        Flattens all parts of an index.

        :param later: The original expressions that Python evaluates after this part.
        """
        if isinstance(index, ast.Tuple):
            elements = list(index.elts)
            index.elts = [
                self._flatten_index_parts(element, hoisted, [*elements[i + 1 :], *later])
                for i, element in enumerate(elements)
            ]
            return index
        if isinstance(index, ast.Slice):
            fields = [field for field in ("lower", "upper", "step") if getattr(index, field) is not None]
            parts = [getattr(index, field) for field in fields]
            for i, field in enumerate(fields):
                setattr(index, field, self._flatten_index_expr(parts[i], hoisted, [*parts[i + 1 :], *later]))
            return index
        return self._flatten_index_expr(index, hoisted, later)

    def _flatten_index_expr(self, node: ast.expr, hoisted: list[ast.stmt], later: list[ast.expr]) -> ast.expr:
        """Flattens the operands of an index expression. A binary operation itself stays, as in ``A[i + 1]``."""
        has_later_effects = self._have_effects(later)
        if isinstance(node, ast.BinOp):
            operands = [node.left, node.right]
            node.left, node.right = self._flatten_in_order(
                operands, hoisted, lambda operand: self._flatten_operand(operand, hoisted)
            )
        else:
            node = self._flatten_operand(node, hoisted)
        return self._keep_value(node, hoisted) if has_later_effects else node

    def _flatten_operand(self, node: ast.expr, hoisted: list[ast.stmt]) -> ast.expr:
        """Flattens an expression in an index to an operand. Data subscripts (``columns[j]``) stay in place."""
        if isinstance(node, ast.Attribute) and not cpa.is_dataref(node):
            node = self._as_dataref(node, hoisted)
        if cpa.is_atom(node):
            return node
        if isinstance(node, ast.UnaryOp):
            node.operand = self._flatten_operand(node.operand, hoisted)
            return node
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load) and cpa.is_dataref(node.value):
            node.slice = self._flatten_index(node.slice, hoisted)
            is_view = isinstance(node.value, ast.Attribute) and node.value.attr in ("T", "real", "imag")
            if is_view or not cpa.is_bounded_index_operand(node):
                # An index may only contain one level of indirection, so ``A[x[x[i]]]`` needs a name for the inner read
                return self._hoist(node, hoisted)
            return node
        return self._flatten(node, hoisted, level="atom")


class _ShortCircuitHazard(Exception):
    """Raised if an expression cannot be hoisted without changing its meaning, or has no canonical form."""

    pass


def _is_simple_arithmetic(expr: ast.expr) -> bool:
    """Whether an expression can be evaluated at any time, as it cannot fail and has no side effects."""
    allowed = (ast.Name, ast.Constant, ast.UnaryOp, ast.Compare, ast.BoolOp, ast.expr_context, ast.unaryop, ast.cmpop)
    allowed += (ast.boolop, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.BinOp)
    return all(isinstance(node, allowed) and not _may_divide_by_zero(node) for node in ast.walk(expr))


def _may_divide_by_zero(node: ast.AST) -> bool:
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
        return False
    return not isinstance(node.right, ast.Constant) or not node.right.value


def _reads_element(node: ast.AST) -> bool:
    """Whether an expression can access an element that does not exist."""
    return any(isinstance(descendant, ast.Subscript) for descendant in ast.walk(node))


def _is_boolean(node: ast.expr) -> bool:
    """Whether the value of an expression is always a boolean value, as opposed to one of the operands."""
    if isinstance(node, ast.BoolOp):
        return all(_is_boolean(value) for value in node.values)
    return isinstance(node, ast.Compare) or (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not))


def _truth_value(node: ast.expr) -> ast.expr:
    """Converts an expression to a boolean value."""
    if _is_boolean(node):
        return node
    return _located(ast.UnaryOp(ast.Not(), _located(ast.UnaryOp(ast.Not(), node), node)), node)


def _replace_value(statement: ast.Assign, value: ast.expr) -> ast.Assign:
    """Copies an assignment, with a different value."""
    result = copy.copy(statement)
    result.targets = [astutils.copy_tree(target) for target in statement.targets]
    result.value = value
    return result


def _check_named_expressions(statement: ast.stmt) -> None:
    """
    Checks that ``(name := value)`` can become an assignment before the statement, i.e., that no other part of the
    statement reads the previous value of the name.
    """
    fields = cpa.EXPRESSION_FIELDS.get(type(statement), ())
    nodes = [
        node
        for name, field in ast.iter_fields(statement)
        if name in fields
        for expression in (field if isinstance(field, list) else [field])
        if expression is not None
        for node in ast.walk(expression)
    ]
    for named in (node for node in nodes if isinstance(node, ast.NamedExpr)):
        position = (named.target.lineno, named.target.col_offset)
        for node in nodes:
            if not isinstance(node, ast.Name) or node.id != named.target.id or node is named.target:
                continue
            if isinstance(node.ctx, ast.Store) or (node.lineno, node.col_offset) < position:
                raise _ShortCircuitHazard


class MarkOpaque(_BodyTransformer):
    """
    Wraps every statement that is still outside the CPA subset in an :class:`OpaqueStmt` with its inputs and outputs.
    """

    name = "mark-opaque"

    def apply(self, tree: ast.FunctionDef, context) -> ast.FunctionDef:
        self.return_type = tree.returns
        return super().apply(tree, context)

    def transform_statement(self, statement: ast.stmt) -> ast.stmt | list[ast.stmt] | None:
        if isinstance(statement, CANONICAL_LEAVES):
            return statement
        violations = list(cpa._violations_in_statement(statement, self.context.global_vars))
        if violations:
            return self._wrap(statement, violations[0])
        return self._recurse(statement)

    def _wrap(self, statement: ast.stmt, reason: str) -> list[ast.stmt]:
        statements, following = extract_exits(statement, self.context, self.return_type)
        flow = name_flow(statements)
        # The category shows that the statement is opaque because of its syntax, as opposed to a failure in lowering
        reason = f"[opaque-syntax:{type(statement).__name__}] {reason}"
        return [OpaqueStmt(statement, reason, flow.reads, flow.writes, originals=statements), *following]


class BatchOpaque(_BodyTransformer):
    """
    Merges adjacent :class:`OpaqueStmt` siblings, such that consecutive interpreter statements become one callback.

    Names that an earlier statement produces for a later one are not inputs of the merged marker.
    """

    name = "batch-opaque"

    def _transform_body(self, body: list[ast.stmt]) -> list[ast.stmt]:
        transformed = super()._transform_body(body)
        result: list[ast.stmt] = []
        for statement in transformed:
            previous = result[-1] if result else None
            if (
                isinstance(statement, OpaqueStmt)
                and isinstance(previous, OpaqueStmt)
                and statement.native is None
                and previous.native is None
            ):
                result[-1] = _merge_opaque(result[-1], statement)
            else:
                result.append(statement)
        return result


def _merge_opaque(first: OpaqueStmt, second: OpaqueStmt) -> OpaqueStmt:
    """Merges two adjacent opaque markers and combines their inputs and outputs."""
    inputs = set(first.inputs) | (set(second.inputs) - set(first.outputs))
    outputs = set(first.outputs) | set(second.outputs)
    reasons = list(dict.fromkeys([first.reason, second.reason]))  # Unique, in order
    return OpaqueStmt(first.original, "; ".join(reasons), inputs, outputs, originals=first.originals + second.originals)


def default_passes() -> list[_BodyTransformer]:
    """Returns the canonicalization passes in the order in which they run."""
    return [
        RenameHiddenFunctions(),
        RecognizeExplicitDataflow(),
        DetectAccumulations(),
        NormalizeMapUpdates(),
        InlineLambdas(),
        FoldSliceCalls(),
        CallIndexGrids(),
        DesugarMatch(),
        SplitComparisonChains(),
        InlineGeneratorExpressions(),
        DesugarStatements(),
        InlineRanges(),
        KeepLoopVariables(),
        NormalizeLoops(),
        ANFTransform(),
        MarkOpaque(),
        BatchOpaque(),
    ]
