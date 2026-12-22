# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Canonicalization passes: reduce a preprocessed Python AST to the Canonical
Python AST (CPA) subset defined in :mod:`~dace.frontend.python.nextgen.canonical.cpa`.

Pass order matters and is fixed by :func:`default_passes`:

1. :class:`RecognizeExplicitDataflow` — explicit-dataflow syntax (``with
   dace.tasklet``, ``@dace.map``/``mapscope``/``consume``, ``with
   dace.named``) to the corresponding canonical leaves. Runs first so tasklet
   bodies are never rewritten by a later pass.
2. :class:`DetectAccumulations` — annotate self-referential writes (``b = b + x``,
   ``b = x + b``) so conflict resolution has one marker to key off. Must
   precede ANF, which hoists the self-reference out of reach.
3. :class:`DesugarStatements` — multi-target/chained assignments, ``AugAssign``,
   ``AnnAssign``, loop ``else`` clauses, docstring removal.
4. :class:`NormalizeLoops` — ``range`` calls to 3-argument form; complex
   ``while`` tests to ``while True`` + conditional ``break`` (correct under
   ``break``/``continue`` because the test re-evaluates at the loop head).
5. :class:`ANFTransform` — A-normal form: every compound subexpression is
   hoisted into a fresh single-assignment temporary, so all remaining
   expressions are at most depth-1 ("flat").
6. :class:`MarkOpaque` — any statement still outside the CPA subset becomes an
   explicit :class:`~dace.frontend.python.nextgen.canonical.cpa.OpaqueStmt`
   with precomputed input/output sets. This pass makes the stage total.
7. :class:`BatchOpaque` — coalesce maximal runs of adjacent opaque markers into
   one callback, chaining their input/output sets.
"""

import ast
import builtins
import copy
import operator

from dace.frontend.python import astutils, iterators
from dace.frontend.python.nextgen import provenance
from dace.frontend.python.nextgen.canonical import cpa
from dace.frontend.python.nextgen.canonical.cpa import (
    CANONICAL_LEAVES,
    ExplicitConsume,
    ExplicitTasklet,
    NamedRegionStmt,
    OpaqueStmt,
)
from dace.frontend.python.nextgen.canonical.exits import extract_exits
from dace.frontend.python.nextgen.canonical.name_flow import name_flow

_TERMINAL_STMTS = (ast.Break, ast.Continue, ast.Pass)


def _located(node: ast.AST, template: ast.AST) -> ast.AST:
    """Copy source location from a template node."""
    return ast.copy_location(node, template)


def _name_load(name: str, template: ast.AST) -> ast.Name:
    return _located(ast.Name(id=name, ctx=ast.Load()), template)


def _parallel_range_map(call: ast.Call) -> ast.Subscript:
    """
    The ``dace.map[start:stop:step]`` a ``prange``/``parrange`` call is
    shorthand for, with ``range``'s own argument conventions.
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
    Whether a call target resolves to a plain Python function, which lowers to
    an interpreter callback rather than to dataflow.

    Used to keep sequence-unpacking assignments off callback results: NumPy
    ufuncs, ``@dace.program`` callees, and registered replacements all produce
    data and unpack by index, but a Python callable produces an opaque object
    that must stay a single multi-output callback.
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
    return isinstance(resolved, (types.FunctionType, types.LambdaType))


class _BodyTransformer:
    """
    Base class for passes that rewrite statement lists. Subclasses override
    :meth:`transform_statement` and return one or more replacement statements.
    """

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
        for field in ("body", "orelse"):
            child_body = getattr(statement, field, None)
            if child_body:
                setattr(statement, field, self._transform_body(child_body))
        return statement

    def transform_statement(self, statement: ast.stmt) -> ast.stmt | list[ast.stmt] | None:
        if isinstance(statement, CANONICAL_LEAVES):
            return statement
        return self._recurse(statement)


class RecognizeExplicitDataflow(_BodyTransformer):
    """
    Recognize explicit-dataflow syntax before any other normalization, so
    tasklet bodies are preserved verbatim:

    - ``with dace.tasklet:`` and ``with dace.tasklet(language=...):`` blocks
      become :class:`ExplicitTasklet` markers.
    - ``@dace.tasklet``-decorated functions become :class:`ExplicitTasklet`.
    - ``@dace.map``-decorated functions become ``for ... in dace.map[...]``
      loops whose body is a single :class:`ExplicitTasklet` (map + tasklet,
      matching the stable frontend's explicit-dataflow semantics).
    - ``@dace.mapscope``-decorated functions become ``for ... in dace.map[...]``
      loops whose body is the function body itself, recursively canonicalized
      by this same pass (map + arbitrary nested dataflow, rather than a single
      tasklet).
    - ``@dace.consume(stream, num_pes[, condition, chunksize])`` and
      ``@dace.consumescope(...)``-decorated functions become
      :class:`ExplicitConsume` markers (tasklet body for ``consume``,
      recursively canonicalized statement body for ``consumescope``),
      following the classic contract: the function takes exactly (element,
      PE index) parameters and the decorator at least (stream, num_pes).
      Malformed forms are left for MarkOpaque.
    - ``with dace.named("label"):`` becomes a :class:`NamedRegionStmt`. It is
      recognized here only because that is where ``with`` statements are read;
      its body is ordinary program code and is canonicalized recursively.

    Explicit-dataflow support matrix (frontend/tree level): with-tasklets,
    decorated tasklets/maps/mapscopes/consumes/consumescopes, dynamic-volume
    memlets (``S(-1)``), write-conflict lambdas, dynamic map ranges, and
    indirect (data-dependent) tasklet input/output memlets all lower to
    schedule-tree nodes; WCR-with-indirection, intrinsic-code-with-
    indirection, and nested indirection fall back to interpreter callbacks.
    Consume scopes lower all the way to executable SDFGs (state boundaries
    *between* consume-scope children are the one unimplemented corner).
    """

    name = "recognize-explicit-dataflow"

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
                # The body is ordinary program code, so it is recursed into
                # like any other compound statement.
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
        Extract per-dimension range slices and parameter names shared by
        ``@dace.map``/``@dace.mapscope``-decorated functions. Ranges come
        either from decorator arguments (``@dace.map(_[0:N, 0:M])``) or
        per-argument annotations (``def f(i: _[0:N], j: _[0:M])``). Returns
        ``None`` if the function is malformed (mismatched dimension count),
        leaving it for MarkOpaque.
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
        """Build the ``for <params> in dace.map[<ranges>]:`` loop shape shared
        by ``@dace.map`` and ``@dace.mapscope`` desugaring."""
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
        return _located(ast.For(target=loop_target, iter=iterator, body=body, orelse=[]), function)

    def _desugar_map_function(self, function: ast.FunctionDef, decorator: ast.expr) -> ast.stmt:
        """Turn ``@dace.map``-decorated functions into dace.map for-loops with a tasklet body."""
        extraction = self._extract_map_ranges(function, decorator)
        if extraction is None:
            # Malformed explicit map: leave for MarkOpaque
            return function
        parameter_names, dimension_slices = extraction
        tasklet = ExplicitTasklet(label=function.name, statements=function.body, location=function)
        return self._build_map_for_loop(function, parameter_names, dimension_slices, [tasklet])

    def _desugar_mapscope_function(self, function: ast.FunctionDef, decorator: ast.expr) -> ast.stmt:
        """
        Turn ``@dace.mapscope``-decorated functions into dace.map for-loops
        whose body is the function's own statements (rather than a single
        tasklet), recursively canonicalized by this same pass so nested
        ``@dace.map``/``@dace.tasklet``/``@dace.mapscope`` functions inside
        the body desugar too.
        """
        extraction = self._extract_map_ranges(function, decorator)
        if extraction is None:
            # Malformed explicit mapscope: leave for MarkOpaque
            return function
        parameter_names, dimension_slices = extraction
        body = self._transform_body(function.body)
        return self._build_map_for_loop(function, parameter_names, dimension_slices, body)

    def _desugar_consume_function(self, function: ast.FunctionDef, decorator: ast.expr, scope_body: bool) -> ast.stmt:
        """
        Turn ``@dace.consume``/``@dace.consumescope``-decorated functions into
        :class:`ExplicitConsume` markers. Follows the classic contract
        (``newast._parse_consume_inputs``): the decorator carries at least
        (stream, num_pes) with optional (condition, chunksize) arguments, and
        the function takes exactly (element, PE index). Malformed forms are
        left in place for MarkOpaque.
        """
        if not isinstance(decorator, ast.Call) or len(decorator.args) < 2 or len(function.args.args) != 2:
            return function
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


def _refers_to(node: ast.expr, qualified_name: str, global_vars: dict) -> bool:
    """
    Check whether an expression actually resolves to a dace built-in (e.g.
    ``dace.tasklet``), rather than merely sharing its name with one. Bare
    names (``from dace import tasklet``) must resolve to the built-in through
    the program globals; attribute accesses must go through the dace module.

    Some explicit-dataflow decorator spellings (``dace.mapscope``,
    ``dace.consumescope``) are not real attributes of the ``dace`` module —
    the classic frontend (``newast.py``) recognizes them purely syntactically
    by their dotted name, not by attribute lookup. When ``qualified_name``
    names no such attribute, recognition falls back to checking that the
    attribute access's root resolves to the ``dace`` module itself; bare
    names cannot be verified this way (there is no built-in object to import)
    and are rejected.
    """
    import dace  # Deferred to avoid an import cycle during package initialization

    attribute_name = qualified_name.split(".", 1)[1]
    builtin = getattr(dace, attribute_name, None)
    if isinstance(node, ast.Name):
        if builtin is None:
            return False
        return global_vars.get(node.id) is builtin
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.attr == attribute_name:
        root = global_vars.get(node.value.id)
        if root is None:
            # Preprocessing rewrites aliased module imports to the real module
            # name, which may be absent from the caller's globals.
            return node.value.id == "dace"
        if builtin is None:
            return root is dace
        return getattr(root, attribute_name, None) is builtin
    return False


def _named_region_label(context_expr: ast.expr, statement: ast.stmt, global_vars: dict) -> str:
    """
    The label of a ``with dace.named(...)`` region, resolved the way the
    classic frontend resolves it (``newast.py::visit_With``): evaluate the
    context expression and read its ``name``, falling back to a label built
    from the line number.

    Both spellings reach the fallback: bare ``with dace.named:`` evaluates to
    the class, which has no ``name``, and ``dace.named()`` leaves it None.
    """
    try:
        evaluated = astutils.evalnode(context_expr, global_vars)
        label = getattr(evaluated, "name", None)
        if isinstance(label, str):
            return label
    except Exception:
        pass  # An unevaluable label expression is not a reason to reject the region
    return f"Named Region {getattr(statement, 'lineno', 0)}"


def _tasklet_arguments(node: ast.expr) -> dict:
    """Extract :class:`ExplicitTasklet` keyword arguments (language,
    side-effect flag, global/init/exit code) from a ``dace.tasklet(...)``
    call, if present."""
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
    Replace calls to a locally bound lambda with its body.

    ``f = lambda a, b: a + b`` followed by ``f(B, C)`` is beta-reduced to
    ``B + C``, and the binding itself dropped. A lambda is not canonical, so
    without this both the binding and every call through it become interpreter
    callbacks -- which is merely slow at statement level, but outright
    unsupported inside a dataflow scope, where ``A[i] = f(B[i], C[i])`` has
    nowhere to put a callback.

    Deliberately conservative. Only a name assigned a lambda EXACTLY ONCE in
    the function is inlined (a conditional rebinding has no single body to
    substitute), only plain positional parameters are handled (no defaults,
    ``*args`` or keywords), and the binding is removed only once nothing refers
    to the name any more -- a lambda passed on as a value still needs it.
    """

    name = "inline-lambdas"

    def apply(self, tree: ast.FunctionDef, context) -> ast.FunctionDef:
        self.context = context
        tree.body = self._transform_body(tree.body)
        definitions = self._collect(tree)
        if not definitions:
            return tree
        _LambdaSubstituter(definitions).visit(tree)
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
        """Names bound exactly once, to an inlinable lambda."""
        assignment_counts: dict[str, int] = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.NamedExpr)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    for name in ast.walk(target):
                        if isinstance(name, ast.Name):
                            assignment_counts[name.id] = assignment_counts.get(name.id, 0) + 1
            elif isinstance(node, (ast.For, ast.comprehension)):
                for name in ast.walk(node.target):
                    if isinstance(name, ast.Name):
                        assignment_counts[name.id] = assignment_counts.get(name.id, 0) + 1

        definitions: dict[str, ast.Lambda] = {}
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Lambda)
            ):
                continue
            name = node.targets[0].id
            if assignment_counts.get(name) == 1 and _is_inlinable_lambda(node.value):
                definitions[name] = node.value
        return definitions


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
    """Remove ``name = lambda ...`` statements whose name nothing reads now."""
    still_read = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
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


class _LambdaSubstituter(ast.NodeTransformer):
    """Beta-reduce calls to the collected lambdas, innermost first."""

    def __init__(self, definitions: dict[str, ast.Lambda]) -> None:
        self.definitions = definitions

    def visit_Call(self, node: ast.Call) -> ast.expr:
        self.generic_visit(node)
        if not isinstance(node.func, ast.Name) or node.func.id not in self.definitions:
            return node
        if node.keywords or any(isinstance(argument, ast.Starred) for argument in node.args):
            return node
        definition = self.definitions[node.func.id]
        parameters = [argument.arg for argument in definition.args.args]
        if len(parameters) != len(node.args):
            return node
        bindings = dict(zip(parameters, node.args))
        substituted = _substitute_parameters(astutils.copy_tree(definition.body), bindings)
        return ast.copy_location(substituted, node)


def _substitute_parameters(body: ast.expr, bindings: dict[str, ast.expr]) -> ast.expr:
    """Replace a lambda's parameter reads with the call's argument expressions."""

    class _Substituter(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.expr:
            if isinstance(node.ctx, ast.Load) and node.id in bindings:
                return ast.copy_location(astutils.copy_tree(bindings[node.id]), node)
            return node

    return ast.fix_missing_locations(_Substituter().visit(body))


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
            if not is_last and any(isinstance(child, (ast.Call, ast.NamedExpr)) for child in ast.walk(right)):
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
        setup, subject = self._name_subject(statement.subject)
        cases = [(self._match(case.pattern, subject), case) for case in statement.cases]
        if any(match is None for match, _ in cases):
            return statement

        result: list[ast.stmt] = []
        for (tests, captures), case in reversed(cases):
            if case.guard is not None:
                tests = [*tests, astutils.ASTFindReplace(captures).visit(astutils.copy_tree(case.guard))]
            body = [_assign(name, astutils.copy_tree(value), case.pattern) for name, value in captures.items()]
            body += case.body
            if tests:
                test = tests[0] if len(tests) == 1 else ast.BoolOp(ast.And(), tests)
                result = [_located(ast.If(test, body, result), case.pattern)]
            else:
                result = body
        return self._transform_body([ast.fix_missing_locations(each) for each in (*setup, *result)])

    def _name_subject(self, subject: ast.expr) -> tuple[list[ast.stmt], ast.expr]:
        """Assigns the subject to a name if evaluating it repeatedly matters."""
        if isinstance(subject, (ast.Name, ast.Constant)):
            return [], subject
        if isinstance(subject, (ast.Tuple, ast.List)):
            elements = [self._name_subject(element) for element in subject.elts]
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
        rename = astutils.ASTFindReplace({name: self.context.fresh_name(f"__{name}_") for name in names})
        target, value, *tests = (
            rename.visit(node) for node in (generator.target, statement.iter.elt, *reversed(generator.ifs))
        )
        body = [_located(ast.Assign(targets=[statement.target], value=value), statement), *statement.body]
        for test in tests:
            body = [_located(ast.If(test=test, body=body, orelse=[]), statement)]
        return _located(ast.For(target=target, iter=generator.iter, body=body, orelse=statement.orelse), statement)


class DesugarStatements(_BodyTransformer):
    """
    Desugar statement forms that have direct canonical equivalents:

    - ``a = b = expr`` becomes ``a = expr; b = a``.
    - ``a, b = c, d`` becomes ``t0 = c; t1 = d; a = t0; b = t1`` (right-hand
      side evaluated fully before any target is assigned, per Python).
    - ``x += expr`` becomes ``x = x + expr``.
    - ``x: T = expr`` becomes ``x = expr``, carrying the declared type on the
      ``Assign`` node (``annotation`` attribute) as a descriptor hint for the
      lowering stage. Bare declarations (``x: T`` without a value) stay as
      canonical ``AnnAssign`` nodes so the hint (e.g. a Reference type) is
      applied when the name is first assigned.
    - ``for``/``while`` ``else`` clauses become explicit did-break flags.
    - Docstrings and ``...`` statements are removed, and ``return None`` becomes ``return``.
    - ``del a, b`` becomes ``del a; del b``.
    """

    name = "desugar-statements"

    def transform_statement(self, statement: ast.stmt) -> ast.stmt | list[ast.stmt] | None:
        if isinstance(statement, CANONICAL_LEAVES):
            return statement
        if _is_docstring(statement) or _is_ellipsis(statement):
            return None
        if isinstance(statement, ast.Assign) and len(statement.targets) > 1:
            first, *rest = statement.targets
            statements: list[ast.stmt] = [
                _located(ast.Assign(targets=[first], value=statement.value), statement),
            ]
            source = astutils.as_load(first)
            statements.extend(
                _located(ast.Assign(targets=[target], value=astutils.copy_tree(source)), statement) for target in rest
            )
            return self._transform_body(statements)
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            unpacked = self._desugar_tuple_swap(statement)
            if unpacked is None:
                unpacked = self._desugar_sequence_unpack(statement)
            if unpacked is not None:
                return self._transform_body(unpacked)
        if isinstance(statement, ast.AugAssign):
            read_target = astutils.as_load(statement.target)
            value = _located(ast.BinOp(left=read_target, op=statement.op, right=statement.value), statement)
            assign = _located(ast.Assign(targets=[statement.target], value=value), statement)
            # An accumulation inside a dataflow scope needs conflict resolution
            # on its write (classic: the ``op`` argument threaded through
            # newast.py::_visit_assign). Once desugared, the read-modify-write
            # form is indistinguishable from an ordinary assignment, so carry
            # the operator forward for the lowering stage.
            assign.augmented_op = statement.op
            return assign
        if isinstance(statement, ast.AnnAssign):
            if statement.value is None:
                # Bare declaration: canonical as-is (a descriptor hint for the
                # first assignment to the name, e.g. Reference declarations).
                return statement if isinstance(statement.target, ast.Name) else None
            assign = _located(ast.Assign(targets=[statement.target], value=statement.value), statement)
            # Keep the declared type as a descriptor hint for the lowering
            # stage (classic frontend semantics: annotations type the target,
            # including results inference cannot see, e.g. callback returns).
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

    def _desugar_tuple_swap(self, statement: ast.Assign) -> list[ast.stmt] | None:
        """
        Unpack a tuple-to-tuple assignment (``a, b = c, d``) into temporaries
        followed by individual assignments, or None if the statement is not of
        that shape.

        A single starred target (``b, *c, d = w, x, y, z``) is handled too: the
        element count is known from the syntax alone, so the star's share is
        just the elements the fixed targets leave over, and ``c`` binds to a
        list of them. Starred *values* (``a, b = *xs, y``) are left untouched --
        their count depends on a runtime object's length.

        Nested sequence elements (``b, (c, d) = x, (y, z)``) are handled by
        re-processing the generated assignments: the nested pair becomes
        ``(c, d) = __unpackN``, which this pass then desugars again through
        :meth:`_desugar_sequence_unpack`.
        """
        target = statement.targets[0]
        value = statement.value
        if not isinstance(target, (ast.Tuple, ast.List)) or not isinstance(value, (ast.Tuple, ast.List)):
            return None
        if any(isinstance(element, ast.Starred) for element in value.elts):
            return None
        starred = [index for index, element in enumerate(target.elts) if isinstance(element, ast.Starred)]
        if len(starred) > 1:
            # Python itself rejects this ("two starred expressions in assignment").
            return None
        if not starred and len(target.elts) != len(value.elts):
            return None
        if starred and len(value.elts) < len(target.elts) - 1:
            # Too few values to fill the fixed targets; let the mismatch surface
            # downstream rather than inventing bindings here.
            return None

        statements: list[ast.stmt] = []
        temporaries: list[str] = []
        for element in value.elts:
            temp = self.context.fresh_name("__unpack")
            temporaries.append(temp)
            statements.append(_assign(temp, element, statement))

        # (target expression, temporaries it binds, whether it binds a list)
        bindings: list[tuple[ast.expr, list[str], bool]] = []
        if starred:
            position = starred[0]
            # The star absorbs whatever the fixed targets on either side leave.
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

    def _desugar_sequence_unpack(self, statement: ast.Assign) -> list[ast.stmt] | None:
        """
        Unpack a multi-target assignment from a single value (``b, c = a``)
        into indexed reads along the leading axis, or None if the statement is
        not of that shape.

        This is NumPy iteration semantics, not tuple destructuring: ``b, c = a``
        for ``a: float64[2, 3, 4]`` binds ``b = a[0]`` and ``c = a[1]``. The
        target count is *not* checked here — canonicalization has no shape
        information — so a mismatch surfaces downstream as an out-of-range
        subscript, matching the classic frontend's rejection of ``b, c, d = a``
        when ``a`` has two leading elements.

        Starred targets are left untouched; nested sequence targets recurse
        through the caller's re-processing of the generated statements.

        A call to a plain Python function is left alone: it lowers to an
        interpreter callback, and a callback returning a tuple is emitted as a
        single multi-output call. Rewriting it into per-index reads would
        instead index an opaque Python object, turning one callback into
        several.
        """
        target = statement.targets[0]
        value = statement.value
        if not isinstance(target, (ast.Tuple, ast.List)) or isinstance(value, (ast.Tuple, ast.List)):
            return None
        if any(isinstance(element, ast.Starred) for element in target.elts):
            return None
        if isinstance(value, ast.Call) and _is_python_callback_callee(value.func, self.context.global_vars):
            return None

        statements: list[ast.stmt] = []
        source = value
        if not isinstance(value, ast.Name):
            # Evaluate the sequence once, then index it per target.
            temp = self.context.fresh_name("__unpack")
            statements.append(_assign(temp, value, statement))
            statements[0].unpacked_length = len(target.elts)  # Checked by callbacks
            source = _name_load(temp, statement)
        for index, element in enumerate(target.elts):
            item = _located(
                ast.Subscript(
                    value=_located(astutils.copy_tree(source), statement),
                    slice=_located(ast.Constant(value=index), statement),
                    ctx=ast.Load(),
                ),
                statement,
            )
            statements.append(_located(ast.Assign(targets=[element], value=item), statement))
        return statements

    def _desugar_loop_else(self, loop: ast.For | ast.While) -> list[ast.stmt]:
        """Rewrite a loop-else clause using an explicit did-break flag."""
        flag = self.context.fresh_name("__did_break")
        self._flag_breaks(loop.body, flag, loop)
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

    def _flag_breaks(self, body: list[ast.stmt], flag: str, template: ast.AST) -> None:
        """Prefix every break belonging to this loop with a flag assignment."""
        for i, statement in enumerate(list(body)):
            if isinstance(statement, ast.Break):
                index = body.index(statement)
                body.insert(index, _assign(flag, _located(ast.Constant(value=True), template), template))
            elif isinstance(statement, (ast.For, ast.While)):
                self._flag_breaks(statement.orelse, flag, template)  # Breaks in its body belong to the nested loop
            elif isinstance(statement, ast.If):
                self._flag_breaks(statement.body, flag, template)
                self._flag_breaks(statement.orelse, flag, template)
            elif isinstance(statement, (ast.With, ast.Try)):
                for field in ("body", "orelse", "finalbody"):
                    child = getattr(statement, field, None)
                    if child:
                        self._flag_breaks(child, flag, template)


class DetectAccumulations(_BodyTransformer):
    """
    Recognize self-referential writes — reductions spelled without an augmented
    operator — and annotate them, so the write paths that cannot read the
    emitted dataflow have one marker to key off.

    **The conflict decision does NOT live here.** Whether a write collides is a
    property of the dataflow under a parallel scope, which
    ``transformation/passes/write_conflict_resolution.py`` reads directly off
    the graph; this pass only records what the SYNTAX said, for the one write
    path where the graph cannot answer: an accumulation into a data-dependent
    target (``hist[bin] += 1``), whose written element is chosen at runtime.
    The advanced-indexing write paths read the same marker to rebuild the
    update they must perform in place.

    This must run **before** :class:`ANFTransform`, which hoists compound
    operands into temporaries and can move the self-reference out of the
    statement entirely; after ANF the signal is simply gone. It must equally run
    before :class:`DesugarStatements`, whose ``AugAssign`` desugaring produces
    exactly the shape this pass looks for and would otherwise be re-detected.

    The pass **never rewrites**; it only attaches markers, so a statement that
    does not race is bit-identical to what it would have been:

    - ``augmented_op`` — the accumulating operator, matching the marker
      :class:`DesugarStatements` attaches to a desugared ``AugAssign``.
    - ``accumulator_side`` — ``'left'`` for ``b = b OP x`` (any operator) and
      ``'right'`` for ``b = x OP b`` (commutative operators only, including the
      chained ``b = x + y + b``, which parses as ``(x + y) + b`` so the grouping
      of ``x + y`` survives the swap intact). Lowering reads the *other* operand
      as the accumulated value.
    """

    name = "detect-accumulations"

    def transform_statement(self, statement: ast.stmt) -> ast.stmt | list[ast.stmt] | None:
        if isinstance(statement, CANONICAL_LEAVES):
            return statement
        if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
            return self._recurse(statement)

        value = statement.value
        key = _reference_key(statement.targets[0])
        if key is None:
            return statement
        # A plain self-copy (``b = b``) writes back what it read: no conflict.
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


def _reference_key(expression: ast.AST) -> str | None:
    """
    A comparable identity for the storage an expression names, or None if it
    names none. Load/store context is normalized away so that a store target
    and a read of it compare equal; ``ast.dump`` already excludes source
    locations.
    """
    if not isinstance(expression, (ast.Name, ast.Subscript, ast.Attribute)):
        return None
    return ast.dump(astutils.as_load(expression))


def _reads_reference(expression: ast.AST, key: str) -> bool:
    """Whether any subexpression reads the storage identified by ``key``."""
    return any(_reference_key(node) == key for node in ast.walk(expression))


_STRING_COMPARISONS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda left, right: left in right,
    ast.NotIn: lambda left, right: left not in right,
}


class FoldStringComparisons(_BodyTransformer):
    """
    Decide a comparison between string literals (``"foo" < "bar"``) here.

    A string lowers to a C character array, and C++ compares those by ADDRESS
    rather than lexicographically -- so the tasklet ``__out = ("foo" < "bar")``
    answered a question nobody asked, and the program returned 1 where Python
    returns False. Nothing about the comparison needs to run: both operands are
    known, so Python settles it and the result becomes a literal.
    """

    name = "fold-string-comparisons"

    def apply(self, tree: ast.FunctionDef, context) -> ast.FunctionDef:
        self.context = context
        _StringComparisonFolder().visit(tree)
        return tree


class _StringComparisonFolder(ast.NodeTransformer):
    def visit_Compare(self, node: ast.Compare) -> ast.expr:
        self.generic_visit(node)
        operands = [node.left] + list(node.comparators)
        if not all(isinstance(operand, ast.Constant) for operand in operands):
            return node
        # Only comparisons INVOLVING a string are folded. Numeric ones generate
        # correct code already, and leaving them alone keeps this pass from
        # quietly changing how anything else is lowered.
        if not any(isinstance(operand.value, (str, bytes)) for operand in operands):
            return node
        result = _compare_constants(operands, node.ops)
        if result is None:
            return node
        return _located(ast.Constant(value=result), node)


def _compare_constants(operands: list[ast.Constant], ops: list[ast.cmpop]) -> bool | None:
    """Python's answer for a chained comparison of literals, or None if it has no opinion."""
    left = operands[0].value
    for op, comparator in zip(ops, operands[1:]):
        compare = _STRING_COMPARISONS.get(type(op))
        if compare is None:
            return None
        right = comparator.value
        try:
            if not compare(left, right):
                return False
        except TypeError:
            # Python itself rejects the comparison ("a" < 1); let the mismatch
            # surface where it normally would rather than inventing an answer.
            return None
        left = right
    return True


class FoldSliceCalls(_BodyTransformer):
    """
    Rewrite ``A[slice(2, 10, 2)]`` into ``A[2:10:2]``.

    A ``slice`` object is spelled two ways in Python, and only the syntactic
    one is an :class:`ast.Slice`. The call form reaches indexing analysis as an
    ordinary call, which classifies the axis as an INTEGER index and so drops
    it from the result shape -- an elementwise write then emitted a single
    scalar tasklet over what is really a four-element strided range, and the
    generated code assigned to a pointer.

    Folding here, before ANF, also keeps the call from being hoisted into a
    temporary, which would put it beyond the reach of any later fix.

    Only a call to the *builtin* ``slice`` is folded; a program that binds the
    name to something else keeps its own meaning.
    """

    name = "fold-slice-calls"

    def apply(self, tree: ast.FunctionDef, context) -> ast.FunctionDef:
        self.context = context
        if context.global_vars.get("slice", builtins.slice) is not builtins.slice:
            return tree
        if any(
            isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id == "slice"
            for node in ast.walk(tree)
        ):
            return tree
        _SliceCallFolder().visit(tree)
        return tree


class _SliceCallFolder(ast.NodeTransformer):
    """Replace ``slice(...)`` calls in subscript index position with ``ast.Slice``."""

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
    """``slice(a, b, c)`` as an :class:`ast.Slice`, or the element unchanged."""
    if not (isinstance(element, ast.Call) and isinstance(element.func, ast.Name) and element.func.id == "slice"):
        return element
    if element.keywords or not 1 <= len(element.args) <= 3:
        return element

    def bound(argument: ast.expr | None) -> ast.expr | None:
        # ``slice(None, 5)`` states an open bound the same way ``[:5]`` does.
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
    Normalize loop headers:

    - ``range(stop)`` / ``range(start, stop)`` become ``range(start, stop, step)``.
    - ``prange(...)`` / ``parrange(...)`` become the ``dace.map[...]`` they are
      shorthand for (a 1-D parallel map — the same reading as the classic
      frontend's ``newast.py``).
    - ``while`` loops with non-atomic tests become ``while True`` loops whose
      body starts with ``if not <test>: break``. The rewritten test re-evaluates
      at the loop head, so ``break`` and ``continue`` behave correctly, and the
      subsequent ANF pass may freely hoist temporaries for the test inside the
      loop body.
    """

    name = "normalize-loops"

    #: Parallel-range aliases, which are ``dace.map`` over one dimension.
    #:
    #: Unlike ``range`` and ``dace.map``, these are matched by name because
    #: there is no object to resolve: DaCe exports no ``prange``/``parrange``,
    #: the spelling being borrowed from other parallel-Python dialects, so a
    #: program using one names something that does not exist. The classic
    #: frontend reads them the same way.
    PARALLEL_RANGES = ("prange", "parrange")

    def transform_statement(self, statement: ast.stmt) -> ast.stmt | list[ast.stmt] | None:
        if isinstance(statement, CANONICAL_LEAVES):
            return statement
        if (
            isinstance(statement, ast.For)
            and isinstance(statement.iter, ast.Call)
            and isinstance(statement.iter.func, ast.Name)
            and statement.iter.func.id in self.PARALLEL_RANGES
            and not statement.iter.keywords
            and 1 <= len(statement.iter.args) <= 3
        ):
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
                assignments.append(_located(_assign(name, value, loop), loop))
                loop.iter.args[i] = _name_load(name, loop)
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
    Assigns the variables of loops to a name if their value matters after the loop, or if the loop changes them, because
    the variable determines the next iteration in generated code: ``for i in range(N): f(i)`` becomes
    ``for j in range(N): i = j; f(j)``.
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
    """The names that statements assign, except for the variables of loops, for which generated code uses new symbols."""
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
        names = [node for node in ast.walk(tree) if isinstance(node, ast.Name)]
        assigned = [node.id for node in names if not isinstance(node.ctx, ast.Load)]
        assigned += [node.arg for node in ast.walk(tree) if isinstance(node, ast.arg)]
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


#: The expression fields :class:`ANFTransform` rewrites in place, per statement
#: type. Used to restore a statement whose flattening is abandoned partway (see
#: :func:`_expression_snapshot`). Statement bodies are deliberately absent: the
#: hazard is always raised before ``_recurse`` runs, so nested statements are
#: still untouched at that point.
_ANF_REWRITTEN_FIELDS = {
    ast.Assign: ("value", "targets"),
    ast.Expr: ("value",),
    ast.If: ("test",),
    ast.For: ("iter",),
    ast.Return: ("value",),
}


def _expression_snapshot(statement: ast.stmt) -> list[tuple[str, ast.AST]]:
    """Copy the expression fields ANF is about to rewrite in place."""
    return [
        (field, astutils.copy_tree(getattr(statement, field)))
        for field in _ANF_REWRITTEN_FIELDS.get(type(statement), ())
        if getattr(statement, field, None) is not None
    ]


def _restore_expressions(statement: ast.stmt, snapshot: list[tuple[str, ast.AST]]) -> None:
    """Undo the in-place rewrites recorded by :func:`_expression_snapshot`."""
    for field, original in snapshot:
        setattr(statement, field, original)


class ANFTransform(_BodyTransformer):
    """
    Convert expressions to A-normal form: compound subexpressions are hoisted
    into fresh single-assignment temporaries so all remaining expressions match
    the canonical "flat" grammar.

    Expressions that Python only evaluates under a condition (the branches of
    ``a if test else b``, and ``b`` in ``a and b``) become assignments in the
    branches of an ``if`` statement. Statements that do not have a canonical
    form are left intact for :class:`MarkOpaque`.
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
                statement.value = self._flatten(statement.value, hoisted, level="flat")
                statement.targets[0] = self._flatten_target(statement.targets[0], hoisted)
            elif isinstance(statement, ast.Expr) and isinstance(statement.value, (ast.Call, ast.BinOp)):
                statement.value = self._flatten(statement.value, hoisted, level="flat")
            elif isinstance(statement, ast.If):
                statement.test = self._flatten_test(statement.test, hoisted)
                self._recurse(statement)
            elif isinstance(statement, ast.While):
                # Tests are atomic after NormalizeLoops; nothing to hoist.
                self._recurse(statement)
            elif isinstance(statement, ast.For):
                if iterators.iteration_object(statement.iter, self.context.global_vars) is None:
                    statement.iter = self._flatten_iterable(statement.iter, hoisted)
                else:
                    # Map bounds, wherever they sit in the header: an operator
                    # written on the map (``dace.map[0:N] @ schedule``) leaves
                    # the subscript nested inside the iterator expression.
                    for subscript in ast.walk(statement.iter):
                        if isinstance(subscript, ast.Subscript):
                            subscript.slice = self._flatten_index(subscript.slice, hoisted)
                self._recurse(statement)
            elif isinstance(statement, ast.Return) and statement.value is not None:
                if isinstance(statement.value, ast.Tuple):
                    statement.value.elts = [self._flatten(e, hoisted, level="atom") for e in statement.value.elts]
                else:
                    statement.value = self._flatten(statement.value, hoisted, level="atom")
            else:
                self._recurse(statement)
        except _ShortCircuitHazard:
            # Flattening rewrites subexpressions IN PLACE while accumulating
            # ``hoisted``. Abandoning it here drops those assignments, so the
            # rewrites that reference them must be undone as well -- otherwise
            # the statement MarkOpaque wraps reads a temporary that nothing
            # ever assigns (``x = f(a) + (b if c else d)`` left a callback
            # body over an undefined ``__anf0``).
            _restore_expressions(statement, snapshot)
            return statement  # Left non-canonical on purpose; MarkOpaque handles it
        return hoisted + [statement] if hoisted else statement

    def _hoist(self, expr: ast.expr, hoisted: list[ast.stmt]) -> ast.Name:
        """
        Assign an expression to a fresh temporary and return its name node.

        The expression the temporary stands for is recorded on both the
        assignment's target and the name substituted for it, so a diagnostic
        raised about the temporary can name what the user wrote instead — see
        :mod:`dace.frontend.python.nextgen.provenance`.
        """
        temp = self.context.fresh_name("__anf")
        assignment = _assign(temp, expr, expr)
        hoisted.append(assignment)
        name_node = _name_load(temp, expr)
        provenance.record_expression_source(expr, name_node, assignment.targets[0])
        return name_node

    def _flatten(self, expr: ast.expr, hoisted: list[ast.stmt], level: str) -> ast.expr:
        """
        Flatten an expression to the requested canonical level (``'atom'``,
        ``'operand'``, ``'atomexpr'``, or ``'flat'``), hoisting temporaries as
        needed. Operands (operator arguments) may be data subscripts; plain
        atoms may not.
        """
        if isinstance(expr, ast.IfExp):
            return self._hoist_conditional(expr.test, expr.body, expr.orelse, hoisted)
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
            expr.left = self._flatten(expr.left, hoisted, level="operand")
            expr.right = self._flatten(expr.right, hoisted, level="operand")
            return expr if level not in ("atom", "operand") else self._hoist(expr, hoisted)
        if isinstance(expr, ast.Compare):
            expr.left = self._flatten(expr.left, hoisted, level="operand")
            expr.comparators = [self._flatten(c, hoisted, level="operand") for c in expr.comparators]
            return expr if level not in ("atom", "operand") else self._hoist(expr, hoisted)
        if isinstance(expr, ast.Subscript) and isinstance(expr.ctx, ast.Load):
            if not cpa.is_dataref(expr.value):
                # Atom-level flattening also reduces nested structure-member
                # chains (``outer.inner.data``) to single-level datarefs.
                expr.value = self._flatten(expr.value, hoisted, level="atom")
            if not cpa.is_dataref(expr.value):
                raise _ShortCircuitHazard
            expr.slice = self._flatten_index(expr.slice, hoisted)
            return expr if level != "atom" else self._hoist(expr, hoisted)
        if isinstance(expr, ast.Call):
            reduction = self._hoist_reduction(expr, hoisted)
            if reduction is not None:
                return reduction
            if isinstance(expr.func, ast.Attribute) and not cpa.is_atom(expr.func):
                # A method call on a computed receiver
                # (``numpy.arange(10).reshape(10, 1)``): the receiver is
                # hoisted first, so it is evaluated before the arguments, as
                # Python does.
                expr.func = self._as_dataref(expr.func, hoisted)
            if not cpa.is_atom(expr.func):
                raise _ShortCircuitHazard
            if astutils.rname(expr.func).startswith("numpy."):  # Accepts any sequence
                expr.args = [self._hoist_comprehension(a, hoisted) for a in expr.args]
            expr.args = [self._flatten_call_argument(a, hoisted) for a in expr.args]
            for keyword in expr.keywords:
                if keyword.arg is None:
                    raise _ShortCircuitHazard
                keyword.value = self._flatten_call_argument(keyword.value, hoisted)
            return expr if level == "flat" else self._hoist(expr, hoisted)
        if isinstance(expr, (ast.List, ast.Tuple)) and isinstance(getattr(expr, "ctx", ast.Load()), ast.Load):
            # Sequence literals: flatten elements to atoms; the literal itself
            # is a compile-time value, so it may stay in assignment position
            # ('flat') and is hoisted to a named temporary elsewhere.
            expr.elts = [self._flatten(element, hoisted, level="atom") for element in expr.elts]
            return expr if level == "flat" else self._hoist(expr, hoisted)
        if isinstance(expr, ast.Dict):
            # Dict literals: same shape as list/tuple literals above. A ``None``
            # key marks a ``**expansion`` entry, which has no atom form.
            if any(key is None for key in expr.keys):
                raise _ShortCircuitHazard
            expr.keys = [self._flatten(key, hoisted, level="atom") for key in expr.keys]
            expr.values = [self._flatten(value, hoisted, level="atom") for value in expr.values]
            return expr if level == "flat" else self._hoist(expr, hoisted)
        if isinstance(expr, ast.Attribute) and not cpa.is_dataref(expr):
            # Nested structure-member chains (``outer.inner.leaf``) reduce to
            # single-level datarefs; chains not rooted at a Name stay atoms.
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
            expr.args = [self._flatten(argument, hoisted, level="atom") for argument in expr.args]
        else:
            expr.args = [self._flatten_iterable(argument, hoisted) for argument in expr.args]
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
        for each in (InlineGeneratorExpressions(), DesugarStatements(), NormalizeLoops()):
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
        Flatten a call argument (or keyword value) to an atom, with one
        normalization beyond the grammar: a ``UnaryOp`` over a non-constant
        operand is hoisted to a temporary.

        ``UnaryOp(op, atom)`` is a canonical atom, but replacements take data operands by container name, so
        ``numpy.exp(-alpha)`` becomes ``b = -alpha; numpy.exp(b)``. Constant operands are compile-time values and stay.
        """
        if isinstance(argument, ast.Lambda):
            return argument  # A canonical call argument on its own (see cpa.is_call_argument)
        flattened = self._flatten(argument, hoisted, level="atom")
        if isinstance(flattened, ast.UnaryOp) and not isinstance(flattened.operand, ast.Constant):
            return self._hoist(flattened, hoisted)
        return flattened

    def _flatten_target(self, target: ast.expr, hoisted: list[ast.stmt]) -> ast.expr:
        if isinstance(target, ast.Attribute) and not cpa.is_dataref(target):
            return self._as_dataref(target, hoisted)
        if isinstance(target, ast.Subscript):
            if not cpa.is_dataref(target.value):
                # A CHAINED target (``A[:, 1:5][:, 0:2] = ...``, ``L[i + 1][i]
                # = ...``): name the base, the same atom-level hoisting a
                # chained subscript already gets in value position.
                #
                # Such a temporary must ALIAS what it names -- ``__anf0 =
                # A[:, 1:5]`` binds a view (NumPy basic indexing, see
                # ``rules.assign._lower_view_binding``), and the write through
                # the outer subscript then reaches ``A``. Whether a given base
                # can alias depends on its type, which is not known here, so
                # the requirement is RECORDED on the hoisted statements and
                # enforced during lowering (``rules.assign``): a base that would
                # only lower to a copy (``A.T[0:2][0] = 5``, where the transpose
                # is computed) degrades to a callback rather than silently
                # discarding the write.
                already_hoisted = len(hoisted)
                target.value = self._flatten(target.value, hoisted, level="atom")
                for lifted in hoisted[already_hoisted:]:
                    lifted.aliasing_required = True
            target.slice = self._flatten_index(target.slice, hoisted)
        return target

    def _as_dataref(self, node: ast.expr, hoisted: list[ast.stmt]) -> ast.expr:
        """
        Reduce a chain of attribute accesses over a name (a nested structure
        member, e.g. ``outer.inner.leaf``) to the single-level dataref grammar
        (``Name`` or ``Attribute(Name)``), hoisting intermediate member
        accesses into fresh temporaries (``__anf0 = outer.inner``,
        ``__anf0.leaf``). This lets structures of structures lower through the
        same single-level member-access machinery as top-level members,
        without widening the dataref grammar itself.

        A chain rooted in a COMPUTED value (``(a @ b).T``,
        ``numpy.arange(10).reshape(...)``) has its base hoisted into a
        temporary, which is the ordinary ANF treatment of a compound
        subexpression: the attribute then reads a named container and lowers
        through the same path as ``A.T``. Chains rooted at an embedded
        constant are returned unchanged: they remain legal atoms and either
        resolve semantically or fall back during lowering.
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
        Flatten a subscript index, marking every temporary hoisted out of it.

        A quantity consumed in a RANGE is a symbol, not a scalar transient
        (``doc/extensions/symbolic.rst``, "Symbolic types vs. scalars"), and by
        the time lowering sees ``__anf0 = i + 1`` nothing says where the value
        is used. The mark carries that here, the same way an assignment
        target's hoisted base carries ``aliasing_required``.
        """
        already_hoisted = len(hoisted)
        result = self._flatten_index_parts(index, hoisted)
        for lifted in hoisted[already_hoisted:]:
            lifted.index_temporary = True
        return result

    def _flatten_index_parts(self, index: ast.expr, hoisted: list[ast.stmt]) -> ast.expr:
        if isinstance(index, ast.Tuple):
            index.elts = [self._flatten_index_parts(e, hoisted) for e in index.elts]
            return index
        if isinstance(index, ast.Slice):
            for field in ("lower", "upper", "step"):
                part = getattr(index, field)
                if part is not None:
                    setattr(index, field, self._flatten_index_expr(part, hoisted))
            return index
        return self._flatten_index_expr(index, hoisted)

    def _flatten_index_expr(self, node: ast.expr, hoisted: list[ast.stmt]) -> ast.expr:
        """
        Flatten a canonical index expression (see ``cpa.is_index_expr``): a
        ``BinOp`` of two operands is kept in place with its sides reduced to
        operand level; anything else goes through :meth:`_flatten_operand`.
        Unlike :meth:`_flatten`, the ``BinOp`` itself is never hoisted here —
        it is canonical directly in index position (e.g. ``A[i + 1]``).
        """
        if isinstance(node, ast.BinOp):
            node.left = self._flatten_operand(node.left, hoisted)
            node.right = self._flatten_operand(node.right, hoisted)
            return node
        return self._flatten_operand(node, hoisted)

    def _flatten_operand(self, node: ast.expr, hoisted: list[ast.stmt]) -> ast.expr:
        """
        Flatten an expression to canonical operand level (``cpa.is_operand``):
        atoms pass through unchanged; a unary op recurses into its operand; a
        data subscript (``A_col[j]``) is kept in place with its own index
        recursively flattened -- it is canonical directly in operand
        position, so it is never hoisted, unlike the general ``'operand'``
        level of :meth:`_flatten`. Anything else (calls, nested compound
        expressions, ...) is hoisted to a temporary via the existing
        atom-level machinery.
        """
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
                # Deeper than the one level of indirection an index admits
                # (``A[x[x[i]]]``): name the inner read, which is exactly the
                # hoisting the grammar's depth cutoff assumes happens here.
                return self._hoist(node, hoisted)
            return node
        return self._flatten(node, hoisted, level="atom")


class _ShortCircuitHazard(Exception):
    """Internal: expression cannot be hoisted without changing semantics."""

    pass


def _is_simple_arithmetic(expr: ast.expr) -> bool:
    """Whether an expression can be evaluated at any time, as it cannot fail and has no side effects."""
    allowed = (ast.Name, ast.Constant, ast.UnaryOp, ast.Compare, ast.BoolOp, ast.expr_context, ast.unaryop, ast.cmpop)
    allowed += (ast.boolop, ast.Add, ast.Sub, ast.Mult, ast.BinOp)
    return all(isinstance(node, allowed) for node in ast.walk(expr))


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
    fields = _ANF_REWRITTEN_FIELDS.get(type(statement), ())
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
    Final canonicalization pass: wrap every statement that is still outside
    the CPA subset in an :class:`OpaqueStmt` marker with computed input/output
    sets. After this pass, canonicalization is total by construction.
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
        # Callback provenance: statements opaque by *syntax* (never reached
        # lowering) carry the statement type in their category prefix.
        reason = f"[opaque-syntax:{type(statement).__name__}] {reason}"
        return [OpaqueStmt(statement, reason, flow.reads, flow.writes, originals=statements), *following]


class BatchOpaque(_BodyTransformer):
    """
    Coalesce maximal runs of adjacent :class:`OpaqueStmt` siblings into a
    single marker, so consecutive interpreter statements become one Python
    callback instead of many. Both statements already executed adjacently in
    the interpreter, so merging changes callback granularity, not semantics.

    The merged I/O sets chain dataflow through the run: a name produced by an
    earlier statement and consumed by a later one is not an input of the
    merged marker.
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
    """Merge two adjacent opaque markers into one, chaining their I/O sets."""
    inputs = set(first.inputs) | (set(second.inputs) - set(first.outputs))
    outputs = set(first.outputs) | set(second.outputs)
    reasons = list(dict.fromkeys([first.reason, second.reason]))  # Distinct, order-preserving
    return OpaqueStmt(first.original, "; ".join(reasons), inputs, outputs, originals=first.originals + second.originals)


def default_passes() -> list[_BodyTransformer]:
    """The default canonicalization pass order."""
    return [
        RecognizeExplicitDataflow(),
        DetectAccumulations(),
        InlineLambdas(),
        FoldSliceCalls(),
        DesugarMatch(),
        SplitComparisonChains(),
        FoldStringComparisons(),
        InlineGeneratorExpressions(),
        DesugarStatements(),
        InlineRanges(),
        KeepLoopVariables(),
        NormalizeLoops(),
        ANFTransform(),
        MarkOpaque(),
        BatchOpaque(),
    ]
