# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Lowering rules for canonical control flow: ``if``, ``while`` and ``for`` statements, ``dace.map`` loops, ``break``,
``continue``, ``pass``, and named regions.
"""

import ast
import numbers
from collections.abc import Iterator
from contextlib import contextmanager

import numpy

from dace import data, dtypes, subsets, symbolic
from dace.frontend.python import astutils, iterators
from dace.frontend.python.common import CPP_KEYWORDS, DaceSyntaxError, DaceUsageError
from dace.frontend.python.nextgen.canonical import cpa
from dace.frontend.python.nextgen.canonical.name_flow import name_flow
from dace.frontend.python.nextgen.common import UnsupportedFeatureError, symbolic_expression
from dace.frontend.python.nextgen.lowering import fallback, normalize
from dace.frontend.python.nextgen.lowering.access import (
    DataAccess,
    promote_index_reads,
    resolve_access,
    resolve_condition_names,
    resolve_symbol_names,
)
from dace.frontend.python.nextgen.lowering.mechanisms import (
    branch_facts,
    elementwise,
    iteration,
    loop_carried,
    static_values,
)
from dace.frontend.python.nextgen.lowering.mechanisms.conditional_rebinding import track_assignments
from dace.frontend.python.nextgen.lowering.registry import LoweringState, rule
from dace.frontend.python.nextgen.semantics.context import BindingSnapshot
from dace.frontend.python.nextgen.semantics.indexing import index_slots
from dace.frontend.python.nextgen.semantics.inferred import is_fractional
from dace.frontend.python.nextgen.semantics.joins import merge_branches
from dace.frontend.python.nextgen.verify import BUILTIN_NAMES
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.analysis.intervals import Bounds, Ranges
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.sdfg.state import LoopRegion
from dace.sdfg.type_inference import infer_iteration_symbol_type

#: Nodes after which no other statement of a branch runs
_EXITS = (tn.BreakNode, tn.ContinueNode, tn.ReturnNode)


@rule(ast.If)
def lower_if(statement: ast.If, state: LoweringState) -> None:
    """
    Lowers a chain of ``if``/``elif``/``else`` branches. Each branch starts with the meaning of names before the chain,
    and the results are merged afterwards (see :mod:`~dace.frontend.python.nextgen.semantics.joins`).
    """

    condition = _lower_condition(statement, state)
    if isinstance(condition, ast.Constant):
        state.lower_body(statement.body if condition.value else statement.orelse)
        return

    before = state.context.snapshot()
    branch_scopes, branch_ends = _lower_if_chain(statement, condition, before, state)
    state.context.restore(before)
    merge_branches(before, branch_ends, branch_scopes, statement, state)
    last = statement.body[-1] if statement.body else None  # Ignored statements leave an empty body
    raises = isinstance(last, cpa.OpaqueStmt) and last.always_raises  # For example, an ``assert`` statement
    if raises or (branch_scopes[0].children and isinstance(branch_scopes[0].children[-1], _EXITS)):
        branch_facts.assume_false_from_here(condition, state)


def _lower_if_chain(
    statement: ast.If, condition: ast.expr, before: BindingSnapshot, state: LoweringState
) -> tuple[list[tn.ScheduleTreeScope | None], list[BindingSnapshot]]:
    """
    Emits the scopes of a chain of branches.

    :return: The scope of each branch, and the meaning of names at its end. A missing ``else`` branch is represented by
        None and ``before``.
    """
    branch_scopes: list[tn.ScheduleTreeScope | None] = []
    branch_ends: list[BindingSnapshot] = []

    previous_conditions: list[ast.expr] = []

    def _lower_branch(scope: tn.ScheduleTreeScope, body: list[ast.stmt], condition: ast.expr | None = None) -> None:
        with state.emitter.scope(scope), branch_facts.assume(condition, previous_conditions, body, state):
            state.lower_body(body)
        if condition is not None:
            previous_conditions.append(condition)
        branch_scopes.append(scope)
        branch_ends.append(state.context.snapshot())
        state.context.restore(before)

    _lower_branch(tn.IfScope(condition=CodeBlock(astutils.unparse(condition)), children=[]), statement.body, condition)

    orelse = statement.orelse
    while len(orelse) == 1 and isinstance(orelse[0], ast.If):
        # A callback cannot run between two branches, so it needs a nested ``if``
        if _python_object_in(orelse[0].test, state) or normalize.has_runtime_identity(orelse[0].test, state):
            break
        condition = _lower_condition(orelse[0], state)
        if isinstance(condition, ast.Constant):
            orelse = orelse[0].body if condition.value else orelse[0].orelse
            continue
        scope = tn.ElifScope(condition=CodeBlock(astutils.unparse(condition)), children=[])
        _lower_branch(scope, orelse[0].body, condition)
        orelse = orelse[0].orelse

    if orelse:
        _lower_branch(tn.ElseScope(children=[]), orelse)
    else:
        branch_scopes.append(None)
        branch_ends.append(before)
    return branch_scopes, branch_ends


def _python_object_in(test: ast.expr, state: LoweringState) -> str | None:
    """
    The first name in a condition that refers to a Python object, which only the interpreter can evaluate, or None. This
    includes the truth value of an array or slice, which is an error in Python unless it has one element.
    """
    elements = {id(node.value) for node in ast.walk(test) if isinstance(node, (ast.Subscript, ast.Attribute))}
    elements.update(id(each) for node in ast.walk(test) if isinstance(node, ast.Call) for each in node.args)
    for node in ast.walk(test):  # ``array is None`` is a null test in generated code
        if isinstance(node, ast.Compare) and all(isinstance(each, (ast.Is, ast.IsNot)) for each in node.ops):
            elements.update(id(each) for each in (node.left, *node.comparators))
    for node in ast.walk(test):
        if isinstance(node, ast.Subscript) and any(isinstance(each, ast.Slice) for each in index_slots(node.slice)):
            return next(each.id for each in ast.walk(node.value) if isinstance(each, ast.Name))
        binding = state.context.resolve(node.id) if isinstance(node, ast.Name) else None
        descriptor = state.context.containers.get(binding.container) if binding is not None else None
        if descriptor is None:
            continue
        is_array = isinstance(descriptor, data.Array) and any(size != 1 for size in descriptor.shape)
        if isinstance(descriptor.dtype, dtypes.pyobject) or (is_array and id(node) not in elements):
            return node.id
    return None


def _lower_condition(statement: ast.If, state: LoweringState) -> ast.expr:
    """
    Prepares the condition of a branch for generated code. If only the interpreter can evaluate the condition, a
    callback that returns its truth value precedes the branch.
    """

    # Must come first, as a callback receives other objects than the program
    test = normalize.materialize_identity_tests(statement.test, state)
    return _resolve_condition(_convert_python_object(test, "bool", dtypes.bool, state), state)


def _convert_python_object(value: ast.expr, function: str, dtype: dtypes.typeclass, state: LoweringState) -> ast.expr:
    """
    If only the interpreter can evaluate an expression, emits a callback that converts the result with a function of
    Python, and returns the name of the result. Otherwise, returns the expression.
    """
    python_object = _python_object_in(value, state)
    if python_object is None:
        return value
    name = state.context.fresh_name(f"__{function}")
    call = ast.Call(func=ast.Name(id=function, ctx=ast.Load()), args=[value], keywords=[])
    evaluation = ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=call)
    evaluation.annotation = ast.Constant(value=dtype)
    ast.fix_missing_locations(ast.copy_location(evaluation, value))
    description = state.context.describe_expression(python_object)
    is_array = isinstance(state.context.containers[state.context.container_of(python_object)], data.Array)
    reason = f'"{description}" is an array' if is_array else f'the type of "{description}" is not known'
    fallback.fallback_to_callback(evaluation, state, reason, "pyobject-propagation")
    return ast.copy_location(ast.Name(id=name, ctx=ast.Load()), value)


def _resolve_condition(test: ast.expr, state: LoweringState) -> ast.expr:
    """Replaces the names in a condition, and evaluates what is known at compile time."""
    test = elementwise.replace_boolean_inversion(normalize.materialize_identity_tests(test, state), state)
    test = _fold_symbolic_temporaries(test, state, keep_fractions=True)
    test = normalize.materialize_process_grid_comparisons(normalize.fold_known_comparisons(test, state), state)
    test = resolve_condition_names(test, state)
    _check_names(test, state)
    return test


def _check_names(expression: ast.expr, state: LoweringState) -> None:
    """Raises an error if an expression for generated code uses a name that the program does not define."""
    context = state.context
    defined = (context.containers, context.symbols, context.constants, context.globals, context.callback_callables)
    functions = {id(node.func) for node in ast.walk(expression) if isinstance(node, ast.Call)}
    for node in ast.walk(expression):
        if not isinstance(node, ast.Name) or id(node) in functions or node.id in BUILTIN_NAMES:
            continue
        if any(node.id in names for names in defined):
            continue
        if node.id in context.bindings:  # For example, None
            raise context.unsupported(f'Generated code cannot use the value of "{node.id}"', node, "condition-value")
        raise DaceSyntaxError(None, node, f'Name "{node.id}" is not defined')


@rule(ast.While)
def lower_while(statement: ast.While, state: LoweringState) -> None:
    tracked = track_assignments(statement, state)
    if tracked is not None:
        state.lower_body(tracked)
        return
    loop_carried.lower_loop(statement, lambda s: _lower_while_loop(statement, s), state, set())


@rule(ast.For)
def lower_for(statement: ast.For, state: LoweringState) -> None:
    tracked = track_assignments(statement, state)
    if tracked is not None:
        state.lower_body(tracked)
        return
    if cpa.is_range_iterator(statement.iter, state.context.globals):
        arguments = [_convert_python_object(argument, "int", dtypes.int64, state) for argument in statement.iter.args]
        # Surrounding loops can lower the statement again, so it must not change
        header = ast.copy_location(ast.Call(statement.iter.func, arguments, []), statement.iter)
        loop = ast.copy_location(ast.For(statement.target, header, statement.body, statement.orelse), statement)
        # The loop variable keeps its value after a loop, and is assigned in every iteration
        loop_carried.lower_loop(statement, lambda s: _lower_range_loop(loop, s), state, {statement.target.id})
    elif cpa.is_dace_map_iterator(statement.iter, state.context.globals):
        parameters = name_flow(statement.target).bound
        loop_carried.lower_loop(statement, lambda s: _lower_map_loop(statement, s), state, parameters)
    else:
        _lower_iteration(statement, state)


def _lower_iteration(statement: ast.For, state: LoweringState) -> None:
    """Lowers a loop over an iterable object (see :mod:`~...mechanisms.iteration`)."""

    before = state.context.snapshot()
    setup, loop = iteration.simplify_loop(statement, state)
    state.lower_body(setup)
    if isinstance(loop, ast.For):
        loop_carried.lower_loop(loop, lambda s: _lower_range_loop(loop, s), state, {loop.target.id}, statement)
    elif loop is not None:
        loop_carried.lower_loop(loop, lambda s: _lower_while_loop(loop, s), state, set(), statement)
    iteration.forget_iterables(before, state)


def _lower_while_loop(statement: ast.While, state: LoweringState) -> None:
    test, body = statement.test, statement.body
    if _python_object_in(test, state) is not None:
        stop = ast.If(test=ast.UnaryOp(op=ast.Not(), operand=test), body=[ast.Break()], orelse=[])
        test, body = (
            ast.Constant(value=True),
            [ast.fix_missing_locations(ast.copy_location(stop, statement)), *body],
        )
    if normalize.has_runtime_identity(test, state):  # The result can change in every iteration
        stop = ast.If(test=ast.UnaryOp(op=ast.Not(), operand=test), body=[ast.Break()], orelse=[])
        test, body = ast.Constant(value=True), [ast.fix_missing_locations(ast.copy_location(stop, statement)), *body]
    condition = _resolve_condition(test, state)
    loop = LoopRegion(f"while_{statement.lineno}", condition_expr=astutils.unparse(condition))
    with state.emitter.scope(tn.WhileScope(loop=loop, children=[])):
        loop_carried.lower_loop_body(body, state)


def _lower_range_loop(statement: ast.For, state: LoweringState) -> None:
    source_name = statement.target.id
    # Use the value of temporaries (``__anf0 = 2 * N`` for ``range(2 * N)``), so that analyses can read the bounds.
    # Otherwise, the condition would refer to a container.
    start, stop, step = (
        astutils.unparse(resolve_symbol_names(_fold_symbolic_temporaries(argument, state), state))
        for argument in statement.iter.args
    )
    for argument in statement.iter.args:
        state.inference.require_integer(argument, "a bound of a range")
    is_forward = _is_forward(step, state)
    comparator = ">" if is_forward is False else "<"
    if is_forward is None:
        state.emitter.warn(
            f"Performance warning: {state.context.filename}:{statement.lineno}: The direction of a loop depends on the "
            f'sign of its step "{step}", so that it cannot be parallelized. Add "assert {step} > 0" before the loop, or '
            "declare a symbol with ``positive=True`` or ``negative=True``."
        )

    loop_variable = _iteration_symbol(source_name, state)
    dtype = infer_iteration_symbol_type(start, stop, step, symbols=_known_types(state))
    state.context.bind_symbol(source_name, dtype, symbol_name=loop_variable)
    loop = LoopRegion(
        f"for_{statement.lineno}",
        condition_expr=(
            f"({loop_variable} < {stop}) if ({step} > 0) else ({loop_variable} > {stop})"
            if is_forward is None
            else f"{loop_variable} {comparator} {stop}"
        ),
        loop_var=loop_variable,
        initialize_expr=f"{loop_variable} = {start}",
        update_expr=f"{loop_variable} = {loop_variable} + {step}",
    )
    # Iterations only exist if the range is not empty
    if is_forward is None:
        bounds, is_not_empty = (None, None), ast.Constant(value=True)
    else:
        bounds = _iteration_bounds(start, f"({stop}) {'-' if is_forward else '+'} 1", step, state)
        is_not_empty = ast.parse(f"({start}) {comparator} ({stop})", mode="eval").body
    with (
        state.emitter.scope(tn.ForScope(loop=loop, children=[])),
        _active_symbols({loop_variable: bounds}, state),
        branch_facts.assume(is_not_empty, [], statement.body, state),
    ):
        loop_carried.lower_loop_body(statement.body, state)


def _is_forward(step: str, state: LoweringState) -> bool | None:
    """Whether the variable of a loop increases in every iteration, or None if the sign of the step is not known."""
    value = symbolic.pystr_to_symbolic(step)
    if (value > 0) == True or (value < 0) == True:
        return bool(value > 0)
    return state.context.is_nonnegative(value, 1)


def _iteration_symbol(name: str, state: LoweringState) -> str:
    """
    Returns the symbol for the variable of a loop or map. It has another name if a container has the same name (``i = 1``
    before the loop), which SDFGs do not support, or an enclosing loop, whose value would change, or if the name is a
    keyword in C++.
    """
    if name in CPP_KEYWORDS or name in state.context.containers or name in state.context.active_symbols:
        return state.context.fresh_name(f"{name}_")
    return name


def _iteration_bounds(
    first: symbolic.SymbolicType, last: symbolic.SymbolicType, step: symbolic.SymbolicType, state: LoweringState
) -> Bounds:
    """
    The lowest and highest value of a loop variable or map parameter, to find out which indices are never negative. A
    bound is None if it is not known, for example because it is computed at run time. Generated loops and maps go forward
    unless the step is known to be negative.
    """
    # The symbols of the context have the signs that the program declares
    first, last, step = (
        symbolic.replace_symbols(symbolic.pystr_to_symbolic(each), state.context.symbols)
        for each in (first, last, step)
    )
    if (last - first).is_Integer and step.is_Integer and step != 0:  # The last iteration may be before the bound
        last = first + max(int(last - first) // int(step), 0) * step
    if step.is_negative:
        first, last = last, first
    low, high = (
        bound if symbolic.free_symbols_and_functions(bound).isdisjoint(state.context.containers) else None
        for bound in (first, last)
    )
    return low, high


@contextmanager
def _active_symbols(ranges: Ranges, state: LoweringState) -> Iterator[None]:
    """Marks symbols as used by the current loop or map, which gives them values in the given ranges."""
    previous = state.context.active_symbols
    state.context.active_symbols = {**previous, **ranges}
    try:
        yield
    finally:
        state.context.active_symbols = previous


def _lower_map_loop(statement: ast.For, state: LoweringState) -> None:
    targets = statement.target.elts if isinstance(statement.target, ast.Tuple) else [statement.target]
    params = [target.id for target in targets]
    for node in ast.walk(statement):
        if isinstance(node, ast.Return):
            raise cpa.scope_exit_error(node)
    generator = iterators.iteration_object(statement.iter, state.context.globals)
    if generator is None:
        raise state.context.unsupported(
            f"Could not resolve dace.map iterator: {astutils.unparse(statement.iter)}", statement.iter, "explicit-map"
        )
    schedule = generator.schedule
    dynamic_inputs: list[tn.DynScopeCopyNode] = []
    ranges = _parse_map_ranges(generator.rng, statement.iter, state, dynamic_inputs)
    if len(params) != len(ranges):
        raise state.context.unsupported(
            "Number of dace.map indices does not match number of ranges", statement, "explicit-map"
        )
    previous = state.context.snapshot()
    known_types = _known_types(state)
    map_symbols = [_iteration_symbol(param, state) for param in params]
    for param, name, (begin, end, _) in zip(params, map_symbols, ranges):
        dtype = infer_iteration_symbol_type(begin, end, symbols=known_types)
        state.context.bind_symbol(param, dtype, symbol_name=name)
    # These nodes belong directly before the map, as in schedule trees that are created from SDFGs
    for dynamic_input in dynamic_inputs:
        state.emitter.emit(dynamic_input)
    label = state.context.fresh_map_label(statement.lineno)
    if (
        len(statement.body) == 1
        and isinstance(statement.body[0], cpa.ExplicitTasklet)
        and not statement.body[0].original
    ):
        label = statement.body[0].label  # The name of a ``@dace.map`` function
    map_ = nodes.Map(label, map_symbols, subsets.Range(ranges))
    if schedule is not None:
        map_.schedule = schedule
    map_node = nodes.MapEntry(map_)
    bounds = {name: _iteration_bounds(*each, state) for name, each in zip(map_symbols, ranges)}
    with state.emitter.scope(tn.MapScope(node=map_node, children=[])), _active_symbols(bounds, state):
        loop_carried.lower_loop_body(statement.body, state)
    # Parameters only exist in the map, so the names have their previous meaning again
    state.context.restore_names(params, previous)


def _parse_map_ranges(
    rng: ast.expr, location: ast.expr, state: LoweringState, dynamic_inputs: list[tn.DynScopeCopyNode]
) -> list[tuple]:
    """
    Converts the ranges of a ``dace.map[start:stop:step, ...]`` expression to symbolic ranges, which include their end.

    :param rng: The AST of the ranges.
    :param location: The map expression, for error messages.
    :param dynamic_inputs: The list to which nodes for bounds that are read from data are added (see
        :func:`_dynamic_bound`).
    """
    is_symbolic = getattr(location, "symbolic_range", False)
    dimensions = rng.elts if isinstance(rng, ast.Tuple) else [rng]
    ranges = []
    for dimension in dimensions:
        if not isinstance(dimension, ast.Slice):
            # An index (``dace.map[10]``) is a range with one iteration, as in
            # ``newast.ProgramVisitor._parse_index_as_range``
            index = _bound(dimension, None, state, dynamic_inputs, is_symbolic)
            ranges.append((index, index, 1))
            continue
        start = _bound(dimension.lower, 0, state, dynamic_inputs, is_symbolic)
        stop = _bound(dimension.upper, None, state, dynamic_inputs, is_symbolic)
        step = _bound(dimension.step, 1, state, dynamic_inputs, is_symbolic)
        if stop is None:
            raise DaceUsageError(None, location, "The dimensions of a dace.map require an upper bound")
        ranges.append((start, stop - 1, step))
    return ranges


def _bound(node, default, state: LoweringState, dynamic_inputs: list[tn.DynScopeCopyNode], is_symbolic: bool = False):
    """
    Converts a bound of a ``dace.map`` range to a symbolic expression. Each value that is read from data (``A_row[i]``,
    or ``tmp`` in ``tmp + 1``) becomes a new symbol (see :func:`_dynamic_bound`).

    :param is_symbolic: Whether the range belongs to a ``@dace.map`` function, where symbols can be divided.
    """
    if node is None:
        return default
    state.inference.require_integer(node, "a bound of a dace.map", allow_symbolic=is_symbolic)
    # Sizes such as ``A.shape[0]`` are compile-time values, but would be lowered as reads of ``A``
    node = static_values.fold_descriptor_properties(node, state)
    if isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)):
        # Temporaries with a compile-time value (``__anf0 = ceiling(N / 32)``) do not have to be read while the program
        # runs
        inferred = state.inference.infer(node)
        if inferred.kind == "symbolic":
            return inferred.value
        access = _bound_access(node, state)
        if access is not None:
            return _dynamic_bound(node, access, state, dynamic_inputs)
    node = _fold_symbolic_temporaries(node, state)
    node = _promote_bound_reads(node, state, dynamic_inputs)
    node = resolve_symbol_names(node, state)
    try:
        return symbolic_expression(node)
    except Exception:
        # For example, a value that only the interpreter knows
        raise state.context.unsupported(
            f'Cannot parse loop bound "{astutils.unparse(node)}" symbolically', node, "dynamic-bound"
        )


def _fold_symbolic_temporaries(node: ast.expr, state: LoweringState, keep_fractions: bool = False) -> ast.expr:
    """
    Replaces names with a compile-time symbolic or integer value in the bounds of a loop or map, or in a condition, by
    this value.

    Canonicalization stores parts of expressions in temporaries: ``dace.map[0:2 * M * N]`` can become ``__anf0 = 2 * M``
    and ``0:__anf0 * N``, where ``__anf0`` is not a symbol. Names that refer to other data do not change.

    :param keep_fractions: If True, keeps the names of values such as ``i / 4``, as generated code divides integers.
    """
    result = astutils.copy_tree(node)

    class _Folder(ast.NodeTransformer):
        def visit_Name(self, name_node: ast.Name) -> ast.AST:
            try:
                inferred = state.inference.infer(name_node)
            except Exception:
                return name_node  # Not inferable here; later stages report it
            if inferred is None or inferred.kind not in ("symbolic", "constant"):
                return name_node
            value = inferred.value
            if keep_fractions and is_fractional(value):
                return name_node
            # Boolean and floating-point values are not valid as bounds
            if not symbolic.issymbolic(value):
                if not isinstance(value, numbers.Integral) or isinstance(value, (bool, numpy.bool_)):
                    return name_node
            try:
                # ``str`` would print functions that are not valid Python, such as ``__int_floor(S1, 2)`` for
                # ``S1 // 2``
                return astutils.symbolic_ast(value)
            except SyntaxError:
                return name_node

    return ast.fix_missing_locations(_Folder().visit(result))


def _promote_bound_reads(node: ast.expr, state: LoweringState, dynamic_inputs: list[tn.DynScopeCopyNode]) -> ast.expr:
    """
    Replaces every data read in a compound ``dace.map`` bound (``tmp + 1``, ``A_row[i] * 2``) by a symbol with its
    value. The symbolic expression would otherwise contain the names of containers, which are not defined as symbols.
    """

    class _Promoter(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.expr:
            return self._promote(node)

        def visit_Attribute(self, node: ast.Attribute) -> ast.expr:
            return self._promote(node)

        def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
            return self._promote(node)

        def _promote(self, node: ast.expr) -> ast.expr:
            # A subscript is one read, so its index is not visited
            if state.inference.infer(node).kind == "symbolic":
                return node
            try:
                access = _bound_access(node, state)
            except UnsupportedFeatureError:
                return node
            if access is None:
                return node
            symbol = _dynamic_bound(node, access, state, dynamic_inputs)
            return ast.copy_location(ast.Name(id=symbol.name, ctx=ast.Load()), node)

    return _Promoter().visit(astutils.copy_tree(node))


def _bound_access(node: ast.expr, state: LoweringState) -> DataAccess | None:
    """
    Resolves a read in a ``dace.map`` bound. The position of an element becomes a part of a memlet, which cannot name
    data, so that the indices that are read from data become symbols first (``u`` in ``row[u]``).
    """
    if isinstance(node, ast.Subscript):
        node = promote_index_reads(node, state, force_elements=True)
    return resolve_access(node, state)


def _dynamic_bound(
    node: ast.expr, access: DataAccess, state: LoweringState, dynamic_inputs: list[tn.DynScopeCopyNode]
) -> symbolic.symbol:
    """
    Creates a symbol for a ``dace.map`` bound that is read from data (an integer scalar, or an element such as
    ``A_row[i]``), and the node that copies the value to it before the map.

    :param dynamic_inputs: The list to which the node is added. The caller emits it.
    :raises UnsupportedFeatureError: If the access is not a single integer.
    """
    if not access.is_scalar_access or access.descriptor.dtype not in dtypes.INTEGER_TYPES:
        raise state.context.unsupported(
            f'Data-dependent dace.map bound "{astutils.unparse(node)}" must be a scalar integer '
            f"element (got subset {access.subset} of {access.descriptor})",
            node,
            "dynamic-bound",
        )
    memlet = Memlet(data=access.container, subset=access.subset)
    # Bounds that read the same element (``tmp:tmp + 1``) share a symbol
    for existing in dynamic_inputs:
        if existing.memlet.data == memlet.data and existing.memlet.subset == memlet.subset:
            return symbolic.symbol(existing.target, access.descriptor.dtype)
    symbol_name = state.context.fresh_name("__dyn")
    # The symbol has no name in the program
    state.context.symbols[symbol_name] = symbolic.symbol(symbol_name, access.descriptor.dtype)
    dynamic_inputs.append(tn.DynScopeCopyNode(target=symbol_name, memlet=memlet))
    return symbolic.symbol(symbol_name, access.descriptor.dtype)


def _known_types(state: LoweringState) -> dict[str, dtypes.typeclass]:
    """The types of all symbols and containers, which the bounds of loops and maps can refer to."""
    result = {name: symbol.dtype for name, symbol in state.context.symbols.items()}
    result.update({name: descriptor.dtype for name, descriptor in state.context.containers.items()})
    return result


def _reject_in_dataflow_scope(statement: ast.stmt, state: LoweringState) -> None:
    """
    Raises an error for ``break`` and ``continue`` directly in a map or consume scope, whose iterations are independent
    and may run in parallel.
    """
    scope = state.emitter.current_scope
    while scope is not None:
        if isinstance(scope, tn.LoopScope):
            return
        if isinstance(scope, tn.DataflowScope):
            construct = "dace.consume" if isinstance(scope, tn.ConsumeScope) else "dace.map"
            raise cpa.scope_exit_error(statement, construct)
        scope = scope.parent


@rule(ast.Break)
def lower_break(statement: ast.Break, state: LoweringState) -> None:
    _reject_in_dataflow_scope(statement, state)
    loop_carried.emit_loop_exit(tn.BreakNode(), state)


@rule(ast.Continue)
def lower_continue(statement: ast.Continue, state: LoweringState) -> None:
    _reject_in_dataflow_scope(statement, state)
    loop_carried.emit_loop_exit(tn.ContinueNode(), state)


@rule(ast.Pass)
def lower_pass(statement: ast.Pass, state: LoweringState) -> None:
    pass


@rule(cpa.NamedRegionStmt)
def lower_named_region(statement: cpa.NamedRegionStmt, state: LoweringState) -> None:
    """Lowers ``with dace.named("label"):`` to a named scope. Names that are assigned in it stay visible afterwards."""
    with state.emitter.scope(tn.NamedRegionScope(label=statement.label, children=[])):
        state.lower_body(statement.body)
