# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Lowering rules for canonical control flow: ``if``/``elif``/``else``,
``while``, range loops, ``dace.map`` loops, ``break``/``continue``/``pass``.

Loops and maps are emitted with *real* :class:`~dace.sdfg.state.LoopRegion`
and :class:`~dace.sdfg.nodes.MapEntry` objects (not stringly-typed frontend
metadata), so memlet propagation and downstream analysis behave identically
for frontend-produced and SDFG-derived schedule trees.
"""

import ast
import numbers
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import numpy

from dace import data, dtypes, subsets, symbolic
from dace.frontend.python import astutils, iterators
from dace.frontend.python.common import DaceSyntaxError
from dace.frontend.python.nextgen.canonical import cpa
from dace.frontend.python.nextgen.common import UnsupportedFeatureError, symbolic_expression
from dace.frontend.python.nextgen.lowering.access import (
    DataAccess,
    resolve_access,
    resolve_condition_names,
    resolve_symbol_names,
)
from dace.frontend.python.nextgen.lowering.mechanisms import elementwise, iteration, loop_carried, static_values
from dace.frontend.python.nextgen.lowering.registry import LoweringState, rule
from dace.frontend.python.nextgen.semantics.context import BindingSnapshot
from dace.frontend.python.nextgen.semantics.inference import is_fractional
from dace.frontend.python.nextgen.semantics.joins import merge_branches
from dace.frontend.python.nextgen.verify import BUILTIN_NAMES
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.sdfg.state import LoopRegion
from dace.sdfg.type_inference import infer_iteration_symbol_type


@rule(ast.If)
def lower_if(statement: ast.If, state: LoweringState) -> None:
    """
    Lower an if/elif/else chain with branch-scoped bindings: each branch is
    lowered from the pre-chain binding state, and the branch-end states are
    merged at the join (see :mod:`~...semantics.joins`). If the join cannot be
    merged soundly, the whole chain is rolled back and re-lowered as a single
    Python callback.
    """
    from dace.frontend.python.nextgen.lowering import dispatch

    condition = _lower_condition(statement, state)
    if isinstance(condition, ast.Constant):
        state.lower_body(statement.body if condition.value else statement.orelse)
        return

    mark = state.emitter.checkpoint()
    before = state.context.snapshot()
    exits = [len(points) for points in state.loop_exits]
    try:
        branch_scopes, branch_ends = _lower_if_chain(statement, condition, before, state)
        state.context.restore(before)
        merge_branches(before, branch_ends, branch_scopes, statement, state)
    except UnsupportedFeatureError as reason:
        state.emitter.rollback(mark)
        state.context.restore(before)
        for points, count in zip(state.loop_exits, exits):
            del points[count:]
        dispatch.fallback_to_callback(statement, state, reason)


def _lower_if_chain(
    statement: ast.If, condition: ast.expr, before: BindingSnapshot, state: LoweringState
) -> tuple[list[tn.ScheduleTreeScope | None], list[BindingSnapshot]]:
    """
    Emit the scopes of an if/elif/else chain, lowering every branch from the
    ``before`` binding state, and collect (scope, end-state) per path. A chain
    without ``else`` contributes an implicit fall-through path (scope None,
    end state ``before``).
    """
    branch_scopes: list[tn.ScheduleTreeScope | None] = []
    branch_ends: list[BindingSnapshot] = []

    def _lower_branch(scope: tn.ScheduleTreeScope, body: list[ast.stmt]) -> None:
        with state.emitter.scope(scope):
            state.lower_body(body)
        branch_scopes.append(scope)
        branch_ends.append(state.context.snapshot())
        state.context.restore(before)

    _lower_branch(tn.IfScope(condition=CodeBlock(astutils.unparse(condition)), children=[]), statement.body)

    orelse = statement.orelse
    while len(orelse) == 1 and isinstance(orelse[0], ast.If) and _python_object_in(orelse[0].test, state) is None:
        condition = _lower_condition(orelse[0], state)
        if isinstance(condition, ast.Constant):
            orelse = orelse[0].body if condition.value else orelse[0].orelse
            continue
        _lower_branch(tn.ElifScope(condition=CodeBlock(astutils.unparse(condition)), children=[]), orelse[0].body)
        orelse = orelse[0].orelse

    if orelse:
        _lower_branch(tn.ElseScope(children=[]), orelse)
    else:
        branch_scopes.append(None)
        branch_ends.append(before)
    return branch_scopes, branch_ends


def _python_object_in(test: ast.expr, state: LoweringState) -> str | None:
    """The first name in a condition that refers to a Python object, which only the interpreter can evaluate, or None."""
    for node in ast.walk(test):
        binding = state.context.resolve(node.id) if isinstance(node, ast.Name) else None
        descriptor = state.context.containers.get(binding.container) if binding is not None else None
        if descriptor is not None and isinstance(descriptor.dtype, dtypes.pyobject):
            return node.id
    return None


def _lower_condition(statement: ast.If, state: LoweringState) -> ast.expr:
    """
    Prepares the condition of a branch for generated code. If only the interpreter can evaluate the condition, a
    callback that returns its truth value precedes the branch.
    """
    from dace.frontend.python.nextgen.lowering import dispatch

    test = statement.test
    python_object = _python_object_in(test, state)
    if python_object is not None:
        name = state.context.fresh_name("__condition")
        value = ast.Call(func=ast.Name(id="bool", ctx=ast.Load()), args=[test], keywords=[])
        evaluation = ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=value)
        evaluation.annotation = ast.Constant(value=dtypes.bool)
        ast.fix_missing_locations(ast.copy_location(evaluation, statement))
        reason = f'the type of "{state.context.describe_expression(python_object)}" is not known'
        dispatch.fallback_to_callback(evaluation, state, reason, "pyobject-propagation")
        test = ast.copy_location(ast.Name(id=name, ctx=ast.Load()), test)
    return _resolve_condition(test, state)


def _resolve_condition(test: ast.expr, state: LoweringState) -> ast.expr:
    """Replaces the names in a condition, and evaluates what is known at compile time."""
    test = elementwise.replace_boolean_inversion(test, state)
    test = _fold_symbolic_temporaries(test, state, keep_fractions=True)
    test = resolve_condition_names(_fold_process_grid_validity(_fold_none_identity(test, state), state), state)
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


def _is_process_grid(node: ast.expr, state: LoweringState) -> bool:
    """Whether a name is bound to a process-grid handle."""
    if not isinstance(node, ast.Name):
        return False
    binding = state.context.bindings.get(node.id)
    if binding is None or binding.kind != "container" or binding.container is None:
        return False
    return isinstance(state.context.containers.get(binding.container), data.ProcessGrid)


def _fold_process_grid_validity(node: ast.expr, state: LoweringState) -> ast.expr:
    """
    Settle ``pgrid != MPI.COMM_NULL`` for a process grid the program created.

    ``Create_cart`` hands back a HANDLE to a process-grid descriptor, not data:
    a rank the grid left out has no value to read back, and the descriptor's
    shape is the grid's, not a subset to index -- so treating the comparison as
    a data read subscripts the handle and prints ``MPI.COMM_NULL`` straight into
    the generated C++.

    The question it asks -- "is this grid valid on this rank" -- is answered in
    the generated code instead: every MPI node guards itself with
    ``{pgrid}_valid``, so the branch is entered unconditionally and does nothing
    on a rank outside the grid.

    :param node: The condition expression, in canonical form.
    :param state: The lowering state to resolve names with.
    :return: A copy of the expression with such comparisons folded.
    """

    class _Folder(ast.NodeTransformer):
        def visit_Compare(self, compare_node: ast.Compare) -> ast.AST:
            if len(compare_node.ops) != 1 or not isinstance(compare_node.ops[0], (ast.Eq, ast.NotEq)):
                return self.generic_visit(compare_node)
            operands = (compare_node.left, compare_node.comparators[0])
            names_null = any(isinstance(operand, ast.Attribute) and operand.attr == "COMM_NULL" for operand in operands)
            if not names_null or not any(_is_process_grid(operand, state) for operand in operands):
                return self.generic_visit(compare_node)
            return ast.copy_location(ast.Constant(value=isinstance(compare_node.ops[0], ast.NotEq)), compare_node)

    return ast.fix_missing_locations(_Folder().visit(astutils.copy_tree(node)))


def _fold_none_identity(node: ast.expr, state: LoweringState) -> ast.expr:
    """
    Settle ``x is None`` / ``x is not None`` inside a condition wherever the
    frontend can already see the answer.

    Identity with ``None`` is only a run-time question for a nullable
    POINTER: an optional array argument really can arrive null, and that test
    has to reach generated code as ``bias == nullptr``. A scalar crosses the
    ABI by value, where the same comparison is not even legal C++ -- and a
    scalar argument that really was ``None`` never gets this far, since
    preprocessing substitutes the constant. Inference draws that line
    (``TypeInference._identity_with_none``); fold what it settles and leave
    the rest for the state machine to evaluate.

    :param node: The condition expression, in canonical form.
    :param state: The lowering state to infer with.
    :return: A copy of the expression with settled identity tests folded.
    """

    class _Folder(ast.NodeTransformer):
        def visit_Compare(self, compare_node: ast.Compare) -> ast.AST:
            if not any(isinstance(op, (ast.Is, ast.IsNot)) for op in compare_node.ops):
                return self.generic_visit(compare_node)
            try:
                inferred = state.inference.infer(compare_node)
            except (UnsupportedFeatureError, DaceSyntaxError):
                # Undecidable here: it stays a run-time null test.
                return compare_node
            if inferred.kind != "constant" or not isinstance(inferred.value, bool):
                return compare_node
            return ast.copy_location(ast.Constant(value=inferred.value), compare_node)

    return ast.fix_missing_locations(_Folder().visit(astutils.copy_tree(node)))


@rule(ast.While)
def lower_while(statement: ast.While, state: LoweringState) -> None:
    _lower_loop(statement, lambda s: _lower_while_loop(statement, s), state, set())


@rule(ast.For)
def lower_for(statement: ast.For, state: LoweringState) -> None:
    if cpa.is_range_iterator(statement.iter, state.context.globals):
        # The iteration variable is the loop's OWN binding, not a carried one:
        # a sequential loop rebinds it to its symbol, and Python leaves that
        # value visible afterwards (``i = -1; for i in range(N): ...; if i >
        # 10``). A dace.map's parameter gets no such exemption -- it is scoped
        # to the map body, so a name that outlives the scope really would need
        # a merge.
        _lower_loop(statement, lambda s: _lower_range_loop(statement, s), state, {statement.target.id})
    elif cpa.is_dace_map_iterator(statement.iter, state.context.globals):
        _lower_loop(statement, lambda s: _lower_map_loop(statement, s), state, set())
    else:
        _lower_iteration(statement, state)


def _lower_iteration(statement: ast.For, state: LoweringState) -> None:
    """Lowers a loop over an iterable object, or runs it in Python (see :mod:`~...mechanisms.iteration`)."""
    from dace.frontend.python.nextgen.lowering import dispatch

    mark = state.emitter.checkpoint()
    before = state.context.snapshot()
    try:
        setup, loop = iteration.simplify_loop(statement, state)
        state.lower_body(setup)
        if isinstance(loop, ast.For):
            loop_carried.lower_loop(loop, lambda s: _lower_range_loop(loop, s), state, {loop.target.id})
        elif loop is not None:
            loop_carried.lower_loop(loop, lambda s: _lower_while_loop(loop, s), state, set())
    except UnsupportedFeatureError as reason:
        state.emitter.rollback(mark)
        state.context.restore(before)
        dispatch.fallback_to_callback(statement, state, reason)


def _lower_loop(
    statement: ast.stmt, emit_loop: Callable[[LoweringState], None], state: LoweringState, owned_names: set[str]
) -> None:
    """Lowers a loop, or runs it in Python if that is not possible (see :mod:`~...mechanisms.loop_carried`)."""
    from dace.frontend.python.nextgen.lowering import dispatch

    mark = state.emitter.checkpoint()
    before = state.context.snapshot()
    try:
        loop_carried.lower_loop(statement, emit_loop, state, owned_names)
    except UnsupportedFeatureError as reason:
        state.emitter.rollback(mark)
        state.context.restore(before)
        dispatch.fallback_to_callback(statement, state, reason)


def _lower_while_loop(statement: ast.While, state: LoweringState) -> None:
    test, body = statement.test, statement.body
    if _python_object_in(test, state) is not None:
        stop = ast.If(test=ast.UnaryOp(op=ast.Not(), operand=test), body=[ast.Break()], orelse=[])
        test, body = (
            ast.Constant(value=True),
            [ast.fix_missing_locations(ast.copy_location(stop, statement)), *body],
        )
    condition = _resolve_condition(test, state)
    loop = LoopRegion(f"while_{statement.lineno}", condition_expr=astutils.unparse(condition))
    with state.emitter.scope(tn.WhileScope(loop=loop, children=[])):
        loop_carried.lower_loop_body(body, state)


def _lower_range_loop(statement: ast.For, state: LoweringState) -> None:
    source_name = statement.target.id
    # Canonicalization hoists a compound range argument (``range(2 * N)`` becomes
    # ``__anf0 = 2 * N; range(__anf0)``), so fold such temporaries back to their
    # symbolic value before the bound is unparsed -- otherwise the loop condition
    # names a container, and every analysis that reads the bound (work/depth,
    # scalar promotion) sees an opaque free symbol instead of ``2 * N``. A bound
    # the program computes at run time does not fold and keeps its data read.
    start, stop, step = (
        astutils.unparse(resolve_symbol_names(_fold_symbolic_temporaries(argument, state), state))
        for argument in statement.iter.args
    )
    comparator = "<"
    direction = symbolic.pystr_to_symbolic(step)
    if (direction < 0) == True:
        comparator = ">"
    elif not isinstance(statement.iter.args[2], ast.Constant) and (direction > 0) != True:
        warnings.warn(
            f'{state.context.filename}:{statement.lineno}: The program assumes that the step "{step}" of a loop is '
            "positive. A symbol that is declared with ``negative=True`` creates a loop in the opposite direction."
        )

    loop_variable = _iteration_symbol(source_name, state)
    dtype = infer_iteration_symbol_type(start, stop, step, symbols=_known_types(state))
    state.context.bind_symbol(source_name, dtype, symbol_name=loop_variable)
    loop = LoopRegion(
        f"for_{statement.lineno}",
        condition_expr=f"{loop_variable} {comparator} {stop}",
        loop_var=loop_variable,
        initialize_expr=f"{loop_variable} = {start}",
        update_expr=f"{loop_variable} = {loop_variable} + {step}",
    )
    with state.emitter.scope(tn.ForScope(loop=loop, children=[])), _active_symbols([loop_variable], state):
        loop_carried.lower_loop_body(statement.body, state)


def _iteration_symbol(name: str, state: LoweringState) -> str:
    """
    The symbol of a loop or map with the given variable name. It is different if a container has the same name (``i = 1``
    before the loop), which SDFGs do not support, or an enclosing loop, whose value would change.
    """
    if name in state.context.containers or name in state.context.active_symbols:
        return state.context.fresh_name(f"{name}_")
    return name


@contextmanager
def _active_symbols(names: list[str], state: LoweringState) -> Iterator[None]:
    """Marks symbols as used by the current loop or map."""
    previous = state.context.active_symbols
    state.context.active_symbols = [*previous, *names]
    try:
        yield
    finally:
        state.context.active_symbols = previous


def _lower_map_loop(statement: ast.For, state: LoweringState) -> None:
    targets = statement.target.elts if isinstance(statement.target, ast.Tuple) else [statement.target]
    params = [target.id for target in targets]
    for node in ast.walk(statement):
        if isinstance(node, ast.Return):
            raise DaceSyntaxError(None, node, "A map cannot be left with a return statement. Use a loop instead")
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
    shadowed = {param: state.context.bindings.get(param) for param in params}
    known_types = _known_types(state)
    map_symbols = [
        param if param not in state.context.active_symbols else state.context.fresh_name(f"{param}_")
        for param in params
    ]
    for param, name, (begin, end, _) in zip(params, map_symbols, ranges):
        dtype = infer_iteration_symbol_type(begin, end, symbols=known_types)
        state.context.bind_symbol(param, dtype, symbol_name=name)
    # Dynamic-range inputs (data-dependent bounds) are emitted as siblings
    # immediately preceding the map scope, matching how SDFG-derived schedule
    # trees place them (see sdfg_to_tree.py) rather than as children inside
    # the scope: the scope emitter appends the scope node itself to the
    # *current* (enclosing) scope before entering it, so emitting these first
    # places them right before the map.
    for dynamic_input in dynamic_inputs:
        state.emitter.emit(dynamic_input)
    map_ = nodes.Map(state.context.fresh_map_label(statement.lineno), map_symbols, subsets.Range(ranges))
    if schedule is not None:
        map_.schedule = schedule
    map_node = nodes.MapEntry(map_)
    with state.emitter.scope(tn.MapScope(node=map_node, children=[])), _active_symbols(map_symbols, state):
        loop_carried.lower_loop_body(statement.body, state)
    # A map parameter is scoped to the map: it exists as a symbol only inside
    # the scope. Leaving the binding in place made the name look loop-carried
    # to a LATER scope that reuses it (``for i in dace.map[...]`` twice, the
    # second body assigning ``i = 1``), which rolled that whole scope back to a
    # callback. Restoring what the name meant before the map also un-shadows
    # any outer binding it hid.
    for param, previous in shadowed.items():
        if previous is None:
            state.context.bindings.pop(param, None)
        else:
            state.context.bindings[param] = previous


def _parse_map_ranges(
    rng: ast.expr, location: ast.expr, state: LoweringState, dynamic_inputs: list[tn.DynScopeCopyNode]
) -> list[tuple]:
    """Parse the range of a ``dace.map[start:stop:step, ...]`` generator into inclusive-end symbolic ranges.

    :param rng: The generator's range, still an AST: evaluating the header
                (see :mod:`~dace.frontend.python.iterators`) leaves
                subscript indices unevaluated, precisely so that the symbolic
                and data-dependent bounds below survive to here.
    :param location: The header node, for error reporting.
    :param dynamic_inputs: Collects a :class:`~dace.sdfg.analysis.schedule_tree.treenodes.DynScopeCopyNode`
                           for every data-dependent bound encountered (see :func:`_dynamic_bound`).
    """
    dimensions = rng.elts if isinstance(rng, ast.Tuple) else [rng]
    ranges = []
    for dimension in dimensions:
        if not isinstance(dimension, ast.Slice):
            # A non-slice dimension (``dace.map[10]``) is an index, which the
            # classic frontend reads as the single-iteration range ``10:10:1``
            # (see ``newast.ProgramVisitor._parse_index_as_range``).
            index = _bound(dimension, None, state, dynamic_inputs)
            ranges.append((index, index, 1))
            continue
        start = _bound(dimension.lower, 0, state, dynamic_inputs)
        stop = _bound(dimension.upper, None, state, dynamic_inputs)
        step = _bound(dimension.step, 1, state, dynamic_inputs)
        if stop is None:
            raise state.context.unsupported("dace.map dimensions require an upper bound", location, "explicit-map")
        ranges.append((start, stop - 1, step))
    return ranges


def _bound(node, default, state: LoweringState, dynamic_inputs: list[tn.DynScopeCopyNode]):
    """
    Resolve a single ``dace.map`` range bound to a symbolic expression.

    A bound that reads a data container — a scalar name, a scalar structure
    member, or a scalar array element like ``A_row[i]`` (index expressions
    are canonical in place, not hoisted) — becomes a fresh dynamic-map-range
    symbol fed by a :class:`DynScopeCopyNode`: see :func:`_dynamic_bound`.
    Purely symbolic expressions (``i + 1``) resolve symbolically. Compound
    expressions that mix data reads with arithmetic (``tmp + 1``) have each
    read promoted first, by :func:`_promote_bound_reads`.
    """
    if node is None:
        return default
    # ``A.shape[0]`` as a bound is a compile-time value, not a data read: fold
    # it before anything resolves ``A.shape`` as the container ``A``.
    node = static_values.fold_descriptor_properties(node, state)
    if isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)):
        # An ANF temporary that HOLDS a compile-time value (``__anf0 =
        # ceiling(N / 32)``) is a symbolic bound, not a data-dependent one:
        # its materialized scalar is an artifact of hoisting the expression
        # out of the header, and reading it back at runtime would turn a
        # static range into a dynamic one.
        inferred = state.inference.infer(node)
        if inferred.kind == "symbolic":
            return inferred.value
        # May raise UnsupportedFeatureError (e.g. a data-dependent index
        # inside the bound itself), falling the whole loop back to a callback.
        access = resolve_access(node, state)
        if access is not None:
            return _dynamic_bound(node, access, state, dynamic_inputs)
    node = _fold_symbolic_temporaries(node, state)
    node = _promote_bound_reads(node, state, dynamic_inputs)
    node = resolve_symbol_names(node, state)
    try:
        return symbolic_expression(node)
    except Exception:
        # Not symbolizable (e.g. references a value only the interpreter
        # knows); the loop falls back to a callback.
        raise state.context.unsupported(
            f'Cannot parse loop bound "{astutils.unparse(node)}" symbolically', node, "dynamic-bound"
        )


def _fold_symbolic_temporaries(node: ast.expr, state: LoweringState, keep_fractions: bool = False) -> ast.expr:
    """
    Replace every name INSIDE a compound ``dace.map`` bound that stands for a
    compile-time symbolic value with that value.

    :func:`_bound` already does this for a bound that *is* such a name. But
    canonicalization also hoists PARTS of a bound: ``dace.map[0:M * N * K]``
    becomes ``__anf0 = M * N`` followed by the range ``0:2 * __anf0``, and there
    the temporary sits inside a ``BinOp``. Nothing then substitutes it, so
    :func:`~dace.symbolic.pystr_to_symbolic` turns ``__anf0`` into a free symbol
    that no container and no symbol declares. It survives into the finished
    SDFG, where ``SDFG.arglist`` looks it up in ``symbols`` and raises
    ``KeyError: '__anf0'``.

    A name that resolves to data is left alone -- :func:`_promote_bound_reads`
    runs next and turns it into a dynamic-map-range symbol, which is the correct
    treatment for a bound the program computes at run time.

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
            # A bound is a symbolic expression or an integer. A bool is neither
            # (Python makes it an integer, but nothing that reads a bound wants
            # ``True``), and a float would silently change the iteration space.
            if not symbolic.issymbolic(value):
                if not isinstance(value, numbers.Integral) or isinstance(value, (bool, numpy.bool_)):
                    return name_node
            try:
                # ``symstr``, not ``str``: sympy prints ``S1 // 2`` as its own
                # ``__int_floor(S1, 2)``, which is not Python surface syntax and
                # reaches the generated loop header verbatim.
                return ast.parse(symbolic.symstr(value), mode="eval").body
            except SyntaxError:
                # A value with no Python surface syntax: leave the name for the
                # ordinary paths to resolve or reject.
                return name_node

    return ast.fix_missing_locations(_Folder().visit(result))


def _promote_bound_reads(node: ast.expr, state: LoweringState, dynamic_inputs: list[tn.DynScopeCopyNode]) -> ast.expr:
    """
    Replace every data read inside a compound ``dace.map`` bound (``tmp + 1``,
    ``A_row[i] * 2``) with the dynamic-map-range symbol carrying its value.

    Without this the read survives into
    :func:`~dace.symbolic.pystr_to_symbolic`, which turns any identifier into a
    free symbol -- including a container's name, which nothing declares. The
    range then generated a loop over an undeclared variable, and the C++
    compiler was the first thing to notice.

    Reads that resolve to the same element share one symbol and one copy, so a
    bound like ``tmp:tmp + 1`` reads ``tmp`` once.
    """

    class _Promoter(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.expr:
            return self._promote(node)

        def visit_Attribute(self, node: ast.Attribute) -> ast.expr:
            return self._promote(node)

        def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
            return self._promote(node)

        def _promote(self, node: ast.expr) -> ast.expr:
            # Left whole, deliberately: a data read is promoted as one access,
            # never by descending into the index expression of a subscript.
            if state.inference.infer(node).kind == "symbolic":
                return node
            try:
                access = resolve_access(node, state)
            except UnsupportedFeatureError:
                return node
            if access is None:
                return node
            symbol = _dynamic_bound(node, access, state, dynamic_inputs)
            return ast.copy_location(ast.Name(id=symbol.name, ctx=ast.Load()), node)

    return _Promoter().visit(astutils.copy_tree(node))


def _dynamic_bound(
    node: ast.expr, access: DataAccess, state: LoweringState, dynamic_inputs: list[tn.DynScopeCopyNode]
) -> symbolic.symbol:
    """
    Turn a data-dependent ``dace.map`` bound (a scalar integer data access —
    a scalar container or a single array element like ``A_row[i]``) into a
    fresh symbol fed by a dynamic map-range input, recording a
    :class:`~dace.sdfg.analysis.schedule_tree.treenodes.DynScopeCopyNode`
    for the caller to emit right before the map scope.

    :raises UnsupportedFeatureError: If the access is not a single integer
        element (e.g. a whole array, a sub-range, or a floating-point
        scalar) -- those forms are not supported as dynamic map-range inputs.
    """
    if not access.is_scalar_access or access.descriptor.dtype not in dtypes.INTEGER_TYPES:
        raise state.context.unsupported(
            f'Data-dependent dace.map bound "{astutils.unparse(node)}" must be a scalar integer '
            f"element (got subset {access.subset} of {access.descriptor})",
            node,
            "dynamic-bound",
        )
    memlet = Memlet(data=access.container, subset=access.subset)
    # The same element read twice in one map header (``tmp:tmp + 1``) is one
    # value: reuse the symbol rather than copying it in again.
    for existing in dynamic_inputs:
        if existing.memlet.data == memlet.data and existing.memlet.subset == memlet.subset:
            return symbolic.symbol(existing.target, access.descriptor.dtype)
    symbol_name = state.context.fresh_name("__dyn")
    # A repository-only symbol: registered directly in the symbol table (which
    # *is* the tree root's symbol table), without a source-level name binding.
    state.context.symbols[symbol_name] = symbolic.symbol(symbol_name, access.descriptor.dtype)
    dynamic_inputs.append(tn.DynScopeCopyNode(target=symbol_name, memlet=memlet))
    return symbolic.symbol(symbol_name, access.descriptor.dtype)


def _known_types(state: LoweringState) -> dict[str, dtypes.typeclass]:
    """The types of all symbols and containers, which the bounds of loops and maps can refer to."""
    result = {name: symbol.dtype for name, symbol in state.context.symbols.items()}
    result.update({name: descriptor.dtype for name, descriptor in state.context.containers.items()})
    return result


def _reject_in_dataflow_scope(keyword: str, statement: ast.stmt, state: LoweringState) -> None:
    """
    Refuse ``break``/``continue`` whose nearest enclosing scope is a dataflow
    scope (``dace.map``, ``dace.consume``) rather than a loop.

    A map's iterations are independent and may run in any order or in
    parallel, so there is no "rest of the loop" to abandon. Emitted anyway,
    the node had no loop to bind to and was simply dropped: the map ran its
    full range, and every iteration the guard was meant to skip executed. That
    silently computes the wrong answer whenever the writes stay in bounds --
    the stable frontend rejects the same program.
    """
    scope = state.emitter.current_scope
    while scope is not None:
        if isinstance(scope, tn.LoopScope):
            return
        if isinstance(scope, tn.DataflowScope):
            construct = "dace.consume" if isinstance(scope, tn.ConsumeScope) else "dace.map"
            raise DaceSyntaxError(
                None,
                statement,
                f'"{keyword}" is not allowed inside a {construct} scope: its iterations are '
                f"independent and may run in parallel, so there is no sequential order to {keyword} out of. "
                'Use a sequential "for" loop, or guard the body with an "if" instead.',
            )
        scope = scope.parent


@rule(ast.Break)
def lower_break(statement: ast.Break, state: LoweringState) -> None:
    _reject_in_dataflow_scope("break", statement, state)
    loop_carried.emit_loop_exit(tn.BreakNode(), state)


@rule(ast.Continue)
def lower_continue(statement: ast.Continue, state: LoweringState) -> None:
    _reject_in_dataflow_scope("continue", statement, state)
    loop_carried.emit_loop_exit(tn.ContinueNode(), state)


@rule(ast.Pass)
def lower_pass(statement: ast.Pass, state: LoweringState) -> None:
    pass


@rule(cpa.NamedRegionStmt)
def lower_named_region(statement: cpa.NamedRegionStmt, state: LoweringState) -> None:
    """
    Lower ``with dace.named("label"):`` to a
    :class:`~...treenodes.NamedRegionScope`.

    The label groups statements without changing what they mean, so the body
    lowers into the scope exactly as it would outside one -- no binding scope
    of its own (Python's ``with`` introduces none either), and names assigned
    inside stay visible after it.
    """
    with state.emitter.scope(tn.NamedRegionScope(label=statement.label, children=[])):
        state.lower_body(statement.body)
