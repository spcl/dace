# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Runs statements that have no native form in the Python interpreter.

No statement is rejected because a mechanism for it is missing. Each callback records the reason, which begins with a
category in brackets, so that reports can group callbacks by their cause:

- ``detected-callback`` — the callee was already wrapped as a Python callback
  by preprocessing (intended interpreter work, mirrored in the classic
  frontend's ``callback_mapping``),
- ``rebound-value`` — an attribute or global variable that a called function may
  have assigned (see :mod:`dace.frontend.python.rebound_values`),
- ``unknown-call:<qualname>`` — a call with no lowering (the
  missing-replacements worklist),
- ``opaque-syntax:<stmt-type>`` — statement outside the CPA subset (marked
  during canonicalization),
- ``pyobject-propagation`` — a consumed operand/callee is an opaque Python
  object produced by an earlier callback,
- ``inline-fallback:<subreason>`` — a nested ``@dace.program`` call that
  could not be inlined,
- ``memlet-parse`` / ``indirect-memlet`` — explicit-tasklet memlet gaps,
- ``data-dependent-subscript``, ``dynamic-bound``, ``broadcast``,
  ``explicit-map``, ``explicit-consume``, ``join-merge``, ``loop-stability``,
  ``type-inference``, ``undefined-name``, ``static-sequence``, ``ufunc``,
  ``array-creation``, ``reduction``, ``reference-set``, ``structure-member``,
  ``assign-target``, ``reshape`` — per-feature semantic gaps,
- ``internal-error`` — an exception that is a bug in the frontend. With the
  configuration entry ``frontend.strict_fallback``, it is raised instead,
- ``safety-net`` — an uncategorized error reaching the totality net in
  ``registry.lower_statement`` (high bug suspicion),
- ``uncategorized`` — a fallback site with no assigned category yet.
"""

import ast
from types import SimpleNamespace

from dace import data, dtypes, symbolic
from dace.frontend.python import astutils
from dace.frontend.python.nextgen.canonical.cpa import OpaqueStmt
from dace.frontend.python.nextgen.canonical.exits import extract_exits, leaves_statement
from dace.frontend.python.nextgen.canonical.name_flow import name_flow
from dace.frontend.python.nextgen.common import UnsupportedFeatureError
from dace.frontend.python.nextgen.lowering.registry import LoweringState
from dace.sdfg.analysis.schedule_tree import treenodes as tn


def fallback_to_callback(
    statement: ast.stmt,
    state: LoweringState,
    reason: str | Exception,
    category: str | None = None,
    results: dict[str, data.Data] | None = None,
) -> None:
    """
    Runs a statement in the Python interpreter. Statements that were lowered in part should use
    :meth:`~.registry.LoweringState.attempt` instead, which calls this function.

    :param reason: The reason, either as text or as the error that a mechanism raised.
    :param category: The category of the reason (see above), unless the error has one.
    :param results: The descriptors of assigned names and return values that are known (``__return``).
    :raises UnsupportedFeatureError: If the interpreter cannot run the statement on its own, for example because it uses
        a value that only exists at compile time. A surrounding statement can still become a callback.
    """
    from dace.frontend.python.nextgen.lowering.rules.assign import apply_annotation_hint
    from dace.frontend.python.nextgen.lowering.rules.callbacks import lower_opaque

    if isinstance(statement, OpaqueStmt):  # The callback itself failed
        if isinstance(reason, Exception):
            raise reason
        raise UnsupportedFeatureError(reason, state.context.filename, statement, category)

    resolved = getattr(reason, "category", None) or category or "uncategorized"
    reason_text = f"[{resolved}] {reason}"
    results = {name: known for name, known in (results or {}).items() if _is_result(name, known, state)}
    if isinstance(statement, ast.Return):
        _fallback_return(statement, state, reason_text, results)
        return
    if leaves_statement(statement):
        _fallback_with_exits(statement, state, reason_text, results)
        return
    if isinstance(statement, ast.Assign) and isinstance(statement.targets[0], ast.Name):
        apply_annotation_hint(statement.targets[0].id, statement, state)
    for name in results.keys() & name_flow(statement).bound:
        statement = _assign_new_container(name, results[name], statement, state)
    flow = name_flow(statement)
    lower_opaque(OpaqueStmt(statement, reason_text, flow.reads, flow.writes), state)


def _is_result(name: str, descriptor: data.Data, state: LoweringState) -> bool:
    """
    Whether a container can store a result: its size does not depend on code that was discarded, and its type comes
    from the statement or a declaration. The type of another ``return`` statement may not fit.
    """
    if isinstance(descriptor.dtype, dtypes.pyobject):
        return False
    container = f"{state.context.return_prefix}{name}"
    if name.startswith("__return") and container in state.context.untyped_returns:
        if state.context.containers[container].dtype == descriptor.dtype:
            return False
    return all(
        not isinstance(symbol, symbolic.UndefinedSymbol) and symbol.name in state.context.symbols
        for symbol in descriptor.free_symbols
    )


def _assign_new_container(
    name: str, descriptor: data.Data, statement: ast.stmt, state: LoweringState
) -> ast.stmt:
    """
    Binds the target of an assignment to a new container of a known type.

    :return: The statement, which reads the previous value of the name by another name.
    """
    previous = state.context.resolve(name)
    if previous is not None and name in name_flow(statement).reads:
        old_name = state.context.fresh_name(f"__previous_{name}")
        state.context.bindings[old_name] = previous
        statement = astutils.copy_tree(statement)
        statement.value = astutils.ASTFindReplace({name: ast.Name(old_name, ast.Load())}).visit(statement.value)
    state.context.bind(name, state.context.add_container(name, descriptor))
    return statement


def _fallback_with_exits(
    statement: ast.stmt, state: LoweringState, reason: str, results: dict[str, data.Data]
) -> None:
    """
    Runs a statement that contains ``return``, or leaves a loop around it. The callback stores what to do, and the
    program does it afterwards (see :mod:`~dace.frontend.python.nextgen.canonical.exits`).
    """
    from dace.frontend.python.nextgen.lowering.rules.callbacks import lower_opaque

    # Canonicalization uses the same prefixes for names that may not exist yet
    names = SimpleNamespace(fresh_name=lambda prefix: state.context.fresh_name(f"{prefix}_fallback"))
    before, after = extract_exits(statement, names)
    returned = [node.value for node in ast.walk(ast.Module(after, [])) if isinstance(node, ast.Return)]
    if returned and returned[0] is not None:
        is_tuple = isinstance(returned[0], ast.Tuple)
        values = {
            each.id: f"__return_{i}" if is_tuple else "__return"
            for i, each in enumerate(returned[0].elts if is_tuple else returned)
        }
        for node in ast.walk(ast.Module(before, [])):
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in values:
                name = values[node.targets[0].id]
                descriptor = results.get(name)
                if descriptor is not None:
                    # Programs return numbers as arrays with one element
                    is_scalar = tuple(descriptor.shape) == (1,)
                    node.annotation = ast.Constant(data.Scalar(descriptor.dtype) if is_scalar else descriptor)
    flow = name_flow(before)
    lower_opaque(OpaqueStmt(statement, reason, flow.reads, flow.writes, originals=before), state)
    state.lower_body(after)


def _fallback_return(
    statement: ast.Return, state: LoweringState, reason: str, results: dict[str, data.Data]
) -> None:
    """
    Computes the value of a ``return`` statement in the interpreter. The callback assigns it to the return containers,
    as it cannot return from the program itself.

    :param results: The descriptors of the return containers that are known.
    """
    from dace.frontend.python.nextgen.lowering.rules.callbacks import lower_opaque

    if statement.value is None:
        state.emitter.emit(tn.ReturnNode())
        return

    prefix = state.context.return_prefix
    # Tuple-ness follows the returned expression's syntax, as in ``rules.returns``
    is_tuple = isinstance(statement.value, (ast.Tuple, ast.List))
    values = statement.value.elts if is_tuple else [statement.value]
    names: list[str] = []
    for index, value in enumerate(values):
        base_name = f"__return_{index}" if is_tuple else "__return"
        target_name = f"{prefix}{base_name}"
        if base_name in results:
            if target_name not in state.context.containers:
                state.context.add_container(target_name, results[base_name], transient=bool(prefix))
            state.context.bind(target_name, target_name)
        assign = ast.copy_location(
            ast.Assign(targets=[ast.Name(id=target_name, ctx=ast.Store())], value=value), statement
        )
        ast.fix_missing_locations(assign)
        flow = name_flow(assign)
        lower_opaque(OpaqueStmt(assign, reason, flow.reads, flow.writes), state)
        names.append(state.context.resolve(target_name).container)
    state.context.return_names.extend(names)
    state.emitter.emit(tn.ReturnNode(values=names))
