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
- ``interpreter-list`` — a list that the program modifies or shares, which is
  a Python object (see :mod:`dace.frontend.python.nextgen.semantics.list_ownership`),
- ``safety-net`` — an uncategorized error reaching the totality net in
  ``registry.lower_statement`` (highest bug suspicion),
- ``uncategorized`` — a fallback site with no assigned category yet.
"""

import ast

from dace.frontend.python.nextgen.canonical.cpa import OpaqueStmt
from dace.frontend.python.nextgen.canonical.name_flow import name_flow
from dace.frontend.python.nextgen.lowering.registry import LoweringState
from dace.sdfg.analysis.schedule_tree import treenodes as tn


def fallback_to_callback(
    statement: ast.stmt, state: LoweringState, reason: str | Exception, category: str | None = None
) -> None:
    """
    Runs a statement in the Python interpreter.

    :param reason: The reason, either as text or as the error that a mechanism raised.
    :param category: The category of the reason (see above), unless the error has one.
    """
    from dace.frontend.python.nextgen.lowering.rules.callbacks import lower_opaque

    resolved = getattr(reason, "category", None) or category or "uncategorized"
    reason_text = f"[{resolved}] {reason}"
    if isinstance(statement, ast.Return):
        _fallback_return(statement, state, reason_text)
        return
    flow = name_flow(statement)
    lower_opaque(OpaqueStmt(statement, reason_text, flow.reads, flow.writes), state)


def _fallback_return(statement: ast.Return, state: LoweringState, reason: str) -> None:
    """
    Computes the value of a ``return`` statement in the interpreter. The callback assigns it to the return containers,
    as it cannot return from the program itself.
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
        assign = ast.copy_location(
            ast.Assign(targets=[ast.Name(id=target_name, ctx=ast.Store())], value=value), statement
        )
        ast.fix_missing_locations(assign)
        flow = name_flow(assign)
        lower_opaque(OpaqueStmt(assign, reason, flow.reads, flow.writes), state)
        names.append(state.context.resolve(target_name).container)
    state.context.return_names.extend(names)
    state.emitter.emit(tn.ReturnNode(values=names))
