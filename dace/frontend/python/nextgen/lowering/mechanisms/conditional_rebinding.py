# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Loops that may not assign a new array to a name, although they contain such an assignment.

A name that a loop assigns (``x = A`` before ``for i in range(n): x = x + 1``) gets a container of its own, which receives
a copy of the previous array before the loop. If the loop does not run, or stops before the assignment, the name refers
to the original array in Python. This makes a difference if the program modifies the array afterwards, by this name or
another one. In this case, the program remembers whether the assignment ran, and the name refers to the original array
otherwise::

    original, assigned = x, False
    for i in range(n):
        x = x + 1
        assigned = True
    if not assigned:
        x = original
"""

import ast
import copy

from dace import data
from dace.frontend.python.nextgen.canonical import cpa
from dace.frontend.python.nextgen.canonical.effects import MODIFYING_METHODS
from dace.frontend.python.nextgen.canonical.name_flow import name_flow
from dace.frontend.python.nextgen.lowering.registry import LoweringState
from dace.frontend.python.nextgen.semantics.liveness import inherit_liveness

#: Expressions that always create a new array
_NEW_VALUES = (ast.BinOp, ast.UnaryOp, ast.Compare, ast.BoolOp, ast.Constant)


def track_assignments(loop: ast.For | ast.While, state: LoweringState) -> list[ast.stmt] | None:
    """
    Adds the statements above to a loop.

    :param loop: The loop, which is not modified.
    :param state: The lowering state before the loop.
    :return: The statements that replace the loop, or None if it can stay as it is.
    """
    names = [] if hasattr(loop, "tracks_assignments") else _names_to_track(loop, state)
    if not names:
        return None
    known = getattr(loop, "tracked", None)  # Loops around this one may be lowered repeatedly, and remember its types
    if known is not None and known[0] == names:
        return known[1]
    before, after, flags = [], [], {}
    for name in names:
        original, flags[name] = (state.context.fresh_name(f"__{prefix}_{name}_") for prefix in ("original", "assigned"))
        before += ast.parse(f"{original} = {name}\n{flags[name]} = False").body
        after += ast.parse(f"if not {flags[name]}:\n    {name} = {original}").body
    result = ast.copy_location(type(loop)(**{field: getattr(loop, field) for field in loop._fields}), loop)
    result.body, result.orelse = _with_flags(loop.body, flags), _with_flags(loop.orelse, flags)
    inherit_liveness(result, loop)
    result.tracks_assignments = True
    generated = set(flags.values()) | {statement.targets[0].id for statement in before}
    for attribute in ("live_after", "live_in_next_iteration"):
        if getattr(result, attribute, None) is not None:
            setattr(result, attribute, getattr(result, attribute) | generated)
    statements = [*before, result, *after]
    for statement in (*before, *after):
        for node in ast.walk(statement):
            ast.copy_location(node, loop)
    loop.tracked = names, statements
    return statements


def _names_to_track(loop: ast.For | ast.While, state: LoweringState) -> list[str]:
    """The names that may refer to the same array as before the loop, if the program modifies this array afterwards."""
    context, following = state.context, getattr(loop, "followed_by", None)
    is_map = isinstance(loop, ast.For) and cpa.is_dace_map_iterator(loop.iter, context.globals)
    if following is None or is_map or state.emitter.in_dataflow_scope:
        return []
    result, changed = [], None
    assigned = _assigned_names([*loop.body, *loop.orelse]) - _always_assigned(loop, state)
    for name in sorted(assigned & context.bindings.keys()):
        container = context.bindings[name].container
        if container is None or not isinstance(context.containers[container], data.Array):
            continue
        if not context.is_captured(name):  # Nothing else can notice that the program modifies another array
            continue
        changed = changed if changed is not None else _changed_names(following, state)
        roots = context.aliases.roots(container)
        others = [context.bindings[each].container for each in changed - {name} if each in context.bindings]
        if name in changed or any(not roots.isdisjoint(context.aliases.roots(each)) for each in others if each):
            result.append(name)
    return result


def _updates_in_place(statement: ast.stmt) -> bool:
    from dace.frontend.python.nextgen.lowering.rules.assign import _updates_in_place  # Avoid import loop

    return isinstance(statement, ast.Assign) and _updates_in_place(statement)


def _assigned_names(body: list[ast.stmt]) -> set[str]:
    """The names to which statements assign another object."""
    result: set[str] = set()
    for statement in body:
        nested = [*(getattr(statement, "body", None) or ()), *(getattr(statement, "orelse", None) or ())]
        if nested:
            result |= _assigned_names(nested)
        elif not _updates_in_place(statement):
            result |= name_flow(statement).bound
    return result


def _always_assigned(loop: ast.For | ast.While, state: LoweringState) -> set[str]:
    """The names that a loop certainly assigns: its range is not empty, and nothing leaves it before the assignment."""
    arguments = loop.iter.args if isinstance(loop, ast.For) and isinstance(loop.iter, ast.Call) else ()
    values = [each.value if isinstance(each, ast.Constant) else None for each in arguments]
    if (
        not values
        or not all(isinstance(each, int) for each in values)
        or not cpa.is_range_iterator(loop.iter, state.context.globals)
    ):
        return set()
    if len(range(*values)) == 0:
        return set()
    result: set[str] = set()
    for statement in loop.body:
        if any(isinstance(node, (ast.Break, ast.Continue)) for node in ast.walk(statement)):
            break
        if isinstance(statement, ast.Assign):
            result |= _assigned_names([statement])
    return result


def _changed_names(statements: tuple[ast.stmt, ...], state: LoweringState) -> set[str]:
    """
    The names whose array statements may modify, by any name. This includes all arrays that are passed to functions that
    are not known to only read them, and those that an inlined function returns to its caller.
    """
    from dace.frontend.python.nextgen.lowering.rules.callbacks import _is_readonly_call  # Avoid import loop

    result: set[str] = set()
    aliases: list[tuple[set[str], set[str]]] = []  # Names that may refer to the array of another name
    originals = [each for statement in statements for each in getattr(statement, "originals", [statement])]
    for node in (node for statement in originals for node in ast.walk(statement)):
        if isinstance(node, ast.Call):
            is_method = isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
            method = node.func if is_method else None
            binding = state.context.bindings.get(method.value.id) if method is not None else None
            if binding is not None and binding.kind == "container":
                if method.attr in MODIFYING_METHODS:
                    result.add(method.value.id)
            elif not _is_readonly_call(node, state):
                result |= name_flow([*node.args, *(each.value for each in node.keywords)]).reads
        elif isinstance(node, ast.Return) and node.value is not None and state.context.return_prefix:
            result |= name_flow(node.value).reads
        elif isinstance(node, ast.stmt):
            if not isinstance(node, (ast.For, ast.While, ast.If)):
                result |= name_flow(node).modified
            if isinstance(node, ast.AugAssign) or _updates_in_place(node):
                result |= name_flow(node).bound
            elif isinstance(node, ast.Assign) and not isinstance(node.value, _NEW_VALUES):
                aliases.append((name_flow(node.targets).bound, name_flow(node.value).reads))
    count = -1
    while len(result) > count:
        count = len(result)
        for names, sources in aliases:
            if not names.isdisjoint(result):
                result |= sources
    return result


def _with_flags(body: list[ast.stmt], flags: dict[str, str]) -> list[ast.stmt]:
    """Sets the flag of a name after each statement that assigns the name."""
    result = []
    for statement in body:
        assigned = _assigned_names([statement]) & flags.keys()
        nested = [field for field in ("body", "orelse") if isinstance(getattr(statement, field, None), list)]
        if assigned and nested:
            copied = copy.copy(statement)
            for field in nested:
                setattr(copied, field, _with_flags(getattr(statement, field), flags))
            result.append(copied)
            continue
        result.append(statement)
        for name in sorted(assigned):
            flag = ast.parse(f"{flags[name]} = True").body[0]
            for node in ast.walk(flag):
                ast.copy_location(node, statement)
            result.append(flag)
    return result
