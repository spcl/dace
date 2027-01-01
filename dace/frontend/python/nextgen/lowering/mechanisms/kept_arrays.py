# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Arrays of the program that Python functions may keep a reference to.

DaCe allocates local arrays, and functions in callbacks receive views of them. If nothing is known about a function, it
may keep a view, and use it when it is called again or after the program returned. Python programs create a new array
with every assignment, so the kept array must not change if the program assigns a new array to the same name, but it must
change if the program modifies the array. This has several consequences:

- An assignment does not use the memory of an array that a function received (``ProgramContext.is_captured``).
- A loop that creates an array in each iteration uses the same memory every time, so it runs in the interpreter if a
  function receives this array (see :mod:`.loop_carried`).
- A function must receive the array of the program and not the object that another function returned, so the calls of the
  two functions are not combined (see :func:`~..rules.callbacks._merge`).
- Changes of the array are not dead, even if nothing in the program reads them (see :func:`connect_kept_arrays`).
- An array of a map iteration keeps memory of its own if a transformation turns the map into a loop (see
  :func:`allocate_in_map_iterations`).

Each of them is reported with a :class:`~dace.frontend.python.common.KeptArrayWarning`, which contains all consequences
of one call for one array.
"""

import ast
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

from dace import data, dtypes
from dace.codegen import shared_arrays
from dace.config import Config
from dace.frontend.python.nextgen.canonical.name_flow import name_flow
from dace.frontend.python.nextgen.common import UnsupportedFeatureError
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.sdfg.analysis.schedule_tree.passes.common import names_read, names_written
from dace.sdfg.sdfg import SDFG
from dace.sdfg.state import SDFGState

#: Methods of the containers of Python that store their arguments
_STORING_METHODS = frozenset(
    {"add", "append", "appendleft", "extend", "extendleft", "insert", "setdefault", "update", "__setitem__"}
)


@dataclass(frozen=True)
class KeptArray:
    """An array that Python may refer to after a call."""

    function: str | None  #: The function as the program calls it, or None if a statement stores the array
    array: str  #: The array as the program calls it
    filename: str
    line: int
    code: str
    caller: str | None = None  #: The called program that contains the call, if it has an SDFG of its own
    #: The function that the program calls, if this function is a part of the compiled program and only the method of a
    #: list or another container (``values.append``) runs in Python, which always stores the array
    stored_by: str | None = None

    def message(self, consequences: Iterable[str]) -> str:
        """The warning about everything that the call causes."""
        if self.stored_by is not None:
            subject = (
                f'"{self.function}" in the function "{self.stored_by}" stores the array "{self.array}", which DaCe '
            )
            subject += "manages"
        elif self.function is None:
            subject = f'Python may keep the array "{self.array}", which DaCe manages'
        else:
            caller = f', which "{self.caller}" calls,' if self.caller is not None else ""
            subject = f'The function "{self.function}"{caller} may keep the array "{self.array}", which DaCe manages'
        text = f'Performance warning: {subject}\n  in File "{self.filename}", line {self.line}\n  code: {self.code}\n'
        text += "Consequences:\n" + "".join(f"  - {each}\n" for each in dict.fromkeys(consequences))
        if self.stored_by is not None:
            return text + (
                "To avoid this, store the values in an array instead of a Python object. Otherwise, store a copy in "
                f'"{self.stored_by}", and place the decorator @dace.readonly on this function, as it does not keep its '
                "arguments then."
            )
        if self.function is None:
            return text + "To avoid this, store the values in an array instead of a Python object."
        return text + (
            f'If "{self.function}" neither modifies nor keeps its arguments, avoid this as follows:\n'
            "  1. Place the decorator @dace.readonly on the function, if you can change it.\n"
            f"  2. Otherwise, write dace.readonly({self.function})(...) instead of {self.function}(...) in the program.\n"
            "  3. If no function in Python keeps an array, set the configuration entry "
            '"frontend.callbacks_may_keep_arrays" to False.'
        )


class KeptArrayError(UnsupportedFeatureError):
    """Raised for code that cannot be compiled because Python may keep an array."""

    def __init__(
        self, message: str, filename: str | None, node: ast.AST, category: str, kept: Iterable[KeptArray], detail: str
    ) -> None:
        """
        :param kept: The calls that are responsible.
        :param detail: Why the code cannot be compiled, as the end of a sentence.
        """
        super().__init__(message, filename, node, category)
        self.kept = tuple(kept)
        self.detail = detail


def responsible_error(error: BaseException | None) -> KeptArrayError | None:
    """The :class:`KeptArrayError` that caused an exception, if any."""
    visited: set[int] = set()
    while error is not None and id(error) not in visited:
        if isinstance(error, KeptArrayError):
            return error
        visited.add(id(error))
        error = error.__cause__
    return None


def report_fallback(statement: ast.stmt, reason: Any, state: Any) -> None:
    """Reports that a statement runs in the interpreter, if this is because Python may keep an array."""
    error = responsible_error(reason) if isinstance(reason, BaseException) else None
    if error is None:
        return
    line = getattr(statement, "lineno", 0)
    if isinstance(statement, (ast.For, ast.While)):
        subject = f"the whole loop at line {line}"
    elif error is not reason:
        subject = f"the whole function that line {line} calls"
    else:
        subject = f"the whole statement at line {line}"
    for each in error.kept:
        state.emitter.report_kept(each, f"{subject} runs in the Python interpreter, because {error.detail}")


def describe(name: str, calls: list[ast.Call], statement: ast.stmt, state: Any) -> KeptArray:
    """
    Describes who may keep an array that a callback receives.

    :param name: The name of the array in the statement.
    :param calls: The calls in the statement of functions that may keep their arguments.
    :param statement: The statement.
    """
    from dace.frontend.python.nextgen.provenance import describe_statement

    context = state.context
    functions = context.inline_stack
    filename = functions[-1].__code__.co_filename if functions else context.filename
    direct = [call for call in calls if name in name_flow([*call.args, *(each.value for each in call.keywords)]).reads]
    call = next(iter(direct or calls), None)
    if call is not None and isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
        if context.sequences.is_list(call.func.value.id):  # ``values.append(x)`` always stores the array
            statement, call = ast.copy_location(ast.Expr(call), call), None
    code = describe_statement(ast.Expr(call) if call is not None else statement, context.expression_sources)
    line = getattr(call, "lineno", None) or getattr(statement, "lineno", 0)
    function = context.describe_expression(call.func) if call is not None else None
    stored_by = None
    if call is not None and _stores_arguments(call, state):
        stored_by, function = (functions[-1].__name__, function) if functions else (None, None)
    return KeptArray(function, context.describe_expression(name), filename, line, code, stored_by=stored_by)


def _stores_arguments(call: ast.Call, state: Any) -> bool:
    """Whether a call is known to store its arguments in a container of Python, such as ``values.append(x)``."""
    from dace.frontend.python.nextgen.lowering.rules.callbacks import _global_value  # Avoid import loop

    function = _global_value(call.func.id, state) if isinstance(call.func, ast.Name) else None
    if function is None:
        _, function = state.inference.calls.resolve_callee(call.func)
    owner = getattr(function, "__self__", None)
    return isinstance(owner, (list, dict, set, deque)) and function.__name__ in _STORING_METHODS


def kept_by_nested_sdfg(sdfg: Any) -> tuple[dict[str, str], str | None]:
    """
    Finds the arrays that functions in the callbacks of a called SDFG may keep.

    :return: The arguments of the SDFG and the functions that receive them, and a function that receives an array that the
        SDFG allocates itself, if any.
    """
    arguments: dict[str, str] = {}
    internal: str | None = None
    for each in sdfg.all_sdfgs_recursive():
        for state in each.states():
            for node in state.nodes():
                if not isinstance(node, nodes.Tasklet) or not node.calls_callback(each):
                    continue
                calls = [
                    call
                    for statement in node.code.code
                    if node.language == dtypes.Language.Python
                    for call in ast.walk(statement)
                    if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                    if isinstance(each.symbols.get(call.func.id), dtypes.callback)
                ]
                passed = {arg.id for call in calls for arg in call.args if isinstance(arg, ast.Name)}
                # Functions that are known not to keep an array do not modify it either
                modified = {edge.data.data for edge in state.out_edges(node)}
                for edge in state.in_edges(node):
                    name = edge.data.data
                    if edge.dst_conn not in passed or name not in modified:
                        continue
                    function = _called_function(sdfg, calls[0].func.id)
                    for owner, root in _owners(each, state, name):
                        if owner is sdfg and not owner.arrays[root].transient:
                            arguments.setdefault(root, function)
                        elif owner.arrays[root].transient:
                            internal = internal or function
    return arguments, internal


def _owners(sdfg: Any, state: Any, name: str) -> list[tuple[Any, str]]:
    """The SDFGs and names of the arrays that a name in a nested SDFG can refer to."""
    pending, visited, result = [(sdfg, name)], set(), []
    while pending:
        owner, name = pending.pop()
        if (owner, name) in visited or name not in owner.arrays:
            continue
        visited.add((owner, name))
        descriptor = owner.arrays[name]
        if isinstance(descriptor, (data.View, data.Reference)) and descriptor.transient:
            for each in owner.states():
                for node in each.data_nodes():
                    if node.data == name:
                        edges = each.in_edges(node) + each.out_edges(node)
                        others = [other for edge in edges for other in (edge.src, edge.dst) if other is not node]
                        pending += [(owner, other.data) for other in others if isinstance(other, nodes.AccessNode)]
        elif not descriptor.transient and owner.parent_nsdfg_node is not None:
            node, parent = owner.parent_nsdfg_node, owner.parent
            edges = [edge for edge in parent.in_edges(node) if edge.dst_conn == name]
            edges += [edge for edge in parent.out_edges(node) if edge.src_conn == name]
            pending += [(owner.parent_sdfg, edge.data.data) for edge in edges]
        elif isinstance(descriptor, data.Array) and not isinstance(descriptor.dtype, dtypes.pyobject):
            result.append((owner, name))
    return result


def _called_function(sdfg: Any, callback: str) -> str:
    """The function that the code of a callback calls, or the name of the callback if it is not known."""
    try:
        tree = ast.parse(sdfg.callback_sources[callback])
    except (KeyError, SyntaxError):
        return sdfg.callback_mapping.get(callback, callback)
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    called = next((call for call in calls if call.args or call.keywords), None)
    return callback if called is None else sdfg.callback_mapping.get(ast.unparse(called.func), ast.unparse(called.func))


def connect_kept_arrays(root: tn.ScheduleTreeRoot, state: Any) -> None:
    """
    Adds an access of each array that Python may still refer to where the program is done with it. Simplification would
    otherwise remove the last changes of the array, if nothing in the program reads them.

    :param root: The complete schedule tree, which is modified in place.
    :param state: The lowering state.
    """
    aliases = state.context.aliases
    received = {
        name
        for name in aliases.received | aliases.escaped
        if name in root.containers and root.containers[name].transient and type(root.containers[name]) is data.Array
        if not isinstance(root.containers[name].dtype, dtypes.pyobject)
    }
    if not received:
        return
    order = {id(node): i for i, node in enumerate(root.preorder_traversal())}
    by_name: dict[str, set[str]] = {}

    def arrays(names: set[str]) -> set[str]:
        for name in names - by_name.keys():
            is_known = name in root.containers
            by_name[name] = set(aliases.roots(name)) & received if is_known else set()
        return set().union(*(by_name[name] for name in names)) if names else set()

    callbacks: dict[str, list[tn.ScheduleTreeNode]] = {}
    accesses: dict[str, list[tn.ScheduleTreeNode]] = {}
    written: dict[str, list[tn.ScheduleTreeNode]] = {}
    for node in root.preorder_traversal():
        if node is root:
            continue
        writes = arrays(names_written(node))
        for name in writes | arrays(names_read(node)):
            accesses.setdefault(name, []).append(node)
        if isinstance(node, (tn.PythonCallbackNode, tn.SDFGCallNode)):
            names = node.input_names if isinstance(node, tn.PythonCallbackNode) else node.call.arguments.values()
            for name in arrays(set(names)):
                callbacks.setdefault(name, []).append(node)
        elif not isinstance(node, tn.AllocNode):
            for name in writes:
                written.setdefault(name, []).append(node)

    if Config.get_bool("frontend", "conservative_callbacks"):
        nodes_with_callbacks = [node for node in root.preorder_traversal() if isinstance(node, tn.PythonCallbackNode)]
        for name, receiving in sorted(callbacks.items()):
            if all(any(node is each for each in receiving) for node in nodes_with_callbacks):
                continue
            for kept in aliases.receivers.get(name, ()):
                state.emitter.report_kept(
                    kept,
                    f'the program assumes that all other functions in Python can access "{kept.array}" as well, which '
                    'prevents optimizations around their calls (see "frontend.conservative_callbacks")',
                )

    insertions: dict[int, tuple[tn.ScheduleTreeScope, tn.ScheduleTreeNode | None, list[str]]] = {}
    for name in sorted(callbacks.keys() & written.keys()):
        first = callbacks[name][0]
        if not any(order[id(node)] > order[id(first)] or _in_same_loop(node, first) for node in written[name]):
            continue
        scope = _common_scope(accesses[name])
        for kept in aliases.receivers.get(name, ()):
            state.emitter.report_kept(
                kept, f'later changes of "{kept.array}" are always computed, even if the program does not use them'
            )
        points = [
            node
            for node in scope.preorder_traversal()
            if isinstance(node, (tn.ReturnNode, tn.BreakNode, tn.ContinueNode, tn.RaiseNode))
            and order[id(node)] > order[id(first)]
            and not _in_other_branch(node, first)
        ]
        last = scope.children[-1]
        for point in points:
            insertions.setdefault(id(point), (point.parent, point, []))[2].append(name)
        if not any(last is point for point in points):
            insertions.setdefault(id(scope), (scope, None, []))[2].append(name)
    for scope, point, names in insertions.values():
        node = _access(names, root)
        node.parent = scope
        position = next((i for i, each in enumerate(scope.children) if each is point), len(scope.children))
        scope.children.insert(position, node)


def allocate_kept_arrays(root: tn.ScheduleTreeRoot, state: Any) -> None:
    """
    Allocates persistent arrays in each call if Python may still refer to them after the program returned. The next call
    would otherwise overwrite them.

    :param root: The complete schedule tree, which is modified in place.
    :param state: The lowering state.
    """
    aliases = state.context.aliases
    returned = [name for name in aliases.references if name in root.containers and _is_returned_object(name, root)]
    kept = aliases.received.union(aliases.escaped, *(aliases.roots(name) for name in returned))
    for name in sorted(kept & root.containers.keys()):
        descriptor = root.containers[name]
        if not descriptor.transient or descriptor.lifetime != dtypes.AllocationLifetime.Persistent:
            continue
        descriptor.lifetime = dtypes.AllocationLifetime.Automatic
        for receiver in aliases.receivers.get(name, ()):
            state.emitter.report_kept(
                receiver, f'"{receiver.array}" is allocated in each call of the program, although it is persistent'
            )


def allocate_in_map_iterations(sdfg: SDFG) -> None:
    """
    Requests memory of its own in every iteration of a map for the arrays of the iteration that Python functions receive.
    Such an array belongs to the nested SDFG of the map. If a transformation removes the map or turns it into a loop, the
    array moves to the surrounding SDFG, where one allocation would serve all iterations.

    :param sdfg: The SDFG of the program, which is modified in place.
    """
    in_maps = [
        each
        for each in sdfg.all_sdfgs_recursive()
        if each.parent_nsdfg_node is not None
        and any(isinstance(stype, dtypes.callback) for stype in each.symbols.values())
        and each.parent.entry_node(each.parent_nsdfg_node) is not None
    ]
    if not in_maps:
        return
    for owner, name in shared_arrays.find_shared_arrays(sdfg):
        if not any(owner is each for each in in_maps) or not owner.arrays[name].lifetime.is_automatic:
            continue
        # The nested SDFG is the innermost region around all uses if a state outside of loops and branches uses the array
        states = (block for block in owner.nodes() if isinstance(block, SDFGState))
        if any(node.data == name for state in states for node in state.data_nodes()):
            owner.arrays[name].lifetime = dtypes.AllocationLifetime.Region(levels_up=0)


def _is_returned_object(name: str, root: tn.ScheduleTreeRoot) -> bool:
    """Whether a container with a Python object is copied to a result of the program."""
    return isinstance(root.containers[name].dtype, dtypes.pyobject) and any(
        isinstance(node, tn.CopyNode) and node.memlet.data == name and node.target.startswith("__return")
        for node in root.preorder_traversal()
    )


def _access(names: list[str], root: tn.ScheduleTreeRoot) -> tn.TaskletNode:
    """A node without code that reads arrays, which transformations do not remove."""
    connectors = {f"__in_{name}": dtypes.pointer(root.containers[name].dtype) for name in names}
    code = "/* Python may refer to these arrays */"
    tasklet = nodes.Tasklet("keep_for_python", connectors, {}, code, dtypes.Language.CPP, side_effects=True)
    memlets = {f"__in_{name}": Memlet.from_array(name, root.containers[name]) for name in names}
    return tn.TaskletNode(node=tasklet, in_memlets=memlets, out_memlets={})


def _scopes(node: tn.ScheduleTreeNode) -> Iterator[tn.ScheduleTreeScope]:
    """The scopes around a node, starting with the innermost one."""
    scope = node.parent
    while scope is not None:
        yield scope
        scope = scope.parent


def _common_scope(accesses: list[tn.ScheduleTreeNode]) -> tn.ScheduleTreeScope:
    """The innermost scope that contains all of the given nodes."""
    common = list(_scopes(accesses[0]))
    for node in accesses[1:]:
        around = {id(scope) for scope in _scopes(node)}
        common = [scope for scope in common if id(scope) in around]
    return common[0]


def _in_same_loop(first: tn.ScheduleTreeNode, second: tn.ScheduleTreeNode) -> bool:
    loops = {id(scope) for scope in _scopes(first) if isinstance(scope, tn.LoopScope)}
    return any(id(scope) in loops for scope in _scopes(second))


def _in_other_branch(node: tn.ScheduleTreeNode, first: tn.ScheduleTreeNode) -> bool:
    """Whether two nodes are in different branches of the same ``if`` statement."""
    branches = (tn.IfScope, tn.ElifScope, tn.ElseScope)
    around = {id(scope.parent): scope for scope in _scopes(first) if isinstance(scope, branches)}
    for scope in _scopes(node):
        other = around.get(id(scope.parent)) if isinstance(scope, branches) else None
        if other is None or other is scope:
            continue
        siblings = scope.parent.children
        positions = sorted(i for i, each in enumerate(siblings) if each is scope or each is other)
        if not any(isinstance(each, tn.IfScope) for each in siblings[positions[0] + 1 : positions[1] + 1]):
            return True
    return False
