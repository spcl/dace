# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Helpers shared by the schedule-tree passes: what nodes read and write, cloning, loop headers."""

import ast
import copy
from collections.abc import Callable, Iterable

import sympy

from dace import data, dtypes, symbolic, utils
from dace.frontend.python import astutils
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg.analysis.intervals import Interval
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.analysis.iteration_space import (
    IterationSpace,
    Repository,
    loop_iteration_space,
    map_iteration_space,
    reduced_loop_header,
    reduced_map_range,
)


def memlets_of(node: tn.ScheduleTreeNode, attr: str) -> list:
    memlets = getattr(node, attr, None)
    if memlets is None:
        return []
    if isinstance(memlets, Memlet):
        return [memlets]
    return list(memlets.values()) if isinstance(memlets, dict) else list(memlets)


def names_read(node: tn.ScheduleTreeNode) -> set[str]:
    """Symbol and container names a single tree node reads (not those of its children)."""
    read: set[str] = set()
    for memlet in memlets_of(node, "in_memlets") + memlets_of(node, "memlet"):
        read |= memlet.free_symbols | {memlet.data}
    for memlet in memlets_of(node, "out_memlets"):
        read |= memlet.free_symbols
    for code in (getattr(node, "condition", None), getattr(node, "value", None)):
        if isinstance(code, CodeBlock):
            read |= code.get_free_symbols()
    if isinstance(node, tn.LoopScope):
        read |= {s for code in node.loop.get_meta_codeblocks() for s in code.get_free_symbols()}
    if getattr(node, "node", None) is not None:  # Tasklets, library nodes, map entries
        read |= set(node.node.free_symbols)
    return read


def names_written(node: tn.ScheduleTreeNode) -> set[str]:
    """Symbol and container names a single tree node assigns (not those of its children)."""
    written = {memlet.data for memlet in memlets_of(node, "out_memlets")}
    for attr in ("name", "target"):
        if isinstance(getattr(node, attr, None), str):
            written.add(getattr(node, attr))
    if isinstance(node, tn.LoopScope) and node.loop.loop_variable:
        written.add(node.loop.loop_variable)
    if isinstance(node, tn.MapScope):
        written |= set(node.node.map.params)
    return written


def names_in_subtrees(nodes: Iterable[tn.ScheduleTreeNode], names_of) -> set[str]:
    return set().union(*(names_of(n) for node in nodes for n in node.preorder_traversal()))


def clone_subtree(node: tn.ScheduleTreeNode) -> tn.ScheduleTreeNode:
    """A copy of a subtree that owns its SDFG-side nodes and memlets (which the SDFG conversion inserts into the
    graph) but shares the descriptors, states and loop headers it merely references."""
    new = copy.copy(node)
    new.parent = None
    if isinstance(node, tn.ScheduleTreeScope):
        new.children = []
        new.add_children([clone_subtree(c) for c in node.children])
    for attr in ("node", "in_memlets", "out_memlets", "memlet", "edge", "value", "condition"):
        if getattr(new, attr, None) is not None:
            setattr(new, attr, copy.deepcopy(getattr(new, attr)))
    return new


def bound_names(node: tn.ScheduleTreeNode) -> set[str]:
    """Iteration variables a loop or map binds for its own scope."""
    if isinstance(node, tn.MapScope):
        return set(node.node.map.params)
    if isinstance(node, tn.ForScope) and node.loop.loop_variable:
        return {node.loop.loop_variable}
    return set()


class AccessIndex:
    """How many nodes of a tree read, and read or write, each name freely, i.e., other than as the iteration variable
    of an enclosing loop or map that binds it. Answers whether a name is used outside a scope in time proportional to
    the scope rather than the tree. Counts are only ever added to as the tree changes (removing nodes leaves stale
    counts), so the answers err on the side of "used"."""

    def __init__(self, root: tn.ScheduleTreeScope):
        self.reads: dict[str, int] = {}
        self.accesses: dict[str, int] = {}
        self._names: dict[int, tuple] = {}  # Holds the node, so that ids are not reused
        self._inside: dict[int, tuple] = {}
        self.add(root)

    def names(self, node: tn.ScheduleTreeNode) -> tuple[set[str], set[str]]:
        """The names ``node`` itself reads, and reads or writes (computed once per node)."""
        entry = self._names.get(id(node))
        if entry is None:
            read = names_read(node)
            entry = self._names[id(node)] = (node, read, read | names_written(node))
        return entry[1], entry[2]

    def _count(
        self, node: tn.ScheduleTreeNode, reads: dict[str, int], accesses: dict[str, int], bound: set[str]
    ) -> None:
        bound = bound | bound_names(node)
        read, accessed = self.names(node)
        for name in read - bound:
            reads[name] = reads.get(name, 0) + 1
        for name in accessed - bound:
            accesses[name] = accesses.get(name, 0) + 1
        for child in getattr(node, "children", ()):
            self._count(child, reads, accesses, bound)

    def add(self, node: tn.ScheduleTreeNode, parent: tn.ScheduleTreeScope | None = None) -> None:
        """Account for a new subtree, placed under ``parent`` (by default, its current parent)."""
        bound, ancestor = set(), node.parent if parent is None else parent
        while ancestor is not None:
            bound |= bound_names(ancestor)
            ancestor = ancestor.parent
        self._count(node, self.reads, self.accesses, bound)
        self._inside.clear()

    def used_outside(self, scope: tn.ScheduleTreeScope, name: str, reads_only: bool = False) -> bool:
        """Whether ``name`` may be accessed (or only: read) outside ``scope``."""
        ancestor = scope.parent
        while ancestor is not None:
            if name in bound_names(ancestor):
                return True  # Accesses in the enclosing binding scope are not counted; assume they exist
            ancestor = ancestor.parent
        entry = self._inside.get(id(scope))
        if entry is None:
            reads, accesses = {}, {}
            self._count(scope, reads, accesses, set())
            entry = self._inside[id(scope)] = (scope, reads, accesses)
        if reads_only:
            return self.reads.get(name, 0) > entry[1].get(name, 0)
        return self.accesses.get(name, 0) > entry[2].get(name, 0)

    def changed(self) -> None:
        """Forget the per-scope counts after the tree changed."""
        self._inside.clear()

    def read_outside(self, scope: tn.ScheduleTreeScope, name: str) -> bool:
        return self.used_outside(scope, name, reads_only=True)


def repository_of(root: tn.ScheduleTreeRoot) -> Repository:
    """Where the range analysis resolves names: the compile-time constants, containers and symbols of the tree."""
    constants = {k: v for k, (_, v) in root.constants.items()}
    # The symbols of a tree may be given as symbol objects rather than types
    symbols = {name: s.dtype if isinstance(s, symbolic.symbol) else s for name, s in root.symbols.items()}
    return Repository(constants, root.containers, symbols)


def iteration_spaces(
    scope: tn.ScheduleTreeScope, repository: Repository
) -> list[tuple[int | None, str, IterationSpace | None]]:
    """``(map dimension or None, iteration variable, iteration space or None)`` for each variable a loop or map
    binds. The iteration space is ``None`` if it cannot be analyzed (e.g., the body assigns the variable)."""
    if isinstance(scope, tn.MapScope):
        written = names_in_subtrees(scope.children, names_written)
        result = []
        for dim, param in enumerate(scope.node.map.params):
            space = map_iteration_space(scope.node.map, dim, repository)
            if space is not None:  # Symbols the body assigns vary between iterations too
                space = space._replace(body_defined=space.body_defined | written)
            result.append((dim, param, space))
        return result
    if isinstance(scope, tn.ForScope) and scope.loop.loop_variable:
        written = names_in_subtrees(scope.children, names_written)
        return [(None, scope.loop.loop_variable, loop_iteration_space(scope.loop, repository, written))]
    return []


def condition_of(scope: tn.ScheduleTreeScope) -> ast.expr | None:
    """The condition of an ``if``/``elif`` scope as a Python expression, or ``None`` if it has none that can be
    analyzed (state-transition conditions of general blocks are left alone)."""
    if not isinstance(scope, (tn.IfScope, tn.ElifScope)) or isinstance(scope, tn.StateIfScope):
        return None
    return scope.condition.as_expression


# Calls a value may contain and still be substituted into a condition (or dropped when unused): conversions and pure
# builtins only
_PURE_CALLS = {"float", "int", "bool", "abs", "min", "max", "round"}


def is_pure(value: ast.expr) -> bool:
    return all(
        isinstance(n.func, ast.Name) and n.func.id in _PURE_CALLS for n in ast.walk(value) if isinstance(n, ast.Call)
    )


def make_scope(
    scope: tn.ScheduleTreeScope, dim: int | None, space, interval, body: list, k: int
) -> tn.ScheduleTreeScope:
    """A copy of the loop or map ``scope`` whose iteration space ``space`` (dimension ``dim`` of a map) is restricted
    to ``interval`` (``None`` for unchanged), with the given body. ``k`` numbers the copies of a loop."""
    if isinstance(scope, tn.MapScope):
        entry = copy.deepcopy(scope.node)
        if interval is not None:
            entry.map.range = reduced_map_range(entry.map.range, dim, space, interval)
        return tn.MapScope(node=entry, children=body, state=scope.state)
    init, condition = reduced_loop_header(space, interval) if interval is not None else (None, None)
    old = scope.loop
    header = LoopRegion(
        old.label if k == 0 else f"{old.label}_{k}",
        condition_expr=CodeBlock(condition) if condition else copy.deepcopy(old.loop_condition),
        loop_var=old.loop_variable,
        initialize_expr=CodeBlock(init) if init else copy.deepcopy(old.init_statement),
        update_expr=copy.deepcopy(old.update_statement),
        unroll=old.unroll,
        unroll_factor=old.unroll_factor,
    )
    return tn.ForScope(loop=header, children=body)


def ordered_intervals(intervals: list[Interval]) -> list[int] | None:
    """Indices of ``intervals`` in iteration order, or ``None`` if some pair cannot be ordered."""
    if any(
        not (a.provably_before(b) or b.provably_before(a)) for i, a in enumerate(intervals) for b in intervals[i + 1 :]
    ):
        return None
    return sorted(range(len(intervals)), key=lambda i: sum(b.provably_before(intervals[i]) for b in intervals))


def clone_body(
    scope: tn.ScheduleTreeScope, body: list, used_outside: Callable[[tn.ScheduleTreeScope, str], bool]
) -> list:
    """Copies of ``body`` (children of ``scope``). The copies of a map body own the transients local to the map (as
    ``replicate_scope`` does for SDFG scopes), so that sibling copies of a map do not share temporaries. Loop bodies
    keep their names: the iterations of a loop run in order, so a value one of them writes may be read by a later one,
    which could be in another copy.

    :param used_outside: Whether a name is used outside a scope; transients that are keep their names.
    """
    root = scope.get_root()
    clones = [clone_subtree(n) for n in body]
    renames = {}
    for name in names_in_subtrees(body, names_written) if isinstance(scope, tn.MapScope) else ():
        desc = root.containers.get(name, None)
        if desc is not None and desc.transient and not used_outside(scope, name):
            renames[name] = utils.find_new_name(name, root.containers)
            root.containers[renames[name]] = copy.deepcopy(desc)
    if not renames:
        return clones
    for node in (n for clone in clones for n in clone.preorder_traversal()):
        for memlet in memlets_of(node, "in_memlets") + memlets_of(node, "out_memlets") + memlets_of(node, "memlet"):
            memlet.data = renames.get(memlet.data, memlet.data)
        for attr in ("name", "target"):
            if getattr(node, attr, None) in renames:
                setattr(node, attr, renames[getattr(node, attr)])
        for attr in ("value", "condition"):
            code = getattr(node, attr, None)
            if isinstance(code, CodeBlock) and code.language == dtypes.Language.Python:
                astutils.ASTFindReplace(dict(renames)).visit(code.code[0])
        if isinstance(node, tn.AssignNode):
            node.edge.replace_dict(renames)
    return clones


def ancestors(node: tn.ScheduleTreeNode) -> list[tn.ScheduleTreeScope]:
    result = []
    while node.parent is not None:
        node = node.parent
        result.append(node)
    return result


def trip_count(space: IterationSpace) -> int | None:
    """The number of iterations of an iteration space, if it is a known constant."""
    count = symbolic.as_number(sympy.floor((space.end - space.start) / space.stride) + 1)
    return None if count is None else max(int(count), 0)


def prune_empty(scope: tn.ScheduleTreeScope, index: AccessIndex) -> None:
    """Remove the scopes in ``scope`` that have become empty and whose removal has no effect: maps, ``for`` loops whose
    variable is not used elsewhere, and ``if``/``else`` scopes not followed by further branches."""
    kept = []
    for k, child in enumerate(scope.children):
        if isinstance(child, tn.ScheduleTreeScope):
            prune_empty(child, index)
        following = scope.children[k + 1] if k + 1 < len(scope.children) else None
        if (
            isinstance(child, tn.ScheduleTreeScope)
            and not child.children
            and (
                isinstance(child, (tn.MapScope, tn.ElseScope))
                or (isinstance(child, tn.ForScope) and not index.used_outside(child, child.loop.loop_variable))
                or (
                    isinstance(child, tn.IfScope)
                    and not isinstance(child, tn.StateIfScope)
                    and not isinstance(following, (tn.ElifScope, tn.ElseScope))
                )
            )
        ):
            continue
        kept.append(child)
    if len(kept) < len(scope.children):
        scope.children = []
        scope.add_children(kept)


def condition_element_accesses(condition: ast.expr, containers: dict[str, data.Data]) -> list[tuple] | None:
    """The container accesses of a condition as ``(container, element, AST node, conditional)``: subscripts with one
    index per dimension, and single-element containers by name; ``conditional`` if the condition evaluates the access
    only depending on the values of others (in a later operand of ``and``/``or``, a later comparison of a chain, an arm
    of ``a if c else b``). ``None`` if an access is not a single element known before the condition (slices, indices
    that read containers, arrays by name)."""
    accesses = []

    def visit(node: ast.AST, conditional: bool) -> bool:
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in containers:
            indices = astutils.subscript_indices(node)
            if (
                len(indices) != len(containers[node.value.id].shape)
                or any(isinstance(i, ast.Slice) for i in indices)
                or any(isinstance(n, ast.Name) and n.id in containers for i in indices for n in ast.walk(i))
            ):
                return False
            element = f"{node.value.id}[{', '.join(ast.unparse(i) for i in indices)}]"
            accesses.append((node.value.id, element, node, conditional))
            return True
        if isinstance(node, ast.Name) and node.id in containers:
            if containers[node.id].total_size != 1:
                return False
            accesses.append((node.id, f"{node.id}[0]", node, False))  # Always in bounds
            return True
        if isinstance(node, ast.BoolOp):
            return all(visit(v, conditional or k > 0) for k, v in enumerate(node.values))
        if isinstance(node, ast.Compare):
            return visit(node.left, conditional) and all(
                visit(c, conditional or k > 0) for k, c in enumerate(node.comparators)
            )
        if isinstance(node, ast.IfExp):
            return visit(node.test, conditional) and visit(node.body, True) and visit(node.orelse, True)
        return all(visit(child, conditional) for child in ast.iter_child_nodes(node))

    return accesses if visit(condition, False) else None


def unconditional_accesses(
    condition: ast.expr, scope: tn.ScheduleTreeScope, containers: dict[str, data.Data], repository: Repository
) -> list[tuple] | None:
    """The container accesses of a condition (see :func:`condition_element_accesses`) if all of them can be performed
    before evaluating it: an access that the condition may skip (e.g., in the second operand of ``and``) must read an
    element that it reads anyway, or one within the shape of its container for every iteration of the enclosing loops.
    ``None`` otherwise.

    :param condition: The condition.
    :param scope: The scope that the condition belongs to.
    :param containers: The containers of the tree.
    :param repository: Where names in the bounds of the enclosing loops resolve.
    """
    accesses = condition_element_accesses(condition, containers)
    if accesses is None:
        return None
    certain = {element for _, element, _, conditional in accesses if not conditional}
    skippable = [
        (name, node) for name, element, node, conditional in accesses if conditional and element not in certain
    ]
    if skippable:
        ranges = loop_ranges(scope, repository)
        if not all(in_bounds(node, containers[name], ranges) for name, node in skippable):
            return None
    return accesses


def read_from_connectors(condition: ast.expr, accesses: list[tuple], connectors: dict[str, str]) -> ast.expr:
    """A copy of ``condition`` in which tasklet connectors replace its container accesses.

    :param condition: The condition.
    :param accesses: Its accesses, see :func:`condition_element_accesses`.
    :param connectors: The connector that reads each element. Elements without one are added.
    """
    for _, element, _, _ in accesses:
        connectors.setdefault(element, f"__in{len(connectors)}")
    copied = astutils.copy_tree(condition)
    copy_of = {id(original): new for original, new in zip(ast.walk(condition), ast.walk(copied))}
    replacements = {
        id(copy_of[id(node)]): ast.Name(id=connectors[element], ctx=ast.Load()) for _, element, node, _ in accesses
    }
    return astutils.ReplaceNodes(replacements).visit(copied)


def in_bounds(node: ast.Subscript, desc: data.Data, ranges: dict[str, tuple[int, int]]) -> bool:
    """Whether every index of a subscript is within the shape of its container, for all values of the variables in
    ``ranges`` (``(lowest, highest)`` by name), with no other names in the indices."""
    for index, size in zip(astutils.subscript_indices(node), desc.shape):
        size = sympy.sympify(size)
        try:
            expr = sympy.expand(symbolic.pystr_to_symbolic(ast.unparse(index)))
        except (TypeError, ValueError, SyntaxError, sympy.SympifyError):
            return False
        if not size.is_Integer or any(str(sym) not in ranges for sym in expr.free_symbols):
            return False
        low = high = expr
        for sym in expr.free_symbols:
            coefficient = sympy.diff(expr, sym)
            if not coefficient.is_number:
                return False  # Not linear
            first, last = ranges[str(sym)]
            low = low.subs(sym, first if coefficient > 0 else last)
            high = high.subs(sym, last if coefficient > 0 else first)
        if not (low.is_Integer and high.is_Integer and low >= 0 and high < size):
            return False
    return True


def loop_ranges(node: tn.ScheduleTreeNode, repository) -> dict[str, tuple[int, int]]:
    """``(lowest, highest)`` value of each variable of the loops and maps enclosing ``node`` with constant bounds."""
    ranges: dict[str, tuple[int, int]] = {}
    unknown: set[str] = set()
    scope = node.parent
    while scope is not None:
        for _, var, space in iteration_spaces(scope, repository):
            if var in ranges or var in unknown:
                continue  # Bound by an inner scope
            first = None if space is None else sympy.sympify(space.start)
            last = None if space is None else sympy.sympify(space.end)
            if first is None or last is None or not first.is_Integer or not last.is_Integer:
                unknown.add(var)
            else:
                ranges[var] = (int(min(first, last)), int(max(first, last)))
        scope = scope.parent
    return ranges
