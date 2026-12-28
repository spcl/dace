# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Helpers shared by the schedule-tree passes: what nodes read and write, cloning, loop headers."""

import ast
import copy
from collections.abc import Callable, Iterable, Iterator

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

# An access of a condition: container, element, AST node, and whether the condition may skip it
ConditionAccess = tuple[str, str, ast.expr, bool]


def connector_memlets(node: tn.ScheduleTreeNode) -> Iterator[tuple[dict[str, Memlet], str, bool]]:
    """The memlets of a tasklet or library node by connector, as ``(memlets, connector, whether it is written)``, where
    ``memlets[connector]`` can be replaced. Empty for other nodes and for library nodes whose memlets are sets."""
    if (
        isinstance(node, (tn.TaskletNode, tn.LibraryCall))
        and isinstance(node.in_memlets, dict)
        and isinstance(node.out_memlets, dict)
    ):
        for memlets, write in ((node.in_memlets, False), (node.out_memlets, True)):
            for connector in list(memlets):
                yield memlets, connector, write


def names_read(node: tn.ScheduleTreeNode) -> set[str]:
    """Symbol and container names a single tree node reads (not those of its children)."""
    read: set[str] = set()
    for memlet in node.own_input_memlets:
        read |= memlet.free_symbols | {memlet.data}
    for memlet in node.own_output_memlets:
        read |= memlet.free_symbols
    for code in node.own_code_blocks:
        read |= code.get_free_symbols()
    if node.underlying_node is not None:
        read |= set(node.underlying_node.free_symbols)
    return read


def names_written(node: tn.ScheduleTreeNode) -> set[str]:
    """Symbol and container names a single tree node assigns (not those of its children)."""
    written = {memlet.data for memlet in node.own_output_memlets}
    if node.assigned_name is not None:
        written.add(node.assigned_name)
    if isinstance(node, tn.LoopScope) and node.loop.loop_variable:
        written.add(node.loop.loop_variable)
    if isinstance(node, tn.MapScope):
        written |= set(node.node.map.params)
    return written


def names_in_subtrees(
    nodes: Iterable[tn.ScheduleTreeNode], names_of: Callable[[tn.ScheduleTreeNode], set[str]]
) -> set[str]:
    """The names that ``names_of`` (e.g., :func:`names_read`) returns for the nodes of some subtrees."""
    return set().union(*(names_of(n) for node in nodes for n in node.preorder_traversal()))


def clone_subtree(node: tn.ScheduleTreeNode) -> tn.ScheduleTreeNode:
    """A copy of a subtree that owns its SDFG-side nodes and memlets (which the SDFG conversion inserts into the
    graph) but shares the descriptors, states and loop headers it merely references."""
    new = copy.copy(node)
    new.parent = None
    if isinstance(node, tn.ScheduleTreeScope):
        new.children = []
        new.add_children([clone_subtree(c) for c in node.children])
    if isinstance(new, (tn.TaskletNode, tn.LibraryCall)):
        new.node = copy.deepcopy(new.node)
        new.in_memlets = copy.deepcopy(new.in_memlets)
        new.out_memlets = copy.deepcopy(new.out_memlets)
    elif isinstance(new, tn.DataflowScope):
        new.node = copy.deepcopy(new.node)
    elif isinstance(new, (tn.CopyNode, tn.DynScopeCopyNode, tn.ViewNode, tn.RefSetNode)):
        new.memlet = copy.deepcopy(new.memlet)
    elif isinstance(new, tn.AssignNode):
        new.edge = copy.deepcopy(new.edge)
        new.value = copy.deepcopy(new.value)
    elif isinstance(new, (tn.IfScope, tn.ElifScope)):
        new.condition = copy.deepcopy(new.condition)
    return new


def rename_in_code(code: CodeBlock, renames: dict[str, str]) -> CodeBlock:
    """A copy of a code block with names replaced (code in languages other than Python is returned as is)."""
    if code is None or code.language != dtypes.Language.Python:
        return code
    replacer = astutils.ASTFindReplace(dict(renames))
    return CodeBlock([replacer.visit(astutils.copy_tree(statement)) for statement in code.code], code.language)


def rename_in_header(scope: tn.LoopScope, renames: dict[str, str]) -> None:
    """Replace names in the header of a loop. The loop object is copied first, as it may be shared."""
    loop = copy.deepcopy(scope.loop)
    loop.init_statement = rename_in_code(loop.init_statement, renames)
    loop.loop_condition = rename_in_code(loop.loop_condition, renames)
    loop.update_statement = rename_in_code(loop.update_statement, renames)
    loop.loop_variable = renames.get(loop.loop_variable, loop.loop_variable)
    scope.loop = loop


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

    def count(
        self, node: tn.ScheduleTreeNode, reads: dict[str, int], accesses: dict[str, int], bound: set[str]
    ) -> None:
        """Add the nodes of a subtree that read, and read or write, each name that is not ``bound`` to ``reads`` and
        ``accesses``."""
        bound = bound | bound_names(node)
        read, accessed = self.names(node)
        for name in read - bound:
            reads[name] = reads.get(name, 0) + 1
        for name in accessed - bound:
            accesses[name] = accesses.get(name, 0) + 1
        if isinstance(node, tn.ScheduleTreeScope):
            for child in node.children:
                self.count(child, reads, accesses, bound)

    def add(self, node: tn.ScheduleTreeNode, parent: tn.ScheduleTreeScope | None = None) -> None:
        """Account for a new subtree, placed under ``parent`` (by default, its current parent)."""
        bound, ancestor = set(), node.parent if parent is None else parent
        while ancestor is not None:
            bound |= bound_names(ancestor)
            ancestor = ancestor.parent
        self.count(node, self.reads, self.accesses, bound)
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
            self.count(scope, reads, accesses, set())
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
    symbols = {name: s.declaration.dtype if isinstance(s, symbolic.symbol) else s for name, s in root.symbols.items()}
    return Repository(constants, root.containers, symbols, root.facts)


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
    scope: tn.ScheduleTreeScope,
    dim: int | None,
    space: IterationSpace | None,
    interval: Interval | None,
    body: list[tn.ScheduleTreeNode],
    k: int,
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
    header.symbol_repo = copy.deepcopy(old.symbol_repo)
    return tn.ForScope(loop=header, children=body)


def ordered_intervals(intervals: list[Interval]) -> list[int] | None:
    """Indices of ``intervals`` in iteration order, or ``None`` if some pair cannot be ordered."""
    if any(
        not (a.provably_before(b) or b.provably_before(a)) for i, a in enumerate(intervals) for b in intervals[i + 1 :]
    ):
        return None
    return sorted(range(len(intervals)), key=lambda i: sum(b.provably_before(intervals[i]) for b in intervals))


def clone_body(
    scope: tn.ScheduleTreeScope,
    body: list[tn.ScheduleTreeNode],
    used_outside: Callable[[tn.ScheduleTreeScope, str], bool],
) -> list[tn.ScheduleTreeNode]:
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
        for memlet in node.own_input_memlets + node.own_output_memlets:
            memlet.data = renames.get(memlet.data, memlet.data)
        if isinstance(node, (tn.AllocNode, tn.CopyNode, tn.DynScopeCopyNode, tn.ViewNode, tn.RefSetNode)):
            node.target = renames.get(node.target, node.target)
        if isinstance(node, tn.ViewNode):
            node.source = renames.get(node.source, node.source)
        elif isinstance(node, tn.AssignNode):
            node.value = rename_in_code(node.value, renames)
            node.edge.replace_dict(renames)
        elif isinstance(node, (tn.IfScope, tn.ElifScope)):
            node.condition = rename_in_code(node.condition, renames)
        elif isinstance(node, tn.LoopScope) and names_read(node) & renames.keys():
            rename_in_header(node, renames)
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


def is_empty(scope: tn.ScheduleTreeScope) -> bool:
    """Whether a scope does nothing. A dataflow scope may still allocate containers, which end with its iterations."""
    if isinstance(scope, tn.DataflowScope):
        return all(isinstance(child, tn.AllocNode) for child in scope.children)
    return not scope.children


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
            and is_empty(child)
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


def condition_element_accesses(condition: ast.expr, containers: dict[str, data.Data]) -> list[ConditionAccess] | None:
    """The container accesses of a condition as ``(container, element, AST node, conditional)``: subscripts with one
    index per dimension, and single-element containers by name; ``conditional`` if the condition evaluates the access
    only depending on the values of others (in a later operand of ``and``/``or``, a later comparison of a chain, an arm
    of ``a if c else b``). ``None`` if an access is not a single element known before the condition (slices, indices
    that read containers, arrays by name, streams)."""
    accesses = []

    def visit(node: ast.AST, conditional: bool) -> bool:
        if isinstance(node, ast.Name) and isinstance(containers.get(node.id), data.Stream):
            return False
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in containers:
            indices = astutils.subscript_indices(node)
            if (
                isinstance(containers[node.value.id], data.Stream)
                or len(indices) != len(containers[node.value.id].shape)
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
) -> list[ConditionAccess] | None:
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


def read_from_connectors(condition: ast.expr, accesses: list[ConditionAccess], connectors: dict[str, str]) -> ast.expr:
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
        size = symbolic.pystr_to_symbolic(size)
        try:
            expr = symbolic.pystr_to_symbolic(ast.unparse(index)).expand()
        except (TypeError, ValueError, SyntaxError, sympy.SympifyError):
            return False
        if not size.is_Integer or any(sym.name not in ranges for sym in expr.free_symbols):
            return False
        low = high = expr
        for sym in expr.free_symbols:
            coefficient = sympy.diff(expr, sym)
            if not coefficient.is_number:
                return False  # Not linear
            first, last = ranges[sym.name]
            low = low.subs(sym, first if coefficient > 0 else last)
            high = high.subs(sym, last if coefficient > 0 else first)
        if not (low.is_Integer and high.is_Integer and low >= 0 and high < size):
            return False
    return True


def loop_ranges(node: tn.ScheduleTreeNode, repository: Repository) -> dict[str, tuple[int, int]]:
    """``(lowest, highest)`` value of each variable of the loops and maps enclosing ``node`` with constant bounds."""
    ranges: dict[str, tuple[int, int]] = {}
    unknown: set[str] = set()
    scope = node.parent
    while scope is not None:
        for _, var, space in iteration_spaces(scope, repository):
            if var in ranges or var in unknown:
                continue  # Bound by an inner scope
            first = None if space is None else symbolic.as_integer(space.start)
            last = None if space is None else symbolic.as_integer(space.end)
            if first is None or last is None:
                unknown.add(var)
            else:
                ranges[var] = (min(first, last), max(first, last))
        scope = scope.parent
    return ranges
