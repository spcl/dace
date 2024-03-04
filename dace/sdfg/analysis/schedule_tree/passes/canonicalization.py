# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Passes that bring conditions into a canonical form: pairing complementary guards, substituting the values conditions
read, and reading containers before conditions."""

import ast

from dace import data, dtypes, symbolic, utils
from dace.frontend.python import astutils
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.sdfg.analysis.schedule_tree.passes.common import (
    AccessIndex,
    bound_names,
    condition_of,
    is_pure,
    names_in_subtrees,
    names_written,
    read_from_connectors,
    repository_of,
    unconditional_accesses,
)


def _access(memlet: Memlet, containers: dict[str, data.Data]) -> ast.expr:
    """How a condition reads the data a memlet points to: scalars by name, other containers by subscript."""
    if isinstance(containers.get(memlet.data, None), data.Scalar):
        return ast.Name(id=memlet.data, ctx=ast.Load())
    return ast.parse(f"{memlet.data}[{memlet.subset}]", mode="eval").body


def _single_elements(memlets: list[Memlet]) -> bool:
    """Whether each memlet certainly moves one element as is (not dynamically, and without accumulating it)."""
    return all(
        m.subset is not None and m.subset.num_elements() == 1 and not m.dynamic and m.wcr is None for m in memlets
    )


def _assignment(node: tn.ScheduleTreeNode, root: tn.ScheduleTreeRoot) -> tuple[str, ast.expr] | None:
    """A node as ``(target, value)`` if it assigns a single value that a condition may use in its place: a symbol
    assignment, a single-element copy, or a Python tasklet ``out = <expression of single-element inputs>``. ``None``
    for nodes with side effects, e.g., reading from a stream."""
    if node.has_side_effects(root):
        return None
    if isinstance(node, tn.AssignNode):
        value = node.value.as_expression
        return None if value is None else (node.name, astutils.copy_tree(value))
    if isinstance(node, tn.CopyNode) and _single_elements([node.memlet]):
        return node.target, _access(node.memlet, root.containers)
    if isinstance(node, tn.TaskletNode) and len(node.out_memlets) == 1:
        assignment = node.node.as_assignment()
        ((connector, memlet),) = node.out_memlets.items()
        if (
            assignment is not None
            and assignment[0] == connector
            and _single_elements(node.own_input_memlets + node.own_output_memlets)
        ):
            inputs = {c: _access(m, root.containers) for c, m in node.in_memlets.items()}
            return memlet.data, astutils.ASTFindReplace(inputs).visit(astutils.copy_tree(assignment[1]))
    return None


def _tasklet_values(node: tn.TaskletNode, root: tn.ScheduleTreeRoot) -> dict[str, ast.expr]:
    """The values a straight-line Python tasklet writes, by written container, as expressions over what it reads
    (``{'mask': <expr>}`` for ``t = a * 2; mask = t > 1`` writing ``mask``). Empty if the tasklet is not straight-line
    single assignments over single-element accesses. Outputs whose value reads a container the tasklet also writes are
    left out: the expression would read the new value where it is substituted."""
    if (
        node.node.language != dtypes.Language.Python
        or node.has_side_effects(root)
        or not _single_elements(node.own_input_memlets + node.own_output_memlets)
    ):
        return {}
    env: dict[str, ast.expr] = {c: _access(m, root.containers) for c, m in node.in_memlets.items()}
    for statement in node.node.code.code:
        if isinstance(statement, ast.AnnAssign) and statement.value is None:
            continue  # A declaration
        if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
            target, value = statement.target.id, statement.value
        elif (
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
        ):
            target, value = statement.targets[0].id, statement.value
        else:
            return {}
        env[target] = astutils.ASTFindReplace(env).visit(astutils.copy_tree(value))
    written = {m.data for m in node.out_memlets.values()}
    result = {}
    for connector, memlet in node.out_memlets.items():
        value = env.get(connector)
        if value is None or set(symbolic.symbols_in_ast(value)) & written:
            continue
        result[memlet.data] = value
    return result


def _assigned_values(node: tn.ScheduleTreeNode, root: tn.ScheduleTreeRoot) -> dict[str, ast.expr]:
    """The values ``node`` assigns that a condition may use in their place, by target: see :func:`_assignment`, and
    every output of a straight-line tasklet (:func:`_tasklet_values`)."""
    if isinstance(node, tn.TaskletNode):
        return _tasklet_values(node, root)
    assigned = _assignment(node, root)
    return {} if assigned is None else {assigned[0]: assigned[1]}


def _is_boolean(value: ast.expr, root: tn.ScheduleTreeRoot) -> bool:
    """Whether an expression evaluates to ``True`` or ``False``, rather than to a value that converts to them."""
    if isinstance(value, ast.Compare):
        return True
    if isinstance(value, ast.Constant):
        return isinstance(value.value, bool)
    if isinstance(value, ast.UnaryOp):
        return isinstance(value.op, ast.Not)
    if isinstance(value, ast.BoolOp):
        return all(_is_boolean(operand, root) for operand in value.values)
    if isinstance(value, ast.IfExp):
        return _is_boolean(value.body, root) and _is_boolean(value.orelse, root)
    if isinstance(value, ast.Call):
        return isinstance(value.func, ast.Name) and value.func.id == "bool"
    source = value.value if isinstance(value, ast.Subscript) else value
    if isinstance(source, ast.Name):
        if source.id in root.containers:
            return root.containers[source.id].dtype == dtypes.bool_
        return repository_of(root).symbols.get(source.id) == dtypes.bool_
    return False


def _as_boolean(value: ast.expr, root: tn.ScheduleTreeRoot) -> ast.expr:
    """``value`` converted to a boolean, as storing it in a boolean container or symbol does."""
    if _is_boolean(value, root):
        return value
    return ast.Call(func=ast.Name(id="bool", ctx=ast.Load()), args=[value], keywords=[])


def _truth_value(condition: ast.expr) -> ast.expr:
    """``condition``, of which only the truth value matters, without conversions to booleans that do not change it:
    ``bool(x) and bool(y) == 1`` becomes ``x and bool(y) == 1``."""
    if isinstance(condition, ast.BoolOp):
        condition.values = [_truth_value(operand) for operand in condition.values]
    elif isinstance(condition, ast.UnaryOp) and isinstance(condition.op, ast.Not):
        condition.operand = _truth_value(condition.operand)
    elif (
        isinstance(condition, ast.Call)
        and isinstance(condition.func, ast.Name)
        and condition.func.id == "bool"
        and len(condition.args) == 1
    ):
        return _truth_value(condition.args[0])
    return condition


def _substitute_value(
    target: str, value: ast.expr, node: tn.ScheduleTreeNode, root: tn.ScheduleTreeRoot
) -> ast.expr | None:
    """The expression that a condition may read instead of ``target``, to which ``node`` assigns ``value``, with the
    same result, or ``None`` if there is none. Symbols hold values as they are computed, boolean containers and symbols
    hold truth values (so ``value`` is converted to one), an element of a container of the same type is copied exactly,
    and literals are exact in the type of their container."""
    if not is_pure(value):
        return None
    if isinstance(node, tn.AssignNode):
        return _as_boolean(value, root) if repository_of(root).symbols.get(target) == dtypes.bool_ else value
    containers = root.containers
    desc = containers.get(target, None)
    if desc is None or desc.total_size != 1:
        return None
    if desc.dtype == dtypes.bool_:
        return _as_boolean(value, root)
    source = value.value if isinstance(value, ast.Subscript) else value
    if isinstance(source, ast.Name) and source.id in containers and containers[source.id].dtype == desc.dtype:
        return value  # A copy of an element of the same type
    literal = value.operand if isinstance(value, ast.UnaryOp) and isinstance(value.op, ast.USub) else value
    if isinstance(literal, ast.Constant) and isinstance(literal.value, (bool, int, float)):
        try:
            return value if desc.dtype.type(literal.value) == literal.value else None
        except (TypeError, ValueError, OverflowError):
            return None
    return None


def forward_substitute_conditions(stree: tn.ScheduleTreeScope) -> int:
    """
    Replace the values a condition reads by the expressions that compute them.

    A condition that reads a symbol or a single-element container (``if mask:``) is rewritten in terms of the value
    assigned to it (``mask = (order[k] == 0)`` makes it ``if order[k] == 0:``) when the assignment reaches the
    condition unchanged: it is the last write of that name before the condition, in the same scope or an enclosing
    one, and nothing in between writes the name or anything the value reads. Loops and maps between the assignment
    and the condition count as "in between" in their entirety (their later iterations run before the condition is
    evaluated again), and must not rebind a name the value reads. Assignments are symbol assignments, single-element
    copies, and straight-line Python tasklets over single-element accesses, each of whose outputs is the expression
    computing it from the tasklet's inputs (``t = a * 2; mask = t > 1`` gives ``mask`` the value ``a * 2 > 1``); a
    container's value is only used if the substitution cannot change the outcome (a boolean container, whose value is
    converted to a boolean where that makes a difference, or a literal exact in the container's type). Values read from
    streams and values computed by code with side effects are not substituted.
    The assignments themselves are kept (see :func:`remove_dead_assignments`).

    :param stree: The schedule tree (or subtree) to transform in place.
    :return: The number of substitutions made.
    """
    root = stree.get_root()
    containers = root.containers
    written_in: dict[int, tuple] = {}  # Subtree writes, by node (the node is held so that ids are not reused)

    def writes(node: tn.ScheduleTreeNode) -> set[str]:
        entry = written_in.get(id(node))
        if entry is None:
            entry = written_in[id(node)] = (node, names_in_subtrees([node], names_written))
        return entry[1]

    values_of: dict[int, tuple] = {}  # Assigned values, by node (held so that ids are not reused)

    def values(node: tn.ScheduleTreeNode) -> dict[str, ast.expr]:
        entry = values_of.get(id(node))
        if entry is None:
            entry = values_of[id(node)] = (node, _assigned_values(node, root))
        return entry[1]

    def reaching(branch: tn.ScheduleTreeScope, name: str) -> ast.expr | None:
        """The value assigned to ``name`` that reaches the condition of ``branch``, or ``None``."""
        between: set[str] = set()
        rebound: set[str] = set()
        current = branch
        if isinstance(branch, tn.ElifScope):
            # Evaluated where its chain starts: the conditions before it have no effects, and their bodies do not run
            siblings = branch.parent.children
            position = next(k for k, c in enumerate(siblings) if c is branch)
            while not isinstance(siblings[position], tn.IfScope):
                position -= 1
            current = siblings[position]
        while current.parent is not None:
            parent = current.parent
            if isinstance(parent, tn.GBlock):
                return None  # Unstructured control flow: the preceding siblings need not run first
            siblings = parent.children
            position = next(k for k, c in enumerate(siblings) if c is current)
            for sibling in reversed(siblings[:position]):
                value = values(sibling).get(name)
                if value is not None:
                    depends = set(symbolic.symbols_in_ast(value))
                    if depends & (between | rebound):
                        return None
                    return _substitute_value(name, value, sibling, root)
                if name in writes(sibling):
                    return None  # Written in a way that is not analyzed
                between |= writes(sibling)
            if isinstance(parent, (tn.LoopScope, tn.MapScope)):
                between |= writes(parent)
                rebound |= bound_names(parent)
                if name in between:
                    return None
            current = parent
        return None

    substitutions = 0
    for node in list(stree.preorder_traversal()):
        condition = condition_of(node) if isinstance(node, tn.ScheduleTreeScope) else None
        if condition is None:
            continue
        changed = True
        while changed:  # Substituted values may read further substitutable names
            changed = False
            for name in sorted(set(symbolic.symbols_in_ast(condition))):
                value = reaching(node, name)
                if value is None:
                    continue
                replacer = astutils.ReplaceScalarReads(name, value)
                condition = replacer.visit(condition)
                if replacer.replace_count:
                    substitutions += replacer.replace_count
                    changed = True
        condition = _truth_value(condition)
        node.condition = CodeBlock([ast.fix_missing_locations(ast.Expr(value=condition))])
    return substitutions


def remove_dead_assignments(stree: tn.ScheduleTreeScope) -> int:
    """
    Remove assignments whose result nothing reads: symbol assignments, and single-element copies or pure Python
    tasklets writing a transient scalar (as :func:`forward_substitute_conditions` leaves behind). Reads from streams
    are kept, since they remove an element from the stream.

    :param stree: The schedule tree (or subtree) to transform in place.
    :return: The number of assignments removed.
    """
    root = stree.get_root()
    containers = root.containers
    in_descriptors = {s.name for desc in containers.values() for s in desc.free_symbols}
    removed = 0
    while True:
        index = AccessIndex(root)

        def dead(node: tn.ScheduleTreeNode) -> bool:
            assigned = _assignment(node, root)
            if assigned is None or index.reads.get(assigned[0], 0) > 0 or not is_pure(assigned[1]):
                return False
            if isinstance(node, tn.AssignNode):
                return assigned[0] not in in_descriptors
            desc = containers.get(assigned[0], None)
            return desc is not None and desc.is_private and desc.total_size == 1

        count = 0
        for scope in [n for n in stree.preorder_traversal() if isinstance(n, tn.ScheduleTreeScope)]:
            kept = [c for c in scope.children if not dead(c)]
            if len(kept) < len(scope.children):
                count += len(scope.children) - len(kept)
                scope.children = []
                scope.add_children(kept)
        removed += count
        if count == 0:
            return removed


def _negation_of(condition: ast.expr, other: ast.expr) -> bool:
    """Whether ``other`` is syntactically the negation of ``condition``, up to normalizing both (negations pushed into
    comparisons, disjunctive normal form)."""
    if ast.dump(astutils.negate_expr(condition).value) == ast.dump(other):
        return True

    def normalized(clauses: list[list[ast.expr]] | None) -> frozenset[frozenset[str]] | None:
        return (
            None if clauses is None else frozenset(frozenset(ast.dump(atom) for atom in clause) for clause in clauses)
        )

    negated = normalized(astutils.disjunctive_normal_form(condition, negate=True))
    return negated is not None and negated == normalized(astutils.disjunctive_normal_form(other))


def _complementary(first: tn.ScheduleTreeNode, second: tn.ScheduleTreeNode, root: tn.ScheduleTreeRoot) -> bool:
    """Whether ``if c: A`` (``first``) directly followed by ``if not c: B`` (``second``) runs exactly one of the two
    bodies, i.e., may become ``if c: A else: B``. The conditions must be pure and negations of each other, and ``A``
    must not change what ``c`` reads: it writes none of its names, creates no aliases (views, references) and does not
    jump away (a ``goto`` could re-enter before ``second``)."""
    if not all(isinstance(n, tn.IfScope) and not isinstance(n, tn.StateIfScope) for n in (first, second)):
        return False
    condition, other = condition_of(first), condition_of(second)
    if condition is None or other is None or not (is_pure(condition) and is_pure(other)):
        return False
    if not _negation_of(condition, other):
        return False
    read = set(symbolic.symbols_in_ast(condition))
    written = names_in_subtrees([first], names_written)
    if read & written:
        return False
    for name in read | written:
        if isinstance(root.containers.get(name), (data.View, data.Reference)):
            return False
    if any(isinstance(node, (tn.ViewNode, tn.RefSetNode, tn.GotoNode)) for node in first.preorder_traversal()):
        return False
    return not first.has_side_effects(root)  # E.g., a callback that may write anything


def pair_complementary_guards(stree: tn.ScheduleTreeScope) -> int:
    """
    Turn a guard followed directly by its negation (``if c: A`` then ``if not c: B``) into ``if c: A else: B``.

    The two are only exclusive if running ``A`` cannot change the outcome of ``c``: ``A`` may not write anything
    ``c`` reads, nor create aliases or jump away (see :func:`_complementary`). The conditions are compared after
    normalization, so ``if i < 4`` / ``if i >= 4`` and ``if mask`` / ``if not mask`` are both recognized. The
    resulting ``else`` lets later passes use the condition's negation as a fact without re-deriving it.

    :param stree: The schedule tree (or subtree) to transform in place.
    :return: The number of pairs formed.
    """
    root = stree.get_root()
    paired = 0
    # Innermost scopes first: pairing drops the second ``if``, which must not be visited (and rewritten) afterwards
    for scope in reversed([n for n in stree.preorder_traversal() if isinstance(n, tn.ScheduleTreeScope)]):
        children, result, k, before = scope.children, [], 0, paired
        while k < len(children):
            node = children[k]
            following = children[k + 1] if k + 1 < len(children) else None
            after = children[k + 2] if k + 2 < len(children) else None
            # ``node`` must end its chain (``following`` is an ``if``), and ``following`` must be a chain of its own
            if (
                following is not None
                and not isinstance(after, (tn.ElifScope, tn.ElseScope))
                and _complementary(node, following, root)
            ):
                result += [node, tn.ElseScope(children=list(following.children))]
                paired += 1
                k += 2
            else:
                result.append(node)
                k += 1
        if paired > before:
            scope.children = []
            scope.add_children(result)
    return paired


def hoist_condition_reads(stree: tn.ScheduleTreeScope) -> int:
    """
    Read the transient arrays an ``if`` condition reads in a tasklet before it: ``if T[i, k] * U[i, k] < 0:`` becomes
    ``c = tasklet(T[i, k], U[i, k])`` followed by ``if c:``, with a new transient boolean scalar ``c``.

    The passes that change transients (refinement, reuse of memory, moving to the stack) analyze and rewrite memlets,
    and leave containers that conditions read by name alone; after this pass, those accesses are memlets too. Only
    conditions that read a transient array are rewritten, and only if every container access in them can be evaluated
    before the condition: an access the condition may skip (e.g., the second operand of ``and``) must read an element
    the condition reads anyway, or one within the shape of its container for every iteration of the enclosing loops
    (such accesses are then read even where the condition would have skipped them), and no index may read a container
    (see :func:`condition_element_accesses`). ``elif`` conditions stay as they are, since they are
    evaluated only if the conditions before them do not hold.
    :func:`forward_substitute_conditions` does the opposite (it substitutes the boolean back into the condition), so
    this pass runs after it, before the transient passes.

    :param stree: The schedule tree (or subtree) to transform in place.
    :return: The number of conditions rewritten.
    """
    root = stree.get_root()
    containers = root.containers
    repository = repository_of(root)
    hoisted = 0

    def hoist(scope: tn.ScheduleTreeScope) -> None:
        nonlocal hoisted
        result = []
        for child in scope.children:
            if isinstance(child, tn.ScheduleTreeScope):
                hoist(child)
            condition = condition_of(child) if type(child) is tn.IfScope else None
            accesses = None
            if condition is not None and is_pure(condition):
                accesses = unconditional_accesses(condition, child, containers, repository)
            if accesses and any(containers[c].transient and containers[c].total_size != 1 for c, *_ in accesses):
                connectors: dict[str, str] = {}  # By element read
                expression = ast.unparse(read_from_connectors(condition, accesses, connectors))
                name = utils.find_new_name("__condition", containers)
                containers[name] = data.Scalar(dtypes.bool_, transient=True)
                tasklet = nodes.Tasklet(
                    "condition", dict.fromkeys(connectors.values()), {"__out": None}, f"__out = {expression}"
                )
                read = tn.TaskletNode(
                    node=tasklet,
                    in_memlets={c: Memlet(e) for e, c in connectors.items()},
                    out_memlets={"__out": Memlet(f"{name}[0]")},
                )
                read.parent = scope
                result.append(read)
                child.condition = CodeBlock(name)
                hoisted += 1
            result.append(child)
        if len(result) != len(scope.children):
            scope.children = result

    hoist(stree)
    return hoisted
