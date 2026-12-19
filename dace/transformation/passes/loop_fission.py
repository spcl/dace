# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Loop fission (distribution): the LoopRegion equivalent of MapFission.

Splits a ``LoopRegion`` whose body is a single ``SDFGState`` into one loop
per independent node group, replicating the loop header. Components that
share a written data container (a RAW/WAW/WAR dependency) stay in the same
loop; only data-independent groups are separated, so the result is always
value-preserving. A no-op when the body has a single group.
"""

import copy
from typing import Any

import sympy
from ordered_set import OrderedSet

from dace import SDFG, symbolic
from dace.graphlib import UnionFind
from dace.optionals import required
from dace.sdfg import nodes
from dace.sdfg.sdfg import InterstateEdge
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, ControlFlowRegion, LoopRegion, SDFGState, is_written
from dace.symbolic import as_expr
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.analysis import canon_stats, loop_analysis, smt_dependence
from dace.transformation.passes.analysis.analysis import names_read_by_text


def per_iter_axes(subset, loop_var: str | None, extra_index=None) -> frozenset[int]:
    """The axes ``subset`` indexes at exactly ``loop_var``, empty unless it is :func:`_is_per_iter_subset`.

    Two per-iteration accesses meet in one iteration only when they share such an axis: ``A[i, j]`` and ``A[j, i]`` are
    both per-iteration, yet ``A[j, i]`` reads what later iterations of the first one write.
    """
    if loop_var is None or subset is None:
        return frozenset()
    try:
        loop_sym = symbolic.pystr_to_symbolic(loop_var)
    except Exception:
        return frozenset()
    axes: list[int] = []
    extra = [] if extra_index is None else [(extra_index, extra_index, 1)]
    for axis, (rb, re_, _) in enumerate([*subset.ndrange(), *extra]):
        if rb != re_:
            return frozenset()
        try:
            expr = symbolic.pystr_to_symbolic(str(rb))
        except Exception:
            return frozenset()
        if loop_sym in expr.free_symbols:
            offset = symbolic.simplify(as_expr(expr) - as_expr(loop_sym))
            if not (isinstance(offset, sympy.Basic) and offset.is_number and offset == 0):
                return frozenset()
            axes.append(axis)
    return frozenset(axes)


def _is_per_iter_subset(subset, loop_var: str | None, extra_index=None) -> bool:
    """``True`` iff every dimension of ``subset`` is a single-point access at
    the loop variable with offset zero (or loop-invariant).

    ``extra_index`` is one more single-point dimension the access is judged with: the slot index a buffer
    expansion would add (:func:`~dace.transformation.passes.buffer_expansion.iteration_private_buffers`).

    A ``write-then-read`` chain through a non-transient AccessNode that obeys
    this is *per-iteration* -- the produced and consumed values coincide on
    the same loop index. Sequential loop fission preserves the value because
    the producer loop finishes (every ``a[i]`` updated) before the consumer
    loop starts (each ``a[i]`` read sees the just-updated value, exactly as
    in the original interleaved order).

    Cross-iteration subsets like ``a[i - 1]`` break this property and force
    the producer / consumer to stay in the same fission group.
    """
    # A subset that NEVER references the loop variable is a constant slot in
    # this loop's scope (e.g. ``a[i]`` inside an inner ``for j``). Constant
    # slots are NOT per-iteration: a write-then-read in the body forms an
    # intra-iteration dependence (stmt2 reads the value stmt1 wrote in the
    # SAME iteration), and fissioning the loop would let the consumer see
    # only the final write instead of the per-iter intermediates. TSVC s257
    # ``a[i] = aa[j,i] - a[i-1]; aa[j,i] = a[i] + bb[j,i]`` inside the
    # inner ``j`` loop is the canonical regression.
    return bool(per_iter_axes(subset, loop_var, extra_index))


def _subsets_at_node(node: nodes.AccessNode, state: SDFGState):
    """Yield every (subset, is_write) pair that touches ``node`` on ``node``'s side.

    Copy edges and view edges may carry the other container's name as the
    memlet's ``.data``; the src/dst subset helpers still return the slice that
    belongs to ``node.data``.
    """
    for e in list(state.in_edges(node)) + list(state.out_edges(node)):
        if e.data is None or e.data.is_empty():
            continue
        if e.src is node:
            sub = e.data.get_src_subset(e, state)
            is_write = False
        else:
            sub = e.data.get_dst_subset(e, state)
            is_write = True
        if sub is not None:
            yield sub, is_write


def _loop_bounds(loop: LoopRegion):
    """``(start, end, stride)`` of ``loop``; any ``None`` means it is unanalyzable."""
    return (
        loop_analysis.get_init_assignment(loop),
        loop_analysis.get_loop_end(loop),
        loop_analysis.get_loop_stride(loop),
    )


def _accesses_interfere_across_iterations(loop: LoopRegion, subset_a, subset_b, bounds=None) -> bool:
    """``True`` unless z3 proves the two loop-body subsets never alias across iterations.

    Conservative: any exception, missing bound, or inconclusive solver result is
    treated as a real dependence, so the caller keeps the two accesses in the same
    fission group.

    ``bounds`` is :func:`_loop_bounds` of ``loop``, hoisted by a caller with many subset pairs.
    """
    if loop is None or not loop.loop_variable or not smt_dependence.has_z3():
        return True
    nd_a = list(subset_a.ndrange())
    nd_b = list(subset_b.ndrange())
    if len(nd_a) != len(nd_b) or not nd_a:
        return True  # cheap refusal first: nothing below can change it
    start, end, step = _loop_bounds(loop) if bounds is None else bounds
    if start is None or end is None or step is None:
        return True
    try:
        # No ``str()`` round trip -- printing loses the typed-symbol metadata, and
        # ``pystr_to_symbolic`` passes an existing expression straight through.
        box_a = [(symbolic.pystr_to_symbolic(rb), symbolic.pystr_to_symbolic(re_)) for rb, re_, _ in nd_a]
        box_b = [(symbolic.pystr_to_symbolic(rb), symbolic.pystr_to_symbolic(re_)) for rb, re_, _ in nd_b]
    except Exception:
        return True
    try:
        with canon_stats.timed("z3", loop):
            disjoint = smt_dependence.prove_disjoint_access_boxes(box_a, box_b, loop.loop_variable, start, end, step)
    except Exception:
        return True
    return disjoint is not True


def _fissions_after_bridge_rewrite(loop: LoopRegion, sdfg: SDFG) -> bool:
    """Whether ``loop``'s body splits into >= 2 independent groups once its per-iter bridges are rewritten.

    The rewrite has to happen before the grouping -- severing a bridge is what makes a producer and its consumer
    look independent (TSVC s221 goes 1 -> 2 groups only because of it) -- but it is only SOUND once the fission
    puts them in separate loops. So the grouping is asked with the bridges it would sever left out
    (:func:`_per_iter_bridges`), and the graph is not touched.
    """
    compute = single_compute_state(loop)
    if compute is None:
        return False
    severed = frozenset(_per_iter_bridges(compute, loop.loop_variable, sdfg))
    return len(independent_groups(compute, loop, sdfg, severed=severed)) >= 2


def _container_per_iter_only(state: SDFGState, data: str, loop_var: str | None) -> bool:
    """``True`` iff every memlet referencing ``data`` in ``state`` is per-iter, all on one shared axis."""
    shared: frozenset[int] | None = None
    for n in state.nodes():
        if not (isinstance(n, nodes.AccessNode) and n.data == data):
            continue
        for sub, _ in _subsets_at_node(n, state):
            axes = per_iter_axes(sub, loop_var)
            shared = axes if shared is None else shared & axes
            if not shared:
                return False
    return True


def _rewrite_per_iter_bridges(state: SDFGState, loop_var: str | None, sdfg: SDFG):
    """In-place: replace writer-side AccessNodes whose out-edges feed
    downstream consumers (the textbook fission bridge) with a fresh reader
    AccessNode for the same data.

    For a non-transient ``a`` that's *only* accessed per-iteration in this
    state, the value the writer just produced equals ``a[loop_var]`` -- which
    is exactly what a fresh reader on the same array would load. The pre-
    rewrite makes the producer and consumer naturally appear as separate
    dataflow components, and downstream loops in the parent CFG will see
    the producer's loop finish before the consumer's loop starts, so each
    reader genuinely sees the just-written value.

    That last sentence is a PRECONDITION, not a description: the reader only
    sees the written value once the fission has actually put producer and
    consumer in separate loops. Until then the rewrite has merely deleted the
    edge that ordered the write before the read *within one iteration*, and the
    state says nothing about which runs first -- so the value would depend on
    the order codegen happens to pick. CALL THIS ONLY WHEN THE FISSION IS GOING
    TO BE APPLIED; to ask whether it would, use
    :func:`_fissions_after_bridge_rewrite`, which decides without rewriting.

    Has no effect if ``loop_var`` is ``None`` or if no per-iter shared
    container exists.

    :param sdfg: The SDFG owning ``state``'s data descriptors.
    """
    for oe in _per_iter_bridges(state, loop_var, sdfg):
        fresh = state.add_access(oe.src.data)
        state.add_edge(fresh, oe.src_conn, oe.dst, oe.dst_conn, oe.data)
        state.remove_edge(oe)


def _per_iter_bridges(state: SDFGState, loop_var: str | None, sdfg: SDFG) -> list:
    """The edges :func:`_rewrite_per_iter_bridges` moves to a fresh reader: the out-edges of the writer-side access
    nodes of every non-transient container ``state`` accesses only per iteration. Reads the graph only."""
    if loop_var is None:
        return []
    written = OrderedSet(n.data for n in state.nodes() if isinstance(n, nodes.AccessNode) and is_written(state, n))
    bridges = []
    for data in written:
        desc = sdfg.arrays.get(data)
        if desc is None or desc.transient:
            continue
        if not _container_per_iter_only(state, data, loop_var):
            continue
        for n in state.nodes():
            if isinstance(n, nodes.AccessNode) and n.data == data and state.in_degree(n) > 0:
                bridges.extend(state.out_edges(n))
    return bridges


def _has_self_path(state: SDFGState, data: str, severed: frozenset = frozenset()) -> bool:
    """True if the state's dataflow graph contains a directed path from an
    :class:`AccessNode` of ``data`` to another (or the same) :class:`AccessNode`
    of ``data``. Such a self-path captures a live-in/live-out recurrence like a
    scalar accumulator update. ``severed`` edges are left out.
    """
    starts = [n for n in state.nodes() if isinstance(n, nodes.AccessNode) and n.data == data]
    if len(starts) < 2 and not any(state.out_degree(n) > 0 and state.in_degree(n) > 0 for n in starts):
        return False
    for start in starts:
        seen = OrderedSet()
        stack = [start]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            if cur is not start and isinstance(cur, nodes.AccessNode) and cur.data == data:
                return True
            stack.extend(e.dst for e in state.out_edges(cur) if e not in severed)
    return False


def _is_accumulator_group(
    group: list[nodes.Node], state: SDFGState, sdfg: SDFG, severed: frozenset = frozenset()
) -> bool:
    """True if ``group`` contains a transient scalar that is both read and written
    in the same state, indicating a loop-carried accumulator update. Per-iteration
    transient temporaries (produced and consumed within one iteration) are excluded
    because they have no self-path.
    """
    data_nodes = [n for n in group if isinstance(n, nodes.AccessNode)]
    written_data = {n.data for n in data_nodes if state.in_degree(n) > 0}
    for data in written_data:
        desc = sdfg.arrays.get(data)
        if desc is None or desc.transient is False:
            continue
        if _has_self_path(state, data, severed):
            return True
    return False


def _written_data(groups: list[list[nodes.Node]], state: SDFGState) -> set[str]:
    """Containers written by AccessNodes in ``groups``."""
    return {n.data for g in groups for n in g if isinstance(n, nodes.AccessNode) and state.in_degree(n) > 0}


def _consumed_by_sibling_loop(state: SDFGState, data: set[str]) -> bool:
    """True if a sibling :class:`LoopRegion` in the same parent CFG reads any
    container in ``data``. Used after fission to keep per-element producer loops
    together when a downstream consumer loop reads them, avoiding an unnecessary
    further split.
    """
    loop = state.parent_graph
    if loop is None:
        return False
    parent = loop.parent_graph
    if parent is None:
        return False
    for block in parent.nodes():
        if not isinstance(block, LoopRegion):
            continue
        # Skip the loop itself, and the original loop when this state belongs to one of its
        # fission clones (a clone shares the label, and would otherwise see it as a sibling).
        if block is loop or block.label == loop.label:
            continue
        reads, writes = block_rw(block)
        if reads & data:
            return True
    return False


def _merge_side_write_groups(
    groups: list[list[nodes.Node]],
    state: SDFGState,
    loop_var: str | None,
    sdfg: SDFG,
    sibling_check: bool = True,
    severed: frozenset = frozenset(),
) -> list[list[nodes.Node]]:
    """Merge side-write groups when they are part of a compound reduction body
    (one scalar accumulator group plus multiple per-element side writes) or when
    they feed a sibling consumer loop. Both cases are value-preserving: keeping the
    side-write statements in a single loop preserves their original order, and any
    consumer sees the fully-produced per-element arrays after that loop completes.
    """
    if loop_var is None or len(groups) < 2:
        return groups
    acc_idxs = {i for i, g in enumerate(groups) if _is_accumulator_group(g, state, sdfg, severed)}
    side_idxs = [i for i in range(len(groups)) if i not in acc_idxs]
    if len(side_idxs) <= 1:
        return groups
    side_writes = _written_data([groups[i] for i in side_idxs], state)
    # Merge side writes when an accumulator is present in the same body (the
    # compound-reduction pattern) or when a sibling loop consumes the side writes
    # (so the producer loop should not be split further after fission).
    consumed = _consumed_by_sibling_loop(state, side_writes) if sibling_check else False
    if not acc_idxs and not consumed:
        return groups
    order = {n: i for i, n in enumerate(state.nodes())}
    merged: list[nodes.Node] = []
    kept: list[list[nodes.Node]] = []
    for i, g in enumerate(groups):
        if i in acc_idxs:
            kept.append(g)
        else:
            merged.extend(g)
    if merged:
        seen = set()
        deduped = [n for n in merged if not (n in seen or seen.add(n))]
        kept.append(sorted(deduped, key=lambda n: order[n]))
    return sorted(kept, key=lambda g: order[g[0]])


def independent_groups(
    state: SDFGState,
    loop: LoopRegion | None,
    sdfg: SDFG,
    sibling_check: bool = True,
    severed: frozenset = frozenset(),
) -> list[list[nodes.Node]]:
    """Partition ``state``'s nodes into data-independent groups.

    A *pure input* is an AccessNode with no in-edges whose data is never
    written in the state -- a read-only loop input. Such nodes do not connect
    their consumers (each fissioned loop re-reads the input). Non-input nodes
    are grouped by dataflow connectivity, then groups touching a common
    container that is *written* in the state are merged (RAW/WAW/WAR). Each
    returned group also carries the input nodes feeding it, so cloning then
    pruning to a group keeps a self-contained body.

    When the loop variable is known and a non-transient container is accessed
    *only* per-iteration (``a[loop_var]`` everywhere) the producer/consumer
    bridge through that container is severed in both the dataflow union and
    the container-shared merge: sequential loop fission preserves the value
    in that case. TSVC s221 (``a[i] = a[i] + c[i] * d[i]; b[i] = b[i-1] +
    a[i] + d[i]``) fissions into two loops under this rule.

    Two chains that touch the same written container are merged only when the
    SMT oracle cannot prove their live ranges are disjoint across loop
    iterations. Renaming a chain (giving it a different container name) is no
    longer the only way to make it fissionable.

    :param state: The loop body state.
    :param loop: The enclosing ``LoopRegion``. ``None`` keeps the legacy
        strict-merge behaviour.
    :param sdfg: The SDFG owning ``state``'s data descriptors.
    :param severed: Edges taken as moved to a fresh reader of their source's container (:func:`_per_iter_bridges`):
        the grouping of the rewritten state, without rewriting it.
    :returns: A list of node lists, one per independent group, deterministic.
    """
    order = {n: i for i, n in enumerate(state.nodes())}
    # Hoisted: fixed per loop, was re-parsed for every subset pair of the four-deep nest below.
    loop_bounds = _loop_bounds(loop) if loop is not None and smt_dependence.has_z3() else None
    written = OrderedSet(n.data for n in state.nodes() if isinstance(n, nodes.AccessNode) and is_written(state, n))
    is_input = OrderedSet(
        n
        for n in state.nodes()
        if isinstance(n, nodes.AccessNode) and state.in_degree(n) == 0 and n.data not in written
    )
    core = [n for n in state.nodes() if n not in is_input]
    uf = UnionFind(core)
    loop_var = loop.loop_variable if loop is not None else None

    # Connect non-input nodes by dataflow.
    for e in state.edges():
        if e.src not in is_input and e.dst not in is_input and e not in severed:
            uf.union(e.src, e.dst)

    # Merge groups that touch a container written in the state. A re-read
    # through an input node binds to the group(s) of its consumers.
    def group_of(node):
        if node in is_input:
            return [uf[e.dst] for e in state.out_edges(node) if e.dst not in is_input]
        return [uf[node]]

    for data in written:
        # Skip per-iter non-transient containers for the dependence-aware merge:
        # write-then-read at the same loop index can be safely sequenced into
        # sibling loops (the producer finishes all writes before the consumer
        # reads). The bridges are rewritten in :func:`_fission` to give each clone
        # its own reader. Keep the legacy name-based merge for the *write* nodes
        # of such a container: two overwrites to ``A[i]`` in the same body must
        # stay in one group even after the bridge rewrite severs their ordering
        # edge.
        per_iter_non_transient = False
        if loop_var is not None:
            desc = sdfg.arrays.get(data)
            per_iter_non_transient = (
                desc is not None and not desc.transient and _container_per_iter_only(state, data, loop_var)
            )
        if per_iter_non_transient:
            write_nodes = [
                n for n in state.nodes() if isinstance(n, nodes.AccessNode) and n.data == data and is_written(state, n)
            ]
            reps = []
            for n in write_nodes:
                reps += group_of(n)
            for r in reps[1:]:
                uf.union(reps[0], r)
            continue

        access_nodes = sorted(
            (n for n in state.nodes() if isinstance(n, nodes.AccessNode) and n.data == data), key=lambda n: order[n]
        )
        for i, n1 in enumerate(access_nodes):
            reps1 = group_of(n1)
            if not reps1:
                continue
            subs1 = list(_subsets_at_node(n1, state))
            for n2 in access_nodes[i + 1 :]:
                reps2 = group_of(n2)
                if not reps2:
                    continue
                subs2 = list(_subsets_at_node(n2, state))
                dependent = False
                for sub1, is_w1 in subs1:
                    for sub2, is_w2 in subs2:
                        if is_w1 or is_w2:
                            if _accesses_interfere_across_iterations(loop, sub1, sub2, bounds=loop_bounds):
                                dependent = True
                                break
                    if dependent:
                        break
                if dependent:
                    for r in reps2:
                        uf.union(reps1[0], r)

    classes: dict[nodes.Node, list[nodes.Node]] = {}
    for n in core:
        classes.setdefault(uf[n], []).append(n)
    groups = []
    for members in classes.values():
        member_set = OrderedSet(members)
        feeders = [n for n in is_input if any(e.dst in member_set for e in state.out_edges(n))]
        groups.append(sorted(members + feeders, key=lambda n: order[n]))
    groups = sorted(groups, key=lambda g: order[g[0]])
    return _merge_side_write_groups(groups, state, loop_var, sdfg, sibling_check=sibling_check, severed=severed)


def single_compute_state(loop: LoopRegion) -> SDFGState | None:
    """The loop body's unique non-empty ``SDFGState`` if the body is that
    state plus only empty states joined by unconditional edges; else
    ``None``.

    The dace frontend commonly emits ``empty-state --(idx_index=idx[i])-->
    compute-state`` for an indirect (gather/scatter) loop body: the
    interstate-edge assignments are the indirect-access index symbols (by
    convention these body edges only ever carry indirection symbols, never
    computation, and -- being structured control flow -- never a condition).
    They are loop-body-local and side-effect-free, so node-group fission
    still applies to the single compute state -- the empty states and the
    symbol-defining edges ride along unchanged in every clone (``_fission``
    deep-copies the whole loop), porting each tasklet together with the
    symbols it needs.

    Refuses (returns ``None``) when any body iedge carries a **stateful**
    assignment -- one whose RHS references the LHS, like
    ``k := k + 1`` (a counter recurrence). Cloning the loop for fission
    would duplicate the increment in every sibling, so a body that
    semantically does ``k += 1`` per iter would do ``k += 1`` × N_siblings
    per iter and produce wrong values for any downstream consumer reading
    ``k`` (TSVC ``s126``). Side-effect-free derivations like
    ``idx_index := idx[i]`` do not reference their own LHS and remain
    fissionable -- each sibling rederives the same value from arrays.

    :param loop: The loop whose body shape is inspected.
    :returns: The sole compute ``SDFGState``, or ``None`` if the body is not
        of that shape.
    """
    blocks = list(loop.nodes())
    if any(not isinstance(b, SDFGState) for b in blocks):
        return None
    nonempty = [s for s in blocks if s.nodes()]
    if len(nonempty) != 1:
        return None
    return None if has_stateful_assignment(loop) else nonempty[0]


def has_stateful_assignment(loop: LoopRegion) -> bool:
    """Whether a body edge assigns a symbol from itself (``k := k + 1``): every clone would repeat the increment."""
    for e in loop.edges():
        for lhs, rhs in (e.data.assignments or {}).items():
            try:
                rhs_free = {str(s) for s in symbolic.pystr_to_symbolic(rhs).free_symbols}
            except Exception:
                rhs_free = {lhs}  # conservative: assume self-reference on parse failure
            if lhs in rhs_free:
                return True
    return False


def conditional_body(loop: LoopRegion) -> ConditionalBlock | None:
    """The body's only non-empty block, if it is a ``ConditionalBlock`` of one-state branches in a linear chain of
    empty states whose edges assign no symbol from itself."""
    if linear_blocks(loop, allow_assignments=True) is None or has_stateful_assignment(loop):
        return None
    blocks = [b for b in loop.nodes() if not isinstance(b, SDFGState) or b.nodes()]
    if len(blocks) != 1 or not isinstance(blocks[0], ConditionalBlock):
        return None
    if any(len(br.nodes()) != 1 or not isinstance(br.nodes()[0], SDFGState) for cond, br in blocks[0].branches):
        return None
    return blocks[0]


def conditional_groups(loop: LoopRegion) -> list[list[OrderedSet[int]]] | None:
    """Split ``for: if c: A1; B1 else: A2; B2`` into one loop per group, each holding its own copy of the if/else.

    Each branch state is partitioned by :func:`independent_groups`; groups of any branches that touch a common
    written container join. Refused when the guard (branch conditions and body edge assignments) reads anything a
    branch writes, or a group writes nothing.

    :returns: Per group, per branch, the indices of the branch state's nodes the group keeps; ``None`` if < 2 groups.
    """
    cond = conditional_body(loop)
    if cond is None or not loop_analysis.fixed_iteration_space(loop):
        return None
    parts: list[tuple[int, OrderedSet[int], set[str], set[str]]] = []
    for bi, branch in enumerate(br for c, br in cond.branches):
        state = branch.nodes()[0]
        index = {n: i for i, n in enumerate(state.nodes())}
        for group in independent_groups(state, loop, loop.sdfg, sibling_check=False):
            data = [n for n in group if isinstance(n, nodes.AccessNode)]
            written = {n.data for n in data if state.in_degree(n) > 0}
            if not written:
                return None
            parts.append((bi, OrderedSet(index[n] for n in group), written, {n.data for n in data}))
    all_written = set().union(*(p[2] for p in parts))
    guard = set().union(*(e.data.read_symbols() for e in loop.edges()))
    guard |= set().union(*(names_read_by_text(c.as_string) for c, br in cond.branches if c is not None))
    if guard & all_written:
        return None
    uf = UnionFind(all_written)
    for part in parts:
        names = sorted(part[3] & all_written)
        for d in names[1:]:
            uf.union(d, names[0])
    classes: dict[str, list[OrderedSet[int]]] = {}
    for bi, kept, written, touched in parts:
        per_branch = classes.setdefault(uf[next(iter(written))], [OrderedSet() for br in cond.branches])
        per_branch[bi] |= kept
    return list(classes.values()) if len(classes) >= 2 else None


def splice_clones(loop: LoopRegion, clones: list[LoopRegion]):
    """Put ``clones`` in ``loop``'s place: pred -> clone0 -> ... -> cloneN -> succ."""
    parent = loop.parent_graph
    in_edges = list(parent.in_edges(loop))
    out_edges = list(parent.out_edges(loop))
    is_start = parent.start_block is loop
    for clone in clones:
        parent.add_node(clone, ensure_unique_name=True)  # derived label; wired by object ref
    for e in in_edges:
        parent.add_edge(e.src, clones[0], copy.deepcopy(e.data))
    for a, b in zip(clones, clones[1:]):
        parent.add_edge(a, b, InterstateEdge())
    for e in out_edges:
        parent.add_edge(clones[-1], e.dst, copy.deepcopy(e.data))
    for e in in_edges + out_edges:
        parent.remove_edge(e)
    parent.remove_node(loop)
    if is_start:
        parent.start_block = parent.node_id(clones[0])


def block_rw(block: ControlFlowBlock) -> tuple[set[str], set[str]]:
    """Recursively collect (reads, writes) data containers of a CFG block.

    A block also reads every name in its memlets, branch conditions, loop headers and interstate edges (a guard
    ``if s:`` reads ``s`` without an access node), and a region writes each symbol assigned inside it.

    :param block: An ``SDFGState`` or control-flow region.
    :returns: ``(reads, writes)`` sets of data-container and symbol names.
    """
    reads: set[str] = set(block.used_symbols(all_symbols=True))
    writes: set[str] = set()
    if not isinstance(block, SDFGState):
        writes.update(k for e in block.all_interstate_edges() for k in e.data.assignments)
    states = [block] if isinstance(block, SDFGState) else list(block.states())
    for st in states:
        for n in st.nodes():
            if isinstance(n, nodes.AccessNode):
                if is_written(st, n):
                    writes.add(n.data)
                if st.out_degree(n) > 0 or st.in_degree(n) == 0:
                    reads.add(n.data)
    return reads, writes


def plain_edge(edge, allow_assignments: bool) -> bool:
    """An unconditional body edge, assignment-free unless ``allow_assignments``."""
    if edge.data.assignments and not allow_assignments:
        return False
    return edge.data.condition.as_string in ("1", "True", "(1)")


def edge_data_by_ends(region) -> dict:
    """``(src, dst) -> edge data`` for every edge of ``region``."""
    return {(e.src, e.dst): e.data for e in region.edges()}


def linear_blocks(loop: ControlFlowRegion, allow_assignments: bool = False) -> list | None:
    """Return ``loop``'s body blocks in execution order if it is a simple
    linear chain of unconditional edges, assignment-free unless ``allow_assignments``; else ``None``.

    :param loop: The loop or other region whose CFG is inspected.
    :param allow_assignments: Accept edges that assign symbols; the caller keeps each such edge inside one group.
    :returns: The ordered block list, or ``None`` if not a plain chain.
    """
    blocks = list(loop.nodes())
    edges = list(loop.edges())
    if not blocks or len(edges) != len(blocks) - 1:
        return None
    if not all(plain_edge(e, allow_assignments) for e in edges):
        return None
    succ = {e.src: e.dst for e in edges}
    order = [loop.start_block]
    while order[-1] in succ:
        order.append(succ[order[-1]])
    return order if len(order) == len(blocks) else None


def independent_block_groups(loop: LoopRegion) -> list[list] | None:
    """Partition ``loop``'s body blocks into data-independent groups.

    Only a plain linear chain of >= 2 blocks qualifies. Blocks touching a
    common written container are merged (a real dependency); read-only
    sharing does not merge. This realizes perfect-loop-nesting for loops:
    distribute the parent loop over its independent inner blocks.

    :param loop: The parent loop.
    :returns: Ordered list of block groups, or ``None`` if not applicable.
    """
    order = linear_blocks(loop)
    if order is None or len(order) < 2:
        return None
    # A nested SDFG's body chain comes here too, and it has no header to outrun
    if isinstance(loop, LoopRegion) and not loop_analysis.fixed_iteration_space(loop):
        return None
    pos = {b: i for i, b in enumerate(order)}
    rw = {b: block_rw(b) for b in order}
    uf = UnionFind(order)
    written: set[str] = set()
    for _r, w in rw.values():
        written |= w
    for data in written:
        touch = [b for b in order if data in rw[b][0] or data in rw[b][1]]
        for b in touch[1:]:
            uf.union(b, touch[0])

    classes: dict = {}
    for b in order:
        classes.setdefault(uf[b], []).append(b)
    groups = sorted((sorted(g, key=lambda b: pos[b]) for g in classes.values()), key=lambda g: pos[g[0]])
    return groups if len(groups) >= 2 else None


@transformation.explicit_cf_compatible
class LoopFission(ppl.Pass):
    """Distribute a loop into one loop per independent group.

    Three shapes: a single-body-``SDFGState`` loop split by independent node
    groups, a body that is one if/else split by the independent groups of its
    branch states (each loop keeps its own copy of the guard), and a
    multi-block linear body split by independent blocks
    (perfect-loop-nesting for loops -- the LoopRegion analogue of how
    map-side ``NestedMapFission`` delegates to ``MapFission``).
    """

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.States | ppl.Modifies.Nodes | ppl.Modifies.Edges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self):
        return set()

    def apply_pass(self, sdfg: SDFG, _pipeline_results: dict[str, Any]) -> int | None:
        """Fission every qualifying loop in ``sdfg``.

        :param sdfg: The SDFG to transform in place.
        :returns: Number of loops fissioned, or ``None`` if none.
        """
        # Maximal fission (perfect loop nesting): fissioning an inner loop
        # turns its parent's body from a single block into several independent
        # blocks, which then makes the parent itself fissionable. A single
        # outer-to-inner sweep distributes only the inner loop -- the parent is
        # visited before its body splits -- so re-sweep until nothing more
        # fissions. The goal is that every leaf computation ends up enclosed by
        # its own complete loop nest. Each fission rebuilds the CFG, so restart
        # the scan after applying one.
        count = 0
        changed = True
        while changed:
            changed = False
            for loop in list(sdfg.all_control_flow_regions(recursive=True)):
                if isinstance(loop, LoopRegion) and self.fission(loop):
                    count += 1
                    changed = True
                    break
        return count or None

    @staticmethod
    def can_fission(loop: LoopRegion) -> bool:
        """Whether :meth:`fission` would split ``loop``; the graph is not touched.

        :param loop: The loop to judge.
        """
        if len(loop_analysis.ordered_side_effects(loop)) > 1:
            return False  # split, one loop would run its side effects before the other's
        if single_compute_state(loop) is not None:
            return loop_analysis.fixed_iteration_space(loop) and _fissions_after_bridge_rewrite(loop, loop.sdfg)
        return conditional_groups(loop) is not None or independent_block_groups(loop) is not None

    @staticmethod
    def fission(loop: LoopRegion) -> bool:
        """Split ``loop`` into one loop per independent group.

        :param loop: The loop to distribute.
        :returns: Whether it split; if not, the graph is unchanged.
        """
        sdfg = loop.sdfg
        if len(loop_analysis.ordered_side_effects(loop)) > 1:
            return False  # split, one loop would run its side effects before the other's
        compute = single_compute_state(loop)
        if compute is not None:
            # Decide without rewriting, then mutate: the bridge rewrite is only sound once the fission
            # separates producer and consumer into their own loops, so a loop that turns out not to
            # fission must come out exactly as it went in.
            if not loop_analysis.fixed_iteration_space(loop) or not _fissions_after_bridge_rewrite(loop, sdfg):
                return False
            _rewrite_per_iter_bridges(compute, loop.loop_variable, sdfg)
            LoopFission._fission(loop, compute, sdfg)
            return True
        branch_groups = conditional_groups(loop)
        if branch_groups is not None:
            LoopFission.fission_conditional(loop, branch_groups)
            return True
        groups = independent_block_groups(loop)
        if groups is None:
            return False
        LoopFission._fission_blocks(loop, groups)
        return True

    @staticmethod
    def fission_conditional(loop: LoopRegion, groups: list[list[OrderedSet[int]]]):
        """One copy of ``loop`` per group, each branch state of its if/else pruned to the nodes the group keeps."""
        cidx = list(loop.nodes()).index(conditional_body(loop))
        clones: list[LoopRegion] = []
        for gi in range(len(groups)):
            clone = copy.deepcopy(loop)
            clone.label = f"{loop.label}_fis{gi}"
            clones.append(clone)
        # Prune once spliced: a state reads its SDFG's descriptors (tokens) when a node goes.
        splice_clones(loop, clones)
        for clone, keep in zip(clones, groups):
            for (cond, branch), kept in zip(list(clone.nodes())[cidx].branches, keep):
                state = branch.nodes()[0]
                for n in [n for i, n in enumerate(state.nodes()) if i not in kept]:
                    state.remove_node(n)

    @staticmethod
    def _fission_blocks(loop: LoopRegion, groups: list[list]):
        """Distribute ``loop`` over independent body-block groups."""
        orig_order = linear_blocks(loop, allow_assignments=True)
        keep_idx = [sorted(required(orig_order).index(b) for b in g) for g in groups]
        order = required(orig_order)
        # The last group keeping a block takes the block itself, as ``loop`` is dropped below; only a block a later
        # group keeps too is copied.
        last_group = {order[i]: gi for gi, idxs in enumerate(keep_idx) for i in idxs}
        # An edge between two blocks that stay adjacent keeps its data (a symbol it assigns feeds the next block).
        kept_edges = edge_data_by_ends(loop)
        # The dependence model charges an edge's assignments to the block it enters: they travel with that block.
        entering = {dst: data for (_, dst), data in kept_edges.items() if data.assignments}
        # The loop without its body, copied once per group: a body split n ways is not copied n times whole.
        memo = {id(b): b for b in loop.nodes()}
        memo.update((id(e.data), e.data) for e in loop.edges())
        shell = copy.deepcopy(loop, memo)
        for b in list(shell.nodes()):
            shell.remove_node(b)

        position = {b: i for i, b in enumerate(loop.nodes())}

        clones: list[LoopRegion] = []
        for gi, idxs in enumerate(keep_idx):
            clone = copy.deepcopy(shell)
            clone.label = f"{loop.label}_fis{gi}"
            originals = [order[i] for i in idxs]
            # Added in the loop's own block order, as a pruned copy of the loop holds them.
            claimed = {}
            for b in sorted(originals, key=position.__getitem__):
                if last_group[b] == gi:
                    # Leaves ``loop``, and the CFG list with it, before the clone claims it.
                    loop.remove_node(b)
                    claimed[b] = b
                else:
                    claimed[b] = copy.deepcopy(b)
                clone.add_node(claimed[b])
            for a, b in zip(originals, originals[1:]):
                data = kept_edges.get((a, b))
                if data is None:
                    data = copy.deepcopy(entering[b]) if b in entering else InterstateEdge()
                elif claimed[a] is not a or claimed[b] is not b:
                    data = copy.deepcopy(data)
                clone.add_edge(claimed[a], claimed[b], data)
            first = originals[0]
            if first in entering:
                entry = clone.add_state(f"{clone.label}_entry", is_start_block=True)
                clone.add_edge(entry, claimed[first], copy.deepcopy(entering[first]))
            else:
                clone.start_block = clone.node_id(claimed[first])
            clones.append(clone)

        splice_clones(loop, clones)

    @staticmethod
    def _fission(loop: LoopRegion, compute: SDFGState, sdfg: SDFG):
        """Replace ``loop`` with one header-replicated loop per independent
        node group of its single compute state.

        :param loop: The loop to distribute.
        :param compute: ``loop``'s sole non-empty body state (any empty no-op
            states ride along unchanged in every clone).
        """
        cidx = list(loop.nodes()).index(compute)
        ngroups = len(independent_groups(compute, loop, sdfg, sibling_check=False))

        clones: list[LoopRegion] = []
        for gi in range(ngroups):
            clone = copy.deepcopy(loop)
            clone.label = f"{loop.label}_fis{gi}"
            clones.append(clone)
        # Prune once spliced: a state reads its SDFG's descriptors (tokens) when a node goes.
        splice_clones(loop, clones)
        for gi, clone in enumerate(clones):
            cstate = list(clone.nodes())[cidx]
            keep = set(independent_groups(cstate, clone, sdfg, sibling_check=False)[gi])
            for n in [n for n in cstate.nodes() if n not in keep]:
                cstate.remove_node(n)
