# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Hoist a map-invariant guarding conditional out of its enclosing map.

The map analogue of ``MoveLoopInvariantIfUp`` and the inverse of
``MoveIfIntoMap``: a parallel map whose body is a single ``NestedSDFG`` that
contains only a guarding ``ConditionalBlock`` whose condition does not depend
on the map parameters::

    map[p0, p1]: { NSDFG: if c: A else: B }

becomes, with one copy of the map per branch::

    if c: { map[p0, p1]: A }  else: { map[p0, p1]: B }

The condition leaves the per-element body and is evaluated once, above the
map. This is value-preserving exactly when ``c`` is invariant w.r.t. the map
parameters (it picks the same branch for every element), so the whole map runs
one branch or the other -- identical to guarding each element with the same
invariant condition.

Invariance is judged **per map**, not per nest. In a chain the guard belongs
directly outside the innermost map whose parameters it does not read::

    map i: { map j: { if a[i] > 0: ... } }

``a[i]`` varies with ``i`` but is constant across ``j``, so the guard is hoisted
out of ``j`` and lands between the two maps::

    map i: { if a[i] > 0: { map j: ... } }

Repeated application walks a guard outward one map at a time and stops at the
first level whose parameters it reads.

Conservative -- only fires when:

* the map's body is a single ``NestedSDFG`` whose only non-empty block is the
  ``ConditionalBlock`` (any number of branches, with or without an ``else``);
* every branch condition is invariant w.r.t. *that map's* parameters -- either
  because it resolves through the ``NestedSDFG`` ``symbol_mapping`` to symbols
  that are not map parameters, or because it reads only interstate-assigned
  symbols whose defining expressions in turn read data through memlets whose
  subsets do not mention a map parameter;
* for a map at the top level of its state, the state holds nothing but that map
  and the ``AccessNode`` s wired through it (so the whole state can be replaced
  by the hoisted conditional). A state with more maps is split first, upstream
  map first, until the guarded map has a state of its own.

A map whose body holds several guards, or unguarded work beside one, unswitches when every guard in it is a single
``if`` branch, all conditions are provably equal (:func:`~dace.symbolic.guards_equal`) and map-invariant, and no node
of the map writes what a condition reads: ``map: { B; NSDFG: if c: A }`` becomes
``if c: { map: { B; A } } else: { map: { B } }``, and ``map: { if c: A; if c: B }`` becomes ``if c: { map: { A; B } }``.

Anything else is a no-op.
"""

import copy
import re
from typing import Any

from dace import SDFG, dtypes, properties, symbolic
from dace import data as dt
from dace.data import Scalar
from dace.properties import CodeBlock
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import SubgraphView
from dace.sdfg.narrowing import as_map_entry
from dace.sdfg.nodes import AccessNode, MapEntry, MapExit, NestedSDFG, Tasklet
from dace.sdfg.propagation import propagate_memlets_sdfg
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.sdfg import InterstateEdge
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.helpers import nest_state_subgraph, state_fission
from dace.transformation.interstate.move_loop_invariant_if_up import MoveLoopInvariantIfUp, decide_known_guards
from dace.transformation.passes.analysis.analysis import names_read_by_text
from dace.transformation.passes.canonicalize.merge_guards import MergeGuards


def _identifiers(expr: str) -> set[str]:
    """Every bare identifier appearing in an expression source.

    Used instead of sympy free symbols because a lifted expression may contain
    a subscripted data access (``a[i]``), which sympy does not read as a symbol.

    :param expr: The expression source.
    :returns: The identifier names it mentions.
    """
    return set(re.findall(r"\b[A-Za-z_]\w*\b", expr))


def single_meaningful_conditional(inner: SDFG) -> ConditionalBlock | None:
    """The inner SDFG's sole ``ConditionalBlock`` if every other block is an
    empty ``SDFGState``; else ``None``.

    :param inner: A map body's nested SDFG.
    :returns: The guarding ``ConditionalBlock`` or ``None``.
    """
    cbs = [b for b in inner.nodes() if isinstance(b, ConditionalBlock)]
    if len(cbs) != 1:
        return None
    for b in inner.nodes():
        if b is cbs[0]:
            continue
        if not isinstance(b, SDFGState) or b.number_of_nodes() != 0:
            return None
    return cbs[0]


def resolve_through_mapping(cond: CodeBlock, symbol_mapping: dict[str, Any]) -> tuple[str, set[str]]:
    """Rewrite ``cond`` from inner-SDFG symbol names to the enclosing scope's
    names via ``symbol_mapping`` and return its resolved free symbols.

    :param cond: The branch condition (in inner-SDFG symbol names).
    :param symbol_mapping: The nested SDFG's inner-to-outer symbol mapping.
    :returns: ``(resolved_condition_string, resolved_free_symbol_names)``.
    """
    expr = symbolic.pystr_to_symbolic(cond.as_string)
    # Simultaneous: the outer names may swap the inner ones (``{i: j, j: i}``).
    repl = {
        s: symbolic.pystr_to_symbolic(str(symbol_mapping[str(s)]))
        for s in expr.free_symbols
        if str(s) in symbol_mapping and str(symbol_mapping[str(s)]) != str(s)
    }
    resolved = expr.subs(repl, simultaneous=True) if repl else expr
    return symbolic.symstr(resolved), {str(s) for s in resolved.free_symbols}


def _inner_assignments(ns: NestedSDFG) -> dict[str, str]:
    """Every symbol assigned on an interstate edge inside a map body, mapped to
    its defining expression.

    :param ns: The map body's nested SDFG.
    :returns: ``{symbol: rhs_expression}``; a symbol assigned more than once
              maps to ``None`` (it is not a single stable definition).
    """
    defs: dict[str, str] = {}
    for e in ns.sdfg.all_interstate_edges():
        for lhs, rhs in e.data.assignments.items():
            defs[lhs] = None if lhs in defs else rhs
    return defs


def _connector_reads(ns: NestedSDFG, state: SDFGState) -> dict[str, set[str]]:
    """The free symbols of the memlet subset feeding each of ``ns``'s inputs.

    An interstate assignment inside the body may read one of these connectors
    by name; whether that read is map-invariant is decided by whether the
    memlet bringing the data in mentions a map parameter.

    :param ns: The nested SDFG node.
    :param state: The state ``ns`` lives in.
    :returns: ``{connector_name: symbols_used_by_its_incoming_memlet}``.
    """
    reads: dict[str, set[str]] = {}
    for e in state.in_edges(ns):
        if e.dst_conn is None or e.data.is_empty():
            continue
        syms = {str(s) for s in e.data.subset.free_symbols} if e.data.subset is not None else set()
        reads[e.dst_conn] = syms
    return reads


def _condition_invariant(
    cond: CodeBlock, ns: NestedSDFG, state: SDFGState, map_params: set[str], allow_inner_defs: bool = True
) -> bool:
    """Report whether ``cond`` picks the same branch for every element of the map.

    A condition symbol qualifies in one of two ways:

    * it is threaded in through ``symbol_mapping``, and once resolved to the
      enclosing scope's names it mentions no map parameter; or
    * it is defined by an interstate assignment inside the body, and every name
      that definition reads is itself invariant -- a data container entering
      through a connector whose memlet subset is free of map parameters (the
      ``a[i]`` read inside ``map j``), or another qualifying symbol.

    Anything else -- a symbol defined nowhere visible, a multiply-assigned
    symbol, or a read whose memlet is indexed by a map parameter (a genuine
    per-element mask) -- is not invariant.

    :param cond: The branch condition, in inner-SDFG names.
    :param ns: The map body's nested SDFG.
    :param state: The state ``ns`` lives in.
    :param map_params: Parameter names of the map being hoisted out of.
    :param allow_inner_defs: Whether a condition symbol may be defined by an
        interstate assignment inside the body. Only the isolation path may
        allow this -- it lifts those definitions to the new level. The plain
        hoist re-expresses the condition through ``symbol_mapping`` alone, so
        accepting a body-defined symbol there would move the guard and strand
        its definition behind, leaving the symbol undefined at the new scope.
    :returns: ``True`` if the condition is invariant w.r.t. ``map_params``.
    """
    defs = _inner_assignments(ns)
    reads = _connector_reads(ns, state)
    mapping = ns.symbol_mapping
    # The hoisted guard runs where the map entry is. At host level it can only read data the host can.
    entry = state.entry_node(ns)
    host_level = entry is not None and not is_devicelevel_gpu(state.sdfg, state, entry)

    def readable_at_guard(conn: str) -> bool:
        if not host_level:
            return True
        for e in state.in_edges_by_connector(ns, conn):
            source = state.memlet_path(e)[0].src
            if isinstance(source, AccessNode) and not dtypes.can_access(
                dtypes.ScheduleType.CPU_Multicore, source.desc(state.sdfg).storage
            ):
                return False
        return True

    def written_in_body(conn: str) -> bool:
        # A container the map body itself writes (a demoted guard staged in from ``cond[i]``) holds a value per
        # element, however plainly the connector's own memlet reads it. One the state writes beside the map (a copy
        # into it) is not there above the state, where the hoisted guard would read it.
        for e in state.in_edges_by_connector(ns, conn):
            source = state.memlet_path(e)[0].src
            if isinstance(source, AccessNode) and state.in_degree(source) > 0:
                return True
        return False

    def qualifies(name: str, depth: int) -> bool:
        if depth > 8:  # pathological definition chain; refuse rather than recurse
            return False
        # A body-local definition SHADOWS the value threaded in through
        # ``symbol_mapping``, so it has to be consulted first. Reading the
        # mapping first would call a symbol invariant on the strength of its
        # outer value while the body reassigns it per element.
        if name in defs:
            rhs = defs[name]
            if rhs is None or not allow_inner_defs:
                return False
            return all(qualifies(s, depth + 1) for s in _free_names(rhs))
        if name in mapping:
            resolved, resolved_syms = resolve_through_mapping(CodeBlock(name), mapping)
            return not (resolved_syms & map_params)
        if name in reads:
            # A data container read through a connector: invariant exactly when
            # the memlet that brings it in does not index by a map parameter and
            # the body does not write it.
            return (
                not (reads[name] & map_params)
                and name not in ns.out_connectors
                and not written_in_body(name)
                and readable_at_guard(name)
            )
        # Not a map parameter and not defined anywhere we can see: it is an
        # outer-scope symbol, constant for the whole map.
        return name not in map_params

    return all(qualifies(s, 0) for s in {str(x) for x in cond.get_free_symbols()})


def _free_names(expr: str) -> frozenset[str]:
    """The names an interstate-assignment right-hand side reads, containers it subscripts (``a`` in ``a[i]``) included.

    :param expr: The expression source.
    :returns: The set of names it reads.
    """
    return names_read_by_text(expr)


def _match(
    sdfg: SDFG, require_full_hoist: bool = False, target: MapEntry | None = None
) -> tuple[SDFGState, MapEntry, NestedSDFG, ConditionalBlock] | None:
    """Find a single-map state whose map body is one ``NestedSDFG`` guarding a
    map-invariant ``ConditionalBlock``.

    :param sdfg: The SDFG to scan (recursively).
    :returns: ``(state, map_entry, nsdfg, cond_block)`` or ``None``.
    """
    # ``allow_inner_defs=False``: this path re-expresses the condition through
    # ``symbol_mapping`` only, so a body-defined condition symbol would be left
    # behind undefined. Those reach the guard via ``_match_inner`` instead.
    for st, me, ns, cb in hoist_candidates(sdfg, False, require_full_hoist, target):
        if st.entry_node(me) is None and _sole_top_level_map(st, me):
            return st, me, ns, cb
    return None


def _sole_top_level_map(st: SDFGState, me: MapEntry) -> bool:
    """Whether ``me`` is the only top-level map of ``st`` and every other top-level node is an access node wired
    through it, so the whole state can be replaced by a conditional."""
    top = [n for n in st.nodes() if st.entry_node(n) is None]
    if len([n for n in top if isinstance(n, MapEntry)]) != 1:
        return False
    if any(not isinstance(n, (MapEntry, MapExit, AccessNode)) for n in top):
        return False
    # Every top-level node must actually be wired through the map. Being an
    # AccessNode is not enough: a second, map-free component in the same
    # state (the ``a -> b`` copy StateFusion merges in for ``b[:] = a[:]``)
    # would be swept into the conditional along with the map, so with a
    # single-branch guard it would stop running when the guard is false --
    # silently wrong, since it was unconditional before.
    mx = st.exit_node(me)
    for n in top:
        if n is me or n is mx:
            continue
        if not any(e.dst is me for e in st.out_edges(n)) and not any(e.src is mx for e in st.in_edges(n)):
            return False
    return True


def match_equal_guards(
    sdfg: SDFG, target: MapEntry | None = None
) -> tuple[SDFGState, MapEntry, list[NestedSDFG]] | None:
    """A single-map state whose map body holds unguarded work next to guard nested SDFGs that unswitch together
    (module docstring); ``(state, map_entry, guard_nsdfgs)`` or ``None``."""
    for sd in sdfg.all_sdfgs_recursive():
        for st in sd.states():
            for me in [n for n in st.nodes() if isinstance(n, MapEntry) and st.entry_node(n) is None]:
                if target is not None and me is not target:
                    continue
                guards = _equal_guards_at(st, me)
                if guards is not None and _sole_top_level_map(st, me):
                    return st, me, guards
    return None


def _equal_guards_at(st: SDFGState, me: MapEntry) -> list[NestedSDFG] | None:
    """The guard nested SDFGs of ``me``'s body if they unswitch together with the rest of the body, else ``None``."""
    body = [n for n in st.nodes() if st.entry_node(n) is me]
    if any(not isinstance(n, (NestedSDFG, Tasklet, AccessNode, MapExit)) for n in body):
        return None
    guards: list[NestedSDFG] = []
    conditions: list[str] = []
    for ns in (n for n in body if isinstance(n, NestedSDFG)):
        cb = single_meaningful_conditional(ns.sdfg)
        if cb is None or len(cb.branches) != 1 or cb.branches[0][0] is None or not cb.branches[0][1].nodes():
            continue
        guards.append(ns)
        conditions.append(_outer_condition(st, ns, cb.branches[0][0]))
    unguarded = any(isinstance(n, (Tasklet, NestedSDFG)) and n not in guards for n in body)
    # A lone guard with nothing beside it is ``_match``'s case.
    if not guards or (len(guards) == 1 and not unguarded):
        return None
    if not all(symbolic.guards_equal(conditions[0], c) for c in conditions[1:]):
        return None
    map_params = {str(p) for p in me.map.params}
    mx = st.exit_node(me)
    written = {e.data.data for e in st.in_edges(mx) if e.data.data is not None}
    written |= {n.data for n in body if isinstance(n, AccessNode) and st.in_degree(n) > 0}
    for ns in guards:
        # The arm without the guards drops them, and what the body reads of their value with them
        for e in st.out_edges(ns):
            if isinstance(e.dst, AccessNode) and any(
                o.dst is not mx and o.dst not in guards for o in st.out_edges(e.dst)
            ):
                return None
        cond = single_meaningful_conditional(ns.sdfg).branches[0][0]
        if not _condition_invariant(cond, ns, st, map_params, allow_inner_defs=False):
            return None
        names = {str(x) for x in cond.get_free_symbols()}
        for e in st.in_edges(ns):
            if e.dst_conn in names and (e.data.data in written or _source_written(st, e, written)):
                return None
    return guards


def _source_written(st: SDFGState, edge, written: set[str]) -> bool:
    """Whether the container at the outer end of ``edge``'s memlet path is written by the map."""
    source = st.memlet_path(edge)[0].src
    return isinstance(source, AccessNode) and source.data in written


def _outer_condition(st: SDFGState, ns: NestedSDFG, cond: CodeBlock) -> str:
    """``cond`` in the names of the scope outside the map: symbols through ``symbol_mapping``, connectors as the
    element the map brings in."""
    resolved, resolved_syms = resolve_through_mapping(cond, ns.symbol_mapping)
    for e in st.in_edges(ns):
        if e.dst_conn is not None and not e.data.is_empty() and e.dst_conn in _identifiers(resolved):
            outer = e.data.data
            # A subscripted connector is the whole outer array: its own subscript already names the element.
            whole = isinstance(st.sdfg.arrays[outer], Scalar) or e.dst_conn in symbolic.arrays(resolved)
            resolved = _substitute_name(resolved, e.dst_conn, outer if whole else f"{outer}[{e.data.subset}]")
    return resolved


def _branch_holds_a_map(cb: ConditionalBlock) -> bool:
    """Report whether any branch of the conditional contains a map.

    :param cb: The guarding conditional block.
    :returns: ``True`` if a ``MapEntry`` appears in any branch.
    """
    return any(isinstance(n, MapEntry) for cond, branch in cb.branches for bst in branch.states() for n in bst.nodes())


def _enclosing_map_params(st: SDFGState, me: MapEntry) -> set[str]:
    """Parameters of every map enclosing ``me`` in its own state.

    :param st: The state holding the map.
    :param me: The innermost map entry.
    :returns: The union of the enclosing maps' parameter names.
    """
    params: set[str] = set()
    scope = st.entry_node(me)
    while scope is not None:
        params |= {str(p) for p in as_map_entry(scope).map.params}
        scope = st.entry_node(scope)
    return params


def hoist_candidates(
    sdfg: SDFG, allow_inner_defs: bool = True, require_full_hoist: bool = False, target: MapEntry | None = None
):
    """Yield every ``(state, map_entry, nsdfg, cond_block)`` whose guard is
    invariant w.r.t. that map's own parameters, at any scope depth.

    :param sdfg: The SDFG to scan (recursively).
    :param allow_inner_defs: Whether a condition symbol may be body-defined.
    :param require_full_hoist: Accept only guards that clear the *whole* map
        chain -- invariant w.r.t. every enclosing map's parameters too, so the
        nest is not split partway up.
    :param target: Yield only the candidate at this map entry, if given.
    :returns: An iterator of candidate tuples.
    """
    # ``states()`` stops at the nested-SDFG boundary, so recurse explicitly:
    # after an inner map is isolated, its guard lives one nesting level down.
    for sd in sdfg.all_sdfgs_recursive():
        for st in sd.states():
            for me in [n for n in st.nodes() if isinstance(n, MapEntry) and (target is None or n is target)]:
                cand = hoistable_at(st, me, allow_inner_defs, require_full_hoist)
                if cand is not None:
                    yield cand


def hoistable_at(
    st: SDFGState, me: MapEntry, allow_inner_defs: bool, require_full_hoist: bool
) -> tuple[SDFGState, MapEntry, NestedSDFG, ConditionalBlock] | None:
    """The candidate at ``me`` if :func:`hoist_candidates` would yield it."""
    cand = _candidate_at(st, me, allow_inner_defs)
    if cand is None:
        return None
    # A guard whose branch still contains a map is exactly what
    # ``MoveIfIntoMap`` produces when it pushes a guard down to
    # co-locate inner maps for fusion. Hoisting it back one level
    # would undo that and the two passes would trade the guard back
    # and forth. Taking it only when it clears the ENTIRE chain
    # breaks the tie: the guard leaves the nest altogether, which
    # is a strict win and not a move ``MoveIfIntoMap`` will reverse
    # (it only ever pushes a guard into maps below it).
    if require_full_hoist or _branch_holds_a_map(cand[3]):
        outer = _enclosing_map_params(st, me)
        if outer and not all(
            _condition_invariant(c, cand[2], st, outer, allow_inner_defs)
            for c, branch in cand[3].branches
            if c is not None
        ):
            return None
    return cand


def split_map_producers(sdfg: SDFG, require_full_hoist: bool = False, target: MapEntry | None = None) -> bool:
    """Move the dataflow that only feeds a hoistable map into a state of its own, before it.

    A demoted guard is written into a scalar right before the map that reads it, and state fusion puts that write in
    the map's state, where :func:`_match` refuses the state for holding more than the map. Splitting it off leaves the
    single-map state the hoist needs; the producer still runs first, unconditionally.

    :returns: Whether a state was split.
    """
    for st, me, *guard in hoist_candidates(sdfg, False, require_full_hoist, target):
        if st.entry_node(me) is not None:
            continue
        top = [n for n in st.nodes() if st.entry_node(n) is None]
        if len([n for n in top if isinstance(n, MapEntry)]) != 1:
            continue
        producers = [n for n in top if not isinstance(n, (AccessNode, MapEntry, MapExit))]
        if not producers:
            continue
        after_map = sdutil.find_downstream_nodes(st.exit_node(me), st)
        if any(n in after_map or me not in sdutil.find_downstream_nodes(n, st) for n in producers):
            continue
        state_fission(SubgraphView(st, producers))
        return True
    return False


def split_off_first_map(sdfg: SDFG, require_full_hoist: bool = False, target: MapEntry | None = None) -> bool:
    """Give a hoistable top-level map a state of its own: move the first map of its state, with what it reads, into
    a new state before it.

    Canonicalization pushes every guard into its map, so independent guarded maps share one state, where
    :func:`_match` refuses the state for holding more than the map. A map that nothing else in the state feeds can
    always run first; splitting maps off one at a time, upstream first, leaves single-map states the hoist takes. The
    states merge again after the hoist where they still can (``FuseStates`` in :func:`hoist_invariant_guards`).

    :returns: Whether a state was split.
    """
    for st, me, *guard in hoist_candidates(sdfg, False, require_full_hoist, target):
        if st.entry_node(me) is not None:
            continue
        top_maps = [n for n in st.nodes() if isinstance(n, MapEntry) and st.entry_node(n) is None]
        if len(top_maps) < 2:
            continue
        for first in top_maps:
            upstream = [
                n
                for n in sdutil.find_upstream_nodes(first, st)
                if n is not first and not isinstance(n, AccessNode) and st.entry_node(n) is None
            ]
            if upstream:
                continue
            scope = st.scope_subgraph(first, include_entry=True, include_exit=True).nodes()
            readers = [e.src for e in st.in_edges(first) if isinstance(e.src, AccessNode)]
            # A node other maps write as well would pull them along: running first, this map writes one of its own
            first_exit = st.exit_node(first)
            for edge in st.out_edges(first_exit):
                if any(e.src is not first_exit for e in st.in_edges(edge.dst)):
                    st.remove_edge(edge)
                    st.add_edge(first_exit, edge.src_conn, st.add_access(edge.dst.data), edge.dst_conn, edge.data)
            state_fission(SubgraphView(st, list(scope) + readers))
            return bool(st.nodes())
    return False


def _candidate_at(
    st: SDFGState, me: MapEntry, allow_inner_defs: bool = True
) -> tuple[SDFGState, MapEntry, NestedSDFG, ConditionalBlock] | None:
    """The candidate rooted at one map entry, if it qualifies.

    :param st: The state holding the map.
    :param me: The map entry to test.
    :returns: The candidate tuple, or ``None``.
    """
    body = [n for n in st.nodes() if st.entry_node(n) is me]
    nsdfgs = [n for n in body if isinstance(n, NestedSDFG)]
    if len(nsdfgs) != 1 or any(not isinstance(n, (NestedSDFG, MapExit, AccessNode)) for n in body):
        return None
    ns = nsdfgs[0]
    cb = single_meaningful_conditional(ns.sdfg)
    if cb is None:
        return None
    # A branch containing further maps is NOT a reason to refuse. The condition
    # is evaluated at the conditional, outside every branch-nested map, so it
    # cannot depend on their parameters; invariance w.r.t. the map being hoisted
    # past is the whole soundness requirement and is checked below. Refusing
    # here would pin a fully invariant guard inside the first level of a chain,
    # since after one hoist the guard's own branch always contains the map it
    # just cleared.
    map_params = {str(p) for p in me.map.params}
    if not all(
        _condition_invariant(cond, ns, st, map_params, allow_inner_defs) for cond, _b in cb.branches if cond is not None
    ):
        return None
    # A branch with no blocks has no start block to splice in its place, and
    # ``start_block`` raises on a node-less region rather than returning None.
    if any(not branch.nodes() for cond, branch in cb.branches):
        return None
    return st, me, ns, cb


def _match_inner(
    sdfg: SDFG, require_full_hoist: bool = False, target: MapEntry | None = None
) -> tuple[SDFGState, MapEntry, NestedSDFG, ConditionalBlock] | None:
    """Find a guard that is invariant w.r.t. an *inner* map of a chain, so it
    can be hoisted to sit between that map and its parent.

    :param sdfg: The SDFG to scan (recursively).
    :returns: ``(state, map_entry, nsdfg, cond_block)`` or ``None``.
    """
    for st, me, ns, cb in hoist_candidates(sdfg, True, require_full_hoist, target):
        if st.entry_node(me) is None:
            continue
        if _liftable_prelude(ns, st, {str(p) for p in me.map.params}) is None:
            continue
        return st, me, ns, cb
    return None


def _liftable_prelude(ns: NestedSDFG, state: SDFGState, map_params: set[str]) -> dict[str, str] | None:
    """Re-express the body's interstate assignments in the scope *outside* the map.

    A condition symbol defined inside the body (``__tmp0 = __conn > 0``) has to
    be computable one level out before the guard can move there. Each connector
    name in the definition is replaced by the data expression its memlet reads
    (``__conn`` -> ``a[i]``), which is valid outside the map precisely because
    the invariance check already established that subset mentions no map
    parameter.

    :param ns: The map body's nested SDFG.
    :param state: The state ``ns`` lives in.
    :param map_params: Parameter names of the map being hoisted out of.
    :returns: ``{symbol: outer_expression}``, or ``None`` if any definition
              cannot be expressed outside the map.
    """
    conn_expr: dict[str, str] = {}
    for e in state.in_edges(ns):
        if e.dst_conn is None or e.data.is_empty() or e.data.data is None:
            continue
        if e.data.subset is not None and ({str(s) for s in e.data.subset.free_symbols} & map_params):
            continue
        subset = str(e.data.subset) if e.data.subset is not None else ""
        conn_expr[e.dst_conn] = f"{e.data.data}[{subset}]" if subset else e.data.data

    lifted: dict[str, str] = {}
    for lhs, rhs in _inner_assignments(ns).items():
        if rhs is None:
            return None
        names = _free_names(rhs)
        if names & map_params:
            return None
        expr = rhs
        # A subscripted connector stays: it is the whole array, and the subscript already names the element.
        for name in names - symbolic.arrays(rhs):
            if name in conn_expr:
                expr = _substitute_name(expr, name, conn_expr[name])
            elif name in ns.symbol_mapping:
                expr = _substitute_name(expr, name, str(ns.symbol_mapping[name]))
            elif name in lifted:
                continue
            elif name in _inner_assignments(ns):
                return None  # depends on a definition we have not lifted yet
        lifted[lhs] = expr
    return lifted


def _substitute_name(expr: str, name: str, replacement: str) -> str:
    """Replace a whole-word symbol name inside an expression source.

    Done textually rather than symbolically because the replacement may be a
    subscripted data access (``a[i]``), which is not a sympy symbol.

    :param expr: The expression source.
    :param name: The name to replace.
    :param replacement: The text to put in its place.
    :returns: The rewritten expression source.
    """
    return re.sub(rf"\b{re.escape(name)}\b", f"({replacement})", expr)


def _replace_conditional_with_branch(inner: SDFG, cb_label: str, branch: ControlFlowRegion):
    """Splice ``branch``'s body into ``inner`` in place of the conditional
    block named ``cb_label`` (the inner SDFG's only meaningful block).

    :param inner: The map body's nested SDFG (a copy local to one branch).
    :param cb_label: Label of the conditional block to remove.
    :param branch: The branch control-flow region whose body replaces it.
    """
    cb = next(b for b in inner.nodes() if isinstance(b, ConditionalBlock) and b.label == cb_label)
    cb_was_start = inner.start_block is cb
    in_edges = [(e.src, copy.deepcopy(e.data)) for e in inner.in_edges(cb)]
    out_edges = [(e.dst, copy.deepcopy(e.data)) for e in inner.out_edges(cb)]
    for e in list(inner.in_edges(cb)) + list(inner.out_edges(cb)):
        inner.remove_edge(e)
    inner.remove_node(cb)

    bb = list(branch.nodes())
    bstart = branch.start_block
    node_map = {}
    for b in bb:
        nb = copy.deepcopy(b)
        node_map[b] = nb
        inner.add_node(nb, is_start_block=(cb_was_start and b is bstart), ensure_unique_name=True)
    for e in branch.edges():
        inner.add_edge(node_map[e.src], node_map[e.dst], copy.deepcopy(e.data))
    if cb_was_start:
        inner.start_block = inner.node_id(node_map[bstart])

    # Reconnect the spliced body in place of the conditional. Dropping these
    # would strand it: the guard is only the start block when nothing precedes
    # it, and a prelude state assigning the condition always does.
    for src, data in in_edges:
        inner.add_edge(src, node_map[bstart], data)
    if out_edges:
        sinks = [node_map[b] for b in bb if branch.out_degree(b) == 0] or [node_map[bstart]]
        for dst, data in out_edges:
            for sink in sinks:
                inner.add_edge(sink, dst, copy.deepcopy(data))


@properties.make_properties
@transformation.explicit_cf_compatible
class MoveMapInvariantIfUp(ppl.Pass):
    """Hoist a map-invariant guarding conditional out of its map (fixpoint).

    The inverse of ``MoveIfIntoMap`` and the map analogue of
    ``MoveLoopInvariantIfUp``. Replicates the map once per branch and lifts the
    conditional to the map's parent control-flow graph.

    :param require_full_hoist: All-or-nothing mode: hoist only a guard that
        clears the *entire* enclosing map chain. A guard that stalls between
        two levels of a chain splits the nest there, which on GPU turns one
        kernel into a branch around several launches -- so that target takes
        the hoist only when the whole nest stays intact. On CPU each level
        cleared removes a re-evaluation from an enclosing iteration, so a
        partial hoist is still a win and this stays off.
    """

    CATEGORY: str = "Canonicalization"

    require_full_hoist = properties.Property(
        dtype=bool, default=False, desc="Hoist only guards that clear the entire enclosing map chain."
    )

    def __init__(self, require_full_hoist: bool = False):
        super().__init__()
        self.require_full_hoist = require_full_hoist

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self):
        return set()

    def apply_pass(self, sdfg: SDFG, _pipeline_results: dict[str, Any]) -> int | None:
        """Hoist invariant guards out of their maps until none remain.

        :param sdfg: The SDFG to transform in place.
        :returns: Number of guards hoisted, or ``None`` if none.
        """
        count, structural_changes = self.hoist_guards(sdfg, None)
        return (count + structural_changes) or None

    def apply_to_map(self, state: SDFGState, map_entry: MapEntry) -> bool:
        """Hoist the invariant guard of one map out of that map, leaving every other map's guard in place.

        The steps :meth:`apply_pass` takes to expose the guard (splitting the map's state, nesting an inner map of a
        chain) may change the graph even when the hoist is then refused.

        :param state: The state holding the map.
        :param map_entry: The entry of the map whose guard is hoisted.
        :returns: Whether the guard was hoisted.
        """
        return self.hoist_guards(state.sdfg, map_entry)[0] > 0

    def hoist_guards(self, sdfg: SDFG, target: MapEntry | None) -> tuple[int, int]:
        """Hoist guards out of their maps, only out of ``target`` if given, until none remain.

        :returns: The number of guards hoisted and of structural changes that hoisted none.
        """
        count = 0
        structural_changes = 0
        isolated: set[tuple[int, str]] = set()
        while True:
            m = _match(sdfg, self.require_full_hoist, target)
            if m is not None:
                self._move(*m)
                count += 1
                continue
            equal = match_equal_guards(sdfg, target)
            if equal is not None:
                self._move_equal_guards(*equal)
                count += 1
                continue
            if split_map_producers(sdfg, self.require_full_hoist, target):
                continue
            if split_off_first_map(sdfg, self.require_full_hoist, target):
                continue
            # No top-level candidate left; try to expose one by isolating an
            # inner map of a chain into its own nested SDFG. That makes its
            # state a single-map state, which the top-level path above then
            # hoists on the next iteration.
            inner = _match_inner(sdfg, self.require_full_hoist, target)
            if inner is None:
                break
            # Isolation nests the inner map before it can know whether the
            # guard's definitions re-express against the wrapper's re-based
            # memlets. That nesting is semantics-preserving but structural, so
            # a later refusal must still be reported as a change -- returning
            # "nothing happened" on a modified graph would let downstream
            # stages skip their invalidation. ``isolated`` tracks maps already
            # wrapped so a refusal cannot spin on the same candidate.
            key = (id(inner[0]), inner[1].map.label)
            if key in isolated:
                break
            isolated.add(key)
            progressed = self._isolate_inner_map(*inner)
            if not progressed:
                structural_changes += 1
                break
        return count, structural_changes

    @staticmethod
    def _isolate_inner_map(st: SDFGState, me: MapEntry, ns: NestedSDFG, cb: ConditionalBlock) -> bool:
        """Wrap an inner map in a ``NestedSDFG`` and lift its guard's defining
        assignments to that new level.

        A ``ConditionalBlock`` cannot live inside a map scope -- only dataflow
        nodes can -- so the guard cannot simply be placed between the two maps.
        Wrapping the inner map gives the guard a control-flow graph to land in
        that is still inside the parent map, and reduces the chain case to the
        single-map case handled by ``_move``.

        :param st: The state holding the map chain.
        :param me: The inner map's entry node.
        :param ns: The inner map body's nested SDFG.
        :param cb: The invariant guarding conditional.
        :returns: ``True`` if the map was isolated (caller should re-match).
        """
        map_params = {str(p) for p in me.map.params}
        if _liftable_prelude(ns, st, map_params) is None:
            return False

        subgraph = st.scope_subgraph(me, include_entry=True, include_exit=True)
        wrapper = nest_state_subgraph(st.sdfg, st, subgraph, name=f"{me.map.label}_guard_scope")

        # The guard's definitions now belong one level out, in the wrapper's
        # own CFG; leaving copies behind would keep the condition looking
        # body-defined (and so non-invariant) to the next match.
        inner_ns = next(
            n for w in wrapper.sdfg.states() for n in w.nodes() if isinstance(n, NestedSDFG) and n.sdfg is ns.sdfg
        )
        inner_st = next(w for w in wrapper.sdfg.states() if inner_ns in w.nodes())
        # Recompute against the wrapper's own memlets: nesting re-bases data
        # names and subsets, so expressions built from the outer state would
        # read the wrong element here.
        # ``{}`` means the condition needs nothing lifted (it already reads only
        # outer-scope symbols); only ``None`` means it cannot be expressed here.
        lifted = _liftable_prelude(inner_ns, inner_st, map_params)
        if lifted is None:
            return False
        lifted_types: dict[str, dtypes.typeclass] = {}
        for e in inner_ns.sdfg.all_interstate_edges():
            new_symbols = e.data.new_symbols(inner_ns.sdfg, inner_ns.sdfg.symbols)
            for lhs in list(e.data.assignments.keys()):
                if lhs in lifted:
                    lifted_types[lhs] = inner_ns.sdfg.symbols.get(lhs, new_symbols.get(lhs))
                    del e.data.assignments[lhs]
        for lhs in lifted:
            inner_ns.symbol_mapping[lhs] = symbolic.pystr_to_symbolic(lhs)
            if lhs not in inner_ns.sdfg.symbols:
                inner_ns.sdfg.add_symbol(lhs, lifted_types[lhs])

        if not lifted:
            return True  # nothing to lift; isolating the map was the whole job

        # Put the lifted definitions on the wrapper's entry edge, so they are
        # evaluated once per parent-map element instead of once per inner one.
        pre = wrapper.sdfg.add_state(f"{me.map.label}_guard_pre", is_start_block=True)
        wrapper.sdfg.add_edge(pre, inner_st, InterstateEdge(assignments=lifted))
        for lhs in lifted:
            if lhs not in wrapper.sdfg.symbols:
                wrapper.sdfg.add_symbol(lhs, lifted_types[lhs])

        # The lifted expressions were written in the *outer* scope's names, so
        # any symbol they read (the parent map's parameter in ``a[i]``) has to
        # be threaded into the wrapper -- nesting ran before they existed.
        outer_symbols = st.sdfg.symbols
        for expr in lifted.values():
            for name in _identifiers(expr):
                if name in wrapper.sdfg.arrays or name in lifted:
                    continue
                if name not in wrapper.symbol_mapping:
                    wrapper.symbol_mapping[name] = symbolic.pystr_to_symbolic(name)
                if name not in wrapper.sdfg.symbols:
                    wrapper.sdfg.add_symbol(name, outer_symbols.get(name, dtypes.int64))
        return True

    @staticmethod
    def _move(st: SDFGState, me: MapEntry, ns: NestedSDFG, cb: ConditionalBlock):
        """Replace ``st`` with ``if c: { map: A } [else: { map: B }]`` in its
        parent CFG, one map copy per branch of ``cb``.

        :param st: The single-map state being replaced.
        :param me: The map entry whose body holds the guard.
        :param ns: The map body's nested SDFG.
        :param cb: The map-invariant guarding conditional block.
        """
        cfg = st.parent_graph
        in_edges = list(cfg.in_edges(st))
        out_edges = list(cfg.out_edges(st))
        is_start = cfg.start_block is st

        outer_cb = ConditionalBlock(label=f"{st.label}_guard")
        for cond, branch in cb.branches:
            new_st = copy.deepcopy(st)
            new_ns = next(n for n in new_st.nodes() if isinstance(n, NestedSDFG) and n.sdfg.label == ns.sdfg.label)
            _replace_conditional_with_branch(new_ns.sdfg, cb.label, branch)
            wrap = ControlFlowRegion(label=f"{st.label}_branch_{len(outer_cb.branches)}")
            wrap.add_node(new_st, is_start_block=True, ensure_unique_name=True)
            outer_cond = None if cond is None else CodeBlock(_outer_condition(st, ns, cond))
            outer_cb.add_branch(outer_cond, wrap)

        MoveMapInvariantIfUp._replace_state(st, outer_cb, in_edges, out_edges, is_start)

    @staticmethod
    def _replace_state(st: SDFGState, outer_cb: ConditionalBlock, in_edges: list, out_edges: list, is_start: bool):
        """Put ``outer_cb`` in place of ``st`` in its parent CFG."""
        cfg = st.parent_graph
        cfg.add_node(outer_cb, ensure_unique_name=True)
        for e in in_edges:
            cfg.add_edge(e.src, outer_cb, copy.deepcopy(e.data))
        for e in out_edges:
            cfg.add_edge(outer_cb, e.dst, copy.deepcopy(e.data))
        for e in in_edges + out_edges:
            cfg.remove_edge(e)
        cfg.remove_node(st)
        if is_start:
            cfg.start_block = cfg.node_id(outer_cb)

    @staticmethod
    def _move_equal_guards(st: SDFGState, me: MapEntry, guards: list[NestedSDFG]):
        """Replace ``st`` with ``if c: { map: body, every guard inlined } [else: { map: body without the guards }]``."""
        cfg = st.parent_graph
        in_edges = list(cfg.in_edges(st))
        out_edges = list(cfg.out_edges(st))
        is_start = cfg.start_block is st
        conditionals = {st.node_id(ns): single_meaningful_conditional(ns.sdfg) for ns in guards}
        cond = CodeBlock(_outer_condition(st, guards[0], conditionals[st.node_id(guards[0])].branches[0][0]))

        outer_cb = ConditionalBlock(label=f"{st.label}_guard")
        taken = copy.deepcopy(st)
        for node_id, cb in conditionals.items():
            _replace_conditional_with_branch(taken.node(node_id).sdfg, cb.label, cb.branches[0][1])
        wrap = ControlFlowRegion(label=f"{st.label}_branch_0")
        wrap.add_node(taken, is_start_block=True, ensure_unique_name=True)
        outer_cb.add_branch(cond, wrap)

        skipped = copy.deepcopy(st)
        skipped.sdfg = st.sdfg
        # Cloned tokens need fresh descriptors: pruning this arm must not delete one retained by the other.
        for token in [
            n for n in skipped.nodes() if isinstance(n, AccessNode) and isinstance(n.desc(st.sdfg), dt.NonMaterial)
        ]:
            old_name = token.data
            new_name = st.sdfg.add_datadesc(f"{old_name}_skipped", st.sdfg.arrays[old_name].clone(), find_new_name=True)
            for edge in skipped.all_edges(token):
                edge.data.data = new_name
            token.data = new_name
        guard_nodes = [skipped.node(node_id) for node_id in conditionals]
        guard_token_nodes = set(guard_nodes)
        for guard in guard_nodes:
            guard_token_nodes.update(skipped.adjacent_tokens(guard))
        guard_results = {
            e.dst for guard in guard_nodes for e in skipped.out_edges(guard) if isinstance(e.dst, AccessNode)
        }
        # Results no live node writes will be pruned with the guards, so order preservation must bypass them too.
        dead_results = {
            node for node in guard_results if all(e.src in guard_token_nodes for e in skipped.in_edges(node))
        }
        for ns in guard_nodes:
            tokens = skipped.adjacent_tokens(ns)
            # What a guard writes through an access node in the body reaches only the exit (``_equal_guards_at``)
            results = {e.dst for e in skipped.out_edges(ns) if isinstance(e.dst, AccessNode)}
            # A guard that updates a body value in place (``t = init; if c: t = max(t, a[i])``) leaves it unchanged
            # when skipped: the value it read goes to the exit in its place (velocity_tendencies' ``vcflmax``)
            for out in [e for e in skipped.out_edges(ns) if isinstance(e.dst, MapExit)]:
                kept = next(
                    (
                        e.src
                        for e in skipped.in_edges(ns)
                        if isinstance(e.src, AccessNode)
                        and e.src.data == out.data.data
                        and e.data.subset == out.data.subset
                    ),
                    None,
                )
                if kept is not None:
                    skipped.add_edge(kept, None, out.dst, out.dst_conn, copy.deepcopy(out.data))
                    skipped.remove_edge(out)
            removed = list(dict.fromkeys([ns, *tokens, *(results & dead_results)]))
            # Preserve every ordering path before removing material paths, token edges, or their connectors.
            skipped.keep_order_through(removed)
            for e in list(skipped.in_edges(ns)) + list(skipped.out_edges(ns)):
                if e in skipped.edges():
                    skipped.remove_memlet_path(e)
            if ns in skipped.nodes():
                skipped.remove_node(ns)
            for token in tokens:
                if token in skipped.nodes():
                    for e in list(skipped.in_edges(token)) + list(skipped.out_edges(token)):
                        if e in skipped.edges():
                            skipped.remove_memlet_path(e)
                if token in skipped.nodes():
                    skipped.detach_node(token)
            for node in results:
                if node in skipped.nodes() and skipped.in_degree(node) == 0:
                    for e in list(skipped.out_edges(node)):
                        if e in skipped.edges():
                            skipped.remove_memlet_path(e)
                    if node in skipped.nodes():
                        skipped.remove_node(node)
        if any(isinstance(n, (Tasklet, NestedSDFG)) for n in skipped.nodes()):
            wrap = ControlFlowRegion(label=f"{st.label}_branch_1")
            wrap.add_node(skipped, is_start_block=True, ensure_unique_name=True)
            outer_cb.add_branch(None, wrap)
        MoveMapInvariantIfUp._replace_state(st, outer_cb, in_edges, out_edges, is_start)


def hoist_invariant_guards(sdfg: SDFG, require_full_hoist: bool) -> None:
    """The specialization step for guards: hoist every invariant guard as far up as it goes -- out of loops, then out
    of maps (one map copy per branch) -- then run canonicalization's maximal fusion on what that leaves.

    Canonicalization pushes guards inward (``MoveIfIntoLoop``, ``MoveIfIntoMap``); how far back up a guard should go
    is a target decision, so it is made here, after canonicalization.

    :param sdfg: The canonicalized SDFG, in place.
    :param require_full_hoist: Hoist a guard only if it leaves every enclosing scope (GPU: a guard stalled between
                               two maps splits the kernel).
    """
    from dace.transformation.passes.canonicalize.pipeline import maximal_fusion

    # A map body holding equal consecutive guards (fused guarded maps) is one guard to the hoist only once merged:
    # warpx kept 36 per-particle maps under ``if bx_type == 1 and depos_order == k`` unhoisted.
    MergeGuards().apply_pass(sdfg, {})
    hoisted = MoveLoopInvariantIfUp(require_full_hoist=require_full_hoist).apply_pass(sdfg, {})
    hoisted_out_of_maps = MoveMapInvariantIfUp(require_full_hoist=require_full_hoist).apply_pass(sdfg, {})
    # Each unswitched copy knows its guard's value: inner guards testing it again are decided.
    decided = decide_known_guards(sdfg) if hoisted or hoisted_out_of_maps else 0
    if not hoisted_out_of_maps and not decided:
        return
    # A decided guard leaves its nest's writes marked dynamic (one may not happen), which refuses every fusion through
    # them: warpx kept 312 per-particle intermediates. Propagation re-derives them from the guard-free bodies.
    propagate_memlets_sdfg(sdfg)
    # Two maps under the same guard come out as two ``if c`` blocks: canonicalization's own maximal fusion merges the
    # guards, inlines the bodies and fuses the maps.
    maximal_fusion("gpu" if require_full_hoist else "cpu").apply_pass(sdfg, {})
