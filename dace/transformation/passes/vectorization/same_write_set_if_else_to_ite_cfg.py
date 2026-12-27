# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Rewrite same-write-set ``if/else`` -> compute-then/compute-else/apply-ITE CFGs.

Arms -> sequential states producing ``_then_<arr>``/``_else_<arr>`` temps; final state
folds them via symbolic ``ITE`` (``dace/ITE.h``), lowered to SIMD
blend. Requires two-branch ``if/else``, single-state arms, matching shared-write subsets,
tasklet/access-node bodies; else raises :class:`NotImplementedError`. A branch every lane takes alike
(:func:`lanes_agree`) stays a branch.
"""

import ast
import copy
import itertools
import re
from collections.abc import Iterable
from enum import IntEnum
from typing import Any

import sympy
from ordered_set import OrderedSet

import dace
from dace import graphlib as nx
from dace import properties, subsets, symbolic
from dace.memlet import Memlet
from dace.optionals import required
from dace.properties import CodeBlock
from dace.sdfg.construction_utils import (
    assert_connector_role_matches_edges,
    copy_state_contents,
)
from dace.sdfg.graph import Edge, MultiConnectorEdge
from dace.sdfg.sdfg import InterstateEdge
from dace.sdfg.state import (
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    SymbolResolver,
    is_written,
)
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow.fuse_identical_connectors import fuse_identical_connectors_around_branches
from dace.transformation.dataflow.wcr_conversion import (
    boundary_write_index_syms,
    index_syms_across_nesting,
    outer_maps_vary_index,
)
from dace.transformation.helpers import get_parent_map_and_loop_scopes
from dace.transformation.passes.vectorization.utils.queries import collect_element_write_subsets


def array_read_parts(node: sympy.Basic) -> tuple[str | None, tuple[sympy.Basic, ...] | None]:
    """``(array, indices)`` of a parsed read ``A[i, j]`` or ``A(i, j)``; a bare ``A`` has no indices."""
    if isinstance(node, symbolic.Subscript):
        return str(node.args[0]), tuple(node.args[1:])
    if isinstance(node, sympy.Function):
        return str(node.func), tuple(node.args)
    if isinstance(node, sympy.Symbol):
        return str(node), None
    return None, None


def replace_element_reads_with_connectors(
    text: str, reads: Iterable[str], arrays: Iterable[str]
) -> tuple[str, list[tuple[str, str | None, str]]]:
    """Replace each read of ``reads`` with a connector, one per distinct element: ``A[0, i] + A[1, i]`` reads two.

    :returns: the rewritten text and ``(array, element or None for a bare read, connector)`` in first-seen order.
    """
    names = OrderedSet(reads)
    parsed = symbolic.SymExpr(text)
    base = parsed.expr if isinstance(parsed, symbolic.SymExpr) else parsed
    printer = symbolic.DaceSympyPrinter(OrderedSet(arrays))
    connectors: dict[tuple[str, str | None], str] = {}
    rewrites: dict[sympy.Basic, sympy.Basic] = {}
    walk = sympy.preorder_traversal(base)
    for node in walk:
        name, indices = array_read_parts(node)
        if name not in names:
            continue
        # The read is replaced whole; its head symbol is not a second, bare read.
        walk.skip()
        element = None if indices is None else ", ".join(printer.doprint(index) for index in indices)
        if (name, element) not in connectors:
            connectors[(name, element)] = f"_in_{name}_{len(connectors)}"
        rewrites[node] = sympy.Symbol(connectors[(name, element)])
    rewritten = printer.doprint(base.xreplace(rewrites) if rewrites else base)
    return rewritten, [(name, element, connector) for (name, element), connector in connectors.items()]


def wire_element_reads(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    tasklet: dace.nodes.Tasklet,
    element_reads: list[tuple[str, str | None, str]],
    subset_str: str,
) -> None:
    """Feed each element read into ``tasklet``: one-element sources at their origin, bare reads at ``subset_str``."""
    for name, element, connector in element_reads:
        desc = sdfg.arrays[name]
        if desc.total_size == 1:
            subset = ", ".join(["0"] * len(desc.shape))
        elif element:
            subset = element
        else:
            subset = subset_str
        state.add_edge(state.add_access(name), None, tasklet, connector, dace.Memlet(expr=f"{name}[{subset}]"))


def free_names_outside_subscript_indices(code: str) -> set[str] | None:
    """Names in ``code`` used at least once OUTSIDE an array-subscript index.

    An index-only name (``a[i] < 0.0``) selects data, not iteration range, so it doesn't count.
    Parsed via ``ast``, not ``pystr_to_symbolic`` (raises on plain conditions and conflates
    index-only vs constraining occurrences of the same name).

    :param code: the condition (or assignment RHS) source.
    :returns: names outside indices, or ``None`` if ``code`` doesn't parse as a Python expression
        (e.g. a ``Language.CPP`` guard). ``None`` != ``set()``: callers fail closed on "cannot tell".
    """
    try:
        tree = ast.parse(code, mode="eval")
    except SyntaxError:
        return None

    names = set()

    def walk(node: ast.AST, in_index: bool) -> None:
        if isinstance(node, ast.Name):
            if not in_index:
                names.add(node.id)
            return
        if isinstance(node, ast.Subscript):
            walk(node.value, in_index)
            walk(node.slice, True)
            return
        for child in ast.iter_child_nodes(node):
            walk(child, in_index)

    walk(tree, False)
    return names


def enclosing_iteration_symbols(cb: ConditionalBlock) -> set[str]:
    """Iteration symbols of every map/loop scope enclosing ``cb``.

    Loop vars and map params aren't in ``sdfg.symbols``; walk defined-symbol scopes instead
    (crosses nested-SDFG boundaries via symbol mappings).

    :param cb: the conditional block whose scopes are collected.
    :returns: names of the enclosing loop variables and map params.
    """
    params = set()
    for scope in get_parent_map_and_loop_scopes(root_sdfg=cb.sdfg, node=cb, parent_state=None):
        params |= scope_defined_symbols(scope)
    return params


def scope_defined_symbols(scope: dace.nodes.MapEntry | LoopRegion) -> set[str]:
    """Symbols ``scope`` defines for the code inside it.

    A ``LoopRegion`` defines its loop variable. A map defines its params plus any non-pass-through
    in-connector name (a dynamic/symbolic input, not half of an ``IN_x``/``OUT_x`` data pair).

    :param scope: an enclosing ``MapEntry`` or ``LoopRegion``.
    :returns: names the scope binds.
    """
    if isinstance(scope, dace.nodes.MapEntry):
        return set(scope.map.params) | {c for c in scope.in_connectors if not c.startswith("IN_")}
    assert isinstance(scope, LoopRegion)
    return {scope.loop_variable}


def iteration_symbol_ranges(
    cb: ConditionalBlock,
) -> dict[str, tuple[symbolic.SymbolicType, symbolic.SymbolicType]] | None:
    """``{iteration symbol: (min, max)}`` for every map/loop scope enclosing ``cb``.

    :param cb: the conditional block whose enclosing scopes are measured.
    :returns: per-symbol inclusive range for every enclosing MAP param. A ``LoopRegion`` defines
        its variable too, but its bounds live in init/condition/update code, not a range, so its
        variable is simply absent: an access that references it stays symbolic in the corner
        substitution and the range proof fails closed on it.
    """
    ranges: dict[str, tuple] = {}
    for scope in get_parent_map_and_loop_scopes(root_sdfg=cb.sdfg, node=cb, parent_state=None):
        if not isinstance(scope, dace.nodes.MapEntry):
            continue
        for param, (lo, hi, _step) in zip(scope.map.params, scope.map.range.ndrange()):
            ranges[str(param)] = (lo, hi)
    return ranges


def arm_accesses_are_in_range_unguarded(cb: ConditionalBlock, reads_only: bool = False) -> bool:
    """Whether every access in every arm stays in bounds with the guard removed.

    If-conversion makes both arms unconditional, so it's sound only when arm accesses never
    relied on the guard for their range (vs. the guard itself being the bounds check that
    if-conversion would then bypass). Proof: substitute enclosing iteration symbols at range
    CORNERS (valid only for affine indices) and check each subset stays in bounds there. Fails
    closed on an unreadable range, non-affine index, or unprovable bound. With no enclosing map
    every access is checked as written: constant indices prove against the facts, and an index
    over an un-ranged loop variable stays symbolic and fails closed.

    An access every arm performs identically (same array, same subset) needs no proof: the
    scalar control flow performs it whichever branch is taken, so if-conversion fabricates
    nothing. A single-arm block has no such exemption -- its accesses run only under the guard.

    :param cb: the candidate conditional block.
    :param reads_only: Prove the reads alone, for a lowering that keeps the guard on the writes.
    :returns: ``True`` only if every arm access is provably in range without the guard.
    """
    ranges = iteration_symbol_ranges(cb)
    if ranges is None:
        return False
    syms = [symbolic.pystr_to_symbolic(name) for name in ranges]
    # Inside the enclosing scopes: their ranges are what make a corner an executed iteration
    facts = SymbolResolver().facts_at(cb)
    corners = [dict(zip(ranges, combo)) for combo in itertools.product(*(ranges[n] for n in ranges))]

    arm_access_sets: list[set[tuple[str, str]]] = []
    for _cond, body in cb.branches:
        if not isinstance(body, ControlFlowRegion):
            return False
        arm_access_sets.append(
            {
                (edge.data.data, str(edge.data.subset))
                for state in body.states()
                for edge in state.edges()
                if edge.data is not None and edge.data.data is not None and edge.data.subset is not None
            }
        )
    # Identical-in-every-arm accesses only (requires a real choice of arms: a single arm's
    # accesses are guard-dependent by definition).
    common = set.intersection(*arm_access_sets) if len(cb.branches) > 1 else set()

    for _cond, body in cb.branches:
        for state in body.states():
            for edge in state.edges():
                memlet = edge.data
                if (
                    memlet is None
                    or memlet.data is None
                    or (reads_only and isinstance(edge.dst, dace.nodes.AccessNode))
                ):
                    continue
                if (memlet.data, str(memlet.subset)) in common:
                    continue  # the taken branch performs this access in the scalar form too
                desc = cb.sdfg.arrays.get(memlet.data)
                if desc is None or memlet.subset is None:
                    return False
                if len(memlet.subset.ndrange()) != len(desc.shape):
                    return False
                for (begin, end, _step), extent in zip(memlet.subset.ndrange(), desc.shape):
                    for expr, bound, low in ((begin, None, True), (end, extent - 1, False)):
                        expr = symbolic.pystr_to_symbolic(str(expr))
                        if any(symbolic.affine_coefficients(expr, s) is None for s in syms if s in expr.free_symbols):
                            return False  # corners do not bound a non-affine index
                        for corner in corners:
                            at = expr.subs({symbolic.pystr_to_symbolic(k): v for k, v in corner.items()})
                            if not symbolic.provably_nonnegative(at if low else bound - at, facts):
                                return False
    return True


def concurrent_params(cb: ConditionalBlock) -> set[str]:
    """Parameters of the maps around ``cb`` whose iterations run at once: the lanes of the innermost map, whatever its
    schedule, and the iterations of every outer parallel map."""
    scopes = get_parent_map_and_loop_scopes(root_sdfg=cb.sdfg, node=cb, parent_state=None)
    maps = [scope.map for scope in scopes if isinstance(scope, dace.nodes.MapEntry)]
    return {p for m in maps if m is maps[0] or m.schedule != dace.ScheduleType.Sequential for p in m.params}


class SharedWrite(IntEnum):
    """What the iterations that run at once do with the elements an arm stores to without the other arms."""

    NONE = 0  #: Each has its own element: the store may become a select of the old and the new value.
    MAY = 1  #: The index follows the iteration, not provably one to one: only a masked store is right.
    SAME = 2  #: One element whatever the iteration: the store stays under its ``if``.


def private_to_scope(sdfg: dace.SDFG, name: str) -> bool:
    """Whether ``name`` of a nested SDFG is, outside, a transient that lives inside a map scope: each iteration has its
    own."""
    while sdfg.parent_nsdfg_node is not None:
        node, state = sdfg.parent_nsdfg_node, sdfg.parent
        edges = [e for e in state.out_edges_by_connector(node, name) if not e.data.is_empty()]
        if len(edges) != 1:
            return False
        sdfg, name = state.sdfg, edges[0].data.data
        scopes = state.scope_dict()
        if (
            sdfg.arrays[name].transient
            and name not in sdfg.shared_transients()
            and all(scopes[n] is not None for n in state.data_nodes() if n.data == name)
        ):
            return True
    return False


def stored_subset(state: dace.SDFGState, edge: MultiConnectorEdge) -> subsets.Subset:
    """The elements of ``edge.dst`` that ``edge`` stores to. A copy that names its source alone fills the whole
    target."""
    return edge.data.get_dst_subset(edge, state) or subsets.Range.from_array(state.sdfg.arrays[edge.dst.data])


def shared_writes(cb: ConditionalBlock) -> SharedWrite:
    """The worst :class:`SharedWrite` of the plain stores of ``cb`` that not every path through it makes."""
    params = concurrent_params(cb)
    sdfg = cb.sdfg
    stores = []
    for _, arm in cb.branches:
        stores.append(
            {
                (node.data, stored_subset(state, edge))
                for state in arm.states()
                for node in state.data_nodes()
                for edge in state.in_edges(node)
                if edge.data.wcr is None and not edge.data.is_empty()
            }
        )
    always = set.intersection(*stores) if cb.branches[-1][0] is None and len(stores) > 1 else set()
    worst = SharedWrite.NONE
    for name, subset in set().union(*stores) - always:
        if (
            sdfg.arrays[name].transient
            or outer_maps_vary_index(sdfg, subset, name, params)
            or private_to_scope(sdfg, name)
        ):
            continue
        # The symbols the index follows, through the loads that bind them and out of the nested SDFGs
        follows = {str(s) for s in subset.free_symbols}
        size = -1
        while size != len(follows):
            size = len(follows)
            for edge in sdfg.all_interstate_edges():
                for symbol, value in edge.data.assignments.items():
                    if symbol in follows:
                        follows |= {str(s) for s in symbolic.pystr_to_symbolic(value).free_symbols}
        follows = index_syms_across_nesting(sdfg, follows) | boundary_write_index_syms(sdfg, name)
        if params - follows:
            return SharedWrite.SAME
        worst = SharedWrite.MAY
    return worst


def accumulates_across_iterations(cb: ConditionalBlock) -> bool:
    """Whether an arm accumulates into an element that several iterations of the enclosing maps update: only its WCR
    resolves that conflict, a read-modify-write of the element loses updates.

    The lanes of the innermost map conflict whatever its schedule, the iterations of an outer sequential map do not.
    """
    params = concurrent_params(cb)
    return any(
        edge.data.wcr is not None
        and not state.sdfg.arrays[node.data].transient
        and not outer_maps_vary_index(state.sdfg, stored_subset(state, edge), node.data, params)
        for _, arm in cb.branches
        for state in arm.states()
        for node in state.data_nodes()
        for edge in state.in_edges(node)
    )


def condition_guards_iteration_symbol(cb: ConditionalBlock) -> bool:
    """Whether some arm condition of ``cb`` constrains an enclosing iteration symbol.

    True for a direct mention (``i < N - 1``) and a transitive one via an interstate-assignment
    chain (``ip1 = i + 1``, guard ``ip1 < N``). Such a guard keeps arm accesses in range, so
    if-converting it would fabricate out-of-bounds reads on excluded lanes; needs masking instead.

    :param cb: the candidate conditional block.
    :returns: ``True`` if the block must be refused.
    """
    return condition_guards_symbols(cb, enclosing_iteration_symbols(cb))


def condition_guards_symbols(cb: ConditionalBlock, symbols: set[str]) -> bool:
    """Whether some arm condition of ``cb`` constrains any name in ``symbols``.

    Fails closed: an unparseable condition counts as constraining ("cannot prove independent"
    is not "independent").

    :param cb: the candidate conditional block.
    :param symbols: the names whose constraint matters to the caller.
    :returns: ``True`` if the block must be refused.
    """
    if not symbols:
        return False

    free_syms = set()
    for cond, _body in cb.branches:
        if cond is None:
            continue
        names = free_names_outside_subscript_indices(cond.as_string)
        if names is None:
            return True
        free_syms |= names

    # Widen through interstate assignment chains reaching ``cb`` (a symbol bound to an expr over
    # ``i`` carries it in just as directly). Collect back-reachable edges at every nesting level,
    # ascending past each exhausted graph, since a binding edge may sit outside it.
    edges = []
    node = cb
    graph = cb.parent_graph
    while graph is not None and not isinstance(graph, dace.SDFG):
        to_check = {node}
        seen = set()
        while to_check:
            cur = to_check.pop()
            if cur in seen:
                continue
            seen.add(cur)
            for ie in graph.in_edges(cur):
                edges.append(ie)
                to_check.add(ie.src)
        node = graph
        graph = graph.parent_graph

    # Fixed point: a chain ``ip1 = j1; j1 = i + 1`` needs more than one sweep.
    widened = True
    while widened:
        widened = False
        for ie in edges:
            for sym, rhs in ie.data.assignments.items():
                if sym not in free_syms:
                    continue
                names = free_names_outside_subscript_indices(rhs)
                if names is None:
                    return True
                new = names - free_syms
                if new:
                    free_syms |= new
                    widened = True

    return bool(symbols & free_syms)


def names_deciding(block: ControlFlowBlock) -> OrderedSet[str] | None:
    """Names the conditions of ``block`` and of every conditional and loop around it in its SDFG read, or ``None`` if one
    does not parse: what decides whether, and how often, ``block`` runs."""
    names: OrderedSet[str] = OrderedSet()
    while not isinstance(block, dace.SDFG):
        codes = []
        if isinstance(block, ConditionalBlock):
            codes = [condition for condition, body in block.branches]
        elif isinstance(block, LoopRegion):
            codes = [block.loop_condition]
        for code in codes:
            read = OrderedSet() if code is None else free_names_outside_subscript_indices(code.as_string)
            if read is None:
                return None
            names |= read
        block = block.parent_graph
    return names


def names_assigned(sdfg: dace.SDFG) -> list[tuple[str, OrderedSet[str]]] | None:
    """Each symbol ``sdfg`` assigns with the names its value depends on, the conditions around the assignment included, or
    ``None`` if one does not parse or an interstate edge is conditional."""
    assigned = []
    for edge in sdfg.all_interstate_edges():
        if not edge.data.is_unconditional():
            return None
        if not edge.data.assignments:
            continue
        deciding = names_deciding(edge.src.parent_graph)
        for name, value in edge.data.assignments.items():
            read = free_names_outside_subscript_indices(value)
            if read is None or deciding is None:
                return None
            assigned.append((name, deciding | read))
    for region in sdfg.all_control_flow_regions():
        if isinstance(region, LoopRegion) and region.loop_variable:
            deciding = names_deciding(region)
            if deciding is None:
                return None
            for code in (region.init_statement, region.update_statement):
                if code is not None:
                    deciding |= code.get_free_symbols()
            assigned.append((region.loop_variable, deciding))
    return assigned


def lanes_agree(cb: ConditionalBlock) -> bool:
    """Whether every lane of the innermost map around ``cb`` takes the same branch of ``cb``.

    It holds when nothing that decides the branch, the conditionals and loops around ``cb`` included, reads data, a
    parameter of that map, or a symbol assigned or mapped from either. Such a branch stays: as a select, every lane
    would compute all arms to keep one."""
    names: set[str] = set()
    block: ControlFlowBlock = cb
    while True:
        sdfg = block.sdfg
        node, state = sdfg.parent_nsdfg_node, sdfg.parent
        if node is None:
            return False
        deciding, assigned = names_deciding(block), names_assigned(sdfg)
        if deciding is None or assigned is None:
            return False
        names |= deciding
        size = -1
        while size != len(names):
            size = len(names)
            for name, read in assigned:
                if name in names:
                    names |= read
        if names & sdfg.arrays.keys():
            return False
        names = {
            str(free)
            for name in names
            for free in symbolic.free_symbols_and_functions(node.symbol_mapping.get(name, name))
        }
        entry = state.entry_node(node)
        while entry is not None and not isinstance(entry, dace.nodes.MapEntry):
            entry = state.entry_node(entry)
        if entry is not None:
            return not names & (set(entry.map.params) | state.sdfg.arrays.keys() | entry.in_connectors.keys())
        block = state


def _wcr_apply_code(wcr_str: str, base_conn: str, acc_conn: str) -> str:
    # Render WCR reduction lambda as Python expr over two connectors.
    expr = ast.parse(wcr_str, mode="eval").body
    if not isinstance(expr, ast.Lambda) or len(expr.args.args) != 2:
        raise NotImplementedError(f"SameWriteSetIfElseToITECFG: unsupported WCR (expected a 2-arg lambda): {wcr_str!r}")
    a0, a1 = expr.args.args[0].arg, expr.args.args[1].arg
    sub = {a0: base_conn, a1: acc_conn}

    class _Rename(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:  # noqa: N802
            if node.id in sub:
                return ast.copy_location(ast.Name(id=sub[node.id], ctx=node.ctx), node)
            return node

    return ast.unparse(ast.fix_missing_locations(_Rename().visit(expr.body)))


def _rhs_is_predicate(rhs: str) -> bool:
    # Whether RHS is a comparison or a boolean combination (``and`` / ``or`` / ``not``).
    import ast

    text = re.sub(r"\|\|", " or ", str(rhs))
    text = re.sub(r"&&", " and ", text)
    text = re.sub(r"!\s*\(", "not (", text)
    try:
        node = ast.parse(text.strip(), mode="eval").body
    except SyntaxError:
        return False
    if isinstance(node, (ast.Compare, ast.BoolOp)):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return True
    return False


def symbol_has_external_consumer(sdfg: dace.SDFG, sym_name: str, skip_cb: ConditionalBlock | None = None) -> bool:
    # Whether ``sym_name`` is consumed outside its own defining edge.

    only = {sym_name}
    for cfg in sdfg.all_control_flow_regions(recursive=True):
        for e in cfg.edges():
            for lhs, rhs in (e.data.assignments or {}).items():
                # Skip the symbol's own definitions (not a consumption); checked over ALL
                # defining edges so a multi-edge symbol doesn't flag its own siblings.
                if lhs == sym_name:
                    continue
                if symbolic.symbols_in_code(str(rhs), potential_symbols=only):
                    return True
            if e.data.condition is not None:
                cond_text = e.data.condition.as_string
                if symbolic.symbols_in_code(cond_text, potential_symbols=only):
                    return True

    # Scan recursively: the deletion walks nested SDFGs too (CloudSC guards the same block at top level
    # and inside the LoopToMap ``loop_body`` NSDFG), so the consumer check must reach as deep.
    for block in sdfg.all_control_flow_blocks(recursive=True):
        if isinstance(block, ConditionalBlock):
            if block is skip_cb:
                continue
            for c, _ in block.branches:
                if c is None:
                    continue
                text = c.as_string if isinstance(c, CodeBlock) else str(c)
                if symbolic.symbols_in_code(text, potential_symbols=only):
                    return True

    for region in sdfg.all_control_flow_regions(recursive=True):
        if isinstance(region, LoopRegion):
            for code in (region.loop_condition, region.update_statement, region.init_statement):
                if code is None:
                    continue
                text = code.as_string if isinstance(code, CodeBlock) else str(code)
                if symbolic.symbols_in_code(text, potential_symbols=only):
                    return True

    # Same reach as the ConditionalBlock scan above: ``all_states`` stops at this SDFG, so walk
    # every nested SDFG's states too.
    for sd in sdfg.all_sdfgs_recursive():
        for state in sd.states():
            # Memlet subsets and map ranges read it too (``counts[trans_index]``)
            if sym_name in state.free_symbols:
                return True
            for n in state.nodes():
                if isinstance(n, dace.nodes.Tasklet):
                    code = n.code.as_string if isinstance(n.code, CodeBlock) else str(n.code)
                    if symbolic.symbols_in_code(code, potential_symbols=only):
                        return True
                elif isinstance(n, dace.nodes.NestedSDFG):
                    # A child nested SDFG consumes the symbol iff it binds an inner symbol to an
                    # expression over it (``symbol_mapping`` VALUES live in this SDFG's scope).
                    for v in n.symbol_mapping.values():
                        if symbolic.symbols_in_code(str(v), potential_symbols=only):
                            return True

    if sdfg.parent_nsdfg_node is not None:
        for k, v in sdfg.parent_nsdfg_node.symbol_mapping.items():
            if k == sym_name:
                continue
            if symbolic.symbols_in_code(str(v), potential_symbols=only):
                return True

    return False


@properties.make_properties
class SameWriteSetIfElseToITECFG(ppl.Pass):
    """Rewrite same-write-set ``if/else`` blocks into 3-CFG ITE form.

    See module docstring for the pass contract.
    """

    CATEGORY: str = "Vectorization Preparation"

    # Buffered ``(sdfg, sym, edges, skip_cb)`` deletions during a compound cond lift (``None`` outside
    # one), so a later refusal leaves no committed deletion behind: no partial lifts.
    _deferred_drops: list[tuple[Any, ...]] | None = None

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.States | ppl.Modifies.AccessNodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: dace.SDFG, _: dict[str, Any]) -> int | None:
        """Rewrite every matching same-write-set block.

        :param sdfg: SDFG to transform in place.
        :returns: number of blocks rewritten, or ``None`` if none.
        """
        # Hoist arm-entry symbol bindings (``__sym_<x> = <x>``) the frontend puts in an otherwise empty
        # state, so they do not defeat the single-state guard below.
        from dace.transformation.passes.vectorization.branch_normalization import (  # avoid import cycle
            BranchNormalization,
        )

        normalizer = BranchNormalization()
        # One connector per container, so both arms of an ``if``/``else`` write the same array (fv3 PPM limiter)
        fused = fuse_identical_connectors_around_branches(sdfg)
        flattened = normalizer.flatten_multi_arm_blocks(sdfg)
        for cfg in list(sdfg.all_control_flow_regions(recursive=True)):
            for block in list(cfg.nodes()):
                if isinstance(block, ConditionalBlock):
                    normalizer._hoist_branch_invariant_assignments(block)
        rewritten = 0
        for cfg in list(sdfg.all_control_flow_regions(recursive=True)):
            for block in list(cfg.nodes()):
                if not isinstance(block, ConditionalBlock):
                    continue
                if not self._matches(block):
                    continue
                self.rewrite(block)
                rewritten += 1
        return (fused + flattened + rewritten) or None

    def _matches(self, cb: ConditionalBlock) -> bool:
        # Whether ``cb`` is a rewritable conditional block.
        if lanes_agree(cb):
            return False
        # If-conversion makes the arm accesses unconditional, so it is sound only when they stay in
        # range unguarded. This holds for any guard kind: an index guard (``i < N - 1``) and a
        # data-dependent one (``c[i] < 0``) both hide out-of-bounds reads the excluded lanes must
        # not perform.
        if not arm_accesses_are_in_range_unguarded(cb):
            return False
        # BranchNormalization keeps the WCR and gates it with the identity, and masks or keeps a shared store
        if accumulates_across_iterations(cb) or shared_writes(cb) != SharedWrite.NONE:
            return False
        if len(cb.branches) == 2:
            (cond0, body0), (cond1, body1) = cb.branches
            if cond0 is None or cond1 is not None:
                return False
            if not (isinstance(body0, ControlFlowRegion) and isinstance(body1, ControlFlowRegion)):
                return False
            if len(body0.nodes()) != 1 or len(body1.nodes()) != 1:
                return False
            s0, s1 = body0.nodes()[0], body1.nodes()[0]
            if not (isinstance(s0, dace.SDFGState) and isinstance(s1, dace.SDFGState)):
                return False
            for s in (s0, s1):
                for n in s.nodes():
                    if isinstance(n, (dace.nodes.AccessNode, dace.nodes.Tasklet)):
                        continue
                    return False
            # Arm writing same array at multiple distinct subsets (in-place chain) can't
            # use single-temp clone-redirect below -> defer to BranchNormalization
            # per-write ITE rewrite.
            if self._arm_writes_array_at_multiple_subsets(s0) or self._arm_writes_array_at_multiple_subsets(s1):
                return False
            shared = self._shared_writes(s0, s1)
            return bool(shared)
        if len(cb.branches) == 1:
            ((cond0, body0),) = cb.branches
            if cond0 is None:
                return False
            if not isinstance(body0, ControlFlowRegion):
                return False
            if len(body0.nodes()) != 1:
                return False
            s0 = body0.nodes()[0]
            if not isinstance(s0, dace.SDFGState):
                return False
            for n in s0.nodes():
                if isinstance(n, (dace.nodes.AccessNode, dace.nodes.Tasklet)):
                    continue
                return False
            # Multi-subset in-place chain -> defer to BranchNormalization (single-temp
            # clone-redirect below would merge the writes).
            if self._arm_writes_array_at_multiple_subsets(s0):
                return False
            try:
                w0 = self._collect_write_subsets(s0)
            except NotImplementedError:
                return False
            return bool(w0)
        return False

    def _collect_write_subsets(self, state: dace.SDFGState) -> dict[str, subsets.Range]:
        # Element-wise writes of a state.

        out = collect_element_write_subsets(state)
        if out is None:
            raise NotImplementedError(
                f"SameWriteSetIfElseToITECFG: non-element write subset found in state {state.label}"
            )
        return out

    @staticmethod
    def _arm_writes_array_at_multiple_subsets(state: dace.SDFGState) -> bool:
        # Whether some array is element-written at >1 distinct subset in ``state``.
        subsets_per_array: dict[str, set] = {}
        for n in state.nodes():
            if not isinstance(n, dace.nodes.AccessNode):
                continue
            for e in state.in_edges(n):
                if e.data is None or e.data.data is None or e.data.subset is None:
                    continue
                subsets_per_array.setdefault(n.data, set()).add(str(e.data.subset))
        return any(len(subs) > 1 for subs in subsets_per_array.values())

    def _shared_writes(self, s0: dace.SDFGState, s1: dace.SDFGState) -> dict[str, subsets.Range]:
        # Shared element writes of both arms.
        try:
            w0 = self._collect_write_subsets(s0)
            w1 = self._collect_write_subsets(s1)
        except NotImplementedError:
            return {}
        shared = {k: v for k, v in w0.items() if k in w1 and str(v) == str(w1[k])}
        return shared

    def rewrite(self, cb: ConditionalBlock) -> None:
        # Replace ``cb`` with compute-then / compute-else / apply-ITE states.
        parent = cb.parent_graph
        single_arm = len(cb.branches) == 1
        if single_arm:
            ((cond_block, then_body),) = cb.branches
            else_body = None
        else:
            (cond_block, then_body), (_, else_body) = cb.branches
        then_state: dace.SDFGState = then_body.nodes()[0]
        else_state: dace.SDFGState | None = else_body.nodes()[0] if else_body is not None else None
        # ``cb`` may live in a NestedSDFG; arms' arrays live on the immediate enclosing
        # SDFG, not outermost ``sdfg``.
        local_sdfg: dace.SDFG = cb.sdfg

        # Per-arm escape set drives temp allocation + clone-redirect. Arm-local
        # intermediate nothing outside reads stays inline.
        from dace.transformation.passes.vectorization.branch_normalization import (  # avoid import cycle
            compute_arm_escape_writes,
        )

        escape_plan = compute_arm_escape_writes(cb)
        all_escapes = escape_plan.get(0, set()) | escape_plan.get(1, set())
        if not all_escapes:
            return

        # Writing arm's subset sizes the ITE memlet; only allocate ``_<arm>_<arr>`` for
        # arms that write ``arr`` (other arm's ITE operand = pre-cb value of ``arr``).
        then_writes = self._collect_write_subsets(then_state)
        else_writes = self._collect_write_subsets(else_state) if else_state is not None else {}

        def _alloc(prefix: str, arr_name: str) -> str:
            # Element-wise writes need only a ``(1,)`` scratch; a full symbol-shaped base (cloudsc
            # ``zliqfrac[kfdia, klev]``) would force a heap VLA the tile path cannot register-promote.
            base = local_sdfg.arrays[arr_name]
            name, _ = local_sdfg.add_array(
                name=f"{prefix}_{arr_name}",
                shape=(1,),
                dtype=base.dtype,
                storage=dace.dtypes.StorageType.Register,
                transient=True,
                find_new_name=True,
            )
            return name

        temp_then = {arr: _alloc("_then", arr) for arr in sorted(all_escapes) if arr in then_writes}
        temp_else = {arr: _alloc("_else", arr) for arr in sorted(all_escapes) if arr in else_writes}

        # Subset per target: arms must agree when both write it (element-write
        # convention M3.1b enforces upstream).
        write_subsets = {}
        for arr in sorted(all_escapes):  # hash order here would decide ITE tasklet creation order
            t, e = then_writes.get(arr), else_writes.get(arr)
            if t is not None and e is not None and str(t) != str(e):
                raise NotImplementedError(
                    f"SameWriteSetIfElseToITECFG: arms write {arr!r} with different subsets ({t} vs {e})"
                )
            write_subsets[arr] = t if t is not None else e

        # Read before adding states: each add_state drops a disconnected node into
        # ``parent``, so ``start_block`` turns ambiguous and raises.
        was_start = parent.start_block is cb

        # New 3-CFG states in parent graph. compute-else = empty pass-through for
        # single-arm conditionals (no else to clone); apply-merge reads pre-cb value of
        # each target via ``else_op = arr`` fallback.
        ct_state = parent.add_state(f"compute_then_{cb.label}", is_start_block=was_start)
        ce_state = parent.add_state(f"compute_else_{cb.label}")
        am_state = parent.add_state(f"apply_ITE_{cb.label}")

        # Clone bodies redirecting only the per-arm escape writes.
        self._clone_with_redirect(then_state, ct_state, temp_then)
        if else_state is not None:
            self._clone_with_redirect(else_state, ce_state, temp_else)

        # Wire the new states in and drop the block before resolving the cond, so a staged-read symbol
        # defined ahead of ``cb`` still dominates ``am_state`` (TSVC s279) and is not reported free.
        in_edges = list(parent.in_edges(cb))
        out_edges = list(parent.out_edges(cb))
        for e in in_edges + out_edges:
            parent.remove_edge(e)
        parent.remove_node(cb)
        for e in in_edges:
            parent.add_edge(required(e).src, ct_state, required(e).data)
        parent.add_edge(ct_state, ce_state, dace.InterstateEdge())
        parent.add_edge(ce_state, am_state, dace.InterstateEdge())
        for e in out_edges:
            parent.add_edge(am_state, required(e).dst, required(e).data)

        # ITE tasklets. Non-writing arm contributes pre-cb value (reads original ``arr``,
        # intact because writing arm targets its private temp). Resolve cond once so the
        # symbol-lift side effect (deleting upstream assignment) fires once even when
        # writes share the cond.
        cond_text = cond_block.as_string if isinstance(cond_block, CodeBlock) else str(cond_block)
        any_subset_str = str(next(iter(write_subsets.values())))
        resolved = self._resolve_cond_to_array(local_sdfg, am_state, cond_text, any_subset_str, skip_cb=cb)
        if resolved is None:
            cond_array_name, cond_producer = None, None
        else:
            cond_array_name, cond_producer = resolved
        for arr, subset in write_subsets.items():
            then_op = temp_then.get(arr, arr)
            else_op = temp_else.get(arr, arr)
            self._emit_ite_tasklet(
                local_sdfg,
                am_state,
                arr,
                subset,
                then_op,
                else_op,
                cond_text,
                cond_array_name=cond_array_name,
                cond_producer=cond_producer,
            )

        # End-of-pass invariant: every emitted state has well-formed connectors.
        for s in (ct_state, ce_state, am_state):
            assert_connector_role_matches_edges(s)

    def _clone_with_redirect(self, src: dace.SDFGState, dst: dace.SDFGState, rename: dict[str, str]) -> None:
        # Deep-copy ``src`` into ``dst``; rename writes safely.
        node_map = copy_state_contents(src, dst)
        sdfg = dst.sdfg
        # Pass 1: escape-write redirects (caller-supplied).
        redirected_nodes: set = set()
        # A predicated WCR write (``c[i] += s`` under ``if``) redirected to ``_then`` would accumulate onto
        # the identity and drop ``c[i]``; capture it here and rebuild as an explicit base-read accumulate.
        wcr_escapes: list = []  # (edge, base_name, base_subset)
        # A node reads the arm's value when the arm writes it or a write of its container reaches it; an empty edge
        # from another container's read only orders it
        writes = [
            (n, n.data)
            for n in node_map.values()
            if isinstance(n, dace.nodes.AccessNode)
            and n.data in rename
            and any(not ie.data.is_empty() for ie in dst.in_edges(n))
        ]
        # Capture original source/destination subsets before renaming access nodes, so redirecting one endpoint of a
        # direct AccessNode -> AccessNode copy (such as a self-copy ``a[N-1, j] -> a[0, j]``) preserves the other
        # endpoint's subset instead of overwriting it with ``[0]``.
        orig_endpoints = {
            e: (
                copy.deepcopy(e.data.get_src_subset(e, dst)),
                copy.deepcopy(e.data.get_dst_subset(e, dst)),
            )
            for e in dst.edges()
            if not e.data.is_empty()
            and isinstance(e.src, dace.nodes.AccessNode)
            and isinstance(e.dst, dace.nodes.AccessNode)
        }
        for new in node_map.values():
            if not isinstance(new, dace.nodes.AccessNode):
                continue
            if new.data in rename and any(
                w is new or (name == new.data and nx.has_path(dst._nx, w, new)) for w, name in writes
            ):
                base_name = new.data
                wcr_escapes.extend(
                    (ie, base_name, copy.deepcopy(ie.data.subset))
                    for ie in dst.in_edges(new)
                    if ie.data is not None and ie.data.wcr is not None
                )
                new.data = rename[base_name]
                redirected_nodes.add(new)
        for e in dst.edges():
            src_redir = e.src in redirected_nodes
            dst_redir = e.dst in redirected_nodes
            if not (src_redir or dst_redir):
                continue
            if e in orig_endpoints:
                src_sub, dst_sub = orig_endpoints[e]
                scalar_sub = dace.subsets.Range([(0, 0, 1)])
                if src_redir and dst_redir:
                    e.data.data = e.dst.data
                    e.data.subset = scalar_sub
                    e.data.other_subset = copy.deepcopy(scalar_sub)
                elif dst_redir:
                    e.data.data = e.dst.data
                    e.data.subset = scalar_sub
                    e.data.other_subset = src_sub
                else:
                    e.data.data = e.src.data
                    e.data.subset = scalar_sub
                    e.data.other_subset = dst_sub
            elif e.data.data in rename:
                e.data.data = rename[e.data.data]
                e.data.subset = dace.subsets.Range([(0, 0, 1)])
        # Pass 2: per-clone-unique renames for INTERNAL transient writes (no multi-state
        # writes). One fresh name per source array; every clone-side AccessNode +
        # incident memlet rewritten to it.
        # A read-only node keeps the original name, so only the memlets of the renamed nodes follow it: a
        # read-modify-write (``z = z * x``) still reads the value from before the clone.
        internal_renames: dict = {}
        renamed_nodes: list = []
        for new in node_map.values():
            if not isinstance(new, dace.nodes.AccessNode):
                continue
            if new in redirected_nodes:
                continue
            arr_name = new.data
            desc = sdfg.arrays.get(arr_name)
            if desc is None or not desc.transient:
                continue
            if not is_written(dst, new):
                continue
            if arr_name not in internal_renames:
                internal_renames[arr_name] = sdfg.add_datadesc(arr_name, copy.deepcopy(desc), find_new_name=True)
            renamed_nodes.append((new, arr_name))
        for node, arr_name in renamed_nodes:
            for edge in dst.all_edges(node):
                for tree_edge in dst.memlet_tree(edge):
                    if tree_edge.data is not None and tree_edge.data.data == arr_name:
                        tree_edge.data.data = internal_renames[arr_name]
            node.data = internal_renames[arr_name]
        # Pass 3: rebuild predicated WCR escapes as ``_then = base <op> acc``.
        for edge, base_name, base_subset in wcr_escapes:
            self._seed_wcr_then(dst, edge, base_name, base_subset)

    def _seed_wcr_then(
        self, state: dace.SDFGState, edge: MultiConnectorEdge[Memlet], base_name: str, base_subset: subsets.Subset
    ) -> None:
        # Replace a redirected WCR escape write with an explicit base accumulate.
        write_node = edge.dst  # the _then_<arr> access node
        src = edge.src
        src_conn = edge.src_conn
        sdfg = state.sdfg
        if isinstance(src, dace.nodes.Tasklet):
            # A tasklet's value (``c[i] += a * b`` under ``if``, spgemm_hash) is staged through a scalar first.
            staged, _ = sdfg.add_scalar(
                f"_acc_{base_name}", sdfg.arrays[write_node.data].dtype, transient=True, find_new_name=True
            )
            staged_node = state.add_access(staged)
            state.add_edge(src, src_conn, staged_node, None, dace.Memlet(f"{staged}[0]"))
            src, src_conn = staged_node, None
        elif not isinstance(src, dace.nodes.AccessNode) or sdfg.arrays[src.data].total_size != 1:
            detail = src.data if isinstance(src, dace.nodes.AccessNode) else type(src).__name__
            raise NotImplementedError(
                "SameWriteSetIfElseToITECFG: predicated WCR write must come from a "
                f"single-element access node or a tasklet (got {detail!r})"
            )
        op_code = _wcr_apply_code(edge.data.wcr, "_base", "_acc")
        then_name = write_node.data
        src_name = src.data
        state.remove_edge(edge)
        acc_t = state.add_tasklet(
            name=f"wcr_acc_{base_name}",
            inputs=OrderedSet(("_base", "_acc")),
            outputs={"_o"},
            code=f"_o = {op_code}",
        )
        base_read = state.add_access(base_name)
        state.add_edge(base_read, None, acc_t, "_base", dace.Memlet(expr=f"{base_name}[{base_subset}]"))
        state.add_edge(src, src_conn, acc_t, "_acc", dace.Memlet(expr=f"{src_name}[0]"))
        state.add_edge(acc_t, "_o", write_node, None, dace.Memlet(expr=f"{then_name}[0]"))

    def _emit_ite_tasklet(
        self,
        sdfg: dace.SDFG,
        state: dace.SDFGState,
        arr_name: str,
        subset: subsets.Subset,
        then_name: str,
        else_name: str,
        cond_text: str,
        *,
        cond_array_name: str | None = None,
        cond_producer: dace.nodes.AccessNode | None = None,
    ) -> None:
        # Emit ``arr[subset] = ITE(_c, _t, _e)``, 3 operands wired as in-connectors.
        access_then = state.add_access(then_name)
        access_else = state.add_access(else_name)
        access_out = state.add_access(arr_name)
        subset_str = str(subset)

        if cond_array_name is not None:
            cond_access = cond_producer if cond_producer is not None else state.add_access(cond_array_name)
            t = state.add_tasklet(
                name=f"ITE_{arr_name}",
                inputs=OrderedSet(("_c", "_t", "_e")),
                outputs={"_o"},
                code="_o = ITE(_c, _t, _e)",
            )
            cond_subset = "0" if sdfg.arrays[cond_array_name].total_size == 1 else subset_str
            state.add_edge(cond_access, None, t, "_c", dace.Memlet(expr=f"{cond_array_name}[{cond_subset}]"))
        else:
            t = state.add_tasklet(
                name=f"ITE_{arr_name}",
                inputs=OrderedSet(("_t", "_e")),
                outputs={"_o"},
                code=f"_o = ITE({cond_text}, _t, _e)",
            )
        # (1,)-shaped per-arm temp (from ``_alloc``) reads at ``[0]`` regardless of write
        # subset: overwritten each iteration with the per-element value, so position 0 =
        # just-written value. Non-temp operand (absent-else single-arm fallback) names
        # original array, reads its subset.
        then_arr = sdfg.arrays.get(then_name)
        else_arr = sdfg.arrays.get(else_name)
        then_subset = "0" if then_arr is not None and tuple(then_arr.shape) == (1,) else subset_str
        else_subset = "0" if else_arr is not None and tuple(else_arr.shape) == (1,) else subset_str
        state.add_edge(access_then, None, t, "_t", dace.Memlet(expr=f"{then_name}[{then_subset}]"))
        state.add_edge(access_else, None, t, "_e", dace.Memlet(expr=f"{else_name}[{else_subset}]"))
        state.add_edge(t, "_o", access_out, None, dace.Memlet(expr=f"{arr_name}[{subset_str}]"))

    def _resolve_cond_to_array(
        self,
        sdfg: dace.SDFG,
        state: dace.SDFGState,
        cond_text: str,
        subset_str: str,
        *,
        skip_cb: ConditionalBlock | None = None,
    ) -> tuple[str, dace.nodes.AccessNode | None] | None:
        # Resolve ``cond_text`` to a per-lane bool transient for the ITE ``_c`` source.
        cond_text = cond_text.strip()
        if cond_text in sdfg.arrays:
            return cond_text, None
        direct = self._lift_interstate_cond_to_tasklet(sdfg, state, cond_text, subset_str, skip_cb=skip_cb)
        if direct is not None:
            return direct
        # Recipe 2.5: the cond reads an array subscript directly (``A[i] > K``); stage each element through
        # an in-connector so the converter does not see the array head as a scalar.
        array_pred = self._lift_array_predicate_cond(sdfg, state, cond_text, subset_str, skip_cb=skip_cb)
        if array_pred is not None:
            return array_pred
        return self._lift_compound_cond_to_tasklet(sdfg, state, cond_text, subset_str, skip_cb=skip_cb)

    def _lift_compound_cond_to_tasklet(
        self,
        sdfg: dace.SDFG,
        state: dace.SDFGState,
        cond_text: str,
        subset_str: str,
        *,
        skip_cb: ConditionalBlock | None = None,
    ) -> tuple[str, dace.nodes.AccessNode] | None:
        # ``cond_text`` = Python boolean expr over multiple symbols each set by an interstate-edge assignment (``(__tmp0
        # or __tmp1)``).
        import ast

        # Upstream simplification may rewrite Python boolean operators to C++ (``||``,
        # ``&&``, ``!``). Normalise back for the AST parser; substituted form = emitted
        # tasklet body.
        py_text = re.sub(r"\|\|", " or ", cond_text)
        py_text = re.sub(r"&&", " and ", py_text)
        py_text = re.sub(r"!\s*\(", "not (", py_text)
        try:
            tree = ast.parse(py_text, mode="eval").body
        except SyntaxError:
            return None
        names = sorted({n.id for n in ast.walk(tree) if isinstance(n, ast.Name)})
        # Direct lift handles the bare-name case (``cond_text`` == one symbol). Zero names
        # (pure constant) can't be lifted here -> caller bakes inline.
        if not names or cond_text in names:
            return None

        # Recurse; every name must resolve to an array (no partial lifts). Buffer each component's symbol
        # deletions (see ``_deferred_drops``); a nested compound discards only its own slice on refusal.
        outer_buffer = self._deferred_drops
        buffer = [] if outer_buffer is None else outer_buffer
        mark = len(buffer)
        self._deferred_drops = buffer
        try:
            lifted = {}
            for name in names:
                resolved = self._resolve_cond_to_array(sdfg, state, name, subset_str, skip_cb=skip_cb)
                if resolved is None:
                    del buffer[mark:]
                    return None
                lifted[name] = resolved
        finally:
            self._deferred_drops = outer_buffer
        # Every name resolved, so this compound has committed. Hand its buffered deletions to an
        # enclosing compound if there is one -- that one has still to commit -- else apply them.
        pending = buffer[mark:]
        del buffer[mark:]
        if outer_buffer is not None:
            outer_buffer.extend(pending)
        else:
            for drop_sdfg, drop_sym, drop_edges, drop_skip in pending:
                self._drop_interstate_symbol(drop_sdfg, drop_sym, drop_edges, skip_cb=drop_skip)

        # Shape from any lifted transient; all describe the same per-lane bool result.
        any_arr = next(iter(lifted.values()))[0]
        shape = sdfg.arrays[any_arr].shape

        cond_name, _ = sdfg.add_array(
            name="_cond_compound",
            shape=shape,
            dtype=dace.bool_,
            storage=dace.dtypes.StorageType.Register,
            transient=True,
            find_new_name=True,
        )

        # Substitute each lifted name in the normalised expr with its in-connector.
        # Word-boundary regex avoids touching names that are substrings of others.
        in_conn_names = {}
        cleaned = py_text
        for i, name in enumerate(names):
            conn = f"_c_{i}"
            in_conn_names[name] = conn
            cleaned = re.sub(rf"\b{re.escape(name)}\b", conn, cleaned)

        out_conn = f"_out_{cond_name}"
        t = state.add_tasklet(
            name=f"combine_cond_{cond_name}",
            inputs=dict.fromkeys(in_conn_names.values()),
            outputs={out_conn},
            code=f"{out_conn} = ({cleaned})",
        )
        for name, conn in in_conn_names.items():
            lifted_name, lifted_producer = lifted[name]
            # Reuse the producing access node so lift -> transient -> combine is one connected path (TSVC s271
            # otherwise ran combine before lift).
            lifted_access = lifted_producer if lifted_producer is not None else state.add_access(lifted_name)
            lifted_total = sdfg.arrays[lifted_name].total_size
            lifted_subset = "0" if lifted_total == 1 else subset_str
            state.add_edge(lifted_access, None, t, conn, dace.Memlet(expr=f"{lifted_name}[{lifted_subset}]"))

        cond_access = state.add_access(cond_name)
        # Lifted transient flat 1-D ``(N,)``: ``[0]`` for single-element conds, ``[0:N]``
        # for vector.
        if shape == (1,):
            cond_subset = "0"
        elif len(shape) == 1:
            cond_subset = f"0:{shape[0]}"
        else:
            cond_subset = subset_str
        state.add_edge(t, out_conn, cond_access, None, dace.Memlet(expr=f"{cond_name}[{cond_subset}]"))
        return cond_name, cond_access

    def _nested_gather_subscripts(self, sdfg: dace.SDFG, rhs: str) -> dict[str, "sympy.Basic"]:
        # The unique NESTED array subscripts in ``rhs`` -- an ``arr[...]`` read sitting inside another array subscript's
        # index (``w[idx[i], k]`` -> the ``idx[i]`` under ``w``), i.e. a gather index -- keyed by printed form (so a
        # repeated ``idx[i]`` collapses to one).
        arrays = set(sdfg.arrays.keys())
        try:
            expr = symbolic.SymExpr(rhs)
            base = expr.expr if isinstance(expr, symbolic.SymExpr) else expr
        except Exception:
            return {}
        printer = symbolic.DaceSympyPrinter(arrays)
        nested: dict[str, sympy.Basic] = {}
        for node in sympy.preorder_traversal(base):
            if isinstance(node, symbolic.Subscript) and str(node.args[0]) in arrays:
                for index_arg in node.args[1:]:
                    for sub in sympy.preorder_traversal(index_arg):
                        if isinstance(sub, symbolic.Subscript) and str(sub.args[0]) in arrays:
                            nested.setdefault(printer.doprint(sub), sub)
        return nested

    def _has_nested_subscript(self, sdfg: dace.SDFG, rhs: str) -> bool:
        # Whether ``rhs`` still carries an un-promotable nested gather subscript.
        return bool(self._nested_gather_subscripts(sdfg, rhs))

    def _promote_gather_indices(
        self, sdfg: dace.SDFG, def_edges: Iterable[Edge[InterstateEdge] | None] | None, rhs: str
    ) -> str:
        # Rewrite gather reads ``w[idx[i], k]`` in ``rhs`` to ``w[_gidx, k]`` by promoting each NESTED array-read index
        # ``idx[i]`` to a fresh interstate integer symbol.
        edges = [e for e in (def_edges or []) if e is not None]
        nested = self._nested_gather_subscripts(sdfg, rhs)
        if not nested or not edges:
            return rhs
        arrays = set(sdfg.arrays.keys())
        expr = symbolic.SymExpr(rhs)
        base = expr.expr if isinstance(expr, symbolic.SymExpr) else expr
        printer = symbolic.DaceSympyPrinter(arrays)
        replace: dict[sympy.Basic, sympy.Symbol] = {}
        for index_text, sub in nested.items():
            index_array = str(sub.args[0])
            # The index expression's non-array free symbols (e.g. the loop iterator) must be
            # in scope to assign on ``def_edges``; if any is not a registered SDFG symbol,
            # do NOT promote this index -- leave the nested subscript so the caller refuses
            # the lift rather than plant an out-of-scope ``_gidx = idx[i]`` assignment.
            index_syms = set()
            for index_arg in sub.args[1:]:
                index_syms |= {str(s) for s in index_arg.free_symbols}
            if any((s not in sdfg.symbols and s not in arrays) for s in index_syms):
                continue
            gidx = 0
            while f"_gidx_{gidx}" in sdfg.symbols or f"_gidx_{gidx}" in sdfg.arrays:
                gidx += 1
            gsym = f"_gidx_{gidx}"
            sdfg.add_symbol(gsym, sdfg.arrays[index_array].dtype)
            for de in edges:
                de.data.assignments[gsym] = index_text
            replace[sub] = symbolic.pystr_to_symbolic(gsym)
        if not replace:
            return rhs
        return printer.doprint(base.xreplace(replace))

    def _inline_interstate_scalar_symbols(
        self, sdfg: dace.SDFG, rhs_text: str, exclude: set[str]
    ) -> tuple[str, dict[str, list[Edge[InterstateEdge]]]]:
        # Substitute interstate-defined scalar symbols in ``rhs_text`` recursively so the lifted cond reads
        # only arrays and mapped symbols. Scans are deferred to the names present: ``_protected_symbols``
        # re-walks ``sdfg.free_symbols`` and cost 17% of the vectorizer on CloudSC when run eagerly.
        arrays = set(sdfg.arrays.keys())
        all_defs: dict[str, list] | None = None
        protected: set | None = None
        defs: dict[str, tuple[str, list] | None] = {}  # name -> definition, or None = not inlinable

        def definition_of(name: str) -> tuple[str, list[Edge[InterstateEdge]]] | None:
            """``(rhs, edges)`` for a name safe to inline, else ``None``. Classified once per name.

            A symbol is safe to inline only if it has exactly ONE distinct RHS across all its
            assigning edges (a single, path-independent reaching value) and is NOT self-referential
            (``k = k + 1`` is a loop-carried recurrence, not a staged read -- inlining it would
            re-fire the fixpoint and grow the text). Protected symbols (free / parent-bound / loop
            variables) are never inlined or pruned.
            """
            nonlocal all_defs, protected
            if name in defs:
                return defs[name]
            if all_defs is None:
                all_defs = {}
                for cfg in sdfg.all_control_flow_regions(recursive=True):
                    for e in cfg.edges():
                        for lhs, rhs in (e.data.assignments or {}).items():
                            all_defs.setdefault(lhs, []).append((str(rhs), e))
            deflist = all_defs.get(name)
            if deflist is None:
                defs[name] = None
                return None
            if protected is None:
                protected = self._protected_symbols(sdfg)
            if name in protected:
                defs[name] = None
                return None
            if len({r for r, _ in deflist}) != 1:
                defs[name] = None  # path-dependent reaching value -- inlining an arbitrary one is unsound
                return None
            rhs_i = deflist[0][0]
            try:
                if name in set(symbolic.free_symbols_and_functions(rhs_i)):
                    defs[name] = None  # self-referential recurrence, not a staged read
                    return None
            except Exception:
                pass
            defs[name] = (rhs_i, [e for _, e in deflist])
            return defs[name]

        inlined: dict = {}  # sym -> [edges assigning it]; all pruned together by the caller
        text = rhs_text
        # Fixpoint with an iteration cap guarding against pathological (mutually-recursive) cycles;
        # single-def non-self-referential staged reads are acyclic so this converges in one/two passes.
        for _ in range(64):
            try:
                names = set(symbolic.free_symbols_and_functions(text))
            except Exception:
                break
            # Order the cheap refusals (an array name, the lifted symbol itself) ahead of
            # ``definition_of``, so a text naming only arrays never triggers a scan.
            targets = sorted(n for n in names if n not in arrays and n not in exclude and definition_of(n) is not None)
            if not targets:
                break
            for name in targets:
                def_rhs, def_edges = defs[name]
                text = re.sub(rf"\b{re.escape(name)}\b", f"({def_rhs})", text)
                inlined[name] = def_edges
        return text, inlined

    def _protected_symbols(self, sdfg: dace.SDFG) -> set[str]:
        # Symbols that must never be inlined or dropped: externally-required free symbols, parameters bound by the
        # parent nested-SDFG mapping, and loop variables (whose updates live in loop metadata, not interstate edges).

        protected = set(map(str, sdfg.free_symbols))
        if sdfg.parent_nsdfg_node is not None:
            protected |= set(sdfg.parent_nsdfg_node.symbol_mapping.keys())
        for cfg in sdfg.all_control_flow_regions(recursive=False):
            if isinstance(cfg, LoopRegion) and cfg.loop_variable:
                protected.add(str(cfg.loop_variable))
        return protected

    def _drop_interstate_symbol(
        self,
        sdfg: dace.SDFG,
        sym: str,
        edges: Iterable[Edge[InterstateEdge] | None],
        *,
        skip_cb: ConditionalBlock | None = None,
    ) -> None:
        # Delete ``sym``'s assignment from EVERY edge in ``edges``, then drop it from the symbol registry + parent
        # mapping ONLY once no interstate edge still assigns it.
        if self._deferred_drops is not None:
            self._deferred_drops.append((sdfg, sym, edges, skip_cb))
            return
        if sym in self._protected_symbols(sdfg):
            return
        if symbol_has_external_consumer(sdfg, sym, skip_cb=skip_cb):
            return
        for e in edges:
            if e is not None and sym in (e.data.assignments or {}):
                del e.data.assignments[sym]
        still_assigned = any(
            sym in (e.data.assignments or {})
            for cfg in sdfg.all_control_flow_regions(recursive=True)
            for e in cfg.edges()
        )
        if still_assigned:
            return
        if sym in sdfg.symbols:
            sdfg.remove_symbol(sym)
        if sdfg.parent_nsdfg_node is not None and sym in sdfg.parent_nsdfg_node.symbol_mapping:
            del sdfg.parent_nsdfg_node.symbol_mapping[sym]

    def _lift_interstate_cond_to_tasklet(
        self,
        sdfg: dace.SDFG,
        state: dace.SDFGState,
        cond_sym: str,
        subset_str: str,
        *,
        skip_cb: ConditionalBlock | None = None,
    ) -> tuple[str, dace.nodes.AccessNode] | None:
        # Walk the CFG for an interstate-edge assignment to ``cond_sym``.
        rhs = None
        def_edge = None
        for cfg in sdfg.all_control_flow_regions(recursive=True):
            for e in cfg.edges():
                assigns = e.data.assignments
                if cond_sym in assigns:
                    rhs = assigns[cond_sym]
                    def_edge = e
                    break
            if rhs is not None:
                break
        if rhs is None:
            return None
        # Only a symbol with one path-independent definition has a value to lift (the inliner's rule):
        # a free, self-referential (``k = k - 1``) or multiply-defined symbol does not.
        if cond_sym not in self._inline_interstate_scalar_symbols(sdfg, cond_sym, exclude=set())[1]:
            return None
        # Cond RHS may reference OTHER interstate-defined scalar symbols (staged element
        # reads like ``a_index_0 = a[_loop_it_1]``). Inline them into their array-read
        # definitions so the lifted tasklet stages them through connectors instead of
        # leaving orphaned free symbols on the (nested) SDFG.
        rhs, inlined_syms = self._inline_interstate_scalar_symbols(sdfg, str(rhs), exclude={cond_sym})
        # No mutation yet: a refusal below keeps the cond as free-symbol text, which must still have its
        # definition. The prune happens on the committed path.

        # Promote nested gather index reads in the cond value (``w[idx[i], k]``) to interstate integer
        # symbols so the staged read is a symbolic-indexed memlet ``w[_gidx, k]``.
        rhs = self._promote_gather_indices(sdfg, [def_edge], rhs)
        # An un-promotable gather (no def edge, or an out-of-scope index) cannot be staged as a
        # memlet -- refuse the lift rather than emit a bare-pointer read that miscompiles.
        if self._has_nested_subscript(sdfg, rhs):
            return None

        # Collect arrays the RHS reads. Subscript ``c[i]``'s ``free_symbols`` = indices
        # only, so ``free_symbols_and_functions`` misses the array head --
        # :func:`symbolic.arrays` gets it. Union both to catch a bare ref
        # (``cond_sym = c``) and a bracketed one (``cond_sym = c[i]``).
        try:
            free_vars = set(symbolic.arrays(rhs)) | set(symbolic.free_symbols_and_functions(rhs))
        except Exception:
            return None
        arr_reads = sorted(v for v in free_vars if v in sdfg.arrays)

        # Type the lifted transient by the RHS: a bare value (``cond_sym = b[i]``) keeps its own dtype (bool
        # would truncate it, TSVC s271); a predicate RHS is ``bool`` so the boolean chain stays single-dtype.
        if arr_reads and not _rhs_is_predicate(rhs):
            template = sdfg.arrays[arr_reads[0]]
            cond_dtype = template.dtype
            # Size to the cond range's element count, not the source shape (TSVC s343 reads one element of
            # ``bb``; a 2-D transient mismatches the 1-D merge memlet).
            try:
                subset_obj = dace.subsets.Range.from_string(subset_str)
                total = subset_obj.num_elements_exact()
                shape = (int(total),) if int(total) > 0 else (1,)
            except Exception:
                shape = template.shape
        elif arr_reads:
            # Predicate RHS with array reads: bool result, range-sized.
            cond_dtype = dace.bool_
            try:
                subset_obj = dace.subsets.Range.from_string(subset_str)
                total = subset_obj.num_elements_exact()
                shape = (int(total),) if int(total) > 0 else (1,)
            except Exception:
                shape = (1,)
        elif _rhs_is_predicate(rhs):
            shape = (1,)
            cond_dtype = dace.bool_
        else:
            # A symbolic value (``m = n - 1`` feeding ``m > 1``) keeps the symbol's type; ``bool`` truncates it.
            shape = (1,)
            cond_dtype = (
                sdfg.symbols[cond_sym]
                if cond_sym in sdfg.symbols
                else required(def_edge).data.new_symbols(sdfg, sdfg.symbols)[cond_sym]
            )
        cond_name, _ = sdfg.add_array(
            name=f"_cond_{cond_sym}",
            shape=shape,
            dtype=cond_dtype,
            storage=dace.dtypes.StorageType.Register,
            transient=True,
            find_new_name=True,
        )

        # Substitute each array reference with its in-connector. RHS may write
        # ``arr[idx]`` or bare ``arr``; ``replace_array_accesses_with_connectors`` parses
        # via :class:`SymExpr`, rewrites both structurally so identifier overlaps (``arr``
        # vs ``arr10``) can't corrupt the result.
        cleaned_rhs, element_reads = replace_element_reads_with_connectors(rhs, arr_reads, sdfg.arrays.keys())

        out_conn = f"_out_{cond_name}"
        t = state.add_tasklet(
            name=f"lift_cond_{cond_sym}",
            inputs=dict.fromkeys(connector for _, _, connector in element_reads),
            outputs={out_conn},
            code=f"{out_conn} = ({cleaned_rhs})",
        )
        wire_element_reads(sdfg, state, t, element_reads, subset_str)
        cond_access = state.add_access(cond_name)
        # Flat 1-D transient indexing (as in the compound recipe): ``[0]`` single-element,
        # ``[0:N]`` vector.
        if shape == (1,):
            cond_subset = "0"
        elif len(shape) == 1:
            cond_subset = f"0:{shape[0]}"
        else:
            cond_subset = subset_str
        state.add_edge(t, out_conn, cond_access, None, dace.Memlet(expr=f"{cond_name}[{cond_subset}]"))

        # Committed: delete every edge assigning ``cond_sym`` and drop it only when nothing else reads it.
        # Collected after the rewrites above so the edge list is current.
        cond_edges = [
            e
            for cfg in sdfg.all_control_flow_regions(recursive=True)
            for e in cfg.edges()
            if cond_sym in (e.data.assignments or {})
        ]
        self._drop_interstate_symbol(sdfg, cond_sym, cond_edges, skip_cb=skip_cb)
        # Prune each inlined scalar symbol's definitions once it has no remaining consumer (its only
        # use was the now-inlined cond RHS). A still-consumed symbol keeps its def -- the inlined
        # tasklet form is an equivalent per-lane duplicate.
        for sym, def_edges in inlined_syms.items():
            self._drop_interstate_symbol(sdfg, sym, def_edges, skip_cb=skip_cb)
        return cond_name, cond_access

    def _lift_array_predicate_cond(
        self,
        sdfg: dace.SDFG,
        state: dace.SDFGState,
        cond_text: str,
        subset_str: str,
        *,
        skip_cb: ConditionalBlock | None = None,
    ) -> tuple[str, dace.nodes.AccessNode] | None:
        # Stage a guard that directly reads array subscripts (``A[i] > K``) into a per-lane bool transient.
        # Symbol expansion does not mutate; the prune fires only once the recipe commits.
        expanded, inlined_syms = self._inline_interstate_scalar_symbols(sdfg, cond_text, exclude=set())
        # Promote nested gather indices in the guard (``w[idx[i], k] > K``) to integer symbols on every edge
        # feeding this state; a string-rebuilt nested subscript degenerates to a pointer read.
        expanded = self._promote_gather_indices(sdfg, state.parent_graph.in_edges(state), expanded)
        # If a gather index survives (no dominating edge to hoist onto -- a CFG start block --
        # or an out-of-scope index symbol), the guard cannot be represented as a memlet;
        # refuse the lift (the caller keeps it as free-symbol text) rather than emit a
        # bare-pointer read that miscompiles.
        if self._has_nested_subscript(sdfg, expanded):
            return None
        # Union both accessors: ``symbolic.arrays`` catches bracketed reads, ``free_symbols_and_functions``
        # a bare array ref (current-lane element), which is wired at ``subset_str``.
        try:
            free_vars = set(symbolic.arrays(expanded)) | set(symbolic.free_symbols_and_functions(expanded))
        except Exception:  # noqa: BLE001 -- unparsable expr: let the caller fall back
            return None
        arr_reads = sorted(v for v in free_vars if v in sdfg.arrays)
        if not arr_reads:
            return None
        # Recipe commits: the inlined symbols now live inside the lifted tasklet body, so
        # prune each interstate definition whose only remaining consumer was this guard
        # (``_drop_interstate_symbol`` keeps a still-consumed / protected symbol in place).
        cond_text = expanded
        for sym, def_edges in inlined_syms.items():
            self._drop_interstate_symbol(sdfg, sym, def_edges, skip_cb=skip_cb)
        # Guard is a predicate -> one bool per lane; size transient to cond range (flat
        # 1-D extent, as interstate recipe).
        try:
            total = int(dace.subsets.Range.from_string(subset_str).num_elements_exact())
            shape = (total,) if total > 0 else (1,)
        except Exception:  # noqa: BLE001
            shape = (1,)
        cond_name, _ = sdfg.add_array(
            name="_cond_expr",
            shape=shape,
            dtype=dace.bool_,
            storage=dace.dtypes.StorageType.Register,
            transient=True,
            find_new_name=True,
        )
        cleaned_rhs, element_reads = replace_element_reads_with_connectors(cond_text, arr_reads, sdfg.arrays.keys())
        out_conn = f"_out_{cond_name}"
        t = state.add_tasklet(
            name="lift_cond_expr",
            inputs=dict.fromkeys(connector for _, _, connector in element_reads),
            outputs={out_conn},
            code=f"{out_conn} = ({cleaned_rhs})",
        )
        wire_element_reads(sdfg, state, t, element_reads, subset_str)
        cond_access = state.add_access(cond_name)
        cond_subset = "0" if shape == (1,) else f"0:{shape[0]}"
        state.add_edge(t, out_conn, cond_access, None, dace.Memlet(expr=f"{cond_name}[{cond_subset}]"))
        return cond_name, cond_access
