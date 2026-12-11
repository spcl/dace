# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""One dependence analysis for the fusion and distribution family.

Distribution: every loop body is split into one loop per strongly connected component of its
dependence graph, so each part that can be parallel is a perfect nest. Fusion (after
parallelization): adjacent loops or maps over the same or a shared iteration space whose
dependences allow it are one, so no intermediate array is written and read. Both decisions are
answers of ONE dependence analysis over a body or a pair of scopes.
"""

import enum
import heapq
import math
from dataclasses import dataclass
from typing import Any

import sympy as sp

from dace import SDFG, Memlet, subsets, symbolic
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import (
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    SDFGState,
)
from dace.transformation.interstate.loop_to_map import smt_proves_disjoint_boxes
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.buffer_expansion import BufferExpansion, iteration_private_buffers
from dace.transformation.passes.canonicalize.value_forwarding import wcr_writer
from dace.transformation.passes.loop_fission import linear_blocks


@dataclass(frozen=True)
class Statement:
    """One schedulable unit of ``body`` with its array and symbol accesses."""

    node: nodes.Node | ControlFlowBlock
    reads: tuple[tuple[str, subsets.Range], ...]
    writes: tuple[tuple[str, subsets.Range], ...]


class DepKind(enum.Enum):
    """How the later statement touches what the earlier one wrote, or vice versa."""

    FLOW = 1
    ANTI = 2
    OUTPUT = 3


@dataclass(frozen=True)
class Dependence:
    """A dependence from statement ``src`` to statement ``dst`` (``src <= dst``)."""

    src: int
    dst: int
    kind: DepKind
    distance: tuple[sp.Basic, ...] | None


def empty_range() -> subsets.Range:
    """A subset for a bare symbol: no dimensions, so it overlaps every access of the same name."""
    return subsets.Range([])


def parsed_bound(bound: object) -> sp.Basic:
    """``bound`` re-read through DaCe's own parser, so ``/`` and ``int_floor`` mean one thing."""
    return symbolic.pystr_to_symbolic(str(bound))


def bound_names(expr: sp.Basic) -> set[str]:
    """The free symbol names of ``expr``."""
    return {str(symbol) for symbol in expr.free_symbols}


def owner_arrays(body: SDFGState | ControlFlowRegion) -> dict[str, object]:
    """The data descriptors visible from ``body``."""
    if isinstance(body, SDFG):
        return body.arrays
    return body.sdfg.arrays


def memlet_side_access(
    edge: MultiConnectorEdge[Memlet], state: SDFGState, read_side: bool
) -> tuple[str, subsets.Range] | None:
    """The ``(container, subset)`` the memlet touches on its read (src) or write (dst) side.

    Empty memlets are ordering edges: they move no data and are never read here. A side whose
    endpoint names another container (a copy or view edge) is not in that container's index
    space, so it contributes nothing under this name; the other side still does.
    """
    data = edge.data
    if data is None or data.is_empty():
        return None
    subset = data.get_src_subset(edge, state) if read_side else data.get_dst_subset(edge, state)
    if not isinstance(subset, subsets.Range):
        return None
    side_node = edge.src if read_side else edge.dst
    if isinstance(side_node, nodes.AccessNode) and side_node.data != data.data:
        return None
    return (data.data, subset)


def node_accesses(
    state: SDFGState, node: nodes.Node, entry_side: bool = False
) -> tuple[list[tuple[str, subsets.Range]], list[tuple[str, subsets.Range]]]:
    """The ``(reads, writes)`` of one dataflow node.

    A compute node reads its in-edges (src side) and writes its out-edges (dst side); an
    access node is written by its in-edges and read by its out-edges. A WCR edge reads its
    destination, so it counts as both. With ``entry_side``, only the in-edges count: how a
    map exit contributes its scope body's writes.
    """
    reads: list[tuple[str, subsets.Range]] = []
    writes: list[tuple[str, subsets.Range]] = []
    if isinstance(node, nodes.AccessNode):
        for edge in state.in_edges(node):
            access = memlet_side_access(edge, state, read_side=False)
            if access is not None:
                writes.append(access)
                if wcr_writer(edge):
                    reads.append(access)
        for edge in state.out_edges(node):
            access = memlet_side_access(edge, state, read_side=True)
            if access is not None:
                reads.append(access)
                if wcr_writer(edge):
                    writes.append(access)
        return reads, writes
    incoming = state.in_edges(node)
    outgoing = state.out_edges(node) if not entry_side else []
    for edge in incoming:
        if wcr_writer(edge):
            access = memlet_side_access(edge, state, read_side=False)
            if access is not None:
                reads.append(access)
                writes.append(access)
            continue
        access = memlet_side_access(edge, state, read_side=True)
        if access is not None:
            reads.append(access)
    for edge in outgoing:
        if wcr_writer(edge):
            access = memlet_side_access(edge, state, read_side=False)
            if access is not None:
                reads.append(access)
                writes.append(access)
            continue
        access = memlet_side_access(edge, state, read_side=False)
        if access is not None:
            writes.append(access)
    return reads, writes


def state_has_dropped_access(state: SDFGState) -> bool:
    """Whether any value memlet in ``state`` touches a subset the summaries drop (not a Range).

    Such an access (a frontend slice assignment's indirection subset) never reaches a
    statement's reads or writes, so dependences between the statements of this state alone
    would miss it: grouping must refuse rather than split on an incomplete picture. Accesses
    inside a nested loop are that loop's own grouping problem, not this state's.
    """
    for edge in state.edges():
        data = edge.data
        if data is None or data.is_empty():
            continue
        for subset in (data.subset, data.other_subset):
            if subset is not None and not isinstance(subset, subsets.Range):
                return True
    return False


def scoped_accesses(
    state: SDFGState, member: nodes.Node
) -> tuple[list[tuple[str, subsets.Range]], list[tuple[str, subsets.Range]]]:
    """The ``(reads, writes)`` of one member of a statement, boundary-aware at scope edges.

    A map entry reads its out-edges into the scope (the per-iteration slices fusion decides
    on, not the boundary union bound); a map exit writes its in-edges from the scope body.
    """
    if isinstance(member, nodes.MapEntry):
        reads: list[tuple[str, subsets.Range]] = []
        for edge in state.out_edges(member):
            access = memlet_side_access(edge, state, read_side=True)
            if access is not None:
                reads.append(access)
        return reads, []
    if isinstance(member, nodes.MapExit):
        return node_accesses(state, member, entry_side=True)
    return node_accesses(state, member)


def deduped(accesses: list[tuple[str, subsets.Range]]) -> tuple[tuple[str, subsets.Range], ...]:
    """``accesses`` without exact duplicates, in first-seen order."""
    kept: dict[tuple[str, str], tuple[str, subsets.Range]] = {}
    for name, subset in accesses:
        kept.setdefault((name, str(subset)), (name, subset))
    return tuple(kept.values())


def downstream_compute(state: SDFGState, start: nodes.Node) -> list[nodes.Node]:
    """Compute nodes reachable from ``start`` through access nodes only (copy chains)."""
    found: list[nodes.Node] = []
    seen: set[nodes.Node] = {start}
    stack: list[nodes.Node] = [start]
    while stack:
        node = stack.pop()
        for edge in state.out_edges(node):
            target = edge.dst
            if target in seen:
                continue
            seen.add(target)
            if isinstance(target, nodes.AccessNode):
                stack.append(target)
            else:
                found.append(target)
    return found


def upstream_compute(state: SDFGState, start: nodes.Node) -> list[nodes.Node]:
    """Compute nodes reaching ``start`` through access nodes only (copy chains)."""
    found: list[nodes.Node] = []
    seen: set[nodes.Node] = {start}
    stack: list[nodes.Node] = [start]
    while stack:
        node = stack.pop()
        for edge in state.in_edges(node):
            source = edge.src
            if source in seen:
                continue
            seen.add(source)
            if isinstance(source, nodes.AccessNode):
                stack.append(source)
            else:
                found.append(source)
    return found


def compute_statements(state: SDFGState) -> list[Statement]:
    """One statement per top-level compute node of ``state``.

    A top-level map entry stands for its whole scope (every nested node is folded into its
    summary); any other nested compute node is folded into its enclosing scope the same way.
    Access nodes and map exits never own a statement: their edges are attributed through the
    compute nodes that touch them.
    """
    scope_of = state.scope_dict()
    statements: list[Statement] = []
    for node in state.nodes():
        if isinstance(node, (nodes.AccessNode, nodes.MapExit)):
            continue
        if scope_of.get(node) is not None:
            continue
        if isinstance(node, nodes.MapEntry):
            members = list(state.scope_subgraph(node).nodes())
        else:
            members = [node]
        reads: list[tuple[str, subsets.Range]] = []
        writes: list[tuple[str, subsets.Range]] = []
        for member in members:
            member_reads, member_writes = scoped_accesses(state, member)
            reads.extend(member_reads)
            writes.extend(member_writes)
        statements.append(Statement(node=node, reads=deduped(reads), writes=deduped(writes)))
    # Access-to-access edges (copies, scalar bridges) touch no compute node directly: the read
    # belongs to every downstream compute statement, the write to every upstream one. Either
    # side is kept only in its own container's index space (see memlet_side_access).
    top_of: dict[nodes.Node, nodes.Node] = {}
    for node in state.nodes():
        if isinstance(node, (nodes.AccessNode, nodes.MapExit)):
            continue
        top = node
        entry = scope_of.get(top)
        while entry is not None:
            top = entry
            entry = scope_of.get(top)
        top_of[node] = top
    index_of = {statement.node: index for index, statement in enumerate(statements)}
    extra_reads: dict[int, list[tuple[str, subsets.Range]]] = {}
    extra_writes: dict[int, list[tuple[str, subsets.Range]]] = {}
    for node in state.nodes():
        if not isinstance(node, nodes.AccessNode):
            continue
        for edge in state.out_edges(node):
            if not isinstance(edge.dst, nodes.AccessNode):
                continue
            if edge.data is None or edge.data.is_empty():
                continue
            read_access = memlet_side_access(edge, state, read_side=True)
            write_access = memlet_side_access(edge, state, read_side=False)
            if read_access is None and write_access is None:
                continue
            if read_access is not None:
                for comp in downstream_compute(state, edge.dst):
                    if comp in top_of and top_of[comp] in index_of:
                        extra_reads.setdefault(index_of[top_of[comp]], []).append(read_access)
            if write_access is not None:
                for comp in upstream_compute(state, edge.src):
                    if comp in top_of and top_of[comp] in index_of:
                        extra_writes.setdefault(index_of[top_of[comp]], []).append(write_access)
    if extra_reads or extra_writes:
        statements = [
            Statement(
                node=statement.node,
                reads=deduped(
                    list(statement.reads) + extra_reads.get(index, []),
                ),
                writes=deduped(
                    list(statement.writes) + extra_writes.get(index, []),
                ),
            )
            for index, statement in enumerate(statements)
        ]
    return statements


def statement_scope_params(state: SDFGState, statements: list[Statement]) -> list[tuple[str, ...]]:
    """The enclosing map parameters of each statement (a map's own parameters for scopes)."""
    scope_of = state.scope_dict()
    params: list[tuple[str, ...]] = []
    for statement in statements:
        node = statement.node
        if isinstance(node, nodes.MapEntry):
            params.append(tuple(node.map.params))
            continue
        entry = scope_of.get(node)
        params.append(tuple(entry.map.params) if entry is not None else ())
    return params


def scope_bound_names(body: SDFGState | ControlFlowRegion, axes: tuple[str, ...]) -> set[str]:
    """Names bound in ``body`` (axes, map parameters, loop variables): never symbol reads."""
    names = set(axes)
    if isinstance(body, SDFGState):
        states = [body]
    elif isinstance(body, (SDFG, LoopRegion)):
        states = list(body.states())
    else:
        states = []
    for state in states:
        for node in state.nodes():
            if isinstance(node, nodes.MapEntry):
                names.update(node.map.params)
    if isinstance(body, ControlFlowRegion):
        for region in body.all_control_flow_regions(recursive=True):
            if isinstance(region, LoopRegion) and region.loop_variable:
                names.add(region.loop_variable)
    return names


def varying_params(body: SDFGState | ControlFlowRegion) -> set[str]:
    """Every name that may vary inside ``body``: map parameters, loop variables, assigned symbols."""
    found: set[str] = set()
    if isinstance(body, SDFGState):
        states = [body]
    elif isinstance(body, (SDFG, LoopRegion)):
        states = list(body.states())
    else:
        states = []
    for state in states:
        for node in state.nodes():
            if isinstance(node, nodes.MapEntry):
                found.update(node.map.params)
    if isinstance(body, ControlFlowRegion):
        for region in body.all_control_flow_regions(recursive=True):
            if isinstance(region, LoopRegion) and region.loop_variable:
                found.add(region.loop_variable)
        if isinstance(body, (SDFG, LoopRegion)):
            for edge in body.all_interstate_edges():
                found.update(edge.data.assignments)
    return found


def assigned_symbols(block: ControlFlowBlock) -> set[str]:
    """The symbols interstate edges inside ``block`` assign."""
    if isinstance(block, SDFGState):
        return set()
    return {name for edge in block.all_interstate_edges() for name in edge.data.assignments}


def region_array_reads(block: ControlFlowBlock, arrays: dict[str, object]) -> set[str]:
    """Arrays ``block`` reads beside its memlets: interstate edges and branch conditions.

    Moved from loop_distribution.interstate_reads, which collects the same names; here they are
    charged with whole-array subsets because no memlet pins them.
    """
    if isinstance(block, SDFGState):
        return set()
    found: set[str] = set()
    for edge in block.all_interstate_edges():
        found.update(name for name in edge.data.free_symbols if name in arrays)
    for region in block.all_control_flow_regions(recursive=True):
        if not isinstance(region, ConditionalBlock):
            continue
        for condition, branch in region.branches:
            if condition is None:
                continue
            found.update(name for name in condition.get_free_symbols() if name in arrays)
    return found


def block_symbols(block: ControlFlowBlock) -> set[str]:
    """The free symbol names ``block`` reads (tasklet code, conditions, headers)."""
    return set(block.used_symbols(all_symbols=True))


def charged_edge_accesses(
    body: ControlFlowRegion,
) -> dict[ControlFlowBlock, tuple[set[str], set[str], set[str]]]:
    """Per block, the ``(array reads, symbol reads, symbol writes)`` of entering body edges.

    Moved from loop_distribution.charge_body_edges, which charges the same reads to the block
    the edge enters; symbol writes are added because a symbol another block assigns couples the
    two just as an array does.
    """
    arrays = owner_arrays(body)
    charged: dict[ControlFlowBlock, tuple[set[str], set[str], set[str]]] = {}
    for edge in body.edges():
        array_reads: set[str] = set()
        symbol_reads: set[str] = set()
        for name in edge.data.free_symbols:
            if name in arrays:
                array_reads.add(name)
            else:
                symbol_reads.add(name)
        symbol_writes = set(edge.data.assignments)
        old_reads, old_symbols, old_assigned = charged.get(edge.dst, (set(), set(), set()))
        charged[edge.dst] = (old_reads | array_reads, old_symbols | symbol_reads, old_assigned | symbol_writes)
    return charged


def block_accesses(
    block: ControlFlowBlock,
    arrays: dict[str, object],
    bound: set[str],
    charged: tuple[set[str], set[str], set[str]] | None,
) -> tuple[tuple[tuple[str, subsets.Range], ...], tuple[tuple[str, subsets.Range], ...]]:
    """The ``(reads, writes)`` summary of one body block.

    Every memlet inside counts with its own subset; arrays read beside memlets count whole
    (nothing pins them); bare symbols count with an empty subset, which overlaps every access
    of the same name. Symbols in ``bound`` (axes, map parameters, loop variables) are bound,
    never read.
    """
    reads: list[tuple[str, subsets.Range]] = []
    writes: list[tuple[str, subsets.Range]] = []
    states = [block] if isinstance(block, SDFGState) else list(block.states())
    memlet_names: set[str] = set()
    for state in states:
        for node in state.nodes():
            node_reads, node_writes = scoped_accesses(state, node)
            reads.extend(node_reads)
            writes.extend(node_writes)
            memlet_names.update(name for name, subset in node_reads)
            memlet_names.update(name for name, subset in node_writes)
    # A copy edge into an access node naming another container (the frontend's slice
    # assignments) counts under neither side above: the write belongs to this block under
    # the destination's name, the read under the source's. Attribute both here, or a later
    # block reading the copy sees no dependence on this block and the split miscompiles.
    for state in states:
        for node in state.data_nodes():
            for edge in state.in_edges(node):
                if edge.data is None or edge.data.is_empty():
                    continue
                if memlet_side_access(edge, state, read_side=False) is not None:
                    continue
                subset = edge.data.get_dst_subset(edge, state)
                if isinstance(subset, subsets.Range):
                    writes.append((node.data, subset))
                    if wcr_writer(edge):
                        reads.append((node.data, subset))
            for edge in state.out_edges(node):
                if edge.data is None or edge.data.is_empty():
                    continue
                if memlet_side_access(edge, state, read_side=True) is not None:
                    continue
                subset = edge.data.get_src_subset(edge, state)
                if isinstance(subset, subsets.Range):
                    reads.append((node.data, subset))
                    if wcr_writer(edge):
                        writes.append((node.data, subset))
    extra_arrays = region_array_reads(block, arrays)
    if charged is not None:
        extra_arrays |= charged[0]
    reads.extend(
        (name, subsets.Range.from_array(arrays[name]))
        for name in sorted(extra_arrays)
        if name not in memlet_names and name in arrays
    )
    symbol_reads = {name for name in block_symbols(block) if name not in arrays}
    if charged is not None:
        symbol_reads |= charged[1]
    reads.extend((name, empty_range()) for name in sorted(symbol_reads) if name not in bound)
    symbol_writes = assigned_symbols(block)
    if charged is not None:
        symbol_writes |= charged[2]
    writes.extend((name, empty_range()) for name in sorted(symbol_writes) if name not in arrays and name not in bound)
    return deduped(reads), deduped(writes)


def region_statements(body: ControlFlowRegion, axes: tuple[str, ...]) -> list[Statement]:
    """One statement per body block, in program order when the body is a linear chain."""
    order = linear_blocks(body, allow_assignments=True)
    blocks = order if order is not None else list(body.nodes())
    arrays = owner_arrays(body)
    bound = scope_bound_names(body, axes)
    charged = charged_edge_accesses(body)
    statements: list[Statement] = []
    for block in blocks:
        reads, writes = block_accesses(block, arrays, bound, charged.get(block))
        statements.append(Statement(node=block, reads=reads, writes=writes))
    return statements


def block_params(block: ControlFlowBlock) -> set[str]:
    """The names ``block`` binds itself: its loop variables and map parameters.

    These are a statement's scope parameters for the distance computation: two blocks whose
    inner loops run under different iterator names (``j`` in one, ``j_1`` in the next) still
    compare once :func:`pair_aliases` renames one side's parameters onto the other's by
    dimension position.
    """
    found: set[str] = set()
    if isinstance(block, LoopRegion) and block.loop_variable:
        found.add(block.loop_variable)
    states = [block] if isinstance(block, SDFGState) else list(block.states())
    for state in states:
        for node in state.nodes():
            if isinstance(node, nodes.MapEntry):
                found.update(node.map.params)
    if not isinstance(block, SDFGState):
        for region in block.all_control_flow_regions(recursive=True):
            if isinstance(region, LoopRegion) and region.loop_variable:
                found.add(region.loop_variable)
    return found


def loop_domain(loop: LoopRegion) -> tuple[object, object, object] | None:
    """The ``(start, end, stride)`` of ``loop``; ``None`` when any is unanalyzable."""
    start = loop_analysis.get_init_assignment(loop)
    end = loop_analysis.get_loop_end(loop)
    stride = loop_analysis.get_loop_stride(loop)
    if start is None or end is None or stride is None:
        return None
    return (start, end, stride)


def decomposed(expr: sp.Basic, axis: str) -> tuple[sp.Basic, sp.Basic] | None:
    """``(slope, offset)`` with ``expr == slope * axis + offset``; ``None`` unless affine."""
    matches = [symbol for symbol in expr.free_symbols if symbol.name == axis]
    if not matches:
        return (sp.Integer(0), expr)
    if len(matches) > 1:
        return None
    sym = matches[0]
    if not expr.is_polynomial(sym):
        return None
    slope = sp.diff(expr, sym)
    if any(symbol.name == axis for symbol in slope.free_symbols):
        return None
    offset = sp.expand(expr - slope * sym)
    if any(symbol.name == axis for symbol in offset.free_symbols):
        return None
    return (slope, offset)


def indices_disjoint(first: sp.Basic, second: sp.Basic, axis_names: set[str], params: set[str]) -> bool:
    """Whether two point indices provably never alias, by the linear-Diophantine criterion.

    Moved from LoopToMap's dimension test: the two expressions live in different iterations,
    so ``a1 * iw + b1 == a2 * ir + b2`` has an integer solution iff ``gcd(a1, a2)`` divides
    ``b2 - b1``. Only a loop-invariant pair (nothing varies) is decided by plain inequality;
    anything else that is not decided this way is assumed to overlap.
    """
    try:
        first, second = symbolic.equalize_symbols(first, second)
        varying = (bound_names(first) | bound_names(second)) & (axis_names | params)
        if not varying:
            return symbolic.simplify(first - second) != 0
        axes_here = (bound_names(first) | bound_names(second)) & axis_names
        if len(axes_here) != 1:
            return False
        axis = next(iter(axes_here))
        first_parts = decomposed(first, axis)
        second_parts = decomposed(second, axis)
        if first_parts is None or second_parts is None:
            return False
        slope_first, offset_first = first_parts
        slope_second, offset_second = second_parts
        if (bound_names(offset_first) | bound_names(offset_second)) & (axis_names | params):
            return False
        if not slope_first.is_Integer or not slope_second.is_Integer:
            return False
        if slope_first == 0 or slope_second == 0:
            return False
        if not offset_first.is_Integer or not offset_second.is_Integer:
            return False

        return (int(offset_second - offset_first) % math.gcd(int(slope_first), int(slope_second))) != 0
    except Exception:
        return False


def subsets_may_overlap(
    write_sub: subsets.Range,
    read_sub: subsets.Range,
    axis_names: set[str],
    params: set[str],
    smt: tuple[object, object, object, set[str], str] | None,
) -> bool:
    """Whether two accesses of one container may touch one element in any iteration pair.

    Point dimensions the Diophantine test clears are disjoint; anything else is assumed to
    overlap unless LoopToMap's access-range oracle proves the boxes disjoint. The oracle only
    ever answers disjoint (which drops the pair); every other outcome keeps it.
    """
    write_dims = list(write_sub.ndrange())
    read_dims = list(read_sub.ndrange())
    if len(write_dims) != len(read_dims) or not write_dims:
        return True
    for (wrb, wre, _), (rrb, rre, _) in zip(write_dims, read_dims):
        if wrb == wre and rrb == rre:
            try:
                first = parsed_bound(wrb)
                second = parsed_bound(rrb)
            except Exception:
                return True
            if indices_disjoint(first, second, axis_names, params):
                return False
    if all(wrb == wre and rrb == rre for (wrb, wre, _), (rrb, rre, _) in zip(write_dims, read_dims)):
        return True
    if smt is not None:
        start, end, step, varying, itersym = smt
        try:
            if smt_proves_disjoint_boxes(write_sub, read_sub, itersym, start, end, step, varying):
                return False
        except Exception:
            pass
    return True


def apply_aliases(expr: sp.Basic, aliases: dict[str, str]) -> sp.Basic:
    """Rewrite symbols ``aliases`` renames to one canonical instance each (algebra only)."""
    if not aliases:
        return expr
    repl: dict[sp.Basic, sp.Basic] = {}
    for symbol in expr.free_symbols:
        target = aliases.get(symbol.name)
        if target is not None and target != symbol.name:
            # Through DaCe's parser, like parsed_bound: a plain sympy Symbol never equals the
            # typed symbol the other side parsed to, and the equality checks below would miss.
            repl[symbol] = symbolic.pystr_to_symbolic(target)
    return expr.subs(repl) if repl else expr


def pair_aliases(
    write_params: tuple[str, ...],
    read_params: tuple[str, ...],
    write_sub: subsets.Range,
    read_sub: subsets.Range,
) -> dict[str, str] | None:
    """Map read-side scope parameters onto write-side ones, by dimension position.

    A producer over ``(i, k)`` and a consumer over ``j`` that indexes the shared intermediate
    at the same position can only be compared once ``j`` reads as ``i``; the rename is sound
    exactly when each side names one parameter per dimension with the same slope. ``None``
    when the position match is ambiguous; the caller then keeps the dependence as unknown.
    """
    if not write_params and not read_params:
        return {}
    write_names = set(write_params)
    read_names = set(read_params)
    alias: dict[str, str] = {}
    for (wrb, wre, _), (rrb, rre, _) in zip(write_sub.ndrange(), read_sub.ndrange()):
        if wrb != wre or rrb != rre:
            continue
        try:
            write_expr = parsed_bound(wrb)
            read_expr = parsed_bound(rrb)
        except Exception:
            return None
        write_side = [name for name in bound_names(write_expr) if name in write_names]
        read_side = [name for name in bound_names(read_expr) if name in read_names]
        if not write_side and not read_side:
            continue
        if not write_side or not read_side:
            continue
        if len(write_side) != 1 or len(read_side) != 1:
            return None
        write_parts = decomposed(write_expr, write_side[0])
        read_parts = decomposed(read_expr, read_side[0])
        if write_parts is None or read_parts is None:
            return None
        if write_parts[0] == 0 or symbolic.simplify(write_parts[0] - read_parts[0]) != 0:
            return None
        if read_side[0] in alias and alias[read_side[0]] != write_side[0]:
            return None
        alias[read_side[0]] = write_side[0]
    if len(set(alias.values())) != len(alias):
        return None
    return alias


def pair_distance(
    write_sub: subsets.Range,
    read_sub: subsets.Range,
    axes: tuple[str, ...],
    aliases: dict[str, str] | None,
    params: set[str],
) -> tuple[sp.Basic, ...] | None:
    """The iteration distance ``(dst - src)`` per axis for one overlapping subset pair.

    Writes the FLOW sign (``write offset - read offset``); the caller negates it for ANTI.
    ``None`` when any axis cannot be pinned: an axis in a range bound or in several
    dimensions, an invariant both sides share (a slot every iteration rewrites, so the carrying
    iteration is unknowable), a non-axis dimension that varies on both sides, or a distance
    that still names an axis or a varying parameter. Range footprints stay unknown even where
    a tighter test would pin them (loop_distribution's footprint rule); the dependence itself
    is still reported.
    """
    try:
        return pair_distance_inner(write_sub, read_sub, axes, aliases, params)
    except Exception:
        return None


def pair_distance_inner(
    write_sub: subsets.Range,
    read_sub: subsets.Range,
    axes: tuple[str, ...],
    aliases: dict[str, str] | None,
    params: set[str],
) -> tuple[sp.Basic, ...] | None:
    """The body of :func:`pair_distance`, raising where the answer is unknowable."""
    write_dims = list(write_sub.ndrange())
    read_dims = list(read_sub.ndrange())
    if len(write_dims) != len(read_dims) or not write_dims:
        return None
    if aliases is None:
        return None
    axis_names = set(axes)
    used_dims: set[int] = set()
    result: list[sp.Basic] = []
    for axis in axes:
        write_dim = None
        read_dim = None
        for dim, ((wrb, wre, _), (rrb, rre, _)) in enumerate(zip(write_dims, read_dims)):
            write_expr = apply_aliases(parsed_bound(wrb), aliases)
            read_expr = apply_aliases(parsed_bound(rrb), aliases)
            if wrb != wre and axis in bound_names(write_expr):
                return None
            if rrb != rre and axis in bound_names(read_expr):
                return None
            if wrb != wre or rrb != rre:
                continue
            write_hit = axis in bound_names(write_expr)
            read_hit = axis in bound_names(read_expr)
            if not write_hit and not read_hit:
                continue
            if write_hit != read_hit:
                return None
            if write_dim is not None:
                return None
            write_dim = (dim, write_expr)
            read_dim = (dim, read_expr)
        if write_dim is None:
            return None
        if write_dim[0] != read_dim[0]:
            return None
        used_dims.add(write_dim[0])
        write_parts = decomposed(write_dim[1], axis)
        read_parts = decomposed(read_dim[1], axis)
        if write_parts is None or read_parts is None:
            return None
        slope_write, offset_write = write_parts
        slope_read, offset_read = read_parts
        if slope_write == 0 or symbolic.simplify(slope_write - slope_read) != 0:
            return None
        distance = symbolic.simplify((offset_write - offset_read) / slope_write)
        if bound_names(distance) & (axis_names | params):
            return None
        result.append(distance)
    for dim, ((wrb, wre, _), (rrb, rre, _)) in enumerate(zip(write_dims, read_dims)):
        if dim in used_dims:
            continue
        if wrb != wre or rrb != rre:
            if parsed_bound(wrb) == parsed_bound(rrb) and parsed_bound(wre) == parsed_bound(rre):
                continue
            return None
        write_expr = apply_aliases(parsed_bound(wrb), aliases)
        read_expr = apply_aliases(parsed_bound(rrb), aliases)
        if symbolic.simplify(write_expr - read_expr) == 0:
            continue
        write_free = bound_names(write_expr) & (params | axis_names)
        read_free = bound_names(read_expr) & (params | axis_names)
        if not write_free or not read_free:
            continue
        return None
    return tuple(result)


def common_distance(distances: list[tuple[sp.Basic, ...] | None]) -> tuple[sp.Basic, ...] | None:
    """The shared distance of every overlapping subset pair, ``None`` unless all agree."""
    if not distances:
        return None
    first = distances[0]
    if first is None:
        return None
    for distance in distances[1:]:
        if distance is None or len(distance) != len(first):
            return None
        if any(part != other for part, other in zip(distance, first)):
            return None
    return first


def region_setup(
    body: ControlFlowRegion, axes: tuple[str, ...]
) -> tuple[list[Statement], list[set[str]], set[str], tuple[object, object, object, set[str], str] | None]:
    """The statements, scope parameters, bound names and SMT oracle of a region body.

    Each block's parameters are the names it binds itself (:func:`block_params`), so two
    blocks iterating under different names still compare by dimension position.
    """
    statements = region_statements(body, axes)
    params_of = [
        block_params(statement.node) if isinstance(statement.node, ControlFlowBlock) else set()
        for statement in statements
    ]
    bound = set(axes) | varying_params(body)
    smt: tuple[object, object, object, set[str], str] | None = None
    if isinstance(body, LoopRegion) and len(axes) == 1 and body.loop_variable == axes[0]:
        domain = loop_domain(body)
        if domain is not None:
            start, end, step = domain
            smt = (start, end, step, bound - set(axes), axes[0])
    return statements, params_of, bound, smt


def statement_dependences(
    statements: list[Statement],
    axes: tuple[str, ...],
    params_of: list[set[str]],
    bound: set[str],
    smt: tuple[object, object, object, set[str], str] | None,
) -> list[Dependence]:
    """The flow, anti and output dependences among ``statements`` (the pair loop of :func:`dependences`)."""
    axis_names = set(axes)
    reads_of: list[dict[str, list[subsets.Range]]] = []
    writes_of: list[dict[str, list[subsets.Range]]] = []
    for statement in statements:
        reads: dict[str, list[subsets.Range]] = {}
        writes: dict[str, list[subsets.Range]] = {}
        for name, subset in statement.reads:
            reads.setdefault(name, []).append(subset)
        for name, subset in statement.writes:
            writes.setdefault(name, []).append(subset)
        reads_of.append(reads)
        writes_of.append(writes)

    found: list[Dependence] = []
    for src in range(len(statements)):
        for dst in range(src, len(statements)):
            if src == dst:
                for name in sorted(set(reads_of[src]) & set(writes_of[src])):
                    pairs = [
                        (write_sub, read_sub)
                        for write_sub in writes_of[src][name]
                        for read_sub in reads_of[src][name]
                        if subsets_may_overlap(write_sub, read_sub, axis_names, bound, smt)
                    ]
                    if pairs:
                        aliases_list = [
                            pair_aliases(tuple(params_of[src]), tuple(params_of[src]), write_sub, read_sub)
                            for write_sub, read_sub in pairs
                        ]
                        distances = [
                            pair_distance(write_sub, read_sub, axes, alias, params_of[src] | bound)
                            for (write_sub, read_sub), alias in zip(pairs, aliases_list)
                        ]
                        found.append(Dependence(src, dst, DepKind.FLOW, common_distance(distances)))
                for name in sorted(set(writes_of[src])):
                    subsets_here = writes_of[src][name]
                    if len(subsets_here) > 1 and not reads_of[src].get(name):
                        found.append(Dependence(src, dst, DepKind.OUTPUT, None))
                continue
            kinds: list[tuple[DepKind, dict[str, list[subsets.Range]], dict[str, list[subsets.Range]]]] = [
                (DepKind.FLOW, writes_of[src], reads_of[dst]),
                (DepKind.ANTI, reads_of[src], writes_of[dst]),
                (DepKind.OUTPUT, writes_of[src], writes_of[dst]),
            ]
            for kind, first, second in kinds:
                shared = sorted(set(first) & set(second))
                pairs = [
                    (write_sub, read_sub)
                    for name in shared
                    for write_sub in first[name]
                    for read_sub in second[name]
                    if subsets_may_overlap(write_sub, read_sub, axis_names, bound, smt)
                ]
                if not pairs:
                    continue
                write_params = params_of[src] if kind != DepKind.ANTI else params_of[dst]
                read_params = params_of[dst] if kind != DepKind.ANTI else params_of[src]
                aliases_list = [
                    pair_aliases(tuple(write_params), tuple(read_params), write_sub, read_sub)
                    for write_sub, read_sub in pairs
                ]
                distances = [
                    pair_distance(
                        write_sub,
                        read_sub,
                        axes,
                        alias,
                        (params_of[src] | params_of[dst]) | bound,
                    )
                    for (write_sub, read_sub), alias in zip(pairs, aliases_list)
                ]
                distance = common_distance(distances)
                if distance is not None and kind == DepKind.ANTI:
                    distance = tuple(symbolic.simplify(-part) for part in distance)
                found.append(Dependence(src, dst, kind, distance))
    return found


def dependences(body: SDFGState | ControlFlowRegion, axes: tuple[str, ...]) -> tuple[list[Statement], list[Dependence]]:
    """The statements of ``body`` and their flow, anti and output dependences.

    Statements are the top-level compute nodes of a state (a map entry standing for its whole
    scope) or the body blocks of a region, in deterministic order. Every pair sharing a
    container where at least one side writes is a dependence; its distance is the iteration
    distance ``(dst - src)`` per axis of ``axes`` (anti dependences are reported the other
    way round, ``(src - dst)``; see :func:`splits_cleanly`), or ``None`` when overlap is
    certain but the distance is not. Self pairs report FLOW when a statement reads and writes one container
    (what tells a parallel statement from a carried one) and OUTPUT when it writes one
    twice without reading it; a same-statement read-then-write is a FLOW. Self dependences
    on invariant transient slots report an unknown distance even when the slot is a
    same-iteration temporary: separating those from carried accumulators is the forwarding
    analysis's job, not this one's.
    """
    if isinstance(body, SDFGState):
        statements = compute_statements(body)
        scope_params = statement_scope_params(body, statements)
        smt: tuple[object, object, object, set[str], str] | None = None
        state_params = {name for params in scope_params for name in params}
        bound = set(axes) | state_params
        params_of = [set(params) for params in scope_params]
    elif isinstance(body, ControlFlowRegion):
        statements, params_of, bound, smt = region_setup(body, axes)
    else:
        raise TypeError(f"dependences needs an SDFGState or ControlFlowRegion, got {type(body)}")

    return statements, statement_dependences(statements, axes, params_of, bound, smt)


def splits_cleanly(kind: DepKind, distance: tuple[sp.Basic, ...] | None) -> bool:
    """Whether a dependence of ``kind`` with ``distance`` orders its statements across loops.

    One loop per component runs every source iteration before every destination iteration, so the
    split preserves values only when no overlapping pair runs the destination first. Flow distances
    are reported ``(dst - src)``: every known nonnegative part orders cleanly. Anti distances are
    reported the other way round (``(src - dst)``, against the :func:`dependences` docstring):
    every known nonpositive part orders cleanly. An unknown distance or a part pointing the other
    way couples the two statements into one component instead.
    """
    if distance is None:
        return False
    if kind == DepKind.ANTI:
        return all(symbolic.simplify(part).is_nonpositive is True for part in distance)
    return all(symbolic.simplify(part).is_nonnegative is True for part in distance)


def tarjan_sccs(count: int, successors: list[set[int]]) -> list[list[int]]:
    """Tarjan's strongly connected components of a graph on ``range(count)``.

    Vertices are visited in increasing index order and each adjacency in increasing order, so the
    same graph always yields the same components.
    """
    index_of: dict[int, int] = {}
    lowlink: dict[int, int] = {}
    on_stack: set[int] = set()
    stack: list[int] = []
    found: list[list[int]] = []
    counter = 0
    for root in range(count):
        if root in index_of:
            continue
        index_of[root] = lowlink[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        work: list[tuple[int, list[int]]] = [(root, sorted(successors[root], reverse=True))]
        while work:
            node, rest = work[-1]
            if rest:
                target = rest.pop()
                if target not in index_of:
                    index_of[target] = lowlink[target] = counter
                    counter += 1
                    stack.append(target)
                    on_stack.add(target)
                    work.append((target, sorted(successors[target], reverse=True)))
                elif target in on_stack:
                    lowlink[node] = min(lowlink[node], index_of[target])
            else:
                work.pop()
                if work:
                    parent = work[-1][0]
                    lowlink[parent] = min(lowlink[parent], lowlink[node])
                if lowlink[node] == index_of[node]:
                    part: list[int] = []
                    while True:
                        member = stack.pop()
                        on_stack.discard(member)
                        part.append(member)
                        if member == node:
                            break
                    found.append(part)
    return found


def components(stmts: list[Statement], deps: list[Dependence]) -> list[list[int]]:
    """The statement groups one distributed loop each runs, in dependence order.

    Every dependence orders its source's component before its destination's; a flow or anti
    dependence sequential loops would violate (see :func:`splits_cleanly`) couples its statements
    into one component instead, as does every dependence cycle. One flow case orders the other
    way: when every part of its distance points backwards, the destination reads in each
    iteration an element the source writes only in a later iteration, which the fused loop has
    not written yet -- running the destination's component first reproduces exactly those
    reads. Output dependences only order: the later write wins in the fused and in the
    distributed loop alike.

    Components come out topologically sorted, ties broken by least member index; members within a
    component are in increasing index order. The same statements and dependences always give the
    same partition.
    """
    count = len(stmts)
    successors: list[set[int]] = [set() for _ in range(count)]
    for dep in deps:
        if dep.src == dep.dst:
            continue
        if (
            dep.kind == DepKind.FLOW
            and dep.distance is not None
            and all(symbolic.simplify(part).is_nonpositive is True for part in dep.distance)
            and any(symbolic.simplify(part).is_negative is True for part in dep.distance)
        ):
            # Read-ahead: the destination's loop runs first, reading the source's elements
            # before the source's loop writes them, as the fused loop reads them.
            successors[dep.dst].add(dep.src)
            continue
        successors[dep.src].add(dep.dst)
        if dep.kind != DepKind.OUTPUT and not splits_cleanly(dep.kind, dep.distance):
            successors[dep.dst].add(dep.src)
    parts = tarjan_sccs(count, successors)
    comp_of = [-1] * count
    for cid, part in enumerate(parts):
        for member in part:
            comp_of[member] = cid
    first = [min(part) for part in parts]
    after: list[set[int]] = [set() for _ in parts]
    pending = [0] * len(parts)
    for src in range(count):
        for dst in successors[src]:
            before, following = comp_of[src], comp_of[dst]
            if before != following and following not in after[before]:
                after[before].add(following)
                pending[following] += 1
    ready: list[tuple[int, int]] = [(first[cid], cid) for cid in range(len(parts)) if pending[cid] == 0]
    heapq.heapify(ready)
    ordered: list[list[int]] = []
    while ready:
        _, cid = heapq.heappop(ready)
        ordered.append(sorted(parts[cid]))
        for nxt in sorted(after[cid]):
            pending[nxt] -= 1
            if pending[nxt] == 0:
                heapq.heappush(ready, (first[nxt], nxt))
    return ordered


def holds_iteration(block: ControlFlowBlock) -> bool:
    """Whether ``block`` is or holds a loop or a map."""
    if isinstance(block, SDFGState):
        return any(isinstance(node, nodes.MapEntry) for node in block.nodes())
    if not isinstance(block, ControlFlowRegion):
        return False
    if any(isinstance(region, LoopRegion) for region in block.all_control_flow_regions(recursive=True)):
        return True
    return any(isinstance(node, nodes.MapEntry) for state in block.states() for node in state.nodes())


def expanded_subset(subset: subsets.Range, slot: Any) -> subsets.Range:
    """``subset`` with one slot dimension indexed by ``slot`` prepended: one slot per iteration."""
    expr = str(slot)
    return subsets.Range([(expr, expr, 1), *subset.ndrange()])


def expansion_candidates(loop: LoopRegion, statements: list[Statement]) -> tuple[list[str], Any] | None:
    """The privatizable transients coupling ``loop``'s blocks, and the per-iteration slot index.

    A candidate is shared by two or more statements and read and written by one of them: only
    an accumulator one block updates and another reads couples the blocks for good, so without
    one expanding a shared value (a loop-invariant copy) only splits off a statement and hides
    the nest from the library lifts. The admission check is BufferExpansion's own. Pure.
    """
    if not loop.loop_variable:
        return None
    sdfg = loop.sdfg
    seen: dict[str, int] = {}
    accumulated: set[str] = set()
    for statement in statements:
        writes = {name for name, subset in statement.writes}
        reads = {name for name, subset in statement.reads}
        for name in writes | reads:
            if name in sdfg.arrays:
                seen[name] = seen.get(name, 0) + 1
        accumulated |= writes & reads
    shared = {name for name, count in seen.items() if count > 1}
    transients = {name for name in shared & accumulated if sdfg.arrays[name].transient}
    if not transients or BufferExpansion._loop_mappable(sdfg, loop):
        return None
    return iteration_private_buffers(sdfg, loop, shared)


def output_merged_components(
    statements: list[Statement],
    deps: list[Dependence],
    buffers: list[str],
    axes: tuple[str, ...],
    params_of: list[set[str]],
    bound: set[str],
    smt: tuple[object, object, object, set[str], str] | None,
) -> list[list[int]]:
    """The components of ``statements`` with overlapping writers of ``buffers`` merged into one.

    A buffer two blocks write in the same iteration (an accumulator and the statement that
    zeroes it) is judged on its unexpanded scalar -- where the later writer does not run
    whole-after the earlier one -- so the pair stays in one component, keeping the nest's
    init-and-accumulate shape for the lifts and the GPU sink. The merge is a synthetic
    unknown-distance flow dependence each way, so the topological order of the merged
    component against every other statement is the ordinary one.
    """
    axis_names = set(axes)
    extra: list[Dependence] = []
    for name in buffers:
        writers = [
            (index, subset)
            for index, statement in enumerate(statements)
            for written, subset in statement.writes
            if written == name
        ]
        for first in range(len(writers)):
            for second in range(first + 1, len(writers)):
                src, write_src = writers[first]
                dst, write_dst = writers[second]
                if src != dst and subsets_may_overlap(write_src, write_dst, axis_names, bound, smt):
                    extra.append(Dependence(src, dst, DepKind.FLOW, None))
                    extra.append(Dependence(dst, src, DepKind.FLOW, None))
    return components(statements, [*deps, *extra])


def expansion_groups(loop: LoopRegion, statements: list[Statement]) -> tuple[list[list[int]], list[str]] | None:
    """The components ``loop``'s body splits into once its coupling transients get one slot
    per iteration, and the buffers to expand to get them -- or ``None``.

    Each candidate of :func:`expansion_candidates` is judged as if indexed by the loop
    variable (:func:`expanded_subset`); only candidates two or more of the resulting
    components share are selected for expansion, so a container the split keeps inside one
    component stays a scalar there. The expansion is for a producer with work to run ahead of
    its consumer: some component before the last must hold an iteration. Pure: the caller
    expands the selected buffers and recomputes the components on the expanded loop.
    """
    if not loop.loop_variable:
        return None
    found = expansion_candidates(loop, statements)
    if found is None:
        return None
    buffers, slot = found
    candidates = set(buffers)
    simulated = [
        Statement(
            node=statement.node,
            reads=tuple(
                (name, expanded_subset(subset, slot) if name in candidates else subset)
                for name, subset in statement.reads
            ),
            writes=tuple(
                (name, expanded_subset(subset, slot) if name in candidates else subset)
                for name, subset in statement.writes
            ),
        )
        for statement in statements
    ]
    axes = (loop.loop_variable,)
    _, params_of, bound, smt = region_setup(loop, axes)
    simulated_deps = statement_dependences(simulated, axes, params_of, bound, smt)
    groups = output_merged_components(simulated, simulated_deps, buffers, axes, params_of, bound, smt)
    if len(groups) < 2:
        return None
    if not any(
        holds_iteration(statements[index].node)
        for group in groups[:-1]
        for index in group
        if isinstance(statements[index].node, ControlFlowBlock)
    ):
        return None
    groups_of: dict[str, set[int]] = {}
    for group_index, group in enumerate(groups):
        for index in group:
            for name, subset in (*simulated[index].reads, *simulated[index].writes):
                if name in candidates:
                    groups_of.setdefault(name, set()).add(group_index)
    selected = [name for name in buffers if len(groups_of.get(name, ())) >= 2]
    return (groups, selected) if selected else None
