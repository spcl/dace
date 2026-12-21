# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""One dependence analysis for the fusion and distribution family.

Distribution: every loop body is split into one loop per strongly connected component of its
dependence graph, so each part that can be parallel is a perfect nest. Fusion (after
parallelization): adjacent loops or maps over the same or a shared iteration space whose
dependences allow it are one, so no intermediate array is written and read. Both decisions are
answers of ONE dependence analysis over a body or a pair of scopes.
"""

import enum
import functools
import math
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import sympy as sp

from dace import SDFG, Memlet, subsets, symbolic
from dace import graphlib as nx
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
from dace.transformation.passes.buffer_expansion import iteration_private_buffers
from dace.transformation.passes.canonicalize.value_forwarding import wcr_writer
from dace.transformation.passes.loop_fission import linear_blocks

if TYPE_CHECKING:
    from dace.transformation.passes.parallelization.parallelize_loops import ProbeSession


@dataclass(frozen=True)
class Statement:
    """One schedulable unit with array and symbol accesses."""

    node: nodes.Node | ControlFlowBlock
    reads: tuple[tuple[str, subsets.Range], ...]
    writes: tuple[tuple[str, subsets.Range], ...]


class DepKind(enum.Enum):
    """How the later statement touches what the earlier wrote."""

    FLOW = 1
    ANTI = 2
    OUTPUT = 3


@dataclass(frozen=True)
class Dependence:
    """A dependence from src to dst."""

    src: int
    dst: int
    kind: DepKind
    distance: tuple[sp.Basic, ...] | None


def empty_range() -> subsets.Range:
    """Empty subset overlapping every access of the same name."""
    return subsets.Range([])


@functools.lru_cache(maxsize=8192, typed=True)
def parsed_bound(bound: object) -> sp.Basic:
    """Bound re-parsed through DaCe parser for consistent division."""
    return symbolic.pystr_to_symbolic(str(bound))


def bound_names(expr: sp.Basic) -> set[str]:
    """Free symbol names of an expression: a plain symbol prints as its name, so that is read instead of printed."""
    return {
        symbol.name if isinstance(symbol, sp.Symbol) and not isinstance(symbol, (sp.Dummy, sp.Wild)) else str(symbol)
        for symbol in expr.free_symbols
    }


def owner_arrays(body: SDFGState | ControlFlowRegion) -> dict[str, object]:
    """Data descriptors visible from a body."""
    if isinstance(body, SDFG):
        return body.arrays
    return body.sdfg.arrays


def memlet_side_access(
    edge: MultiConnectorEdge[Memlet], state: SDFGState, read_side: bool
) -> tuple[str, subsets.Range] | None:
    """Container and subset a memlet touches on its read or write side; ordering edges never count."""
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
    """Reads and writes of one dataflow node; WCR reads its destination."""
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
    """Whether a state touches a subset the summaries drop; grouping must refuse then."""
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
    """Reads and writes of one statement member, boundary-aware at scope edges."""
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
    """Accesses without exact duplicates, in first-seen order."""
    kept: dict[tuple[str, str], tuple[str, subsets.Range]] = {}
    for name, subset in accesses:
        kept.setdefault((name, str(subset)), (name, subset))
    return tuple(kept.values())


def walk_compute(state: SDFGState, start: nodes.Node, downstream: bool) -> list[nodes.Node]:
    """Compute nodes reaching or reachable from a node through access nodes only."""
    found: list[nodes.Node] = []
    seen: set[nodes.Node] = {start}
    stack: list[nodes.Node] = [start]
    while stack:
        node = stack.pop()
        for edge in state.out_edges(node) if downstream else state.in_edges(node):
            neighbor = edge.dst if downstream else edge.src
            if neighbor in seen:
                continue
            seen.add(neighbor)
            if isinstance(neighbor, nodes.AccessNode):
                stack.append(neighbor)
            else:
                found.append(neighbor)
    return found


def downstream_compute(state: SDFGState, start: nodes.Node) -> list[nodes.Node]:
    """Compute nodes reachable through access nodes only."""
    return walk_compute(state, start, downstream=True)


def upstream_compute(state: SDFGState, start: nodes.Node) -> list[nodes.Node]:
    """Compute nodes reaching through access nodes only."""
    return walk_compute(state, start, downstream=False)


def compute_statements(state: SDFGState) -> list[Statement]:
    """One statement per top-level compute node; maps stand for their scope."""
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
    """Enclosing map params per statement."""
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


def bound_iterators(body: SDFGState | ControlFlowBlock) -> set[str]:
    """Map params and loop variables bound inside a body."""
    names: set[str] = set()
    if isinstance(body, LoopRegion) and body.loop_variable:
        names.add(body.loop_variable)
    if isinstance(body, SDFGState):
        states = [body]
    elif isinstance(body, ControlFlowRegion):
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


def scope_bound_names(body: SDFGState | ControlFlowRegion, axes: tuple[str, ...]) -> set[str]:
    """Names bound in a body: never symbol reads."""
    return set(axes) | bound_iterators(body)


def varying_params(body: SDFGState | ControlFlowRegion) -> set[str]:
    """Names varying inside a body: params, loop vars, assigned symbols."""
    found = bound_iterators(body)
    if isinstance(body, (SDFG, LoopRegion)):
        for edge in body.all_interstate_edges():
            found.update(edge.data.assignments)
    return found


def assigned_symbols(block: ControlFlowBlock) -> set[str]:
    """Symbols interstate edges inside a block assign."""
    if isinstance(block, SDFGState):
        return set()
    return {name for edge in block.all_interstate_edges() for name in edge.data.assignments}


def region_array_reads(block: ControlFlowBlock, arrays: dict[str, object]) -> set[str]:
    """Arrays read beside memlets, charged whole."""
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
    """Free symbol names a block reads."""
    return set(block.used_symbols(all_symbols=True))


def charged_edge_accesses(
    body: ControlFlowRegion,
) -> dict[ControlFlowBlock, tuple[set[str], set[str], set[str]]]:
    """Per-block array reads, symbol reads and writes of entering edges."""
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
    """Reads and writes summary of one body block."""
    reads: list[tuple[str, subsets.Range]] = []
    writes: list[tuple[str, subsets.Range]] = []
    states = [block] if isinstance(block, SDFGState) else list(block.states())
    for state in states:
        for node in state.nodes():
            node_reads, node_writes = scoped_accesses(state, node)
            reads.extend(node_reads)
            writes.extend(node_writes)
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
    reads.extend((name, subsets.Range.from_array(arrays[name])) for name in sorted(extra_arrays) if name in arrays)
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
    """One statement per body block, program order when linear."""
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
    """Names a block binds; compared by dimension position across renames."""
    return bound_iterators(block)


def loop_domain(loop: LoopRegion) -> tuple[object, object, object] | None:
    """Start, end and stride of a loop, or None."""
    start = loop_analysis.get_init_assignment(loop)
    end = loop_analysis.get_loop_end(loop)
    stride = loop_analysis.get_loop_stride(loop)
    if start is None or end is None or stride is None:
        return None
    return (start, end, stride)


def indices_disjoint(first: sp.Basic, second: sp.Basic, axis_names: set[str], params: set[str]) -> bool:
    """Whether two point indices provably never alias by the Diophantine test.

    Kept apart from ``loop_to_map._dim_provably_disjoint``: that one also proves disjointness when a slope is
    zero and reparametrizes by the loop's start and step, which would turn refusals here into proofs.
    """
    first, second = symbolic.equalize_symbols(first, second)
    varying = (bound_names(first) | bound_names(second)) & (axis_names | params)
    if not varying:
        # Provably nonzero only: ``2 - k != 0`` holds as an expression, yet ``x[1]`` and ``x[k - 1]`` meet at k = 2
        return symbolic.simplify(first - second).is_nonzero is True
    axes_here = (bound_names(first) | bound_names(second)) & axis_names
    if len(axes_here) != 1:
        return False
    axis = next(iter(axes_here))
    first_parts = symbolic.affine_coefficients(first, axis)
    second_parts = symbolic.affine_coefficients(second, axis)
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


def subsets_may_overlap(
    write_sub: subsets.Range,
    read_sub: subsets.Range,
    axis_names: set[str],
    params: set[str],
    smt: tuple[object, object, object, set[str], str] | None,
) -> bool:
    """Whether two accesses may touch one element; SMT oracle only ever drops pairs."""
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
    points = all(wrb == wre and rrb == rre for (wrb, wre, _), (rrb, rre, _) in zip(write_dims, read_dims))
    if points and shift_separates(write_dims, read_dims, axis_names, params):
        return False
    if points:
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
    """Rewrite renamed symbols to one canonical instance."""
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
    """Map read-side params onto write-side ones by dimension; None when ambiguous."""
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
        write_parts = symbolic.affine_coefficients(write_expr, write_side[0])
        read_parts = symbolic.affine_coefficients(read_expr, read_side[0])
        if write_parts is None or read_parts is None:
            return None
        if write_parts[0] == 0 or read_parts[0] == 0:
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
    """Iteration distance per axis, or None when unknowable; anti reported negated by caller."""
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
    """Body of pair_distance, raising when unknowable."""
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
        # Every point dimension naming the axis, as (write, read) index
        hits: list[tuple[sp.Basic, sp.Basic]] = []
        for dim, ((wrb, wre, _), (rrb, rre, _)) in enumerate(zip(write_dims, read_dims)):
            write_expr = apply_aliases(parsed_bound(wrb), aliases)
            read_expr = apply_aliases(parsed_bound(rrb), aliases)
            if wrb != wre and axis in bound_names(write_expr):
                return None
            if rrb != rre and axis in bound_names(read_expr):
                return None
            if wrb != wre or rrb != rre:
                continue
            if axis not in bound_names(write_expr) | bound_names(read_expr):
                continue
            used_dims.add(dim)
            hits.append((write_expr, read_expr))
        distance = forced_shift(hits, axis)
        if distance is None or bound_names(distance) & (axis_names | params):
            return None
        result.append(distance)
    for dim, ((wrb, wre, _), (rrb, rre, _)) in enumerate(zip(write_dims, read_dims)):
        if dim in used_dims:
            continue
        if wrb != wre or rrb != rre:
            if parsed_bound(wrb) == parsed_bound(rrb) and parsed_bound(wre) == parsed_bound(rre):
                continue
            return None
        write_expr = parsed_bound(wrb)
        read_expr = apply_aliases(parsed_bound(rrb), aliases)
        if symbolic.simplify(write_expr - read_expr) == 0:
            continue
        write_free = bound_names(write_expr) & (params | axis_names)
        read_free = bound_names(parsed_bound(rrb)) & (params | axis_names)
        # Both sides iterate this dimension under their own alias-matched parameters, in
        # either direction: the dimension is internal to each statement, so it cannot
        # change the distance along ``axes``.
        if (
            write_free
            and read_free
            and write_free.isdisjoint(read_free)
            and all(aliases.get(name) in write_free for name in read_free)
            and not bound_names(write_expr) & axis_names
            and not bound_names(parsed_bound(rrb)) & axis_names
        ):
            continue
        if not write_free or not read_free:
            continue
        return None
    return tuple(result)


def forced_shift(hits: list[tuple[sp.Basic, sp.Basic]], axis: str) -> sp.Basic | None:
    """The only distance along ``axis`` at which a write and a read can meet, from the first of their point dimensions
    ``hits`` that is affine in the axis with one nonzero slope on both sides: that dimension meets only there, so a
    dependence, if the other dimensions allow one, has this distance. ``None`` when no dimension forces one."""
    for write_expr, read_expr in hits:
        write_parts = symbolic.affine_coefficients(write_expr, axis)
        read_parts = symbolic.affine_coefficients(read_expr, axis)
        if write_parts is None or read_parts is None:
            continue
        slope_write, offset_write = write_parts
        slope_read, offset_read = read_parts
        if slope_write == 0 or symbolic.simplify(slope_write - slope_read) != 0:
            continue
        return symbolic.simplify((offset_write - offset_read) / slope_write)
    return None


def shifted_gap(write_expr: sp.Basic, read_expr: sp.Basic, axis: str, distance: sp.Basic) -> sp.Basic:
    """``write(axis) - read(axis + distance)``: zero where the read ``distance`` iterations later meets the write."""
    write_expr, read_expr = symbolic.equalize_symbols(write_expr, read_expr)
    named = {str(s): s for s in read_expr.free_symbols}.get(axis, sp.Symbol(axis))
    return symbolic.simplify(write_expr - read_expr.subs(named, named + distance))


def common_distance(distances: list[tuple[sp.Basic, ...] | None]) -> tuple[sp.Basic, ...] | None:
    """Shared distance of every overlapping pair, or None."""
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
    """Statements, scope params, bound names and SMT oracle of a region body."""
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


def shift_separates(
    write_dims: list[tuple[Any, Any, Any]],
    read_dims: list[tuple[Any, Any, Any]],
    axis_names: set[str],
    params: set[str],
) -> bool:
    """Whether two point accesses never meet: one dimension forces the only distance along an axis at which they can
    (:func:`forced_shift`), and another is provably apart at that distance (``out[i, i // 2 + 1]`` against
    ``out[i, i // 2 + 2]``). Only pairs whose indices vary in that one axis alone are decided."""
    pairs = [(parsed_bound(w[0]), parsed_bound(r[0])) for w, r in zip(write_dims, read_dims)]
    varying = set().union(*(bound_names(w) | bound_names(r) for w, r in pairs)) & (axis_names | params)
    if len(varying) != 1 or not varying <= axis_names:
        return False
    axis = next(iter(varying))
    hits = [(w, r) for w, r in pairs if axis in bound_names(w) | bound_names(r)]
    distance = forced_shift(hits, axis)
    return distance is not None and any(shifted_gap(w, r, axis, distance).is_nonzero is True for w, r in pairs)


def statement_dependences(
    statements: list[Statement],
    axes: tuple[str, ...],
    params_of: list[set[str]],
    bound: set[str],
    smt: tuple[object, object, object, set[str], str] | None,
) -> list[Dependence]:
    """Flow, anti and output dependences among statements."""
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
                write_params = params_of[src]
                read_params = params_of[dst]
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
    """Statements of a body and their flow, anti and output dependences with per-axis distances."""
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
    """Whether a dependence orders its statements across loops; unknown never splits."""
    if distance is None:
        return False
    if kind == DepKind.ANTI:
        return all(symbolic.simplify(part).is_nonpositive is True for part in distance)
    return all(symbolic.simplify(part).is_nonnegative is True for part in distance)


def components(stmts: list[Statement], deps: list[Dependence]) -> list[list[int]]:
    """Statement groups one distributed loop each runs, in dependence order."""
    graph = nx.DiGraph()
    graph.add_nodes_from(range(len(stmts)))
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
            graph.add_edge(dep.dst, dep.src)
            continue
        graph.add_edge(dep.src, dep.dst)
        if dep.kind != DepKind.OUTPUT and not splits_cleanly(dep.kind, dep.distance):
            graph.add_edge(dep.dst, dep.src)
    condensed = nx.condensation(graph)
    members = {cid: sorted(condensed.nodes[cid]["members"]) for cid in condensed.nodes}
    return [members[cid] for cid in nx.lexicographical_topological_sort(condensed, key=lambda cid: members[cid][0])]


def holds_iteration(block: ControlFlowBlock) -> bool:
    """Whether a block is or holds a loop or map."""
    if isinstance(block, SDFGState):
        return any(isinstance(node, nodes.MapEntry) for node in block.nodes())
    if not isinstance(block, ControlFlowRegion):
        return False
    if any(isinstance(region, LoopRegion) for region in block.all_control_flow_regions(recursive=True)):
        return True
    return any(isinstance(node, nodes.MapEntry) for state in block.states() for node in state.nodes())


def expanded_subset(subset: subsets.Range, slot: Any) -> subsets.Range:
    """Subset with one slot dimension prepended."""
    expr = str(slot)
    return subsets.Range([(expr, expr, 1), *subset.ndrange()])


def nested_loop_carried_buffers(loop: LoopRegion, names: AbstractSet[str]) -> set[str]:
    """Buffers in ``names`` that a loop nested in ``loop`` writes, and so carries across its own iterations.

    Only a nested loop with the same bounds in every iteration of ``loop`` counts: it lifts as a WCR reduction into
    the unexpanded buffer. A nested loop whose bounds vary with the iteration (a CSR row ``row_ptr[i]:row_ptr[i + 1]``)
    is one segment per iteration, and one slot per iteration is that segment's accumulator."""
    varying = {loop.loop_variable, *(name for e in loop.all_interstate_edges() for name in e.data.assignments)}
    carried: set[str] = set()
    for nested in loop.all_control_flow_regions(recursive=True):
        if nested is loop or not isinstance(nested, LoopRegion):
            continue
        # A while loop has no init statement: its condition alone bounds it
        init = nested.init_statement.get_free_symbols() if nested.init_statement is not None else set()
        bounds = init | nested.loop_condition.get_free_symbols()
        if bounds & varying:
            continue
        for state in nested.states():
            for node in state.data_nodes():
                if isinstance(node, nodes.AccessNode) and node.data in names:
                    if any(e.data is not None and not e.data.is_empty() for e in state.in_edges(node)):
                        carried.add(node.data)
    return carried


def expansion_candidates(
    loop: LoopRegion, statements: list[Statement], session: "ProbeSession"
) -> tuple[list[str], Any] | None:
    """Privatizable transients coupling blocks and the per-iteration slot; ``session`` probes whether ``loop`` lifts."""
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
    if not transients or session.verdict(loop).accepted:
        return None
    # avoid an import cycle
    from dace.transformation.passes.parallelization.parallelize_loops import rescuing_reductions

    # A loop that is a map once its updates are reductions keeps its statements together: the lift reduces them.
    if rescuing_reductions(loop, session):
        return None
    # A buffer a nested loop writes carries that loop's iterations. Giving it one slot per OUTER iteration hides the
    # carry from the nested loop's own lifting: its writes become growing prefixes, which no parallel proof accepts.
    carried = nested_loop_carried_buffers(loop, transients)
    # Only an accumulator that survives the nested-loop carry justifies expanding the buffers coupling the blocks;
    # without one, expanding only splits off a statement (a loop-invariant copy).
    if not transients - carried:
        return None
    return iteration_private_buffers(sdfg, loop, shared - carried)


def output_merged_components(
    statements: list[Statement],
    deps: list[Dependence],
    buffers: list[str],
    axes: tuple[str, ...],
    params_of: list[set[str]],
    bound: set[str],
    smt: tuple[object, object, object, set[str], str] | None,
) -> list[list[int]]:
    """Components with overlapping buffer writers merged."""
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


def expansion_groups(
    loop: LoopRegion,
    statements: list[Statement],
    setup: tuple[list[set[str]], set[str], tuple[object, object, object, set[str], str] | None],
    session: "ProbeSession",
) -> tuple[list[list[int]], list[str]] | None:
    """Components after per-iteration expansion and buffers to expand, or None. ``setup`` is the scope params,
    bound names and SMT oracle :func:`region_setup` gave with ``statements``."""
    if not loop.loop_variable:
        return None
    found = expansion_candidates(loop, statements, session)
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
    params_of, bound, smt = setup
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
