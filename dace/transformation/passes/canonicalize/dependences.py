# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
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
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import sympy as sp

from dace import SDFG, Memlet, subsets, symbolic
from dace import graphlib as nx
from dace.optionals import required
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    SDFGState,
)
from dace.symbolic import as_basic
from dace.transformation.interstate.loop_to_map import smt_proves_disjoint_boxes
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.buffer_expansion import iteration_private_buffers
from dace.transformation.passes.canonicalize.value_forwarding import wcr_writer
from dace.transformation.passes.loop_fission import linear_blocks

if TYPE_CHECKING:
    from dace.transformation.passes.parallelization.parallelize_loops import ProbeSession


@functools.lru_cache(maxsize=1 << 14, typed=True)
def expression_shape(expr: sp.Basic) -> tuple[tuple[object, ...], tuple[sp.Symbol, ...]] | None:
    """``expr`` in preorder without the names of its symbols, and those symbols in that order. None when a symbol is
    not known by its name (a ``Dummy``, an undefined value)."""
    tokens: list[object] = []
    symbols: list[sp.Symbol] = []
    pending: list[object] = [expr]
    while pending:
        node = pending.pop()
        if isinstance(node, sp.Symbol):
            if type(node) not in (sp.Symbol, symbolic.symbol):
                return None
            symbols.append(node)
            tokens.append((type(node), frozenset(node.assumptions0.items())))
        elif isinstance(node, sp.Basic) and node.args:
            tokens.append((node.func, len(node.args)))
            pending.extend(reversed(node.args))
        else:
            tokens.append((type(node), node))
    return tuple(tokens), tuple(symbols)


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
    """Bound re-parsed through DaCe parser for consistent division, an approximated one by its exact form."""
    return symbolic.pystr_to_symbolic(str(as_basic(bound)))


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


@dataclass(frozen=True, eq=False)
class Access:
    """One accessed subset, equal to every other with the same text: the pair analysis reads bounds as text
    (:func:`parsed_bound`), so an answer about two accesses holds wherever the same texts meet again."""

    subset: subsets.Range
    text: tuple[object, ...]
    names: frozenset[str]
    text_hash: int

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Access) and self.text == other.text

    def __hash__(self) -> int:
        return self.text_hash


@functools.lru_cache(maxsize=32768, typed=True)
def bound_text(bound: object) -> str:
    """A bound printed once: every sweep of an enclosing loop reads the same bounds again."""
    return str(bound)


def access_of(subset: subsets.Range) -> Access:
    """``subset`` with its text key and the names its bounds use."""
    text = (
        tuple((bound_text(rb), bound_text(re), bound_text(rs), bool(rb == re)) for rb, re, rs in subset.ndrange()),
        tuple(bound_text(tile) for tile in subset.tile_sizes),
    )
    return Access(subset, text, frozenset(subset.free_symbols), hash(text))


def deduped(accesses: list[tuple[str, subsets.Range]]) -> tuple[tuple[str, subsets.Range], ...]:
    """Accesses without exact duplicates, in first-seen order."""
    kept: dict[tuple[str, Access], tuple[str, subsets.Range]] = {}
    for name, subset in accesses:
        kept.setdefault((name, access_of(subset)), (name, subset))
    return tuple(kept.values())


def bound_iterators(body: SDFGState | ControlFlowBlock) -> set[str]:
    """Map params and loop variables bound inside a body."""
    names: set[str] = set()
    if isinstance(body, LoopRegion) and body.loop_variable:
        names.add(body.loop_variable)
    if isinstance(body, SDFGState):
        states = [body]
    elif isinstance(body, AbstractControlFlowRegion):
        states = list(body.states())
    else:
        states = []
    for state in states:
        for node in state.nodes():
            if isinstance(node, nodes.MapEntry):
                names.update(node.map.params)
    if isinstance(body, AbstractControlFlowRegion):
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


def copied_side(subset: subsets.Subset | None, node: nodes.AccessNode, state: SDFGState) -> subsets.Subset:
    """What a copy touches of ``node``: ``subset``, or all of it where the memlet names the other side alone
    (``v = t.ravel()`` as ``t -(v[0:n * m])-> v``)."""
    return subsets.Range.from_array(state.sdfg.arrays[node.data]) if subset is None else subset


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
                subset = copied_side(edge.data.get_dst_subset(edge, state), node, state)
                if isinstance(subset, subsets.Range):
                    writes.append((node.data, subset))
                    if wcr_writer(edge):
                        reads.append((node.data, subset))
            for edge in state.out_edges(node):
                if edge.data is None or edge.data.is_empty():
                    continue
                if memlet_side_access(edge, state, read_side=True) is not None:
                    continue
                subset = copied_side(edge.data.get_src_subset(edge, state), node, state)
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


@dataclass(frozen=True)
class BoxQuestion:
    """Whether two accesses are apart in different iterations, asked without facts. The solver reads of a name only
    where else it occurs, so ``key`` holds the bounds without the names and the place of each: questions of loops that
    differ in the names of their iterators are equal, and the first one's answer holds for all."""

    key: tuple[object, ...]
    asked: tuple[object, ...] = field(compare=False)


def box_question(
    first: subsets.Range, second: subsets.Range, itersym: str, start: object, end: object, step: object
) -> BoxQuestion | None:
    """The question for :func:`boxes_apart`, None when a bound has a symbol that is not known by its name."""
    bounds = [parsed_bound(bound) for dims in (first, second) for lo, hi, _ in dims.ndrange() for bound in (lo, hi)]
    shapes = [expression_shape(bound) for bound in (*bounds, *map(parsed_bound, (start, end, step)))]
    if None in shapes:
        return None
    places = {itersym: 0}
    occurring = [places.setdefault(symbol.name, len(places)) for shape in shapes for symbol in required(shape)[1]]
    key = (first.dims(), tuple(required(shape)[0] for shape in shapes), tuple(occurring))
    return BoxQuestion(key, (first, second, itersym, start, end, step))


@functools.lru_cache(maxsize=8192)
def boxes_apart(question: BoxQuestion) -> bool:
    """:func:`smt_proves_disjoint_boxes` without varying names, solved once for all equal questions."""
    return smt_proves_disjoint_boxes(*question.asked, varying=set())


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
            first = parsed_bound(wrb)
            second = parsed_bound(rrb)
            if indices_disjoint(first, second, axis_names, params):
                return False
    points = all(wrb == wre and rrb == rre for (wrb, wre, _), (rrb, rre, _) in zip(write_dims, read_dims))
    if points and shift_separates(write_dims, read_dims, axis_names, params):
        return False
    if points:
        return True
    if smt is not None:
        start, end, step, varying, itersym = smt
        names = set().union(*(bound_names(parsed_bound(b)) for lo, hi, _ in write_dims + read_dims for b in (lo, hi)))
        if names & varying:
            return True
        question = box_question(write_sub, read_sub, itersym, start, end, step)
        if question is None:
            return not smt_proves_disjoint_boxes(write_sub, read_sub, itersym, start, end, step, varying)
        return not boxes_apart(question)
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
        write_expr = parsed_bound(wrb)
        read_expr = parsed_bound(rrb)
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
    write_dims = list(write_sub.ndrange())
    read_dims = list(read_sub.ndrange())
    if len(write_dims) != len(read_dims) or not write_dims:
        return None
    if aliases is None:
        return None
    axis_names = set(axes)
    used_dims: set[int] = set()
    # A statement's own iterator takes its values on each side by itself: one value on both only where a dimension
    # is the same function of it alone on both
    pinned: set[str] = set()
    for (wrb, wre, _), (rrb, rre, _) in zip(write_dims, read_dims):
        write_expr = parsed_bound(wrb)
        if wrb != wre or rrb != rre or write_expr != apply_aliases(parsed_bound(rrb), aliases):
            continue
        names = bound_names(write_expr) & (params | axis_names)
        if len(names) != 1 or not names <= params:
            continue
        parts = symbolic.affine_coefficients(write_expr, next(iter(names)))
        if parts is not None and parts[0] != 0:
            pinned |= names
    unpinned = params - pinned - axis_names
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
            if not (bound_names(write_expr) | bound_names(read_expr)) & unpinned:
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
            # A range that nothing moves only narrows where the accesses meet: the forced distance stands
            names = set().union(*(bound_names(parsed_bound(bound)) for bound in (wrb, wre, rrb, rre)))
            if not names & (axis_names | params):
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


@dataclass(frozen=True)
class IterationBox:
    """The text of the loop domain the SMT oracle is asked over."""

    start: str
    end: str
    step: str
    itersym: str


def iteration_box(smt: tuple[object, object, object, set[str], str] | None) -> IterationBox | None:
    """The key of ``smt``'s domain, ``None`` without an oracle."""
    return None if smt is None else IterationBox(str(smt[0]), str(smt[1]), str(smt[2]), smt[4])


@functools.lru_cache(maxsize=65536, typed=True)
def overlap_of(
    write: Access, read: Access, axis_names: frozenset[str], params: frozenset[str], box: IterationBox | None
) -> bool:
    """:func:`subsets_may_overlap` by content; ``params`` are the varying names the two accesses use."""
    smt = None if box is None else (box.start, box.end, box.step, set(params) - axis_names, box.itersym)
    return subsets_may_overlap(write.subset, read.subset, set(axis_names), set(params), smt)


@functools.lru_cache(maxsize=65536, typed=True)
def distance_of(
    write: Access,
    read: Access,
    axes: tuple[str, ...],
    write_params: frozenset[str],
    read_params: frozenset[str],
    params: frozenset[str],
) -> tuple[sp.Basic, ...] | None:
    """:func:`pair_distance` by content; the parameter sets hold only names the two accesses use."""
    aliases = pair_aliases(tuple(sorted(write_params)), tuple(sorted(read_params)), write.subset, read.subset)
    return pair_distance(write.subset, read.subset, axes, aliases, set(params))


def loop_direction(loop: LoopRegion) -> int | None:
    """Sign of the loop's step, ``None`` when unknown. A loop-invariant step of unknown sign has the one its condition
    ends on: the loop would not terminate with the other."""
    stride = loop_analysis.get_loop_stride(loop)
    if stride is None:
        return None
    stride = symbolic.simplify(stride)
    if stride.is_positive or stride.is_negative:
        return 1 if stride.is_positive else -1
    names = bound_names(stride)
    if loop.loop_variable in names or names & assigned_symbols(loop):
        return None
    condition = loop_analysis.header_expression(loop.loop_condition.as_string, loop)
    itersym = symbolic.pystr_to_symbolic(loop.loop_variable)
    bound = sp.Wild("bound")
    for direction, forms in ((1, (itersym < bound, itersym <= bound)), (-1, (itersym > bound, itersym >= bound))):
        if condition is not None and any(condition.match(form) for form in forms):
            return direction
    return None


def swept(subset: subsets.Range, block: object) -> subsets.Range | None:
    """``subset`` over every iteration of the loops of ``block`` its bounds name, or ``None`` where one has no
    unit-stride range or moves a bound non-affinely."""
    if not isinstance(block, LoopRegion):
        return None
    dims = [(parsed_bound(lo), parsed_bound(hi)) for lo, hi, _ in subset.ndrange()]
    loops = [r for r in block.all_control_flow_regions() if isinstance(r, LoopRegion)]
    # Two loops of one name have two ranges, and the subset does not say which one it is under
    if len({r.loop_variable for r in loops}) != len(loops):
        return None
    # Inner loops first: their ranges may name the iterators of the loops around them
    for loop in reversed(loops):
        name = loop.loop_variable
        if not any(name in bound_names(bound) for dim in dims for bound in dim):
            continue
        domain = loop_domain(loop)
        if domain is None or domain[2] != 1:
            return None
        first, last = parsed_bound(domain[0]), parsed_bound(domain[1])
        widened = []
        for dim in dims:
            ends = []
            for bound, ascending in zip(dim, ((first, last), (last, first))):
                parts = symbolic.affine_coefficients(bound, name)
                if parts is None or not (parts[0].is_nonnegative or parts[0].is_negative):
                    return None  # the end a bound of unknown direction takes is unknown too
                slope, offset = parts
                ends.append(symbolic.simplify(slope * ascending[0 if slope.is_nonnegative else 1] + offset))
            widened.append(tuple(ends))
        dims = widened
    return subsets.Range([(lo, hi, 1) for lo, hi in dims])


def writes_every_iteration(block: ControlFlowBlock, name: str) -> bool:
    """Whether every run of ``block`` writes all it may write of ``name``: no branch, empty loop or scope decides."""
    if isinstance(block, SDFGState):
        return all(
            isinstance(edge.src, (nodes.Tasklet, nodes.AccessNode))
            and block.entry_node(edge.src) is None
            and not edge.data.dynamic
            for node in block.data_nodes()
            if node.data == name
            for edge in block.in_edges(node)
            if not edge.data.is_empty()
        )
    return (
        isinstance(block, LoopRegion)
        and loop_analysis.loop_provably_at_least_one_iteration(block)
        and not loop_analysis.loop_jumps(block)
        and all(writes_every_iteration(child, name) for child in block.nodes())
    )


def statement_dependences(
    statements: list[Statement],
    axes: tuple[str, ...],
    params_of: list[set[str]],
    bound: set[str],
    smt: tuple[object, object, object, set[str], str] | None,
    direction: int | None = 1,
) -> list[Dependence]:
    """Flow, anti and output dependences among statements. Distances count iterations: ``direction`` is the sign of
    the axis' step (:func:`loop_direction`), ``None`` leaving only a zero distance known."""
    axis_names = frozenset(axes)
    box = iteration_box(smt)
    reads_of: list[dict[str, list[Access]]] = []
    writes_of: list[dict[str, list[Access]]] = []
    for statement in statements:
        reads: dict[str, list[Access]] = {}
        writes: dict[str, list[Access]] = {}
        for name, subset in statement.reads:
            reads.setdefault(name, []).append(access_of(subset))
        for name, subset in statement.writes:
            writes.setdefault(name, []).append(access_of(subset))
        reads_of.append(reads)
        writes_of.append(writes)

    def overlapping(write: Access, read: Access) -> bool:
        return overlap_of(write, read, axis_names, frozenset(bound & (write.names | read.names)), box)

    def within_iteration(write: Access, read: Access) -> bool:
        """Whether two statements may meet in one iteration although ``box`` keeps them apart across iterations."""
        varying = frozenset(bound & (write.names | read.names))
        return (
            box is not None
            and overlap_of(write, read, axis_names, varying, None)
            and subsets.intersects(write.subset, read.subset, symbolic.Facts.none()) is not symbolic.Truth.FALSE
        )

    def apart_across_iterations(first: Access, second: Access, src: int, dst: int) -> bool:
        """Whether all the elements two statements' loops write meet within one iteration alone."""
        if box is None:
            return False
        one, two = swept(first.subset, statements[src].node), swept(second.subset, statements[dst].node)
        if one is None or two is None:
            return False
        one_box, two_box = access_of(one), access_of(two)
        return not overlapping(one_box, two_box)

    def distance_between(write: Access, read: Access, src: int, dst: int) -> tuple[sp.Basic, ...] | None:
        used = write.names | read.names
        write_params, read_params = params_of[src] & used, params_of[dst] & used
        distance = distance_of(
            write,
            read,
            axes,
            frozenset(write_params),
            frozenset(read_params),
            frozenset(write_params | read_params | (bound & used)),
        )
        if distance is None or direction == 1 or all(part == 0 for part in distance):
            return distance
        return None if direction is None else tuple(-part for part in distance)

    readers: dict[str, list[int]] = {}
    writers: dict[str, list[int]] = {}
    for users, accesses_of in ((readers, reads_of), (writers, writes_of)):
        for index, accesses in enumerate(accesses_of):
            for name in accesses:
                users.setdefault(name, []).append(index)

    found: list[Dependence] = []
    for src in range(len(statements)):
        # Only a statement that shares a container with ``src``, written by one of the two, can depend on it
        related = {src}
        for name in writes_of[src]:
            related.update(readers.get(name, ()), writers[name])
        for name in reads_of[src]:
            related.update(writers.get(name, ()))
        for dst in sorted(index for index in related if index >= src):
            if src == dst:
                for name in sorted(set(reads_of[src]) & set(writes_of[src])):
                    distances = [
                        distance_between(write, read, src, src)
                        for write in writes_of[src][name]
                        for read in reads_of[src][name]
                        if overlapping(write, read)
                    ]
                    if distances:
                        found.append(Dependence(src, dst, DepKind.FLOW, common_distance(distances)))
                for name in sorted(set(writes_of[src])):
                    subsets_here = writes_of[src][name]
                    if len(subsets_here) > 1 and not reads_of[src].get(name):
                        found.append(Dependence(src, dst, DepKind.OUTPUT, None))
                continue
            kinds: list[tuple[DepKind, dict[str, list[Access]], dict[str, list[Access]]]] = [
                (DepKind.FLOW, writes_of[src], reads_of[dst]),
                (DepKind.ANTI, reads_of[src], writes_of[dst]),
                (DepKind.OUTPUT, writes_of[src], writes_of[dst]),
            ]
            for kind, first, second in kinds:
                distances: list[tuple[sp.Basic, ...] | None] = []
                varies = False
                for name in sorted(set(first) & set(second)):
                    for write in first[name]:
                        for read in second[name]:
                            if overlapping(write, read):
                                if kind == DepKind.OUTPUT and apart_across_iterations(write, read, src, dst):
                                    distances.append((sp.Integer(0),) * len(axes))
                                    continue
                                if kind == DepKind.OUTPUT and not varies:
                                    # A first write that moves is harmless only where nothing reads between the two,
                                    # a later one only where it happens in every iteration
                                    moving = read.names | (write.names if name in readers else set())
                                    varies = bool(bound & moving) or not writes_every_iteration(
                                        statements[dst].node, name
                                    )
                                distances.append(distance_between(write, read, src, dst))
                            elif within_iteration(write, read):
                                distances.append((sp.Integer(0),) * len(axes))
                if not distances:
                    continue
                distance = common_distance(distances)
                # A later statement writing the same elements in every iteration has the last value of each
                if distance is None and kind == DepKind.OUTPUT and not varies:
                    distance = (sp.Integer(0),) * len(axes)
                if distance is not None and kind == DepKind.ANTI:
                    distance = tuple(symbolic.simplify(-part) for part in distance)
                found.append(Dependence(src, dst, kind, distance))
                # Two writes in an unknown order: neither loop may run first
                if kind == DepKind.OUTPUT and not (splits_cleanly(kind, distance) or meets_earlier(distance)):
                    found.append(Dependence(dst, src, kind, None))
    return found


def splits_cleanly(kind: DepKind, distance: tuple[sp.Basic, ...] | None) -> bool:
    """Whether a dependence orders its statements across loops; unknown never splits."""
    if distance is None:
        return False
    if kind == DepKind.ANTI:
        return all(symbolic.simplify(part).is_nonpositive is True for part in distance)
    return all(symbolic.simplify(part).is_nonnegative is True for part in distance)


def meets_earlier(distance: tuple[sp.Basic, ...] | None) -> bool:
    """Whether the destination meets the element in an earlier iteration than the source."""
    return (
        distance is not None
        and all(symbolic.simplify(part).is_nonpositive is True for part in distance)
        and any(symbolic.simplify(part).is_negative is True for part in distance)
    )


def components(stmts: list[Statement], deps: list[Dependence]) -> list[list[int]]:
    """Statement groups one distributed loop each runs, in dependence order."""
    graph = nx.DiGraph()
    graph.add_nodes_from(range(len(stmts)))
    for dep in deps:
        if dep.src == dep.dst:
            continue
        if dep.kind != DepKind.ANTI and meets_earlier(dep.distance):
            # The destination meets the element in an earlier iteration (a read-ahead, or a write the source
            # overwrites later): its loop runs first, as the fused loop does.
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
    if not transients:
        return None
    # A buffer a nested loop writes carries that loop's iterations. Giving it one slot per OUTER iteration hides the
    # carry from the nested loop's own lifting: its writes become growing prefixes, which no parallel proof accepts.
    carried = nested_loop_carried_buffers(loop, transients)
    # Only an accumulator that survives the nested-loop carry justifies expanding the buffers coupling the blocks;
    # without one, expanding only splits off a statement (a loop-invariant copy). Decided before the loop probe.
    if not transients - carried:
        return None
    verdict = session.verdict(loop)
    if verdict.accepted:
        return None
    # avoid an import cycle
    from dace.transformation.passes.parallelization.parallelize_loops import rescuing_reductions

    # A loop that is a map once its updates are reductions keeps its statements together: the lift reduces them.
    if rescuing_reductions(loop, session, verdict.refusal):
        return None
    return iteration_private_buffers(sdfg, loop, shared - carried)


def output_merged_components(
    statements: list[Statement],
    deps: list[Dependence],
    buffers: list[str],
    axes: tuple[str, ...],
    bound: set[str],
    smt: tuple[object, object, object, set[str], str] | None,
) -> list[list[int]]:
    """Components with overlapping buffer writers merged."""
    axis_names = frozenset(axes)
    box = iteration_box(smt)
    extra: list[Dependence] = []
    for name in buffers:
        writers = [
            (index, access_of(subset))
            for index, statement in enumerate(statements)
            for written, subset in statement.writes
            if written == name
        ]
        for first in range(len(writers)):
            for second in range(first + 1, len(writers)):
                src, write_src = writers[first]
                dst, write_dst = writers[second]
                if src == dst:
                    continue
                varying = frozenset(bound & (write_src.names | write_dst.names))
                if overlap_of(write_src, write_dst, axis_names, varying, box):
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
    simulated_deps = statement_dependences(simulated, axes, params_of, bound, smt, loop_direction(loop))
    groups = output_merged_components(simulated, simulated_deps, buffers, axes, bound, smt)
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
