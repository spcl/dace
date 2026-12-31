# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The shared contraction analysis: what a loop or map nest computing a contraction needs.

A loop or map nest computing ``C[out] (+)= prod(A_k[idx_k])`` over a set of summed indices becomes ONE ``Einsum``
node (beta 0 or 1 from the zero-prior analysis). Everything else is a property of that einsum that library expansion
reads to pick the implementation.
"""

import ast
import string
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple, Union

import sympy
from ordered_set import OrderedSet

from dace import SDFG, data, dtypes, subsets, symbolic
from dace.frontend.operations import detect_reduction_type
from dace.frontend.python import astutils
from dace.libraries.blas import nodes as blas
from dace.libraries.linalg.nodes.tensordot import TensorDot
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import LoopRegion, SDFGState
from dace.sdfg.utils import data_out_edges, value_edges
from dace.symbolic import as_basic, as_expr, pystr_to_symbolic
from dace.transformation.dataflow.wcr_conversion import sole_access
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.analysis.loop_analysis import enclosing_loops
from dace.transformation.passes.canonicalize.annotate_loop_kinds import CONTRACTION_TYPES
from dace.transformation.passes.canonicalize.loop_iteration_value import (
    is_single_element,
    perfect_nest,
    single_body_block,
)
from dace.transformation.passes.canonicalize.zero_prior import ZeroLoop, ZeroStore, fold_zero_beta

if TYPE_CHECKING:
    from dace.libraries.blas.nodes.einsum import Einsum


@dataclass(frozen=True, slots=True)
class Axis:
    """One nest variable running ``begin .. end`` (inclusive), step 1."""

    param: str
    begin: Any
    end: Any
    parallel: bool


@dataclass(frozen=True, slots=True)
class Point:
    """A dimension indexed by one nest-invariant expression."""

    index: Any


@dataclass(slots=True)
class Operand:
    """An access of ``array``: per dimension the nest variable indexing it, a ``Point``, or ``None`` (full range).

    ``dims`` is positional: entry ``i`` describes array dimension ``i``.
    """

    array: str
    dims: list[str | Point | None]
    root: nodes.AccessNode


@dataclass(slots=True)
class Contraction:
    """What the lifted ``Einsum`` needs."""

    einsum_str: str
    alpha: Any
    beta: Any
    operands: list[Operand]
    output: Operand
    axes: dict[str, Axis]
    #: The zeros stored before the nest that the overwriting einsum makes dead.
    dead_zeros: ZeroStore | ZeroLoop | None = None


def same(a: Any, b: Any) -> bool:
    return not symbolic.inequal_symbols(symbolic.pystr_to_symbolic(a), symbolic.pystr_to_symbolic(b))


def is_copy_tasklet(node: nodes.Node) -> bool:
    """Whether ``node`` is a single-input pure-copy tasklet ``__out = __inp``."""
    if not isinstance(node, nodes.Tasklet):
        return False
    code = node.code.as_string.strip()
    if code.count("=") != 1:
        return False
    lhs, rhs = (s.strip() for s in code.split("=", 1))
    return (
        len(node.in_connectors) == 1
        and len(node.out_connectors) == 1
        and rhs in node.in_connectors
        and lhs in node.out_connectors
    )


def node_side_subset(state: SDFGState, edge: MultiConnectorEdge[Memlet], node: nodes.Node) -> subsets.Subset | None:
    """The subset of ``edge`` on ``node``'s side, where ``node`` is an endpoint of ``edge``."""
    mem = edge.data
    return mem.get_src_subset(edge, state) if node is edge.src else mem.get_dst_subset(edge, state)


def single_source_and_sink(
    state: SDFGState, access: list[nodes.AccessNode]
) -> tuple[nodes.AccessNode, nodes.AccessNode] | None:
    """The unique ``(source, sink)`` pair among ``access`` (in-degree 0 / out-degree 0), else ``None``."""
    sources = [n for n in access if state.in_degree(n) == 0 and state.out_degree(n) >= 1]
    sinks = [n for n in access if state.out_degree(n) == 0 and state.in_degree(n) >= 1]
    if len(sources) != 1 or len(sinks) != 1:
        return None
    return sources[0], sinks[0]


def match_copy_chain(
    state: SDFGState,
) -> tuple[nodes.AccessNode, nodes.AccessNode, subsets.Subset | None, subsets.Subset | None] | None:
    """Match ``state`` as one pure copy chain: a single source and a single sink AccessNode joined only by transient
    scratch AccessNodes and ``__out = __inp`` copy tasklets."""
    sdfg = state.sdfg
    access = [n for n in state.nodes() if isinstance(n, nodes.AccessNode)]
    others = [n for n in state.nodes() if not isinstance(n, nodes.AccessNode)]
    # Every non-access node must be a pure copy tasklet (rejects arithmetic bodies).
    if any(not is_copy_tasklet(n) for n in others):
        return None
    # A WCR edge accumulates into the sink: ``B[i, j] += A[j, i]`` is no copy.
    if any(e.data.wcr is not None for e in state.edges()):
        return None
    ends = single_source_and_sink(state, access)
    if ends is None:
        return None
    src, sink = ends
    for n in access:
        if n is src or n is sink:
            continue
        desc = sdfg.arrays.get(n.data)
        if desc is None or not desc.transient or not sole_access(sdfg, n):
            return None
    src_oes = value_edges(state.out_edges(src))
    sink_ies = value_edges(state.in_edges(sink))
    if len(src_oes) != 1 or len(sink_ies) != 1:
        return None
    return src, sink, node_side_subset(state, src_oes[0], src), node_side_subset(state, sink_ies[0], sink)


@dataclass(slots=True)
class BodyMatcher:
    """Reads one nest body."""

    sdfg: SDFG
    state: SDFGState
    axes: dict[str, Axis]
    state_counts: dict[str, int]
    claimed: OrderedSet[nodes.Node]
    wcr_sum: bool = False
    #: The loop form of an accumulation map: the perfect nest after the body state, its loops and its one state.
    epilogue: tuple[list[LoopRegion], SDFGState] | None = None

    def outside_node(self, edge: MultiConnectorEdge[Memlet], incoming: bool) -> nodes.AccessNode | None:
        path = self.state.memlet_path(edge)
        end = path[0].src if incoming else path[-1].dst
        return end if isinstance(end, nodes.AccessNode) else None

    def is_local(self, node: nodes.Node) -> bool:
        """A view or body-private transient, which the lift deletes."""
        if not isinstance(node, nodes.AccessNode):
            return False
        desc = self.sdfg.arrays[node.data]
        return (
            (isinstance(desc, data.View) or desc.transient)
            and self.state_counts.get(node.data, 0) == 1 + self.epilogue_count(node.data)
            and sum(1 for n in self.state.data_nodes() if n.data == node.data) == 1
        )

    def epilogue_count(self, name: str) -> int:
        """How many access nodes of ``name`` the epilogue nest's state holds."""
        return 0 if self.epilogue is None else sum(1 for n in self.epilogue[1].data_nodes() if n.data == name)

    def local_extents(self, operand: Operand) -> list[Any]:
        shape = self.sdfg.arrays[operand.array].shape
        return [s for s, d in zip(shape, operand.dims) if d is None]

    def resolve(self, edge: MultiConnectorEdge[Memlet], incoming: bool) -> Operand | None:
        """The global access behind a libnode or accumulation-map connector, through at most one view or copy."""
        if edge.data.is_empty() or edge.data.wcr is not None:
            return None
        far = edge.src if incoming else edge.dst
        hop_shape = None
        if self.is_local(far):
            desc = self.sdfg.arrays[far.data]
            if not isinstance(edge.data.subset, subsets.Range) or edge.data.data != far.data:
                return None
            if any(
                not symbolic.equal_valued(0, b) or not same(e, s - 1)
                for (b, e, step), s in zip(edge.data.subset, desc.shape)
            ):
                return None
            hops = self.state.in_edges(far) if incoming else self.state.out_edges(far)
            if len(hops) != 1 or (self.state.out_degree(far) if incoming else self.state.in_degree(far)) != 1:
                return None
            self.claimed.add(far)
            hop_shape = [s for s in desc.shape if not symbolic.equal_valued(1, s)]
            edge = hops[0]
            if edge.data.is_empty() or edge.data.wcr is not None:
                return None
        root = self.outside_node(edge, incoming)
        if root is None or self.is_local(root):
            return None
        memlet = edge.data
        subset = memlet.subset if memlet.data == root.data else memlet.other_subset
        if memlet.data != root.data and hop_shape is None:
            return None
        dims = spec_operand_dims(self.sdfg, root.data, subset, self.axes) if subset is not None else None
        if dims is None:
            return None
        operand = Operand(root.data, dims, root)
        if hop_shape is not None:
            extents = self.local_extents(operand)
            if len(extents) != len(hop_shape) or not all(same(a, b) for a, b in zip(extents, hop_shape)):
                return None
        self.claimed.add(root)
        return operand

    def accumulation(self, edge: MultiConnectorEdge[Memlet]) -> Operand | None:
        """``X[idx] = X[idx] + T[...]`` or ``X[idx] (+)= T[...]`` over the whole of the local ``T`` ``edge`` writes."""
        temp = edge.dst
        if not self.is_local(temp) or isinstance(self.sdfg.arrays[temp.data], data.View):
            return None
        outs = self.state.out_edges(temp)
        if not outs and self.epilogue is not None and self.state.in_degree(temp) == 1:
            return self.loop_accumulation(temp)
        if len(outs) != 1 or self.state.in_degree(temp) != 1:
            return None
        if isinstance(outs[0].dst, nodes.Tasklet):
            return self.element_accumulation(temp, outs[0].dst)
        if not isinstance(outs[0].dst, nodes.MapEntry):
            return None
        return self.map_accumulation(temp, outs[0].dst)

    def map_accumulation(self, temp: nodes.AccessNode, entry: nodes.MapEntry) -> Operand | None:
        """``X[idx] = X[idx] + T[...]`` or ``X[idx] (+)= T[...]`` by a map over the whole of the local ``T``."""
        exit_node = self.state.exit_node(entry)
        temp_shape = self.sdfg.arrays[temp.data].shape
        summed = self.summing_tasklet(temp, entry, exit_node, temp_shape)
        if summed is None:
            return None
        tasklet, write, other_reads = summed
        params = entry.map.params
        if [str(b) for b, end, step in write.subset if str(b) in params] != params or any(
            str(b) != str(e) or (str(b) not in params and {str(f) for f in b.free_symbols} & set(params))
            for b, e, step in write.subset
        ):
            return None
        exit_edges = data_out_edges(self.state, exit_node)
        if len(exit_edges) != 1:
            return None
        root = self.outside_node(exit_edges[0], incoming=False)
        if root is None or root.data != write.data or self.is_local(root):
            return None
        shape = self.sdfg.arrays[root.data].shape
        region = subsets.Range(
            [(0, n - 1, 1) if str(b) in params else (b, b, 1) for (b, end, step), n in zip(write.subset, shape)]
        )
        dims = spec_operand_dims(self.sdfg, root.data, region, self.axes)
        if dims is None:
            return None
        extents = [n for n, d in zip(shape, dims) if d is None]
        if len(extents) != len(temp_shape) or not all(same(a, b) for a, b in zip(extents, temp_shape)):
            return None
        for read in other_reads:
            source = self.outside_node(read, incoming=True)
            if source is None or source.data != root.data:
                return None
            self.claimed.add(source)
        for n in (temp, entry, exit_node, tasklet, root):
            self.claimed.add(n)
        return Operand(root.data, dims, root)

    def loop_accumulation(self, temp: nodes.AccessNode) -> Operand | None:
        """``X[idx] = X[idx] + T[...]`` by the epilogue loop nest over the whole of the local ``T``: the loop form of
        :meth:`map_accumulation`."""
        assert self.epilogue is not None
        loops, inner = self.epilogue
        temp_shape = self.sdfg.arrays[temp.data].shape
        params = [loop.loop_variable for loop in loops]
        if len(params) != len(temp_shape):
            return None
        for loop, extent in zip(loops, temp_shape):
            init, end = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop)
            stride = loop_analysis.get_loop_stride(loop)
            if init is None or end is None or stride is None:
                return None
            if not symbolic.equal_valued(0, init) or not symbolic.equal_valued(1, stride) or not same(end, extent - 1):
                return None
        tasklets = [n for n in inner.nodes() if isinstance(n, nodes.Tasklet)]
        if len(tasklets) != 1 or len(inner.nodes()) != len(tasklets) + len(list(inner.data_nodes())):
            return None
        tasklet = tasklets[0]
        writes = inner.out_edges(tasklet)
        temp_reads = [e for e in inner.in_edges(tasklet) if e.data.data == temp.data]
        other_reads = [e for e in inner.in_edges(tasklet) if e.data.data != temp.data]
        if len(writes) != 1 or len(temp_reads) != 1 or [str(b) for b, _, _ in temp_reads[0].data.subset] != params:
            return None
        write = writes[0]
        if write.data.wcr is not None or not self.accumulation_is_sum(tasklet, write.data, other_reads):
            return None
        # The epilogue body must carry only this accumulation: any other data edge or access node would be dropped with
        # it. Empty memlets are ordering-only edges, not data content.
        content = [e for e in inner.edges() if e.data is not None and not e.data.is_empty()]
        ends = {
            tasklet,
            temp_reads[0].dst,
            other_reads[0].dst,
            write.dst,
            temp_reads[0].src,
            other_reads[0].src,
            write.src,
        }
        touched = {node for e in content for node in (e.src, e.dst)}
        if (
            len(content) != 3
            or any(e not in (temp_reads[0], other_reads[0], write) for e in content)
            or touched != ends
        ):
            return None
        if other_reads[0].data.data != write.data.data or other_reads[0].data.subset != write.data.subset:
            return None
        if write.data.data == temp.data:
            return None
        if [str(b) for b, _, _ in write.data.subset if str(b) in params] != params or any(
            str(b) != str(e) or (str(b) not in params and {str(f) for f in b.free_symbols} & set(params))
            for b, e, _ in write.data.subset
        ):
            return None
        root = write.dst
        if not isinstance(root, nodes.AccessNode) or root.data != write.data.data:
            return None
        shape = self.sdfg.arrays[root.data].shape
        region = subsets.Range(
            [(0, n - 1, 1) if str(b) in params else (b, b, 1) for (b, _, _), n in zip(write.data.subset, shape)]
        )
        dims = spec_operand_dims(self.sdfg, root.data, region, self.axes)
        if dims is None:
            return None
        extents = [n for n, d in zip(shape, dims) if d is None]
        if len(extents) != len(temp_shape) or not all(same(a, b) for a, b in zip(extents, temp_shape)):
            return None
        self.claimed.add(temp)
        return Operand(root.data, dims, root)

    def accumulation_is_sum(
        self, tasklet: nodes.Tasklet, write: Memlet, reads: list[MultiConnectorEdge[Memlet]]
    ) -> bool:
        """Whether ``tasklet`` adds ``reads`` to its write: by a WCR sum (marks ``wcr_sum``) or as a sum tasklet."""
        if write.wcr is not None:
            if reads or not is_copy_tasklet(tasklet) or detect_reduction_type(write.wcr) != dtypes.ReductionType.Sum:
                return False
            self.wcr_sum = True
            return True
        return len(reads) == 1 and is_sum_tasklet(tasklet)

    def summing_tasklet(
        self, temp: nodes.AccessNode, entry: nodes.MapEntry, exit_node: nodes.MapExit, temp_shape: list
    ) -> tuple[nodes.Tasklet, Memlet, list[MultiConnectorEdge[Memlet]]] | None:
        """The map's one tasklet, adding ``T`` at the map's point to one other read or by a WCR sum, with its write
        and its reads of anything but ``T``."""
        scope = self.state.scope_children()[entry]
        tasklets = [n for n in scope if n is not exit_node]
        if len(tasklets) != 1 or not isinstance(tasklets[0], nodes.Tasklet):
            return None
        tasklet = tasklets[0]
        ranges = dict(zip(entry.map.params, entry.map.range))
        if len(ranges) != len(temp_shape) or any(
            not symbolic.equal_valued(0, b) or not symbolic.equal_valued(1, s) or not same(e, n - 1)
            for (b, e, s), n in zip(ranges.values(), temp_shape)
        ):
            return None
        out_edges = self.state.out_edges(tasklet)
        if len(out_edges) != 1:
            return None
        write = out_edges[0].data
        temp_reads = [e for e in self.state.in_edges(tasklet) if e.data.data == temp.data]
        other_reads = [e for e in self.state.in_edges(tasklet) if e.data.data != temp.data]
        if len(temp_reads) != 1 or [str(b) for b, end, step in temp_reads[0].data.subset] != entry.map.params:
            return None
        if not self.accumulation_is_sum(tasklet, write, other_reads) or (
            write.wcr is None and other_reads[0].data.subset != write.subset
        ):
            return None
        if write.data == temp.data:
            return None
        return tasklet, write, other_reads

    def element_accumulation(self, temp: nodes.AccessNode, tasklet: nodes.Tasklet) -> Operand | None:
        """``X[idx] = X[idx] + T`` or ``X[idx] (+)= T`` for a one-element local ``T``, written to ``X`` directly or
        through one one-element local copy."""
        if any(not symbolic.equal_valued(1, n) for n in self.sdfg.arrays[temp.data].shape):
            return None
        writes = self.state.out_edges(tasklet)
        reads = [e for e in self.state.in_edges(tasklet) if e.src is not temp]
        if len(writes) != 1 or self.state.in_degree(tasklet) != len(reads) + 1:
            return None
        write = writes[0]
        if not self.accumulation_is_sum(tasklet, write.data, reads):
            return None
        hop = write.dst
        if write.data.wcr is None and self.is_local(hop):
            hops = self.state.out_edges(hop)
            if (
                self.state.in_degree(hop) != 1
                or len(hops) != 1
                or hops[0].data.wcr is not None
                or any(not symbolic.equal_valued(1, n) for n in self.sdfg.arrays[hop.data].shape)
            ):
                return None
            self.claimed.add(hop)
            write = hops[0]
        root = self.outside_node(write, incoming=False)
        if root is None or self.is_local(root):
            return None
        subset = write.data.subset if write.data.data == root.data else write.data.other_subset
        dims = spec_operand_dims(self.sdfg, root.data, subset, self.axes) if subset is not None else None
        if dims is None or None in dims:
            return None
        for read in reads:
            source = self.outside_node(read, incoming=True)
            if source is None or source.data != root.data or read.data.data != root.data or read.data.subset != subset:
                return None
            self.claimed.add(source)
        for n in (temp, tasklet, root):
            self.claimed.add(n)
        return Operand(root.data, dims, root)


class EinsumSpec(NamedTuple):
    """Everything needed to rebuild an ``Einsum`` node on the original arrays."""

    einsum_str: str
    alpha: object
    beta: object
    inputs: list[tuple[str, str, subsets.Subset, object]]  # (connector, array, subset, dtype)
    output: tuple[str, str, subsets.Subset, object]  # (connector, array, subset, dtype)
    #: ``(connector, op, mask, mask scalars)`` for each operand read through ``op`` (``conj``, ``real``, ``imag`` or
    #: ``mask``, the element where ``mask`` holds, zero elsewhere): a copy prepares it.
    prepared: tuple[tuple[str, str, str, tuple[str, ...]], ...] = ()


class TransposeSpec(NamedTuple):
    """Everything needed to rebuild a ``Transpose`` node on the original arrays."""

    src: str
    dst: str
    dtype: object
    src_subset: subsets.Subset
    dst_subset: subsets.Subset


def sweeps_whole_array(order: list[str], ends: dict[str, object], desc: data.Data) -> bool:
    """Whether ``order`` (one parameter per axis, each running ``0 .. ends[param]``) covers all of ``desc``."""
    return all(
        symbolic.simplify(pystr_to_symbolic(ends[p]) - (extent - 1)) == 0 for p, extent in zip(order, desc.shape)
    )


#: Index letters, in the order the fused-map lift hands them out (kept identical so a
#: directly-matched einsum string is spelled the way the post-map lift spells it).
EINSUM_CHARS = "ijklmnopqrstuvwxyzabcdefgh"


class ScalarAxis(NamedTuple):
    """One iteration dimension of a nest: ``param`` runs ``begin .. begin + end`` inclusive, step 1."""

    param: str
    end: object
    #: The first value (a Fortran loop starts at 1); indices read ``param - begin`` as the axis.
    begin: object = 0


class Nest(NamedTuple):
    """A matched iteration nest: its axes and the innermost scope holding the compute."""

    axes: list[ScalarAxis]
    state: SDFGState
    entry: nodes.MapEntry | None


class Leaf(NamedTuple):
    """An array read at a single point: ``array`` indexed by one expression per axis."""

    array: str
    idx: list[str]
    #: Whether the value read is the complex conjugate of the element.
    conjugate: bool = False
    #: Per dimension, the loop-invariant offset added to its axis (``A[i + nbase, l]``); empty for none.
    offsets: tuple[str, ...] = ()
    #: ``real`` or ``imag`` when the value read is that part of the element, else empty.
    part: str = ""
    #: The predicate on ``__in`` (the element) under which the element counts, zero elsewhere; empty for none.
    mask: str = ""
    #: The scalar containers the ``mask`` reads, by connector ``__in_<name>``.
    mask_scalars: tuple[str, ...] = ()

    def op(self) -> str:
        """What the operand copy applies to the element, empty for none."""
        return "conj" if self.conjugate else (self.part or ("mask" if self.mask else ""))


class Product(NamedTuple):
    """A tasklet-level product: ``scale`` (a number) times every term."""

    scale: object
    terms: list[Union[Leaf, "Product", "SumTerm"]]


class SumTerm(NamedTuple):
    """A tasklet-level sum of two terms."""

    terms: list[Union[Leaf, Product, "SumTerm"]]


#: The casts that keep every value they convert (to the widest real and complex types).
WIDEST_CASTS = ("float64", "complex128")

#: The tasklet codes reading one part of a complex value.
PART_CODES = {"real": "__out = __in.real", "imag": "__out = __in.imag"}


def scalar_loop_axis(loop: LoopRegion) -> ScalarAxis | None:
    """``loop`` as one unit-stride axis, or ``None`` if it is not one."""
    if loop.inverted or not loop.loop_variable:
        return None
    init = loop_analysis.get_init_assignment(loop)
    end = loop_analysis.get_loop_end(loop)
    stride = loop_analysis.get_loop_stride(loop)
    if init is None or end is None or stride is None:
        return None
    if stride != 1 or any(str(free) == loop.loop_variable for free in pystr_to_symbolic(end - init).free_symbols):
        return None
    return ScalarAxis(loop.loop_variable, symbolic.simplify(end - init), init)


def scalar_map_axes(entry: nodes.MapEntry, allow_scoped_points: bool = False) -> list[ScalarAxis] | None:
    """A map's params as axes -- one MapEntry carries SEVERAL, unlike a LoopRegion."""
    if not allow_scoped_points and any(not conn.startswith("IN_") for conn in entry.in_connectors):
        return None  # a dynamic map input can vary across the nest, so no index naming it is invariant
    axes = []
    for param, rng in zip(entry.map.params, entry.map.range):
        if rng[0] != 0 or rng[2] != 1:
            return None
        axes.append(ScalarAxis(param, rng[1]))
    return axes


def descend_maps(
    state: SDFGState, axes: list[ScalarAxis], entry: nodes.MapEntry | None, allow_scoped_points: bool = False
) -> Nest | None:
    """Follow one chain of nested map scopes down from ``entry`` (or from ``state``'s top level when it is ``None``),
    appending each map's params to ``axes``."""
    children = state.scope_children()
    while True:
        if entry is not None:
            more = scalar_map_axes(entry, allow_scoped_points)
            if more is None:
                return None
            axes.extend(more)
        level = [n for n in children[entry] if not isinstance(n, nodes.MapExit)]
        inner = [n for n in level if isinstance(n, nodes.MapEntry)]
        if not inner:
            return Nest(axes, state, entry)
        if len(inner) != 1 or any(isinstance(n, (nodes.Tasklet, nodes.NestedSDFG, nodes.LibraryNode)) for n in level):
            return None
        # A copy at this level is compute too; only the body's own reads and writes go with the nest
        if any(
            isinstance(n, nodes.AccessNode)
            and (entry is not None or any(isinstance(e.dst, nodes.AccessNode) for e in state.out_edges(n)))
            for n in level
        ):
            return None
        entry = inner[0]


def nest_of(root: LoopRegion) -> Nest | None:
    """The iteration nest rooted at a ``LoopRegion``."""
    nest = perfect_nest(root)
    if nest is None:
        return None
    axes = [scalar_loop_axis(loop) for loop in nest[0]]
    return None if None in axes else descend_maps(nest[1], axes, None)


def nest_of_map(state: SDFGState, entry: nodes.MapEntry, allow_scoped_points: bool = False) -> Nest | None:
    """The iteration nest of a map-form contraction rooted at ``entry``."""
    return descend_maps(state, [], entry, allow_scoped_points)


def point_index(memlet: Memlet, expect_data: str | None = None) -> tuple[str, list[str]] | None:
    """``(array, one index expression per axis)`` for a single-element point access, else ``None``."""
    if memlet is None or memlet.is_empty() or memlet.data is None or memlet.dynamic:
        return None
    if expect_data is not None and memlet.data != expect_data:
        return None
    subset = memlet.subset
    if subset is None or subset.num_elements() != 1:
        return None
    idx = []
    for rb, re_, range_step in subset.ndrange():
        if rb != re_:
            return None
        idx.append(str(rb).strip())
    return memlet.data, idx


def tasklet_expr(tasklet: nodes.Tasklet) -> symbolic.SymbolicType | None:
    """The tasklet's single assigned expression as a sympy expression, or ``None``."""
    if tasklet.code.language != dtypes.Language.Python:
        return None
    code = tasklet.code.code
    if not isinstance(code, list) or len(code) != 1:
        return None
    stmt = code[0]
    if not isinstance(stmt, (ast.Assign, ast.AnnAssign)) or stmt.value is None:
        return None
    if len(tasklet.out_connectors) != 1:
        return None
    try:
        expr = pystr_to_symbolic(astutils.unparse(stmt.value))
    except (TypeError, ValueError, AttributeError, sympy.SympifyError):
        return None
    # A comparison / logical tasklet (``__out = __in1 > __in2``) parses to a sympy RELATIONAL or BooleanFunction, which
    # cannot be divided or subtracted -- and is never a contraction anyway.
    if expr.is_Relational or isinstance(expr, sympy.logic.boolalg.BooleanFunction):
        return None
    return expr


def product_scale(tasklet: nodes.Tasklet) -> sympy.Basic | None:
    """The coefficient of a tasklet that multiplies ALL of its inputs together (``__out = 2.5 * __in2`` -> ``2.5``;
    ``__out = __in1 * __in2`` -> ``1``), else ``None``."""
    expr = tasklet_expr(tasklet)
    if expr is None or not tasklet.in_connectors:
        return None
    # A cast to the widest real or complex type keeps the value: ``complex128(alpha) * c`` is ``alpha * c``
    expr = expr.replace(
        lambda f: isinstance(f, sympy.Function) and str(f.func) in WIDEST_CASTS and len(f.args) == 1,
        lambda f: f.args[0],
    )
    expected = 1
    for conn in tasklet.in_connectors:
        expected *= pystr_to_symbolic(conn)
    try:
        ratio = symbolic.simplify(expr / expected)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    # A repeated factor leaves its connector in the ratio (``a * a * b``): a name of the tasklet only, no coefficient
    if {str(s) for s in as_basic(ratio).free_symbols} & tasklet.in_connectors.keys():
        return None
    return ratio if as_basic(ratio).is_Number or isinstance(ratio, symbolic.symbol) else None


def subtraction_minuend(tasklet: nodes.Tasklet) -> str | None:
    """The connector ``__in1`` of ``__out = __in1 - __in2`` -- a ``-=`` read/add/write -- else ``None``."""
    conns = list(tasklet.in_connectors)
    expr = tasklet_expr(tasklet)
    if len(conns) != 2 or expr is None:
        return None
    first, second = (as_expr(pystr_to_symbolic(c)) for c in conns)
    try:
        if symbolic.simplify(expr - first + second) == 0:
            return conns[0]
        return conns[1] if symbolic.simplify(expr - second + first) == 0 else None
    except (TypeError, ValueError):
        return None


def is_conj_tasklet(tasklet: nodes.Tasklet) -> bool:
    """``__out = conj(__in)``: one input, conjugated."""
    if len(tasklet.in_connectors) != 1 or tasklet.code.language != dtypes.Language.Python:
        return False
    code = tasklet.code.code
    if not isinstance(code, list) or len(code) != 1 or not isinstance(code[0], ast.Assign):
        return False
    call = code[0].value
    return (
        isinstance(call, ast.Call)
        and astutils.unparse(call.func) in ("conj", "np.conj", "numpy.conj", "conjugate", "np.conjugate")
        and len(call.args) == 1
        and not call.keywords
        and isinstance(call.args[0], ast.Name)
        and call.args[0].id in tasklet.in_connectors
    )


def part_of_tasklet(tasklet: nodes.Tasklet) -> str:
    """``real`` / ``imag`` for ``__out = __in.real`` / ``__out = __in.imag`` (any connector names), else empty."""
    if len(tasklet.in_connectors) != 1 or tasklet.code.language != dtypes.Language.Python:
        return ""
    code = tasklet.code.code
    if not isinstance(code, list) or len(code) != 1 or not isinstance(code[0], ast.Assign):
        return ""
    value = code[0].value
    if isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name) and value.attr in PART_CODES:
        return value.attr if value.value.id in tasklet.in_connectors else ""
    return ""


def mask_of_tasklet(tasklet: nodes.Tasklet) -> str:
    """The predicate ``P`` of ``__out = __in if P else 0`` (the element where ``P`` holds, zero elsewhere), else
    empty. ``P`` reads scalars through the connectors ``__in_<name>``."""
    connectors = list(tasklet.in_connectors)
    if (
        "__in" not in connectors
        or any(not c.startswith("__in_") for c in connectors if c != "__in")
        or tasklet.code.language != dtypes.Language.Python
    ):
        return ""
    code = tasklet.code.code
    if not isinstance(code, list) or len(code) != 1 or not isinstance(code[0], ast.Assign):
        return ""
    value = code[0].value
    if not isinstance(value, ast.IfExp) or not isinstance(value.body, ast.Name) or value.body.id != "__in":
        return ""
    if not isinstance(value.orelse, ast.Constant) or value.orelse.value != 0:
        return ""
    return astutils.unparse(value.test)


def is_sum_tasklet(tasklet: nodes.Tasklet) -> bool:
    """``__out = __in1 + __in2`` -- the read/add/write half of an aug-assign."""
    conns = list(tasklet.in_connectors)
    if len(conns) != 2:
        return False
    expr = tasklet_expr(tasklet)
    if expr is None:
        return False
    try:
        return symbolic.simplify(expr - pystr_to_symbolic(conns[0]) - as_expr(pystr_to_symbolic(conns[1]))) == 0
    except (TypeError, ValueError):
        return False


def resolve(
    state: SDFGState, sdfg: SDFG, edge: MultiConnectorEdge[Memlet], visited: dict[nodes.Node, None]
) -> Leaf | Product | None:
    """The value flowing along ``edge``, chasing back through single-element transient staging scalars and product
    tasklets to the leaf array reads."""
    src = edge.src
    if isinstance(src, nodes.MapEntry):  # scope boundary: the inner memlet is the point read
        origin = state.memlet_path(edge)[0].src
        if not isinstance(origin, nodes.AccessNode):
            return None
        got = point_index(edge.data, origin.data)
        return None if got is None else Leaf(*got)
    if isinstance(src, nodes.AccessNode):
        desc = sdfg.arrays.get(src.data)
        if desc is None:
            return None
        # A scalar the nest only reads holds a value set before it (``scal_exxalfa``): a coefficient
        if desc.transient and is_single_element(desc) and state.in_degree(src) == 0:
            visited[src] = None
            got = point_index(edge.data, src.data)
            return None if got is None else Leaf(*got)
        if desc.transient and is_single_element(desc):  # staging scalar: look through it
            if state.in_degree(src) != 1 or state.out_degree(src) != 1:
                return None
            visited[src] = None
            return resolve(state, sdfg, state.in_edges(src)[0], visited)
        if state.in_degree(src) != 0:
            return None  # not a pure input to this nest
        visited[src] = None
        got = point_index(edge.data, src.data)
        return None if got is None else Leaf(*got)
    if isinstance(src, nodes.Tasklet):
        if is_conj_tasklet(src):
            return resolve_conjugate(state, sdfg, src, visited)
        if part_of_tasklet(src) or mask_of_tasklet(src):
            return resolve_part(state, sdfg, src, visited)
        return resolve_tasklet(state, sdfg, src, visited)
    return None


def resolve_part(state: SDFGState, sdfg: SDFG, tasklet: nodes.Tasklet, visited: dict[nodes.Node, None]) -> Leaf | None:
    """The point read whose real or imaginary part (or masked value) ``tasklet`` takes, marked with it."""
    if tasklet in visited or state.out_degree(tasklet) != 1:
        return None
    edges = value_edges(state.in_edges(tasklet))
    elements = [edge for edge in edges if not edge.dst_conn.startswith("__in_")]
    if len(elements) != 1:
        return None
    scalars = []
    for edge in edges:
        if edge is elements[0]:
            continue
        origin = state.memlet_path(edge)[0].src
        if not isinstance(origin, nodes.AccessNode) or edge.dst_conn != f"__in_{origin.data}":
            return None
        desc = sdfg.arrays[origin.data]
        if not isinstance(desc, data.Scalar) or desc.transient or state.in_degree(origin) != 0:
            return None
        visited[origin] = None
        scalars.append(origin.data)
    visited[tasklet] = None
    leaf = resolve(state, sdfg, elements[0], visited)
    mask = mask_of_tasklet(tasklet)
    # The part of a masked element is the masked part: ``re(merge(c, 0, P)) = merge(re(c), 0, P)``
    if not isinstance(leaf, Leaf) or leaf.conjugate or leaf.part or (leaf.mask and mask):
        return None
    return leaf._replace(part=part_of_tasklet(tasklet), mask=mask or leaf.mask, mask_scalars=tuple(scalars))


def resolve_conjugate(
    state: SDFGState, sdfg: SDFG, tasklet: nodes.Tasklet, visited: dict[nodes.Node, None]
) -> Leaf | None:
    """The point read ``tasklet`` conjugates, marked conjugated; ``None`` for a conjugated product."""
    if tasklet in visited or state.out_degree(tasklet) != 1:
        return None
    edges = value_edges(state.in_edges(tasklet))
    if len(edges) != 1:
        return None
    visited[tasklet] = None
    leaf = resolve(state, sdfg, edges[0], visited)
    if not isinstance(leaf, Leaf) or leaf.part:
        return None
    return leaf._replace(conjugate=not leaf.conjugate)


def resolve_tasklet(
    state: SDFGState, sdfg: SDFG, tasklet: nodes.Tasklet, visited: dict[nodes.Node, None]
) -> Product | SumTerm | None:
    """``tasklet`` as a product or a sum of its resolved inputs, or ``None``."""
    if tasklet in visited or state.out_degree(tasklet) != 1:
        return None
    scale = product_scale(tasklet)
    adds = scale is None and is_sum_tasklet(tasklet)
    if scale is None and not adds:
        return None
    visited[tasklet] = None
    terms: list[Leaf | Product | SumTerm] = []
    for e in state.in_edges(tasklet):
        if e.data is None or e.data.is_empty():
            return None
        term = resolve(state, sdfg, e, visited)
        if term is None:
            return None
        terms.append(term)
    if not terms:
        return None
    return SumTerm(terms) if adds else Product(scale, terms)


def summands(term: Leaf | Product | SumTerm) -> list[tuple[object, list[Leaf]]]:
    """``(numeric coefficient, operand leaves)`` of each product in a resolved term, its products distributed over
    its sums."""
    if isinstance(term, Leaf):
        return [(sympy.Integer(1), [term])]
    if isinstance(term, SumTerm):
        return [summand for sub in term.terms for summand in summands(sub)]
    expanded = [(term.scale, [])]
    for sub in term.terms:
        expanded = [(c * sc, ls + sls) for c, ls in expanded for sc, sls in summands(sub)]
    return expanded


class BodyValue(NamedTuple):
    """What the nest's innermost body computes: ``coeff * prod(leaves)`` accumulated
    (or assigned, when ``accumulates`` is False) into ``array`` at ``idx``."""

    array: str
    idx: list[str]
    coeff: object
    leaves: list[Leaf]
    accumulates: bool
    write_node: nodes.AccessNode | None
    #: The further summands ``(coeff, leaves)`` of a sum of products, each accumulated like the first.
    more: tuple[tuple[object, list[Leaf]], ...] = ()


def body_write(
    state: SDFGState, sdfg: SDFG, entry: nodes.MapEntry | None, body: list[nodes.Node]
) -> tuple[MultiConnectorEdge[Memlet], nodes.AccessNode | None] | None:
    """The single value edge the body writes out with, and its access node (out of the scope for a map nest)."""
    if entry is not None:
        out_edges = value_edges(state.in_edges(state.exit_node(entry)))
        if len(out_edges) != 1:
            return None
        tail = state.memlet_path(out_edges[0])[-1].dst
        return out_edges[0], tail if isinstance(tail, nodes.AccessNode) else None
    written = [
        n
        for n in body
        if isinstance(n, nodes.AccessNode)
        and state.in_degree(n) > 0
        and not (sdfg.arrays[n.data].transient and is_single_element(sdfg.arrays[n.data]))
    ]
    if len(written) != 1 or state.out_degree(written[0]) != 0 or state.in_degree(written[0]) != 1:
        return None
    return state.in_edges(written[0])[0], written[0]


def fused_update(
    state: SDFGState,
    sdfg: SDFG,
    tasklet: nodes.Tasklet,
    out_slot: list[str | list[str]],
    visited: dict[nodes.Node, None],
) -> Product | None:
    """The product one tasklet adds to the element it re-reads, ``__out = __prior + s * __a * __b`` (Fortran's
    ``y(i) = y(i) - a * c(k) * x(i, k)`` in one statement), or ``None``."""
    expr = tasklet_expr(tasklet)
    in_edges = value_edges(state.in_edges(tasklet))
    if expr is None or len(in_edges) < 3 or tasklet in visited:
        return None
    prior = [
        e for e in in_edges if point_index(e.data) == (out_slot[0], out_slot[1]) and isinstance(e.src, nodes.AccessNode)
    ]
    if len(prior) != 1:
        return None
    others = [e for e in in_edges if e is not prior[0]]
    product = sympy.Integer(1)
    for edge in others:
        product *= pystr_to_symbolic(edge.dst_conn)
    try:
        scale = symbolic.simplify((expr - pystr_to_symbolic(prior[0].dst_conn)) / product)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if not as_basic(scale).is_Number:
        return None
    visited[tasklet] = None
    visited[prior[0].src] = None
    terms = [resolve(state, sdfg, edge, visited) for edge in others]
    return None if any(t is None for t in terms) else Product(scale, terms)


def body_term(
    state: SDFGState,
    sdfg: SDFG,
    out_edge: MultiConnectorEdge[Memlet],
    out_slot: list[str | list[str]],
    visited: dict[nodes.Node, None],
) -> tuple[object, bool, bool] | None:
    """``(term, accumulates, negated)`` of the tasklet writing ``out_edge``: a WCR sum, an aug-assign that re-reads
    ``out_slot`` (``[array, idx]``), or a plain assignment."""
    if out_edge.data.wcr is not None:
        # WCR encoding: the producing tasklet IS the product, the sum lives on the edge.
        if detect_reduction_type(out_edge.data.wcr) != dtypes.ReductionType.Sum:
            return None
        term = resolve_tasklet(state, sdfg, out_edge.src, visited)
        return None if term is None else (term, True, False)
    adder = out_edge.src
    in_edges = value_edges(state.in_edges(adder))
    minuend = subtraction_minuend(adder)
    if (minuend is None and not is_sum_tasklet(adder)) or len(in_edges) != 2:
        fused = fused_update(state, sdfg, adder, out_slot, visited)
        if fused is not None:
            return fused, True, False
        # Plain assignment (the pure-copy / transpose shape).
        term = resolve_tasklet(state, sdfg, adder, visited)
        return None if term is None else (term, False, False)
    # Aug-assign encoding: one input re-reads the output slot, the other is the product.
    visited[adder] = None
    resolved = [resolve(state, sdfg, e, visited) for e in in_edges]
    if any(r is None for r in resolved):
        return None
    prior = [i for i, r in enumerate(resolved) if isinstance(r, Leaf) and [r.array, r.idx] == out_slot and not r.op()]
    if len(prior) != 1 or minuend not in (None, in_edges[prior[0]].dst_conn):
        return None
    return resolved[1 - prior[0]], True, minuend is not None


def body_value(nest: Nest, sdfg: SDFG) -> BodyValue | None:
    """Read the nest's body as one accumulate-or-assign of a product, or ``None``."""
    state, entry = nest.state, nest.entry
    body = [n for n in state.scope_children()[entry] if not isinstance(n, (nodes.MapEntry, nodes.MapExit))]
    found = body_write(state, sdfg, entry, body)
    if found is None:
        return None
    out_edge, write_node = found
    got = point_index(out_edge.data, None if write_node is None else write_node.data)
    if got is None:
        return None
    out_array, out_idx = got
    visited: dict = {}
    staged = out_edge.src
    # ``acc = acc + t`` writes its sum to a staging scalar first, which is copied to the output: look through it
    if isinstance(staged, nodes.AccessNode) and staged.data in sdfg.arrays:
        desc = sdfg.arrays[staged.data]
        if not (desc.transient and is_single_element(desc)) or state.in_degree(staged) != 1:
            return None
        if state.out_degree(staged) != 1 or out_edge.data.wcr is not None:
            return None
        visited[staged] = None
        out_edge = state.in_edges(staged)[0]
    if not isinstance(out_edge.src, nodes.Tasklet):
        return None
    decoded = body_term(state, sdfg, out_edge, [out_array, out_idx], visited)
    if decoded is None:
        return None
    term, accumulates, negated = decoded
    if any(n not in visited and not (entry is None and n is write_node) for n in body):
        return None  # the body computes something the lifted node would drop
    sign = -1 if negated else 1
    (coeff, leaves), *more = [(sign * c, ls) for c, ls in summands(term)]
    return BodyValue(out_array, out_idx, coeff, leaves, accumulates, write_node, tuple(more))


def axis_subset(idx: list[str], axes: dict[str, ScalarAxis], offsets: tuple[str, ...] = ()) -> subsets.Range:
    """The whole-operand range a point access ``idx`` sweeps over the nest -- what
    memlet propagation out of the equivalent map produces, and what the fused-map contraction lift hands the
    ``Einsum`` node -- each dimension shifted by its ``offsets`` entry."""
    shifts = [pystr_to_symbolic(o) for o in offsets] if offsets else [0] * len(idx)
    return subsets.Range(
        [(shift, shift, 1) if i == "0" else (shift, axes[i].end + shift, 1) for i, shift in zip(idx, shifts)]
    )


def split_axis_offset(index: str, axes: dict[str, ScalarAxis]) -> tuple[str, str] | None:
    """``(axis, offset)`` for an index ``axis + offset`` whose offset names no axis (``"0"`` for a plain axis or the
    literal ``0``; axis ``"0"`` for a fixed coordinate such as ``V[k - 1, j, l]``), else ``None``."""
    if index == "0" or index in axes:
        return index, "0" if index == "0" else str(axes[index].begin)
    expr = pystr_to_symbolic(index)
    named = [free for free in expr.free_symbols if str(free) in axes]
    if not named:
        return "0", index
    if len(named) != 1:
        return None
    offset = sympy.expand(expr - named[0])
    if any(str(free) in axes for free in offset.free_symbols):
        return None  # a scaled axis (``2*i``): not an offset
    return str(named[0]), str(offset + pystr_to_symbolic(axes[str(named[0])].begin))


def with_axis_offsets(leaf: Leaf, axes: dict[str, ScalarAxis]) -> Leaf | None:
    """``leaf`` indexed by plain axes, the offsets it adds to them recorded, or ``None`` for another index."""
    parts = [split_axis_offset(i, axes) for i in leaf.idx]
    if any(part is None for part in parts):
        return None
    return leaf._replace(idx=[part[0] for part in parts], offsets=tuple(part[1] for part in parts))


def contraction_operands(
    nest: Nest, value: BodyValue, axes: dict[str, ScalarAxis], allow_outer: bool = False
) -> tuple[list[Leaf], list[Leaf]] | None:
    """The tensor operands and the at most one scalar coefficient of a contraction over every axis, or ``None``."""
    # Rectangular iteration space: a parameter-dependent bound (a triangular syrk-style
    # nest) contracts over less than the full product the einsum expansion assumes.
    for axis in nest.axes:
        bounds = pystr_to_symbolic(axis.end).free_symbols | pystr_to_symbolic(axis.begin).free_symbols
        if any(str(s) in axes for s in bounds):
            return None
    tensors, coeffs = [], []
    for leaf in value.leaves:
        if any(i != "0" and i not in axes for i in leaf.idx):
            return None  # an index that is not an axis parameter
        (tensors if any(i != "0" for i in leaf.idx) else coeffs).append(leaf)
    # >=2 tensor operands: a single one is a copy / transpose / reduction, not a matmul.
    if len(tensors) < 2 or len(coeffs) > 1 or any(c.op() for c in coeffs):
        return None
    if any(i != "0" and i not in axes for i in value.idx):
        return None
    if any(t.array == value.array for t in [*tensors, *coeffs]):
        return None  # the output feeds its own contraction -- a real loop-carried dependence
    out_chars = dict.fromkeys(i for i in value.idx if i != "0")
    in_chars = dict.fromkeys(i for t in tensors for i in t.idx if i != "0")
    if not out_chars:
        return None  # scalar output: a dot / full reduction, the reduction row's domain
    if not all(c in in_chars for c in out_chars):
        return None  # an output index no operand carries -- a broadcast, not a contraction
    if all(c in out_chars for c in in_chars):
        if not allow_outer or any(dict.fromkeys(i for i in t.idx if i != "0") == out_chars for t in tensors):
            return None  # elementwise work, or an outer product outside its fused-map row
    if in_chars != dict.fromkeys(axes):
        return None  # an axis indexes nothing -- lifting would silently drop its repetition
    return tensors, coeffs


def einsum_subscripts(operands: list[list[str]], out_idx: list[str]) -> str:
    """``"ab,bc->ac"`` for the operand and output index lists, letters in order of first use."""
    mapping: dict[str, str] = {}

    def term(idx: list[str]) -> str:
        for i in idx:
            if i != "0" and i not in mapping:
                mapping[i] = EINSUM_CHARS[len(mapping)]
        return "".join(mapping[i] for i in idx if i != "0")

    terms = [term(idx) for idx in operands]
    return f"{','.join(terms)}->{term(out_idx)}"


def direct_einsum(
    nest: Nest, sdfg: SDFG, value: BodyValue, repeats: bool, allow_outer: bool = False
) -> list[EinsumSpec] | None:
    """The ``Einsum`` specs for an accumulated contraction, one per summand in order, or ``None``."""
    axes = {a.param: a for a in nest.axes}
    if len(axes) != len(nest.axes):
        return None  # a repeated parameter -- indices would be ambiguous
    out = with_axis_offsets(Leaf(value.array, value.idx), axes)
    leaves = [with_axis_offsets(leaf, axes) for leaf in value.leaves]
    if out is None or any(leaf is None for leaf in leaves):
        return None
    out_chars = dict.fromkeys(i for i in out.idx if i != "0")
    in_chars = dict.fromkeys(i for leaf in leaves for i in leaf.idx if i != "0")
    contracted = any(i not in out_chars for i in in_chars)
    if contracted:
        if not value.accumulates or (repeats and value.write_node is not None and value.write_node.setzero):
            return None
        beta = fold_coefficient(sdfg, value.array, value.write_node, repeats)
    else:
        if (
            not allow_outer
            or value.accumulates
            or value.more
            or nest.entry is None
            or nest.state.entry_node(nest.entry) is not None
            or any(o != "0" for o in out.offsets)
            or any(o != "0" for leaf in leaves for o in leaf.offsets)
        ):
            return None
        beta = 0.0
    output = ("_out", value.array, axis_subset(out.idx, axes, out.offsets), None)
    specs = []
    for coeff, summand in [(value.coeff, value.leaves), *value.more]:
        spec = summand_einsum(
            nest, value._replace(coeff=coeff, leaves=summand, idx=out.idx), axes, beta, output, allow_outer
        )
        if spec is None:
            return None
        specs.append(spec)
        beta = 1.0  # every further summand adds onto the first
    return specs


def summand_einsum(
    nest: Nest,
    value: BodyValue,
    axes: dict[str, ScalarAxis],
    beta: object,
    output: tuple[str, str, subsets.Subset, object],
    allow_outer: bool = False,
) -> EinsumSpec | None:
    """The ``Einsum`` spec of one summand ``value.coeff * prod(value.leaves)``, or ``None``."""
    leaves = [with_axis_offsets(leaf, axes) for leaf in value.leaves]
    if any(leaf is None for leaf in leaves):
        return None
    operands = contraction_operands(nest, value._replace(leaves=leaves), axes, allow_outer)
    if operands is None:
        return None
    tensors, coeffs = operands
    tensors.sort(key=lambda t: (t.array, tuple(t.idx), t.offsets, t.op()))  # canonical operand order
    indices = dict.fromkeys(i for t in tensors for i in t.idx if i != "0")
    indices.update(dict.fromkeys(i for i in value.idx if i != "0"))
    if len(indices) > len(EINSUM_CHARS):
        return None
    einsum_str = einsum_subscripts([t.idx for t in tensors], value.idx)
    # Connector names are chosen so SORTED order is operand order: the ``Einsum``
    # expansion feeds ``*sorted(inputs)`` to the contraction, so the two must agree.
    inputs = [(f"_ein{i:02d}", t.array, axis_subset(t.idx, axes, t.offsets), None) for i, t in enumerate(tensors)]
    prepared = tuple((f"_ein{i:02d}", t.op(), t.mask, t.mask_scalars) for i, t in enumerate(tensors) if t.op())
    if coeffs:
        inputs.append(("_alpha", coeffs[0].array, axis_subset(coeffs[0].idx, axes, coeffs[0].offsets), None))
    return EinsumSpec(einsum_str, value.coeff, beta, inputs, output, prepared)


def fold_coefficient(sdfg: SDFG, array: str, write_node: nodes.AccessNode | None, repeats: bool) -> float:
    """The ``Einsum``'s ``beta``: ``out = alpha*contraction + beta*out_prior``."""
    if write_node is not None and write_node.setzero:
        return 0.0
    # Scoped to THIS sdfg so a same-named array in an unrelated nested SDFG cannot false-positive a prior writer.
    has_prior_writer = any(
        n.data == array and n is not write_node and value_edges(st.in_edges(n))
        for st in sdfg.states()
        for n in st.data_nodes()
    )
    return 1.0 if (has_prior_writer or repeats or not sdfg.arrays[array].transient) else 0.0


def direct_transpose(nest: Nest, sdfg: SDFG, value: BodyValue) -> TransposeSpec | None:
    """The ``Transpose`` spec for a pure 2-D cross-array transposed copy, or ``None``."""
    if value.accumulates or len(nest.axes) != 2 or len(value.leaves) != 1 or value.coeff != 1 or value.more:
        return None
    if any(axis.begin != 0 for axis in nest.axes):
        return None  # the whole-array check below assumes axes from 0
    params = dict.fromkeys(a.param for a in nest.axes)
    read = value.leaves[0]
    if read.op():
        return None  # a conjugate or real-part transpose is not a ``Transpose``
    if dict.fromkeys(read.idx) != params or dict.fromkeys(value.idx) != params:
        return None
    if read.idx != list(reversed(value.idx)):
        return None
    src, dst = read.array, value.array
    if src == dst:
        return None  # in-place symmetrization is LiftSymmetrize's domain
    sdesc, ddesc = sdfg.arrays.get(src), sdfg.arrays.get(dst)
    if sdesc is None or ddesc is None or len(sdesc.shape) != 2 or len(ddesc.shape) != 2:
        return None
    if sdesc.dtype != ddesc.dtype:
        return None
    ends = {a.param: a.end for a in nest.axes}
    if not sweeps_whole_array(read.idx, ends, sdesc) or not sweeps_whole_array(value.idx, ends, ddesc):
        return None  # the node transposes whole arrays; a partial nest would overwrite the rest
    return TransposeSpec(src, dst, sdesc.dtype, subsets.Range.from_array(sdesc), subsets.Range.from_array(ddesc))


def may_hold_map_contraction(state: SDFGState) -> bool:
    """Cheap NECESSARY condition for a map-form contraction, in ONE node walk: the state must hold a map AND a
    multiplication."""
    has_map, has_mul = False, False
    for node in state.nodes():
        if isinstance(node, nodes.MapEntry):
            has_map = True
        elif isinstance(node, nodes.Tasklet) and "*" in node.code.as_string:
            has_mul = True
        if has_map and has_mul:
            return True
    return False


def match_loop_nest(
    nest: Nest | None, sdfg: SDFG, repeats: bool, allow_outer: bool = False
) -> list[EinsumSpec] | TransposeSpec | None:
    """The ``EinsumSpec`` list / ``TransposeSpec`` read directly off ``nest``, or ``None``."""
    if nest is None or len(nest.axes) < 2:
        return None
    value = body_value(nest, sdfg)
    if value is None:
        return None
    return direct_einsum(nest, sdfg, value, repeats, allow_outer) or direct_transpose(nest, sdfg, value)


def nest_repeats(sdfg: SDFG, nest: LoopRegion | nodes.MapEntry, state: SDFGState | None) -> bool:
    """Whether an outer loop of ``sdfg`` repeats the nest: its output folds with beta 1."""
    block: LoopRegion | SDFGState | None = nest if isinstance(nest, LoopRegion) else state
    if block is None:
        return False
    return any(outer.sdfg is sdfg for outer in enclosing_loops(block, across_nested=True))


def access_of(sdfg: SDFG, array: str) -> nodes.AccessNode | None:
    """The first access on ``array`` in ``sdfg``: the operand root the analysis reports."""
    for nest_state in sdfg.states():
        for node in nest_state.data_nodes():
            if node.data == array:
                return node
    return None


def spec_operand_dims(
    sdfg: SDFG, array: str, subset: subsets.Subset | None, axes: dict[str, Axis]
) -> list[str | Point | None] | None:
    """Operand dims for a whole-operand range: the axis param for a swept point, a ``Point`` for a fixed index,
    ``None`` for a full range."""
    desc = sdfg.arrays[array]
    if not isinstance(subset, subsets.Range) or len(subset) != len(desc.shape):
        return None
    dims: list[str | Point | None] = []
    for (begin, end, step), extent in zip(subset, desc.shape):
        names = {str(s) for s in symbolic.pystr_to_symbolic(begin).free_symbols} | {
            str(s) for s in symbolic.pystr_to_symbolic(end).free_symbols
        }
        if str(begin) in axes and str(end) == str(begin):
            if str(begin) in dims:
                return None
            dims.append(str(begin))
        elif not names & axes.keys() and str(begin) == str(end):
            dims.append(Point(begin))
        elif (
            not names & axes.keys()
            and symbolic.equal_valued(1, step)
            and symbolic.equal_valued(0, begin)
            and same(end, extent - 1)
            and not symbolic.equal_valued(1, extent)
        ):
            dims.append(None)
        else:
            return None
    return dims


def scalar_record(nest: LoopRegion | nodes.MapEntry, state: SDFGState | None = None) -> Nest | None:
    """The scalar-matcher iteration nest of ``nest``, or ``None`` when it is not one."""
    if isinstance(nest, LoopRegion):
        return nest_of(nest)
    if isinstance(nest, nodes.MapEntry):
        return None if state is None else nest_of_map(state, nest)
    return None


def scalar_specs(
    sdfg: SDFG, nest: LoopRegion | nodes.MapEntry, state: SDFGState | None = None
) -> list[EinsumSpec] | TransposeSpec | None:
    """The scalar matcher's specs for ``nest``: one per summand of a contraction (prepared operands included),
    a transpose spec, or ``None``. The rewrite side is ``LiftContractions``' scalar row."""
    record = scalar_record(nest, state)
    return None if record is None else match_loop_nest(record, sdfg, nest_repeats(sdfg, nest, state))


def loop_axis(loop: LoopRegion) -> Axis | None:
    """One loop as a unit-stride rectangular axis, else ``None``."""
    if loop.inverted or not loop.loop_variable:
        return None
    begin = loop_analysis.get_init_assignment(loop)
    end = loop_analysis.get_loop_end(loop)
    stride = loop_analysis.get_loop_stride(loop)
    if begin is None or end is None or stride is None or not symbolic.equal_valued(1, stride):
        return None
    return Axis(loop.loop_variable, begin, end, False)


def map_axes(entry: nodes.MapEntry) -> list[Axis] | None:
    """One map's params as parallel axes, else ``None`` when a step is not 1."""
    axes = []
    for param, (begin, end, step) in zip(entry.map.params, entry.map.range):
        if not symbolic.equal_valued(1, step):
            return None
        axes.append(Axis(param, begin, end, True))
    return axes


def matmul_terms(ra: int | None, rb: int | None, trans_a: bool, trans_b: bool) -> tuple[str, str, str] | None:
    """Numpy ``matmul`` index strings for operand ranks ``ra``, ``rb``; ``None`` for a broadcast it cannot name."""
    a = {1: "k", 2: "ik", 3: "bik"}.get(ra) if ra is not None else None
    b = {1: "k", 2: "kj", 3: "bkj"}.get(rb) if rb is not None else None
    if a is None or b is None or (ra == 3 and rb == 1) or (ra == 1 and rb == 3):
        return None
    if trans_a and ra is not None and ra >= 2:
        a = a[:-2] + a[-1] + a[-2]
    if trans_b and rb is not None and rb >= 2:
        b = b[:-2] + b[-1] + b[-2]
    out = (
        ("b" if 3 in (ra, rb) else "")
        + ("i" if ra is not None and ra >= 2 else "")
        + ("j" if rb is not None and rb >= 2 else "")
    )
    return a, b, out


def body_contraction(node: nodes.LibraryNode, ranks: dict[str, int]) -> tuple[str, list[str], str, Any, Any] | None:
    """``(einsum string, operand connectors in term order, output connector, alpha, beta)`` of ``node``."""
    if isinstance(node, blas.Einsum):
        if "->" not in node.einsum_str or "." in node.einsum_str or len(node.out_connectors) != 1:
            return None
        conns = sorted(node.in_connectors)
        if any(c in ("_alpha", "_beta") for c in conns):
            return None
        return node.einsum_str.replace(" ", ""), conns, next(iter(node.out_connectors)), node.alpha, node.beta
    if isinstance(node, (blas.MatMul, blas.BatchedMatMul, blas.Gemm)):
        if isinstance(node, blas.Gemm) and (node.alpha_input or node.beta_input):
            return None
        terms = matmul_terms(ranks.get("_a"), ranks.get("_b"), node.transA, node.transB)
        if terms is None or (isinstance(node, blas.Gemm) and (ranks["_a"], ranks["_b"]) != (2, 2)):
            return None
        return f"{terms[0]},{terms[1]}->{terms[2]}", ["_a", "_b"], "_c", node.alpha, node.beta
    if isinstance(node, blas.Gemv):
        if (ranks.get("_A"), ranks.get("_x")) != (2, 1):
            return None
        return ("ji,j->i" if node.transA else "ij,j->i"), ["_A", "_x"], "_y", node.alpha, node.beta
    if isinstance(node, blas.Dot):
        if node.conjugate or (ranks.get("_x"), ranks.get("_y")) != (1, 1):
            return None
        return "k,k->", ["_x", "_y"], "_result", 1, 0
    if isinstance(node, TensorDot):
        if "_left_tensor" not in ranks or "_right_tensor" not in ranks:
            return None
        letters = iter(string.ascii_letters)
        left = [next(letters) for axis in range(ranks["_left_tensor"])]
        right = [
            left[node.left_axes[node.right_axes.index(i)]] if i in node.right_axes else next(letters)
            for i in range(ranks["_right_tensor"])
        ]
        out = [c for i, c in enumerate(left) if i not in node.left_axes]
        out += [c for i, c in enumerate(right) if i not in node.right_axes]
        if node.permutation:
            out = [out[i] for i in node.permutation]
        terms = f"{''.join(left)},{''.join(right)}->{''.join(out)}"
        return terms, ["_left_tensor", "_right_tensor"], "_out_tensor", 1, 0
    return None


def descend(state: SDFGState, entry: nodes.MapEntry | None) -> list[nodes.MapEntry] | None:
    """The map chain from ``entry`` (or the top level) down to the scope holding the library node."""
    children = state.scope_children()
    chain = [] if entry is None else [entry]
    while True:
        level = [n for n in children[chain[-1] if chain else None] if not isinstance(n, nodes.MapExit)]
        if any(isinstance(n, nodes.LibraryNode) for n in level):
            return chain
        inner = [n for n in level if isinstance(n, nodes.MapEntry)]
        others = [n for n in level if not isinstance(n, (nodes.MapEntry, nodes.AccessNode))]
        if len(inner) != 1 or others or (chain and len(level) != 1):
            return None
        chain.append(inner[0])


def widened(sdfg: SDFG, operand: Operand, axes: dict[str, Axis]) -> subsets.Range:
    """``operand``'s access widened over the nest ``axes``: swept dims span the axis, fixed dims stay points."""
    shape = sdfg.arrays[operand.array].shape
    return subsets.Range(
        [
            (0, n - 1, 1)
            if d is None
            else (d.index, d.index, 1)
            if isinstance(d, Point)
            else (axes[d].begin, axes[d].end, 1)
            for d, n in zip(operand.dims, shape)
        ]
    )


def checked_axes(loops: list[LoopRegion], chain: list[nodes.MapEntry]) -> dict[str, Axis] | None:
    """The nest's axes by parameter: rectangular, unit step, each parameter once."""
    axes_list = [loop_axis(loop) for loop in loops]
    for entry in chain:
        more = map_axes(entry)
        if more is None:
            return None
        axes_list.extend(more)
    if not axes_list or any(a is None for a in axes_list):
        return None
    axes = {a.param: a for a in axes_list if a is not None}
    if len(axes) != len(axes_list):
        return None
    for axis in axes_list:
        if axis is None:
            return None
        bounds = symbolic.pystr_to_symbolic(axis.begin).free_symbols | symbolic.pystr_to_symbolic(axis.end).free_symbols
        if {str(s) for s in bounds} & axes.keys():
            return None
    return axes


def read_operands(
    matcher: BodyMatcher, node: nodes.LibraryNode
) -> tuple[dict[str, Operand], Operand, bool, MultiConnectorEdge[Memlet]] | None:
    """The library node's input operands by connector, its output operand, whether the body accumulates into the
    output, and the node's output edge."""
    state = matcher.state
    inputs: dict[str, Operand] = {}
    for edge in state.in_edges(node):
        operand = matcher.resolve(edge, incoming=True)
        if operand is None:
            return None
        inputs[edge.dst_conn] = operand
    out_edges = state.out_edges(node)
    if len(out_edges) != 1:
        return None
    output = matcher.resolve(out_edges[0], incoming=False)
    accumulates = output is None
    if accumulates:
        output = matcher.accumulation(out_edges[0])
        if output is None:
            return None
    return inputs, output, accumulates, out_edges[0]


def body_is_claimed(
    state: SDFGState,
    loops: list[LoopRegion],
    chain: list[nodes.MapEntry],
    level: list[nodes.Node],
    claimed: OrderedSet[nodes.Node],
) -> bool:
    """Every node of the body is part of the contraction, and no ordering edge touches the nest."""
    if any(n not in claimed for n in level if not isinstance(n, nodes.MapExit)):
        return False
    if (
        loops
        and chain
        and any(
            n not in claimed and n is not chain[0] and n is not state.exit_node(chain[0])
            for n in state.scope_children()[None]
        )
    ):
        return False
    scope_edges = state.scope_subgraph(chain[0]).edges() if chain else state.edges()
    if any(e.data.is_empty() for e in scope_edges):
        return False
    return not (
        chain
        and any(e.data.is_empty() for e in [*state.in_edges(chain[0]), *state.out_edges(state.exit_node(chain[0]))])
    )


def local_einsum(
    node: nodes.LibraryNode,
    inputs: dict[str, Operand],
    output: Operand,
    accumulates: bool,
    out_edge: MultiConnectorEdge[Memlet],
    axes: dict[str, Axis],
) -> tuple[str, list[str], str, list[Operand], Any, Any] | None:
    """The body node's einsum, its input terms and output term, its operands in term order, alpha and beta (1 when
    the body accumulates), or ``None`` when the operands do not fit the node."""
    ranks = {conn: sum(1 for d in op.dims if d is None) for conn, op in inputs.items()}
    body = body_contraction(node, ranks)
    if body is None:
        return None
    einsum_str, conns, out_conn, alpha, beta = body
    if out_conn != out_edge.src_conn:
        return None
    for conn, operand in inputs.items():
        if conn in conns:
            continue
        # The prior output a nonzero-beta Gemm (``_c``), MatMul (``_cin``) or Gemv (``_y``) reads: the output region.
        if conn not in ("_c", "_cin", "_y") or operand.array != output.array or operand.dims != output.dims:
            return None
    if accumulates:
        if not symbolic.equal_valued(0, beta):
            return None
        beta = 1
    for coefficient in (alpha, beta):
        if {str(s) for s in symbolic.pystr_to_symbolic(coefficient).free_symbols} & axes.keys():
            return None
    terms, out_term = einsum_str.split("->")
    terms = terms.split(",")
    if len(terms) != len(conns) or any(len(t) != ranks[c] for t, c in zip(terms, conns)):
        return None
    if len(out_term) != sum(1 for d in output.dims if d is None):
        return None
    operands = [inputs[c] for c in conns]
    if any(op.array == output.array for op in operands):
        return None
    return einsum_str, terms, out_term, operands, alpha, beta


def match_nest(
    sdfg: SDFG,
    state: SDFGState,
    loops: list[LoopRegion],
    chain: list[nodes.MapEntry],
    state_counts: dict[str, int],
    epilogue: tuple[list[LoopRegion], SDFGState] | None = None,
) -> Contraction | None:
    """The contraction a nest computes, or ``None`` when it breaks the module contract."""
    axes = checked_axes(loops, chain)
    if axes is None:
        return None
    innermost = chain[-1] if chain else None
    level = [
        n for n in state.scope_children()[innermost] if not (innermost is not None and n is state.exit_node(innermost))
    ]
    libs = [n for n in level if isinstance(n, nodes.LibraryNode)]
    if len(libs) != 1 or not isinstance(libs[0], CONTRACTION_TYPES):
        return None
    node = libs[0]
    matcher = BodyMatcher(sdfg, state, axes, state_counts, OrderedSet([node]), epilogue=epilogue)
    found = read_operands(matcher, node)
    if found is None:
        return None
    inputs, output, accumulates, out_edge = found
    local = local_einsum(node, inputs, output, accumulates, out_edge, axes)
    if local is None:
        return None
    einsum_str, terms, out_term, operands, alpha, beta = local
    if not body_is_claimed(state, loops, chain, level, matcher.claimed):
        return None
    lifted = nest_einsum(einsum_str, terms, out_term, operands, output, axes, matcher.wcr_sum)
    if lifted is None:
        return None
    einsum, contracted = lifted
    if contracted and not symbolic.equal_valued(1, beta):
        return None
    # Summing onto zeros stored just before the nest (``C[:] = 0``) is overwriting; covered, they are dead.
    if loops:
        beta, dead = fold_zero_beta(loops[0], output.array, widened(sdfg, output, axes), beta)
        return Contraction(einsum, alpha, beta, operands, output, axes, dead)
    return Contraction(einsum, alpha, beta, operands, output, axes)


def nest_einsum(
    einsum_str: str,
    terms: list[str],
    out_term: str,
    operands: list[Operand],
    output: Operand,
    axes: dict[str, Axis],
    wcr_sum: bool,
) -> tuple[str, bool] | None:
    """The body's einsum with a letter per nest axis, and whether an axis is contracted."""
    unused = iter(c for c in string.ascii_letters if c not in einsum_str)
    letters = {param: next(unused, None) for param in axes}
    if None in letters.values():
        return None

    def extend(operand: Operand, local: str) -> str:
        chars = iter(local)
        return "".join(next(chars) if d is None else letters[d] for d in operand.dims if not isinstance(d, Point))

    full_terms = [extend(op, t) for op, t in zip(operands, terms)]
    full_out = extend(output, out_term)
    contracted = False
    for param, axis in axes.items():
        letter = letters[param]
        if letter is None or not any(letter in t for t in full_terms):
            return None
        if letter not in full_out:
            if axis.parallel and not wcr_sum:
                return None
            contracted = True
    return f"{','.join(full_terms)}->{full_out}", contracted


def state_counts_of(sdfg: SDFG) -> dict[str, int]:
    """Each array name to its access-node count in ``sdfg``."""
    counts: dict[str, int] = {}
    for state in sdfg.states():
        for name in OrderedSet(n.data for n in state.data_nodes()):
            counts[name] = counts.get(name, 0) + 1
    return counts


def library_contraction(
    sdfg: SDFG, nest: LoopRegion | nodes.MapEntry, state: SDFGState | None = None
) -> Contraction | None:
    """The contraction for a nest around one contraction library node, or ``None``.

    The nest's own contraction composes with the node's: the body's einsum gains one letter per nest axis.
    """
    if isinstance(nest, LoopRegion):
        found = perfect_nest(nest)
        epilogue = None
        if found is None:
            split = nest_with_epilogue(nest)
            if split is None:
                return None
            found, epilogue = split
        loops, inner = found
        chain = descend(inner, None)
        if chain is None or (epilogue is not None and chain):
            return None
        return match_nest(sdfg, inner, loops, chain, state_counts_of(sdfg), epilogue)
    if isinstance(nest, nodes.MapEntry):
        if state is None:
            return None
        chain = descend(state, nest)
        if chain is None:
            return None
        return match_nest(sdfg, state, [], chain, state_counts_of(sdfg))
    return None


def nest_with_epilogue(
    loop: LoopRegion,
) -> tuple[tuple[list[LoopRegion], SDFGState], tuple[list[LoopRegion], SDFGState]] | None:
    """A nest whose innermost body is a state followed by a perfect loop nest: the loop form of a body state that
    accumulates through a map. ``((loops, state), (epilogue loops, epilogue state))``, or ``None``."""
    loops = [loop]
    while isinstance(body := single_body_block(loops[-1]), LoopRegion):
        loops.append(body)
    region = loops[-1]
    blocks = [b for b in region.nodes() if not (isinstance(b, SDFGState) and b.number_of_nodes() == 0)]
    if len(blocks) != 2 or any(e.data.assignments or not e.data.is_unconditional() for e in region.edges()):
        return None
    head, tail = blocks
    if not isinstance(head, SDFGState) or not isinstance(tail, LoopRegion) or not region.edges_between(head, tail):
        return None
    epilogue = perfect_nest(tail)
    return None if epilogue is None else ((loops, head), epilogue)


def split_terms(einsum_str: str) -> tuple[list[str], str] | None:
    """``([input terms], output)`` of ``einsum_str``, or ``None`` when it has no ``->``."""
    if "->" not in einsum_str:
        return None
    lhs, _, rhs = einsum_str.replace(" ", "").partition("->")
    return lhs.split(","), rhs


def is_permutation(contraction: Contraction) -> bool:
    """Whether ``contraction`` copies one operand under a permuted index (the transpose row).

    A single operand with every index surviving into the output in a new order, no sum, no scaling
    (``alpha == 1``, ``beta == 0``): ``ij->ji``. The identity is a plain copy, not a transpose.
    """
    split = split_terms(contraction.einsum_str)
    if split is None or len(contraction.operands) != 1:
        return False
    terms, output = split
    if len(terms) != 1:
        return False
    term = terms[0]
    if not term or len(term) != len(output) or set(term) != set(output):
        return False
    if len(set(term)) != len(term) or len(set(output)) != len(output):
        return False
    if term == output:
        return False
    if len(contraction.operands[0].dims) != len(term) or len(contraction.output.dims) != len(output):
        return False
    return symbolic.equal_valued(1, contraction.alpha) and symbolic.equal_valued(0, contraction.beta)


def shared_batch_axis(contraction: Contraction) -> str | None:
    """The index every operand and the output share (a batch axis), or ``None``.

    The letter must survive into the output, so it is not summed: ``b`` in ``bik,bkj->bij``. With several
    shared letters the first in output order wins, keeping the result deterministic.
    """
    split = split_terms(contraction.einsum_str)
    if split is None or len(contraction.operands) < 2:
        return None
    terms, output = split
    if len(terms) != len(contraction.operands):
        return None
    shared = set(output)
    for term in terms:
        shared &= set(term)
    for letter in output:
        if letter in shared:
            return letter
    return None


def covers_whole_array(subset: subsets.Subset | None, shape: list[Any]) -> bool:
    """Whether ``subset`` is the canonical forward whole-array range of ``shape``.

    Each dimension must run ``0 .. extent-1`` step 1 (no reversed, shifted, or strided full-cardinality ranges):
    the specializations below wire ``Memlet.from_array`` (canonical order) and build axes ``0..extent-1``, so a
    noncanonical range would be silently reordered. The generic contraction path handles those subsets through
    subset-derived strides."""
    if subset is None or not isinstance(subset, subsets.Range):
        return False
    if len(subset.ranges) != len(shape):
        return False
    for (begin, end, step), extent in zip(subset.ranges, shape):
        if not symbolic.equal_valued(0, begin):
            return False
        if not symbolic.equal_valued(1, step):
            return False
        if not same(end, symbolic.pystr_to_symbolic(extent) - 1):
            return False
    if any(not symbolic.equal_valued(1, tile) for tile in subset.tile_sizes):
        return False
    return True


def contraction_from_einsum(node: "Einsum", state: SDFGState, sdfg: SDFG) -> Contraction | None:
    """The ``Contraction`` behind an ``Einsum`` node, or ``None`` when its connectors do not line up.

    Terms pair with the sorted input connectors (the order the expansion feeds the contraction); axes run
    ``0 .. extent - 1`` from the parent shapes, all dims are index letters (no ``Point``/``None``: the node
    carries no triangular or partial-range information). Roots are the in-nest accesses where found, else the
    first access on the array. Only whole-array,
    externally produced operands qualify: partial windows and prepared (conjugated, masked) copies stay on the
    generic path, which handles their subsets and staging.
    """
    raw = str(node.einsum_str)
    split = split_terms(raw)
    if split is None:
        return None
    terms, output = split
    conns: dict[str, str] = {}
    for edge in state.in_edges(node):
        if edge.data.is_empty() or edge.dst_conn in ("_alpha", "_beta"):
            continue
        conns[edge.dst_conn] = edge.data.data
        if not covers_whole_array(edge.data.src_subset, sdfg.arrays[edge.data.data].shape):
            return None
        if not isinstance(edge.src, nodes.AccessNode) or state.in_degree(edge.src) != 0:
            return None
    if len(conns) != len(terms):
        return None
    ordered = [conns[key] for key in sorted(conns)]
    out_name: str | None = None
    for edge in state.out_edges(node):
        if edge.data.is_empty():
            continue
        if not covers_whole_array(edge.data.dst_subset, sdfg.arrays[edge.data.data].shape):
            return None
        out_name = edge.data.data
    if out_name is None:
        return None
    axes: dict[str, Axis] = {}
    for array, term in zip(ordered, terms):
        shape = sdfg.arrays[array].shape
        if len(term) != len(shape):
            return None
        for letter, extent in zip(term, shape):
            if letter in axes and not same(axes[letter].end, extent - 1):
                return None
            axes[letter] = Axis(letter, 0, extent - 1, False)
    operands: list[Operand] = []
    for array, term in zip(ordered, terms):
        root: nodes.AccessNode | None = None
        for edge in state.in_edges(node):
            if edge.dst_conn in conns and conns[edge.dst_conn] == array and isinstance(edge.src, nodes.AccessNode):
                root = edge.src
                break
        if root is None:
            root = access_of(sdfg, array)
        if root is None:
            return None
        operands.append(Operand(array, list(term), root))
    out_root: nodes.AccessNode | None = None
    for edge in state.out_edges(node):
        if not edge.data.is_empty() and isinstance(edge.dst, nodes.AccessNode):
            out_root = edge.dst
            break
    if out_root is None:
        out_root = access_of(sdfg, out_name)
    if out_root is None:
        return None
    return Contraction(
        raw,
        node.alpha,
        node.beta,
        operands,
        Operand(out_name, list(output), out_root),
        axes,
    )
