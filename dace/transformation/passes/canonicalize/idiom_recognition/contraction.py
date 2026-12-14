# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The shared contraction analysis: what a loop or map nest computing a contraction needs.

A loop or map nest computing ``C[out] (+)= prod(A_k[idx_k])`` over a set of summed indices becomes ONE ``Einsum``
node (beta 0 or 1 from the zero-prior analysis). Everything else is a property of that einsum that library expansion
reads to pick the implementation.
"""

import string
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from dace import SDFG, data, dtypes, subsets, symbolic
from dace.frontend.operations import detect_reduction_type
from dace.libraries.blas import nodes as blas
from dace.libraries.linalg.nodes.tensordot import TensorDot
from dace.memlet import Memlet
from dace.ordered import OrderedSet
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import LoopRegion, SDFGState
from dace.sdfg.utils import data_out_edges, enclosing_loops
from dace.transformation.dataflow.wcr_conversion import sole_access
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.canonicalize.annotate_loop_kinds import CONTRACTION_TYPES
from dace.transformation.passes.canonicalize.idiom_recognition import loop_to_einsum
from dace.transformation.passes.canonicalize.idiom_recognition.loop_to_einsum import is_sum_tasklet
from dace.transformation.passes.canonicalize.loop_iteration_value import perfect_nest
from dace.transformation.passes.canonicalize.split_statements import value_edges
from dace.transformation.passes.canonicalize.zero_prior import ZeroStore, zero_before_block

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

    ``dims`` is positional: entry ``i`` describes array dimension ``i``. Later tickets keep this layout.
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
    dead_zeros: ZeroStore | None = None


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
            and self.state_counts.get(node.data, 0) == 1
            and sum(1 for n in self.state.data_nodes() if n.data == node.data) == 1
        )

    def classify(self, array: str, subset: subsets.Subset) -> list[str | Point | None] | None:
        desc = self.sdfg.arrays[array]
        if not isinstance(subset, subsets.Range) or len(subset) != len(desc.shape):
            return None
        dims: list[str | Point | None] = []
        for (begin, end, step), extent in zip(subset, desc.shape):
            names = {str(s) for s in symbolic.pystr_to_symbolic(begin).free_symbols} | {
                str(s) for s in symbolic.pystr_to_symbolic(end).free_symbols
            }
            if str(begin) in self.axes and str(end) == str(begin):
                if str(begin) in dims:
                    return None
                dims.append(str(begin))
            elif not names & self.axes.keys() and str(begin) == str(end):
                dims.append(Point(begin))
            elif (
                not names & self.axes.keys()
                and symbolic.equal_valued(1, step)
                and symbolic.equal_valued(0, begin)
                and same(end, extent - 1)
                and not symbolic.equal_valued(1, extent)
            ):
                dims.append(None)
            else:
                return None
        return dims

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
        dims = self.classify(root.data, subset) if subset is not None else None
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
        dims = self.classify(root.data, region)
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
        if write.wcr is not None:
            if (
                other_reads
                or not is_copy_tasklet(tasklet)
                or detect_reduction_type(write.wcr) != dtypes.ReductionType.Sum
            ):
                return None
            self.wcr_sum = True
        elif len(other_reads) != 1 or not is_sum_tasklet(tasklet) or other_reads[0].data.subset != write.subset:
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
        if write.data.wcr is not None:
            if (
                reads
                or not is_copy_tasklet(tasklet)
                or detect_reduction_type(write.data.wcr) != dtypes.ReductionType.Sum
            ):
                return None
            self.wcr_sum = True
        elif len(reads) != 1 or not is_sum_tasklet(tasklet):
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
        dims = self.classify(root.data, subset) if subset is not None else None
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


def scalar_loop_axis(loop: LoopRegion) -> loop_to_einsum._Axis | None:
    """``loop`` as one unit-stride scalar-matcher axis, or ``None`` when it is not one (LoopToEinsum's rule)."""
    if loop.inverted or not loop.loop_variable:
        return None
    init = loop_analysis.get_init_assignment(loop)
    end = loop_analysis.get_loop_end(loop)
    stride = loop_analysis.get_loop_stride(loop)
    if init is None or end is None or stride is None:
        return None
    if stride != 1 or any(
        str(free) == loop.loop_variable for free in symbolic.pystr_to_symbolic(end - init).free_symbols
    ):
        return None
    return loop_to_einsum._Axis(loop.loop_variable, symbolic.simplify(end - init), init)


def scalar_map_axes(entry: nodes.MapEntry) -> list[loop_to_einsum._Axis] | None:
    """A map's params as scalar-matcher axes (LoopToEinsum's rule: no dynamic inputs, unit step from 0)."""
    if any(not conn.startswith("IN_") for conn in entry.in_connectors):
        return None  # a dynamic map input can vary across the nest, so no index naming it is invariant
    axes = []
    for param, rng in zip(entry.map.params, entry.map.range):
        if rng[0] != 0 or rng[2] != 1:
            return None
        axes.append(loop_to_einsum._Axis(param, rng[1]))
    return axes


def descend_scalar_maps(
    state: SDFGState, axes: list[loop_to_einsum._Axis], entry: nodes.MapEntry | None
) -> loop_to_einsum._Nest | None:
    """Follow one chain of nested map scopes down from ``entry`` (or the top level), appending params to ``axes``."""
    children = state.scope_children()
    while True:
        if entry is not None:
            more = scalar_map_axes(entry)
            if more is None:
                return None
            axes.extend(more)
        level = [n for n in children[entry] if not isinstance(n, nodes.MapExit)]
        inner = [n for n in level if isinstance(n, nodes.MapEntry)]
        if not inner:
            return loop_to_einsum._Nest(axes, state, entry)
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


def scalar_nest_of_loop(root: LoopRegion) -> loop_to_einsum._Nest | None:
    """The scalar-matcher iteration nest rooted at a ``LoopRegion``."""
    nest = perfect_nest(root)
    if nest is None:
        return None
    axes = [scalar_loop_axis(loop) for loop in nest[0]]
    return None if None in axes else descend_scalar_maps(nest[1], axes, None)


def scalar_nest_of_map(state: SDFGState, entry: nodes.MapEntry) -> loop_to_einsum._Nest | None:
    """The scalar-matcher iteration nest of a map-form contraction rooted at ``entry``."""
    return descend_scalar_maps(state, [], entry)


def nest_repeats(sdfg: SDFG, nest: LoopRegion | nodes.MapEntry, state: SDFGState | None) -> bool:
    """Whether an outer loop of ``sdfg`` repeats the nest: its output folds with beta 1."""
    block: LoopRegion | SDFGState | None = nest if isinstance(nest, LoopRegion) else state
    if block is None:
        return False
    return any(outer.sdfg is sdfg for outer in enclosing_loops(block, across_nested=True))


def access_of(sdfg: SDFG, array: str) -> nodes.AccessNode | None:
    """The first access on ``array`` in ``sdfg``: the operand root the analysis reports.

    Rewrites resolve the exact in-nest root; the analysis only needs one access per array.
    """
    for nest_state in sdfg.states():
        for node in nest_state.data_nodes():
            if node.data == array:
                return node
    return None


def spec_operand_dims(
    sdfg: SDFG, array: str, subset: subsets.Subset | None, axes: dict[str, Axis]
) -> list[str | Point | None] | None:
    """Operand dims for a whole-operand range: the axis param for a swept point, a ``Point`` for a fixed index,
    ``None`` for a full range (the ``BodyMatcher.classify`` cases)."""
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


def contraction_from_spec(
    sdfg: SDFG,
    record: loop_to_einsum._Nest,
    spec: loop_to_einsum.EinsumSpec,
    loop_count: int,
    output_root: nodes.AccessNode | None,
) -> Contraction | None:
    """The shared ``Contraction`` for one plain scalar spec: axes from the nest, dims from the spec subsets."""
    axes = {
        axis.param: Axis(axis.param, axis.begin, axis.end, index >= loop_count)
        for index, axis in enumerate(record.axes)
    }
    operands: list[Operand] = []
    for conn, array, subset, dtype in spec.inputs:
        dims = spec_operand_dims(sdfg, array, subset, axes)
        root = access_of(sdfg, array)
        if dims is None or root is None:
            return None
        operands.append(Operand(array, dims, root))
    out_conn, out_array, out_subset, out_dtype = spec.output
    out_dims = spec_operand_dims(sdfg, out_array, out_subset, axes)
    if out_dims is None or output_root is None or output_root.data != out_array:
        return None
    return Contraction(
        spec.einsum_str, spec.alpha, spec.beta, operands, Operand(out_array, out_dims, output_root), axes
    )


def scalar_contraction(
    sdfg: SDFG, nest: LoopRegion | nodes.MapEntry, state: SDFGState | None = None
) -> Contraction | None:
    """The contraction for a scalar (tasklet) nest body, or ``None`` when the nest has none.

    Only one plain einsum becomes a ``Contraction`` here: a transpose is the pure-permutation row, several specs the
    multi-sum row, and a prepared operand the conjugated/real-part/masked row (later family tickets).
    """
    if isinstance(nest, LoopRegion):
        record = scalar_nest_of_loop(nest)
        if record is None:
            return None
        found = perfect_nest(nest)
        loop_count = len(found[0]) if found is not None else 0
    elif isinstance(nest, nodes.MapEntry):
        if state is None:
            return None
        record = scalar_nest_of_map(state, nest)
        if record is None:
            return None
        loop_count = 0
    else:
        return None
    matched = loop_to_einsum.match_loop_nest(record, sdfg, nest_repeats(sdfg, nest, state))
    if not isinstance(matched, list) or len(matched) != 1 or matched[0].prepared:
        return None
    value = loop_to_einsum.body_value(record, sdfg)
    output_root = (
        value.write_node
        if value is not None and value.write_node is not None
        else access_of(sdfg, matched[0].output[1])
    )
    return contraction_from_spec(sdfg, record, matched[0], loop_count, output_root)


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
    sdfg: SDFG, state: SDFGState, loops: list[LoopRegion], chain: list[nodes.MapEntry], state_counts: dict[str, int]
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
    matcher = BodyMatcher(sdfg, state, axes, state_counts, OrderedSet([node]))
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
    zeros = zero_before_block(loops[0], output.array) if loops and symbolic.equal_valued(1, beta) else None
    region = None if zeros is None else widened(sdfg, output, axes)
    if zeros is None or not zeros.subset.covers_precise(region, sdfg.facts()):
        return Contraction(einsum, alpha, beta, operands, output, axes)
    dead = None if zeros.observed or not region.covers_precise(zeros.subset, sdfg.facts()) else zeros
    return Contraction(einsum, alpha, 0, operands, output, axes, dead)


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
        if found is None:
            return None
        loops, inner = found
        chain = descend(inner, None)
        if chain is None:
            return None
        return match_nest(sdfg, inner, loops, chain, state_counts_of(sdfg))
    if isinstance(nest, nodes.MapEntry):
        if state is None:
            return None
        chain = descend(state, nest)
        if chain is None:
            return None
        return match_nest(sdfg, state, [], chain, state_counts_of(sdfg))
    return None


def contraction_of(sdfg: SDFG, nest: LoopRegion | nodes.MapEntry, state: SDFGState | None = None) -> Contraction | None:
    """The contraction ``nest`` computes, or ``None`` when it computes none.

    Scalar (tasklet) bodies use LoopToEinsum's matcher first, nests around a contraction library node second.
    ``sdfg`` owns the nest's arrays; ``state`` holds ``nest`` when it is a ``MapEntry`` (a map entry names no state
    or SDFG on its own).
    """
    found = scalar_contraction(sdfg, nest, state)
    if found is not None:
        return found
    return library_contraction(sdfg, nest, state)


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


def letter_extents(contraction: Contraction, sdfg: SDFG) -> dict[str, Any] | None:
    """Each index letter to its extent, or ``None`` when one letter spans two extents.

    Extents come from the operand shapes at the term positions; the output must agree.
    """
    split = split_terms(contraction.einsum_str)
    if split is None:
        return None
    terms, output = split
    operands = [*contraction.operands, contraction.output]
    labels = [*terms, output]
    if len(operands) != len(labels):
        return None
    extents: dict[str, Any] = {}
    for operand, term in zip(operands, labels):
        shape = sdfg.arrays[operand.array].shape
        if len(term) != len(shape):
            return None
        for letter, extent in zip(term, shape):
            if letter in extents and not same(extents[letter], extent):
                return None
            extents[letter] = extent
    return extents


def gemm_parts(contraction: Contraction, sdfg: SDFG) -> tuple[Operand, Operand, str, str, str, dict[str, Any]] | None:
    """``(left, right, free_left, free_right, summed, extents)`` of a two-operand matrix product, else ``None``.

    Both operands and the output are 2-D, exactly one index is summed (shared by the operands, absent from
    the output), and each operand carries one free index the output keeps.
    """
    split = split_terms(contraction.einsum_str)
    if split is None or len(contraction.operands) != 2:
        return None
    terms, output = split
    if len(terms) != 2:
        return None
    left_term, right_term = terms
    if len(left_term) != 2 or len(right_term) != 2 or len(output) != 2:
        return None
    if len(set(left_term)) != 2 or len(set(right_term)) != 2 or len(set(output)) != 2:
        return None
    shared = set(left_term) & set(right_term) - set(output)
    if len(shared) != 1:
        return None
    (summed,) = shared
    left_free = [c for c in left_term if c != summed]
    right_free = [c for c in right_term if c != summed]
    if len(left_free) != 1 or len(right_free) != 1 or set(left_free + right_free) != set(output):
        return None
    extents = letter_extents(contraction, sdfg)
    if extents is None:
        return None
    left, right = contraction.operands
    for operand in (left, right, contraction.output):
        if len(sdfg.arrays[operand.array].shape) != 2:
            return None
    return left, right, left_free[0], right_free[0], summed, extents


def symmetric_operand(contraction: Contraction, sdfg: SDFG) -> Operand | None:
    """The symmetric operand of a matrix product with one square operand, else ``None``.

    Side L when the first operand is the square one, side R when the second is. Squareness is shape only;
    the values' symmetry is a premise a later ticket adds (the caller must ensure it). Both square stays a
    plain product: nothing distinguishes which side the symmetric one is on.
    """
    parts = gemm_parts(contraction, sdfg)
    if parts is None:
        return None
    left, right, _, _, _, _ = parts
    left_square = same(sdfg.arrays[left.array].shape[0], sdfg.arrays[left.array].shape[1])
    right_square = same(sdfg.arrays[right.array].shape[0], sdfg.arrays[right.array].shape[1])
    if left_square == right_square:
        return None
    return left if left_square else right


def rank_k_update(contraction: Contraction, sdfg: SDFG) -> str | None:
    """``"syrk"`` for ``C += A A^T`` (one operand read twice), ``"syr2k"`` for ``C += A B^T + B A^T``, else ``None``.

    Both operands share one summed index with the free indices in the square 2-D output, and both read it in
    the same orientation (``ik,jk`` or ``ki,kj``): a plain ``ik,kj`` product is a gemm, not a rank-k update.
    Only the stored triangle is updated; the other triangle keeps the prior output (a premise a later ticket adds).
    """
    split = split_terms(contraction.einsum_str)
    if split is None or len(contraction.operands) != 2:
        return None
    terms, output = split
    if len(terms) != 2:
        return None
    left_term, right_term = terms
    if len(left_term) != 2 or len(right_term) != 2 or len(output) != 2:
        return None
    if len(set(left_term)) != 2 or len(set(right_term)) != 2 or len(set(output)) != 2:
        return None
    shared = set(left_term) & set(right_term) - set(output)
    if len(shared) != 1:
        return None
    (summed,) = shared
    left_free = [c for c in left_term if c != summed]
    right_free = [c for c in right_term if c != summed]
    if len(left_free) != 1 or len(right_free) != 1 or set(left_free + right_free) != set(output):
        return None
    if left_free[0] == right_free[0]:
        return None
    # Same orientation: the summed index sits on the same side of the free one in both operands.
    if (left_term.index(summed) > left_term.index(left_free[0])) != (
        right_term.index(summed) > right_term.index(right_free[0])
    ):
        return None
    # A plain gemm reads the second operand untransposed (``kj``); rank-k reads it transposed (``jk``).
    left, right = contraction.operands
    if len(sdfg.arrays[left.array].shape) != 2 or len(sdfg.arrays[right.array].shape) != 2:
        return None
    if len(sdfg.arrays[contraction.output.array].shape) != 2:
        return None
    if not same(sdfg.arrays[contraction.output.array].shape[0], sdfg.arrays[contraction.output.array].shape[1]):
        return None
    if letter_extents(contraction, sdfg) is None:
        return None
    return "syrk" if left.array == right.array else "syr2k"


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
    """Whether ``subset`` spans all of ``shape``: the specializations below write whole arrays, while the generic
    contraction path handles strided windows (a sub-rectangle keeps its row pitch) through subset-derived strides."""
    if subset is None or not isinstance(subset, subsets.Range):
        return False
    try:
        size = subset.size()
    except Exception:
        return False
    return len(size) == len(shape) and all(same(extent, dim) for extent, dim in zip(size, shape))


def contraction_from_einsum(node: "Einsum", state: SDFGState, sdfg: SDFG) -> Contraction | None:
    """The ``Contraction`` behind an ``Einsum`` node, or ``None`` when its connectors do not line up.

    Terms pair with the sorted input connectors (the order the expansion feeds the contraction); axes run
    ``0 .. extent - 1`` from the parent shapes, all dims are index letters (no ``Point``/``None``: the node
    carries no triangular or partial-range information). Roots are the in-nest accesses where found, else the
    first access on the array (the ``access_of`` limitation task 14-A notes for rewrites). Only whole-array,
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
