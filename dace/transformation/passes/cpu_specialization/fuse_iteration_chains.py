# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fuse a chain of blocks that all work element by element over one range into one map over that range.

A chain is a straight run of states and conditionals whose top-level work is maps, whole-array fills and copies that
each iterate the range ``R`` in one dimension, and which access every container the chain writes only at their own
iteration's element. ``if c: { map i in R: A }`` between ``map i in R: P`` and ``map i in R: C`` becomes
``map i in R: { P; if c: A; C }``: the guard ``c`` is evaluated outside every map, so it is invariant over ``R`` and the
branch it leaves in the body is uniform, while each transient between ``P``, ``A`` and ``C`` that nothing outside the
chain names now lives in one iteration, one element along the fused dimension. Vertical map fusion cannot do this: the
guard keeps the maps in different blocks, and a container two guarded maps write in turn is no single intermediate.
Scalar work between the maps (a tasklet or a copy that writes single elements from what the chain never writes, such
as the load of a guard) runs in every iteration on the iteration's own scalar.
Under a loop only scalars written this way become private: a previous trip may leave an element an iteration reads.

Maps whose bodies each run a long loop of their own (vadv's forward and backward column sweeps) form a chain in one
state too, and fuse over every dimension they share: vertical map fusion refuses the column buffer between them, whose
size is a symbol, and no such map vectorizes over its own dimensions, so none is worth keeping inside.

So do maps of one state over the same ranges of which one reads what another writes under a condition (``if a[i] > 0:
c[i] = ...`` ahead of ``a[i] = b[i] + c[i]``): vertical map fusion refuses them in the canonical form, where the guard
would spread over the reader's statements, and apart they take the arrays they share through memory twice. An element
the condition skips keeps its value in the array, which the same iteration then reads as the second map did.
"""

from typing import Any

from ordered_set import OrderedSet

from dace import SDFG, dtypes, properties, subsets, symbolic
from dace.libraries.standard.nodes.fill.node import FillLibraryNode
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge, SubgraphView
from dace.sdfg.propagation import propagate_memlets_nested_sdfg, propagate_memlets_state
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    SDFGState,
    SymbolResolver,
)
from dace.sdfg.utils import data_out_edges
from dace.transformation import helpers as xfh
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow.map_fission import MapFission
from dace.transformation.dataflow.map_fusion_vertical import writes_conditionally
from dace.transformation.dataflow.trivial_map_elimination import TrivialMapElimination
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes import nested_loop_work
from dace.transformation.passes.cpu_specialization.hoist_parallel_region import expand_in_place
from dace.utils import find_new_name

#: One range dimension, ``(begin, end, step)``.
Dim = tuple
#: ``(container, (dimension, offset) of the iteration's element or None, written)`` of one access.
Access = tuple[str, tuple | None, bool]
#: A unit of top-level work: a map entry, a fill node, a copy edge or a tasklet.
Item = nodes.MapEntry | FillLibraryNode | nodes.Tasklet | MultiConnectorEdge[Memlet]
#: The element mark of a scalar work's write: the same element in every iteration.
CONSTANT = ("constant",)


def element_dim(subset: subsets.Range, param: str) -> tuple | None:
    """The ``(dimension, offset)`` where ``subset`` indexes exactly ``param + offset``, the offset free of it."""
    sym = symbolic.pystr_to_symbolic(param)
    for dim, (begin, end, step) in enumerate(subset.ndrange()):
        offset = symbolic.simplify(begin - sym)
        if begin == end and sym not in offset.free_symbols:
            return dim, str(offset)
    return None


def runs_once(state: SDFGState, item: Item) -> bool:
    """Whether ``item`` iterates nothing: a tasklet, or a copy into a one-element container."""
    if isinstance(item, nodes.Tasklet):
        return True
    return isinstance(item, MultiConnectorEdge) and state.sdfg.arrays[item.dst.data].total_size == 1


def written_edges(state: SDFGState, item: Item) -> list[MultiConnectorEdge[Memlet]]:
    """The edges through which ``item``, which :func:`runs_once`, writes."""
    if isinstance(item, nodes.Tasklet):
        return [e for e in state.out_edges(item) if not e.data.is_empty()]
    return [item]


def loads_scalars(state: SDFGState, node: nodes.Tasklet) -> bool:
    """Whether ``node`` may run once per iteration: it reads no data, or it only writes single elements."""
    if all(e.data.is_empty() for e in state.in_edges(node)):
        return True
    return not node.has_side_effects(state.sdfg) and all(
        state.sdfg.arrays[e.data.data].total_size == 1 for e in written_edges(state, node)
    )


def top_items(state: SDFGState) -> list[Item] | None:
    """The top-level work of ``state``, when it is only maps, whole-array fills, copies between access nodes and scalar
    tasklets."""
    scope = state.scope_dict()
    items: list[Item] = []
    for node in state.nodes():
        if scope[node] is not None or isinstance(node, (nodes.AccessNode, nodes.MapExit)):
            continue
        if isinstance(node, nodes.MapEntry):
            dynamic = any(not e.dst_conn.startswith("IN_") for e in state.in_edges(node) if not e.data.is_empty())
            if node.map.schedule in dtypes.GPU_SCHEDULES or dynamic:
                return None
            items.append(node)
        elif isinstance(node, FillLibraryNode) and whole_fill(state, node) is not None:
            items.append(node)
        elif isinstance(node, nodes.Tasklet) and loads_scalars(state, node):
            items.append(node)
        else:
            return None
    # An empty edge between access nodes only orders them: no copy
    items += [
        e
        for e in state.edges()
        if isinstance(e.src, nodes.AccessNode)
        and isinstance(e.dst, nodes.AccessNode)
        and scope[e.src] is None
        and not e.data.is_empty()
    ]
    # Scalar work alone iterates nothing: such a state is no part of a chain
    if items and all(runs_once(state, item) for item in items):
        return None
    return items


def whole_fill(state: SDFGState, node: FillLibraryNode) -> subsets.Range | None:
    """The subset a fill writes, when it is its whole output array."""
    outs = data_out_edges(state, node)
    if len(outs) != 1 or outs[0].data.wcr is not None:
        return None
    subset = outs[0].data.subset
    full = subsets.Range.from_array(state.sdfg.arrays[outs[0].data.data])
    return subset if subset == full else None


def item_dims(state: SDFGState, item: Item) -> list[Dim] | None:
    """The range of each dimension ``item`` iterates; ``None`` for scalar work, which iterates none."""
    if runs_once(state, item):
        return None
    if isinstance(item, nodes.MapEntry):
        return list(item.map.range.ranges)
    if isinstance(item, FillLibraryNode):
        return list(whole_fill(state, item).ranges)
    indices = MapFission._copy_indices(state, item)
    if indices is None or item.data.wcr is not None:
        return None
    return [r.ranges[0] for key, r in indices[0]]


def item_accesses(state: SDFGState, item: Item, rng: Dim) -> list[Access] | None:
    """The accesses of ``item`` with the element each one indexes along the dimension iterating ``rng``; ``None``
    unless exactly one dimension iterates it and every accumulation is into the iteration's own element. Scalar work
    runs once per iteration, and what it reads is no iteration's own element."""
    if runs_once(state, item):
        if isinstance(item, nodes.Tasklet):
            reads = [e.data.data for e in state.in_edges(item) if not e.data.is_empty()]
        else:
            reads = [item.src.data]
        written = [
            (e.data.data if isinstance(item, nodes.Tasklet) else item.dst.data) for e in written_edges(state, item)
        ]
        return [(data, None, False) for data in reads] + [(data, CONSTANT, True) for data in written]
    dims = item_dims(state, item)
    if dims is None or [d == rng for d in dims].count(True) != 1:
        return None
    axis = dims.index(rng)
    if isinstance(item, FillLibraryNode):
        (edge,) = data_out_edges(state, item)
        return [(edge.data.data, (axis, "0"), True)]
    if isinstance(item, nodes.MapEntry):
        param = item.map.params[axis]
        found = []
        for edges, written in ((state.out_edges(item), False), (state.in_edges(state.exit_node(item)), True)):
            for edge in edges:
                if edge.data.is_empty():
                    continue
                element = element_dim(edge.data.subset, param)
                if edge.data.wcr is not None:
                    # An accumulation into the iteration's own element reads and writes only that element
                    if not written or element is None:
                        return None
                    found.append((edge.data.data, element, False))
                found.append((edge.data.data, element, written))
        return found
    ranges, src, dst = MapFission._copy_indices(state, item)
    param = ranges[axis][0]
    return [(item.src.data, element_dim(src, param), False), (item.dst.data, element_dim(dst, param), True)]


def chain_states(block: ControlFlowBlock) -> list[SDFGState] | None:
    """Every state of ``block``, when it nests only plain regions and conditionals."""
    found: list[SDFGState] = []
    pending: list[ControlFlowBlock] = [block]
    while pending:
        current = pending.pop()
        if isinstance(current, SDFGState):
            found.append(current)
        elif isinstance(current, ConditionalBlock):
            pending.extend(region for guard, region in current.branches)
        elif isinstance(current, ControlFlowRegion) and not isinstance(current, LoopRegion):
            pending.extend(current.nodes())
        else:
            return None
    return found


def block_items(block: ControlFlowBlock) -> list[tuple[SDFGState, Item]] | None:
    """The top-level work of every state of ``block``."""
    states = chain_states(block)
    if states is None:
        return None
    found: list[tuple[SDFGState, Item]] = []
    for state in states:
        items = top_items(state)
        if items is None:
            return None
        found += [(state, item) for item in items]
    return found


def chain_assignments(region: ControlFlowRegion, chain: list[ControlFlowBlock]) -> OrderedSet[str]:
    """The symbols assigned between the blocks of ``chain`` and inside them."""
    names: OrderedSet[str] = OrderedSet()
    for first, second in zip(chain, chain[1:]):
        for edge in region.edges_between(first, second):
            names.update(edge.data.assignments.keys())
    for block in chain:
        if isinstance(block, AbstractControlFlowRegion):
            for inner in block.all_control_flow_regions():
                if not isinstance(inner, ConditionalBlock):
                    for edge in inner.edges():
                        names.update(edge.data.assignments.keys())
    return names


def names_outside(sdfg: SDFG, chain: list[ControlFlowBlock]) -> OrderedSet[str]:
    """The free symbols of every block and interstate edge of ``sdfg`` outside ``chain``."""
    inside: OrderedSet[int] = OrderedSet()
    for block in chain:
        inside.add(id(block))
        if isinstance(block, AbstractControlFlowRegion):
            inside.update(id(b) for b in block.all_control_flow_blocks())
    names: OrderedSet[str] = OrderedSet()
    for other in sdfg.all_control_flow_blocks():
        if id(other) in inside:
            continue
        if isinstance(other, ConditionalBlock):
            for condition, branch in other.branches:
                if condition is not None:
                    names.update(condition.get_free_symbols())
        elif isinstance(other, (SDFGState, LoopRegion)):
            names.update(str(s) for s in other.free_symbols)
    for edge in sdfg.all_interstate_edges():
        if id(edge.src) not in inside or id(edge.dst) not in inside:
            names.update(edge.data.read_symbols())
    return names


def chain_accesses(work: list[tuple[SDFGState, Item]], rng: Dim) -> list[Access] | None:
    """Every access of ``work`` along ``rng``, or ``None`` when an item does not iterate it once."""
    found: list[Access] = []
    for state, item in work:
        accesses = item_accesses(state, item, rng)
        if accesses is None:
            return None
        found += accesses
    return found


def element_marks(accesses: list[Access], local: OrderedSet[str]) -> dict[str, tuple] | None:
    """The one element mark of each container the chain writes: every access indexes its own iteration's element
    along one ``(dimension, offset)``, so no iteration reads what another writes. A container scalar work writes is
    marked :data:`CONSTANT`: only scalar work writes it, and it must be ``local``, so each iteration has its own."""
    marks: dict[str, tuple] = {}
    for data, element, is_write in accesses:
        if is_write and (element is None or (element is CONSTANT) != (marks.get(data, element) is CONSTANT)):
            return None  # a write that is not the iteration's own element is every iteration's
        if is_write:
            marks.setdefault(data, element)
    for data, element, is_write in accesses:
        mark = marks.get(data)
        if mark is CONSTANT:
            if data not in local:
                return None
        elif mark is not None and element != mark:
            return None
    return marks


def data_outside(sdfg: SDFG, chain: list[ControlFlowBlock]) -> OrderedSet[str]:
    """The containers any state, condition or interstate edge of ``sdfg`` outside ``chain`` names."""
    inside: OrderedSet[int] = OrderedSet()
    for block in chain:
        inside.add(id(block))
        if isinstance(block, AbstractControlFlowRegion):
            inside.update(id(b) for b in block.all_control_flow_blocks())
    names: OrderedSet[str] = OrderedSet()
    for state in sdfg.states():
        if id(state) not in inside:
            names.update(n.data for n in state.data_nodes())
    names.update(n for n in names_outside(sdfg, chain) if n in sdfg.arrays)
    return names


def inside_loop(region: ControlFlowRegion) -> bool:
    """Whether a loop encloses ``region``, in its SDFG or around the nested SDFG holding it."""
    current = region
    while current is not None:
        if isinstance(current, LoopRegion):
            return True
        if current.parent_graph is not None:
            current = current.parent_graph
        else:
            owner = current.sdfg if not isinstance(current, SDFG) else current
            current = owner.parent if owner.parent_nsdfg_node is not None else None
    return False


def private_containers(
    sdfg: SDFG, region: ControlFlowRegion, chain: list[ControlFlowBlock], marks: dict[str, tuple]
) -> OrderedSet[str]:
    """The transients each iteration may hold alone: written in ``chain``, named nowhere else, and under no loop
    whose previous trip could leave a value one iteration reads before writing it (a tasklet's write precedes its
    reads in its own state)."""
    outside = data_outside(sdfg, chain)
    loop = inside_loop(region)
    return OrderedSet(
        data
        for data, mark in marks.items()
        if sdfg.arrays[data].transient and data not in outside and (mark is CONSTANT or not loop)
    )


def tasklet_states_confine(work: list[tuple[SDFGState, Item]], marks: dict[str, tuple]) -> bool:
    """Whether every access to a container scalar work writes is in that work's state."""
    home: dict[str, SDFGState] = {}
    for state, item in work:
        if runs_once(state, item):
            for edge in written_edges(state, item):
                name = edge.data.data if isinstance(item, nodes.Tasklet) else item.dst.data
                if home.setdefault(name, state) is not state:
                    return False
    for state, item in work:
        for edge in item_edges(state, item):
            if edge.data.data in home and home[edge.data.data] is not state:
                return False
    return True


def item_edges(state: SDFGState, item: Item) -> list[MultiConnectorEdge[Memlet]]:
    """The edges carrying ``item``'s accesses."""
    if isinstance(item, nodes.MapEntry):
        return [*state.in_edges(item), *state.out_edges(state.exit_node(item))]
    if isinstance(item, (FillLibraryNode, nodes.Tasklet)):
        return [*state.in_edges(item), *state.out_edges(item)]
    return [item]


def runs_loops(work: list[tuple[SDFGState, Item]]) -> bool:
    """Whether every item of ``work`` that iterates is a map whose body runs a long loop of its own."""
    resolver = SymbolResolver()
    iterating = [(state, item) for state, item in work if not runs_once(state, item)]
    return bool(iterating) and all(
        isinstance(item, nodes.MapEntry) and nested_loop_work(state, item, resolver.facts_at(state, item))
        for state, item in iterating
    )


def passes_conditional_writes(work: list[tuple[SDFGState, Item]]) -> bool:
    """Whether ``work`` is maps over the same ranges, and one of them reads what another one writes conditionally."""
    if not all(isinstance(item, nodes.MapEntry) for state, item in work):
        return False
    if any(item_dims(*pair) != item_dims(*work[0]) for pair in work):
        return False
    written = [
        {e.data.data for e in state.in_edges(state.exit_node(item)) if writes_conditionally(state, e)}
        for state, item in work
    ]
    return any(
        edge.data.data in names
        for reader, (state, item) in enumerate(work)
        for edge in state.in_edges(item)
        for writer, names in enumerate(written)
        if writer != reader
    )


#: What :func:`fusable_chain` found: each range fused over with its element marks, and the containers made private.
Fusion = tuple[list[tuple[Dim, dict[str, tuple]]], OrderedSet[str]]


def fusable_chain(sdfg: SDFG, region: ControlFlowRegion, chain: list[ControlFlowBlock]) -> Fusion | None:
    """The ranges ``chain`` fuses over, when every check of the module docstring holds and some private transient
    flows from one item to another, which is what the fusion keeps per iteration: the first range that passes, or
    every one when the bodies run loops of their own. Maps that pass conditional writes on need no such transient, but
    every one of their ranges has to pass."""
    work = [pair for block in chain for pair in block_items(block)]
    loops = runs_loops(work)
    conditional = passes_conditional_writes(work)
    if (len(work) if loops or conditional else sum(1 for block in chain if block_items(block))) < 2:
        return None
    candidates: list[Dim] | None = None
    for state, item in work:
        dims = item_dims(state, item)
        if dims is not None:
            candidates = [d for d in (dims if candidates is None else candidates) if d in dims]
    outside = data_outside(sdfg, chain)
    local = OrderedSet(name for name, desc in sdfg.arrays.items() if desc.transient and name not in outside)
    axes: list[tuple[Dim, dict[str, tuple]]] = []
    for rng in candidates or []:
        accesses = chain_accesses(work, rng)
        marks = None if accesses is None else element_marks(accesses, local)
        if marks is None or not tasklet_states_confine(work, marks):
            continue
        private = private_containers(sdfg, region, chain, marks)
        read = OrderedSet(data for data, element, is_write in accesses if not is_write)
        if not conditional and not any(
            mark is not CONSTANT for data, mark in marks.items() if data in private and data in read
        ):
            continue
        # A scalar every iteration loads for itself reads the same in each
        written = OrderedSet(data for data, mark in marks.items() if mark is not CONSTANT)
        # A condition reading what one iteration writes would see the other iterations' writes
        if any(not loop_analysis.control_reads(block).isdisjoint(written) for block in chain):
            return None
        for first, second in zip(chain, chain[1:]):
            for edge in region.edges_between(first, second):
                if not OrderedSet(edge.data.read_symbols()).isdisjoint(written):
                    return None
        # A symbol assigned per iteration has no one value after the map
        assigned = chain_assignments(region, chain)
        if assigned and not assigned.isdisjoint(names_outside(sdfg, chain)):
            return None
        axes.append((rng, marks))
        if not (loops or conditional):
            break
    if conditional and len(axes) != len(candidates or []):
        return None
    return (axes, private_containers(sdfg, region, chain, axes[0][1])) if axes else None


def chains(region: ControlFlowRegion) -> list[list[ControlFlowBlock]]:
    """The maximal straight runs of ``region``'s blocks whose work :func:`block_items` admits."""
    found: list[list[ControlFlowBlock]] = []
    member = {id(b): block_items(b) is not None for b in region.nodes()}
    for block in region.nodes():
        if not member[id(block)]:
            continue
        ins = region.in_edges(block)
        if len(ins) == 1 and plain_link(region, ins[0]) and member[id(ins[0].src)]:
            continue
        run = [block]
        while True:
            outs = region.out_edges(run[-1])
            if len(outs) != 1 or not plain_link(region, outs[0]) or not member[id(outs[0].dst)]:
                break
            if outs[0].dst is region.start_block or outs[0].dst in run:
                break
            run.append(outs[0].dst)
        found.append(run)
    return found


def plain_link(region: ControlFlowRegion, edge) -> bool:
    """Whether ``edge`` is the only way out of its source and into its destination, taken unconditionally."""
    return edge.data.is_unconditional() and region.out_degree(edge.src) == 1 and region.in_degree(edge.dst) == 1


def eliminate_point_maps(sdfg: SDFG) -> None:
    """Remove the dimension of each top-level map of ``sdfg`` that iterates one point."""
    for state in sdfg.states():
        scope = state.scope_dict()
        for entry in [n for n in state.nodes() if isinstance(n, nodes.MapEntry) and scope[n] is None]:
            elimination = TrivialMapElimination()
            elimination.inline_freed = False
            elimination.setup_match(
                sdfg, state.parent_graph.cfg_id, state.block_id, {TrivialMapElimination.map_entry: entry}, 0, True
            )
            if elimination.can_be_applied(state, 0, sdfg):
                elimination.apply(state, sdfg)


def point_items(work: list[tuple[SDFGState, Item]], rng: Dim, point: Dim) -> None:
    """Turn every item of ``work`` but scalar work into a map whose dimension over ``rng`` iterates ``point``
    alone."""
    entries: list[nodes.MapEntry] = []
    for state, item in work:
        if isinstance(item, nodes.MapEntry):
            entries.append(item)
        elif isinstance(item, FillLibraryNode):
            entries += expand_in_place(item, state, "pure")
        elif not runs_once(state, item):
            before = OrderedSet(state.nodes())
            MapFission.copy_as_map(state, item)
            entries += [n for n in state.nodes() if n not in before and isinstance(n, nodes.MapEntry)]
    for entry in entries:
        ranges = list(entry.map.range.ranges)
        ranges[ranges.index(rng)] = point
        entry.map.range = subsets.Range(ranges)


def shrink_private(sdfg: SDFG, marks: dict[str, tuple], private: OrderedSet[str]) -> None:
    """Give each private container of the nest ``sdfg`` one element along the dimension its mark names."""
    dims = {data: int(marks[data][0]) for data in private if marks[data] is not CONSTANT and data in sdfg.arrays}
    shrink_dimensions(sdfg, {data: (dim, tuple(sdfg.arrays[data].shape)) for data, dim in dims.items()})


def shrink_dimensions(sdfg: SDFG, dims: dict[str, tuple[int, tuple]]) -> None:
    """Resize each container of ``dims`` (name to dimension and old shape) to one element along that dimension, and
    index it at 0 there; a nested SDFG binding one as a whole array (its old shape) is resized alike."""
    for data, (dim, shape) in dims.items():
        sdfg.arrays[data].set_shape([1 if d == dim else size for d, size in enumerate(shape)])
    nests: dict[int, tuple[SDFG, dict[str, tuple[int, tuple]]]] = {}
    for state in sdfg.states():
        for edge in state.edges():
            memlet = edge.data
            if memlet.is_empty():
                continue
            src_named = isinstance(edge.src, nodes.AccessNode) and edge.src.data == memlet.data
            other = edge.dst if src_named else edge.src
            if memlet.data in dims:
                memlet.subset = at_zero(memlet.subset, dims[memlet.data][0])
            if isinstance(other, nodes.AccessNode) and other.data in dims and memlet.other_subset is not None:
                memlet.other_subset = at_zero(memlet.other_subset, dims[other.data][0])
            for node, conn in ((edge.dst, edge.dst_conn), (edge.src, edge.src_conn)):
                if isinstance(node, nodes.NestedSDFG) and memlet.data in dims:
                    dim, shape = dims[memlet.data]
                    inner = node.sdfg.arrays[conn]
                    if tuple(inner.shape) == shape:
                        nests.setdefault(id(node.sdfg), (node.sdfg, {}))[1][conn] = (dim, shape)
    for inner_sdfg, inner_dims in nests.values():
        shrink_dimensions(inner_sdfg, inner_dims)


def at_zero(subset: subsets.Range, dim: int) -> subsets.Range:
    """``subset`` indexing element 0 in ``dim``."""
    ranges = list(subset.ranges)
    ranges[dim] = (0, 0, 1)
    return subsets.Range(ranges)


def fuse_chain(sdfg: SDFG, region: ControlFlowRegion, chain: list[ControlFlowBlock], fusion: Fusion) -> None:
    """Nest ``chain`` into one map over the fusion's ranges whose iteration runs each item of it once."""
    axes, private = fusion
    marks = axes[0][1]
    taken = OrderedSet([*sdfg.symbols, *sdfg.arrays, *(str(s) for s in sdfg.free_symbols)])
    ranges: dict[str, subsets.Range] = {}
    for rng, unused in axes:
        param = find_new_name("chain_i", taken)
        taken.add(param)
        ranges[param] = subsets.Range([rng])
        sym = symbolic.pystr_to_symbolic(param)
        point_items([pair for block in chain for pair in block_items(block)], rng, (sym, sym, 1))
    # The rest of the chain's own transients live inside map bodies: one iteration's, as before
    outside = data_outside(sdfg, chain)
    shared = [n for n, d in sdfg.arrays.items() if d.transient and (n in outside or (n in marks and n not in private))]
    if len(chain) == 1 and isinstance(chain[0], SDFGState):
        # A lone state would be its own host instead of a nest
        chain = [region.add_state_before(chain[0], is_start_block=chain[0] is region.start_block), chain[0]]
    host = xfh.nest_sdfg_subgraph(sdfg, SubgraphView(region, chain), start=chain[0], keep_outside=shared)
    nsdfg = next(n for n in host.nodes() if isinstance(n, nodes.NestedSDFG))
    entry, exit_node = host.add_map("chain", ranges)
    for param, dtype in entry.new_symbols(sdfg, host, host.symbols_defined_at(entry)).items():
        if param in sdfg.symbols:
            sdfg.remove_symbol(param)
        # The nest was built before the map that binds the name
        if param in nsdfg.sdfg.symbols:
            nsdfg.sdfg.set_symbol_type(param, dtype)
        else:
            nsdfg.sdfg.add_symbol(param, dtype)
        nsdfg.symbol_mapping[param] = symbolic.pystr_to_symbolic(param)
    for edge in list(host.in_edges(nsdfg)):
        host.remove_edge(edge)
        host.add_memlet_path(edge.src, entry, nsdfg, memlet=edge.data, src_conn=edge.src_conn, dst_conn=edge.dst_conn)
    for edge in list(host.out_edges(nsdfg)):
        host.remove_edge(edge)
        host.add_memlet_path(
            nsdfg, exit_node, edge.dst, memlet=edge.data, src_conn=edge.src_conn, dst_conn=edge.dst_conn
        )
    if host.in_degree(entry) == 0:
        host.add_nedge(entry, nsdfg, Memlet())
    eliminate_point_maps(nsdfg.sdfg)
    for unused, marks in axes:
        shrink_private(nsdfg.sdfg, marks, private)
    propagate_memlets_nested_sdfg(sdfg, host, nsdfg)
    propagate_memlets_state(sdfg, host)


@properties.make_properties
class FuseIterationChains(ppl.Pass):
    """Fuse each chain of blocks working element by element over one range into one map over it (module
    docstring)."""

    CATEGORY: str = "Optimization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.CFG | ppl.Modifies.Scopes))

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: The number of chains fused, or ``None`` when none was."""
        fused = 0
        progress = True
        while progress:
            progress = False
            for region in sdfg.all_control_flow_regions(recursive=True):
                owner = region.sdfg
                # Inside a map, the enclosing map already iterates the work
                if owner.parent_nsdfg_node is not None and xfh.get_parent_map(owner.parent, owner.parent_nsdfg_node):
                    continue
                if isinstance(region, ConditionalBlock):
                    continue
                for chain in chains(region):
                    fusion = self.fusion(owner, region, chain)
                    if fusion is not None:
                        fuse_chain(owner, region, chain, fusion)
                        fused += 1
                        progress = True
                        break
                if progress:
                    break
        return fused or None

    def fusion(self, sdfg: SDFG, region: ControlFlowRegion, chain: list[ControlFlowBlock]) -> Fusion | None:
        """What to fuse ``chain`` over, or ``None``."""
        return fusable_chain(sdfg, region, chain)


@properties.make_properties
class FuseConditionalWriters(FuseIterationChains):
    """The one join of :class:`FuseIterationChains` a GPU program takes: maps over the same ranges of which one reads
    what another writes under a condition, which vertical map fusion leaves as one kernel launch each."""

    def fusion(self, sdfg: SDFG, region: ControlFlowRegion, chain: list[ControlFlowBlock]) -> Fusion | None:
        work = [pair for block in chain for pair in block_items(block)]
        if not passes_conditional_writes(work):
            return None
        # Every map takes part, or one pair would pull unrelated maps into its kernel
        linked, rest = work[:1], work[1:]
        while rest:
            joining = [one for one in rest if any(passes_conditional_writes([one, other]) for other in linked)]
            if not joining:
                return None
            linked += joining
            rest = [one for one in rest if one not in joining]
        return fusable_chain(sdfg, region, chain)
