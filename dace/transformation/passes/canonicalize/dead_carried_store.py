# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Drop a loop-carried store that a LATER iteration overwrites before anyone reads it."""

from typing import Any, NamedTuple

import sympy

from dace import SDFG, data, graphlib, properties, symbolic
from dace.memlet import Memlet
from dace.ordered import OrderedSet
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.propagation import propagate_memlets_nested_sdfg, propagate_memlets_scope
from dace.sdfg.sdfg import InterstateEdge
from dace.sdfg.state import ConditionalBlock, LoopRegion, SDFGState, SymbolResolver
from dace.sdfg.tasklet_utils import copy_input_connector
from dace.subsets import Range, Subset
from dace.symbolic import as_basic, as_expr
from dace.transformation import pass_pipeline as ppl
from dace.transformation.interstate.loop_peeling import LoopPeeling
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.dead_dataflow_elimination import DeadDataflowElimination


class CarriedStore(NamedTuple):
    """A store whose value a later iteration overwrites unread."""

    name: str
    dead_edge: MultiConnectorEdge[Memlet]
    distance: int


def symbol_named(expr: sympy.Basic, name: str) -> sympy.Symbol | None:
    """The symbol OBJECT called ``name`` inside ``expr``, or ``None``."""
    return next((s for s in expr.free_symbols if str(s) == name), None)


def constant_offset_on_axis(subset: Subset, loop_var: str) -> tuple[int, int] | None:
    """``(axis, offset)`` for a subset that is the single point ``i + offset`` on exactly one axis and loop-invariant
    everywhere else, else ``None``."""
    found: tuple[int, int] | None = None
    for axis, (begin, end, step) in enumerate(subset.ndrange()):
        begin, end = symbolic.pystr_to_symbolic(begin), symbolic.pystr_to_symbolic(end)
        if (
            symbolic.simplify(as_expr(end) - as_expr(begin)) != 0
            or symbolic.simplify(as_expr(symbolic.pystr_to_symbolic(step)) - 1) != 0
        ):
            return None
        ivar = symbol_named(begin, loop_var)
        if ivar is None:
            continue  # loop-invariant index: fine on any axis, and not the carried one
        if found is not None:
            return None  # the loop variable steers two axes; the overlap is not a shift
        offset = symbolic.simplify(begin - ivar)
        if not as_basic(offset).is_Integer:
            return None
        found = (axis, int(as_expr(offset)))
    return found


def body_is_analyzable(loop: LoopRegion) -> list[SDFGState] | None:
    """The body as a straight-line chain of states, or ``None`` for anything this pass will not read."""
    blocks = list(loop.nodes())
    if not blocks or any(not isinstance(b, SDFGState) for b in blocks):
        return None
    for edge in loop.edges():
        if edge.data.assignments or not edge.data.is_unconditional():
            return None
    if any(loop.out_degree(b) > 1 or loop.in_degree(b) > 1 for b in blocks):
        return None
    order: list[SDFGState] = []
    node = loop.start_block
    seen = set()
    while node is not None and id(node) not in seen:
        seen.add(id(node))
        order.append(node)
        succ = list(loop.successors(node))
        node = succ[0] if succ else None
    if len(order) != len(blocks):
        return None  # not one chain
    if any(isinstance(n, nodes.NestedSDFG) for st in order for n in st.nodes()):
        return None
    return order


def find_killed_store(loop: LoopRegion, body: list[SDFGState], stride: int) -> tuple[SDFGState, CarriedStore] | None:
    """The one store the loop provably overwrites unread, with the state owning it, or ``None``."""
    ambiguous: set = set()
    stores: dict[str, list[tuple[SDFGState, Any, int, int]]] = {}
    for state in body:
        for node in state.nodes():
            if not isinstance(node, nodes.AccessNode):
                continue
            if state.sdfg.arrays[node.data].transient:
                ambiguous.add(node.data)
            for edge in state.in_edges(node):
                written = edge.data.get_dst_subset(edge, state)
                # Another output of the tasklet still needs it, which the drop could not keep valid.
                shared = isinstance(edge.src, nodes.Tasklet) and len(edge.src.out_connectors) > 1
                # A dynamic store may not happen, so it kills nothing.
                if edge.data.wcr is not None or edge.data.dynamic or written is None or shared:
                    ambiguous.add(node.data)
                    continue
                spot = constant_offset_on_axis(written, loop.loop_variable)
                if spot is None:
                    ambiguous.add(node.data)
                    continue
                stores.setdefault(node.data, []).append((state, edge, spot[0], spot[1]))

    for name, found in stores.items():
        if name in ambiguous or len(found) < 2:
            continue
        for dead_state, dead_edge, dead_axis, dead_off in found:
            for _, kill_edge, kill_axis, kill_off in found:
                if kill_edge is dead_edge or kill_axis != dead_axis or kill_off >= dead_off:
                    continue
                # The other axes name one element only if they are the same.
                dead_at, kill_at = dead_edge.data.subset.ranges, kill_edge.data.subset.ranges
                if any(a != b for d, (a, b) in enumerate(zip(dead_at, kill_at)) if d != dead_axis):
                    continue
                if (dead_off - kill_off) % stride != 0:
                    continue
                if not reads_are_clear(
                    body, dead_state, name, loop.loop_variable, dead_axis, kill_off, dead_off, dead_edge
                ):
                    continue
                return dead_state, CarriedStore(
                    name=name,
                    dead_edge=dead_edge,
                    distance=(dead_off - kill_off) // stride,
                )
    return None


def reads_are_clear(
    body: list[SDFGState],
    dead_state: SDFGState,
    name: str,
    loop_var: str,
    axis: int,
    kill_off: int,
    dead_off: int,
    dead_edge: MultiConnectorEdge[Memlet],
) -> bool:
    """No read of ``name`` observes the dead store -- in a later iteration, or in this one."""
    reads = read_offsets(body, name, loop_var)
    # A read at ``kill_off``: the kill READS the location it writes (``a[i] += ...``, lowered to an explicit
    # read/write rather than a WCR).
    if reads is None or any(
        spot[0] != axis or kill_off < spot[1] < dead_off or spot[1] == kill_off for *unused, spot in reads
    ):
        return False
    # A read at the dead store's OWN offset is only safe when it is that store's read-modify-write input
    for state, edge, spot in reads:
        if spot[1] != dead_off:
            continue
        order = body.index(state) - body.index(dead_state)
        # Strictly BEFORE the store, it reads what was there on entry.
        if order > 0 or order == 0 and not graphlib.has_path(state.nx, edge.dst, dead_edge.src):
            return False
    # Any later state reading the array at all is a read-after-write within the iteration.
    for state in body[body.index(dead_state) + 1 :]:
        if any(isinstance(n, nodes.AccessNode) and n.data == name and state.out_degree(n) > 0 for n in state.nodes()):
            return False
    return not any(
        isinstance(n, nodes.AccessNode) and n.data == name
        for n in dead_state.bfs_nodes(dead_edge.dst)
        if n is not dead_edge.dst
    )


def read_offsets(
    body: list[SDFGState], name: str, loop_var: str
) -> list[tuple[SDFGState, MultiConnectorEdge[Memlet], tuple[int, int]]] | None:
    """Every read of ``name`` in ``body`` with its ``(axis, offset)`` along ``loop_var``, or ``None`` if one has no
    constant offset."""
    reads = []
    for state in body:
        for node in state.nodes():
            if not isinstance(node, nodes.AccessNode) or node.data != name:
                continue
            for edge in state.out_edges(node):
                read = edge.data.get_src_subset(edge, state)
                spot = None if read is None else constant_offset_on_axis(read, loop_var)
                if spot is None:
                    return None
                reads.append((state, edge, spot))
    return reads


def drop_store(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> None:
    """Remove a write edge and everything that existed only to feed it."""
    producer = edge.src
    state.remove_edge(edge)
    frontier = [producer, edge.dst]
    while frontier:
        node = frontier.pop()
        if node not in state.nodes():
            continue
        if state.out_degree(node) > 0:
            continue
        if isinstance(node, nodes.AccessNode) and not state.sdfg.arrays[node.data].transient:
            if state.in_degree(node) > 0:
                continue  # a real store into a program argument -- not ours to remove
        elif not isinstance(node, (nodes.Tasklet, nodes.AccessNode)):
            continue
        for in_edge in list(state.in_edges(node)):
            state.remove_edge(in_edge)
            frontier.append(in_edge.src)
        state.remove_node(node)


#: Why the pass pins a loop: the recomputation of elementwise reads looks for it
PINNED_BY = "the last-only scan case of DeadCarriedStoreElimination, which moved its store into a scan read only at the last element to after the loop"


def control_flow_reads(sdfg: SDFG) -> tuple[set[str], dict[str, list[tuple[Any, Range]]]]:
    """Names in loop/branch code of ``sdfg`` (not nested SDFGs), and the array reads on its interstate edges with
    the region owning each edge."""
    names: set[str] = set()
    reads: dict[str, list[tuple[Any, Range]]] = {}
    for region in sdfg.all_control_flow_regions():
        for edge in region.edges():
            for memlet in edge.data.get_read_memlets(sdfg.arrays):
                reads.setdefault(memlet.data, []).append((region, memlet.subset))
        if isinstance(region, LoopRegion):
            for code in (region.loop_condition, region.init_statement, region.update_statement):
                if code is not None:
                    names |= code.get_free_symbols()
        elif isinstance(region, ConditionalBlock):
            for condition, unused in region.branches:
                if condition is not None:
                    names |= condition.get_free_symbols()
    return names, reads


def assigned_symbols(sdfg: SDFG) -> set[str]:
    """Symbols assigned on an interstate edge or bound by a loop of ``sdfg``."""
    names: set[str] = set()
    for edge in sdfg.all_interstate_edges():
        names |= set(edge.data.assignments)
    for region in sdfg.all_control_flow_regions():
        if isinstance(region, LoopRegion) and region.loop_variable:
            names.add(region.loop_variable)
    return names


def same_subset(a: Range, b: Range) -> bool:
    if a == b:
        return True
    if len(a) != len(b):
        return False
    return all(
        all(symbolic.equal(x, y, is_length=False) is True for x, y in zip(ra, rb)) for ra, rb in zip(a.ranges, b.ranges)
    )


def store_source(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> nodes.AccessNode | None:
    """The one-element access node the store ``edge`` copies, directly or through a copy tasklet."""
    src = edge.src
    if isinstance(src, nodes.Tasklet):
        if src.has_side_effects(state.sdfg):
            return None
        conn = copy_input_connector(src)
        if conn is None or state.in_degree(src) != 1 or state.out_degree(src) != 1:
            return None
        src_edge = state.in_edges(src)[0]
        if src_edge.dst_conn != conn:
            return None
        src = src_edge.src
    if not isinstance(src, nodes.AccessNode):
        return None
    desc = state.sdfg.arrays[src.data]
    if not isinstance(desc, (data.Scalar, data.Array)) or isinstance(desc, data.View) or desc.total_size != 1:
        return None
    return src


def last_subset(subset: Range | None, loop_var: str, end, allow_independent: bool = False) -> Range | None:
    """``subset`` with ``loop_var := end`` if it is a point indexed by ``loop_var + c`` (``c`` a number) in exactly one
    dimension."""
    # A memlet that names its source carries no destination subset
    if subset is None or subset.num_elements() != 1:
        return None
    axis = None
    offset = 0
    for k, (b, e, s) in enumerate(subset.ranges):
        free = set(symbolic.symlist(b))
        shift = symbolic.simplify(symbolic.pystr_to_symbolic(b) - symbolic.pystr_to_symbolic(loop_var))
        if free == {loop_var} and not shift.free_symbols:
            if axis is not None:
                return None
            axis, offset = k, shift
        elif free and not (allow_independent and loop_var not in free):
            return None
    if axis is None:
        return None
    ranges = list(subset.ranges)
    last = symbolic.simplify(symbolic.pystr_to_symbolic(end) + offset)
    ranges[axis] = (last, last, 1)
    return Range(ranges)


def perfect_nest(loop: LoopRegion) -> list[LoopRegion]:
    """``loop`` and every loop it holds alone, outermost first: a body of one block that is a loop nests deeper."""
    nest = [loop]
    while len(nest[-1].nodes()) == 1 and isinstance(nest[-1].nodes()[0], LoopRegion):
        nest.append(nest[-1].nodes()[0])
    return nest


def nest_last_subset(subset: Range | None, ends: dict[str, Any], assigned: set[str]) -> Range | None:
    """``subset`` at the nest's final iteration (every iterator at its end) if it is a point the iterators index and
    no symbol the program assigns moves."""
    if subset is None or subset.num_elements() != 1:
        return None
    free = {str(s) for bounds in subset.ranges for s in symbolic.symlist(bounds[0])}
    if not free & ends.keys() or (free - ends.keys()) & assigned:
        return None
    points = []
    for bounds in subset.ranges:
        index = symbolic.pystr_to_symbolic(bounds[0])
        # The iterators as the index holds them: a symbol's identity carries its dtype
        last = {s: symbolic.pystr_to_symbolic(ends[str(s)]) for s in index.free_symbols if str(s) in ends}
        point = symbolic.simplify(index.subs(last))
        points.append((point, point, 1))
    return Range(points)


@properties.make_properties
class DeadCarriedStoreElimination(ppl.Pass):
    """Drop the loop stores nothing observes, in two cases.

    Peel: a later iteration overwrites the store unread, so peel the tail iterations whose store survives and drop
    it from the rest. Sink: a scan read only at its last element (``cp2k_density_matrix_trs4``) holds dead carried
    stores for every element but the last, so one store after the loop replaces the loop's stores and the loop is
    pinned.
    """

    CATEGORY: str = "Optimization Preparation"

    max_peel = properties.Property(
        dtype=int,
        default=4,
        desc=(
            "Largest kill distance to act on. The peel costs one copy of the body per iteration, "
            "so a far-reaching kill would trade a store for more code than it saves; it also "
            "bounds the assumption that the loop runs more times than it peels."
        ),
    )

    peel = properties.Property(dtype=bool, default=True, desc="Run the peel case.")
    sink = properties.Property(dtype=bool, default=True, desc="Run the last-only scan case.")

    def __init__(self, peel: bool = True, sink: bool = True) -> None:
        """``peel`` and ``sink`` select the cases; the pipeline runs the sink case alone before and after fusion."""
        super().__init__()
        self.peel = peel
        self.sink = sink

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.States | ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, _pipeline_results: dict[str, Any]) -> int | None:
        count = 0
        if self.peel:
            count += self.drop_overwritten(sdfg)
        if self.sink:
            for g in sdfg.all_sdfgs_recursive():
                loops = [r for r in g.all_control_flow_regions() if isinstance(r, LoopRegion)]
                if loops:
                    count += self.apply_sdfg(g, loops)
        return count or None

    def drop_overwritten(self, sdfg: SDFG) -> int:
        count = 0
        for loop in [
            b
            for b in sdfg.all_control_flow_regions(recursive=True)  # enters nested SDFGs: every loop once
            if isinstance(b, LoopRegion)
        ]:
            stride = loop_analysis.get_loop_stride(loop)
            if stride is None or not symbolic.pystr_to_symbolic(stride).is_Integer:
                continue
            stride = int(as_expr(symbolic.pystr_to_symbolic(stride)))
            # A descending loop kills FORWARD; the tail peel anchors on the loop end, an iterate only at stride one.
            if stride != 1 or loop.inverted:
                continue
            body = body_is_analyzable(loop)
            if body is None:
                continue
            match = find_killed_store(loop, body, stride)
            if match is None or not 1 <= match[1].distance <= int(self.max_peel):
                continue
            # Peel FIRST: the tail iterations keep the store, and if the peel refuses (an
            # infeasible or too-short loop) nothing has been removed yet.
            try:
                LoopPeeling().apply_to(
                    sdfg=loop.sdfg,
                    loop=loop,
                    verify=False,
                    options={"count": match[1].distance, "begin": False, "guarded": True},
                )
            except Exception:  # noqa: BLE001 -- an unpeelable loop keeps its store
                continue
            # ``apply_to`` rewrites the region in place, so re-find the store in what remains
            # rather than trusting an edge handle the peel may have replaced.
            body = body_is_analyzable(loop)
            if body is None:
                continue
            again = find_killed_store(loop, body, stride)
            if again is None:
                continue
            drop_store(again[0], again[1].dead_edge)
            count += 1
        if count:
            # The store's operands are computed into TRANSIENTS, often several states upstream (``a_slice``,
            # ``a_slice_times_d_slice``), and that chain still reads ``a[i + 1]`` while the loop writes ``a[i]`` -- a
            # loop-carried dependence that keeps LoopToMap away from a loop which no longer has one.

            ppl.Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
        return count

    def report(self, pass_retval: int) -> str:
        return f"Dropped or sank {pass_retval} loop-carried store(s)."

    def nested_parent(self, sdfg: SDFG, child_name: str, flow: dict[int, tuple[Any, ...]]) -> dict[str, Any] | None:
        parent_state = sdfg.parent
        nested = sdfg.parent_nsdfg_node
        if parent_state is None or nested is None or child_name not in nested.out_connectors:
            return None
        parent_sdfg = sdfg.parent_sdfg
        outputs = [
            edge for edge in parent_state.out_edges(nested) if edge.src_conn == child_name and not edge.data.is_empty()
        ]
        if len(outputs) != 1:
            return None
        path = parent_state.memlet_path(outputs[0])
        outer = path[-1].dst
        if not isinstance(outer, nodes.AccessNode):
            return None
        parent_name = outer.data
        if any(
            edge.data.data != parent_name or edge.data.other_subset is not None
            for edge in path
            if not edge.data.is_empty()
        ):
            return None
        child_desc = sdfg.arrays[child_name]
        parent_desc = parent_sdfg.arrays[parent_name]
        if not parent_desc.transient or type(parent_desc) is not data.Array:
            return None
        replacements = symbolic.symbol_replacements(nested.symbol_mapping)
        child_shape = [symbolic.replace_symbols(extent, replacements) for extent in child_desc.shape]
        if len(child_shape) != len(parent_desc.shape) or any(
            symbolic.equal(a, b) is not True for a, b in zip(child_shape, parent_desc.shape)
        ):
            return None
        if id(parent_sdfg) not in flow:
            parent_accesses: dict[str, list[tuple[SDFGState, nodes.AccessNode]]] = {}
            for state in parent_sdfg.states():
                for node in state.data_nodes():
                    parent_accesses.setdefault(node.data, []).append((state, node))
            flow[id(parent_sdfg)] = (parent_accesses, *control_flow_reads(parent_sdfg), assigned_symbols(parent_sdfg))
        parent_accesses, named, edge_reads, assigned = flow[id(parent_sdfg)]
        return {
            "sdfg": parent_sdfg,
            "state": parent_state,
            "node": nested,
            "name": parent_name,
            "accesses": parent_accesses.get(parent_name, []),
            "named": named,
            "edge_reads": edge_reads,
            "assigned": assigned,
        }

    def stored_accesses(
        self, sdfg: SDFG
    ) -> tuple[dict[str, list[tuple[SDFGState, nodes.AccessNode]]], dict[str, dict[str, Any]]]:
        """Accesses of every transient array and of every output of ``sdfg`` that a parent transient receives, with
        the parent facts of each such output. The parent analysis runs once per array and once per parent SDFG."""
        accesses: dict[str, list[tuple[SDFGState, nodes.AccessNode]]] = {}
        nested_parents: dict[str, dict[str, Any]] = {}
        rejected: OrderedSet[str] = OrderedSet()
        flow: dict[int, tuple[Any, ...]] = {}
        for state in sdfg.states():
            for node in state.data_nodes():
                desc = sdfg.arrays[node.data]
                if type(desc) is not data.Array:
                    continue
                if not desc.transient and node.data not in nested_parents:
                    if node.data in rejected:
                        continue
                    parent = self.nested_parent(sdfg, node.data, flow)
                    if parent is None:
                        rejected.add(node.data)
                        continue
                    nested_parents[node.data] = parent
                accesses.setdefault(node.data, []).append((state, node))
        return accesses, nested_parents

    @staticmethod
    def independent_last_subset(sdfg: SDFG, last: Range, scan_axis: int) -> Range | None:
        parent_state = sdfg.parent
        entry = parent_state.entry_node(sdfg.parent_nsdfg_node)
        map_ranges = {}
        while entry is not None:
            if not isinstance(entry, nodes.MapEntry):
                return None
            for param, bounds in zip(entry.map.params, entry.map.range):
                if param in map_ranges:
                    return None
                map_ranges[param] = bounds
            entry = parent_state.entry_node(entry)
        if not map_ranges:
            return None
        parameters = set(map_ranges)
        ranges = list(last.ranges)
        used = False
        for axis, bounds in enumerate(ranges):
            if axis == scan_axis:
                continue
            free = set(symbolic.symlist(bounds))
            independent = free & parameters
            if not independent:
                continue
            begin, end, stride = bounds
            if len(free) != 1 or len(independent) != 1:
                return None
            if symbolic.equal(begin, end, is_length=False) is not True or symbolic.equal(stride, 1) is not True:
                return None
            param = next(iter(independent))
            replacement = map_ranges[param]
            if set(symbolic.symlist(replacement)) & parameters:
                return None
            ranges[axis] = replacement
            used = True
        return Range(ranges) if used else None

    def apply_sdfg(self, sdfg: SDFG, loops: list[LoopRegion]) -> int:
        accesses, nested_parents = self.stored_accesses(sdfg)
        if not accesses:
            return 0
        named, edge_reads = control_flow_reads(sdfg)
        assigned = assigned_symbols(sdfg)
        count = 0
        for loop in loops:
            count += self.apply_loop(sdfg, loop, accesses, named, edge_reads, assigned, nested_parents)
        return count

    def apply_loop(self, sdfg, loop, accesses, named, edge_reads, assigned, nested_parents) -> int:
        # A perfect nest is one scan: its final iteration (every iterator at its end) writes the last element
        nest = perfect_nest(loop)
        ends: dict[str, Any] = {}
        for level in nest:
            if not level.loop_variable or loop_analysis.loop_jumps(level):
                return 0
            init, stride, end = (
                loop_analysis.get_init_assignment(level),
                loop_analysis.get_loop_stride(level),
                loop_analysis.get_loop_end(level),
            )
            if init is None or stride is None or end is None:
                return 0
            if (
                symbolic.equal(init, 0, is_length=False) is not True
                or symbolic.equal(stride, 1, is_length=False) is not True
            ):
                return 0
            if set(symbolic.symlist(end)) & (assigned | ends.keys()):
                return 0
            ends[level.loop_variable] = end
        loop_var, end = loop.loop_variable, ends[loop.loop_variable]
        loop_states = set(loop.states())
        loop_regions = set(loop.all_control_flow_regions())
        parents = {}
        stores = []  # (state, store edge, acc node, last subset)
        for state in nest[-1].nodes():
            if not isinstance(state, SDFGState):
                continue
            for node in state.data_nodes():
                if node.data not in accesses or node.data in named or state.in_degree(node) != 1:
                    continue
                edge = state.in_edges(node)[0]
                if edge.data.wcr is not None or edge.data.data is None:
                    continue
                parent = nested_parents.get(node.data)
                if parent is not None and len(nest) > 1:
                    continue
                subset = edge.data.get_dst_subset(edge, state)
                if len(nest) > 1:
                    last = nest_last_subset(subset, ends, assigned)
                else:
                    last = last_subset(subset, loop_var, end, allow_independent=parent is not None)
                acc = store_source(state, edge) if last is not None else None
                if acc is None or not self.scan_ok(sdfg, node, last, loop_states, accesses[node.data]):
                    continue
                # A store nobody reads is dead, not a scan: sinking it would pin the loop sequential for nothing
                if parent is None and node.data not in edge_reads and not self.read_anywhere(accesses[node.data]):
                    continue
                if any(r in loop_regions or not same_subset(sub, last) for r, sub in edge_reads.get(node.data, ())):
                    continue
                if parent is not None:
                    scan_axis = next(
                        axis for axis, bounds in enumerate(subset.ranges) if loop_var in symbolic.symlist(bounds)
                    )
                    replacements = symbolic.symbol_replacements(parent["node"].symbol_mapping)
                    parent_end = symbolic.replace_symbols(symbolic.pystr_to_symbolic(end), replacements)
                    mapped_last = Range(
                        [
                            tuple(symbolic.replace_symbols(bound, replacements) for bound in bounds)
                            for bounds in last.ranges
                        ]
                    )
                    outer_last = self.independent_last_subset(sdfg, mapped_last, scan_axis)
                    if (
                        outer_last is None
                        or parent["name"] in parent["named"]
                        or set(symbolic.symlist(parent_end)) & parent["assigned"]
                        or not self.scan_ok(
                            parent["sdfg"],
                            node,
                            outer_last,
                            set(),
                            parent["accesses"],
                            data_name=parent["name"],
                        )
                        or any(
                            not same_subset(subset, outer_last)
                            for region, subset in parent["edge_reads"].get(parent["name"], ())
                        )
                    ):
                        continue
                if not self.acc_final(state, acc, loop_states):
                    continue
                if parent is not None:
                    parents[parent["state"]] = (parent["sdfg"], parent["node"])
                stores.append((state, edge, acc, last))
        if not stores:
            return 0
        # Every level runs at least once, or no iteration stored and the scan keeps what it held
        empty = [symbolic.symstr(e) for e in ends.values() if symbolic.simplify(e).is_nonnegative is not True]
        exit_edge = None
        if empty:
            exits = list(loop.parent_graph.out_edges(loop))
            if exits:
                if len(exits) != 1 or not exits[0].data.is_unconditional():
                    return 0
                exit_edge = exits[0]
        for level in nest:
            level.pinned_sequential = True
            level.pinned_by = PINNED_BY
        runs = " and ".join(f"(({e}) >= 0)" for e in empty)
        condition = properties.CodeBlock(runs) if empty else None
        after = loop.parent_graph.add_state_after(loop, label=f"{loop.label}_last", condition=condition)
        if exit_edge is not None:
            bypass = properties.CodeBlock(f"not ({runs})")
            # Both paths meet before the exit edge, so its assignments (cp2k trs4 reads its traces there) run once
            join = loop.parent_graph.add_state_after(after, label=f"{loop.label}_join")
            loop.parent_graph.add_edge(loop, join, InterstateEdge(condition=bypass))
        after.executions = 1
        after.dynamic_executions = False
        for state, edge, acc, last in stores:
            scan = edge.dst
            if isinstance(edge.src, nodes.Tasklet):
                tasklet = edge.src
                state.remove_node(tasklet)
            else:
                state.remove_edge(edge)
            for node in (scan, acc):
                if state.degree(node) == 0:
                    state.remove_node(node)
            src = after.add_read(acc.data)
            dst = after.add_write(scan.data)
            after.add_nedge(
                src, dst, Memlet(data=scan.data, subset=last, other_subset=Range.from_array(sdfg.arrays[acc.data]))
            )
            accesses[scan.data] = [(s, n) for s, n in accesses[scan.data] if n is not scan] + [(after, dst)]
        for parent_state, (parent_sdfg, nested) in parents.items():
            symbols = SymbolResolver()
            propagate_memlets_nested_sdfg(parent_sdfg, parent_state, nested, symbols)
            propagate_memlets_scope(parent_sdfg, parent_state, parent_state.scope_leaves(), symbols=symbols)
        return len(stores)

    @staticmethod
    def read_anywhere(scan_accesses: list[tuple[SDFGState, nodes.AccessNode]]) -> bool:
        """Whether any access node of the container has a non-empty out edge (a read)."""
        return any(not out.data.is_empty() for state, node in scan_accesses for out in state.out_edges(node))

    @staticmethod
    def scan_ok(sdfg, store_node, last, loop_states, scan_accesses, data_name=None) -> bool:
        """``scan`` is written in the loop only by the store and read only outside it, at ``last``."""
        desc = sdfg.arrays[data_name or store_node.data]
        if any(symbolic.equal(o, 0, is_length=False) is not True for o in desc.offset):
            return False
        for state, node in scan_accesses:
            in_loop = state in loop_states
            if in_loop and node is not store_node and state.in_degree(node) > 0:
                return False
            for out in state.out_edges(node):
                if out.data.is_empty():
                    continue
                if in_loop:
                    return False
                read = out.data.get_src_subset(out, state)
                if read is None or not same_subset(read, last):
                    return False
        return True

    @staticmethod
    def acc_final(store_state, acc, loop_states) -> bool:
        """``acc`` is written in the loop only in ``store_state``, and not downstream of the store's read."""
        downstream = set(store_state.bfs_nodes(acc)) - {acc}
        for state in loop_states:
            for node in state.data_nodes():
                if node.data != acc.data or state.in_degree(node) == 0:
                    continue
                if state is not store_state or node in downstream:
                    return False
        return True
