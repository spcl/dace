# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Sink the store of a running value into a scan that is read only at its last element."""

from typing import Any

from dace import SDFG, data, properties, symbolic
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.propagation import propagate_memlets_nested_sdfg, propagate_memlets_scope
from dace.sdfg.sdfg import InterstateEdge
from dace.sdfg.state import ConditionalBlock, LoopRegion, SDFGState, SymbolResolver
from dace.subsets import Range
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.canonicalize.lift_loop_carried_reduction import _copy_input_connector

#: Why the pass pins a loop: the recomputation of elementwise reads looks for it
PINNED_BY = (
    "the SinkLastOnlyScanStore pass, which moved its store into a scan read only at the last element to after the loop"
)


def _control_flow_reads(sdfg: SDFG) -> tuple[set[str], dict[str, list[tuple[Any, Range]]]]:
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
            for condition, _ in region.branches:
                if condition is not None:
                    names |= condition.get_free_symbols()
    return names, reads


def _assigned_symbols(sdfg: SDFG) -> set[str]:
    """Symbols assigned on an interstate edge or bound by a loop of ``sdfg``."""
    names: set[str] = set()
    for edge in sdfg.all_interstate_edges():
        names |= set(edge.data.assignments)
    for region in sdfg.all_control_flow_regions():
        if isinstance(region, LoopRegion) and region.loop_variable:
            names.add(region.loop_variable)
    return names


def _same_subset(a: Range, b: Range) -> bool:
    if a == b:
        return True
    if len(a) != len(b):
        return False
    return all(
        all(symbolic.equal(x, y, is_length=False) is True for x, y in zip(ra, rb)) for ra, rb in zip(a.ranges, b.ranges)
    )


def _store_source(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> nodes.AccessNode | None:
    """The one-element access node the store ``edge`` copies, directly or through a copy tasklet."""
    src = edge.src
    if isinstance(src, nodes.Tasklet):
        if src.has_side_effects(state.sdfg):
            return None
        conn = _copy_input_connector(src)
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


def _last_subset(subset: Range | None, loop_var: str, end, allow_independent: bool = False) -> Range | None:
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
class SinkLastOnlyScanStore(ppl.Pass):
    """Replace a loop's stores into a scan read only at its last element by one store after it; pin the loop."""

    CATEGORY: str = "Optimization Preparation"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.States | ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, _pipeline_results: dict[str, Any]) -> int | None:
        count = 0
        for g in sdfg.all_sdfgs_recursive():
            loops = [r for r in g.all_control_flow_regions() if isinstance(r, LoopRegion)]
            if loops:
                count += self._apply_sdfg(g, loops)
        return count or None

    def nested_parent(self, sdfg: SDFG, child_name: str) -> dict[str, Any] | None:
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
        parent_accesses = [
            (state, node) for state in parent_sdfg.states() for node in state.data_nodes() if node.data == parent_name
        ]
        named, edge_reads = _control_flow_reads(parent_sdfg)
        return {
            "sdfg": parent_sdfg,
            "state": parent_state,
            "node": nested,
            "name": parent_name,
            "accesses": parent_accesses,
            "named": named,
            "edge_reads": edge_reads,
            "assigned": _assigned_symbols(parent_sdfg),
        }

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

    def _apply_sdfg(self, sdfg: SDFG, loops: list[LoopRegion]) -> int:
        accesses: dict[str, list[tuple[SDFGState, nodes.AccessNode]]] = {}
        nested_parents = {}
        for state in sdfg.states():
            for node in state.data_nodes():
                desc = sdfg.arrays[node.data]
                if type(desc) is not data.Array:
                    continue
                if desc.transient:
                    accesses.setdefault(node.data, []).append((state, node))
                    continue
                parent = self.nested_parent(sdfg, node.data)
                if parent is not None:
                    accesses.setdefault(node.data, []).append((state, node))
                    nested_parents[node.data] = parent
        if not accesses:
            return 0
        named, edge_reads = _control_flow_reads(sdfg)
        assigned = _assigned_symbols(sdfg)
        count = 0
        for loop in loops:
            count += self._apply_loop(sdfg, loop, accesses, named, edge_reads, assigned, nested_parents)
        return count

    def _apply_loop(self, sdfg, loop, accesses, named, edge_reads, assigned, nested_parents) -> int:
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
                    last = _last_subset(subset, loop_var, end, allow_independent=parent is not None)
                acc = _store_source(state, edge) if last is not None else None
                if acc is None or not self._scan_ok(sdfg, node, last, loop_states, accesses[node.data]):
                    continue
                if any(r in loop_regions or not _same_subset(sub, last) for r, sub in edge_reads.get(node.data, ())):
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
                        or not self._scan_ok(
                            parent["sdfg"],
                            node,
                            outer_last,
                            set(),
                            parent["accesses"],
                            data_name=parent["name"],
                        )
                        or any(
                            not _same_subset(subset, outer_last)
                            for region, subset in parent["edge_reads"].get(parent["name"], ())
                        )
                    ):
                        continue
                if not self._acc_final(state, acc, loop_states):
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
    def _scan_ok(sdfg, store_node, last, loop_states, scan_accesses, data_name=None) -> bool:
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
                if read is None or not _same_subset(read, last):
                    return False
        return True

    @staticmethod
    def _acc_final(store_state, acc, loop_states) -> bool:
        """``acc`` is written in the loop only in ``store_state``, and not downstream of the store's read."""
        downstream = set(store_state.bfs_nodes(acc)) - {acc}
        for state in loop_states:
            for node in state.data_nodes():
                if node.data != acc.data or state.in_degree(node) == 0:
                    continue
                if state is not store_state or node in downstream:
                    return False
        return True

    def report(self, pass_retval: int) -> str:
        return f"Sank {pass_retval} store(s) into scans read only at their last element."
