# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Where each state wants its containers: on the host or on the device."""

from typing import NamedTuple

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import data
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg import utils as sdutil
from dace.transformation.passes.memlet_access_policies.helpers import enclosing_loops


class Wants(NamedTuple):
    """The containers a state needs on the device and on the host; they never overlap."""

    gpu: OrderedSet[str]
    cpu: OrderedSet[str]


class Locations:
    """The wants of the states of one SDFG: kernels want what they access on the device, host code on the host."""

    def __init__(self, sdfg: SDFG) -> None:
        self.sdfg: SDFG = sdfg

    def of_state(self, state: SDFGState) -> Wants:
        wants = Wants(OrderedSet(), OrderedSet())
        for node in state.scope_children()[None]:
            side = wants.gpu if helpers.is_kernel(node) else wants.cpu
            if isinstance(node, (nodes.MapEntry, nodes.LibraryNode)):
                side.update(self.used_by_kernel(state, node))
            elif isinstance(node, nodes.Tasklet):
                side.update(self.used_by_node(state, node))
            elif not isinstance(node, (nodes.MapExit, nodes.AccessNode)):
                raise NotImplementedError(f"cannot offload {node} in state {state}: a {type(node).__name__}")
        for entry in state.scope_children()[None]:
            if isinstance(entry, nodes.MapEntry):
                wants.cpu.update(self.read_for_range(state, entry) - wants.gpu)
        if wants.gpu & wants.cpu:
            raise RuntimeError(
                f"state {state} uses {list(wants.gpu & wants.cpu)} on the host and in a kernel: "
                "run OffloadToGPU right after PrepareForOffloading"
            )
        return wants

    def used_by_node(self, state: SDFGState, node: nodes.Node) -> OrderedSet[str]:
        names = OrderedSet(edge.data.data for edge in state.all_edges(node) if not edge.data.is_empty())
        arrays = OrderedSet(name for name in names if helpers.is_array(name, self.sdfg))
        for downstream in (False, True):
            arrays |= get_data_used_by_access_nodes(self.sdfg, state, node, downstream)
        return arrays

    def used_by_kernel(self, state: SDFGState, entry: nodes.MapEntry | nodes.LibraryNode) -> OrderedSet[str]:
        """The arrays that a library node or the scope of a map accesses."""
        if isinstance(entry, nodes.LibraryNode):
            return self.used_by_node(state, entry)
        used = get_data_used_by_access_nodes(self.sdfg, state, entry, downstream=False)
        used |= get_data_used_by_access_nodes(self.sdfg, state, state.exit_node(entry), downstream=True)
        for node in state.scope_subgraph(entry, include_entry=False, include_exit=False).data_nodes():
            used |= get_data_used_by_access_nodes(self.sdfg, state, node, downstream=True)
        return used - self.read_for_range(state, entry)

    def read_for_range(self, state: SDFGState, entry: nodes.MapEntry) -> OrderedSet[str]:
        """The arrays that ``state`` reads for the range of ``entry`` alone, which the host evaluates."""
        return OrderedSet(
            edge.data.data
            for edge in sdutil.dynamic_map_inputs(state, entry)
            if helpers.is_array(edge.data.data, self.sdfg)
            and [node for node in state.data_nodes() if node.data == edge.data.data] == [edge.src]
            and state.in_degree(edge.src) == 0
            and all(
                read.dst is entry and not (read.dst_conn or "").startswith("IN_") for read in state.out_edges(edge.src)
            )
        )

    def of_states(self) -> dict[SDFGState, Wants]:
        """The wants of every state. A copy in a loop runs on the device if one end is wanted there and no host code
        uses either: host memory between two arrays on the device would cost two transfers in every iteration."""
        wants = {state: self.of_state(state) for state in self.sdfg.states()}
        gpu = OrderedSet(name for state in wants.values() for name in state.gpu)
        cpu = OrderedSet(name for state in wants.values() for name in state.cpu)
        for region in self.sdfg.all_control_flow_regions():
            cpu |= helpers.interstate_reads(self.sdfg, region.edges()) | helpers.header_reads(self.sdfg, region)
        copies = [
            (state, names)
            for state in wants
            if enclosing_loops(state)
            for names in self.copied_pairs(state)
            if not names & cpu
        ]
        while found := next(
            ((state, names) for state, names in copies if names & gpu and names - wants[state].gpu), None
        ):
            state, names = found
            wants[state].gpu.update(names)
            gpu |= names
        return wants

    def copied_pairs(self, state: SDFGState) -> list[OrderedSet[str]]:
        """The two arrays of each copy of ``state`` outside every map, behind their views."""
        top_level = state.scope_children()[None]
        pairs = []
        for edge in state.edges():
            ends = (edge.src, edge.dst)
            if edge.data.is_empty() or not all(isinstance(n, nodes.AccessNode) and n in top_level for n in ends):
                continue
            names = OrderedSet((sdutil.get_last_view_node(state, node) or node).data for node in ends)
            if len(names) == 2 and all(helpers.is_array(name, self.sdfg) for name in names):
                pairs.append(names)
        return pairs


def get_data_used_by_access_nodes(sdfg: SDFG, state: SDFGState, node: nodes.Node, downstream: bool) -> OrderedSet[str]:
    """Arrays reachable from ``node`` through access nodes, along copies and ordering edges."""
    arrays: OrderedSet[str] = OrderedSet()
    visited: OrderedSet[nodes.Node] = OrderedSet()
    stack = [node]
    while stack:
        current = stack.pop()
        if current in visited:
            continue
        visited.add(current)
        children: list[nodes.Node] = []
        if isinstance(current, nodes.AccessNode):
            if helpers.is_array(current.data, sdfg):
                arrays.add(current.data)
            if isinstance(sdfg.arrays[current.data], data.View):
                origin = sdutil.get_last_view_node(state, current)
                children = [] if origin is None else [origin]
        neighbors = state.successors(current) if downstream else state.predecessors(current)
        children += [neighbor for neighbor in neighbors if isinstance(neighbor, nodes.AccessNode)]
        stack.extend(reversed(children))
    return arrays
