# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Finds out which containers each state needs on the host and on the device."""

from typing import NamedTuple

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import data
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg import utils as sdutil
from dace.transformation.passes.memlet_access_policies.helpers import enclosing_loops


class Wants(NamedTuple):
    """The containers that a state needs on the device and on the host. No container is in both sets."""

    gpu: OrderedSet[str]
    cpu: OrderedSet[str]

    def sides(self) -> dict[str, bool]:
        """The side of each container: True for the device, False for the host."""
        return {**dict.fromkeys(self.gpu, True), **dict.fromkeys(self.cpu, False)}


class Locations:
    """Finds the containers that each state of one SDFG needs on each side."""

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
            elif not isinstance(node, nodes.AccessNode):
                raise NotImplementedError(f"cannot offload the {type(node).__name__} {node} in state {state}")
        if wants.gpu & wants.cpu:
            raise RuntimeError(
                f"state {state} uses {list(wants.gpu & wants.cpu)} on the host and in a kernel: "
                "run OffloadToGPU right after PrepareForOffloading"
            )
        return wants

    def used_by_node(self, state: SDFGState, node: nodes.Node) -> OrderedSet[str]:
        return get_data_used_by_access_nodes(self.sdfg, state, node, downstream=False) | get_data_used_by_access_nodes(
            self.sdfg, state, node, downstream=True
        )

    def used_by_kernel(self, state: SDFGState, entry: nodes.MapEntry | nodes.LibraryNode) -> OrderedSet[str]:
        """The arrays that a library node or the scope of a map accesses."""
        if isinstance(entry, nodes.LibraryNode):
            return self.used_by_node(state, entry)
        used = get_data_used_by_access_nodes(self.sdfg, state, entry, downstream=False)
        used |= get_data_used_by_access_nodes(self.sdfg, state, state.exit_node(entry), downstream=True)
        for node in state.scope_subgraph(entry, include_entry=False, include_exit=False).data_nodes():
            used |= get_data_used_by_access_nodes(self.sdfg, state, node, downstream=True)
        return used

    def of_states(self) -> dict[SDFGState, Wants]:
        """The containers that every state needs on each side.

        A copy in a loop runs on the device if a kernel uses one of its arrays and host code uses neither. On the host,
        it would need two transfers in every iteration.

        The host launches the kernels, so an array that only gives their ranges stays there.
        """
        wants = {state: self.of_state(state) for state in self.sdfg.states()}
        ranges = {state: self.only_in_kernel_ranges(state) for state in wants}
        in_kernels = OrderedSet(name for state, needed in wants.items() for name in needed.gpu - ranges[state])
        for state, names in ranges.items():
            for name in names - in_kernels:
                wants[state].gpu.remove(name)
                wants[state].cpu.add(name)
        gpu = OrderedSet(name for state in wants.values() for name in state.gpu)
        cpu = OrderedSet(name for state in wants.values() for name in state.cpu)
        cpu |= helpers.control_flow_reads(self.sdfg)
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

    def only_in_kernel_ranges(self, state: SDFGState) -> OrderedSet[str]:
        """The arrays in host memory that ``state`` only uses for the ranges of its kernels."""
        ranges = OrderedSet(
            edge
            for kernel in helpers.kernels_of(state)
            if isinstance(kernel, nodes.MapEntry)
            for edge in sdutil.dynamic_map_inputs(state, kernel)
        )
        names = OrderedSet(edge.data.data for edge in ranges if helpers.is_array(edge.data.data, self.sdfg))
        others = OrderedSet(
            node.data for node in state.data_nodes() if any(edge not in ranges for edge in state.all_edges(node))
        )
        return OrderedSet(name for name in names - others if not helpers.is_array_stored_on_GPU(self.sdfg, name))

    def copied_pairs(self, state: SDFGState) -> list[OrderedSet[str]]:
        """The two arrays of each copy outside every map. A view counts as its container."""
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
    """The arrays that ``node`` reaches through access nodes alone. Follows copies and empty memlets."""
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
