# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""On which side of the machine each state, region and nested SDFG wants its containers."""

from ordered_set import OrderedSet

from dace import data, dtypes
from dace.sdfg import SDFG, nodes
from dace.sdfg.state import (
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    ReturnBlock,
    SDFGState,
)
from dace.sdfg.utils import get_all_view_nodes
from dace.transformation.passes.offloading.entry_copies import EntryCopies
from dace.transformation.passes.offloading.host_code import HostCode
from dace.transformation.passes.offloading.host_maps import holds_fallback_loop
from dace.transformation.passes.offloading.offloading_helpers import (
    get_data_used_by_access_nodes,
    has_GPU_schedule,
    is_array,
    is_length1_array,
    is_scalar,
    is_stream,
    is_view,
)
from dace.transformation.passes.offloading.paths import in_sequential_specialization_arm
from dace.transformation.passes.offloading.placement import header_reads
from dace.transformation.passes.offloading.taskloop import is_device_work


class Locations:
    """The wants of the parts of one SDFG, each as ``(device, host)``.

    A state that wants a container on both sides is *hybrid*: it is recorded in ``hybrid_states`` and wants all of them
    on the device, where wrapping its host code in size-1 maps puts them.
    """

    def __init__(self, host_code: HostCode, entry_copies: EntryCopies) -> None:
        self.host_code: HostCode = host_code
        self.entry_copies: EntryCopies = entry_copies
        self.hybrid_states: OrderedSet[SDFGState] = OrderedSet()
        self.host_only_loops: dict[LoopRegion, bool] = {}

    def of_map(self, sdfg: SDFG, state: SDFGState, map_entry: nodes.MapEntry):
        """Find arrays accessed by a map and classify them as GPU or CPU.

        Arrays are GPU only when any enclosing parent map is GPU-scheduled; otherwise CPU. Returns
        ``(gpu_set, cpu_set)``.
        """

        # helper to validate data and add it to correct set
        def add_data(
            data_name: str, gpu_set: OrderedSet[str], cpu_set: OrderedSet[str], is_gpu: bool, host_level: bool = False
        ) -> None:
            # A launcher staging on the host for a kernel is a hybrid state, not an error.
            if data_name in gpu_set and not is_gpu and not host_level:
                raise RuntimeError(
                    f"GPU->CPU inside a map ({data_name}): an inner sequential map still runs as a kernel, so "
                    "data under a GPU map has to stay on the GPU"
                )
            (gpu_set if is_gpu else cpu_set).add(data_name)

        # main work horse, can recurse to nested maps
        def visit_map(
            sdfg: SDFG,
            state: SDFGState,
            map_entry: nodes.MapEntry,
            gpu_set: OrderedSet[str],
            cpu_set: OrderedSet[str],
            is_gpu: bool,
            host_level: bool = True,
        ):
            is_gpu = is_gpu or map_entry.map.schedule in dtypes.GPU_SCHEDULES  # TODO Q: how not to hardcode?
            # A host map launches the kernels under it as a taskloop does, so its body says where its data lives
            launcher = map_entry in self.host_code.taskloops or map_entry in self.host_code.host_maps
            host_level = host_level and launcher

            # get all nodes within this map's scope
            map_nodes = [n for n, parent in self.host_code.scopes[state].items() if parent is map_entry]

            # input & output nodes
            input_and_output = get_data_used_by_access_nodes(
                sdfg, state, map_entry, downstream=False
            ) | get_data_used_by_access_nodes(sdfg, state, state.exit_node(map_entry), downstream=True)
            if launcher:
                pass  # transparent for now, resolved below once the body has spoken
            elif is_gpu:
                gpu_set |= input_and_output
            else:
                cpu_set |= input_and_output

            # internal nodes
            for node in map_nodes:
                if isinstance(node, nodes.MapEntry):  # recurse on inner map
                    visit_map(sdfg, state, node, gpu_set, cpu_set, is_gpu, host_level)

                elif isinstance(node, nodes.AccessNode):  # find accessed arrays -> add
                    # Staging between a launcher and a kernel says nothing about where data belongs.
                    if not host_level:
                        for name in get_data_used_by_access_nodes(sdfg, state, node, downstream=True):
                            add_data(name, gpu_set, cpu_set, is_gpu, host_level)

                elif isinstance(node, nodes.Tasklet):  # find accessed arrays -> add
                    for name in get_arrays_used_by_node(sdfg, state, node):
                        add_data(name, gpu_set, cpu_set, is_gpu, host_level)

                elif isinstance(node, nodes.LibraryNode):
                    # Launched from the host, reading device memory: the schedule around it says nothing.
                    on_gpu = is_gpu or has_GPU_schedule(node)
                    # Host pins matter only to host-issued calls; inside a kernel the expansion is device code.
                    host_side = (
                        OrderedSet()
                        if is_gpu
                        else (host_pinned_arrays(sdfg, state, node) | host_preferred_arrays(sdfg, state, node))
                    )
                    for name in get_arrays_used_by_node(sdfg, state, node):
                        add_data(name, gpu_set, cpu_set, on_gpu and name not in host_side, host_level)

                elif isinstance(node, nodes.NestedSDFG):
                    if is_gpu:
                        pass  # inside a kernel everything below is on the device already
                    else:
                        g, c = self.of_nested_sdfg(sdfg, state, node)
                        gpu_set |= g
                        cpu_set |= c

                elif isinstance(node, nodes.MapExit):
                    pass

                else:
                    raise RuntimeError(
                        f"unhandled node {node.label} of type {type(node).__name__} inside map "
                        f"{map_entry} in state {state}"
                    )

            if launcher:
                # Unclaimed by the body means device data, or every iteration pays for a copy of it. A callback claims
                # its data also where the edge of its Python state keeps it out of the map's scope.
                gpu_set |= input_and_output - cpu_set - callback_arrays(self.host_code, sdfg, state)

        # function body, calls recursive helper
        gpu_set: OrderedSet[str] = OrderedSet()
        cpu_set: OrderedSet[str] = OrderedSet()
        visit_map(sdfg, state, map_entry, gpu_set, cpu_set, False)
        return gpu_set, cpu_set

    def of_nested_sdfg(
        self, sdfg: SDFG, state: SDFGState, node: nodes.NestedSDFG
    ) -> tuple[OrderedSet[str], OrderedSet[str]]:
        """Where a nested SDFG wants its bound arrays, in the OUTER SDFG's names."""
        # Its hybrid states are resolved when the body is offloaded; wrapping them needs that SDFG.
        outer_hybrid = self.hybrid_states
        self.hybrid_states = OrderedSet()
        inner_gpu, inner_cpu = self.of_region(node.sdfg, node.sdfg)
        self.hybrid_states = outer_hybrid

        gpu_set: OrderedSet[str] = OrderedSet()
        cpu_set: OrderedSet[str] = OrderedSet()
        for edge in state.in_edges(node) + state.out_edges(node):
            if edge.data is None or edge.data.is_empty():
                continue
            connector = edge.dst_conn if edge.dst is node else edge.src_conn
            name = edge.data.data
            if connector is None or name not in sdfg.arrays:
                continue
            # A view bound to the body places its aliased array; a view itself has no storage.
            if is_view(name, sdfg) and edge.dst is node and isinstance(edge.src, nodes.AccessNode):
                names = get_data_used_by_access_nodes(sdfg, state, edge.src, downstream=False)
            elif is_view(name, sdfg) and edge.src is node and isinstance(edge.dst, nodes.AccessNode):
                names = get_data_used_by_access_nodes(sdfg, state, edge.dst, downstream=True)
            elif is_array(name, sdfg):
                names = OrderedSet([name])
            else:
                continue
            if connector in inner_gpu:
                gpu_set |= names
            elif connector in inner_cpu:
                cpu_set |= names
        return gpu_set, cpu_set

    def of_state(self, sdfg: SDFG, state: SDFGState) -> tuple[OrderedSet[str], OrderedSet[str]]:
        # Top-level nodes: maps recurse over everything inside, nested control flow recurses, other scopes are CPU.
        gpu_set: OrderedSet[str] = OrderedSet()
        cpu_set: OrderedSet[str] = OrderedSet()

        # The analysis phase never mutates, so the scope map cached for this round is the current one.
        top_level_nodes = self.host_code.scope_children[state][None]
        #: What a bare host tasklet touches, which is the one host use a size-1 map can lift.
        free_tasklet_data: OrderedSet[str] = OrderedSet()

        for node in top_level_nodes:
            g: OrderedSet[str] = OrderedSet()
            c: OrderedSet[str] = OrderedSet()

            # process map and all nodes within -> may be on GPU
            if isinstance(node, nodes.MapEntry):
                g, c = self.of_map(sdfg, state, node)

            elif isinstance(node, nodes.MapExit):
                pass

            # a consume scope pops a host stream: everything it touches stays on the host
            elif isinstance(node, nodes.ConsumeEntry):
                for inner in state.scope_subgraph(node).nodes():
                    c |= get_arrays_used_by_node(sdfg, state, inner)

            elif isinstance(node, nodes.ConsumeExit):
                pass

            # library nodes are usually GPU, can be CPU
            elif isinstance(node, nodes.LibraryNode):
                host_side = host_pinned_arrays(sdfg, state, node) | host_preferred_arrays(sdfg, state, node)
                if has_GPU_schedule(node):
                    g = get_arrays_used_by_node(sdfg, state, node) - host_side
                    c = host_side
                else:
                    c = get_arrays_used_by_node(sdfg, state, node)

            # a nested SDFG at the top of a state is host code holding its own maps
            elif isinstance(node, nodes.NestedSDFG):
                g, c = self.of_nested_sdfg(sdfg, state, node)

            # all else is definitely on CPU
            elif isinstance(node, nodes.Tasklet):  # outside a map scope (else handled by locations_of_map) -> cpu
                c = get_arrays_used_by_node(sdfg, state, node)
                if node not in self.host_code.callbacks:
                    free_tasklet_data |= c

            elif isinstance(node, nodes.AccessNode):
                # A copy inside a serial host loop is host code: its containers copy once at the loop boundary,
                # not per element. Elsewhere a copy says nothing about where either side lives.
                if self.in_host_only_loop(state):
                    c = OrderedSet(
                        name
                        for edge in state.all_edges(node)
                        if isinstance(edge.src, nodes.AccessNode) and isinstance(edge.dst, nodes.AccessNode)
                        for name in (edge.src.data, edge.dst.data)
                        if not is_scalar(name, sdfg)
                    )

            else:
                raise RuntimeError(f"unhandled node {node} of type {node.__class__.__name__} in state {state}")

            gpu_set |= g
            cpu_set |= c

        references = [name for name in gpu_set if isinstance(sdfg.arrays[name], data.Reference)]
        if references:
            raise NotImplementedError(
                f"a kernel in state {state} accesses the references {references}: the offloading does not place what they "
                "refer to, so access the containers themselves"
            )

        # A name a host-issued call reads BY VALUE cannot be moved, whatever the surrounding state does.
        pinned = host_pinned_arrays_in_state(self.host_code, sdfg, state) | (
            self.entry_copies.named & (gpu_set | cpu_set)
        )
        if pinned:
            cpu_set |= gpu_set & pinned
            gpu_set -= pinned

        # Hybrid states access arrays on both CPU and GPU, including a free host tasklet over device-resident
        # data; resolve them unless this is the sequential arm of a guarded specialization.
        resident: OrderedSet[str] = OrderedSet()
        if not in_sequential_specialization_arm(state) and not self.in_host_only_loop(state):
            resident = OrderedSet(
                name
                for name in free_tasklet_data
                if name in sdfg.arrays
                and sdfg.arrays[name].storage == dtypes.StorageType.GPU_Global
                and name not in self.entry_copies.arguments
            )
        overlap = (gpu_set & cpu_set) | (resident - pinned)
        if overlap:
            called = callback_arrays(self.host_code, sdfg, state)
            if called:
                raise NotImplementedError(
                    f"state {state} calls back into Python with {called} beside device work, and no state can be "
                    "split around the callback"
                )
            self.hybrid_states.add(state)
            gpu_set |= cpu_set - pinned
            cpu_set &= pinned
        elif not any(is_device_work(node) for node in state.nodes()):
            # Host code alone uses these views, so what they view is host data too
            views = [node for node in state.data_nodes() if node.data in cpu_set and is_view(node.data, sdfg)]
            cpu_set |= (
                OrderedSet(node.data for view in views for node in get_all_view_nodes(state, view) or ()) & gpu_set
            )
            gpu_set -= cpu_set

        return gpu_set, cpu_set

    def of_conditional(self, sdfg: SDFG, block: ConditionalBlock) -> tuple[OrderedSet[str], OrderedSet[str]]:
        gpu_set: OrderedSet[str] = OrderedSet()
        cpu_set: OrderedSet[str] = OrderedSet()

        cpu_set |= OrderedSet(name for name in header_reads(block) if is_array(name, sdfg))

        # add array accesses in branches
        sides = [(branch, *self.of_region(sdfg, branch)) for condition, branch in block.branches]
        for branch, g, c in sides:
            if holds_fallback_loop(branch):
                # A fallback arm copies inside itself, so data kept on device by other arms is device data here too,
                # not a host round-trip for the rarely-taken arm.
                device_elsewhere = OrderedSet(name for other, og, oc in sides if other is not branch for name in og)
                gpu_set |= g | (c & device_elsewhere)
                cpu_set |= c - device_elsewhere
            else:
                gpu_set |= g
                cpu_set |= c

        return gpu_set, cpu_set

    def of_loop(self, sdfg: SDFG, loop: LoopRegion) -> tuple[OrderedSet[str], OrderedSet[str]]:
        cpu_set: OrderedSet[str] = OrderedSet(name for name in header_reads(loop) if is_array(name, sdfg))

        # add array accesses in loop body
        gpu_set, c = self.of_region(sdfg, loop)
        cpu_set |= c

        return gpu_set, cpu_set

    def of_block(self, sdfg: SDFG, block: ControlFlowBlock) -> tuple[OrderedSet[str], OrderedSet[str]]:
        if isinstance(block, SDFGState):
            return self.of_state(sdfg, block)

        elif isinstance(block, ConditionalBlock):
            return self.of_conditional(sdfg, block)

        elif isinstance(block, LoopRegion):
            return self.of_loop(sdfg, block)

        elif isinstance(block, ControlFlowRegion):
            return self.of_region(sdfg, block)

        elif isinstance(block, (ReturnBlock, ContinueBlock, BreakBlock)):
            return OrderedSet(), OrderedSet()

        raise RuntimeError(f"Unknown block type: {block} of type {block.__class__.__name__}")

    def of_region(self, sdfg: SDFG, cfr: ControlFlowRegion) -> tuple[OrderedSet[str], OrderedSet[str]]:
        gpu_set: OrderedSet[str] = OrderedSet()
        cpu_set: OrderedSet[str] = OrderedSet()

        # Plain state-to-state interstate assignments are host reads of arrays, not reported by the blocks
        # below; a taskloop must not hand them down to its body as device memory.
        for edge in cfr.edges():
            for data_name in edge.data.used_arrays(sdfg.arrays):
                if is_array(data_name, sdfg):
                    cpu_set.add(data_name)

        for block in cfr.bfs_nodes():
            g, c = self.of_block(sdfg, block)
            gpu_set |= g
            cpu_set |= c

        return gpu_set, cpu_set

    def in_host_only_loop(self, state: SDFGState) -> bool:
        """Whether the innermost loop around ``state`` holds only serial host work (no device work), so arrays
        are copied at its boundary rather than lifted into size-1 kernels."""
        region = state.parent_graph
        while region is not None and not isinstance(region, SDFG):
            if isinstance(region, LoopRegion):
                if region not in self.host_only_loops:
                    self.host_only_loops[region] = not any(
                        is_device_work(node) for body in region.states() for node in body.nodes()
                    )
                return self.host_only_loops[region]
            region = region.parent_graph
        return False


def callback_arrays(host_code: HostCode, sdfg: SDFG, state: SDFGState) -> OrderedSet[str]:
    """The arrays that the callbacks of ``state`` read and write, on the host."""
    arrays: OrderedSet[str] = OrderedSet()
    for node in state.nodes():
        if node in host_code.callbacks:
            arrays |= get_arrays_used_by_node(sdfg, state, node)
    return arrays


def host_pinned_arrays_in_state(host_code: HostCode, sdfg: SDFG, state: SDFGState) -> OrderedSet[str]:
    """Every host-pinned array of library nodes at this state's own level (device code below a kernel excluded)."""
    pinned: OrderedSet[str] = OrderedSet()
    for node in host_code.scope_children[state].get(None, ()):
        if isinstance(node, nodes.LibraryNode):
            pinned |= host_pinned_arrays(sdfg, state, node)
    return pinned


def get_arrays_used_by_edge(sdfg: SDFG, state: SDFGState, edge, is_out_edge: bool):
    if edge.data and not edge.data.is_empty():
        data_name = edge.data.data

        if is_array(data_name, sdfg):  # array access on edge
            return OrderedSet([data_name])

        elif is_view(data_name, sdfg):  # view -> we need to find the corresponding view access node by iteration.
            for n in state.data_nodes():
                if n.data == data_name:
                    if is_out_edge:
                        return get_data_used_by_access_nodes(sdfg, state, n, downstream=True)
                    return get_data_used_by_access_nodes(sdfg, state, n, downstream=False)

        elif is_scalar(data_name, sdfg):  # might be a scalar access of an array slice
            if is_out_edge:
                if isinstance(edge.dst, nodes.AccessNode):
                    return get_data_used_by_access_nodes(sdfg, state, edge.dst, downstream=True)
            else:
                if isinstance(edge.src, nodes.AccessNode):
                    return get_data_used_by_access_nodes(sdfg, state, edge.src, downstream=False)

        elif is_stream(data_name, sdfg):
            # A Stream has its own device push/pop protocol and codegen allocation; it is not placed or copied here.
            return OrderedSet()

        else:
            raise RuntimeError(f"edge {edge} carries {edge.data}, which is neither an array, a scalar nor a view")

    return OrderedSet()


def get_arrays_used_by_node(sdfg, state, node):
    arrays: OrderedSet[str] = OrderedSet()

    # edges
    for e in state.in_edges(node):
        arrays |= get_arrays_used_by_edge(sdfg, state, e, False)

    for e in state.out_edges(node):
        arrays |= get_arrays_used_by_edge(sdfg, state, e, True)

    # neighbouring access nodes
    arrays |= get_data_used_by_access_nodes(sdfg, state, node, downstream=False)
    arrays |= get_data_used_by_access_nodes(sdfg, state, node, downstream=True)

    return arrays


def host_preferred_arrays(sdfg: SDFG, state: SDFGState, node: nodes.LibraryNode) -> OrderedSet[str]:
    """Single-element INPUTS of a device library node that are cheaper kept on the host.

    Only the ``LibraryNode.coefficient_properties`` connectors qualify, whose values the host supplies. Device map
    expansions read operands inside the kernel and cannot take a host pointer. Another operand that may come from
    either memory, like a scan seed, stays where the program computes it.
    """
    preferred: OrderedSet[str] = OrderedSet()
    for edge in state.in_edges(node):
        if edge.dst_conn not in node.coefficient_properties or edge.data is None or edge.data.is_empty():
            continue
        name = edge.data.data
        # Length-1 arrays only: scalars are never placed, so naming one would violate the placement sets.
        if name in sdfg.arrays and is_length1_array(name, sdfg):
            preferred.add(name)
    return preferred


def host_pinned_arrays(sdfg: SDFG, state: SDFGState, node: nodes.LibraryNode) -> OrderedSet[str]:
    """Arrays this library node reaches through a host-resident connector
    (``LibraryNode.host_connectors``); a device placement would dereference a device pointer in host code."""
    if not node.host_connectors:
        return OrderedSet()
    pinned: OrderedSet[str] = OrderedSet()
    for edge in state.in_edges(node):
        if edge.dst_conn in node.host_connectors:
            pinned |= get_arrays_used_by_edge(sdfg, state, edge, False)
    for edge in state.out_edges(node):
        if edge.src_conn in node.host_connectors:
            pinned |= get_arrays_used_by_edge(sdfg, state, edge, True)
    return pinned
