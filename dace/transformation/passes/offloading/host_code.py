# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Separates host code from kernels. Code that must stay on the host gets states without kernels. A tasklet that shares
data with a kernel becomes a kernel with one iteration."""

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import Memlet, data, dtypes, subsets
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.memlet_utils import memlet_to_map
from dace.sdfg.state import LoopRegion
from dace.transformation.helpers import isolate_nested_sdfg, nest_state_subgraph, reconnect_edge_through_map
from dace.transformation.passes.fusion_inline import InlineSDFGs
from dace.transformation.passes.memlet_access_policies.helpers import enclosing_loops
from dace.transformation.passes.offloading.locations import Locations


def accumulating_copies_to_code(sdfg: SDFG) -> None:
    """Turns each copy with a WCR outside every map into a tasklet or a map. A transfer between host and device cannot
    accumulate."""
    for state in sdfg.states():
        top_level = state.scope_children()[None]
        for edge in state.edges():
            if edge.data.wcr is None or not all(
                isinstance(node, nodes.AccessNode) and node in top_level for node in (edge.src, edge.dst)
            ):
                continue
            if edge.data.num_elements() != 1:
                memlet_to_map(edge, state, sdfg)
                continue
            # Without a subset, the copy starts at the first element.
            source, target = (
                subset or subsets.Range([(0, 0, 1)] * len(node.desc(sdfg).shape))
                for node, subset in (
                    (edge.src, edge.data.get_src_subset(edge, state)),
                    (edge.dst, edge.data.get_dst_subset(edge, state)),
                )
            )
            add = state.add_tasklet(f"accumulate_{edge.dst.data}", ["__in"], ["__out"], "__out = __in")
            state.remove_edge(edge)
            state.add_edge(edge.src, edge.src_conn, add, "__in", Memlet(data=edge.src.data, subset=source))
            state.add_edge(
                add,
                "__out",
                edge.dst,
                edge.dst_conn,
                Memlet(data=edge.dst.data, subset=target, wcr=edge.data.wcr),
            )


def nodes_kept_on_host(sdfg: SDFG, host_maps: OrderedSet[str], host_data: OrderedSet[str]) -> OrderedSet[nodes.Node]:
    """The nodes outside every map that must stay on the host: callbacks, the maps of ``host_maps``, and all code that
    uses ``host_data``."""
    locations = Locations(sdfg)
    callbacks = helpers.callback_symbol_names(sdfg)
    kept: OrderedSet[nodes.Node] = OrderedSet()
    for state in sdfg.states():
        names = helpers.with_views(state, host_data)
        for node in state.scope_children()[None]:
            if isinstance(node, nodes.MapEntry):
                used, end = locations.used_by_kernel(state, node), state.exit_node(node)
            elif isinstance(node, nodes.CodeNode):
                used, end = locations.used_by_node(state, node), node
            else:
                continue
            used |= data_of([*state.in_edges(node), *state.out_edges(end)])
            if used & names or helpers.is_callback_tasklet(node, callbacks) or node.guid in host_maps:
                kept.add(node)
    return kept


def isolate_host_nodes(sdfg: SDFG, host_nodes: OrderedSet[nodes.Node]) -> None:
    """Splits states until no node of ``host_nodes`` shares a state with a kernel. Copies then fit between them."""
    pending = list(sdfg.states())
    while pending:
        state = pending.pop()
        top_level = state.scope_children()[None]
        kept = next((node for node in top_level if node in host_nodes), None)
        if kept is None or not any(
            isinstance(node, (nodes.EntryNode, nodes.LibraryNode)) and node not in host_nodes for node in top_level
        ):
            continue
        helpers.separate_output_nodes(state, state.exit_node(kept) if isinstance(kept, nodes.MapEntry) else kept)
        if isinstance(kept, nodes.MapEntry):
            kept = nest_state_subgraph(sdfg, state, state.scope_subgraph(kept))
        if not isolate_nested_sdfg(state, kept, test_if_applicable=True):
            raise NotImplementedError(f"State {state} cannot be split around {kept}, which stays on the host")
        before, _, after = isolate_nested_sdfg(state, kept)
        pending += [before, after]
    InlineSDFGs().apply_pass(sdfg, {})  # undoes the nesting of the maps


def wrap_host_tasklets(sdfg: SDFG, host_nodes: OrderedSet[nodes.Node]) -> bool:
    """Wraps each tasklet that shares data with a kernel of its state in a map with one iteration.

    In a loop, a tasklet also becomes a kernel if it shares an array that the loop writes with a kernel anywhere in the
    outermost loop. On the host, it would move the whole array in every iteration. This does not apply to states with
    one of ``host_nodes``.

    :return: True if the function wrapped a tasklet.
    """
    locations = Locations(sdfg)
    # A kernel cannot return a scalar by value, so tasklets that use such a scalar become kernels too.
    written = helpers.scalars_written_by_kernels(sdfg)
    in_kernels = {
        state: OrderedSet(
            name for kernel in helpers.kernels_of(state) for name in locations.used_by_kernel(state, kernel)
        )
        for state in sdfg.states()
    }
    on_host = helpers.control_flow_reads(sdfg)
    outermost: dict[SDFGState, LoopRegion] = {}
    for state in in_kernels:
        if any(node in host_nodes for node in state.nodes()):
            on_host |= OrderedSet(node.data for node in state.data_nodes())
        elif loops := enclosing_loops(state):
            outermost[state] = loops[-1]
    changed = {
        loop: OrderedSet(node.data for state in loop.states() for node in state.data_nodes() if node.has_writes(state))
        for loop in OrderedSet(outermost.values())
    }
    shared = {
        loop: OrderedSet(name for state in loop.states() for name in in_kernels[state]) & names
        for loop, names in changed.items()
    }
    copied = [
        (loop, names & changed[loop])
        for state, loop in outermost.items()
        for names in locations.copied_pairs(state)
        if not names & on_host
    ]
    pending = [
        (state, node, locations.used_by_node(state, node) | data_of(state.all_edges(node)))
        for state in in_kernels
        if any(helpers.kernels_of(other) for other in (outermost[state].states() if state in outermost else [state]))
        for node in state.scope_children()[None]
        if isinstance(node, nodes.Tasklet)
    ]
    # Each new kernel and each copy can bring more tasklets to the device.
    wrapped = False
    progress = True
    while progress:
        progress = False
        for loop, names in copied:
            if names & shared[loop] and names - shared[loop]:
                shared[loop] |= names
                progress = True
        for item in list(pending):
            state, node, used = item
            loop = outermost.get(state)
            if not used & (in_kernels[state] | written | (shared[loop] if loop is not None else OrderedSet())):
                continue
            pending.remove(item)
            arrays = OrderedSet(name for name in used if helpers.is_array(name, sdfg))
            in_kernels[state] |= arrays
            if loop is not None:
                shared[loop] |= arrays & changed[loop]
            written |= OrderedSet(
                name for name in data_of(state.out_edges(node)) if isinstance(sdfg.arrays[name], data.Scalar)
            )
            wrap_in_size1_map(state, node)
            wrapped = progress = True
    return wrapped


def data_of(edges: list[MultiConnectorEdge[Memlet]]) -> OrderedSet[str]:
    return OrderedSet(edge.data.data for edge in edges if not edge.data.is_empty())


def wrap_in_size1_map(state: SDFGState, node: nodes.CodeNode) -> None:
    entry, exit_node = state.add_map("size1_wrap_region", {"__wrap_i": "0:1"}, schedule=dtypes.ScheduleType.GPU_Device)
    edges = state.all_edges(node)
    if all(edge.data.is_empty() for edge in state.in_edges(node)):
        state.add_nedge(entry, node, Memlet())
    if all(edge.data.is_empty() for edge in state.out_edges(node)):
        state.add_nedge(node, exit_node, Memlet())
    for edge in edges:
        enters = edge.dst is node
        if not edge.data.is_empty():
            reconnect_edge_through_map(state, edge, entry if enters else exit_node, keep_src=enters)
            continue
        state.remove_edge(edge)
        if enters:
            state.add_nedge(edge.src, entry, edge.data)
        else:
            state.add_nedge(exit_node, edge.dst, edge.data)
