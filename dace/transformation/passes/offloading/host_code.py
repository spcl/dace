# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Host code beside kernels: what stays on the host gets a state of its own, the rest becomes a size-1 kernel."""

from copy import deepcopy

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import Memlet, data, dtypes, subsets
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg.memlet_utils import memlet_to_map
from dace.transformation.helpers import isolate_nested_sdfg, nest_state_subgraph
from dace.transformation.passes.fusion_inline import InlineSDFGs
from dace.transformation.passes.memlet_access_policies.helpers import enclosing_loops
from dace.transformation.passes.offloading.locations import Locations


def accumulating_copies_to_code(sdfg: SDFG) -> None:
    """Turns each copy with a WCR outside every map into a map, or a tasklet for one element: no transfer adds."""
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
            # A side without a subset starts at its first element.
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
    """The nodes outside every map of ``sdfg`` that no kernel may hold: callbacks, calls to host libraries, the
    maps of ``host_maps``, what accesses ``host_data``."""
    locations = Locations(sdfg)
    callbacks = helpers.callback_symbol_names(sdfg)
    kept: OrderedSet[nodes.Node] = OrderedSet()
    for state in sdfg.states():
        names = helpers.with_views(state, host_data)
        for node in state.scope_children()[None]:
            if not isinstance(node, (nodes.CodeNode, nodes.MapEntry)):
                continue
            if isinstance(node, nodes.MapEntry):
                used = locations.used_by_kernel(state, node)
                edges = [*state.in_edges(node), *state.out_edges(state.exit_node(node))]
            else:
                used = locations.used_by_node(state, node)
                edges = state.all_edges(node)
            used |= OrderedSet(edge.data.data for edge in edges if not edge.data.is_empty())
            if (
                used & names
                or (isinstance(node, nodes.LibraryNode) and node.implementation in helpers.HOST_IMPLEMENTATIONS)
                or helpers.is_callback_tasklet(node, callbacks)
                or (isinstance(node, nodes.MapEntry) and node.guid in host_maps)
            ):
                kept.add(node)
    return kept


def isolate_host_nodes(sdfg: SDFG, host_nodes: OrderedSet[nodes.Node]) -> None:
    """Splits each state so that no node of ``host_nodes`` shares it with a kernel: a copy fits between them."""
    pending = list(sdfg.states())
    while pending:
        state = pending.pop()
        top_level = state.scope_children()[None]
        kept = next((node for node in top_level if node in host_nodes), None)
        if kept is None or not any(
            isinstance(node, (nodes.EntryNode, nodes.LibraryNode)) and node not in host_nodes for node in top_level
        ):
            continue
        if isinstance(kept, nodes.MapEntry):
            kept = nest_state_subgraph(sdfg, state, state.scope_subgraph(kept))
        if not isolate_nested_sdfg(state, kept, test_if_applicable=True):
            raise NotImplementedError(f"State {state} cannot be split around {kept}, which stays on the host")
        before, _, after = isolate_nested_sdfg(state, kept)
        pending += [before, after]
    InlineSDFGs().apply_pass(sdfg, {})  # the maps that were nested to split around them


def wrap_host_tasklets(sdfg: SDFG, host_nodes: OrderedSet[nodes.Node]) -> bool:
    """Wraps each tasklet that shares data with a kernel of its state in a size-1 map of its own. In a loop, a state
    without kernels and ``host_nodes`` counts the kernels of the loop as its own: host code between them would move
    whole arrays in every iteration.

    :return: whether any was wrapped.
    """
    locations = Locations(sdfg)
    # A kernel cannot hand a scalar to the host by value, so what kernels write is device data in every state.
    written = OrderedSet(
        name for name in helpers.data_written_by_device_code(sdfg) if isinstance(sdfg.arrays[name], data.Scalar)
    )
    on_device: dict[SDFGState, OrderedSet[str]] = {}
    pending: list[tuple[SDFGState, nodes.Tasklet, OrderedSet[str]]] = []
    in_kernels = {
        state: OrderedSet(
            name for kernel in helpers.kernels_of(state) for name in locations.used_by_kernel(state, kernel)
        )
        for state in sdfg.states()
    }
    for state, used in in_kernels.items():
        if not helpers.kernels_of(state):
            loops = enclosing_loops(state)
            if not loops or any(node in host_nodes for node in state.nodes()):
                continue
            used = OrderedSet(name for other in loops[0].states() for name in in_kernels[other])
            if not used:
                continue
        on_device[state] = OrderedSet(used)
        for node in state.scope_children()[None]:
            if isinstance(node, nodes.Tasklet):
                names = OrderedSet(edge.data.data for edge in state.all_edges(node) if not edge.data.is_empty())
                pending.append((state, node, names | locations.used_by_node(state, node)))
    wrapped = False
    # What a wrapped tasklet uses is on the device too, so the tasklets that share it follow.
    while found := next((item for item in pending if item[2] & (on_device[item[0]] | written)), None):
        pending.remove(found)
        state, node, used = found
        on_device[state] |= OrderedSet(name for name in used if helpers.is_array(name, sdfg))
        written |= OrderedSet(
            edge.data.data for edge in state.out_edges(node) if isinstance(sdfg.arrays.get(edge.data.data), data.Scalar)
        )
        wrap_in_size1_map(state, node)
        wrapped = True
    return wrapped


def wrap_in_size1_map(state: SDFGState, node: nodes.CodeNode) -> None:
    entry, exit_node = state.add_map("size1_wrap_region", {"__wrap_i": "0:1"}, schedule=dtypes.ScheduleType.GPU_Device)
    for edge in state.in_edges(node):
        state.remove_edge(edge)
        if edge.data.is_empty():
            state.add_nedge(edge.src, entry, edge.data)
        else:
            state.add_edge_pair(
                entry, node, edge.src, edge.data, deepcopy(edge.data), None, edge.dst_conn, edge.src_conn
            )
    for edge in state.out_edges(node):
        state.remove_edge(edge)
        if edge.data.is_empty():
            state.add_nedge(exit_node, edge.dst, edge.data)
        else:
            state.add_edge_pair(
                exit_node, node, edge.dst, edge.data, deepcopy(edge.data), None, edge.src_conn, edge.dst_conn
            )
    if state.in_degree(node) == 0:
        state.add_nedge(entry, node, Memlet())
    if state.out_degree(node) == 0:
        state.add_nedge(node, exit_node, Memlet())
