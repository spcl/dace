# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Separates host code and accumulations from the kernels they share a state with."""

from copy import deepcopy

from ordered_set import OrderedSet

from dace import Memlet, subsets
from dace.sdfg import SDFG, nodes
from dace.sdfg.memlet_utils import can_memlet_be_turned_into_a_map, memlet_to_map
from dace.sdfg.propagation import propagate_memlet
from dace.sdfg.state import SDFGState
from dace.transformation.helpers import isolate_nested_sdfg
from dace.transformation.interstate.map_loop_interchange import isolate_map
from dace.transformation.passes.offloading.host_code import HostCode
from dace.transformation.passes.offloading.offloading_helpers import get_data_used_by_access_nodes, has_GPU_schedule
from dace.transformation.passes.offloading.taskloop import is_device_work


def lift_accumulating_copies(host_code: HostCode, sdfg: SDFG) -> bool:
    """Turn a top-level WCR copy into a map: transfers do not accumulate; kernels do.

    :returns: whether any state changed.
    """
    lifted = False
    for state in sdfg.states():
        top = host_code.scope_children[state][None]
        for edge in list(state.edges()):
            if edge.data.wcr is None or edge.data.is_empty() or edge.src not in top or edge.dst not in top:
                continue
            if can_memlet_be_turned_into_a_map(edge, state, sdfg):
                memlet_to_map(edge, state, sdfg)
                lifted = True
    return lifted


def perform_host_map_accumulations(host_code: HostCode, sdfg: SDFG) -> bool:
    """Materialize each single-element host-map accumulation as an exit tasklet so it can wrap into a kernel.

    :returns: whether any state changed.
    """
    changed = False
    host_entries = host_code.taskloops | host_code.host_maps
    for state in sdfg.states():
        for entry in host_code.scope_children[state]:
            if entry not in host_entries:
                continue
            exit_node = state.exit_node(entry)
            for edge in list(state.in_edges(exit_node)):
                if edge.data.wcr is None or edge.data.is_empty() or not isinstance(edge.src, nodes.AccessNode):
                    continue
                outer = state.memlet_path(edge)[-1].dst
                if not isinstance(outer, nodes.AccessNode):
                    continue
                # A side the memlet does not name is the whole of its container
                src_subset = edge.data.get_src_subset(edge, state) or subsets.Range.from_array(
                    edge.src.desc(state.sdfg)
                )
                dst_subset = edge.data.get_dst_subset(edge, state) or subsets.Range.from_array(outer.desc(state.sdfg))
                # shortcut: one element only, the shape the frontend's scalar reductions take; a wider one
                # would need a mapped tasklet
                if src_subset.num_elements_exact() != 1 or dst_subset.num_elements_exact() != 1:
                    continue
                tasklet = state.add_tasklet(f"accumulate_{edge.src.data}", {"__inp"}, {"__out"}, "__out = __inp")
                state.add_edge(
                    edge.src,
                    edge.src_conn,
                    tasklet,
                    "__inp",
                    Memlet(data=edge.src.data, subset=deepcopy(src_subset)),
                )
                written = Memlet(data=outer.data, subset=deepcopy(dst_subset), wcr=edge.data.wcr)
                written.wcr_nonatomic = edge.data.wcr_nonatomic
                written.dynamic = edge.data.dynamic
                state.add_edge(tasklet, "__out", exit_node, edge.dst_conn, written)
                state.remove_edge(edge)
                # The boundary memlet named the access node the path now no longer starts at
                for outside in state.out_edges_by_connector(exit_node, "OUT_" + edge.dst_conn[len("IN_") :]):
                    outside.data = propagate_memlet(state, written, exit_node, False)
                changed = True
    return changed


def isolate_host_library_nodes(host_code: HostCode, sdfg: SDFG) -> bool:
    """Give each host-kept library node its own state when its state has device work.

    Otherwise hybrid resolution moves the state's arrays to the device and the host call reads device memory;
    a pinned host map gets its own state the same way, also beside a host map that launches kernels. Returns whether
    any state was split.
    """
    changed = False
    launchers = host_code.taskloops | host_code.host_maps
    pending = list(sdfg.states())
    while pending:
        state = pending.pop()
        scopes = state.scope_dict()
        top = [node for node in state.nodes() if scopes[node] is None]
        for node in top:
            pinned = node in host_code.pinned
            if not (pinned or isinstance(node, nodes.LibraryNode)) or has_GPU_schedule(node):
                continue
            if not any(is_device_work(other) or other in launchers for other in top if other is not node):
                continue
            if pinned:
                isolated = isolate_map(state, node)
                # the split-off upstream state comes before; a loop or branch there was not split
                before = isolated.parent_graph.predecessors(isolated)
                pending += [state, *(block for block in before if isinstance(block, SDFGState))]
                changed = True
                break
            if not isolate_nested_sdfg(state, node, test_if_applicable=True):
                continue
            pre, middle, post = isolate_nested_sdfg(state, node)
            pending += [pre, post]
            changed = True
            break
    return changed


def isolate_callbacks(host_code: HostCode, sdfg: SDFG) -> bool:
    """Give each callback its own state if its state holds other work, which can go to the device while the callback
    reads the same data on the host. Returns whether any state was split."""
    changed = False
    pending = (
        [state for nested in sdfg.all_sdfgs_recursive() for state in nested.states()] if host_code.callbacks else []
    )
    while pending:
        state = pending.pop()
        code = [node for node in state.scope_children()[None] if isinstance(node, nodes.CodeNode | nodes.EntryNode)]
        entry = next((node for node in code if shares_callback_data(host_code, state, node, code)), None)
        if entry is not None:
            isolated = isolate_map(state, entry)
            before = isolated.parent_graph.predecessors(isolated)
            pending += [state, *(block for block in before if isinstance(block, SDFGState))]
            changed = True
            continue
        callback = next((node for node in code if node in host_code.callbacks), None)
        if callback is None or len(code) == 1:
            continue
        if isolate_nested_sdfg(state, callback, test_if_applicable=True):
            pre, middle, post = isolate_nested_sdfg(state, callback)
            pending += [pre, post]
            changed = True
    return changed


def shares_callback_data(host_code: HostCode, state: SDFGState, node: nodes.Node, code: list[nodes.Node]) -> bool:
    """Whether ``node`` is a map around a callback, with an array that device work in ``code`` uses too."""
    if not isinstance(node, nodes.MapEntry) or host_code.callbacks.isdisjoint(state.scope_children()[node]):
        return False

    def used(code_node: nodes.Node) -> OrderedSet[str]:
        end = state.exit_node(code_node) if isinstance(code_node, nodes.EntryNode) else code_node
        reads = get_data_used_by_access_nodes(state.sdfg, state, code_node, downstream=False)
        return reads | get_data_used_by_access_nodes(state.sdfg, state, end, downstream=True)

    return any(used(node) & used(other) for other in code if other is not node and is_device_work(other))
