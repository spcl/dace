# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Resolve a hybrid state by wrapping its host code that touches arrays into size-1 GPU maps."""

from copy import deepcopy

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import Memlet, dtypes
from dace.sdfg import SDFG, SDFGState, nodes
from dace.transformation.dataflow import TaskletFusion


def wrap_host_code(sdfg: SDFG, state: SDFGState) -> None:
    """Wraps each tasklet and nested SDFG of ``state`` that runs on the host and touches an array in a size-1 map of its
    own. Tasklets that only hand a scalar on are fused first; map fusion joins the maps where it can."""
    for access in state.scope_children()[None]:
        if isinstance(access, nodes.AccessNode) and state.in_degree(access) == 1 and state.out_degree(access) == 1:
            ends = {"t1": state.predecessors(access)[0], "data": access, "t2": state.successors(access)[0]}
            if all(isinstance(ends[t], nodes.Tasklet) for t in ("t1", "t2")):
                if TaskletFusion.can_be_applied_to(sdfg, **ends):
                    TaskletFusion.apply_to(sdfg, verify=False, **ends)
    for node in list(state.scope_children()[None]):
        # An array can be behind a scalar: ``tasklet -> s -> A[0]`` writes ``A``.
        if (
            isinstance(node, (nodes.Tasklet, nodes.NestedSDFG))
            and not helpers.is_device_work(node)
            and any(helpers.get_data_used_by_access_nodes(sdfg, state, node, down) for down in (False, True))
        ):
            wrap_in_size1_map(state, node)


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
