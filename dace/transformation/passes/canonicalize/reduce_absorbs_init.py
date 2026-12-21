# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A fold identity stored by one map ahead of the map whose per-iteration Reduce folds onto it is that Reduce's identity.

``for i: s[i] = 0; for j: s[i] += a[i, j]`` lifts to a zero-store map and a map holding a Reduce without identity,
which folds onto the zeros. The Reduce takes the identity and the store goes, so the two maps are one fusable form.
"""

import ast
from typing import NamedTuple

from dace import SDFG, SDFGState, data, dtypes
from dace.frontend.operations import detect_reduction_type
from dace.libraries.standard.nodes.reduce import Reduce
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.tasklet_utils import tasklet_assignment
from dace.transformation import transformation as pm
from dace.transformation.dataflow import map_fusion_helper as mfhelper


class Init(NamedTuple):
    entry: nodes.MapEntry
    tasklet: nodes.Tasklet
    exit: nodes.MapExit
    stored: nodes.AccessNode
    identity: object


def stored_constant(tasklet: nodes.Tasklet) -> float | None:
    """The number an ``o = <constant>`` Python tasklet stores, or ``None``."""
    assign = tasklet_assignment(tasklet)
    if assign is None:
        return None
    try:
        value = ast.literal_eval(assign.value)
    except ValueError:
        return None
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def find_init(state: SDFGState, sdfg: SDFG, reduce: Reduce) -> Init | None:
    """The map storing ``reduce``'s identity into exactly the elements ``reduce`` folds onto, one per iteration."""
    outs = state.out_edges(reduce)
    entry = state.entry_node(reduce)
    if reduce.identity is not None or len(outs) != 1 or outs[0].data.wcr is not None:
        return None
    if not isinstance(entry, nodes.MapEntry):
        return None
    path = state.memlet_path(outs[0])
    if len(path) != 2 or path[0].dst is not state.exit_node(entry) or not isinstance(path[1].dst, nodes.AccessNode):
        return None
    target = path[1].dst
    desc = sdfg.arrays[target.data]
    if isinstance(desc, data.View) or path[1].data.wcr is not None:
        return None
    identity = dtypes.reduction_identity(desc.dtype, detect_reduction_type(reduce.wcr))
    if identity is None:
        return None
    # The target is only written (never read) in the scope: the Reduce's own implicit read is the one the init feeds.
    exit_ = state.exit_node(entry)
    if any(name is None or name == target.data for name, memlet in mfhelper.scope_accesses(state, entry, exit_)[0]):
        return None
    folded = path[0].data.get_dst_subset(path[0], state)

    others = [n for n in state.data_nodes() if n.data == target.data and n is not target]
    for stored in others:
        ins = state.in_edges(stored)
        if len(ins) != 1 or not isinstance(ins[0].src, nodes.MapExit) or ins[0].data.wcr is not None:
            continue
        if any(not e.data.is_empty() for e in state.out_edges(stored)):
            continue
        init_exit = ins[0].src
        init_entry = state.entry_node(init_exit)
        if state.entry_node(init_entry) is not state.entry_node(entry):
            continue
        params = init_entry.map.params
        if len(params) != len(entry.map.params) or init_entry.map.range != entry.map.range:
            continue
        body = list(state.all_nodes_between(init_entry, init_exit))
        if len(body) != 1 or not isinstance(body[0], nodes.Tasklet) or state.in_degree(body[0]) != 1:
            continue
        tasklet = body[0]
        seed = stored_constant(tasklet)
        if seed is None or seed != float(identity) or tasklet.in_connectors:
            continue
        (write,) = state.out_edges(tasklet)
        if write.data.data != target.data or write.data.wcr is not None or write.dst is not init_exit:
            continue
        written = write.data.get_dst_subset(write, state)
        written = type(written)(written.ranges)
        written.replace(dict(zip(params, entry.map.params)))
        if written != folded or not mfhelper.is_node_reachable_from(state, stored, entry):
            continue
        # Every other access of the target comes after the Reduce wrote it
        if any(
            n.data == target.data
            and n not in (stored, target)
            and not mfhelper.is_node_reachable_from(state, target, n)
            for n in state.data_nodes()
        ):
            continue
        return Init(init_entry, tasklet, init_exit, stored, identity)
    return None


class ReduceAbsorbsInit(pm.SingleStateTransformation):
    """Gives a Reduce inside a map the identity stored ahead of it by a same-range map, and deletes that store."""

    reduce = pm.PatternNode(Reduce)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.reduce)]

    def can_be_applied(self, graph: SDFGState, expr_index: int, sdfg: SDFG, permissive: bool = False) -> bool:
        return find_init(graph, sdfg, self.reduce) is not None

    def apply(self, graph: SDFGState, sdfg: SDFG):
        reduce = self.reduce
        init = find_init(graph, sdfg, reduce)
        reduce.identity = init.identity
        graph.remove_nodes_from([init.stored, init.exit, init.tasklet, init.entry])
