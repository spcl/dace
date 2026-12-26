# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A fold identity stored ahead of a Reduce is that Reduce's identity, whether one map or a tasklet stores it.

``for i: s[i] = 0; for j: s[i] += a[i, j]`` lifts to a zero-store map and a map holding a Reduce without identity,
which folds onto the zeros. ``s = 0`` before a Reduce in the same scope is the same seed. The Reduce takes the
identity and the store goes, so the two maps are one fusable form and the seed no longer blocks inlining.
"""

import ast
from typing import NamedTuple

import numpy as np

from dace import SDFG, SDFGState, data, dtypes, subsets
from dace.frontend.operations import detect_reduction_type
from dace.libraries.standard.nodes.reduce import Reduce
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.tasklet_utils import tasklet_assignment
from dace.transformation import transformation as pm
from dace.transformation.dataflow import map_fusion_helper as mfhelper


class Seed(NamedTuple):
    identity: object
    nodes: tuple[nodes.Node, ...]


def stored_constant(tasklet: nodes.Tasklet) -> int | float | bool | None:
    """The value an ``o = <constant>`` Python tasklet stores, or ``None``."""
    assign = tasklet_assignment(tasklet)
    if assign is None:
        return None
    try:
        value = ast.literal_eval(assign.value)
    except ValueError:
        return None
    return value if isinstance(value, (int, float, bool)) else None


def seed_premise(
    state: SDFGState,
    target: nodes.AccessNode,
    identity: object,
    folded: subsets.Subset,
    tasklet: nodes.Tasklet,
    seed: nodes.AccessNode,
    written: subsets.Subset,
    before: nodes.Node,
) -> bool:
    """Whether ``seed`` stores the reduction's constant identity into the folded element, ordered before it with no
    read between."""
    value = stored_constant(tasklet)
    # Exact Python numbers: a float comparison equates 2**63 - 2 with the int64 identity 2**63 - 1
    expected = identity.item() if isinstance(identity, np.generic) else identity
    if value is None or value != expected:
        return False
    if tasklet.in_connectors or any(not e.data.is_empty() for e in state.in_edges(tasklet)):
        return False
    if state.in_degree(seed) != 1 or any(not e.data.is_empty() for e in state.out_edges(seed)):
        return False
    if str(written) != str(folded) or not mfhelper.is_node_reachable_from(state, seed, before):
        return False
    # Every other access of the element comes after the Reduce wrote it
    return not any(
        n.data == target.data and n not in (seed, target) and not mfhelper.is_node_reachable_from(state, target, n)
        for n in state.data_nodes()
    )


def find_map_seed(state: SDFGState, sdfg: SDFG, reduce: Reduce, out: nodes.Node) -> Seed | None:
    """The seed a same-range map stores ahead of ``reduce``, or ``None``."""
    entry = state.entry_node(reduce)
    if not isinstance(entry, nodes.MapEntry):
        return None
    path = state.memlet_path(out)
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
        (write,) = sdutil.data_out_edges(state, tasklet)
        if write.data.data != target.data or write.data.wcr is not None or write.dst is not init_exit:
            continue
        written = write.data.get_dst_subset(write, state)
        written = type(written)(written.ranges)
        written.replace(dict(zip(params, entry.map.params)))
        if not seed_premise(state, target, identity, folded, tasklet, stored, written, entry):
            continue
        return Seed(identity, (stored, init_exit, tasklet, init_entry))
    return None


def find_tasklet_seed(state: SDFGState, sdfg: SDFG, reduce: Reduce, out: nodes.Node) -> Seed | None:
    """The seed a tasklet in ``reduce``'s scope stores ahead of it, or ``None``."""
    target = out.dst
    if not isinstance(target, nodes.AccessNode):
        return None
    desc = sdfg.arrays[target.data]
    identity = dtypes.reduction_identity(desc.dtype, detect_reduction_type(reduce.wcr))
    if identity is None:
        return None
    written = out.data.get_dst_subset(out, state)
    scope = state.scope_dict()
    for seed in state.data_nodes():
        if seed is target or seed.data != target.data or state.in_degree(seed) != 1:
            continue
        edge = state.in_edges(seed)[0]
        tasklet = edge.src
        if not isinstance(tasklet, nodes.Tasklet) or state.in_degree(tasklet) != 0 or state.out_degree(tasklet) != 1:
            continue
        if scope[tasklet] is not scope[reduce]:
            continue
        if not seed_premise(
            state, target, identity, written, tasklet, seed, edge.data.get_dst_subset(edge, state), reduce
        ):
            continue
        return Seed(identity, (seed, tasklet))
    return None


def find_seed(state: SDFGState, sdfg: SDFG, reduce: Reduce) -> Seed | None:
    """The identity seed ``reduce`` absorbs, or ``None``."""
    if reduce.identity is not None:
        return None
    outs = state.out_edges(reduce)
    if len(outs) != 1 or outs[0].data.wcr is not None:
        return None
    return find_map_seed(state, sdfg, reduce, outs[0]) or find_tasklet_seed(state, sdfg, reduce, outs[0])


def apply_seed(state: SDFGState, reduce: Reduce, seed: Seed) -> None:
    reduce.identity = seed.identity
    state.remove_nodes_from(list(seed.nodes))


def absorb_seed(sdfg: SDFG, state: SDFGState, reduce: Reduce) -> bool:
    """Give ``reduce`` the identity a seed ahead of it stores and delete the seed; whether it did."""
    seed = find_seed(state, sdfg, reduce)
    if seed is None:
        return False
    apply_seed(state, reduce, seed)
    return True


class ReduceAbsorbsInit(pm.SingleStateTransformation):
    """Gives a Reduce the identity a seed ahead of it stores in a same-range map or tasklet, and deletes that seed."""

    reduce = pm.PatternNode(Reduce)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.reduce)]

    def can_be_applied(self, graph: SDFGState, expr_index: int, sdfg: SDFG, permissive: bool = False) -> bool:
        return find_seed(graph, sdfg, self.reduce) is not None

    def apply(self, graph: SDFGState, sdfg: SDFG):
        apply_seed(graph, self.reduce, find_seed(graph, sdfg, self.reduce))
