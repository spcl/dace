# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Lower a map-body reduction WCR into the tile-foldable aug-assign form.

Rewrites ``src -[wcr]-> acc`` to ``acc = acc <op> src`` so the tile emitter folds
it to ``TileReduce``; the cross-tile reduction stays on the boundary chain.
"""

import copy

from ordered_set import OrderedSet

from dace import SDFG, subsets
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.state import is_read
from dace.transformation.dataflow.wcr_conversion import wcr_augassign_body
from dace.transformation.passes.vectorization.utils.map_predicates import is_scatter_add


def boundary_reduces(inner_sdfg: SDFG, name: str) -> bool:
    """Whether output connector ``name`` reduces across iterations."""
    nsdfg, state = inner_sdfg.parent_nsdfg_node, inner_sdfg.parent
    if nsdfg is None or state is None:
        return False
    for edge in state.out_edges_by_connector(nsdfg, name):
        if edge.data.wcr is not None:
            return True
        if isinstance(edge.dst, nodes.AccessNode) and any(e.data.wcr is not None for e in state.out_edges(edge.dst)):
            return True
    return False


def lower_reduction_wcr_in_body(inner_sdfg: SDFG, tiled: bool = True) -> int:
    """Resolve every ``src -[wcr]-> acc`` edge in ``inner_sdfg`` (tiled: foldable form)."""
    rewritten = 0
    for state in inner_sdfg.states():
        for edge in list(state.edges()):
            memlet = edge.data
            if memlet is None or memlet.wcr is None:
                continue
            dst = edge.dst
            if not (isinstance(dst, nodes.AccessNode) and not is_read(state, dst)) or is_scatter_add(state, edge):
                continue
            desc = inner_sdfg.arrays.get(dst.data)
            if desc is None or desc.transient or not isinstance(edge.src, (nodes.AccessNode, nodes.Tasklet)):
                continue
            # A tasklet's WCR is the body's own reduction unless the boundary repeats it (the nesting duplicate).
            if isinstance(edge.src, nodes.Tasklet) and not boundary_reduces(inner_sdfg, dst.data):
                continue
            if not tiled:
                edge.data.wcr = None
                rewritten += 1
                continue
            acc, acc_subset = dst.data, memlet.get_dst_subset(edge, state)
            if isinstance(edge.src, nodes.Tasklet):
                # The tasklet's value is the addend: stage it in a scalar the accumulation reads.
                addend, _ = inner_sdfg.add_scalar(f"{acc}_addend", desc.dtype, transient=True, find_new_name=True)
                addend_node = state.add_access(addend)
                state.add_edge(edge.src, edge.src_conn, addend_node, None, Memlet(data=addend, subset="0"))
                state.remove_edge(edge)
                edge = state.add_edge(addend_node, None, dst, edge.dst_conn, memlet)
            src_subset = memlet.get_src_subset(edge, state)
            tasklet = state.add_tasklet(
                "reduce_accum", OrderedSet(("__in1", "__in2")), {"__out"}, f"__out = {wcr_augassign_body(memlet.wcr)}"
            )
            state.add_edge(
                state.add_access(acc), None, tasklet, "__in1", Memlet(data=acc, subset=copy.deepcopy(acc_subset))
            )
            # __in2 subset must match edge.src's rank-1 scalar descriptor, not acc_subset:
            # a rank-2 acc_subset (e.g. C[i,j] -> (1,1)) trips a dimension-mismatch check.
            if src_subset is not None:
                in2_subset = copy.deepcopy(src_subset)
            else:
                src_desc = inner_sdfg.arrays.get(edge.src.data)
                in2_subset = subsets.Range.from_array(src_desc) if src_desc is not None else copy.deepcopy(acc_subset)
            state.add_edge(edge.src, None, tasklet, "__in2", Memlet(data=edge.src.data, subset=in2_subset))
            state.add_edge(tasklet, "__out", dst, None, Memlet(data=acc, subset=copy.deepcopy(acc_subset)))
            state.remove_edge(edge)
            rewritten += 1
    return rewritten
