# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Give each kernel its own copy of a transient that it uses as private memory."""

import networkx as nx
from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import data, subsets
from dace.sdfg import SDFG, SDFGState, nodes


def separate_private_data(sdfg: SDFG) -> None:
    """Renames a transient that a kernel fills and reads in each iteration, if other code uses the name too. Under one
    name it would be one buffer on the device, which all threads write."""
    for name, users in helpers.kernels_touching(sdfg).items():
        desc = sdfg.arrays[name]
        if (
            len(users) == 1
            or not desc.transient
            or desc.lifetime.outlives_sdfg
            or isinstance(desc, (data.View, data.Stream, data.Reference))
        ):
            continue
        private = [user for user in users if user is not None and is_private(*user, name)]
        if len(private) == len(users):
            private = private[1:]  # the first keeps the name
        for kernel, state in private:
            own = sdfg.add_datadesc(name, desc.clone(), find_new_name=True)
            state.scope_subgraph(kernel).replace(name, own)


def is_private(kernel: nodes.MapEntry, state: SDFGState, name: str) -> bool:
    """All iterations of ``kernel`` use the same elements of ``name``, and each writes them before it uses them. One
    iteration alone has no other thread to race with, and may hand its value on."""
    if kernel.map.range.num_elements() == 1:
        return False
    whole = subsets.Range.from_array(state.sdfg.arrays[name])
    accesses = [node for node in state.scope_subgraph(kernel).data_nodes() if node.data == name]
    writes = [(node, edge) for node in accesses for edge in state.in_edges(node) if not edge.data.is_empty()]
    reads = [(node, edge) for node in accesses for edge in state.out_edges(node) if not edge.data.is_empty()]
    plain = [(node, edge.data.get_dst_subset(edge, state) or whole) for node, edge in writes if edge.data.wcr is None]
    accumulated = [
        (node, edge.data.get_dst_subset(edge, state) or whole) for node, edge in writes if edge.data.wcr is not None
    ]
    read = [(node, edge.data.get_src_subset(edge, state) or whole) for node, edge in reads]
    params = OrderedSet(kernel.map.params)
    if any(params & subset.free_symbols for _, subset in [*plain, *accumulated, *read]):
        return False
    # An accumulation uses the old value, which no write into the same node can provide
    uses = [(node, subset, True) for node, subset in read] + [(node, subset, False) for node, subset in accumulated]
    return bool(plain) and all(
        any(
            written.covers(subset) and (same_node or before is not node) and nx.has_path(state.nx, before, node)
            for before, written in plain
        )
        for node, subset, same_node in uses
    )
