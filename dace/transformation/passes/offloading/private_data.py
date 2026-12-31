# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Give each kernel its own copy of a transient that several kernels use as private memory."""

import networkx as nx
from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import data
from dace.sdfg import SDFG, SDFGState, nodes


def separate_private_data(sdfg: SDFG) -> None:
    """Renames a transient that several kernels fill and read inside themselves, so that each kernel holds its own. Under
    one name it would be one buffer on the device, which all threads write."""
    for name, kernels in helpers.kernels_touching(sdfg).items():
        desc = sdfg.arrays[name]
        if (
            len(kernels) > 1
            and None not in kernels
            and desc.transient
            and not desc.lifetime.outlives_sdfg
            and not isinstance(desc, (data.View, data.Stream, data.Reference))
            and all(is_private(state, entry, name) for entry, state in kernels)
        ):
            for entry, state in list(kernels)[1:]:
                own = sdfg.add_datadesc(name, desc.clone(), find_new_name=True)
                state.scope_subgraph(entry).replace(name, own)


def is_private(state: SDFGState, kernel: nodes.MapEntry, name: str) -> bool:
    """Every iteration of ``kernel`` uses the same elements of ``name``, and writes it before it reads it."""
    accesses = [node for node in state.scope_subgraph(kernel).data_nodes() if node.data == name]
    params = OrderedSet(kernel.map.params)
    edges = [edge for node in accesses for edge in state.all_edges(node) if not edge.data.is_empty()]
    if any(edge.data.wcr is not None for edge in edges):
        return False
    subsets = [edge.data.get_src_subset(edge, state) for node in accesses for edge in state.out_edges(node)]
    subsets += [edge.data.get_dst_subset(edge, state) for node in accesses for edge in state.in_edges(node)]
    if any(subset is not None and params & subset.free_symbols for subset in subsets):
        return False
    writes = [node for node in accesses if node.has_writes(state)]
    return all(
        any(nx.has_path(state.nx, write, read) for write in writes) for read in accesses if read.has_reads(state)
    )
