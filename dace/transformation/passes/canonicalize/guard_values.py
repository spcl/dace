# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The value a guard scalar holds, as Python source over array elements.

A condition that data computes reads a scalar (``m = a[i] > 0; if m``). A recognizer that needs the test as an
expression (find-first, segment checks) follows the scalar back through the pure tasklets that fill it.
"""

import ast
from collections.abc import Iterable

from dace import data, symbolic
from dace.sdfg import nodes
from dace.sdfg import tasklet_utils as tutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import ControlFlowBlock, SDFGState


def edge_value(state: SDFGState, edge: MultiConnectorEdge) -> str | None:
    """The Python source ``edge`` carries: one array element, a scalar, or a pure tasklet over its inputs."""
    sdfg = state.sdfg
    source = edge.src
    if isinstance(source, nodes.AccessNode):
        desc = sdfg.arrays[source.data]
        if isinstance(desc, data.Scalar):
            if state.in_degree(source) == 0:
                return source.data
            written = state.in_edges(source)
            return edge_value(state, written[0]) if len(written) == 1 and not written[0].data.is_empty() else None
        subset = edge.data.get_src_subset(edge, state)
        if subset is None or subset.num_elements() != 1 or edge.data.wcr is not None:
            return None
        return f"{source.data}[{', '.join(symbolic.symstr(begin) for begin, end, step in subset.ndrange())}]"
    if not isinstance(source, nodes.Tasklet) or source.has_side_effects(sdfg):
        return None
    stmt = tutil.tasklet_assignment(source)
    if stmt is None or not isinstance(stmt.targets[0], ast.Name) or stmt.targets[0].id != edge.src_conn:
        return None
    values: dict[str, str] = {}
    for in_edge in state.in_edges(source):
        if in_edge.data.is_empty():
            continue
        value = edge_value(state, in_edge)
        if value is None:
            return None
        values[in_edge.dst_conn] = value
    if set(source.in_connectors) != set(values):
        return None
    return ast.unparse(tutil.RenameNames(values).visit(stmt.value))


def is_scalar_load(block: ControlFlowBlock) -> bool:
    """Whether ``block`` is a state that only copies array elements into transient scalars (``m = a[i]``)."""
    if not isinstance(block, SDFGState):
        return False
    arrays = block.sdfg.arrays
    return all(isinstance(n, nodes.AccessNode) for n in block.nodes()) and all(
        not edge.data.is_empty()
        and edge.data.wcr is None
        and isinstance(edge.src, nodes.AccessNode)
        and isinstance(edge.dst, nodes.AccessNode)
        and isinstance(arrays[edge.dst.data], data.Scalar)
        and arrays[edge.dst.data].transient
        and not isinstance(arrays[edge.src.data], data.Scalar)
        and block.in_degree(edge.dst) == 1
        for edge in block.edges()
    )


def scalar_values(blocks: Iterable[ControlFlowBlock]) -> dict[str, str]:
    """For each scalar that exactly one access node of the states in ``blocks`` writes (once, whole), the source of
    its value; a scalar written anywhere else in ``blocks`` or not computable is left out."""
    writers: dict[str, list[tuple[SDFGState, nodes.AccessNode]]] = {}
    for block in blocks:
        states = (
            [block]
            if isinstance(block, SDFGState)
            else [b for b in block.all_control_flow_blocks() if isinstance(b, SDFGState)]
        )
        for state in states:
            for node in state.data_nodes():
                if isinstance(state.sdfg.arrays[node.data], data.Scalar) and state.in_degree(node) > 0:
                    writers.setdefault(node.data, []).append((state, node))
    values: dict[str, str] = {}
    for name, found in writers.items():
        state, node = found[0]
        if len(found) == 1 and state.in_degree(node) == 1:
            value = edge_value(state, state.in_edges(node)[0])
            if value is not None:
                values[name] = value
    return values
