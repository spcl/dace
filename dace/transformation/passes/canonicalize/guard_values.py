# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The value a guard scalar holds, as Python source over array elements.

A condition that data computes reads a scalar (``m = a[i] > 0; if m``). A recognizer that needs the test as an
expression (find-first, segment checks) follows the scalar back through the pure tasklets that fill it.
"""

import ast

from dace import SDFG, data, symbolic
from dace.sdfg import nodes
from dace.sdfg import tasklet_utils as tutil
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, SDFGState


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


def reach(start: ControlFlowBlock, forward: bool) -> set[ControlFlowBlock]:
    """The blocks of ``start``'s region reachable from it along (or against) the region's edges."""
    region = start.parent_graph
    seen: set[ControlFlowBlock] = {start}
    stack = [start]
    while stack:
        block = stack.pop()
        for edge in region.out_edges(block) if forward else region.in_edges(block):
            nxt = edge.dst if forward else edge.src
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return seen


def states_between(load: SDFGState, before: ControlFlowBlock) -> list[SDFGState] | None:
    """The states that may run after ``load`` and before ``before`` (``before`` itself excluded, the states of a
    block holding them in full), or ``None`` when ``before`` holds ``load``."""

    def chain(block: ControlFlowBlock) -> list[ControlFlowBlock]:
        out = [block]
        while out[-1].parent_graph is not None and isinstance(out[-1].parent_graph, ControlFlowBlock):
            out.append(out[-1].parent_graph)
        return out[::-1]

    up_load, up_before = chain(load), chain(before)
    level = 0
    while level < min(len(up_load), len(up_before)) and up_load[level] is up_before[level]:
        level += 1
    if (
        level == 0
        or level == len(up_before)
        or level == len(up_load)
        or isinstance(up_load[level - 1], ConditionalBlock)
    ):
        return None
    first, last = up_load[level], up_before[level]
    blocks = (reach(first, True) & reach(last, False)) | {first, last}
    if last is before:
        blocks.discard(last)
    found: list[SDFGState] = []
    for block in blocks:
        if isinstance(block, SDFGState):
            found.append(block)
        else:
            found.extend(b for b in block.all_control_flow_blocks() if isinstance(b, SDFGState))
    return [s for s in found if s is not load]


def guard_source(sdfg: SDFG, name: str, before: ControlFlowBlock) -> str | None:
    """The value the transient scalar ``name`` holds when ``before`` runs, as Python source over array elements and
    scalar inputs, or ``None``.

    The scalar has exactly one writer in the whole SDFG, which stores one value and whose state dominates
    ``before``. No state between that load and ``before`` writes a container the value reads, so ``before`` sees the
    value the load saw (a scalar written twice, or an array rewritten in between, is refused).
    """
    desc = sdfg.arrays.get(name)
    if not isinstance(desc, data.Scalar) or not desc.transient:
        return None
    writers = [
        (state, node)
        for state in sdfg.states()
        for node in state.data_nodes()
        if node.data == name and state.in_degree(node) > 0
    ]
    if len(writers) != 1 or writers[0][0].in_degree(writers[0][1]) != 1:
        return None
    state, node = writers[0]
    dominators: dict[ControlFlowBlock, set[ControlFlowBlock]] = {}
    sdutil.get_control_flow_block_dominators(sdfg, all_dom=dominators)
    if state not in dominators[before]:
        return None
    value = edge_value(state, state.in_edges(node)[0])
    if value is None:
        return None
    read = {n.id for n in ast.walk(ast.parse(value, mode="eval")) if isinstance(n, ast.Name) and n.id in sdfg.arrays}
    between = states_between(state, before)
    if between is None:
        return None
    for other in between:
        if any(n.data in read and other.in_degree(n) > 0 for n in other.data_nodes()):
            return None
    return value
