# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The value a guard scalar holds, as Python source over array elements.

A condition that data computes reads a scalar (``m = a[i] > 0; if m``). A recognizer that needs the test as an
expression (find-first, segment checks) follows the scalar back through the pure tasklets that fill it.
"""

import ast
from typing import Any

from ordered_set import OrderedSet

from dace import SDFG, data, dtypes, symbolic
from dace.sdfg import nodes, type_inference
from dace.sdfg import tasklet_utils as tutil
from dace.sdfg.analysis import cfg as cfg_analysis
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    ControlFlowBlock,
    LoopRegion,
    ReturnBlock,
    SDFGState,
    is_written,
)
from dace.transformation.passes.analysis import loop_analysis, scopes

#: Expression nodes a load may hold: nothing a skipped iteration could trip on (a division, a call).
SAFE_LOAD_NODES = (
    ast.Expression,
    ast.Name,
    ast.Constant,
    ast.Subscript,
    ast.Tuple,
    ast.Load,
    ast.BinOp,
    ast.UnaryOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.USub,
    # Comparisons and boolean operators cannot trap.
    ast.Compare,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.Not,
)

#: Per scalar, the states that write it and the access nodes they write it through.
ScalarWriters = dict[str, list[tuple[SDFGState, nodes.AccessNode]]]


def keeps_value(source: dtypes.typeclass | None, target: dtypes.typeclass) -> bool:
    """Whether storing a ``source`` value in a ``target`` scalar changes neither the value nor later arithmetic."""
    return source == target or source == dtypes.bool_


def written_value(state: SDFGState, node: nodes.AccessNode) -> tuple[str, dtypes.typeclass | None] | None:
    """The Python source of the one unconditional plain write to ``node`` and its type before the store converts it."""
    edges = [edge for edge in state.in_edges(node) if not edge.data.is_empty()]
    if len(edges) != 1 or edges[0].data.wcr is not None or edges[0].data.dynamic:
        return None
    sdfg = state.sdfg
    edge = edges[0]
    if isinstance(edge.src, nodes.AccessNode):
        source = element_read(state, edge)
        return None if source is None else (source, sdfg.arrays[edge.src.data].dtype)
    tasklet = edge.src
    if not isinstance(tasklet, nodes.Tasklet) or tasklet.has_side_effects(sdfg):
        return None
    stmt = tutil.tasklet_assignment(tasklet)
    if stmt is None or not isinstance(stmt.targets[0], ast.Name) or stmt.targets[0].id != edge.src_conn:
        return None
    values: dict[str, str] = {}
    types: dict[str, dtypes.typeclass] = {}
    for read in state.in_edges(tasklet):
        if read.data.is_empty():
            continue
        value = element_read(state, read) if isinstance(read.src, nodes.AccessNode) else None
        if value is None:
            return None
        values[read.dst_conn] = value
        types[read.dst_conn] = sdfg.arrays[read.src.data].dtype
    if set(tasklet.in_connectors) != set(values):
        return None
    types.update(scopes.enclosing_region_symbols(state, sdfg.symbols))
    value_type = type_inference.infer_expr_type(stmt.value, types)
    return ast.unparse(tutil.RenameNames(values).visit(stmt.value)), value_type


def scalar_value(state: SDFGState, node: nodes.AccessNode) -> str | None:
    """The Python source of what ``state`` stores in the scalar ``node``: a :func:`written_value` the store keeps."""
    written = written_value(state, node)
    if written is None:
        return None
    source, value_type = written
    stored = state.sdfg.arrays[node.data].dtype
    value = ast.parse(source, mode="eval").body
    if isinstance(value, ast.Constant):
        return source if stored.type(value.value) == value.value else None
    return source if keeps_value(value_type, stored) else None


def element_read(state: SDFGState, edge: MultiConnectorEdge) -> str | None:
    """The Python source of the one element or scalar ``edge`` reads from its access node."""
    source = edge.src
    if isinstance(state.sdfg.arrays[source.data], data.Scalar):
        return scalar_value(state, source) if is_written(state, source) else source.data
    subset = edge.data.get_src_subset(edge, state)
    if subset is None or subset.num_elements() != 1:
        return None
    return f"{source.data}[{', '.join(symbolic.symstr(begin) for begin, end, step in subset.ndrange())}]"


def scalar_loads(state: SDFGState, sdfg: SDFG) -> tuple[OrderedSet[str], list[tuple[str, Any]]] | None:
    """The transient scalars ``state`` writes and the ``(container, subset)`` pairs it reads, when loading them is all
    it does, so that running it again gives the same scalars: access nodes and tasklets of trap-free code only, no
    accumulation and no read that moves data (a stream) or hides it (a view); else None."""
    written: OrderedSet[str] = OrderedSet()
    for node in state.nodes():
        if isinstance(node, nodes.Tasklet):
            if node.code.language != dtypes.Language.Python or any(
                not isinstance(n, SAFE_LOAD_NODES + (ast.Module, ast.Assign, ast.Store))
                for n in ast.walk(ast.parse(node.code.as_string))
            ):
                return None
        elif not isinstance(node, nodes.AccessNode):
            return None
        elif is_written(state, node):
            desc = sdfg.arrays[node.data]
            if not desc.transient or not isinstance(desc, data.Scalar):
                return None
            written.add(node.data)
    for edge in state.edges():
        if edge.data.is_empty() or not isinstance(edge.src, nodes.AccessNode):
            continue
        carried = edge.src.data in written and not is_written(state, edge.src)
        if carried or isinstance(sdfg.arrays[edge.src.data], (data.Stream, data.View)):
            return None
    if any(edge.data.wcr is not None for edge in state.edges()):
        return None
    reads = [
        (e.src.data, e.data.get_src_subset(e, state))
        for e in state.edges()
        if isinstance(e.src, nodes.AccessNode) and e.src.data not in written and not e.data.is_empty()
    ]
    return written, reads


def reach(start: ControlFlowBlock, forward: bool) -> set[ControlFlowBlock]:
    """The blocks of ``start``'s region reachable from it along (or against) the region's edges, itself included."""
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


def dominates(first: ControlFlowBlock, last: ControlFlowBlock) -> bool:
    """Whether every path through their common region that reaches ``last`` runs ``first`` before it."""
    idom = cfg_analysis.block_immediate_dominators(first.parent_graph)
    while last is not first and idom[last] is not last:
        last = idom[last]
    return last is first


def region_chain(block: ControlFlowBlock) -> list[ControlFlowBlock]:
    """``block`` and the regions around it in its SDFG, outermost first (the SDFG itself left out)."""
    chain = [block]
    while not isinstance(chain[-1].parent_graph, SDFG):
        chain.append(chain[-1].parent_graph)
    return chain[::-1]


def changed_between(load: SDFGState, before: ControlFlowBlock) -> set[str] | None:
    """The containers and symbols that may change after ``load`` and before ``before`` runs, or ``None`` when
    ``before`` may run without ``load`` having run in the same iteration."""
    up_load, up_before = region_chain(load), region_chain(before)
    level = 0
    while level < min(len(up_load), len(up_before)) and up_load[level] is up_before[level]:
        level += 1
    if level == len(up_load) or level == len(up_before):
        return None
    first, last = up_load[level], up_before[level]
    if isinstance(first.parent_graph, ConditionalBlock) or not dominates(first, last):
        return None
    blocks: list[ControlFlowBlock] = []
    changed: set[str] = set()
    # The rest of each plain region around the load runs after it: the load must be on every path that leaves one
    for block in up_load[level + 1 :]:
        region = block.parent_graph
        if isinstance(region, (LoopRegion, ConditionalBlock)):
            return None
        leaving = [b for b in region.sink_nodes() if not isinstance(b, (BreakBlock, ContinueBlock, ReturnBlock))]
        if not all(dominates(block, sink) for sink in leaving):
            return None
        after = reach(block, True)
        blocks.extend(after - {block})
        changed.update(name for edge in region.edges() if edge.src in after for name in edge.data.assignments)
    after, ahead = reach(first, True), reach(last, False)
    region = first.parent_graph
    changed.update(
        name for edge in region.edges() if edge.src in after and edge.dst in ahead for name in edge.data.assignments
    )
    blocks.extend(b for b in (after & ahead) | {last} if b is not first and b is not before)
    for block in blocks:
        if isinstance(block, AbstractControlFlowRegion):
            changed |= loop_analysis.assigned_symbols(block)
            states = block.states()
        else:
            states = [block] if isinstance(block, SDFGState) else []
        changed.update(n.data for state in states for n in state.data_nodes() if is_written(state, n))
    return changed


def scalar_writers(sdfg: SDFG) -> ScalarWriters:
    """Every write to a transient scalar of ``sdfg``."""
    writers: ScalarWriters = {}
    for state in sdfg.states():
        for node in state.data_nodes():
            desc = sdfg.arrays[node.data]
            if isinstance(desc, data.Scalar) and desc.transient and is_written(state, node):
                writers.setdefault(node.data, []).append((state, node))
    return writers


def guard_source(sdfg: SDFG, name: str, before: ControlFlowBlock, writers: ScalarWriters | None = None) -> str | None:
    """The value the transient scalar ``name`` holds when ``before`` runs, as Python source over array elements and
    scalar inputs, or ``None``.

    The scalar has one writer in the whole SDFG: a plain write of one value of the scalar's type, in a state that runs
    before every ``before``. Nothing the value reads (container or symbol) changes in that state or on the way to
    ``before``, so evaluating the source there gives the stored value.

    :param sdfg: The SDFG that owns the scalar.
    :param name: The scalar.
    :param before: The block that reads it.
    :param writers: The :func:`scalar_writers` of ``sdfg``, for a caller that asks about many scalars.
    :returns: The Python source of the value, or ``None``.
    """
    desc = sdfg.arrays.get(name)
    if not isinstance(desc, data.Scalar) or not desc.transient:
        return None
    found = (scalar_writers(sdfg) if writers is None else writers).get(name, [])
    if len(found) != 1 or found[0][0].entry_node(found[0][1]) is not None:
        return None
    state, node = found[0]
    value = scalar_value(state, node)
    if value is None:
        return None
    read = {n.id for n in ast.walk(ast.parse(value, mode="eval")) if isinstance(n, ast.Name)}
    if any(n.data in read and is_written(state, n) for n in state.data_nodes()):
        return None
    changed = changed_between(state, before)
    return None if changed is None or read & changed else value


def edge_value(loop: LoopRegion, name: str, before: ControlFlowBlock) -> str | None:
    """The right-hand side the symbol ``name`` holds when ``before`` runs in an iteration of ``loop``, or ``None``: its
    one assignment in the loop runs before every ``before``, and nothing it reads changes on the way."""
    edges = [edge for edge in loop.all_interstate_edges() if name in edge.data.assignments]
    if len(edges) != 1 or any(
        isinstance(region, LoopRegion) and region.loop_variable == name for region in loop.all_control_flow_regions()
    ):
        return None
    edge = edges[0]
    region = edge.src.parent_graph
    last = next((block for block in region_chain(before) if block.parent_graph is region), None)
    if last is None or region.in_degree(edge.dst) != 1 or edge.dst is region.start_block:
        return None
    if not dominates(edge.dst, last):
        return None
    value = edge.data.assignments[name]
    tree = ast.parse(value, mode="eval")
    sdfg = loop.sdfg
    stored = sdfg.symbols.get(name)
    types = dict(scopes.enclosing_region_symbols(edge.src, sdfg.symbols))
    types.update((container, desc.dtype) for container, desc in sdfg.arrays.items())
    value_type = type_inference.infer_expr_type(tree.body, types)
    if stored is not None and value_type not in dtypes.INTEGER_TYPES and not keeps_value(value_type, stored):
        return None
    changed = changed_between(edge.src, before)
    read = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    return None if changed is None or read & changed else value


def loop_input_expression(expr: str, loop: LoopRegion, before: ControlFlowBlock, keep: set[str]) -> str | None:
    """``expr`` as ``before`` reads it in an iteration of ``loop``, over the loop variable and names the loop does not
    change: every scalar the loop writes and symbol it assigns is replaced by its :func:`guard_source` or
    :func:`edge_value`. ``None`` when one has no such value. The names in ``keep`` stay."""
    sdfg = loop.sdfg
    symbols = set(loop_analysis.assigned_symbols(loop)) - {loop.loop_variable}
    written = {node.data for state in loop.states() for node in state.data_nodes() if is_written(state, node)}
    changed = (symbols | written) - keep
    writers: ScalarWriters | None = None
    # Each round goes one definition back in the iteration, so the rounds end.
    while True:
        tree = ast.parse(expr, mode="eval")
        names = sorted({node.id for node in ast.walk(tree) if isinstance(node, ast.Name)} & changed)
        if not names:
            return expr
        values: dict[str, str] = {}
        for name in names:
            if name in symbols:
                value = edge_value(loop, name, before)
            else:
                writers = scalar_writers(sdfg) if writers is None else writers
                value = guard_source(sdfg, name, before, writers)
            if value is None:
                return None
            values[name] = value
        expr = ast.unparse(tutil.RenameNames(values).visit(tree))


def loop_guard_values(sdfg: SDFG, loop: LoopRegion) -> dict[str, str]:
    """The :func:`guard_source` of each scalar ``loop`` writes and its branch conditions or interstate edges read,
    where every one of those reads sees that value."""
    readers: list[tuple[ControlFlowBlock, set[str]]] = [
        (edge.dst, edge.data.read_symbols()) for edge in loop.all_interstate_edges()
    ]
    for region in loop.all_control_flow_regions():
        if isinstance(region, ConditionalBlock):
            for condition, _ in region.branches:
                if condition is not None:
                    readers.append((region, {str(name) for name in condition.get_free_symbols()}))
    readers = [(block, names & sdfg.arrays.keys()) for block, names in readers]
    if not any(names for block, names in readers):
        return {}
    writers = scalar_writers(sdfg)
    inside = set(loop.states())
    written = {name for name, found in writers.items() if found[0][0] in inside}
    values: dict[str, str | None] = {}
    for block, names in readers:
        for name in sorted(names & written):
            if values.get(name, "") is not None:
                values[name] = guard_source(sdfg, name, block, writers)
    return {name: value for name, value in values.items() if value is not None}
