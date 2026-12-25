# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Recompute an integer index table at each of its element reads instead of storing it.

``ix = idx_x + np.arange(ntx)`` read as ``vol[ix[a], iy[b], iz[c]]`` keeps ``ix`` as a table one map writes and
another map gathers from: every tap then loads its index from memory, and the compiler sees an indirect access
where the address is affine (``vol[idx_x + a, ...]``) and contiguous along the innermost tap. WarpX's field gather
stores 18 such tables per particle: recomputing them takes its CPU form from 0.80x to 1.25x numba on four cores.

A table qualifies when its writer is one tasklet of a map, ``X[p] = f(b, g(p))``, over loop-invariant inputs ``b``
the map reads from outside and scalars ``g(p)`` that input-free tasklets compute from the map parameters, and every
read is one element taken by a tasklet in the same state. Each read ``X[e] -> R`` becomes ``f(b, g(e)) -> R``, and
the table's write goes away. Legal because nothing in the state writes ``b``: each read sees the inputs the writer
saw. Applied to integer tables only, where the recomputation is an add or two against the load it replaces.
"""

import ast
import copy
from typing import Any

from dace import SDFG, dtypes, properties
from dace.frontend.python import astutils
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.state import SDFGState, is_written
from dace.sdfg.tasklet_utils import tasklet_assignment
from dace.transformation import pass_pipeline as ppl


def assigned_value(tasklet: nodes.Tasklet) -> ast.expr | None:
    """The right-hand side of a Python tasklet ``out = expr`` writing its one output, or ``None``."""
    assign = tasklet_assignment(tasklet)
    if assign is None:
        return None
    body, targets = [assign], assign.targets
    if not isinstance(targets[0], ast.Name) or list(tasklet.out_connectors) != [targets[0].id]:
        return None
    return body[0].value


class Table:
    """The table ``X`` its map's tasklet ``T`` writes at the parameters: invariant inputs and inlined scalars."""

    def __init__(self, state: SDFGState, node: nodes.AccessNode) -> None:
        self.state, self.node = state, node
        self.invariant: dict[str, Any] = {}  # T's connector -> its edge from the map entry
        self.inlined: dict[str, ast.expr] = {}  # T's connector -> the expression its scalar holds
        self.removable: list[nodes.Node] = []  # the scalars and tasklets that only feed T

    def match(self) -> bool:
        state, sdfg = self.state, self.state.sdfg
        desc = sdfg.arrays[self.node.data]
        if not desc.transient or desc.dtype not in dtypes.INT_TYPES or state.in_degree(self.node) != 1:
            return False
        if sum(1 for st in sdfg.states() for n in st.data_nodes() if n.data == self.node.data) != 1:
            return False
        exit_edge = state.in_edges(self.node)[0]
        # An empty edge only orders the table after the map: the map does not write it
        if not isinstance(exit_edge.src, nodes.MapExit) or exit_edge.data.wcr is not None or exit_edge.data.is_empty():
            return False
        self.exit_edge, self.exit = exit_edge, exit_edge.src
        self.entry = state.entry_node(self.exit)
        inner = [e for e in state.in_edges(self.exit) if e.dst_conn == "IN" + exit_edge.src_conn[3:]]
        if len(inner) != 1 or not isinstance(inner[0].src, nodes.Tasklet) or state.out_degree(inner[0].src) != 1:
            return False
        self.write, self.tasklet = inner[0], inner[0].src
        if self.write.data.wcr is not None or self.write.data.subset.num_elements() != 1:
            return False
        self.params = list(self.entry.map.params)
        self.value = assigned_value(self.tasklet)
        indices = [str(i) for i in self.write.data.subset.min_element()]
        if self.value is None or not set(self.params) <= set(indices):
            return False
        self.indices = indices
        for edge in state.in_edges(self.tasklet):
            if edge.data.is_empty() or edge.data.wcr is not None or edge.dst_conn is None:
                return False
            if edge.src is self.entry:
                free = {str(s) for s in edge.data.free_symbols}
                source = state.memlet_path(edge)[0].src
                # The reads hang off the writer's source node: only a write into that node may precede them
                writers = [n for n in state.data_nodes() if n.data == edge.data.data and is_written(state, n)]
                if free & set(self.params) or any(n is not source for n in writers):
                    return False
                # The reads route from that node through their own map entries only
                if state.entry_node(source) is not state.entry_node(self.node):
                    return False
                self.invariant[edge.dst_conn] = edge
            elif not self.match_scalar(edge):
                return False
        return self.reads() is not None

    def match_scalar(self, edge: Any) -> bool:
        """``edge`` brings a scope scalar an input-free tasklet computes from the map parameters."""
        state, scalar = self.state, edge.src
        if not isinstance(scalar, nodes.AccessNode) or state.out_degree(scalar) != 1 or state.in_degree(scalar) != 1:
            return False
        source = state.in_edges(scalar)[0].src
        if not isinstance(source, nodes.Tasklet) or any(not e.data.is_empty() for e in state.in_edges(source)):
            return False
        value = assigned_value(source)
        if value is None or state.out_degree(source) != 1 or state.sdfg.arrays[scalar.data].total_size != 1:
            return False
        self.inlined[edge.dst_conn] = value
        self.removable += [scalar, source]
        return True

    def reads(self) -> list[list[Any]] | None:
        """The memlet path of every read: through map entries only, ending at a tasklet taking one element."""
        paths = []
        for edge in self.state.out_edges(self.node):
            path = self.state.memlet_path(edge)
            last = path[-1]
            if not isinstance(last.dst, nodes.Tasklet) or last.data.subset.num_elements() != 1:
                return None
            if any(not isinstance(e.dst, nodes.MapEntry) for e in path[:-1]):
                return None
            paths.append(path)
        return paths or None


def recompute_at(table: Table, path: list[Any]) -> None:
    """Replace the read ``path`` of ``table`` by the writer's expression at the read's indices."""
    state, sdfg = table.state, table.state.sdfg
    read = path[-1]
    at = dict(zip(table.indices, (str(i) for i in read.data.subset.min_element())))
    replacements = {p: f"({at[p]})" for p in table.params}
    inlined = {
        conn: astutils.ASTFindReplace(dict(replacements)).visit(copy.deepcopy(value))
        for conn, value in table.inlined.items()
    }
    value = astutils.ASTFindReplace(dict(inlined)).visit(copy.deepcopy(table.value))
    out = next(iter(table.tasklet.out_connectors))
    code = f"{out} = {astutils.unparse(value)}"
    tasklet = state.add_tasklet(
        table.tasklet.label + "_at_read",
        {conn: table.tasklet.in_connectors[conn] for conn in table.invariant},
        {out: table.tasklet.out_connectors[out]},
        code,
    )
    for conn, edge in table.invariant.items():
        # The element the writer read, from the node outside its map, through the reader's map entries
        source = state.memlet_path(edge)[0].src
        state.add_memlet_path(
            source, *[e.dst for e in path[:-1]], tasklet, memlet=copy.deepcopy(edge.data), dst_conn=conn
        )
    if not table.invariant and len(path) > 1:
        # Without an input, only an ordering edge keeps the recomputation in the reader's scope
        state.add_nedge(path[-2].dst, tasklet, Memlet())
    name = sdfg.add_scalar(
        table.node.data + "_at",
        sdfg.arrays[table.node.data].dtype,
        transient=True,
        lifetime=dtypes.AllocationLifetime.Automatic,
        find_new_name=True,
    )[0]
    value_node = state.add_access(name)
    state.add_edge(tasklet, out, value_node, None, Memlet(f"{name}[0]"))
    state.add_edge(value_node, None, read.dst, read.dst_conn, Memlet(f"{name}[0]"))
    sdutil.remove_edge_and_dangling_path(state, read)


def remove_writer(table: Table) -> None:
    """Remove the table's write from its map, and the map when nothing else is left in it."""
    state = table.state
    for edge in list(state.in_edges(table.tasklet)):
        sdutil.remove_edge_and_dangling_path(state, edge)
    conn = table.exit_edge.src_conn[4:]
    state.remove_edge(table.write)
    state.remove_edge(table.exit_edge)
    table.exit.remove_in_connector("IN_" + conn)
    table.exit.remove_out_connector("OUT_" + conn)
    for node in [table.tasklet, *table.removable, table.node]:
        if node in state.nodes():
            state.remove_node(node)
    if all(n is table.exit for n in state.scope_children()[table.entry]):
        for node in (table.entry, table.exit):
            for edge in list(state.all_edges(node)):
                sdutil.remove_edge_and_dangling_path(state, edge)
            if node in state.nodes():
                state.remove_node(node)
    state.sdfg.remove_data(table.node.data, validate=False)


@properties.make_properties
class RecomputeIndexTables(ppl.Pass):
    """Recompute integer index tables at their element reads (module docstring)."""

    CATEGORY: str = "CPU Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> set:
        return set()

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Recompute every qualifying table; returns how many, or ``None``."""
        applied = 0
        for sd in sdfg.all_sdfgs_recursive():
            for state in sd.states():
                for node in list(state.data_nodes()):
                    if node not in state.nodes():
                        continue
                    table = Table(state, node)
                    if not table.match():
                        continue
                    for path in table.reads():
                        recompute_at(table, path)
                    remove_writer(table)
                    applied += 1
        return applied or None
