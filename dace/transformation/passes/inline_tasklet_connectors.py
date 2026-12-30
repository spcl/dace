# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Rewrites Python tasklet bodies of the readable CPU generator to access containers directly: a connector ``__in1``
becomes ``A[__i0, __i1]``, the lower bounds of its memlet. Connectors and memlet edges stay.

A connector keeps its copy only if a direct access is no equivalent:

- it moves no single known element, or its type is a pointer to more data or a vector,
- its output is a reduction, or it ends in a stream, a structure or the binding of a reference,
- the tasklet reads the element after it stored to it, or a nested scope of the body reuses the connector's name,
- a local of the body has the name of the container or of an index symbol,
- the container's name is no Python name,
- the container is a constant of the SDFG, which may have another C++ type or be a bare value, or shared memory of a
  GPU kernel, which the CUDA generator renames later,
- the body asks for the type of the connector: ``decltype`` of an element is a reference,
- the body is not Python, or belongs to the SVE generator, which has its own printer.
"""

import ast
import keyword

from dace import Memlet, dtypes, subsets, symbolic
from dace import data as dt
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.scope import is_in_scope
from dace.sdfg.sdfg import SDFG, memoize_facts
from dace.sdfg.state import SDFGState, SymbolResolver
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.gpu_shared_memory import is_shared_container


class InlineTaskletConnectors(ppl.Pass):
    """Rewrites eligible tasklet connectors into direct array accesses."""

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Tasklets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results) -> set[str] | None:
        """:returns: The labels of the rewritten tasklets, or None if there are none."""
        tasklets = [(node, state) for node, state in sdfg.all_nodes_recursive() if isinstance(node, nodes.Tasklet)]
        # One resolver and one facts memo serve every tasklet: only tasklet bodies change
        resolver = SymbolResolver()
        rewritten = set()
        with memoize_facts(sdfg):
            for node, state in tasklets:
                if inline_accesses(node, direct_accesses(state, node, resolver)):
                    rewritten.add(node.label)
        return rewritten or None


def direct_accesses(state: SDFGState, node: nodes.Tasklet, resolver: SymbolResolver) -> dict[str, Memlet]:
    """The memlets of the connectors that the body of ``node`` can replace by a direct access."""
    sdfg = state.sdfg
    if node.language != dtypes.Language.Python or is_in_scope(sdfg, state, node, [dtypes.ScheduleType.SVE_Map]):
        return {}
    body = ast.parse(node.code.as_string)
    fixed = fixed_names(body)
    # Locals of the body hide a container or an index symbol of the same name
    hiding = fixed | {n.id for n in ast.walk(body) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    edges = {e.dst_conn: e for e in state.in_edges(node)} | {e.src_conn: e for e in state.out_edges(node)}
    edges = {conn: edge for conn, edge in edges.items() if conn and edge.data.data in sdfg.arrays}
    direct = {
        conn: edge.data
        for conn, edge in edges.items()
        if conn not in fixed
        and is_direct_access(state, node, edge, body)
        and hiding.isdisjoint({edge.data.data, *map(str, edge.data.subset.free_symbols)})
    }
    outputs = set(direct) & set(node.out_connectors)
    # An output that is already direct is stored by the name of its container
    stores = outputs | {direct[conn].data for conn in outputs}
    late = [c for c in direct if c in node.in_connectors and reads_after_write(body.body, c, stores)]
    # A pointer or a reference to an element is used in the middle of the body, a copy before or after it
    used_in_body = [
        edge
        for conn, edge in edges.items()
        if conn not in direct and (edge.data.dynamic or isinstance(connector_type(node, edge), dtypes.pointer))
    ]
    if not direct or not (late or used_in_body):
        return direct
    # The facts of the scope are derived only where an order matters
    facts = resolver.facts_at(state, node)
    # An input that is read after an aliased element was stored keeps the copy made before the body
    for conn in late:
        aliased = {name: direct[name] for name in outputs if may_overlap(sdfg, direct[conn], direct[name], facts)}
        if reads_after_write(body.body, conn, {*aliased, *(memlet.data for memlet in aliased.values())}):
            del direct[conn]
    return {
        conn: memlet
        for conn, memlet in direct.items()
        if not any(
            (edge.src is node or conn in node.out_connectors) and may_overlap(sdfg, memlet, edge.data, facts)
            for edge in used_in_body
        )
    }


def connector_type(node: nodes.Tasklet, edge: MultiConnectorEdge) -> dtypes.typeclass:
    return node.out_connectors[edge.src_conn] if edge.src is node else node.in_connectors[edge.dst_conn]


def is_direct_access(state: SDFGState, node: nodes.Tasklet, edge: MultiConnectorEdge, body: ast.AST) -> bool:
    """Whether ``edge`` moves one known element between ``node`` and an access node of an array or a scalar."""
    memlet = edge.data
    desc = state.sdfg.arrays.get(memlet.data)
    if not isinstance(desc, (dt.Array, dt.Scalar)) or isinstance(desc, dt.ContainerArray):
        return False
    if memlet.data in state.sdfg.constants or is_shared_container(desc):
        return False
    if not memlet.data.isidentifier() or keyword.iskeyword(memlet.data):
        return False
    if memlet.wcr is not None or not isinstance(memlet.subset, subsets.Range) or memlet.subset.num_elements() != 1:
        return False
    path = state.memlet_path(edge)
    if (
        not isinstance(path[-1].dst if edge.src is node else path[0].src, nodes.AccessNode)
        or path[-1].dst_conn == "set"
    ):
        return False
    conntype = connector_type(node, edge)
    if isinstance(conntype, dtypes.pointer):
        # A dynamic output is a pointer to its element. A body that only stores to it does not need the address.
        names = [n for n in ast.walk(body) if isinstance(n, ast.Name) and n.id == edge.src_conn]
        return edge.src is node and memlet.dynamic and all(isinstance(n.ctx, ast.Store) for n in names)
    return not isinstance(conntype, dtypes.vector)


def may_overlap(sdfg: SDFG, first: Memlet, second: Memlet, facts: symbolic.Facts = symbolic.Facts.none()) -> bool:
    """Whether two memlets may name the same memory where ``facts`` hold."""
    if first.data == second.data:
        if None in (first.subset, second.subset):
            return True
        return subsets.intersects(first.subset, second.subset, facts) is not symbolic.Truth.FALSE
    descs = [sdfg.arrays[memlet.data] for memlet in (first, second)]
    return any(isinstance(desc, (dt.View, dt.Reference)) for desc in descs) or all(desc.may_alias for desc in descs)


def fixed_names(tree: ast.AST) -> set[str]:
    """Names that a nested scope of a tasklet body binds (parameters, functions, comprehension targets), and names whose
    type the body asks for."""
    names: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.arg):
            names.add(n.arg)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(n.name)
        elif isinstance(n, ast.comprehension):
            names.update(t.id for t in ast.walk(n.target) if isinstance(t, ast.Name))
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "decltype":
            names.update(t.id for t in ast.walk(n) if isinstance(t, ast.Name))
    return names


def reads_after_write(body: list[ast.stmt], read: str, writers: set[str]) -> bool:
    """Whether a statement of ``body`` may read ``read`` after one of ``writers`` was stored."""
    written = False
    for stmt in body:
        walked = list(ast.walk(stmt))
        reads = any(isinstance(n, ast.Name) and n.id == read for n in walked)
        stores = any(stored_name(n) in writers for n in walked)
        # A plain assignment evaluates its whole value first; a walrus inside it stores early
        reads_first = isinstance(stmt, (ast.Assign, ast.AugAssign, ast.AnnAssign)) and not any(
            isinstance(n, ast.NamedExpr) for n in walked
        )
        if reads and (written or (stores and not reads_first)):
            return True
        written = written or stores
    return False


def stored_name(n: ast.AST) -> str | None:
    if not isinstance(n, (ast.Name, ast.Subscript)) or not isinstance(n.ctx, ast.Store):
        return None
    base = n if isinstance(n, ast.Name) else n.value
    return base.id if isinstance(base, ast.Name) else None


def inline_accesses(node: nodes.Tasklet, accesses: dict[str, Memlet]) -> bool:
    """Replaces the connectors in the body of ``node`` by their accesses. Returns whether the body names any."""
    if not accesses:
        return False
    tree = ast.parse(node.code.as_string)
    named = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} & accesses.keys()
    if not named:
        return False
    node.code = CodeBlock(ast.unparse(ConnectorInliner(accesses).visit(tree)), node.language)
    node.ignored_symbols = set(node.ignored_symbols) | {accesses[conn].data for conn in named}
    return True


class ConnectorInliner(ast.NodeTransformer):
    """Replaces a connector ``conn``, or ``conn[0]`` as a whole, by the element its memlet names."""

    def __init__(self, accesses: dict[str, Memlet]):
        self.accesses = accesses

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        if isinstance(node.value, ast.Name) and node.value.id in self.accesses:
            return self.visit_Name(node.value)
        return self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id not in self.accesses:
            return node
        memlet = self.accesses[node.id]
        indices = ", ".join(str(begin) for begin, _, _ in memlet.subset.ranges)
        return ast.parse(f"{memlet.data}[{indices}]", mode="eval").body
