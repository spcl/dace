# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Rewrites Python tasklet bodies of the readable CPU generator to access arrays directly: an inlined connector
``__in1`` becomes ``A[__i0, __i1]``, the memlet subset's lower bounds. Connectors and memlet edges stay.

Supports single-element accesses to plain arrays, views and scalars. Does not inline WCR outputs, pointer or
vector connectors, dynamic memlets, references, streams, container arrays, shared GPU containers, SDFG
constants or non-Python bodies (C++ bodies are inlined by ``ExperimentalCPUCodeGen``).
"""

import ast
import keyword
import warnings

from dace import data as dt
from dace import dtypes, subsets, symbolic
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.scope import is_in_scope
from dace.sdfg.sdfg import SDFG, memoize_facts
from dace.sdfg.state import SDFGState, SymbolResolver
from dace.transformation import pass_pipeline as ppl
from dace.transformation.pass_pipeline import Modifies
from dace.transformation.passes.gpu_shared_memory import is_shared_container


class InlineTaskletConnectors(ppl.Pass):
    """Rewrites eligible tasklet connectors into direct array accesses."""

    def modifies(self) -> Modifies:
        return Modifies.Tasklets

    def should_reapply(self, modified: Modifies) -> bool:
        return False

    def plan(self, sdfg: SDFG) -> tuple[list[tuple[nodes.Tasklet, dict[str, tuple[str, list[str]]]]], set[str]]:
        """The inlining plan and the containers it may be applied to.

        The tasklet that writes a transient may also declare it, so a transient is inlined only if every tasklet
        touching it can be inlined. An argument is declared by the signature, so each tasklet stands alone.

        :param sdfg: the SDFG to plan over.
        :returns: ``(plans, safe)``: the per-tasklet connector accesses, and the inlinable containers.
        """
        # Planning rewrites nothing, so one resolver and one facts memo serve every tasklet: the facts of a scope are
        # derived once, not once per tasklet in it.
        with memoize_facts(sdfg):
            return self._plan(sdfg, SymbolResolver())

    def _plan(
        self, sdfg: SDFG, resolver: SymbolResolver
    ) -> tuple[list[tuple[nodes.Tasklet, dict[str, tuple[str, list[str]]]]], set[str]]:
        """:meth:`plan`, resolving the facts at each tasklet through ``resolver``."""
        plans: list[tuple[nodes.Tasklet, dict[str, tuple[str, list[str]]]]] = []
        named: set[str] = set()
        touched: dict[str, int] = {}
        inlinable: dict[str, int] = {}
        for node, parent in sdfg.all_nodes_recursive():
            if not isinstance(node, nodes.Tasklet):
                continue
            state = parent
            for is_output, edges in ((False, state.in_edges(node)), (True, state.out_edges(node))):
                for edge in edges:
                    if edge.data is None or not edge.data.data:
                        continue
                    if binds_base_pointer(node, edge, is_output) or not is_transient(state.sdfg, edge.data.data):
                        continue
                    touched[edge.data.data] = touched.get(edge.data.data, 0) + 1
            try:
                accesses = self.plan_tasklet(state.sdfg, state, node, resolver)
            except Exception as ex:  # noqa: BLE001
                warnings.warn(
                    f"InlineTaskletConnectors: left tasklet {node.label!r} in classic form: {type(ex).__name__}: {ex}"
                )
                accesses = {}
            for data, _ in accesses.values():
                named.add(data)
                if is_transient(state.sdfg, data):
                    inlinable[data] = inlinable.get(data, 0) + 1
            if accesses:
                plans.append((node, accesses))
        return plans, {data for data in named if inlinable.get(data, 0) == touched.get(data, 0)}

    def apply_pass(self, sdfg: SDFG, pipeline_results) -> set[str] | None:
        plans, safe = self.plan(sdfg)

        inlined_tasklets: set[str] = set()
        for node, accesses in plans:
            accesses = {conn: acc for conn, acc in accesses.items() if acc[0] in safe}
            if not accesses:
                continue
            try:
                if self.apply_plan(node, accesses):
                    inlined_tasklets.add(node.label)
            except Exception as ex:  # noqa: BLE001
                warnings.warn(
                    f"InlineTaskletConnectors: left tasklet {node.label!r} in classic form: {type(ex).__name__}: {ex}"
                )
        return inlined_tasklets or None

    def connector_access(
        self, osdfg: SDFG, state, node: nodes.Tasklet, edge, is_output: bool
    ) -> tuple[str, str, list[str]] | None:
        """``(connector, data, per-dimension indices)`` if ``edge``'s connector can be inlined, else None."""
        conn = edge.src_conn if is_output else edge.dst_conn
        if not conn:
            return None
        # No pointer or vector connectors
        conntype = node.out_connectors[conn] if is_output else node.in_connectors[conn]
        if isinstance(conntype, (dtypes.pointer, dtypes.vector)):
            return None
        memlet = edge.data
        if memlet.data is None or memlet.data not in osdfg.arrays:
            return None
        # Only accesses to an access node, not tasklet-to-tasklet connectors
        path = state.memlet_path(edge)
        far = path[0].src if not is_output else path[-1].dst
        if not isinstance(far, nodes.AccessNode):
            return None
        desc = osdfg.arrays[memlet.data]
        # Plain arrays, views and scalars only: ArrayReference subclasses Array, so it is excluded explicitly
        if not isinstance(desc, (dt.Array, dt.Scalar)) or isinstance(desc, (dt.Reference, dt.ContainerArray)):
            return None
        # No shared GPU containers, which the CUDA preprocess may rename
        if is_shared_container(desc):
            return None
        # No WCR outputs
        if is_output and memlet.wcr is not None:
            return None
        # No SDFG constants
        if memlet.data in osdfg.constants:
            return None
        # No dynamic accesses
        if memlet.dynamic:
            return None
        # Only containers named by a Python identifier that is no keyword
        if not memlet.data.isidentifier() or keyword.iskeyword(memlet.data):
            return None
        subset = memlet.subset
        if subset is None or subset.num_elements() != 1:
            # Only single-element accesses
            return None
        # The per-dimension index is the start of each range
        indices = [str(rng[0]) for rng in subset.ranges]
        return (conn, memlet.data, indices)

    def plan_tasklet(
        self, osdfg: SDFG, state, node: nodes.Tasklet, resolver: SymbolResolver | None = None
    ) -> dict[str, tuple[str, list[str]]]:
        """The connectors of ``node`` that can be inlined. Does not modify ``node``.

        :param resolver: The ``SymbolResolver`` of the ongoing plan; one is made if not given.
        """
        in_acc: dict[str, tuple[str, list[str]]] = {}
        out_acc: dict[str, tuple[str, list[str]]] = {}
        in_subset: dict[str, subsets.Subset] = {}
        out_subset: dict[str, subsets.Subset] = {}
        for edge in state.in_edges(node):
            info = self.connector_access(osdfg, state, node, edge, is_output=False)
            if info is not None:
                conn, data, indices = info
                in_acc[conn] = (data, indices)
                in_subset[conn] = edge.data.subset
        for edge in state.out_edges(node):
            info = self.connector_access(osdfg, state, node, edge, is_output=True)
            if info is not None:
                conn, data, indices = info
                out_acc[conn] = (data, indices)
                out_subset[conn] = edge.data.subset

        # An inout connector is inlined only if both sides are inlinable and access the same element
        inout = set(node.in_connectors) & set(node.out_connectors)
        accesses: dict[str, tuple[str, list[str]]] = {}
        for name in set(in_acc) | set(out_acc):
            if name in inout:
                if name in in_acc and name in out_acc and in_acc[name] == out_acc[name]:
                    accesses[name] = in_acc[name]
            else:
                accesses[name] = in_acc.get(name, out_acc.get(name))

        # Only Python bodies
        if node.language != dtypes.Language.Python:
            return {}
        # Not in SVE maps
        if is_in_scope(osdfg, state, node, [dtypes.ScheduleType.SVE_Map]):
            return {}

        # A local of the body hides a container of the same name
        stored = {n.id for stmt in node.code.code for n in ast.walk(stmt) if isinstance(n, ast.Name) and is_store(n)}
        accesses = {name: access for name, access in accesses.items() if access[0] not in stored}
        for name in reads_after_writes_through_views(state, node, [name for name in accesses if name in in_acc]):
            del accesses[name]

        candidates = [name for name in in_acc if name not in inout and name in accesses]
        # Only an input sharing its container with another output can alias: the facts of the scope (a derivation per
        # state) are needed for no other tasklet
        written = {out_acc[other][0] for other in out_acc}
        if any(in_acc[name][0] in written for name in candidates):
            for name in reads_after_aliased_writes(
                node,
                candidates,
                in_acc,
                out_acc,
                in_subset,
                out_subset,
                (resolver if resolver is not None else SymbolResolver()).facts_at(state, node),
            ):
                del accesses[name]
        partial = partly_inlined_updates(state, node, set(accesses))
        return {name: access for name, access in accesses.items() if access[0] not in partial}

    def apply_plan(self, node: nodes.Tasklet, accesses: dict[str, tuple[str, list[str]]]) -> bool:
        """Rewrites ``node``'s body for the planned connectors."""
        new_code, inlined = self.rewrite_python(node, accesses)
        if not inlined:
            return False
        node.code = CodeBlock(new_code, node.language)
        node.ignored_symbols = set(node.ignored_symbols) | {accesses[c][0] for c in inlined}
        return True

    def rewrite_python(self, node: nodes.Tasklet, accesses: dict[str, tuple[str, list[str]]]) -> tuple[str, set[str]]:
        tree = ast.parse(node.code.as_string)
        # A connector a nested scope rebinds (lambda, def, comprehension) can be neither rewritten nor left alone
        rebound = rebound_names(tree)
        accesses = {conn: acc for conn, acc in accesses.items() if conn not in rebound}
        if not accesses:
            return node.code.as_string, set()
        inliner = ConnectorInliner(accesses)
        new_tree = inliner.visit(tree)
        ast.fix_missing_locations(new_tree)
        return ast.unparse(new_tree), inliner.inlined


def is_transient(sdfg: SDFG, data: str) -> bool:
    """Whether ``data`` is a container that ``sdfg`` itself declares."""
    return data in sdfg.arrays and sdfg.arrays[data].transient


def is_store(name: ast.Name) -> bool:
    return isinstance(name.ctx, ast.Store)


def share_memory_through_view(state: SDFGState, read: MultiConnectorEdge, write: MultiConnectorEdge) -> bool:
    """Whether an input and an output edge of a tasklet access one container under two names. Only views do that."""
    if read.data.data == write.data.data:
        return False
    ends = (state.memlet_path(read)[0].src, state.memlet_path(write)[-1].dst)
    if not all(isinstance(end, nodes.AccessNode) for end in ends):
        return False
    if not any(isinstance(end.desc(state.sdfg), dt.View) for end in ends):
        return False
    viewed = [sdutil.get_last_view_node(state, end) for end in ends]
    return None in viewed or viewed[0].data == viewed[1].data


def reads_after_writes_through_views(state: SDFGState, node: nodes.Tasklet, inputs: list[str]) -> list[str]:
    """The ``inputs`` that ``node`` may read after it stored to the same container under another name."""
    late = []
    for read in state.in_edges(node):
        if read.dst_conn in inputs:
            writers = [w.src_conn for w in state.out_edges(node) if share_memory_through_view(state, read, w)]
            if writers and reads_after_write(node.code.code, read.dst_conn, writers):
                late.append(read.dst_conn)
    return late


def partly_inlined_updates(state, node: nodes.Tasklet, inlined: set[str]) -> set[str]:
    """The containers ``node`` both reads and writes, with a connector that is not in ``inlined``.

    Next to a direct access, a store that keeps its connector (or a read that does) is one the alias check cannot
    order: a dynamic output stores where it is assigned, and a rewritten body no longer names its output."""
    reads = [(edge.data.data, edge.dst_conn) for edge in state.in_edges(node) if edge.data.data is not None]
    writes = [(edge.data.data, edge.src_conn) for edge in state.out_edges(node) if edge.data.data is not None]
    updated = {data for data, _ in reads} & {data for data, _ in writes}
    return {data for data, conn in reads + writes if data in updated and conn not in inlined}


def binds_base_pointer(node: nodes.Tasklet, edge, is_output: bool) -> bool:
    """Whether ``edge``'s connector is bound to the container's base pointer.

    Such a connector is not inlined and does not block inlining the container in other tasklets.
    """
    conn = edge.src_conn if is_output else edge.dst_conn
    if not conn:
        return False
    conntype = node.out_connectors.get(conn) if is_output else node.in_connectors.get(conn)
    return isinstance(conntype, dtypes.pointer)


def rebound_names(tree: ast.AST) -> set[str]:
    """Names bound by a nested scope inside a tasklet body: lambda / function parameters, the
    function's own name, and comprehension targets."""
    names: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef)):
            args = n.args
            names.update(a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs))
            names.update(a.arg for a in (args.vararg, args.kwarg) if a is not None)
            if not isinstance(n, ast.Lambda):
                names.add(n.name)
        elif isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for gen in n.generators:
                names.update(t.id for t in ast.walk(gen.target) if isinstance(t, ast.Name))
    return names


def aliased_writers(
    name: str,
    in_acc: dict[str, tuple[str, list[str]]],
    out_acc: dict[str, tuple[str, list[str]]],
    in_subset: dict[str, subsets.Subset],
    out_subset: dict[str, subsets.Subset],
    facts: symbolic.Facts,
) -> list[str]:
    """The outputs other than input ``name`` that write an element of its container it may read."""
    return [
        other
        for other in out_acc
        if other != name
        and out_acc[other][0] == in_acc[name][0]
        and subsets.intersects(in_subset[name], out_subset[other], facts) is not symbolic.Truth.FALSE
    ]


def reads_after_aliased_writes(
    node: nodes.Tasklet,
    candidates: list[str],
    in_acc: dict[str, tuple[str, list[str]]],
    out_acc: dict[str, tuple[str, list[str]]],
    in_subset: dict[str, subsets.Subset],
    out_subset: dict[str, subsets.Subset],
    facts: symbolic.Facts,
) -> list[str]:
    """The ``candidates`` inputs a statement of ``node`` may read after an output writing an aliased element."""
    aliased = {name: aliased_writers(name, in_acc, out_acc, in_subset, out_subset, facts) for name in candidates}
    aliased = {name: writers for name, writers in aliased.items() if writers}
    if not aliased:
        return []
    body = ast.parse(node.code.as_string).body
    return [name for name, writers in aliased.items() if reads_after_write(body, name, writers)]


def reads_after_write(body: list[ast.stmt], read: str, writers: list[str]) -> bool:
    """True when a statement of ``body`` may read ``read`` after one of ``writers`` was stored."""
    written = False
    for stmt in body:
        walked = list(ast.walk(stmt))
        reads = any(isinstance(n, ast.Name) and n.id == read for n in walked)
        stores = any(stored_name(n) in writers for n in walked)
        if reads and (written or (stores and not evaluates_before_storing(stmt, walked))):
            return True
        written = written or stores
    return False


def stored_name(n: ast.AST) -> str | None:
    if not isinstance(n, (ast.Name, ast.Subscript)) or not isinstance(n.ctx, ast.Store):
        return None
    base = n if isinstance(n, ast.Name) else n.value
    return base.id if isinstance(base, ast.Name) else None


def evaluates_before_storing(stmt: ast.stmt, walked: list[ast.AST]) -> bool:
    """A plain assignment evaluates its whole value first; a walrus inside it stores early."""
    return isinstance(stmt, (ast.Assign, ast.AugAssign, ast.AnnAssign)) and not any(
        isinstance(n, ast.NamedExpr) for n in walked
    )


class ConnectorInliner(ast.NodeTransformer):
    """Replaces connector names with direct ``data[indices]`` subscripts."""

    def __init__(self, accesses: dict[str, tuple[str, list[str]]]):
        self.accesses = accesses
        self.inlined: set[str] = set()

    def make_access(self, data: str, indices: list[str]) -> ast.AST:
        elts = [ast.parse(ix, mode="eval").body for ix in indices]
        if len(elts) == 1:
            sl = elts[0]
        else:
            sl = ast.Tuple(elts=elts, ctx=ast.Load())
        return ast.Subscript(value=ast.Name(id=data, ctx=ast.Load()), slice=sl, ctx=ast.Load())

    def replace(self, name: str, node: ast.AST) -> ast.AST:
        """Replaces an inlined connector ``name`` with its direct ``data[indices]`` access."""
        data, indices = self.accesses[name]
        self.inlined.add(name)
        return ast.copy_location(self.make_access(data, indices), node)

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        # A subscripted inlined connector (``conn[0]``) is replaced as a whole by the direct access
        base = node.value
        if isinstance(base, ast.Name) and base.id in self.accesses:
            return self.replace(base.id, node)
        return self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in self.accesses:
            return self.replace(node.id, node)
        return node
