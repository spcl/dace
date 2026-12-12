# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Contains classes that fuse Tasklets"""

import ast
import re
from typing import Any

import astunparse

import dace
from dace.dtypes import Language
from dace.properties import Property, make_properties
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.transformation import transformation as pm


class PythonConnectorRenamer(ast.NodeTransformer):
    """Renames connector names in Tasklet code."""

    def __init__(self, repl_dict: dict[str, str]) -> None:
        """Initializes AST transformer.

        :param repl_dict: Replacement dictionary.
        """
        self.repl_dict = repl_dict

    def visit_Name(self, node: ast.Name) -> Any:
        # Rename connector
        if node.id in self.repl_dict:
            node.id = self.repl_dict[node.id]
        return self.generic_visit(node)


class CPPConnectorRenamer:
    def __init__(self, repl_dict: dict[str, str]) -> None:
        self.repl_dict = repl_dict

    def rename(self, code: str) -> str:
        new_code = code
        for old_val, new_val in self.repl_dict.items():
            new_code = re.sub(rf"\b{re.escape(old_val)}\b", new_val, new_code)
        return new_code


class PythonInliner(ast.NodeTransformer):
    def __init__(self, target_id, target_ast):
        self.target_id = target_id
        self.target_ast = target_ast

    def visit_Name(self, node: ast.AST):
        if node.id == self.target_id:
            return ast.copy_location(self.target_ast, node)
        else:
            return self.generic_visit(node)


class CPPInliner:
    def __init__(self, inline_target, inline_val):
        self.inline_target = inline_target
        self.inline_val = inline_val

    def inline(self, code: str):
        return re.sub(rf"\b{re.escape(self.inline_target)}\b", "(" + self.inline_val + ")", code)


@make_properties
class TaskletFusion(pm.SingleStateTransformation):
    """
    Fuses a Tasklet into the Tasklet that writes its input through a scalar AccessNode, removing the AccessNode if
    nothing else uses it.
    """

    t1 = pm.PatternNode(nodes.Tasklet)
    data = pm.PatternNode(nodes.AccessNode)
    t2 = pm.PatternNode(nodes.Tasklet)

    new_name = Property(
        dtype=str,
        default=None,
        allow_none=True,
        category="Parameters",
        desc="New name to give tasklet. If None, fuses tasklet names",
    )

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.t1, cls.data, cls.t2)]

    def can_be_applied(self, graph: dace.SDFGState, expr_index: int, sdfg: dace.SDFG, permissive: bool = False) -> bool:
        t1 = self.t1
        data = self.data
        t2 = self.t2

        # Both Tasklets must have the same language.
        if t1.language != t2.language:
            return False

        # The AccessNode between the Tasklets must be a scalar, and a transient: a write to an argument (a nested
        # SDFG's output) is read outside the SDFG, so it cannot be folded away.
        if data.desc(sdfg).total_size != 1 or not data.desc(sdfg).transient:
            return False

        # Neither the first Tasklet nor the AccessNode may be used anywhere else.
        # Allows ordering (empty) edges into the AccessNode, never a second producer
        if (
            graph.out_degree(t1) != 1
            or graph.out_degree(data) != 1
            or any(e.src is not t1 and not e.data.is_empty() for e in graph.in_edges(data))
        ):
            return False
        # Besides the first Tasklet's write, the AccessNode may only be the target of ordering (empty) edges, which
        # the fused Tasklet takes over.
        if any(e.src is not t1 and not e.data.is_empty() for e in graph.in_edges(data)):
            return False
        access_node_count = sum(1 for s in sdfg.nodes() for n in s.data_nodes() if n.data == data.data)
        access_node_count += sum(1 for e in sdfg.edges() if data.data in e.data.free_symbols)
        if access_node_count > 1:
            return False
        # A read in control flow (a branch condition, a nested region's interstate edge) has no access node (srad).
        if any(data.data in e.data.free_symbols for e in sdfg.all_interstate_edges()):
            return False
        if any(
            data.data in r.used_symbols(all_symbols=True, with_contents=False) for r in sdfg.all_control_flow_regions()
        ):
            return False

        # Try to parse the code to check that there is not more than one assignment.
        try:
            if t1.language == Language.Python:
                if len(t1.code.code) != 1:
                    return False
                if len(t1.code.code[0].targets) != 1:
                    return False
            elif t1.language == Language.CPP:
                if not re.match(r"^[_A-Za-z0-9]+\s*=[^;]*;?$", t1.code.as_string):
                    return False
        except:
            return False

        return True

    def apply(self, graph: dace.SDFGState, sdfg: dace.SDFG):
        t1 = self.t1
        data = self.data
        t2 = self.t2
        scope = graph.scope_dict()

        # Determine the edge leading to the second Tasklet.
        t2_in_edge = graph.out_edges(data)[0]

        # Remove the connector from the second Tasklet.
        inputs = {k: v for k, v in t2.in_connectors.items() if k != t2_in_edge.dst_conn}
        all_conns = set(inputs.keys()) | set(t2.out_connectors)
        all_conns_with_inputs = all_conns | set(t1.in_connectors)

        # Copy the first Tasklet's in connectors.
        repldict = {}
        for in_edge in graph.in_edges(t1):
            old_value = in_edge.dst_conn
            if old_value is None:
                continue

            # Check if there is a conflict.
            if in_edge.dst_conn in all_conns:
                # Check for conflicts with the second tasklet's output connectors
                if in_edge.dst_conn in t2.out_connectors:
                    in_edge.dst_conn = dace.utils.find_new_name(in_edge.dst_conn, all_conns_with_inputs)
                    repldict[old_value] = in_edge.dst_conn
                    inputs[in_edge.dst_conn] = t1.in_connectors[old_value]
                    continue

                # Conflicts are ok if the Memlets are the same.
                conflict_edges = list(graph.in_edges_by_connector(t2, in_edge.dst_conn))
                t2edge = None
                if not conflict_edges:
                    for e in graph.in_edges_by_connector(t1, in_edge.dst_conn):
                        if e != in_edge:
                            t2edge = e
                            break
                else:
                    t2edge = conflict_edges[0]
                if t2edge is not None and (
                    in_edge.data != t2edge.data
                    or in_edge.data.data != t2edge.data.data
                    or in_edge.data is None
                    or in_edge.data.data is None
                ):
                    in_edge.dst_conn = dace.utils.find_new_name(in_edge.dst_conn, all_conns_with_inputs)
                    repldict[old_value] = in_edge.dst_conn
                else:
                    # If the Memlets are the same, rename the connector on the first Tasklet, such that we only have
                    # one read.
                    pass
            inputs[in_edge.dst_conn] = t1.in_connectors[old_value]

        new_code_str = None

        if t1.language == Language.Python:
            assigned_value = t1.code.code[0].value
            if repldict:
                assigned_value = PythonConnectorRenamer(repldict).visit(assigned_value)

            new_code = [PythonInliner(t2_in_edge.dst_conn, assigned_value).visit(line) for line in t2.code.code]
            new_code_str = "\n".join(astunparse.unparse(line) for line in new_code)
        elif t1.language == Language.CPP:
            assigned_value = t1.code.as_string
            if repldict:
                assigned_value = CPPConnectorRenamer(repldict).rename(assigned_value)

            # Extract the assignment's left and right hand sides to properly inline into the next Tasklet.
            lhs = None
            rhs = None
            lhs_matches = re.findall(r"[\s\t\n\r]*([\w]*)[\s\t]*=", assigned_value)
            if lhs_matches:
                lhs = lhs_matches[0]
                rhs_matches = re.findall(rf"{lhs}[\s\t]*=[\s\t]*([^=]*);", assigned_value)
                if rhs_matches:
                    rhs = rhs_matches[0]

            if rhs:
                new_code_str = CPPInliner(t2_in_edge.dst_conn, rhs).inline(t2.code.as_string)
        else:
            raise ValueError(f"Cannot inline tasklet with language {t1.language}")

        if self.new_name:
            new_name = self.new_name
        else:
            new_name = t1.label + "_fused_" + t2.label

        new_tasklet = graph.add_tasklet(
            new_name,
            inputs,
            t2.out_connectors,
            new_code_str,
            t1.language,
            state_fields=t1.state_fields + t2.state_fields,
            code_global=t1.code_global.code + t2.code_global.code,
            code_init=t1.code_init.code + t2.code_init.code,
            code_exit=t1.code_exit.code + t2.code_exit.code,
            location=_merge_dicts(t1.location, t2.location),
            side_effects=t1.side_effects or t2.side_effects,
            debuginfo=_merge_debuginfo(t1.debuginfo, t2.debuginfo),
        )

        for old_tasklet in (t1, t2):
            for edge in list(graph.all_edges(old_tasklet)):
                token = edge.dst if edge.src is old_tasklet else edge.src
                if not isinstance(token, nodes.AccessNode) or not isinstance(
                    sdfg.arrays.get(token.data), dace.data.NonMaterial
                ):
                    continue
                graph.remove_edge(edge)
                if edge.src is old_tasklet:
                    graph.add_edge(new_tasklet, edge.src_conn, token, None, edge.data)
                else:
                    graph.add_edge(token, None, new_tasklet, edge.dst_conn, edge.data)

        # Ordering pairs become tokens only once the fused tasklet is wired: before that it may have no edge into its
        # scope yet, so add_dependency would see it at the top level
        dependencies: list[tuple[nodes.CodeNode, nodes.CodeNode]] = []
        for in_edge in graph.in_edges(t1):
            if in_edge.src_conn is None and isinstance(in_edge.src, dace.nodes.EntryNode):
                if len(new_tasklet.in_connectors) > 0:
                    continue
            if in_edge.data.is_empty() and isinstance(in_edge.src, nodes.CodeNode) and scope[in_edge.src] == scope[t1]:
                dependencies.append((in_edge.src, new_tasklet))
            else:
                graph.add_edge(in_edge.src, in_edge.src_conn, new_tasklet, in_edge.dst_conn, in_edge.data)

        # An ordering edge into the folded AccessNode orders its reader before the value is consumed: keep it.
        for in_edge in graph.in_edges(data):
            if in_edge.src is t1:
                continue
            if isinstance(in_edge.src, nodes.CodeNode) and scope[in_edge.src] == scope[t2]:
                dependencies.append((in_edge.src, new_tasklet))
            else:
                graph.add_nedge(in_edge.src, new_tasklet, dace.Memlet())

        for in_edge in graph.in_edges(t2):
            if in_edge is t2_in_edge:
                continue
            if in_edge.data.is_empty():
                if isinstance(in_edge.src, nodes.CodeNode) and scope[in_edge.src] == scope[t2]:
                    dependencies.append((in_edge.src, new_tasklet))
                else:
                    graph.add_edge(in_edge.src, in_edge.src_conn, new_tasklet, in_edge.dst_conn, in_edge.data)
                continue

            # Only connect if there is no edge connected to that connector yet.
            if len(list(graph.in_edges_by_connector(new_tasklet, in_edge.dst_conn))) == 0:
                graph.add_edge(in_edge.src, in_edge.src_conn, new_tasklet, in_edge.dst_conn, in_edge.data)
            else:
                graph.remove_memlet_path(in_edge)

        for out_edge in graph.out_edges(t2):
            if (
                out_edge.data.is_empty()
                and isinstance(out_edge.dst, nodes.CodeNode)
                and scope[out_edge.dst] == scope[t2]
            ):
                dependencies.append((new_tasklet, out_edge.dst))
            else:
                graph.add_edge(new_tasklet, out_edge.src_conn, out_edge.dst, out_edge.dst_conn, out_edge.data)

        graph.remove_node(t1)
        graph.remove_node(data)

        graph.remove_node(t2)
        for src, dst in dependencies:
            graph.add_dependency(src, dst)


def _merge_dicts(a: dict[Any, Any] | None, b: dict[Any, Any] | None):
    if a is None and b is not None:
        return b
    if b is None and a is not None:
        return a
    result = dict()
    result.update(a)
    result.update(b)
    return result


def _merge_sets(a: set[Any] | None, b: set[Any] | None):
    if a is None and b is not None:
        return b
    if b is None and a is not None:
        return a
    result = set()
    result.update(a)
    result.update(b)
    return result


def _merge_debuginfo(a: dace.DebugInfo | None, b: dace.DebugInfo | None):
    if a is None or b is None:
        # Either side alone, or neither: two tasklets without debug info fuse into one without it.
        return b if a is None else a

    if a.filename != b.filename:
        # TODO: Support multiple files in debuginfo
        return b

    a_end_line = a.end_line if a.end_line >= 0 else a.start_line
    b_end_line = b.end_line if b.end_line >= 0 else b.start_line
    a_end_col = a.end_column if a.end_column >= 0 else a.start_column
    b_end_col = b.end_column if b.end_column >= 0 else b.start_column

    return dace.DebugInfo(
        start_line=min(a.start_line, b.start_line),
        start_column=min(a.start_column, b.start_column),
        end_line=max(a_end_line, b_end_line),
        end_column=max(a_end_col, b_end_col),
        filename=a.filename,
    )
