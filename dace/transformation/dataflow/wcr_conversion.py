# Copyright 2019-2024 ETH Zurich and the DaCe authors. All rights reserved.
"""Transformations to convert subgraphs to write-conflict resolutions."""

import ast
import copy
import re
from collections.abc import Sequence

from dace import SDFG, Memlet, SDFGState, data, dtypes, nodes
from dace.frontend.python import astutils
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.propagation import propagate_memlets_state
from dace.transformation import transformation
from dace.transformation.refusal import Refusal


class AugAssignToWCR(transformation.SingleStateTransformation):
    """
    Converts an augmented assignment ("a += b", "a = a + b") into a tasklet
    with a write-conflict resolution.
    """

    input = transformation.PatternNode(nodes.AccessNode)
    tasklet = transformation.PatternNode(nodes.Tasklet)
    output = transformation.PatternNode(nodes.AccessNode)
    map_entry = transformation.PatternNode(nodes.MapEntry)
    map_exit = transformation.PatternNode(nodes.MapExit)

    _EXPRESSIONS = ["+", "-", "*", "^", "%"]  # , '/']
    _FUNCTIONS = ["min", "max"]
    _EXPR_MAP = {"-": ("+", "-({expr})"), "/": ("*", "((decltype({expr}))1)/({expr})")}
    _PYOP_MAP = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.BitXor: "^", ast.Mod: "%", ast.Div: "/"}
    _PYBOOLOP_MAP = {ast.Or: "or", ast.And: "and"}

    @staticmethod
    def python_updates(tasklet: nodes.Tasklet, inconns: Sequence[str]) -> list[tuple[str, str, ast.expr]]:
        """Every ``(op, inconn, other)`` the Python tasklet reads as ``out = inconn <op> other``, with ``op`` a binary
        or boolean operator, or as ``out = max(inconn, other)`` / ``min``, in either operand order."""
        assignment = tasklet.as_assignment()
        if assignment is None:
            return []
        _, rhs = assignment
        if isinstance(rhs, ast.BinOp) and type(rhs.op) in AugAssignToWCR._PYOP_MAP:
            op, operands = AugAssignToWCR._PYOP_MAP[type(rhs.op)], (rhs.left, rhs.right)
        elif isinstance(rhs, ast.BoolOp) and type(rhs.op) in AugAssignToWCR._PYBOOLOP_MAP and len(rhs.values) == 2:
            op, operands = AugAssignToWCR._PYBOOLOP_MAP[type(rhs.op)], tuple(rhs.values)
        elif (
            isinstance(rhs, ast.Call)
            and isinstance(rhs.func, ast.Name)
            and rhs.func.id in AugAssignToWCR._FUNCTIONS
            and len(rhs.args) == 2
            and not rhs.keywords
        ):
            op, operands = rhs.func.id, tuple(rhs.args)
        else:
            return []
        return [
            (op, mine.id, other)
            for mine, other in (operands, operands[::-1])
            if isinstance(mine, ast.Name) and mine.id in inconns
        ]

    @staticmethod
    def python_update(
        tasklet: nodes.Tasklet, inedges: Sequence[MultiConnectorEdge], outedge: MultiConnectorEdge
    ) -> tuple[str, MultiConnectorEdge, ast.expr] | None:
        """``(op, inedge, other)`` of the update ``out = in <op> other``, where ``in`` reads the element ``out``
        writes; ``None`` if the Python tasklet is no such update."""
        target = tasklet.code.code[0].targets[0].id if tasklet.code.code else None
        if target != outedge.src_conn:
            return None
        by_conn = {edge.dst_conn: edge for edge in inedges}
        for op, inconn, other in AugAssignToWCR.python_updates(tasklet, list(by_conn)):
            read = by_conn[inconn].data
            if read.data == outedge.data.data and read.subset == outedge.data.subset:
                return op, by_conn[inconn], other
        return None

    @classmethod
    def expressions(cls):
        return [
            sdutil.node_path_graph(cls.input, cls.tasklet, cls.output),
            sdutil.node_path_graph(cls.input, cls.map_entry, cls.tasklet, cls.map_exit, cls.output),
        ]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        inarr = self.input
        tasklet = self.tasklet
        outarr = self.output
        if inarr.data != outarr.data:
            return Refusal("The tasklet reads and writes different containers", inarr, outarr)

        # Free tasklet
        if expr_index == 0:
            if graph.entry_node(tasklet) is not None:
                return Refusal("The tasklet is inside a scope", tasklet)

            inedges = graph.edges_between(inarr, tasklet)
            if len(graph.edges_between(tasklet, outarr)) > 1:
                return Refusal("More than one edge connects the tasklet to its output", tasklet, outarr)

            # Make sure augmented assignment can be fissioned as necessary
            if any(not isinstance(e.src, nodes.AccessNode) for e in graph.in_edges(tasklet)):
                return Refusal("The tasklet has an input that does not come from an access node", tasklet)

            outedge = graph.edges_between(tasklet, outarr)[0]
        else:  # Free map
            me = self.map_entry
            mx = self.map_exit

            # Only free maps supported for now
            if graph.entry_node(me) is not None:
                return Refusal("The map is inside another scope", me)

            inedges = graph.edges_between(me, tasklet)
            if len(graph.edges_between(tasklet, mx)) > 1:
                return Refusal("More than one edge connects the tasklet to the map exit", tasklet, mx)

            # Make sure augmented assignment can be fissioned as necessary
            if any(
                e.src is not me and not isinstance(e.src, nodes.AccessNode)
                for e in graph.in_edges(me) + graph.in_edges(tasklet)
            ):
                return Refusal(
                    "The map or the tasklet has an input that does not come from an access node", me, tasklet
                )

            outedge = graph.edges_between(tasklet, mx)[0]

            # If in map, only match if the subset is independent of any
            # map indices (otherwise no conflict)
            if not permissive and len(outedge.data.subset.free_symbols & set(me.map.params)) == len(me.map.params):
                return Refusal(
                    "The tasklet writes to another element in every map iteration, so there is no conflict to resolve",
                    outedge.data.subset,
                    me,
                )

        # Get relevant output connector
        outconn = outedge.src_conn

        ops = "[{}]".format("".join(re.escape(o) for o in AugAssignToWCR._EXPRESSIONS))
        funcs = "|".join(re.escape(o) for o in AugAssignToWCR._FUNCTIONS)

        if tasklet.language is dtypes.Language.Python:
            if AugAssignToWCR.python_update(tasklet, inedges, outedge) is None:
                return Refusal(
                    "The tasklet does not update the element that it reads with a supported operation", tasklet
                )
            return True
        elif tasklet.language is dtypes.Language.CPP:
            cstr = tasklet.code.as_string.strip()
            for edge in inedges:
                # Try to match a single C assignment that can be converted to WCR
                inconn = edge.dst_conn
                lhs = rf"^\s*{re.escape(outconn)}\s*=\s*{re.escape(inconn)}\s*{ops}.*;$"
                # rhs: a = (...) op b
                rhs = rf"^\s*{re.escape(outconn)}\s*=\s*\(.*\)\s*{ops}\s*{re.escape(inconn)};$"
                func_lhs = rf"^\s*{re.escape(outconn)}\s*=\s*({funcs})\(\s*{re.escape(inconn)}\s*,.*\)\s*;$"
                func_rhs = rf"^\s*{re.escape(outconn)}\s*=\s*({funcs})\(.*,\s*{re.escape(inconn)}\s*\)\s*;$"
                if re.match(lhs, cstr) is None and re.match(rhs, cstr) is None:
                    if re.match(func_lhs, cstr) is None and re.match(func_rhs, cstr) is None:
                        inconns = list(self.tasklet.in_connectors)
                        if len(inconns) != 2:
                            continue

                        # Special case: a = <other> op b
                        other_inconn = inconns[0] if inconns[0] != inconn else inconns[1]
                        rhs2 = (
                            rf"^\s*{re.escape(outconn)}\s*=\s*{re.escape(other_inconn)}\s*{ops}\s*{re.escape(inconn)};$"
                        )
                        if re.match(rhs2, cstr) is None:
                            continue

                # Same memlet
                if edge.data.subset != outedge.data.subset:
                    continue

                return True

            return Refusal("The tasklet does not update the element that it reads with a supported operation", tasklet)

        return Refusal("The language of the tasklet is neither Python nor C++", tasklet, tasklet.language)

    def apply(self, state: SDFGState, sdfg: SDFG):
        input: nodes.AccessNode = self.input
        tasklet: nodes.Tasklet = self.tasklet
        output: nodes.AccessNode = self.output
        if self.expr_index == 1:
            me = self.map_entry
            mx = self.map_exit

        # If state fission is necessary to keep semantics, do it first
        if state.in_degree(input) > 0:
            new_state = self.isolate_tasklet(state)
        else:
            new_state = state

        if self.expr_index == 0:
            inedges = new_state.edges_between(input, tasklet)
            outedge = new_state.edges_between(tasklet, output)[0]
        else:
            inedges = new_state.edges_between(me, tasklet)
            outedge = new_state.edges_between(tasklet, mx)[0]

        # Get relevant output connector
        outconn = outedge.src_conn

        ops = "[{}]".format("".join(re.escape(o) for o in AugAssignToWCR._EXPRESSIONS))
        funcs = "|".join(re.escape(o) for o in AugAssignToWCR._FUNCTIONS)

        # Change tasklet code
        if tasklet.language is dtypes.Language.Python:
            ast_node: ast.Assign = tasklet.code.code[0]
            op, inedge, new_rhs = AugAssignToWCR.python_update(tasklet, inedges, outedge)
            new_node = ast.copy_location(ast.Assign(targets=ast_node.targets, value=new_rhs), ast_node)
            tasklet.code.code = [new_node]

        elif tasklet.language is dtypes.Language.CPP:
            cstr = tasklet.code.as_string.strip()
            for edge in inedges:
                inconn = edge.dst_conn
                match = re.match(rf"^\s*{re.escape(outconn)}\s*=\s*{re.escape(inconn)}\s*({ops})(.*);$", cstr)
                if match is None:
                    match = re.match(
                        rf"^\s*{re.escape(outconn)}\s*=\s*\((.*)\)\s*({ops})\s*{re.escape(inconn)};$", cstr
                    )
                    if match is None:
                        func_rhs = rf"^\s*{re.escape(outconn)}\s*=\s*({funcs})\((.*),\s*{re.escape(inconn)}\s*\)\s*;$"
                        match = re.match(func_rhs, cstr)
                        if match is None:
                            func_lhs = (
                                rf"^\s*{re.escape(outconn)}\s*=\s*({funcs})\(\s*{re.escape(inconn)}\s*,(.*)\)\s*;$"
                            )
                            match = re.match(func_lhs, cstr)
                            if match is None:
                                inconns = list(tasklet.in_connectors)
                                if len(inconns) != 2:
                                    continue

                                # Special case: a = <other> op b
                                other_inconn = inconns[0] if inconns[0] != inconn else inconns[1]
                                rhs2 = rf"^\s*{re.escape(outconn)}\s*=\s*({re.escape(other_inconn)})\s*({ops})\s*{re.escape(inconn)};$"
                                match = re.match(rhs2, cstr)
                                if match is None:
                                    continue
                                else:
                                    op = match.group(2)
                                    expr = match.group(1)
                            else:
                                op = match.group(1)
                                expr = match.group(2)
                        else:
                            op = match.group(1)
                            expr = match.group(2)
                    else:
                        op = match.group(2)
                        expr = match.group(1)
                else:
                    op = match.group(1)
                    expr = match.group(2)

                if edge.data.subset != outedge.data.subset:
                    continue

                # Map asymmetric WCRs to symmetric ones if possible
                if op in AugAssignToWCR._EXPR_MAP:
                    op, newexpr = AugAssignToWCR._EXPR_MAP[op]
                    expr = newexpr.format(expr=expr)

                tasklet.code.code = f"{outconn} = {expr};"
                inedge = edge
                break
        else:
            raise NotImplementedError

        # Change output edge
        if op in AugAssignToWCR._FUNCTIONS:
            outedge.data.wcr = f"lambda a,b: {op}(a, b)"
        else:
            outedge.data.wcr = f"lambda a,b: a {op} b"

        # Remove input node and connector
        new_state.remove_memlet_path(inedge)
        propagate_memlets_state(sdfg, new_state)

        # If outedge leads to non-transient, and this is a nested SDFG,
        # propagate outwards
        sd = sdfg
        while not sd.arrays[outedge.data.data].transient and sd.parent_nsdfg_node is not None:
            nsdfg = sd.parent_nsdfg_node
            nstate = sd.parent
            sd = sd.parent_sdfg
            outedge = next(iter(nstate.out_edges_by_connector(nsdfg, outedge.data.data)))
            for outedge in nstate.memlet_path(outedge):
                if op in AugAssignToWCR._FUNCTIONS:
                    outedge.data.wcr = f"lambda a,b: {op}(a, b)"
                else:
                    outedge.data.wcr = f"lambda a,b: a {op} b"
            # At this point we are leading to an access node again and can
            # traverse further up

    def isolate_tasklet(
        self,
        state: SDFGState,
    ) -> SDFGState:
        tlet: nodes.Tasklet = self.tasklet
        newstate = state.parent_graph.add_state_after(state)

        # Bookkeeping
        nodes_to_move = {tlet}
        boundary_nodes = set()
        orig_edges = set()

        for edge in state.in_edges(tlet):
            for e in state.memlet_path(edge):
                nodes_to_move.add(e.src)
                orig_edges.add(e)
            if isinstance(e.src, nodes.AccessNode) and isinstance(e.src.desc(state.sdfg), data.View):
                assert state.in_degree(e.src) > 0
                view_edges = sdutil.get_all_view_edges(state, e.src)
                for edge in view_edges:
                    nodes_to_move.add(edge.src)
                    orig_edges.add(edge)

        # Find all consumer nodes of `tlet`.
        for edge in state.edge_bfs(tlet):
            nodes_to_move.add(edge.dst)
            orig_edges.add(edge)

            # If a consumer is not an AccessNode we also have to relocate its dependencies.
            if not isinstance(edge.dst, nodes.AccessNode):
                for iedge in state.in_edges(edge.dst):
                    if iedge == edge:
                        continue
                    for e in state.memlet_path(iedge):
                        nodes_to_move.add(e.src)
                        orig_edges.add(e)

        # Define boundary nodes
        for node in nodes_to_move:
            if isinstance(node, nodes.AccessNode):
                for iedge in state.in_edges(node):
                    if iedge.src not in nodes_to_move:
                        boundary_nodes.add(node)
                        break
                if node in boundary_nodes:
                    continue
                for oedge in state.out_edges(node):
                    if oedge.dst not in nodes_to_move:
                        boundary_nodes.add(node)
                        break

        # Duplicate boundary nodes
        new_nodes = {}
        for node in boundary_nodes:
            node_ = copy.deepcopy(node)
            state.add_node(node_)
            new_nodes[node] = node_

        for edge in state.edges():
            if edge.src in boundary_nodes and edge.dst in boundary_nodes:
                state.add_edge(
                    new_nodes[edge.src], edge.src_conn, new_nodes[edge.dst], edge.dst_conn, copy.deepcopy(edge.data)
                )
            elif edge.src in boundary_nodes:
                state.add_edge(new_nodes[edge.src], edge.src_conn, edge.dst, edge.dst_conn, copy.deepcopy(edge.data))
            elif edge.dst in boundary_nodes:
                state.add_edge(edge.src, edge.src_conn, new_nodes[edge.dst], edge.dst_conn, copy.deepcopy(edge.data))

        state.remove_nodes_from(nodes_to_move)

        # Set the new parent state
        # TODO: Note sure if `add_node()` does it on its own?
        for node in nodes_to_move:
            if isinstance(node, nodes.NestedSDFG):
                node.sdfg.parent = newstate

        newstate.add_nodes_from(nodes_to_move)
        for e in orig_edges:
            newstate.add_edge(e.src, e.src_conn, e.dst, e.dst_conn, e.data)

        return newstate


class WCRToAugAssign(transformation.SingleStateTransformation):
    """
    Converts a tasklet with a write-conflict resolution to an augmented assignment subgraph (e.g., "a = a + b").
    """

    tasklet = transformation.PatternNode(nodes.Tasklet)
    output = transformation.PatternNode(nodes.AccessNode)
    map_exit = transformation.PatternNode(nodes.MapExit)

    _EXPRESSIONS = ["+", "-", "*", "^", "%"]  # , '/']
    _EXPR_MAP = {"-": ("+", "-({expr})"), "/": ("*", "((decltype({expr}))1)/({expr})")}
    _PYOP_MAP = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.BitXor: "^", ast.Mod: "%", ast.Div: "/"}

    @classmethod
    def expressions(cls):
        return [
            sdutil.node_path_graph(cls.tasklet, cls.output),
            sdutil.node_path_graph(cls.tasklet, cls.map_exit, cls.output),
        ]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        if expr_index == 0:
            edges = graph.edges_between(self.tasklet, self.output)
        else:
            edges = graph.edges_between(self.tasklet, self.map_exit)
        if len(edges) != 1:
            return Refusal("The tasklet does not have exactly one edge to its output or to the map exit", self.tasklet)
        if edges[0].data.wcr is None:
            return Refusal("The output of the tasklet is not a reduction", self.tasklet, edges[0].data)

        # If the access subset on the WCR edge is overapproximated (i.e., the access may be dynamic), we do not support
        # swapping to an augmented assignment pattern with this transformation.
        if edges[0].data.subset.num_elements() > edges[0].data.volume or edges[0].data.dynamic is True:
            return Refusal("The memlet of the reduction may write fewer elements than its subset holds", edges[0].data)

        return True

    def apply(self, state: SDFGState, sdfg: SDFG):
        if self.expr_index == 0:
            edge = state.edges_between(self.tasklet, self.output)[0]
            wcr = ast.parse(edge.data.wcr).body[0].value.body
            if isinstance(wcr, ast.BinOp):
                wcr.left.id = "__in1"
                wcr.right.id = "__in2"
                code = astutils.unparse(wcr)
            else:
                raise NotImplementedError
            edge.data.wcr = None
            in_access = state.add_access(self.output.data)
            new_tasklet = state.add_tasklet("augassign", {"__in1", "__in2"}, {"__out"}, f"__out = {code}")
            scal_name, scal_desc = sdfg.add_scalar(
                "tmp", sdfg.arrays[self.output.data].dtype, transient=True, find_new_name=True
            )
            scal_access = state.add_access(scal_name)
            state.add_edge(self.tasklet, edge.src_conn, scal_access, None, Memlet.from_array(scal_name, scal_desc))
            state.add_edge(scal_access, None, new_tasklet, "__in1", Memlet.from_array(scal_name, scal_desc))
            state.add_edge(in_access, None, new_tasklet, "__in2", copy.deepcopy(edge.data))
            state.add_edge(new_tasklet, "__out", self.output, edge.dst_conn, edge.data)
            state.remove_edge(edge)
        else:
            edge = state.edges_between(self.tasklet, self.map_exit)[0]
            map_entry = state.entry_node(self.map_exit)
            wcr = ast.parse(edge.data.wcr).body[0].value.body
            if isinstance(wcr, ast.BinOp):
                wcr.left.id = "__in1"
                wcr.right.id = "__in2"
                code = astutils.unparse(wcr)
            else:
                raise NotImplementedError
            for e in state.memlet_path(edge):
                e.data.wcr = None
            in_access = state.add_access(self.output.data)
            new_tasklet = state.add_tasklet("augassign", {"__in1", "__in2"}, {"__out"}, f"__out = {code}")
            scal_name, scal_desc = sdfg.add_scalar(
                "tmp", sdfg.arrays[self.output.data].dtype, transient=True, find_new_name=True
            )
            scal_access = state.add_access(scal_name)
            state.add_edge(self.tasklet, edge.src_conn, scal_access, None, Memlet.from_array(scal_name, scal_desc))
            state.add_edge(scal_access, None, new_tasklet, "__in1", Memlet.from_array(scal_name, scal_desc))
            state.add_memlet_path(in_access, map_entry, new_tasklet, memlet=copy.deepcopy(edge.data), dst_conn="__in2")
            state.add_edge(new_tasklet, "__out", self.map_exit, edge.dst_conn, edge.data)
            state.remove_edge(edge)
