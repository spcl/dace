# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Reduction recognition and the identity of each supported operation."""

import ast
from dataclasses import dataclass

import dace
from dace.memlet import Memlet
from dace.optionals import required
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.tasklet_utils import single_assignment
from dace.transformation.passes.analysis.map_scope import map_body_nodes

# Identity element per supported reduction op (interpreted as numeric literals at emit time).
IDENTITY = {
    "+": "0",
    "*": "1",
    "&": "~0",
    "|": "0",
    "^": "0",
    "max": "-inf",
    "min": "+inf",
}

#: The identities a floating-point buffer can hold (``&``'s all-ones has none).
FLOAT_IDENTITY: dict[str, float] = {op: float(value) for op, value in IDENTITY.items() if value != "~0"}


# AST node -> reduction-op token (an ``IDENTITY`` key); max/min are calls, not infix.
_AST_BINOP_TO_OP: dict[type[ast.operator], str] = {
    ast.Add: "+",
    ast.Mult: "*",
    ast.BitAnd: "&",
    ast.BitOr: "|",
    ast.BitXor: "^",
}
_AST_BOOLOP_TO_OP: dict[type[ast.boolop], str] = {
    ast.Or: "|",
    ast.And: "&",
}
_CALL_REDUCERS = {"max", "min"}


@dataclass(frozen=True, slots=True)
class ReductionInfo:
    """Recognised scalar reduction (operator, accumulator, identity)."""

    op: str
    accumulator: str
    identity: str


def _reduction_op_and_operands(rhs: ast.AST) -> tuple[str, list[ast.expr]] | None:
    """``(op_token, operands)`` for a reduction RHS, or ``None``."""
    if isinstance(rhs, ast.BinOp):
        op = _AST_BINOP_TO_OP.get(type(rhs.op))
        return (op, [rhs.left, rhs.right]) if op is not None else None
    if isinstance(rhs, ast.BoolOp) and len(rhs.values) == 2:
        op = _AST_BOOLOP_TO_OP.get(type(rhs.op))
        return (op, list(rhs.values)) if op is not None else None
    if (
        isinstance(rhs, ast.Call)
        and isinstance(rhs.func, ast.Name)
        and rhs.func.id in _CALL_REDUCERS
        and len(rhs.args) == 2
    ):
        return (rhs.func.id, list(rhs.args))
    return None


def _has_data(edge: MultiConnectorEdge[Memlet]) -> bool:
    return edge.data is not None and not edge.data.is_empty()


def recognize_reduction(state: "dace.SDFGState", tasklet: "dace.nodes.Tasklet") -> ReductionInfo | None:
    """Recognise a read-modify-write scalar reduction tasklet; ``None`` if not recognised."""
    if not isinstance(tasklet, dace.nodes.Tasklet):
        return None
    if tasklet.code.language != dace.dtypes.Language.Python:
        return None
    assign = single_assignment(tasklet.code.as_string)
    if assign is None or len(assign.targets) != 1 or not isinstance(assign.targets[0], ast.Name):
        return None
    parsed = _reduction_op_and_operands(assign.value)
    if parsed is None:
        return None
    op, operands = parsed
    if op not in IDENTITY:
        return None

    out_edges = [e for e in state.out_edges(tasklet) if _has_data(e)]
    in_edges = [e for e in state.in_edges(tasklet) if _has_data(e)]
    if len(out_edges) != 1:
        return None
    write_edge = out_edges[0]
    if not isinstance(write_edge.dst, dace.nodes.AccessNode):
        return None
    accum = write_edge.dst.data

    # The accumulator must also be *read* by this tasklet: some in-edge
    # comes from an AccessNode for the same data, and that in-connector
    # appears as a direct operand of the top-level reduction op.
    operand_names = {o.id for o in operands if isinstance(o, ast.Name)}
    for e in in_edges:
        if not isinstance(e.src, dace.nodes.AccessNode) or e.src.data != accum:
            continue
        if e.dst_conn in operand_names:
            return ReductionInfo(op=op, accumulator=accum, identity=IDENTITY[op])
    return None


@dataclass(slots=True)
class MapReductionInfo:
    """Recognised scalar reduction carried across an innermost map."""

    op: str
    identity: str
    accumulator: str
    map_entry: "dace.nodes.MapEntry"
    map_exit: "dace.nodes.MapExit"
    body: "dace.nodes.Node"
    read_edge: MultiConnectorEdge[Memlet]
    write_edge: MultiConnectorEdge[Memlet]


def _reduction_op_for_connector(tasklet: "dace.nodes.Tasklet", conn: str) -> str | None:
    """Reduction op of ``tasklet`` when ``conn`` feeds its top-level associative binop."""
    if not isinstance(tasklet, dace.nodes.Tasklet) or tasklet.code.language != dace.dtypes.Language.Python:
        return None
    assign = single_assignment(tasklet.code.as_string)
    if assign is None or len(assign.targets) != 1:
        return None
    parsed = _reduction_op_and_operands(assign.value)
    if parsed is None:
        return None
    op, operands = parsed
    if op not in IDENTITY:
        return None
    if conn in {o.id for o in operands if isinstance(o, ast.Name)}:
        return op
    return None


def _op_through_body(
    state: "dace.SDFGState",
    body: "dace.nodes.Node",
    read_edge: MultiConnectorEdge[Memlet],
) -> str | None:
    """Recover the reduction op combining the accumulator inside ``body``."""
    if isinstance(body, dace.nodes.Tasklet):
        info = recognize_reduction(state, body)
        return info.op if info is not None else None
    if not isinstance(body, dace.nodes.NestedSDFG):
        return None
    cin = read_edge.dst_conn
    if cin is None:
        return None
    inner = body.sdfg
    for st in inner.states():
        # A view of the connector (the No-View form of a sliced connector) reads the same element.
        frontier = [an for an in st.data_nodes() if an.data == cin]
        while frontier:
            an = frontier.pop()
            for oe in st.out_edges(an):
                if isinstance(oe.dst, dace.nodes.AccessNode) and isinstance(oe.dst.desc(inner), dace.data.View):
                    frontier.append(oe.dst)
                    continue
                op = _reduction_op_for_connector(oe.dst, oe.dst_conn)
                if op is not None:
                    return op
    return None


def recognize_map_reduction(state: "dace.SDFGState", map_entry: "dace.nodes.MapEntry") -> MapReductionInfo | None:
    """Recognise a scalar reduction carried across an innermost map; ``None`` if not recognised."""
    if not isinstance(map_entry, dace.nodes.MapEntry):
        return None
    if len(map_entry.map.params) != 1:
        return None
    _, _, step = map_entry.map.range[-1]
    if (step != 1) and (str(step) != "1"):
        return None
    map_exit = state.exit_node(map_entry)
    # Innermost only: no nested map in scope.
    inner = map_body_nodes(state, map_entry)
    if any(isinstance(n, dace.nodes.MapEntry) for n in inner):
        return None
    body_nodes = [n for n in inner if n not in (map_entry, map_exit)]
    if len(body_nodes) != 1:
        return None
    body = body_nodes[0]

    def _scalar_slot(e: MultiConnectorEdge[Memlet]) -> bool:
        return (
            e.data is not None
            and e.data.data is not None
            and e.data.subset is not None
            and e.data.subset.num_elements() == 1
        )

    reads = {e.data.data: e for e in state.out_edges(map_entry) if e.dst is body and _scalar_slot(e)}
    writes = {e.data.data: e for e in state.in_edges(map_exit) if e.src is body and _scalar_slot(e)}
    for acc in [a for a in writes if a in reads]:  # edge order, not hash order
        desc = state.sdfg.arrays.get(acc)
        if desc is None or not isinstance(desc, (dace.data.Scalar, dace.data.Array)):
            continue
        read_edge, write_edge = reads[acc], writes[acc]
        # ``y[j] = y[j] + e`` is element-wise, not a reduction: the slot must be one fixed element
        if (
            read_edge.data.subset != write_edge.data.subset
            or set(map_entry.map.params) & required(write_edge.data.subset).free_symbols
        ):
            continue
        op = _op_through_body(state, body, read_edge)
        if op is None or op not in IDENTITY:
            continue
        return MapReductionInfo(
            op=op,
            identity=IDENTITY[op],
            accumulator=acc,
            map_entry=map_entry,
            map_exit=map_exit,
            body=body,
            read_edge=read_edge,
            write_edge=write_edge,
        )
    return None
