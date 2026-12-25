# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Lift a scalar reduction carried across an innermost map to a ``Reduce`` libnode.

Feed-identity lift, without touching the opaque body: seed the accumulator
with the op identity, fill a per-iteration product buffer, and fold it with a
``Reduce`` (``implementation="vectorized"``). Only accumulators pre-seeded to
the identity are lifted.
"""

import ast
import copy
from typing import Any

from ordered_set import OrderedSet

import dace
from dace import dtypes, nodes, symbolic
from dace.frontend.operations import detect_reduction_type
from dace.memlet import Memlet
from dace.optionals import required
from dace.sdfg import dealias
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.scope import is_in_scope
from dace.sdfg.state import is_read, is_written
from dace.sdfg.tasklet_utils import single_assignment
from dace.sdfg.utils import data_in_edges
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow.warp_tiling import lane_identity_literal, seed_lane_partial
from dace.transformation.dataflow.wcr_conversion import wcr_augassign_body
from dace.transformation.passes.analysis.map_scope import map_body_nodes
from dace.transformation.passes.vectorization import reduce_expansion  # noqa: F401
from dace.transformation.passes.vectorization.utils.reductions import (
    FLOAT_IDENTITY,
    IDENTITY,
    MapReductionInfo,
    recognize_map_reduction,
)

#: Reduction-op token for each ``add_reduce``-friendly ``ReductionType``. Mirrors
#: the ``+`` / ``*`` restriction of :data:`_WCR_LAMBDA` (see its docstring).
_REDTYPE_OP: dict[dtypes.ReductionType, str] = {
    dtypes.ReductionType.Sum: "+",
    dtypes.ReductionType.Product: "*",
}

#: Reduction-op token -> ``Reduce`` WCR lambda. Only ``+`` / ``*``: their identities are finite;
#: ``max`` / ``min`` / bitwise fail the finite-float gate below.
_WCR_LAMBDA: dict[str, str] = {
    "+": "lambda a, b: a + b",
    "*": "lambda a, b: a * b",
}


def _free_syms(expr: object) -> set[str]:
    # The free-symbol NAMES of ``expr``.
    return {str(s) for s in symbolic.pystr_to_symbolic(str(expr)).free_symbols}


def trip_depends_on_enclosing_map(
    state: dace.SDFGState, map_entry: nodes.MapEntry, trip: symbolic.SymbolicType
) -> bool:
    # True if the reduction map's trip count is sized by a param of a map ENCLOSING it -- following the scope tree out
    # through nested-SDFG boundaries.
    syms = _free_syms(trip)
    cur_state, node = state, map_entry
    while syms and cur_state is not None:
        scope = cur_state.scope_dict()
        parent = scope.get(node)
        while parent is not None:
            if isinstance(parent, nodes.MapEntry) and syms & {str(p) for p in parent.map.params}:
                return True
            parent = scope.get(parent)
        # Top scope of this state -> ascend into the enclosing NestedSDFG node, re-expressing the
        # symbols in the OUTER SDFG's names. A symbol absent from the mapping is already an outer
        # name (a global like ``M``) and carries through unchanged.
        nsdfg_node = cur_state.sdfg.parent_nsdfg_node
        if nsdfg_node is None:
            return False
        syms = set().union(
            *(_free_syms(nsdfg_node.symbol_mapping[s]) if s in nsdfg_node.symbol_mapping else {s} for s in syms)
        )
        node, cur_state = nsdfg_node, cur_state.sdfg.parent
    return False


def _const_assign_value(code: str) -> float | None:
    # Numeric value of a ``_out = <number>`` tasklet, or ``None``.
    assign = single_assignment(code)
    if assign is None:
        return None
    v = assign.value
    if isinstance(v, ast.UnaryOp) and isinstance(v.op, (ast.UAdd, ast.USub)) and isinstance(v.operand, ast.Constant):
        inner = v.operand.value
        if isinstance(inner, (int, float)) and not isinstance(inner, bool):
            return -float(inner) if isinstance(v.op, ast.USub) else float(inner)
        return None
    if isinstance(v, ast.Constant) and isinstance(v.value, (int, float)) and not isinstance(v.value, bool):
        return float(v.value)
    return None


class PureWCRReductionInfo:
    """Pure-WCR boundary reduction from :func:`_recognize_pure_wcr_reductions`.

    The ``body -> map_exit`` ``write_edge`` carries the scalar accumulator under a
    ``CR:op`` WCR; accumulator is NOT read at map entry (WCR alone folds).
    """

    __slots__ = ("map_entry", "map_exit", "body", "accumulator", "op", "write_edge")

    def __init__(
        self,
        map_entry: nodes.MapEntry,
        map_exit: nodes.MapExit,
        body: nodes.Node,
        accumulator: str,
        op: str,
        write_edge: MultiConnectorEdge[Memlet],
    ) -> None:
        self.map_entry = map_entry
        self.map_exit = map_exit
        self.body = body
        self.accumulator = accumulator
        self.op = op
        self.write_edge = write_edge


def pure_wcr_map_ok(
    state: "dace.SDFGState", map_entry: "dace.nodes.MapEntry"
) -> tuple[nodes.MapExit, list[nodes.Node], str] | None:
    # Shared map-level guards for a pure-WCR reduction: single-param, unit-step map whose body holds no nested map, at
    # the top of its state or directly inside a top-level map.
    if not isinstance(map_entry, dace.nodes.MapEntry):
        return None
    if len(map_entry.map.params) != 1:
        return None
    _, _, step = map_entry.map.range[-1]
    if (step != 1) and (str(step) != "1"):
        return None
    # A trip sized by an enclosing map param is refused at lift time (the buffer shape would not be in scope).
    outer = state.entry_node(map_entry)
    if outer is not None and state.entry_node(outer) is not None:
        return None
    map_exit = state.exit_node(map_entry)
    # Scope membership, not ``all_nodes_between``: an emptied walk holds no MapEntry, so a map
    # nesting another one would pass this innermost guard.
    inner = map_body_nodes(state, map_entry)
    if any(isinstance(n, dace.nodes.MapEntry) for n in inner):
        return None
    return map_exit, inner, map_entry.map.params[0]


def outer_scope_ok(
    state: dace.SDFGState,
    map_entry: nodes.MapEntry,
    map_exit: nodes.MapExit,
    inner: list[nodes.Node],
    write_edge: MultiConnectorEdge[Memlet],
) -> bool:
    # A reduction map nested in a top-level map: the WCR leaves through the outer exit, the outer params index the
    # destination injectively (each is a bare subset index), and nothing else in the outer scope touches it.
    outer = state.entry_node(map_entry)
    if outer is None:
        return True
    outer_exit = state.exit_node(outer)
    acc = write_edge.data.data
    outs = [e for e in state.out_edges(map_exit) if e.src_conn == "OUT_" + write_edge.dst_conn[len("IN_") :]]
    if len(outs) != 1 or outs[0].dst is not outer_exit:
        return False
    indices = [str(lb).strip() for lb, _, _ in required(write_edge.data.subset)]
    if not all(p in indices for p in outer.map.params):
        return False
    skip = {map_entry, map_exit, *inner}
    if any(e.data is not None and e.data.data == acc for e in state.out_edges(outer)):
        return False
    if any(e is not outs[0] and e.data is not None and e.data.data == acc for e in state.in_edges(outer_exit)):
        return False
    for n in (x for x in map_body_nodes(state, outer) if x not in skip):
        if isinstance(n, dace.nodes.AccessNode) and n.data == acc:
            return False
        if any(e.data is not None and e.data.data == acc for e in state.all_edges(n)):
            return False
    return True


def _validate_pure_wcr_write(
    state: dace.SDFGState,
    map_entry: nodes.MapEntry,
    map_exit: nodes.MapExit,
    inner: list[nodes.Node],
    param: str,
    write_edge: MultiConnectorEdge[Memlet],
) -> PureWCRReductionInfo | None:
    # Per-write guards: one scalar ``body -> map_exit`` WCR edge writing a FIXED (param-independent) scalar accumulator
    # not read at map entry / aliased in scope.

    body = write_edge.src
    acc = write_edge.data.data
    # FIXED scalar accumulator: the write subset must not depend on the map param
    # (else it is an indexed scatter / recurrence, not a scalar fold).
    if param in {str(s) for s in required(write_edge.data.subset).free_symbols}:
        return None
    if not outer_scope_ok(state, map_entry, map_exit, inner, write_edge):
        return None
    desc = state.sdfg.arrays.get(acc)
    if desc is None or not isinstance(desc, (dace.data.Scalar, dace.data.Array)):
        return None
    op = _REDTYPE_OP.get(detect_reduction_type(write_edge.data.wcr))
    if op is None or op not in IDENTITY:
        return None
    # Pure WCR: accumulator NOT read at map entry (else loop-carried RMW) and
    # absent elsewhere in the map scope (no aliasing to silently break).
    if any(e.data is not None and e.data.data == acc for e in state.out_edges(map_entry)):
        return None
    for n in (x for x in inner if x not in (map_entry, map_exit)):
        if isinstance(n, dace.nodes.AccessNode) and n.data == acc:
            return None
        if any(e is not write_edge and e.data is not None and e.data.data == acc for e in state.all_edges(n)):
            return None
    return PureWCRReductionInfo(map_entry, map_exit, body, acc, op, write_edge)


def _scalar_wcr_writes(state: dace.SDFGState, map_exit: nodes.MapExit) -> list[MultiConnectorEdge[Memlet]]:
    # Every scalar-slot (single-element) WCR write edge into ``map_exit``.
    return [
        e
        for e in state.in_edges(map_exit)
        if e.data is not None
        and e.data.data is not None
        and e.data.subset is not None
        and e.data.subset.num_elements() == 1
        and e.data.wcr is not None
    ]


def _recognize_pure_wcr_reductions(
    state: "dace.SDFGState", map_entry: "dace.nodes.MapEntry"
) -> "list[PureWCRReductionInfo]":
    # Recognise EVERY independent pure-WCR scalar reduction on ``map_entry``.
    ok = pure_wcr_map_ok(state, map_entry)
    if ok is None:
        return []
    map_exit, inner, param = ok
    writes = _scalar_wcr_writes(state, map_exit)
    if not writes:
        return []
    if len({e.data.data for e in writes}) != len(writes):
        return []  # two writes to the same accumulator -> not independent
    infos = []
    for write_edge in writes:
        info = _validate_pure_wcr_write(state, map_entry, map_exit, inner, param, write_edge)
        if info is None:
            return []
        infos.append(info)
    return infos


class BatchedPureWCRInfo:
    """Top-level batched pure-WCR reduction into slots indexed by inner map params.

    The chain ``product -> inner exits -> outer exit -> acc`` carries one WCR per
    link (same op); the outer map holds reduction params (absent from the slot)
    and batch params (identity-indexed in the slot), and every inner level is a
    single-param unit-step batch map whose param the slot names exactly once.
    """

    __slots__ = (
        "outer_me",
        "outer_mx",
        "links",
        "levels",
        "op",
        "acc",
        "out_link",
        "outer_box",
        "reduction",
        "slot_index",
        "slot_base",
    )

    def __init__(
        self,
        outer_me: nodes.MapEntry,
        outer_mx: nodes.MapExit,
        links: list,
        levels: list,
        op: str,
        acc: str,
        out_link,
        outer_box,
        reduction: list,
        slot_index: list,
        slot_base: list,
    ) -> None:
        self.outer_me = outer_me
        self.outer_mx = outer_mx
        self.links = links
        self.levels = levels
        self.op = op
        self.acc = acc
        self.out_link = out_link
        self.outer_box = outer_box
        self.reduction = reduction
        self.slot_index = slot_index
        self.slot_base = slot_base


def batched_link_op(wcr: str) -> str | None:
    # The ``+`` / ``*`` token for a chain-link WCR, or ``None`` when unsupported.
    op = _REDTYPE_OP.get(detect_reduction_type(wcr))
    if op is None or op not in FLOAT_IDENTITY or op not in _WCR_LAMBDA:
        return None
    return op


def recognize_batched_pure_wcr(state: dace.SDFGState, outer_me: nodes.MapEntry) -> BatchedPureWCRInfo | None:
    # Recognise a batched pure-WCR reduction whose outer map is top-level: reduction over outer
    # params absent from the per-iteration slot, batch over the rest (identity-indexed) plus inner
    # single-param maps. Single-level multi-slot shapes stay refused (direct tiling owns them).
    if not isinstance(outer_me, dace.nodes.MapEntry):
        return None
    if state.entry_node(outer_me) is not None:
        return None
    outer_mx = state.exit_node(outer_me)
    oparams = list(outer_me.map.params)
    if len(oparams) < 1:
        return None
    scope = state.scope_dict()
    links = [e for e in state.in_edges(outer_mx) if e.data is not None and e.data.wcr is not None]
    if len(links) != 1 or not isinstance(links[0].src, nodes.MapExit):
        return None
    op = batched_link_op(links[0].data.wcr)
    if op is None:
        return None
    acc = links[0].data.data
    levels = []
    cur = links[0].src
    while isinstance(cur, nodes.MapExit):
        cur_me = state.entry_node(cur)
        if cur_me is None or len(cur_me.map.params) != 1:
            return None
        _, _, step = cur_me.map.range[-1]
        if (step != 1) and (str(step) != "1"):
            return None
        parent = scope.get(cur_me)
        while parent is not None and parent is not outer_me:
            parent = scope.get(parent)
        if parent is None:
            return None
        levels.append((cur_me, cur))
        ins = [e for e in state.in_edges(cur) if e.data is not None and e.data.wcr is not None]
        if len(ins) != 1 or batched_link_op(ins[0].data.wcr) != op:
            return None
        links.append(ins[0])
        cur = ins[0].src
    if len(levels) < 1:
        return None
    inner_edge = links[-1]
    if inner_edge.data.subset is None or inner_edge.data.subset.num_elements() != 1:
        return None
    slot_dims = list(inner_edge.data.subset)
    syms_slot = {str(s) for s in inner_edge.data.subset.free_symbols}
    sdfg = state.sdfg
    inner_params = [me.map.params[0] for me, _ in levels]
    reduction = [p for p in oparams if p not in syms_slot]
    batch = [p for p in oparams if p in syms_slot]
    if not reduction:
        return None
    if not (syms_slot <= set(oparams) | set(inner_params) | set(sdfg.symbols)):
        return None
    slot_index = []
    for dim in slot_dims:
        lb, ub, _ = dim
        if symbolic.equal(lb, ub) is not True:
            return None
        slot_index.append(lb)
    uses: dict[str, int] = {}
    for point in slot_index:
        names = _free_syms(point)
        if len(names) > 1:
            return None
        if len(names) == 1:
            (name,) = tuple(names)
            if name in reduction:
                return None
            if name in batch or name in inner_params:
                if str(point).strip() != name:
                    return None
                uses[name] = uses.get(name, 0) + 1
            elif name not in sdfg.symbols:
                return None
    for param in list(batch) + inner_params:
        if uses.get(param, 0) != 1:
            return None
    # Every link must forward exactly the region produced below it: the innermost link carries the
    # slot, each level out replaces its param by its range, and the outer link covers all inner params.
    slot_param: list[str | None] = []
    for point in slot_index:
        names = _free_syms(point)
        name = next(iter(names)) if len(names) == 1 else None
        slot_param.append(name if name in inner_params else None)
    expanded: dict[str, tuple] = {}
    for idx in range(len(levels) - 1, -1, -1):
        me, _ = levels[idx]
        edims = list(links[idx + 1].data.subset)
        if len(edims) != len(slot_dims):
            return None
        for pos, edim in enumerate(edims):
            elb, eub, estep = edim
            if str(estep).strip() != "1":
                return None
            pname = slot_param[pos]
            if pname is not None and pname in expanded:
                lb, ub = expanded[pname]
                if symbolic.equal(elb, lb) is not True or symbolic.equal(eub, ub) is not True:
                    return None
            elif symbolic.equal(elb, slot_index[pos]) is not True or symbolic.equal(eub, slot_index[pos]) is not True:
                return None
        param = me.map.params[0]
        lb, ub, _ = me.map.range[-1]
        expanded[param] = (lb, ub)
    odims = list(links[0].data.subset)
    if len(odims) != len(slot_dims):
        return None
    for pos, odim in enumerate(odims):
        olb, oub, ostep = odim
        if str(ostep).strip() != "1":
            return None
        pname = slot_param[pos]
        if pname is not None and pname in expanded:
            lb, ub = expanded[pname]
            if symbolic.equal(olb, lb) is not True or symbolic.equal(oub, ub) is not True:
                return None
        elif symbolic.equal(olb, slot_index[pos]) is not True or symbolic.equal(oub, slot_index[pos]) is not True:
            return None
    outs = [
        e for e in state.out_edges(outer_mx) if e.data is not None and e.data.wcr is not None and e.data.data == acc
    ]
    if len(outs) != 1:
        return None
    out_link = outs[0]
    if batched_link_op(out_link.data.wcr) != op:
        return None
    if not isinstance(out_link.dst, nodes.AccessNode) or out_link.dst.data != acc:
        return None
    outer_box = out_link.data.subset
    oparams_index = {p: i for i, p in enumerate(oparams)}
    for param in reduction:
        lb, ub, _ = outer_me.map.range[oparams_index[param]]
        if trip_depends_on_enclosing_map(state, outer_me, symbolic.simplify(ub - lb + 1)):
            return None
    if not (set().union(*[_free_syms(s) for s in outer_box.size()]) <= set(sdfg.symbols)):
        return None
    if any(e.data is not None and e.data.data == acc for e in state.out_edges(outer_me)):
        return None
    chain = set(links) | {out_link}
    inner = map_body_nodes(state, outer_me)
    if any(isinstance(n, nodes.AccessNode) and n.data == acc for n in inner):
        return None
    for node in inner:
        if any(
            e is not None and e.data is not None and e.data.data == acc and e not in chain
            for e in state.all_edges(node)
        ):
            return None
    # The innermost producer must be a tasklet (direct write below) or an access node with a single
    # tasklet producer and no other data reader (its edge is retargeted and the node retired);
    # anything else cannot feed the buffer soundly.
    src = inner_edge.src
    if isinstance(src, nodes.AccessNode):
        producers = [e for e in state.in_edges(src) if e.data is not None and not e.data.is_empty()]
        if len(producers) != 1 or not isinstance(producers[0].src, nodes.Tasklet):
            return None
        readers = [e for e in state.out_edges(src) if e.data is not None and not e.data.is_empty()]
        if len(readers) != 1 or readers[0] is not inner_edge:
            return None
    elif not isinstance(src, nodes.Tasklet):
        return None
    slot_base = [d[0] for d in list(outer_box)]
    return BatchedPureWCRInfo(
        outer_me, outer_mx, links, levels, op, acc, out_link, outer_box, reduction, slot_index, slot_base
    )


def lift_batched_pure_wcr(state: dace.SDFGState, info: BatchedPureWCRInfo) -> None:
    # ``recognize_batched_pure_wcr`` made every refusal: this only rewrites.
    # Stage per-iteration products in an identity-initialized buffer, fold them with one batched
    # ``Reduce`` over the reduction axes, then add the partials onto the accumulator with an
    # explicit fold map. A WCR on a single-writer Reduce edge is dropped by codegen, so the
    # accumulation must be explicit to preserve pure-WCR semantics; uniform identity-init covers
    # triangular batch ranges without a coverage proof (shortcut: skip the init only if profiling
    # shows the rectangular memset matters).
    sdfg = state.sdfg
    outer_me, outer_mx = info.outer_me, info.outer_mx
    op, acc = info.op, info.acc
    oparams = list(outer_me.map.params)
    oparams_index = {p: i for i, p in enumerate(oparams)}
    trips, trip_lbs = [], []
    for param in info.reduction:
        lb, ub, _ = outer_me.map.range[oparams_index[param]]
        trips.append(symbolic.simplify(ub - lb + 1))
        trip_lbs.append(lb)
    box_sizes = list(info.outer_box.size())
    bufshape = trips + box_sizes
    dtype = sdfg.arrays[acc].dtype
    # A map over arrays of two devices has no schedule: the staging arrays live beside the accumulator
    storage = sdfg.arrays[acc].storage
    wcr = _WCR_LAMBDA[op]
    identity_val = FLOAT_IDENTITY[op]
    inner_edge = info.links[-1]
    buf, _ = sdfg.add_transient(f"_batched_red_buf_{acc}", bufshape, dtype, storage=storage, find_new_name=True)
    buf_an = state.add_access(buf)
    init_idx = ",".join(f"__b{i}" for i in range(len(bufshape)))
    _, _, init_exit = state.add_mapped_tasklet(
        f"_batched_red_zero_{acc}",
        {f"__b{i}": f"0:{s}" for i, s in enumerate(bufshape)},
        {},
        f"__o = {identity_val:g}",
        {"__o": Memlet(f"{buf}[{init_idx}]")},
        external_edges=True,
    )
    state.add_edge(init_exit, None, outer_me, None, Memlet())
    idx_str = ",".join(
        [f"{r} - ({lb})" for r, lb in zip(info.reduction, trip_lbs)]
        + [f"({s}) - ({o})" for s, o in zip(info.slot_index, info.slot_base)]
    )
    # Chain connector names, captured before the links are removed below: the outer link's
    # endpoints, then per level the link into that exit and the link out of it.
    chain_conns: list[tuple] = [(outer_mx, info.links[0].dst_conn, True), (outer_mx, info.out_link.src_conn, False)]
    for idx, (_, mx) in enumerate(info.levels):
        chain_conns.append((mx, info.links[idx + 1].dst_conn, True))
        chain_conns.append((mx, info.links[idx].src_conn, False))
    if isinstance(inner_edge.src, nodes.AccessNode):
        priv_an = inner_edge.src
        producer = next(e for e in state.in_edges(priv_an) if e.data is not None and not e.data.is_empty())
        prod_node, prod_conn = producer.src, producer.src_conn
        state.remove_node(priv_an)
        sdfg.arrays.pop(priv_an.data, None)
    else:
        prod_node, prod_conn = inner_edge.src, inner_edge.src_conn
        state.remove_edge(inner_edge)
    for edge in info.links[:-1]:
        state.remove_edge(edge)
    # The product leaves through every map exit, so the buffer and the Reduce stay outside the scope.
    exits = [mx for _, mx in reversed(info.levels)] + [outer_mx]
    state.add_memlet_path(prod_node, *exits, buf_an, memlet=Memlet(f"{buf}[{idx_str}]"), src_conn=prod_conn)
    red = state.add_reduce(wcr, axes=list(range(len(info.reduction))), identity=identity_val)
    state.add_edge(buf_an, None, red, "_in", Memlet(f"{buf}[{','.join(f'0:{s}' for s in bufshape)}]"))
    acc_node = info.out_link.dst
    out_box = copy.deepcopy(info.out_link.data.subset)
    state.remove_edge(info.out_link)
    partial, _ = sdfg.add_transient(
        f"_batched_red_partial_{acc}", list(info.outer_box.size()), dtype, storage=storage, find_new_name=True
    )
    partial_an = state.add_access(partial)
    state.add_edge(
        red, "_out", partial_an, None, Memlet(f"{partial}[{','.join(f'0:{s}' for s in info.outer_box.size())}]")
    )
    fold_idx = ",".join(f"__f{i}" for i in range(len(list(info.outer_box.size()))))
    fold_ranges = {f"__f{i}": f"0:{s}" for i, s in enumerate(info.outer_box.size())}
    outer_lbs = [d[0] for d in list(info.outer_box)]
    inner_slot = ",".join(f"({o}) + __f{i}" for i, o in enumerate(outer_lbs))
    _, _, _ = state.add_mapped_tasklet(
        f"_batched_red_fold_{acc}",
        fold_ranges,
        {
            "__in1": Memlet(f"{acc}[{inner_slot}]"),
            "__in2": Memlet(f"{partial}[{fold_idx}]"),
        },
        f"__out = {wcr_augassign_body(wcr)}",
        {"__out": Memlet(f"{acc}[{inner_slot}]")},
        external_edges=True,
        # The fold reads the partials the Reduce wrote: a fresh read node would leave it unordered behind the Reduce.
        input_nodes={partial: partial_an},
        output_nodes={acc: acc_node},
    )
    for mx, conn, is_in in chain_conns:
        if conn is None:
            continue
        used = (
            any(e.dst_conn == conn for e in state.in_edges(mx))
            if is_in
            else any(e.src_conn == conn for e in state.out_edges(mx))
        )
        if not used:
            mx.remove_in_connector(conn) if is_in else mx.remove_out_connector(conn)


class LiftMapReductionToReduce(ppl.Pass):
    """Lift map-carried scalar reductions to product-map + ``Reduce`` libnode.

    :param vectorized: stamp ``implementation="vectorized"`` on the emitted
        ``Reduce`` so :class:`ExpandReduceVectorized` lowers it (the
        self-contained, no-tile-node CPU vectorized fold). Default ``True``.
    """

    def __init__(
        self,
        vectorized: bool = True,
        pure_wcr_only: bool = False,
        nested_only: bool = False,
        wcr_free_output: bool = False,
        lift_batched: bool = False,
    ) -> None:
        super().__init__()
        self._vectorized = vectorized
        #: Lift ONLY pure-WCR boundary reductions (skip RMW recogniser). For the
        #: early pipeline call before ``WCRToAugAssign`` rewrites the WCR away; the
        #: RMW shape is lifted later, after ``LoopToMap`` produces the map.
        self._pure_wcr_only = pure_wcr_only
        #: Lift only reductions whose map is inside a nested SDFG: those cannot keep a boundary WCR (no WCR
        #: inside NSDFGs), so they become buffer + ``Reduce``. Used together with ``wcr_free_output``.
        self._nested_only = nested_only
        #: Emit the fold without a WCR: ``Reduce(buf) -> _partial`` then ``acc = acc <op> _partial``, since
        #: an in-NSDFG WCR output edge would be dropped by the tile emitter. Value-preserving. Also lifts a
        #: reduction map nested in a top-level map, keeping its WCR on the outer map's exit.
        self._wcr_free_output = wcr_free_output
        #: Also lift top-level batched pure-WCR reductions (per-slot folds over outer
        #: params into inner-indexed slots) when ``nested_only`` would otherwise skip
        #: top-level maps. Scalar top-level lifts stay gated; only the batched path is
        #: enabled. Default ``False`` (existing pipeline behavior unchanged); the
        #: vectorizer sets it to enable exactly the batched path.
        self._lift_batched = lift_batched

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Memlets | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: dace.SDFG, _: dict[str, Any]) -> int | None:
        """Lift every recognised map-carried reduction in ``sdfg`` (recursively).

        :param sdfg: The SDFG to transform in place.
        :returns: The number of reductions lifted, or ``None`` if none.
        """
        targets = [
            (n, g)
            for n, g in sdfg.all_nodes_recursive()
            if isinstance(n, nodes.MapEntry) and isinstance(g, dace.SDFGState)
        ]
        count = 0
        for me, state in targets:
            if me not in state.nodes():
                continue  # removed by an earlier lift in this sweep
            # A persistent team shares a map out among its threads and runs what is outside a map on every one of
            # them: a lifted buffer would be private and partly filled, and every thread would add its fold
            if is_in_scope(state.sdfg, state, me, [dtypes.ScheduleType.CPU_Persistent]):
                continue
            # ``nested_only``: skip a top-level reduction (kept as a map-exit WCR); only a
            # reduction trapped inside a body NSDFG or a map body needs materialising to a buffer + Reduce.
            # Explicit ``lift_batched`` opt-in still lifts top-level batched per-slot folds
            # (scalar top-level lifts stay gated).
            # A reduction map inside a top-level map body is lifted only for the tile emitter (``wcr_free_output``).
            in_map_body = self._wcr_free_output and state.entry_node(me) is not None
            if self._nested_only and state.sdfg.parent_nsdfg_node is None and not in_map_body:
                if self._lift_batched:
                    batched = recognize_batched_pure_wcr(state, me)
                    if batched is not None:
                        lift_batched_pure_wcr(state, batched)
                        count += 1
                continue
            # Pure-WCR boundary reductions (``acc(CR:op)`` at MapExit, no carry-in); several independent
            # accumulators (azimint ``s += a[j]; cnt += 1``) lift in place. Tried before the RMW recognizer.
            pures = _recognize_pure_wcr_reductions(state, me)
            if pures:
                lifted = 0
                for pure in pures:
                    if self._lift_pure_wcr(state, pure):
                        lifted += 1
                if lifted:
                    count += 1
                    continue
            batched = recognize_batched_pure_wcr(state, me)
            if batched is not None:
                lift_batched_pure_wcr(state, batched)
                count += 1
                continue
            if self._pure_wcr_only:
                continue
            info = recognize_map_reduction(state, me)
            if info is None:
                continue
            if self._lift(state, info):
                count += 1
        return count or None

    def _lift_pure_wcr(self, state: dace.SDFGState, info: "PureWCRReductionInfo") -> bool:
        # Lift a pure-WCR boundary reduction to a product buffer + Reduce.
        sdfg = state.sdfg
        me, mx, acc, op, write_edge = (info.map_entry, info.map_exit, info.accumulator, info.op, info.write_edge)
        param = me.map.params[0]
        lb, ub, _ = me.map.range[-1]
        trip = symbolic.simplify(ub - lb + 1)
        if trip_depends_on_enclosing_map(state, me, trip):
            return False
        dtype = sdfg.arrays[acc].dtype
        wcr = _WCR_LAMBDA.get(op)
        if wcr is None:
            return False
        identity_val = FLOAT_IDENTITY.get(op)
        if identity_val is None:
            return False

        # Locate the map_exit -> acc sink edge that the WCR write drains into.
        write_out_conn = "OUT_" + write_edge.dst_conn[len("IN_") :]
        mx_out = [e for e in state.out_edges(mx) if e.src_conn == write_out_conn]
        if len(mx_out) != 1:
            return False
        mx_out_edge = mx_out[0]
        acc_node = mx_out_edge.dst
        # Nested in a top-level map: the WCR stays on the outer map exit's boundary edge.
        at_outer_exit = isinstance(acc_node, nodes.MapExit)
        if not at_outer_exit and not (isinstance(acc_node, nodes.AccessNode) and acc_node.data == acc):
            return False
        # The accumulator slot actually written (``acc[i]`` / ``acc[0]``), preserved so the
        # fold writes the same element -- captured before the buffer redirect below.
        acc_subset = copy.deepcopy(mx_out_edge.data.subset)
        producer = write_edge.src
        nested = isinstance(producer, nodes.NestedSDFG)
        # A connector that also reads, or feeds a second edge, cannot be restated as one iteration's partial
        if nested and (
            write_edge.src_conn in producer.in_connectors
            or len(list(state.out_edges_by_connector(producer, write_edge.src_conn))) != 1
        ):
            return False

        # all preconditions hold; mutate from here on
        buf, _ = sdfg.add_transient(f"_red_buf_{acc}", (trip,), dtype, find_new_name=True)
        # Per-iteration result -> product buffer (drop the WCR carry).
        slot = dace.Memlet(f"{buf}[{param} - ({lb})]")
        if not nested:
            write_edge.data = slot
        else:
            # The nested SDFG's connector describes the accumulator's container and its body may fold into it:
            # it takes a per-iteration partial, seeded with the identity, that is then stored in the buffer
            part, _ = sdfg.add_scalar(f"_red_part_{acc}", dtype, transient=True, find_new_name=True)
            dealias.reduce_connector(producer.sdfg, write_edge.src_conn, sdfg.arrays[part])
            part_node = state.add_access(part)
            state.add_edge(producer, write_edge.src_conn, part_node, None, dace.Memlet(f"{part}[0]"))
            state.add_edge(part_node, None, mx, write_edge.dst_conn, dace.Memlet(data=buf, subset=slot.subset))
            state.remove_edge(write_edge)
            seed_lane_partial(state, producer, part, lane_identity_literal(dtype, identity_val))
        buf_node = state.add_access(buf)
        state.remove_edge(mx_out_edge)
        state.add_edge(mx, write_out_conn, buf_node, None, dace.Memlet(f"{buf}[0:{trip}]"))

        red = state.add_reduce(wcr, axes=[0], identity=identity_val)
        if self._vectorized:
            red.implementation = "vectorized"
        state.add_edge(buf_node, None, red, "_in", dace.Memlet(f"{buf}[0:{trip}]"))
        if self._wcr_free_output and not at_outer_exit:
            # Reduce(buf) -> _partial (plain), then acc = acc <op> _partial (plain RMW). No
            # WCR survives, so the reduction is legal inside a body NSDFG.

            partial, _ = sdfg.add_scalar(f"_red_partial_{acc}", dtype, transient=True, find_new_name=True)
            partial_node = state.add_access(partial)
            state.add_edge(red, "_out", partial_node, None, dace.Memlet(f"{partial}[0]"))
            fold = state.add_tasklet(
                "reduce_accum", OrderedSet(("__in1", "__in2")), {"__out"}, f"__out = {wcr_augassign_body(wcr)}"
            )
            state.add_edge(
                state.add_access(acc), None, fold, "__in1", dace.Memlet(data=acc, subset=copy.deepcopy(acc_subset))
            )
            state.add_edge(partial_node, None, fold, "__in2", dace.Memlet(f"{partial}[0]"))
            state.add_edge(fold, "__out", acc_node, None, dace.Memlet(data=acc, subset=copy.deepcopy(acc_subset)))
            return True
        # Reduce(buf) -> acc, WCR-accumulated into the prior acc (top-level boundary form).
        out_mem = dace.Memlet(data=acc, subset=copy.deepcopy(acc_subset))
        out_mem.wcr = wcr
        state.add_edge(red, "_out", acc_node, mx_out_edge.dst_conn, out_mem)
        return True

    @staticmethod
    def _split_inout_connector(state: dace.SDFGState, info: MapReductionInfo) -> MultiConnectorEdge[Memlet] | None:
        # Give the accumulator distinct in/out connectors on the body NSDFG.
        body = info.body
        read_conn, write_conn = info.read_edge.dst_conn, info.write_edge.src_conn
        if not isinstance(body, nodes.NestedSDFG) or read_conn != write_conn:
            return info.write_edge  # already distinct (spmv) or a flat tasklet body
        conn = write_conn
        inner = body.sdfg
        idesc = inner.arrays[conn]
        new_inner, _ = inner.add_array(
            f"{conn}_acc_w", idesc.shape, idesc.dtype, storage=idesc.storage, transient=False, find_new_name=True
        )
        renamed = False
        for st in inner.states():
            for an in list(st.data_nodes()):
                if an.data == conn and is_written(st, an) and not is_read(st, an):
                    an.data = new_inner
                    for e in st.in_edges(an):
                        if e.data is not None and e.data.data == conn:
                            e.data.data = new_inner
                    renamed = True
        if not renamed:
            del inner.arrays[new_inner]
            return None
        body.add_out_connector(new_inner)
        we = info.write_edge
        new_we = state.add_edge(body, new_inner, we.dst, we.dst_conn, copy.deepcopy(we.data))
        state.remove_edge(we)
        if not any(e.src_conn == conn for e in state.out_edges(body)):
            body.remove_out_connector(conn)
        info.write_edge = new_we
        return new_we

    def _lift(self, state: dace.SDFGState, info: MapReductionInfo) -> bool:
        # Perform the feed-identity lift for one recognised reduction.
        sdfg = state.sdfg
        me, mx = info.map_entry, info.map_exit
        acc = info.accumulator
        param = me.map.params[0]
        lb, ub, _ = me.map.range[-1]
        trip = symbolic.simplify(ub - lb + 1)
        if trip_depends_on_enclosing_map(state, me, trip):
            return False
        dtype = sdfg.arrays[acc].dtype

        wcr = _WCR_LAMBDA.get(info.op)
        if wcr is None:
            return False
        try:
            identity_val = float(info.identity)
        except (TypeError, ValueError):
            return False  # defensive: only +/* reach here, with finite identities 0/1

        # validate every precondition BEFORE mutating (atomic lift)
        # Locate the accumulator's map-entry feed and post-map sink. The inout
        # split retargets only the body->map_exit *src* connector, so these lookups
        # (keyed off the unchanged ``write_edge.dst_conn`` / read connector) stay valid.
        read_in_conn = "IN_" + info.read_edge.src_conn[len("OUT_") :]
        me_in = [e for e in state.in_edges(me) if e.dst_conn == read_in_conn]
        write_out_conn = "OUT_" + info.write_edge.dst_conn[len("IN_") :]
        mx_out = [e for e in state.out_edges(mx) if e.src_conn == write_out_conn]
        if len(me_in) != 1 or len(mx_out) != 1:
            return False
        me_in_edge, mx_out_edge = me_in[0], mx_out[0]
        acc_in_node, acc_out_node = me_in_edge.src, mx_out_edge.dst
        if not (isinstance(acc_in_node, nodes.AccessNode) and acc_in_node.data == acc):
            return False
        if not (isinstance(acc_out_node, nodes.AccessNode) and acc_out_node.data == acc):
            return False

        # Correctness gate: accumulator pre-seeded to the op identity, so seeding
        # the fold with the identity reproduces ``init (op) fold``.
        # Ordering edges seed nothing; overwriting one with a real memlet would leave the
        # accumulator with no writer and read uninitialized memory as the identity.
        slot = copy.deepcopy(info.write_edge.data.subset)  # the fixed accumulator element, not always [0]
        init_edges = data_in_edges(state, acc_in_node)
        if not init_edges:
            return False
        for ie in init_edges:
            if not isinstance(ie.src, nodes.Tasklet):
                return False
            # a seed of another element does not initialise the accumulator
            if ie.data.data != acc or ie.data.subset != slot:
                return False
            val = _const_assign_value(ie.src.code.as_string)
            if val is None or val != identity_val:
                return False

        # all preconditions hold; mutate from here on
        # Split a shared inout accumulator connector so identity (in) and product
        # buffer (out) ride separate ports.
        write_edge = self._split_inout_connector(state, info)
        if write_edge is None:
            return False

        buf, _ = sdfg.add_transient(f"_red_buf_{acc}", (trip,), dtype, find_new_name=True)
        zero, _ = sdfg.add_scalar(f"_red_zero_{acc}", dtype, transient=True, find_new_name=True)
        zero_slot = "0"
        # A nested body's connector descriptor is the outer container and the body picks the element (No-View):
        # it reads the identity from a transient shaped like the accumulator, at the accumulator's slot.
        nested = isinstance(info.body, nodes.NestedSDFG)
        if nested:
            del sdfg.arrays[zero]
            zero_desc = copy.deepcopy(sdfg.arrays[acc])
            zero_desc.transient = True
            zero = sdfg.add_datadesc(f"_red_zero_{acc}", zero_desc, find_new_name=True)
            zero_slot = str(slot)

        # READ side: rename pre-map accumulator + its seed writes to the fresh
        # identity scalar, so ``acc`` has a single writer (the Reduce) -- no
        # two-access-node aliasing.
        acc_in_node.data = zero
        me_in_edge.data = dace.Memlet(f"{zero}[{zero_slot}]")
        info.read_edge.data = dace.Memlet(f"{zero}[{zero_slot}]")
        for ie in init_edges:
            ie.data = dace.Memlet(f"{zero}[{zero_slot}]")

        # WRITE side: per-iteration result -> product buffer (drop the carry). A nested body writes the
        # accumulator's slot of an accumulator-shaped transient, which is copied into the buffer.
        if not nested:
            write_edge.data = dace.Memlet(f"{buf}[{param} - ({lb})]")
        else:
            part_desc = copy.deepcopy(sdfg.arrays[acc])
            part_desc.transient = True
            part = sdfg.add_datadesc(f"_red_part_{acc}", part_desc, find_new_name=True)
            part_node = state.add_access(part)
            state.add_edge(
                write_edge.src, write_edge.src_conn, part_node, None, dace.Memlet(data=part, subset=copy.deepcopy(slot))
            )
            state.add_edge(
                part_node,
                None,
                write_edge.dst,
                write_edge.dst_conn,
                dace.Memlet(data=buf, subset=f"{param} - ({lb})", other_subset=copy.deepcopy(slot)),
            )
            state.remove_edge(write_edge)
        buf_node = state.add_access(buf)
        state.remove_edge(mx_out_edge)
        state.add_edge(mx, write_out_conn, buf_node, None, dace.Memlet(f"{buf}[0:{trip}]"))

        # Reduce(buf) -> acc, vectorized.
        red = state.add_reduce(wcr, axes=[0], identity=identity_val)
        if self._vectorized:
            red.implementation = "vectorized"
        state.add_edge(buf_node, None, red, "_in", dace.Memlet(f"{buf}[0:{trip}]"))
        state.add_edge(red, "_out", acc_out_node, None, dace.Memlet(data=acc, subset=slot))

        # A data-dependent trip (spmv ``indptr[i]`` bounds) is wrapped in a single-iteration map whose
        # dynamic-range connectors redefine the symbols; interstate bindings do not survive the re-nest.
        self._scope_dynamic_range_symbols(state, me, mx, buf_node, red)

        return True

    @staticmethod
    def _scope_dynamic_range_symbols(
        state: dace.SDFGState, me: nodes.MapEntry, mx: nodes.MapExit, buf_node: nodes.AccessNode, red: nodes.LibraryNode
    ) -> None:
        # Wrap the lifted product-map + buffer + ``Reduce`` in a single-iteration map that re-defines the product-map's
        # data-dependent range symbols as dynamic-range connectors.
        sdfg = state.sdfg
        range_syms = {str(s) for s in me.map.range.free_symbols} & set(sdfg.symbols)
        if not range_syms:
            return

        # Resolve each range symbol to its interstate-edge scalar source.
        scalar_src = {}
        for ie in sdfg.edges():
            for sym, rhs in ie.data.assignments.items():
                if sym in range_syms and rhs is not None:
                    rhs = rhs.strip()
                    if rhs in sdfg.arrays and isinstance(sdfg.arrays[rhs], dace.data.Scalar):
                        scalar_src[sym] = rhs
        if set(scalar_src) != range_syms:
            return  # not all symbols scalar-bound dynamic ranges; nothing to scope

        # Scope membership, not ``all_nodes_between``: an emptied walk drops the fill body out of
        # the cluster, and every ``me -> body`` edge then reads as leaving the cluster and gets
        # rerouted through the wrap map.
        cluster: OrderedSet[nodes.Node] = OrderedSet(map_body_nodes(state, me))
        cluster |= (me, mx, buf_node, red)
        me_w, mx_w = state.add_map("reduce_scope", {"__reduce_scope_it": "0:1"})

        # Dynamic-range connectors re-defining the symbols from their scalars.
        for sym, src in scalar_src.items():
            me_w.add_in_connector(sym)
            state.add_edge(state.add_access(src), None, me_w, sym, dace.Memlet(f"{src}[0]"))
            # The scope binds it now, and a scope-bound name is never an SDFG symbol
            sdfg.remove_symbol(sym)

        # Route every cluster<->outside edge through the wrap map. Internal edges
        # and the dynamic-range feeds just added are left alone.
        idx = 0
        for e in list(state.all_edges(*cluster)):
            if e.src in (me_w, mx_w) or e.dst in (me_w, mx_w):
                continue
            src_in, dst_in = e.src in cluster, e.dst in cluster
            if src_in == dst_in:
                continue  # internal edge or unrelated
            idx += 1
            ic, oc = f"IN_rsc{idx}", f"OUT_rsc{idx}"
            gate = me_w if dst_in else mx_w
            gate.add_in_connector(ic)
            gate.add_out_connector(oc)
            state.add_edge(e.src, e.src_conn, gate, ic, copy.deepcopy(e.data))
            state.add_edge(gate, oc, e.dst, e.dst_conn, copy.deepcopy(e.data))
            state.remove_edge(e)

        # The buffer's symbolic shape is only valid inside the wrap scope where
        # the symbols are defined; allocate it there.
        sdfg.arrays[buf_node.data].lifetime = dace.dtypes.AllocationLifetime.Automatic
