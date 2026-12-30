# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import ast
import copy

import numpy as np

from dace import SDFG, Memlet, SDFGState, dtypes, nodes, properties, subsets, symbolic
from dace import graphlib as nx
from dace.frontend.operations import detect_reduction_type
from dace.frontend.python.astutils import ASTFindReplace
from dace.libraries.standard.block_reduce import block_allreduce_code, block_redop, fold_over_warp
from dace.sdfg import dealias
from dace.sdfg import graph as gr
from dace.sdfg import utils as sdutil
from dace.transformation import helpers as xfh
from dace.transformation import transformation as xf


def lane_identity_literal(dtype: dtypes.typeclass, identity: int | float | np.number) -> str:
    """``identity`` as a DaCe Python literal of ``dtype``; integers stay integers (a 64-bit extreme through
    ``float`` rounds out of range)."""
    if np.issubdtype(dtype.type, np.integer):
        return f"dace.{dtype.to_string()}({int(identity)})"
    return f"dace.{dtype.to_string()}({float(identity)!r})"


def applied_wcr(wcr: str, old: str, new: str) -> str:
    """The body of the reduction ``wcr`` for the names ``old`` and ``new``, as Python."""
    function = ast.parse(wcr, mode="eval").body
    first, second = (arg.arg for arg in function.args.args)
    return ast.unparse(ASTFindReplace({first: old, second: new}).visit(function.body))


def bind_lane_symbol(inner: SDFG, lane_sdfg: SDFG, name: str = "__tid") -> None:
    """Map symbol ``name`` (the lane, ``__tid``) into ``inner`` and every nested SDFG between it and ``lane_sdfg``,
    which defines it."""
    while inner is not lane_sdfg and inner.parent_nsdfg_node is not None:
        inner.parent_nsdfg_node.symbol_mapping[name] = symbolic.pystr_to_symbolic(name)
        if name not in inner.symbols:
            inner.add_symbol(name, dtypes.int32)
        inner = inner.parent_sdfg


def seed_lane_partial(state: SDFGState, inner_map: nodes.MapEntry, name: str, literal: str) -> None:
    """Set ``name`` to ``literal`` in the scope of ``inner_map``, ordered before it."""
    seed = state.add_tasklet("lane_partial_seed", {}, {"__out"}, f"__out = {literal}")
    parent = state.entry_node(inner_map)
    if parent is not None:
        state.add_nedge(parent, seed, Memlet())
    write = state.add_write(name)
    state.add_edge(seed, "__out", write, None, Memlet(name))
    state.add_nedge(write, inner_map, Memlet())


def accumulator_source(state: SDFGState, inner_map: nodes.MapEntry, data: str) -> nodes.AccessNode | None:
    """The access node holding ``data`` as ``inner_map`` starts: the last one upstream of the map in its scope, else
    ``None`` (the value an earlier state or kernel left)."""
    upstream = nx.ancestors(state._nx, inner_map)
    scope = state.entry_node(inner_map)
    held = [n for n in upstream if isinstance(n, nodes.AccessNode) and n.data == data and state.entry_node(n) is scope]
    # The last write before the map is the one no other holder of ``data`` follows
    last = [n for n in held if not any(m is not n and nx.has_path(state._nx, n, m) for m in held)]
    return last[0] if len(last) == 1 else None


def owns_element(kernel: nodes.MapEntry, memlet: Memlet) -> bool:
    """Whether every parameter of ``kernel`` is a whole index of one dimension of ``memlet`` (one element each)."""
    subset = memlet.subset
    assert isinstance(subset, subsets.Range)
    indices = {str(begin) for begin, end, step in subset.ranges if begin == end}
    return subset.num_elements() == 1 and all(param in indices for param in kernel.map.params)


def accumulate_per_lane(state: SDFGState, inner_map: nodes.MapEntry, out_edge: gr.MultiConnectorEdge[Memlet]) -> None:
    """Give each lane a private partial per element that ``inner_map`` reduces single values into behind ``out_edge``,
    and combine it into that element once, when the lane's share is done. The combine keeps the conflict resolution,
    so this changes how often lanes meet on an element, never whether it is resolved. An element that varies along
    ``inner_map`` keeps its per-iteration reduction."""
    sdfg = state.sdfg
    inner_exit = state.exit_node(inner_map)
    connector = out_edge.src_conn[len("OUT_") :]
    writes = state.in_edges_by_connector(inner_exit, f"IN_{connector}")
    elements: dict[str, list[gr.MultiConnectorEdge[Memlet]]] = {}
    for edge in writes:
        subset = edge.data.subset
        scalar = isinstance(edge.src, nodes.AccessNode) and sdfg.arrays[edge.src.data].total_size == 1
        if not (isinstance(edge.src, nodes.Tasklet) or scalar) or edge.data.wcr is None or edge.data.dynamic:
            return
        if subset.num_elements() != 1 or {str(s) for s in subset.free_symbols} & set(inner_map.map.params):
            return
        elements.setdefault(str(subset), []).append(edge)

    desc = sdfg.arrays[out_edge.data.data]
    redtype = detect_reduction_type(out_edge.data.wcr)
    identity = None if redtype == dtypes.ReductionType.Custom else dtypes.reduction_identity(desc.dtype, redtype)
    if identity is None:
        return

    for number, edges in enumerate(elements.values()):
        element = copy.deepcopy(edges[0].data)
        name, _ = sdfg.add_scalar(f"{element.data}_lane", desc.dtype, transient=True, find_new_name=True)
        seed_lane_partial(state, inner_map, name, lane_identity_literal(desc.dtype, identity))
        partial = f"{connector}_lane{number}"
        inner_exit.add_in_connector(f"IN_{partial}")
        inner_exit.add_out_connector(f"OUT_{partial}")
        for edge in edges:
            memlet = Memlet(data=name, subset="0", wcr=element.wcr)
            state.add_edge(edge.src, edge.src_conn, inner_exit, f"IN_{partial}", memlet)
            state.remove_edge(edge)
        total = state.add_access(name)
        state.add_edge(inner_exit, f"OUT_{partial}", total, None, Memlet(data=name, subset="0", wcr=element.wcr))
        combine = state.add_tasklet("lane_combine", {"__in"}, {"__out"}, "__out = __in")
        state.add_edge(total, None, combine, "__in", Memlet(name))
        state.add_edge(combine, "__out", out_edge.dst, out_edge.dst_conn, element)
    state.remove_edge(out_edge)
    inner_exit.remove_in_connector(f"IN_{connector}")
    inner_exit.remove_out_connector(out_edge.src_conn)


def writes_and_reduces(state: SDFGState, inner_map: nodes.MapEntry) -> bool:
    """Whether ``inner_map`` writes one container both plainly and through a reduction: lanes fold their partials
    after every plain write, which no order of the map's iterations does."""
    edges = [e for e in state.out_edges(state.exit_node(inner_map)) if not e.data.is_empty()]
    reduced = {e.data.data for e in edges if e.data.wcr is not None}
    return any(e.data.wcr is None and e.data.data in reduced for e in edges)


def reduces_into_shared(state: SDFGState, inner_map: nodes.MapEntry, lanes: nodes.MapEntry) -> bool:
    """Whether ``inner_map`` reduces into memory the lanes of ``lanes`` share: a lane that ran all of it would add
    every term once per lane."""
    for edge in state.out_edges(state.exit_node(inner_map)):
        if edge.data.wcr is None:
            continue
        dst = state.memlet_path(edge)[-1].dst
        private = (
            isinstance(dst, nodes.AccessNode)
            and xfh.contained_in(state, dst, lanes)
            and dst.desc(state.sdfg).transient
            and dst.desc(state.sdfg).storage not in (dtypes.StorageType.GPU_Global, dtypes.StorageType.GPU_Shared)
        )
        if not private:
            return True
    return False


@properties.make_properties
class WarpTiling(xf.SingleStateTransformation):
    """
    Implements a GPU specialization tiling that takes a GPU kernel map (with
    nested maps, but without explicit block sizes) and divides its work across
    a warp. Specifically, it tiles its contents by a configurable warp size
    (default: 32), and optionally preferring recomputation (map replication)
    over local storage within the kernel. If write-conflicted reductions happen
    within the given map, the transformation adds warp reductions to the tiles.
    """

    warp_size = properties.Property(dtype=int, default=32, category="Scheduling", desc="Hardware warp size")
    block_collective = properties.Property(
        dtype=bool,
        default=False,
        category="Parameters",
        desc="Fold the lanes' partials with the gpucub block collective even at 32 lanes, not warp shuffles",
    )
    replicate_maps = properties.Property(
        dtype=bool,
        default=True,
        category="Parameters",
        desc="Replicate tiled maps that lead to multiple other tiled maps",
    )

    mapentry = xf.PatternNode(nodes.MapEntry)

    @classmethod
    def expressions(cls) -> list[gr.OrderedDiGraph[nodes.Node, None]]:  # type: ignore[override]  # base returns SubgraphViews
        return [sdutil.node_path_graph(cls.mapentry)]

    def can_be_applied(  # type: ignore[override]  # narrows the graph type
        self, graph: SDFGState, expr_index: int, sdfg: SDFG, permissive: bool
    ) -> bool:
        me = self.mapentry

        inner = xfh.get_internal_scopes(graph, me, immediate=True)
        if len(inner) == 0 or any(writes_and_reduces(state, entry) for state, entry in inner):
            return False

        # GPU map that has no predefined thread-block maps
        return me.map.schedule == dtypes.ScheduleType.GPU_Device and not xfh.gpu_map_has_explicit_threadblocks(
            graph, me
        )

    def apply(self, graph: SDFGState, sdfg: SDFG) -> nodes.MapEntry:  # type: ignore[override]  # narrows the graph type
        me = self.mapentry

        # Add new map within map
        mx = graph.exit_node(me)
        new_me, new_mx = graph.add_map(
            "warp_tile", dict(__tid=f"0:{self.warp_size}"), dtypes.ScheduleType.GPU_ThreadBlock
        )
        __tid = symbolic.pystr_to_symbolic("__tid")
        for e in graph.out_edges(me):
            xfh.reconnect_edge_through_map(graph, e, new_me, True)
        for e in graph.in_edges(mx):
            xfh.reconnect_edge_through_map(graph, e, new_mx, False)

        # Stride and offset all internal maps
        maps_to_stride = xfh.get_internal_scopes(graph, new_me, immediate=True)
        for nstate, nmap in maps_to_stride:
            assert isinstance(nmap, nodes.MapEntry)
            # A sequential map and one shorter than a warp run whole in every lane, unless that repeats a reduction
            whole = nmap.map.schedule == dtypes.ScheduleType.Sequential or (
                (nmap.map.range.size()[-1] < self.warp_size) == True
            )
            if whole and not reduces_into_shared(nstate, nmap, new_me):
                continue

            nsdfg = nstate.parent
            nsdfg_node = nsdfg.parent_nsdfg_node

            bind_lane_symbol(nsdfg, sdfg)
            # Lane ``__tid`` starts ``__tid`` steps in. Shifting the start, not the end, keeps an unsigned
            # bound from underflowing (``stop - start - __tid``).
            begin, end, step = nmap.map.range[-1]
            nmap.map.range[-1] = (begin + step * __tid, end, step * self.warp_size)
            subgraph = nstate.scope_subgraph(nmap)
            inner_map_exit = nstate.exit_node(nmap)
            # If requested, replicate maps with multiple dependent maps
            if self.replicate_maps:
                destinations = [nstate.memlet_path(edge)[-1].dst for edge in nstate.out_edges(inner_map_exit)]

                for dst in destinations:
                    # Transformation will not replicate map with more than one
                    # output
                    if len(destinations) != 1:
                        break
                    if not isinstance(dst, nodes.AccessNode):
                        continue  # Not leading to access node
                    if not xfh.contained_in(nstate, dst, new_me):
                        continue  # Memlet path goes out of map
                    if not nsdfg.arrays[dst.data].transient:
                        continue  # Cannot modify non-transients
                    for edge in sdutil.data_out_edges(nstate, dst)[1:]:
                        rep_subgraph = xfh.replicate_scope(nsdfg, nstate, subgraph)
                        rep_edge = nstate.out_edges(rep_subgraph.sink_nodes()[0])[0]
                        # Add copy of data
                        newdesc = copy.deepcopy(nsdfg.arrays[dst.data])
                        newname = nsdfg.add_datadesc(dst.data, newdesc, find_new_name=True)
                        newaccess = nstate.add_access(newname)
                        # Redirect edges
                        xfh.redirect_edge(nstate, rep_edge, new_dst=newaccess, new_data=newname)
                        xfh.redirect_edge(nstate, edge, new_src=newaccess, new_data=newname)

            # If has WCR, add warp-collaborative reduction on outputs
            for out_edge in nstate.out_edges(inner_map_exit):
                path = nstate.memlet_path(out_edge)
                dst = path[-1].dst
                # Skip ordering edges into a tasklet: no data to reduce
                if not isinstance(dst, nodes.AccessNode):
                    continue
                leaves = not xfh.contained_in(nstate, dst, new_me)
                # The lanes share the accumulator when it leaves the kernel or lives in global memory. The block folds
                # it where only this kernel iteration writes the element: the plain write below races with no block
                shared = leaves or dst.desc(nsdfg).storage == dtypes.StorageType.GPU_Global
                # The block fold below writes plainly: only for one element that this kernel iteration owns
                folded = not shared or (nstate is graph and owns_element(me, out_edge.data))
                if out_edge.data.wcr is not None and not (folded and out_edge.data.subset.num_elements() == 1):
                    accumulate_per_lane(nstate, nmap, out_edge)
                    continue
                if out_edge.data.wcr is not None:
                    ctype = nsdfg.arrays[out_edge.data.data].dtype.ctype
                    redtype = detect_reduction_type(out_edge.data.wcr)
                    if redtype == dtypes.ReductionType.Custom:
                        raise NotImplementedError

                    # One element: each lane folds its strided share into a private partial that
                    # starts at the op's IDENTITY (starting it at the accumulator's value would count
                    # that value once per lane), then every lane folds the lanes' total into its copy.
                    assert out_edge.data.subset is not None
                    acc_desc = nsdfg.arrays[out_edge.data.data]
                    identity = dtypes.reduction_identity(acc_desc.dtype, redtype)
                    if identity is None:
                        continue
                    name = nsdfg._find_new_name(out_edge.data.data)
                    nsdfg.add_scalar(name, acc_desc.dtype, transient=True)

                    seed_lane_partial(nstate, nmap, name, lane_identity_literal(acc_desc.dtype, identity))

                    newnode = nstate.add_access(name)
                    nstate.remove_edge(out_edge)
                    edge = nstate.add_edge(out_edge.src, out_edge.src_conn, newnode, None, copy.deepcopy(out_edge.data))
                    # The whole tree: several tasklets may fold into this element through one exit connector
                    tree = list(nstate.memlet_tree(edge))
                    for e in tree:
                        e.data.data = name
                        e.data.subset = subsets.Range([(0, 0, 1)])

                    partial = newnode
                    language = dtypes.Language.CPP
                    if self.warp_size == 32 and not self.block_collective:
                        partial = fold_over_warp(nstate, newnode, out_edge.data.wcr, self.warp_size)
                        code = f"__out = {applied_wcr(out_edge.data.wcr, '__acc', '__a')}"
                        language = dtypes.Language.Python
                    else:
                        functor = block_redop(redtype, ctype)
                        total = f"__lanes_{name}"
                        code = (
                            f"{ctype} __start = __acc;\n{ctype} {total};\n"
                            + block_allreduce_code(name, ctype, self.warp_size, "__a", functor, total)
                            + f"\n__out = {functor}(__start, {total});"
                        )
                    wrt = nstate.add_tasklet("lanereduce", {"__a": None, "__acc": None}, {"__out"}, code, language)
                    nstate.add_edge(partial, None, wrt, "__a", Memlet(name))
                    acc_memlet = copy.deepcopy(out_edge.data)
                    acc_memlet.wcr = None
                    # Every lane writes its fold once: a plain element write, a value connector even into a
                    # length-1 array (a dynamic one would infer a pointer). Connect the output before the
                    # accumulator path: the removed edge left a map exit without an incoming edge, and the
                    # path's memlet propagation resolves scopes.
                    out_edge.data.wcr = None
                    out_edge.data.dynamic = False
                    for outer in path[1:]:
                        outer.data.wcr = None
                    nstate.add_edge(wrt, "__out", out_edge.dst, out_edge.dst_conn, out_edge.data)
                    # A nested SDFG feeding the tree still describes the accumulator's container, now the
                    # partial. Restated once the scopes are whole again: the restatement resolves them
                    for e in tree:
                        if isinstance(e.src, nodes.NestedSDFG):
                            dealias.reduce_connector(e.src.sdfg, e.src_conn, nsdfg.arrays[name])
                    # The value the kernel's earlier code (a zero fill) left, else the one from before the kernel
                    held = None if leaves else accumulator_source(nstate, nmap, out_edge.data.data)
                    if held is None and nstate is graph:
                        # Read through both scopes, from the node the kernel follows where one does: a new read node
                        # would not wait for a fill of the element earlier in this state
                        before = accumulator_source(graph, me, out_edge.data.data)
                        nstate.add_memlet_path(
                            before if before is not None else nstate.add_read(out_edge.data.data),
                            me,
                            new_me,
                            wrt,
                            dst_conn="__acc",
                            memlet=acc_memlet,
                        )
                    else:
                        source = held if held is not None else nstate.add_read(out_edge.data.data)
                        nstate.add_edge(source, None, wrt, "__acc", acc_memlet)
            # End of WCR to warp reduction

        # Make nested SDFG out of new scope
        xfh.nest_state_subgraph(sdfg, graph, graph.scope_subgraph(new_me, False, False))

        return new_me
