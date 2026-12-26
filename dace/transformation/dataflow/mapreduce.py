# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Contains classes and functions that implement the map-reduce-fusion
transformation."""

from typing import Any

from dace import data as dt
from dace import dtypes, subsets, symbolic
from dace.memlet import Memlet
from dace.properties import Property, make_properties
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.state import SymbolResolver
from dace.transformation import transformation as pm
from dace.transformation.dataflow import map_fusion_helper as mfhelper
from dace.transformation.dataflow.map_collapse import MapCollapse
from dace.transformation.dataflow.map_fusion_vertical import MapFusionVertical


def _subsets_equal(s1: subsets.Subset, s2: subsets.Subset) -> bool:
    """Compare subsets for equality, tolerating symbols that differ only in SymPy assumptions."""
    if s1 == s2:
        return True
    if not (isinstance(s1, subsets.Range) and isinstance(s2, subsets.Range)):
        return False
    return len(s1.ranges) == len(s2.ranges) and all(
        not symbolic.inequal_symbols(a, b) for r1, r2 in zip(s1.ranges, s2.ranges) for a, b in zip(r1, r2)
    )


def output_axes(read: subsets.Subset, reduced: list[int], output: subsets.Subset) -> list[int | None] | None:
    """The kept axis of ``read`` each dimension of ``output`` holds, in order, with ``None`` for a one-element
    dimension the reduction does not index (``out[:, i, j, :]``, or a reduced axis kept as length one).
    ``None`` when the kept axes do not fit the output."""
    read_sizes, output_sizes = read.size(), output.size()
    kept = [axis for axis in range(len(read_sizes)) if axis not in reduced]
    extra = len(output_sizes) - len(kept)
    if extra < 0:
        return None
    result: list[int | None] = []
    for size in output_sizes:
        single = symbolic.simplify(size) == 1
        if extra and single and not (kept and symbolic.simplify(read_sizes[kept[0]]) == 1):
            result.append(None)
            extra -= 1
        elif kept:
            result.append(kept.pop(0))
        else:
            return None
    return result if not kept else None


@make_properties
class MapReduceFusion(pm.SingleStateTransformation):
    """Implements the map-reduce-fusion transformation.
    Fuses a map with an immediately following reduction, where the array
    between the map and the reduction is not used anywhere else.
    """

    no_init = Property(
        dtype=bool,
        default=False,
        category="Parameters",
        desc="If enabled, does not create initialization states for reduce nodes with identity",
    )

    tasklet = pm.PatternNode(nodes.Tasklet)
    tmap_exit = pm.PatternNode(nodes.MapExit)
    in_array = pm.PatternNode(nodes.AccessNode)

    import dace.libraries.standard as stdlib  # Avoid import loop

    reduce = pm.PatternNode(stdlib.Reduce)

    out_array = pm.PatternNode(nodes.AccessNode)
    # ``InlineSDFG`` drops the access node between a Reduce and an enclosing scope's exit.
    out_exit = pm.PatternNode(nodes.MapExit)

    @classmethod
    def expressions(cls):
        return [
            sdutil.node_path_graph(cls.tasklet, cls.tmap_exit, cls.in_array, cls.reduce, cls.out_array),
            sdutil.node_path_graph(cls.tasklet, cls.tmap_exit, cls.in_array, cls.reduce, cls.out_exit),
        ]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        tmap_exit = self.tmap_exit
        in_array = self.in_array
        reduce_node = self.reduce
        out_data = reduce_node.output_edge(graph).data.data

        # `shared_transients()` below only ever reports transients, so a non-transient `in_array`
        # passes every remaining check and silently loses the producer this fusion deletes.
        if not sdfg.arrays[in_array.data].transient:
            return False

        # The init state below cannot write a View: the edge binding it to the viewed data lives in
        # this state, and its subset may name symbols that only this state's scopes define.
        if reduce_node.identity is not None and not self.no_init and isinstance(sdfg.arrays[out_data], dt.View):
            return False

        # Empty edges only order the map and reduction; apply moves them to the fused map.
        if any(src != tmap_exit for src, _, _, _, memlet in graph.in_edges(in_array) if not memlet.is_empty()):
            return False
        if any(dest != reduce_node for _, _, dest, _, memlet in graph.out_edges(in_array) if not memlet.is_empty()):
            return False

        # Fused, the map accumulates into the output (seeded with the identity ahead of it), so nothing ahead of the
        # reduction may read the output: not the map itself, nor a node the reduction does not precede.
        reads, _ = mfhelper.scope_accesses(graph, graph.entry_node(tmap_exit), tmap_exit)
        if any(name is None or name == out_data for name, _ in reads):
            return False
        for node in graph.data_nodes():
            if (
                node.data == out_data
                and any(not e.data.is_empty() for e in graph.out_edges(node))
                and not mfhelper.is_node_reachable_from(graph, reduce_node, node)
            ):
                return False

        # ``apply`` rewrites whichever in-edge of the exit carries the intermediate, and does not care
        # which node produced it -- so this check has to look at the same edge set. Reading only the
        # matched tasklet's edges instead raises a bare StopIteration whenever the map body holds a
        # second tasklet that writes somewhere else and the matcher binds THAT one, which npbench
        # nbody does six times per build.
        tmem = next((e.data for e in graph.in_edges(tmap_exit) if e.data.data == in_array.data), None)
        if tmem is None:
            return False

        # Make sure that the transient is not accessed anywhere else
        # in this state or other states
        if not permissive and (
            len([n for n in graph.nodes() if isinstance(n, nodes.AccessNode) and n.data == in_array.data]) > 1
            or in_array.data in sdfg.shared_transients()
        ):
            return False

        # If memlet already has WCR and it is different from reduce node,
        # do not match
        if tmem.wcr is not None and tmem.wcr != reduce_node.wcr:
            return False

        # Verify that reduction ranges match tasklet map (allowing symbols with differing assumptions).
        tout_memlet = next(e.data for e in graph.in_edges(in_array) if not e.data.is_empty())
        rin_memlet = next(e.data for e in graph.out_edges(in_array) if not e.data.is_empty())
        if not _subsets_equal(tout_memlet.subset, rin_memlet.subset):
            return False

        # Every kept axis needs its place in the output.
        axes = reduce_node.axes or list(range(len(rin_memlet.subset)))
        return output_axes(rin_memlet.subset, axes, reduce_node.output_edge(graph).data.subset) is not None

    def match_to_str(self, graph):
        return " -> ".join(str(node) for node in [self.tasklet, self.tmap_exit, self.reduce])

    def apply(self, graph: SDFGState, sdfg: SDFG):
        tmap_exit = self.tmap_exit
        in_array = self.in_array
        reduce_node = self.reduce

        # Set nodes to remove according to the expression index
        nodes_to_remove = [in_array]
        nodes_to_remove.append(reduce_node)

        memlet_edge = None
        for edge in graph.in_edges(tmap_exit):
            if edge.data.data == in_array.data:
                memlet_edge = edge
                break
        if memlet_edge is None:
            raise RuntimeError("Reduction memlet cannot be None")

        # Find which indices should be removed from new memlet
        input_edge = reduce_node.input_edge(graph)
        axes = reduce_node.axes or list(range(len(input_edge.data.subset)))
        array_edge = reduce_node.output_edge(graph)

        # The fused map takes the removed nodes' ordering: a Reduce without identity folds into what an earlier
        # write (its zero fill) left, ordered by an empty edge only
        tmap_entry = graph.entry_node(tmap_exit)
        before = [
            e.src
            for n in nodes_to_remove
            for e in graph.in_edges(n)
            if e.data.is_empty() and e.src not in nodes_to_remove
        ]
        after = [
            e.dst
            for n in nodes_to_remove
            for e in graph.out_edges(n)
            if e.data.is_empty() and e.dst not in nodes_to_remove
        ]

        # Delete relevant edges and nodes
        graph.remove_nodes_from(nodes_to_remove)
        for src in dict.fromkeys(before):
            graph.add_nedge(src, tmap_entry, Memlet())
        for dst in dict.fromkeys(after):
            graph.add_nedge(tmap_exit, dst, Memlet())

        # Delete relevant data descriptors
        for node in set(nodes_to_remove):
            if isinstance(node, nodes.AccessNode):
                # try to delete it
                try:
                    sdfg.remove_data(node.data)
                # will raise ValueError if the datadesc is used somewhere else
                except ValueError:
                    pass

        # The fused write: the kept axes of the intermediate at their place in the output
        written = memlet_edge.data.subset.ndrange()
        read, output = input_edge.data.subset.ndrange(), array_edge.data.subset.ndrange()
        filtered_subset = []
        for axis, dim in zip(output_axes(input_edge.data.subset, axes, array_edge.data.subset), output, strict=True):
            if axis is None:
                filtered_subset.append(dim)
                continue
            # The kept axis indexes the intermediate; the output may write it at an offset (``out[4*b:4*b+4]``).
            offset = dim[0] - read[axis][0]
            begin, end, step = written[axis]
            filtered_subset.append((begin + offset, end + offset, step))

        # Modify edge from tasklet to map exit
        memlet_edge.data.data = array_edge.data.data
        memlet_edge.data.wcr = reduce_node.wcr
        memlet_edge.data.subset = type(memlet_edge.data.subset)(filtered_subset)

        # Add edge from map exit to output array
        fused = graph.add_edge(
            memlet_edge.dst,
            "OUT_" + memlet_edge.dst_conn[3:],
            array_edge.dst,
            array_edge.dst_conn,
            Memlet.simple(
                array_edge.data.data,
                array_edge.data.subset,
                num_accesses=array_edge.data.num_accesses,
                wcr_str=reduce_node.wcr,
            ),
        )

        if self.no_init or reduce_node.identity is None:
            return
        init_args = (
            "freduce_init",
            [("o%d" % i, f"{r[0]}:{r[1] + 1}:{r[2]}") for i, r in enumerate(array_edge.data.subset)],
            {},
            f"__out = {reduce_node.identity}",
            {
                "__out": Memlet.simple(
                    array_edge.data.data, ",".join("o%d" % i for i in range(len(array_edge.data.subset)))
                )
            },
        )
        # The identity of a device output outside device code is written by a kernel of its own, not by the host
        # (qe_vexx_k's min_expr, a GPU scalar its GPU reduction fills inside a host loop). The offload fuses maps it has
        # scheduled before it places the arrays: there a fused map that is a kernel tells (HB convt3d_bn_sub's mean).
        on_device = (
            sdfg.arrays[array_edge.data.data].storage is dtypes.StorageType.GPU_Global
            or tmap_entry.map.schedule in dtypes.GPU_SCHEDULES
        )
        if on_device and not is_devicelevel_gpu(sdfg, graph, tmap_entry):
            schedule = dtypes.ScheduleType.GPU_Device
        else:
            schedule = dtypes.ScheduleType.Default
        scope = graph.entry_node(tmap_entry)
        # A top-level outer map whose every iteration reduces into a tile of its own writes the identity over all the
        # tiles once, ahead of it: its body is then the fused map alone, which collapses into it (gem's point blocks).
        tiles = tile_union(array_edge.data.subset, scope.map) if scope and not graph.entry_node(scope) else None
        if (
            tiles is not None
            and not before
            and not any(
                name is None or name == array_edge.data.data
                for name, _ in mfhelper.scope_accesses(graph, scope, graph.exit_node(scope))[0]
            )
            and not written_elsewhere(graph, scope, array_edge.data.data, graph.memlet_path(fused), tiles)
        ):
            init_args = (init_args[0], [(f"o{i}", f"{b}:{e + 1}") for i, (b, e) in enumerate(tiles)], *init_args[2:])
            scope = None
        if scope is None and not before:
            graph.parent_graph.add_state_before(graph).add_mapped_tasklet(
                *init_args, schedule=schedule, external_edges=True
            )
            return
        # An enclosing map or a predecessor of the removed reduction keeps the identity in this scope, ordered before
        # the fused map. In particular, an earlier output write must not move behind a hoisted identity.
        init_out = graph.add_access(array_edge.data.data)
        _, init_entry, _ = graph.add_mapped_tasklet(
            *init_args, schedule=schedule, external_edges=True, output_nodes={array_edge.data.data: init_out}
        )
        for src in dict.fromkeys(before):
            for edge in list(graph.edges_between(src, tmap_entry)):
                if edge.data.is_empty():
                    graph.remove_edge(edge)
                    graph.add_nedge(src, init_entry, Memlet())
        if scope is not None:
            graph.add_nedge(scope, init_entry, Memlet())
        graph.add_nedge(init_out, tmap_entry, Memlet())


def written_elsewhere(graph: SDFGState, scope: nodes.MapEntry, name: str, path: list, tiles: list) -> bool:
    """Whether ``graph`` writes ``name`` other than along ``path``, the fused reduction's write out of ``scope``, or
    ``scope`` writes through a View that does not resolve. A per-iteration identity write would overwrite such a write
    where one hoisted ahead of ``scope`` does not. A write outside ``scope`` provably disjoint from ``tiles``, the
    elements the identity covers, is not such a write (gem's leftover points after its blocks)."""
    scope_exit = graph.exit_node(scope)
    if any(written is None for written, _ in mfhelper.scope_accesses(graph, scope, scope_exit)[1]):
        return True
    covered, facts = subsets.Range([(begin, end, 1) for begin, end in tiles]), SymbolResolver().facts_at(graph, scope)
    edges = [
        e
        for node in graph.data_nodes()
        if node.data == name
        for e in graph.in_edges(node)
        if graph.entry_node(node) is not None
        or subsets.intersects(covered, e.data.get_dst_subset(e, graph), facts) is not symbolic.Truth.FALSE
    ]
    edges += [e for e in graph.in_edges(scope_exit) if e.data.data == name]
    return any(not e.data.is_empty() and e not in path for e in edges)


def tile_union(subset, outer: nodes.Map) -> list[tuple[Any, Any]] | None:
    """The ``(begin, end)`` ranges ``subset`` covers over all iterations of ``outer``, when they partition it: every
    dimension is either the same in every iteration or a tile ``c*p + a : c*p + a + c`` of one parameter ``p``, both
    unit-step, and every parameter tiles one dimension. ``None`` otherwise (iterations overlap, or leave gaps)."""
    if not isinstance(subset, subsets.Range):
        return None
    ranges = dict(zip(outer.params, outer.range, strict=True))
    tiles, used = [], set()
    for first, last, step in subset:
        begin, end = symbolic.pystr_to_symbolic(first), symbolic.pystr_to_symbolic(last)
        tiled = [s for s in begin.free_symbols | end.free_symbols if str(s) in ranges]
        if not tiled:
            tiles.append((begin, end))
            continue
        p = tiled[0]
        lo, hi, outer_step = ranges[str(p)]
        extent, coef = symbolic.simplify(end - begin + 1), begin.diff(p)
        if len(tiled) > 1 or str(p) in used or step != 1 or outer_step != 1 or symbolic.simplify(coef - extent) != 0:
            return None
        if any(str(s) in ranges for s in extent.free_symbols | coef.free_symbols):
            return None
        used.add(str(p))
        tiles.append((begin.subs(p, lo), end.subs(p, hi)))
    return tiles if len(used) == len(ranges) else None


class MapWCRFusion(pm.SingleStateTransformation):
    """Implements the map expanded-reduce fusion transformation.
    Fuses a map with an immediately following reduction, where the array
    between the map and the reduction is not used anywhere else, and the
    reduction is divided to two maps with a WCR, denoting partial reduction.
    """

    tasklet = pm.PatternNode(nodes.Tasklet)
    tmap_exit = pm.PatternNode(nodes.MapExit)
    in_array = pm.PatternNode(nodes.AccessNode)
    rmap_in_entry = pm.PatternNode(nodes.MapEntry)
    rmap_in_tasklet = pm.PatternNode(nodes.Tasklet)
    rmap_in_cr = pm.PatternNode(nodes.MapExit)
    rmap_out_entry = pm.PatternNode(nodes.MapEntry)
    rmap_out_exit = pm.PatternNode(nodes.MapExit)
    out_array = pm.PatternNode(nodes.AccessNode)

    @classmethod
    def expressions(cls):
        return [
            # Map, then partial reduction of axes
            sdutil.node_path_graph(
                cls.tasklet,
                cls.tmap_exit,
                cls.in_array,
                cls.rmap_out_entry,
                cls.rmap_in_entry,
                cls.rmap_in_tasklet,
                cls.rmap_in_cr,
                cls.rmap_out_exit,
                cls.out_array,
            )
        ]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        tmap_exit = self.tmap_exit
        in_array = self.in_array
        rmap_entry = self.rmap_out_entry

        # ``apply`` fuses the collapsed reduction nest with the map unchecked: their iteration spaces must agree.
        collapsed = list(rmap_entry.map.range) + list(self.rmap_in_entry.map.range)
        if sorted(map(str, collapsed)) != sorted(map(str, tmap_exit.map.range)):
            return False

        # Make sure that the array is only accessed by the map and the reduce
        if any(src != tmap_exit for src, _, _, _, memlet in graph.in_edges(in_array)):
            return False
        if any(dest != rmap_entry for _, _, dest, _, memlet in graph.out_edges(in_array)):
            return False

        # Make sure that there is a reduction in the second map
        rmap_cr = self.rmap_in_cr
        reduce_edge = graph.in_edges(rmap_cr)[0]
        if reduce_edge.data.wcr is None:
            return False

        # Make sure that the transient is not accessed anywhere else
        # in this state or other states
        if not permissive and (
            len([n for n in graph.nodes() if isinstance(n, nodes.AccessNode) and n.data == in_array.data]) > 1
            or in_array.data in sdfg.shared_transients()
        ):
            return False

        # Verify that reduction ranges match tasklet map (allowing symbols with differing assumptions).
        tout_memlet = graph.in_edges(in_array)[0].data
        rin_memlet = graph.out_edges(in_array)[0].data
        if not _subsets_equal(tout_memlet.subset, rin_memlet.subset):
            return False

        return True

    def match_to_str(self, graph):
        return " -> ".join(str(node) for node in [self.tasklet, self.tmap_exit, self.rmap_in_cr])

    def apply(self, graph: SDFGState, sdfg: SDFG):
        # To apply, collapse the second map and then fuse the two resulting maps
        map_collapse = MapCollapse()
        map_collapse.setup_match(
            sdfg,
            self.cfg_id,
            self.state_id,
            {
                MapCollapse.outer_map_entry: graph.node_id(self.rmap_out_entry),
                MapCollapse.inner_map_entry: graph.node_id(self.rmap_in_entry),
            },
            0,
        )
        map_entry, _ = map_collapse.apply(graph, sdfg)

        map_fusion = MapFusionVertical()
        map_fusion.setup_match(
            sdfg,
            self.cfg_id,
            self.state_id,
            {
                MapFusionVertical.first_map_exit: graph.node_id(self.tmap_exit),
                MapFusionVertical.array: graph.node_id(self.in_array),
                MapFusionVertical.second_map_entry: graph.node_id(map_entry),
            },
            0,
        )
        map_fusion.apply(graph, sdfg)
