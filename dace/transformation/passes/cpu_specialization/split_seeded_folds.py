# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Split the seed from a fold that would walk its reduced axes across the array layout.

The canonical form fuses a zero fill with the reduction it seeds, reduced axes innermost::

    map i: { y[i] = 0; map j: y[i] += A[i, j] }

With ``A`` stored by columns, ``j`` strides a whole column per step: one cache line per element, no SIMD (65536 x 512
doubles on 64 cores: 171 ms against 4.3 ms). Split and collapsed, the fold is one map over ``(i, j)``, and
:class:`~dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes.DecideCpuParallelAxes` walks the
contiguous axis innermost, in stripes each thread owns (which take the fill back, each filling its own part) or in a
copy per thread::

    map i: y[i] = 0
    map i, j: y[i] += A[i, j]

A nest inside a map runs in one thread, so that pass leaves its axes as they are: here they are ordered at once,
``map j, i``, the contiguous axis innermost.

The split itself is the GPU's (:func:`~dace.transformation.passes.gpu_specialization.fission_imperfect_kernels.
split_imperfect_map`); which folds it helps is decided here. The nest stays whole where a reduced axis is as contiguous,
since a register then holds the sum, and where the body reads through an index table: no order makes that read
contiguous, so the split only walks the output twice.
"""

from typing import Any

from dace import SDFG, Memlet, dtypes, properties
from dace.sdfg import nodes, propagation
from dace.sdfg.state import SDFGState, SymbolResolver
from dace.symbolic import is_small_extent
from dace.transformation import helpers, transformation
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow import MapCollapse, MapDimShuffle
from dace.transformation.passes.analysis.scatter_reductions import data_dependent_index
from dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes import contiguous_indexing_axes
from dace.transformation.passes.gpu_specialization.fission_imperfect_kernels import split_imperfect_map


def seeded_fold(state: SDFGState, entry: nodes.MapEntry) -> nodes.MapEntry | None:
    """The one map in the body of the undecided top-level map ``entry``, when it only folds into elements every axis
    of ``entry`` indexes and none of its own does, beside tasklets that take nothing from it; else ``None``."""
    # shortcut: one fold per nest; take several when a kernel fuses two folds of one seed map
    if entry.map.schedule != dtypes.ScheduleType.Default:
        return None
    exit_node = state.exit_node(entry)
    body = [n for n in state.scope_children()[entry] if n is not exit_node]
    folds = [n for n in body if isinstance(n, nodes.MapEntry)]
    if len(folds) != 1 or len(body) == 1:
        return None
    (fold,) = folds
    if fold.map.schedule != dtypes.ScheduleType.Default:
        return None
    for node in body:
        if node is fold:
            continue
        if not isinstance(node, nodes.Tasklet) or any(e.src is not entry for e in state.in_edges(node)):
            return None
        if any(e.dst is not exit_node and not e.data.is_empty() for e in state.out_edges(node)):
            return None
    if any(e.dst_conn is not None and not e.dst_conn.startswith("IN_") for e in state.in_edges(fold)):
        return None
    outer = set(entry.map.params)
    if {str(s) for s in fold.map.range.free_symbols} & outer:
        return None
    axes = outer | set(fold.map.params)
    writes = [e for e in state.in_edges(state.exit_node(fold)) if not e.data.is_empty()]
    # A fold out of an access node names that node in its memlet, the output on the other side
    subsets = [e.data.get_dst_subset(e, state) for e in writes]
    if not writes or any(e.data.wcr is None for e in writes):
        return None
    if any(subset is None or {str(s) for s in subset.free_symbols} & axes != outer for subset in subsets):
        return None
    return fold


def reads_through_index(state: SDFGState, fold: nodes.MapEntry) -> bool:
    """Whether the body of ``fold`` reads an array at an index that is itself data (``A[idx[i, n]]``)."""
    for node in state.scope_children()[fold]:
        if not isinstance(node, nodes.NestedSDFG):
            continue
        for inner in node.sdfg.states():
            for access in inner.data_nodes():
                if access.data not in node.in_connectors:
                    continue
                # The memlet may name the other side of the copy
                subsets = [e.data.get_src_subset(e, inner) for e in inner.out_edges(access) if not e.data.is_empty()]
                if any(s is not None and data_dependent_index(node.sdfg, s, set(node.in_connectors)) for s in subsets):
                    return True
    return False


def separate_the_fill(state: SDFGState, fold: nodes.MapEntry) -> None:
    """Give the map that fills what ``fold`` adds into an access node of its own, ordered before ``fold``: code
    generation makes the adds atomic where a second map writes the node they end in."""
    [seed_exit] = [e.src for e in state.in_edges(fold) if e.data.is_empty() and isinstance(e.src, nodes.MapExit)]
    for edge in list(state.out_edges(seed_exit)):
        if isinstance(edge.dst, nodes.AccessNode) and state.in_degree(edge.dst) > 1:
            filled = state.add_access(edge.dst.data)
            state.add_edge(seed_exit, edge.src_conn, filled, None, edge.data)
            state.add_nedge(filled, fold, Memlet())
            state.remove_edge(edge)


@properties.make_properties
@transformation.explicit_cf_compatible
class SplitSeededFolds(ppl.Pass):
    """Split each map around a seed and a fold whose contiguous axis is the map's own (module docstring)."""

    CATEGORY: str = "CPU Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Scopes | ppl.Modifies.Nodes | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: The number of maps split, or ``None`` if none."""
        split = 0
        for nested in sdfg.all_sdfgs_recursive():
            before = split
            for state in nested.states():
                for entry in [n for n in state.scope_children()[None] if isinstance(n, nodes.MapEntry)]:
                    split += self.split(state, entry)
            if split != before:
                propagation.propagate_memlets_sdfg(nested)
        return split or None

    def split(self, state: SDFGState, entry: nodes.MapEntry) -> bool:
        """Split the nest of ``entry`` if its fold runs faster along one of ``entry``'s axes."""
        sdfg = state.sdfg
        enclosed = helpers.get_parent_map(state, entry) is not None
        fold = seeded_fold(state, entry)
        # A nest in a nested SDFG that no map holds may still be shared out, which needs the root's thread count
        if fold is None or (sdfg.parent_sdfg is not None and not enclosed) or reads_through_index(state, fold):
            return False
        outer = entry.map.params
        block = contiguous_indexing_axes(state, fold, [*outer, *fold.map.params], set(outer))
        # A small axis neither fills a team with stripes nor a vector loop
        if not block or is_small_extent(
            entry.map.range.size()[outer.index(block[-1])], SymbolResolver().facts_at(state, entry)
        ):
            return False
        if not split_imperfect_map(state, entry):
            return False
        flat, _ = MapCollapse.apply_to(
            sdfg, outer_map_entry=state.entry_node(fold), inner_map_entry=fold, annotate=False
        )
        if enclosed:
            order = [p for p in flat.map.params if p not in block] + block
            if order != flat.map.params:
                MapDimShuffle.apply_to(sdfg, map_entry=flat, options={"parameters": order}, save=False)
            separate_the_fill(state, flat)
        return True
