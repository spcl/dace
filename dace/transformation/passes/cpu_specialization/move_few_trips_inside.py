# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Move a map of few iterations inside the long fold it only repeats.

A map of few iterations may do nothing but add up what one long map in its body folds into elements of its own, as QE's
sum over the atoms around the G vectors::

    map a: { s = f(a); map g: rho[nl[g]] += s * q[g] }

It becomes a map that fills ``s[a]`` and one map over ``(a, g)``.
:class:`~dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes.DecideCpuParallelAxes` then shares ``g``
out once and walks ``a`` inside, so what the iterations read at one ``g`` is still in the cache for the next ``a``. Kept
outside, each of them forked a team and read all of ``q`` from memory again (qe_addusxx_g, preset L, 8 threads: 58
against 23 ms). Runs before the level maps become loops
(:func:`~dace.transformation.passes.cpu_specialization.demote_level_maps.demote_strided_level_maps`), which would take
the short map for a level loop around planes.
"""

from typing import Any

from dace import SDFG, dtypes, properties
from dace.sdfg import nodes, propagation
from dace.sdfg.graph import SubgraphView
from dace.sdfg.state import SDFGState, SymbolResolver
from dace.symbolic import is_small_extent
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.dataflow import MapCollapse, MapFission
from dace.transformation.helpers import nest_state_subgraph
from dace.transformation.passes.analysis.owner_axes import injective_scatters, rows_owned
from dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes import at_most_one_trip, few_trips, wider


def few_trip_fold(state: SDFGState, entry: nodes.MapEntry, resolver: SymbolResolver) -> nodes.MapEntry | None:
    """The one long map in the body of the undecided top-level map ``entry`` of few iterations, when every output of
    ``entry`` is a fold of that map into elements its iterations own and no parameter of ``entry`` indexes, and the rest
    of the body only computes small values for it; else ``None``."""
    # Only the maps of the program itself, as for the team a map of few iterations hands on
    if entry.map.schedule != dtypes.ScheduleType.Default or state.sdfg.parent_nsdfg_node is not None:
        return None
    trips = entry.map.range.num_elements()
    facts_of = lambda: resolver.facts_at(state)
    if at_most_one_trip(trips, facts_of) or not few_trips(trips, facts_of):
        return None
    exit_node = state.exit_node(entry)
    body = [n for n in state.scope_children()[entry] if n is not exit_node]
    folds = [n for n in body if isinstance(n, nodes.MapEntry) and wider(n.map.range.num_elements(), trips, facts_of)]
    if len(folds) != 1 or folds[0].map.schedule != dtypes.ScheduleType.Default:
        return None
    (fold,) = folds
    params = set(entry.map.params)
    if {str(s) for s in fold.map.range.free_symbols} & params:
        return None
    if any(e.dst_conn is not None and not e.dst_conn.startswith("IN_") for e in state.in_edges(fold)):
        return None
    scattered = {name for unused, conn, name in injective_scatters(state, fold, set(fold.map.params))}
    for edge in state.in_edges(exit_node):
        if edge.data.is_empty():
            continue
        written = edge.data.get_dst_subset(edge, state)
        if edge.src is not state.exit_node(fold) or edge.data.wcr is None or written is None:
            return None
        if {str(s) for s in written.free_symbols} & params:
            return None
        if edge.data.data not in scattered and not rows_owned(state, fold, edge.data.data):
            return None
    # What the split hands from map to map gets an axis for the few iterations
    held = [state.sdfg.arrays[n.data] for n in body if isinstance(n, nodes.AccessNode)]
    if any(not desc.transient or not is_small_extent(desc.total_size, facts_of()) for desc in held):
        return None
    return fold


def split_off_values(state: SDFGState, entry: nodes.MapEntry, fold: nodes.MapEntry) -> bool:
    """Split the map ``entry`` around ``fold`` into one map that computes the values ``fold`` takes from the body and
    one around ``fold`` alone. Whether ``entry`` is now such a map, which it is from the start without values."""
    exits = (state.exit_node(entry), state.exit_node(fold))
    body = [n for n in state.scope_children()[entry] if n is not fold and n not in exits]
    if not body:
        return True
    handed = [n for n in body if isinstance(n, nodes.AccessNode) and any(e.dst is fold for e in state.out_edges(n))]
    inside = [n for part in body if part not in handed for n in scope_nodes(state, part)]
    if any(e.dst is fold for n in inside for e in state.out_edges(n)):
        return False
    nest_state_subgraph(state.sdfg, state, SubgraphView(state, inside), name=f"{entry.map.label}_values")
    if not MapFission.can_be_applied_to(state.sdfg, map_entry=entry):
        return False
    MapFission.apply_to(state.sdfg, verify=False, annotate=False, map_entry=entry)
    return True


def scope_nodes(state: SDFGState, node: nodes.Node) -> list[nodes.Node]:
    """``node``, with all of its scope if it is a map entry."""
    if isinstance(node, nodes.EntryNode):
        return list(state.scope_subgraph(node).nodes())
    return [] if isinstance(node, nodes.ExitNode) else [node]


@properties.make_properties
@transformation.explicit_cf_compatible
class MoveFewTripsInside(ppl.Pass):
    """Collapse each map of few iterations with the one long fold it repeats (module docstring)."""

    CATEGORY: str = "CPU Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Scopes | ppl.Modifies.Nodes | ppl.Modifies.Memlets | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: The number of maps moved, or ``None`` if none."""
        moved = 0
        for state in sdfg.states():
            for entry in [n for n in state.scope_children()[None] if isinstance(n, nodes.MapEntry)]:
                fold = few_trip_fold(state, entry, SymbolResolver())
                if fold is None or not split_off_values(state, entry, fold):
                    continue
                MapCollapse.apply_to(sdfg, outer_map_entry=state.entry_node(fold), inner_map_entry=fold, annotate=False)
                moved += 1
        if moved:
            propagation.propagate_memlets_sdfg(sdfg)
        return moved or None
