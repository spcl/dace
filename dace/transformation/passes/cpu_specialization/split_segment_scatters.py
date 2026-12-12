# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Split a scatter map into the segments that own its rows.

cp2k_trs4's block product scatters ``sink[x0[k]] += prod[k]`` over ``k`` in ``[0, 9n)``. Its index array is built in
the same program, ``x0[k] = where(ok, 3 * row_of[k // 3] + first_hit[k // 3, k % 3], 3n)`` with ``row_of =
repeat(arange(n), 3)`` and ``first_hit`` in ``[0, 2]``: the nine products ``k`` of block row ``b = k // 9`` update rows
``3b .. 3b + 2`` alone (the dump row ``3n`` is guarded off by
:class:`~dace.transformation.passes.canonicalize.dead_stores.EliminateDeadStores`).
:func:`~dace.transformation.passes.analysis.element_ranges.segment_rows` reads that off the stores; this pass
rewrites the map over ``k`` into one over ``(b, o)`` with ``k = 9 b + o``, so
:func:`~dace.transformation.passes.analysis.owner_axes.injective_scatter_params` finds ``b`` owning its rows and
:class:`~dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes.DecideCpuParallelAxes` shares out ``b``
with ``o`` in order inside: no atomic, no private copy.

A map whose extent is no multiple of the segment size, or whose scatter rows are not confined to segments, is left
as it was.
"""

from typing import Any

import sympy

from dace import SDFG, properties, subsets, symbolic
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis.element_ranges import scatter_rows, segment_rows


def segment_split(state: SDFGState, entry: nodes.MapEntry) -> tuple[int, int, Any] | None:
    """``(parameter position, segment size, segment count)`` when the write-conflict-resolved scatters of ``entry``
    all update rows confined to segments of one parameter that runs from 0 in unit steps, over a multiple of the
    segment size; ``None`` otherwise."""
    scatters = [e for e in state.in_edges(state.exit_node(entry)) if e.data.wcr is not None and e.data.dynamic]
    if not scatters:
        return None
    rows = []
    for edge in scatters:
        found = scatter_rows(state, edge)
        if found is None:
            return None
        rows += found
    names = {str(s) for interval in rows for bound in interval for s in bound.free_symbols} & set(entry.map.params)
    if len(names) != 1:
        return None
    (name,) = names
    position = entry.map.params.index(name)
    begin, end, step = entry.map.range[position]
    if symbolic.simplify(begin) != 0 or step != 1:
        return None
    found = segment_rows(rows, sympy.Symbol(name, integer=True))
    if found is None:
        return None
    size = found[0]
    count = symbolic.simplify((end + 1) / size)
    if sympy.fraction(sympy.together(count))[1] != 1:
        return None
    return position, size, count


def split(state: SDFGState, entry: nodes.MapEntry, position: int, size: int, count: Any) -> None:
    """Rewrite parameter ``k`` of ``entry`` at ``position`` into ``(k_segment, k_offset)``, ``k = size * k_segment +
    k_offset``."""
    param = entry.map.params[position]
    segment, offset = f"{param}_segment", f"{param}_offset"
    value = f"({size} * {segment} + {offset})"
    scope = state.scope_subgraph(entry, include_entry=False, include_exit=False)
    scope.replace_dict({param: value})
    for edge in state.out_edges(entry) + state.in_edges(state.exit_node(entry)):
        edge.data.replace({param: value})
    params, ranges = list(entry.map.params), list(entry.map.range.ranges)
    params[position : position + 1] = [segment, offset]
    ranges[position : position + 1] = [(0, count - 1, 1), (0, size - 1, 1)]
    entry.map.params = params
    entry.map.range = subsets.Range(ranges)


@properties.make_properties
class SplitSegmentScatters(ppl.Pass):
    """Split each scatter map whose rows segments of its iteration space own (module docstring)."""

    CATEGORY: str = "CPU Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Scopes | ppl.Modifies.Memlets | ppl.Modifies.Symbols

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self):
        return set()

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Split the segment-owned scatter maps of ``sdfg`` and its nested SDFGs.

        :returns: how many maps were split, or ``None`` if none were.
        """
        count = 0
        for sd in sdfg.all_sdfgs_recursive():
            for state in sd.states():
                for entry in [n for n in state.nodes() if isinstance(n, nodes.MapEntry)]:
                    found = segment_split(state, entry)
                    if found is not None:
                        split(state, entry, *found)
                        count += 1
        return count or None
