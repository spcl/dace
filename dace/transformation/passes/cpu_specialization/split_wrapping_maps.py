# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Split the few iterations whose index wraps around off a map.

``for i in 0:N: a[(i + 1) % N] = b[i]`` divides once per element, and no compiler turns it into a vector copy. Only the
last iteration wraps::

    for i in 0:N-1:   a[i + 1] = b[i]
    for i in N-1:N:   a[(i + 1) % N] = b[i]

Canonicalization keeps the one map: a wrapped index maps as it is, and one map fuses and offloads where three do not.
The iterations of the map are independent, so the parts may run in any order. A part of wrapped iterations keeps the
modulo, so it is right however short the array is.
"""

import sympy
from ordered_set import OrderedSet

from dace import SDFG, dtypes, properties, subsets, symbolic
from dace.sdfg import nodes, propagation
from dace.sdfg.state import SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.helpers import replicate_scope
from dace.transformation.passes.canonicalize.normalization.substitute_iterator import replace_subset_expressions
from dace.transformation.passes.parallelization_prep import LoopPeelingPass


def wrapping_modulos(state: SDFGState, entry: nodes.MapEntry) -> OrderedSet[sympy.Basic]:
    """The modulos of the memlets in the scope of ``entry`` that name its parameter."""
    param = symbolic.pystr_to_symbolic(entry.map.params[0])
    return OrderedSet(
        modulo
        for edge in state.scope_subgraph(entry).edges()
        for subset in (edge.data.subset, edge.data.other_subset)
        if isinstance(subset, subsets.Range)
        for dim in subset.ranges
        for expr in dim
        if isinstance(expr, sympy.Basic)
        for modulo in sorted(LoopPeelingPass.modulo_nodes(expr), key=str)
        if symbolic.free_symbol_like(modulo, param) is not None
    )


def wrapped_ends(
    entry: nodes.MapEntry, modulos: OrderedSet[sympy.Basic]
) -> tuple[int, int, dict[sympy.Basic, sympy.Basic]] | None:
    """The fewest iterations to take off the start and the end of the map ``entry`` so that every one of ``modulos``
    is affine over the rest, with those affine forms; None where the peel limit of the loop passes is not enough. The
    proof is the one of ``ModuloBandSplit``, which peels loops."""
    peeling = LoopPeelingPass()
    begin, end = (symbolic.pystr_to_symbolic(bound) for bound in entry.map.range[0][:2])
    param = symbolic.pystr_to_symbolic(entry.map.params[0])
    for count in range(peeling.peel_limit + 1):
        for front, back in ((count, 0), (0, count), (count, count)):
            folded = [peeling.modulo_to_affine(modulo, {param: (begin + front, end - back)}) for modulo in modulos]
            # A fold that relies on a relation of the sizes would need a run-time check
            if all(fold is not None and not fold[1] for fold in folded):
                return front, back, {modulo: fold[0] for modulo, fold in zip(modulos, folded, strict=True)}
    return None


@properties.make_properties
@transformation.explicit_cf_compatible
class SplitWrappingMaps(ppl.Pass):
    """Split the few iterations at each end whose index wraps off every top-level map over one parameter with a
    straight-line body."""

    CATEGORY: str = "Optimization Preparation"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict) -> int | None:
        split = 0
        for owner in sdfg.all_sdfgs_recursive():
            for state in owner.states():
                for entry in [n for n in state.scope_children()[None] if isinstance(n, nodes.MapEntry)]:
                    split += self.split(state, entry)
        return split or None

    def split(self, state: SDFGState, entry: nodes.MapEntry) -> bool:
        """Split ``entry`` in place; returns whether it was."""
        scope = state.scope_subgraph(entry)
        body = [n for n in scope.nodes() if n not in (entry, state.exit_node(entry))]
        if len(entry.map.params) != 1 or not all(isinstance(n, (nodes.Tasklet, nodes.AccessNode)) for n in body):
            return False
        begin, end, step = entry.map.range[0]
        if step != 1:
            return False
        modulos = wrapping_modulos(state, entry)
        found = wrapped_ends(entry, modulos) if modulos else None
        if found is None:
            return False
        front, back, affine = found
        trips = symbolic.simplify(end - begin + 1)
        if trips.is_number and trips <= 4 * (front + back):
            return False
        inner = (begin + front, end - back)
        parts = OrderedSet()
        if front:
            parts.add((begin, sympy.Min(end, inner[0] - 1)))
        if back:
            parts.add((sympy.Max(inner[0], inner[1] + 1), end))
        for number, (first, last) in enumerate(parts):
            wrapped = replicate_scope(state.sdfg, state, scope).entry
            wrapped.map.label = f"{entry.map.label}_wrapped_{number}"
            wrapped.map.range = subsets.Range([(first, last, 1)])
            # A few iterations are no work for a team
            wrapped.map.schedule = dtypes.ScheduleType.Sequential
            propagation.propagate_memlets_map_scope(state.sdfg, state, wrapped)
        entry.map.range = subsets.Range([(*inner, 1)])
        replace_subset_expressions(scope, affine)
        propagation.propagate_memlets_map_scope(state.sdfg, state, entry)
        return True
