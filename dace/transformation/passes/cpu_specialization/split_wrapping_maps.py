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
from dace.transformation.passes.parallelization_prep import DEFAULT_PEEL_LIMIT, LoopPeelingPass, unified


def wrapped_ends(argument: sympy.Basic, modulus: sympy.Basic, entry: nodes.MapEntry) -> tuple[int, int] | None:
    """How many iterations at the start and at the end of the map ``entry`` take ``argument`` below 0 and above
    ``modulus - 1``, or None where that is not a constant."""
    begin, end = entry.map.range[0][:2]
    name = symbolic.pystr_to_symbolic(entry.map.params[0])
    argument, modulus = (unified(expr, begin, end, modulus, argument) for expr in (argument, modulus))
    begin, end = (unified(symbolic.pystr_to_symbolic(bound), modulus, argument) for bound in (begin, end))
    shift = symbolic.simplify(argument - symbolic.free_symbol_like(argument, name))
    if symbolic.free_symbol_like(shift, name) is not None:
        return None
    below = symbolic.simplify(-(begin + shift))
    above = symbolic.simplify(end + shift - (modulus - 1))
    if not (below.is_Integer and above.is_Integer):
        return None
    return max(0, int(below)), max(0, int(above))


def wrapping_indices(state: SDFGState, entry: nodes.MapEntry) -> tuple[dict[sympy.Basic, sympy.Basic], int, int] | None:
    """The modulos of the memlets in the scope of ``entry`` that name its parameter, each with its argument, and the
    iterations at the start and the end where one of them wraps. None where a modulo wraps elsewhere."""
    unwrapped: dict[sympy.Basic, sympy.Basic] = {}
    front = back = 0
    param = symbolic.pystr_to_symbolic(entry.map.params[0])
    for edge in state.scope_subgraph(entry).edges():
        for subset in (edge.data.subset, edge.data.other_subset):
            if not isinstance(subset, subsets.Range):
                continue
            for expr in (e for dim in subset.ranges for e in dim if isinstance(e, sympy.Basic)):
                for modulo in LoopPeelingPass.modulo_nodes(expr):
                    if modulo in unwrapped or symbolic.free_symbol_like(modulo, param) is None:
                        continue
                    argument, modulus = LoopPeelingPass.modulo_operands(modulo)
                    if symbolic.free_symbol_like(argument, param) is None:
                        return None
                    ends = wrapped_ends(argument, modulus, entry)
                    if ends is None:
                        return None
                    unwrapped[modulo] = argument
                    front, back = max(front, ends[0]), max(back, ends[1])
    return unwrapped, front, back


@properties.make_properties
@transformation.explicit_cf_compatible
class SplitWrappingMaps(ppl.Pass):
    """Split the at most ``DEFAULT_PEEL_LIMIT`` iterations at each end whose index wraps off every top-level map over one
    parameter with a straight-line body."""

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
        found = wrapping_indices(state, entry)
        if found is None:
            return False
        unwrapped, front, back = found
        if not 0 < front + back or max(front, back) > DEFAULT_PEEL_LIMIT:
            return False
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
        replace_subset_expressions(scope, unwrapped)
        propagation.propagate_memlets_map_scope(state.sdfg, state, entry)
        return True
