# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Compatibility transformation pushing a conditional block and its guard chain into each inner map.

Delegates matching and rewriting to :mod:`dace.transformation.passes.canonicalize.guards`.
"""

from dace.sdfg import utils as sdutil
from dace.sdfg.state import ConditionalBlock
from dace.transformation import transformation

__all__ = ["MoveIfIntoMap"]


@transformation.explicit_cf_compatible
class MoveIfIntoMap(transformation.MultiStateTransformation):
    """Pushes a single-branch conditional block and its guard chain into each inner map."""

    cond_block = transformation.PatternNode(ConditionalBlock)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.cond_block)]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False) -> bool:
        from dace.transformation.passes.canonicalize.guards import move_guard_match

        return move_guard_match(self.cond_block) is not None

    def apply(self, graph, sdfg) -> None:
        from dace.transformation.passes.canonicalize.guards import apply_guard_move, move_guard_match

        match = move_guard_match(self.cond_block)
        if match is not None:
            apply_guard_move(match, self.cond_block)
