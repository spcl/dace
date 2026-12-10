# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Annotate copy nodes with the static plan of :mod:`dace.sdfg.analysis.copy_planner`.

The pass does not rewrite code yet: for every ``Copy`` library node it reads the global side's
memlet subset and descriptor, builds a ``Pattern`` and stores the resulting ``CopyPlan`` on the
node (``node.copy_plan``). A later code-generation pass turns the plan into a vectorized line
copy or a tile gather; this pass is the analysis half and keeps the decision inspectable.

Only constant extents are planned. A symbolic subset is skipped and named in the result, so the
caller can see what the pass did not decide rather than assume a default.
"""

from typing import Any

import dace
from dace import symbolic
from dace.libraries.standard.nodes import CopyLibraryNode
from dace.sdfg.analysis.copy_planner import CopyPlan, Pattern, plan_copy
from dace.sdfg.state import SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation

__all__ = ["CopyLoweringPlan"]


def copy_pattern(sdfg: dace.SDFG, state: SDFGState, node: CopyLibraryNode) -> Pattern | None:
    """The access pattern of the global side of ``node``, or ``None`` when its subset is symbolic."""
    for edge in state.in_edges(node):
        desc = sdfg.arrays[edge.data.data]
        subset = edge.data.subset
        if not isinstance(subset, dace.subsets.Range):
            return None
        extents = subset.size()
        try:
            shape = tuple(int(symbolic.evaluate(extent, sdfg.constants)) for extent in extents)
        except (TypeError, ValueError, KeyError):
            return None
        return Pattern(shape, tuple(int(stride) * desc.dtype.bytes for stride in desc.strides[: len(shape)]), desc.dtype.bytes)
    return None


@transformation.explicit_cf_compatible
class CopyLoweringPlan(ppl.Pass):
    """Annotate every ``Copy`` node on a global-to-local path with its :class:`CopyPlan`."""

    CATEGORY: str = "Analysis"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nothing

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: dace.SDFG, _: dict[str, Any]) -> dict[str, CopyPlan | str]:
        """``{node label: plan or a reason it was skipped}`` for every Copy node of the SDFG."""
        plans: dict[str, CopyPlan | str] = {}
        for state in sdfg.states():
            for node in state.nodes():
                if not isinstance(node, CopyLibraryNode):
                    continue
                pattern = copy_pattern(sdfg, state, node)
                if pattern is None:
                    plans[node.label] = "symbolic or non-range subset: not planned"
                    continue
                plan = plan_copy(pattern)
                node.copy_plan = plan  # pyright: ignore[reportAttributeAccessIssue]  # a library node is extensible
                plans[node.label] = plan
        return plans
