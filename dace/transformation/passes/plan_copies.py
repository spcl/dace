# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Plan every ``Copy`` library node with :mod:`dace.sdfg.analysis.copy_planner`.

Analysis only: returns each copy's ``CopyPlan`` and changes nothing; ``LowerCopyPlan`` does the
rewrite. Supports constant extents; a symbolic subset is reported as not planned.
"""

from typing import Any

import dace
from dace import symbolic
from dace.libraries.standard.nodes import CopyLibraryNode
from dace.sdfg.analysis.copy_planner import CopyPlan, Pattern, plan_copy
from dace.sdfg.state import SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation

__all__ = ["PlanCopies", "copy_pattern"]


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
        return Pattern(
            shape, tuple(int(stride) * desc.dtype.bytes for stride in desc.strides[: len(shape)]), desc.dtype.bytes
        )
    return None


@transformation.explicit_cf_compatible
class PlanCopies(ppl.Pass):
    """Plan every ``Copy`` node of an SDFG; the SDFG is not modified."""

    CATEGORY: str = "Analysis"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nothing

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: dace.SDFG, pipeline_results: dict[str, Any]) -> dict[str, CopyPlan | str]:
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
                plans[node.label] = plan_copy(pattern)
        return plans
