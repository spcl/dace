# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Lower a planned contiguous copy to a vectorized map.

For a ``CopyLibraryNode`` whose :class:`CopyPlan` is a line plan with a vector width that
divides the contiguous axis, the pass replaces the copy with a map over the outer axes and the
vector chunks, and a tasklet whose connectors are ``dtypes.vector``. The code generator then
emits vector loads and stores instead of a scalar memcpy.

The pass is deliberately conservative: a transpose, a non-full subset, a gather plan, a
non-divisible extent or a dtype mismatch leaves the copy untouched and reports why. Tiling a
gather/transpose with the plan's staged tile is the next step.
"""

from typing import Any

import dace
from dace import Memlet, dtypes, nodes, subsets
from dace.libraries.standard.nodes import CopyLibraryNode
from dace.sdfg.analysis.copy_planner import CopyImplementation, CopyPlan
from dace.sdfg.state import SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.copy_lowering_plan import copy_pattern

__all__ = ["LowerCopyPlan"]


def _full_range(desc: dace.data.Data, subset: subsets.Subset) -> bool:
    """Whether ``subset`` covers the whole array in row-major order with unit steps."""
    if not isinstance(subset, subsets.Range) or len(subset.ranges) != len(desc.shape):
        return False
    for (begin, end, step), extent in zip(subset.ranges, desc.shape, strict=True):
        if step != 1 or not dace.symbolic.equal(begin, 0) or not dace.symbolic.equal(end, extent - 1):
            return False
    return True


def _subset_for(shape: tuple[Any, ...], axis: int, vector: int) -> str:
    parts = []
    outer = 0
    for dim in range(len(shape)):
        if dim == axis:
            parts.append(f"{vector} * c:{vector} * c + {vector}")
        else:
            parts.append(f"d{outer}")
            outer += 1
    return ", ".join(parts)


@transformation.explicit_cf_compatible
class LowerCopyPlan(ppl.Pass):
    """Replace planned contiguous copies with vectorized maps; leave the rest annotated."""

    CATEGORY: str = "Helper"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def lower(self, sdfg: dace.SDFG, state: SDFGState, node: CopyLibraryNode, plan: CopyPlan) -> str | None:
        """Rewrite one copy; return ``None`` on success or the reason it was skipped."""
        if plan.kind is not CopyImplementation.LINE or plan.axis is None or plan.vector_elements < 2:
            return f"plan is {plan.kind.value} with vector {plan.vector_elements}"
        incoming = next((edge for edge in state.in_edges(node) if edge.dst_conn == "_cpy_in"), None)
        outgoing = next((edge for edge in state.out_edges(node) if edge.src_conn == "_cpy_out"), None)
        if incoming is None or outgoing is None:
            return "copy node has no _cpy_in/_cpy_out edges"
        if not isinstance(incoming.src, nodes.AccessNode) or not isinstance(outgoing.dst, nodes.AccessNode):
            return "copy is not between access nodes"
        source = sdfg.arrays[incoming.data.data]
        sink = sdfg.arrays[outgoing.data.data]
        if source.dtype != sink.dtype:
            return "source and destination dtypes differ"
        if not _full_range(source, incoming.data.subset) or not _full_range(sink, outgoing.data.subset):
            return "copy is not a full row-major subset"
        try:
            shape = tuple(int(extent) for extent in source.shape)
        except (TypeError, ValueError):
            return "shape is symbolic"
        if shape[plan.axis] != sink.shape[plan.axis]:
            return "source and destination extents differ"
        if shape[plan.axis] * source.dtype.bytes != plan.run_bytes:
            return "plan extent does not match the array"
        if shape[plan.axis] % plan.vector_elements:
            return f"extent {shape[plan.axis]} is not divisible by the vector {plan.vector_elements}"

        params = [f"d{index}" for index in range(len(shape) - 1)]
        params.insert(plan.axis, "c")
        map_ranges = {
            name: f"0:{extent}"
            for name, extent in zip(
                params,
                (extent // plan.vector_elements if dim == plan.axis else extent for dim, extent in enumerate(shape)),
                strict=True,
            )
        }
        memlet_subset = _subset_for(shape, plan.axis, plan.vector_elements)
        vector_dtype = dtypes.vector(source.dtype, plan.vector_elements)
        entry, exit_node = state.add_map(f"{node.label}_vectorized", map_ranges)
        tasklet = state.add_tasklet(
            f"{node.label}_tasklet", {"ain": vector_dtype}, {"aout": vector_dtype}, "aout = ain"
        )
        state.add_edge(entry, None, incoming.src, None, Memlet())
        state.add_edge(incoming.src, None, tasklet, "ain", Memlet(data=incoming.data.data, subset=memlet_subset))
        state.add_edge(tasklet, "aout", outgoing.dst, None, Memlet(data=outgoing.data.data, subset=memlet_subset))
        state.add_edge(outgoing.dst, None, exit_node, None, Memlet())
        state.remove_node(node)
        return None

    def apply_pass(self, sdfg: dace.SDFG, _: dict[str, Any]) -> dict[str, str]:
        """``{copy label: 'lowered' or the reason it was skipped}``."""
        results: dict[str, str] = {}
        for state in sdfg.states():
            for node in state.nodes():
                if not isinstance(node, CopyLibraryNode):
                    continue
                plan = getattr(node, "copy_plan", None)
                if plan is None:
                    pattern = copy_pattern(sdfg, state, node)
                    if pattern is None:
                        results[node.label] = "no plan: symbolic subset"
                        continue
                    from dace.sdfg.analysis.copy_planner import plan_copy

                    plan = plan_copy(pattern)
                reason = self.lower(sdfg, state, node, plan)
                results[node.label] = "lowered" if reason is None else reason
        return results
