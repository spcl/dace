# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Expand each contraction no library call serves before the CPU decides its maps.

``sum over x, y, z of a[x, y, z, k] * b[x, y, z, k]`` has no BLAS form: its ``Einsum`` lowers to one map over all four
indices that folds into ``out[k]``. Expanded at code generation, that map is too late for
:class:`~dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes.DecideCpuParallelAxes` and for the
copy per thread of its output, so every update is an atomic (laplacian_stencil_3d on 64 cores: 1.4 s against 70 ms).
Expanded here, it is a map like any other. A contraction that lowers to a library node keeps its node.
"""

from typing import Any

from dace import SDFG, properties
from dace.libraries.blas.nodes.einsum import Einsum, SpecializeEinsum
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState
from dace.transformation import helpers, transformation
from dace.transformation import pass_pipeline as ppl
from dace.transformation.interstate.multistate_inline import InlineMultistateSDFG


def lowers_to_maps(node: Einsum, state: SDFGState) -> bool:
    """Whether the expansion of ``node`` holds maps and tasklets only."""
    if (node.implementation or node.default_implementation) != "specialize":
        return False
    lowered = SpecializeEinsum.expansion(node, state, state.sdfg)
    return not any(isinstance(inner, nodes.LibraryNode) for inner, parent in lowered.all_nodes_recursive())


@properties.make_properties
@transformation.explicit_cf_compatible
class ExpandLoopNestEinsums(ppl.Pass):
    """Expand and inline every top-level contraction that lowers to a map nest (module docstring)."""

    CATEGORY: str = "CPU Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: The number of contractions expanded, or ``None`` if none."""
        found = [
            node
            for node, state in sdfg.all_nodes_recursive()
            if isinstance(node, Einsum)
            and state.entry_node(node) is None
            and helpers.isolate_nested_sdfg(state, node, test_if_applicable=True)
            and lowers_to_maps(node, state)
        ]
        for node in found:
            # Inlining an earlier one splits the state it was in
            state = next(s for n, s in sdfg.all_nodes_recursive() if n is node)
            others = [n for n in state.nodes() if isinstance(n, nodes.NestedSDFG)]
            node.expand(state)
            (nested,) = [n for n in state.nodes() if isinstance(n, nodes.NestedSDFG) and n not in others]
            # shortcut: an operand that is a slice of its array stays nested, its maps without stripes; inline it once
            # the multistate inliner takes slices
            if InlineMultistateSDFG.can_be_applied_to(state.sdfg, nested_sdfg=nested):
                InlineMultistateSDFG.apply_to(state.sdfg, nested_sdfg=nested, verify=False, save=False, annotate=False)
        return len(found) or None
