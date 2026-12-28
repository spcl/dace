# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Lets a thread-block map of a size unknown at launch stride by the thread block."""

from collections.abc import Iterable
from typing import Any

from dace import SDFG, dtypes, properties, symbolic
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation import gpu_helpers, transformation
from dace.transformation import pass_pipeline as ppl


def names_in(expr: symbolic.SymbolicType) -> set[str]:
    """The symbols and data containers that ``expr`` reads."""
    expr = symbolic.pystr_to_symbolic(expr)
    return {str(sym) for sym in expr.free_symbols} | symbolic.arrays(expr)


@properties.make_properties
@transformation.explicit_cf_compatible
class StrideUnsizedThreadBlockMaps(ppl.Pass):
    """Sets ``gpu_grid_strided`` on each ``GPU_ThreadBlock`` map whose size the launch of its kernel cannot evaluate, so
    that :class:`~dace.transformation.passes.gpu_strided_maps.LowerStridedGPUMaps` lowers it.

    The launch fixes the size of the thread block. The size of a map in the kernel may depend on a value that only the
    kernel knows: a range connector (``row[i]:row[i + 1]``), the index of an outer map, or a symbol that an interstate
    edge sets.
    """

    CATEGORY: str = "Code Generation"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        """:returns: the number of maps that stride now, or ``None``."""
        self.strided = 0
        for owner, state, kernel in gpu_helpers.gpu_kernels(sdfg):
            known = state.symbols_defined_at(kernel).keys() | owner.constants.keys() | kernel.in_connectors.keys()
            self.visit(state.scope_subgraph(kernel, include_entry=False, include_exit=False).nodes(), known)
        return self.strided or None

    def visit(self, found: Iterable[nodes.Node], known: set[str]) -> None:
        """:param known: The names in the scope of ``found`` that have the same value at launch."""
        for node in found:
            if isinstance(node, nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.GPU_ThreadBlock:
                sizes = [symbolic.overapproximate(size) for size in node.map.range.size()]
                if any(names_in(size) - known for size in sizes):
                    self.strided += not node.map.gpu_grid_strided
                    node.map.gpu_grid_strided = True
            elif isinstance(node, nodes.NestedSDFG):
                inner = node.sdfg
                assigned = {name for edge in inner.all_interstate_edges() for name in edge.data.assignments}
                assigned |= {r.loop_variable for r in inner.all_control_flow_regions() if isinstance(r, LoopRegion)}
                passed = {name for name, value in node.symbol_mapping.items() if not names_in(value) - known}
                for state in inner.states():
                    self.visit(state.nodes(), (passed - assigned) | inner.constants.keys())
