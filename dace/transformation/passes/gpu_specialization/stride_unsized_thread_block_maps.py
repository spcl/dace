# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Marks thread-block maps whose size is unknown at launch as strided."""

from collections.abc import Iterable
from typing import Any

from dace import SDFG, dtypes, properties, symbolic
from dace.sdfg import nodes
from dace.transformation import gpu_helpers
from dace.transformation import pass_pipeline as ppl
from dace.transformation.helpers import assigned_symbols


@properties.make_properties
class StrideUnsizedThreadBlockMaps(ppl.Pass):
    """Sets ``strided`` on each ``GPU_ThreadBlock`` map whose size the host cannot evaluate at launch.

    The launch fixes the block size. A map size may depend on values that only the kernel knows: a range connector
    (``row[i]:row[i + 1]``), an outer map index, or a symbol set by an interstate edge.
    :class:`~dace.transformation.passes.gpu_strided_maps.LowerStridedGPUMaps` then lowers the marked maps.
    """

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        """:returns: the number of maps that stride now, or ``None``."""
        strided = 0
        for owner, state, kernel in gpu_helpers.gpu_kernels(sdfg):
            known = state.symbols_defined_at(kernel).keys() | owner.constants.keys() | kernel.in_connectors.keys()
            body = state.scope_subgraph(kernel, include_entry=False, include_exit=False)
            strided += self.visit(body.nodes(), known)
        return strided or None

    def visit(self, found: Iterable[nodes.Node], known: set[str]) -> int:
        """Marks the maps in ``found``.

        :param known: The names whose value in ``found`` equals the value at launch.
        :returns: the number of maps that stride now.
        """
        strided = 0
        for node in found:
            if isinstance(node, nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.GPU_ThreadBlock:
                sizes = [symbolic.overapproximate(size) for size in node.map.range.size()]
                if any(symbolic.substitutable_names(size) - known for size in sizes):
                    strided += not node.map.schedule.strided
                    node.map.schedule = node.map.schedule.replace(strided=True)
            elif isinstance(node, nodes.NestedSDFG):
                inner = node.sdfg
                assigned = assigned_symbols(inner)
                passed = {
                    name
                    for name, value in node.symbol_mapping.items()
                    if not symbolic.substitutable_names(value) - known
                }
                for state in inner.states():
                    strided += self.visit(state.nodes(), (passed - assigned) | inner.constants.keys())
        return strided
