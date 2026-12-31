# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pin CPU copy/fill implementations before expansion.

Selection reads ``compiler.cpu.parallel_transfer_min_elements`` and the enclosing
scope (re-entry makes a parallel element map a region per entry). Expansion reads
the pinned value, so codegen needs no config query of its own.
"""

from typing import Any

from dace import SDFG
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState
from dace.transformation import pass_pipeline as ppl


class SpecializeTransfersUnderThreshold(ppl.Pass):
    """Resolve ``Auto`` copy/fill implementations to concrete ones."""

    CATEGORY: str = "Device Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & ppl.Modifies.Nodes

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        from dace.libraries.standard.nodes.copy import CopyLibraryNode
        from dace.libraries.standard.nodes.copy.select import select_copy_implementation
        from dace.libraries.standard.nodes.fill import FillLibraryNode
        from dace.libraries.standard.nodes.fill.select import select_fill_implementation

        pinned = 0
        for node, state in sdfg.all_nodes_recursive():
            # A node that opts out of selection chose its own lowering (a masked tile copy is a copy node whose
            # lowering follows the vectorizer's target ISA)
            if not isinstance(state, SDFGState) or not isinstance(node, nodes.LibraryNode):
                continue
            if not node.auto_select_implementation:
                continue
            if isinstance(node, CopyLibraryNode) and node.implementation in (None, "Auto"):
                node.implementation = select_copy_implementation(node, state)
                pinned += 1
            elif isinstance(node, FillLibraryNode) and node.implementation in (None, "Auto"):
                node.implementation = select_fill_implementation(node, state)
                pinned += 1
        return pinned or None
