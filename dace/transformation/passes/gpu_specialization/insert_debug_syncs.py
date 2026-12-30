# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Makes the host wait after every GPU operation, to find the one that fails (``compiler.cuda.syncdebug``)."""

from typing import Any

from dace import SDFG, properties
from dace.libraries.standard.nodes.sync import Sync
from dace.sdfg import nodes
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.gpu_specialization.gpu_stream_wiring import GPUStreamWiring
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import (
    has_stream_connector,
    wait_for_device_after,
)


@properties.make_properties
class InsertDebugSyncs(ppl.Pass):
    """Places a device :class:`~dace.libraries.standard.nodes.sync.Sync`, which reports errors, after every kernel, copy
    and library call on the GPU stream."""

    CATEGORY: str = "Debugging"

    def depends_on(self) -> set[type[ppl.Pass] | ppl.Pass]:
        return {GPUStreamWiring}

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        """:returns: the number of waits placed, or ``None``."""
        operations = [
            (state, node)
            for node, state in sdfg.all_nodes_recursive()
            if isinstance(node, (nodes.EntryNode, nodes.CodeNode))
            and not isinstance(node, (nodes.NestedSDFG, Sync))
            and has_stream_connector(node)
        ]
        for state, node in operations:
            wait_for_device_after(state, node, "gpu_debug_synchronization")
        return len(operations) or None
