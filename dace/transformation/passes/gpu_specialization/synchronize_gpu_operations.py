# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Makes the host wait after every GPU operation, to find the one that fails."""

from typing import Any

from dace import SDFG, properties
from dace.libraries.standard.nodes.sync import Sync, SyncScope
from dace.sdfg import nodes
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import has_stream_connector, insert_sync_after


@properties.make_properties
@transformation.explicit_cf_compatible
class SynchronizeGPUOperations(ppl.Pass):
    """Places a device :class:`~dace.libraries.standard.nodes.sync.Sync`, which reports errors, after every kernel, copy
    and library call on a GPU stream. Runs after the streams are wired. A nested SDFG waits after its own operations."""

    CATEGORY: str = "Debugging"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        """:returns: the number of waits placed, or ``None``."""
        operations = [
            (state, state.exit_node(node) if isinstance(node, nodes.EntryNode) else node)
            for node, state in sdfg.all_nodes_recursive()
            if isinstance(node, (nodes.EntryNode, nodes.CodeNode))
            and not isinstance(node, (nodes.NestedSDFG, Sync))
            and has_stream_connector(node)
        ]
        for state, node in operations:
            insert_sync_after(state, node, "gpu_debug_synchronization", SyncScope.DEVICE)
        return len(operations) or None
