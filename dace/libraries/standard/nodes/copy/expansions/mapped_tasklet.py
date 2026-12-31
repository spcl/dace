# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Element-wise mapped copy: the general form every other expansion falls back to."""

from typing import TYPE_CHECKING

from dace import library
from dace.libraries.standard.nodes.copy.common import _make_mapped_tasklet_expansion
from dace.libraries.standard.nodes.copy.node import CopyLibraryNode
from dace.transformation.transformation import ExpandTransformation

if TYPE_CHECKING:
    pass


@library.register_expansion(CopyLibraryNode, "MappedTasklet")
class ExpandMappedTasklet(ExpandTransformation):
    """Mapped element-wise tasklet ``_cpy_out = _cpy_in`` over the collapsed copy shape. Schedule
    from endpoint storages: ``Sequential`` for Register/Register<->GPU_Shared (thread-level),
    ``GPU_Device`` if any side is GPU, else ``Default``. Raises across the CPU/GPU boundary."""

    environments = []

    @classmethod
    def unsupported(cls, node, state, sdfg):
        (read,) = state.in_edges_by_connector(node, node.INPUT_CONNECTOR_NAME)
        (write,) = state.out_edges_by_connector(node, node.OUTPUT_CONNECTOR_NAME)
        source, target = sdfg.arrays[read.data.data].dtype, sdfg.arrays[write.data.data].dtype
        return None if source == target else f"only Cast converts {source} to {target}"

    @staticmethod
    def expansion(node, parent_state, parent_sdfg):
        return _make_mapped_tasklet_expansion(node, parent_state, allow_cross_storage=True)
