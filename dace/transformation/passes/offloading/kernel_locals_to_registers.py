# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""What only one thread uses is a register."""

from typing import Any

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import data, dtypes, properties
from dace.sdfg import SDFG, nodes
from dace.transformation import pass_pipeline as ppl
from dace.transformation.transformation import explicit_cf_compatible


@properties.make_properties
@explicit_cf_compatible
class KernelLocalsToRegisters(ppl.Pass):
    """Makes a register of every ``Default`` transient that only one kernel accesses. In a kernel with thread-block maps
    it stays ``Default``: code generation knows whether the threads share it."""

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """
        :return: how many transients became registers, or None if none did.
        """
        registers = 0
        for nested in sdfg.all_sdfgs_recursive():
            with_blocks = OrderedSet(
                helpers.enclosing_kernel(state.scope_dict(), node)
                for state in nested.states()
                for node in state.nodes()
                if isinstance(node, nodes.MapEntry) and node.map.schedule in dtypes.GPU_THREAD_SCHEDULES
            )
            for name, owners in helpers.kernels_touching(nested).items():
                desc = nested.arrays.get(name)
                if (
                    desc is not None
                    and desc.transient
                    and desc.storage == dtypes.StorageType.Default
                    and not isinstance(desc, (data.View, data.Stream))
                    and len(owners) == 1
                    and owners[0] is not None
                    and owners[0] not in with_blocks
                ):
                    desc.storage = dtypes.StorageType.Register
                    registers += 1
        return registers or None
