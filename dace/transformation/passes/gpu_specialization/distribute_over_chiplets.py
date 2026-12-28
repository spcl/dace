# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Decides over how many chiplets of the GPU the thread blocks of each kernel are distributed."""

import warnings
from typing import Any

from dace import SDFG, dtypes, properties
from dace.codegen import common
from dace.config import Config
from dace.transformation import gpu_helpers, transformation
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import GRID_BARRIER_CALLS, calls_in_kernel


def configured_chiplet_count(backend: str) -> int:
    """The number of chiplets to generate code for: ``compiler.cuda.chiplet_number``, or for its default of 0 the number
    of the GPU of this machine, which is written back to the entry. 1 if that cannot be determined.

    :raises ValueError: The configured number is negative.
    """
    chiplets = int(Config.get("compiler", "cuda", "chiplet_number"))
    if chiplets < 0:
        raise ValueError(
            f"Invalid number of chiplets ({chiplets}) configured. Modify the `compiler.cuda.chiplet_number` "
            "configuration entry to a positive number, or to 0 to detect the number of chiplets of the GPU "
            "automatically."
        )
    if chiplets == 0:
        # Only AMD GPUs have chiplets
        detected = common.get_gpu_chiplet_count() if backend == "hip" else None
        if detected is None:
            return 1
        Config.set("compiler", "cuda", "chiplet_number", value=detected)
        return detected
    if chiplets > 1 and backend != "hip":
        warnings.warn(
            f'`compiler.cuda.chiplet_number` is set to {chiplets}, but the "{backend}" backend targets GPUs without '
            "chiplets. Distributing the grid over chiplets relies on the round-robin thread-block scheduling of "
            "multi-chiplet AMD GPUs."
        )
    return chiplets


@properties.make_properties
@transformation.explicit_cf_compatible
class DistributeOverChiplets(ppl.Pass):
    """Sets ``Map.gpu_chiplets`` of every kernel whose thread blocks may be distributed over chiplets.

    Each chiplet then runs a contiguous part of the iterations. The code generator pads the grid and permutes the block
    index: a map range cannot express a permutation. Two kinds of kernels stay as they are: a map that sets
    ``allow_chiplet_threadblock_distribution`` to False, and a kernel with a grid barrier, since the device must hold
    its whole grid at once.
    """

    CATEGORY: str = "Code Generation"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        """:returns: the number of kernels distributed, or ``None``."""
        kernels = [
            kernel
            for _, state, kernel in gpu_helpers.gpu_kernels(sdfg)
            if kernel.map.schedule == dtypes.ScheduleType.GPU_Device
            and kernel.map.allow_chiplet_threadblock_distribution
            and not calls_in_kernel(state, kernel, GRID_BARRIER_CALLS)
        ]
        if not kernels:
            return None  # Neither a query of the GPU nor a warning
        chiplets = configured_chiplet_count(common.get_gpu_backend())
        for kernel in kernels:
            kernel.map.gpu_chiplets = chiplets
        return len(kernels) if chiplets > 1 else None
