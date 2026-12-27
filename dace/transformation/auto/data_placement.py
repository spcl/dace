# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Auto-optimization passes that set where data is stored and when it is allocated, and offload SDFGs to devices."""

from typing import Any

from ordered_set import OrderedSet

from dace import SDFG, config, dtypes, properties, symbolic
from dace import data as dt
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.persistent_transients import MakeTransientsPersistent

__all__ = [
    "ApplyGPUStorage",
    "MakeTransientsPersistent",
    "MoveSmallArraysToStack",
    "OffloadToGPU",
    "interstate_read_names",
]


def interstate_read_names(sdfg: SDFG) -> OrderedSet:
    """The containers this SDFG's interstate edges read, which is host code reading them.

    An interstate edge's reads live in its condition and its assignments rather than on any
    AccessNode, so no dataflow analysis of the states reports them and a pass that walks nodes
    alone concludes the container is only ever touched by the maps it can see.
    """
    names: OrderedSet = OrderedSet()
    for edge in sdfg.all_interstate_edges():
        for memlet in edge.data.get_read_memlets(sdfg.arrays, include_scalars=True):
            names.add(memlet.data)
    return names


@properties.make_properties
@transformation.explicit_cf_compatible
class ApplyGPUStorage(ppl.Pass):
    """
    Changes the storage of the SDFG's input and output arrays to GPU global memory.

    Every non-transient array moves, including one that host code (an interstate edge, a loop condition) reads: a caller
    hands every array in as a device pointer, and a descriptor that disagrees with it reads device memory as host memory.
    ``OffloadToAccelerator.stage_on_host`` gives such an array its host copy, and considers only arrays that are already
    in ``GPU_Global``.

    Scalars stay on the host: they are passed by value, so there is no buffer to place, and a device map that writes one
    gets a GPU transient and a copy back from the offloading. So does an SDFG constant (``constants_prop``): it is a host
    ``constexpr`` array that no caller passes in, and a kernel reads a device copy.
    """

    CATEGORY: str = "Optimization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.Descriptors | ppl.Modifies.AccessNodes))

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> set[str] | None:
        """
        Changes the storage of non-transient arrays with default storage.

        :param sdfg: The SDFG to modify.
        :param pipeline_results: The results of previous pipeline steps.
        :return: The names of the modified data descriptors, or None if there were none.
        """
        modified = set()
        for name, desc in sdfg.arrays.items():
            if isinstance(desc, dt.Scalar) or name in sdfg.constants_prop:
                continue
            if not desc.transient and desc.storage == dtypes.StorageType.Default:
                desc.storage = dtypes.StorageType.GPU_Global
                modified.add(name)
        return modified or None


@properties.make_properties
@transformation.explicit_cf_compatible
class OffloadToGPU(ppl.Pass):
    """Transforms the whole SDFG to run on the GPU, with :meth:`~dace.sdfg.sdfg.SDFG.apply_gpu_transformations`."""

    CATEGORY: str = "Optimization"

    host_maps = properties.ListProperty(
        element_type=str,
        default=None,
        allow_none=True,
        category="Applicability",
        desc="Labels of maps that keep a host schedule, so the maps under them become the kernels.",
    )

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False  # Offloading cannot be repeated

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> set[str]:
        """
        Offloads the given SDFG.

        :param sdfg: The SDFG to modify.
        :param pipeline_results: The results of previous pipeline steps.
        :return: The names of the containers left on the device. Never None, as the SDFG is simplified in any case.
        """
        return sdfg.apply_gpu_transformations(validate=False, host_maps=self.host_maps) or set()


@properties.make_properties
@transformation.explicit_cf_compatible
class MoveSmallArraysToStack(ppl.Pass):
    """
    Stores transient arrays on the stack (as ``StorageType.Register``) if they have default storage and a constant size
    up to a threshold.
    """

    CATEGORY: str = "Optimization"

    max_size = properties.Property(
        dtype=int,
        default=None,
        allow_none=True,
        category="Parameters",
        desc="Maximum number of elements, or None to use the configuration entry `optimizer.autotile_size`.",
    )

    def __init__(self, max_size: int | None = None):
        self.max_size = max_size

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & ppl.Modifies.Descriptors)

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """
        Changes the storage of small arrays in the given SDFG and its nested SDFGs.

        :param sdfg: The SDFG to modify.
        :param pipeline_results: The results of previous pipeline steps.
        :return: The number of modified arrays, or None if there were none.
        """
        max_size = self.max_size
        if max_size is None:
            max_size = config.Config.get("optimizer", "autotile_size")

        converted = 0
        for nsdfg, _, desc in sdfg.arrays_recursive():
            if isinstance(desc, dt.Stream) or not desc.transient:
                continue
            if desc.storage != dtypes.StorageType.Default or not desc.lifetime.is_automatic:
                continue
            if symbolic.issymbolic(desc.total_size, nsdfg.constants):
                continue
            if (symbolic.evaluate(desc.total_size, nsdfg.constants) <= max_size) == True:
                desc.storage = dtypes.StorageType.Register
                converted += 1
        return converted or None

    def report(self, pass_retval: int) -> str:
        return f"Statically allocating {pass_retval} transient arrays"
