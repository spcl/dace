# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``GPUTransformSDFG``, kept so callers of the old whole-SDFG offloading keep working. It runs
:class:`~dace.transformation.passes.offloading.offload_to_accelerator.OffloadToAccelerator` through
:meth:`SDFG.apply_gpu_transformations`."""

from dace import sdfg as sd
from dace.properties import ListProperty, Property, make_properties
from dace.transformation import transformation


@make_properties
@transformation.explicit_cf_compatible
class GPUTransformSDFG(transformation.MultiStateTransformation):
    """Offloads a whole SDFG to the GPU with ``OffloadToAccelerator``."""

    simplify = Property(
        category="Parameters", desc="Reapply simplification after modifying graph", dtype=bool, default=True
    )

    host_maps = ListProperty(
        category="Scheduling",
        desc="Labels of maps that keep a host schedule, so the maps under them become the kernels",
        element_type=str,
        default=None,
        allow_none=True,
    )

    @staticmethod
    def annotates_memlets():
        return True

    @classmethod
    def expressions(cls):
        # Matches anything
        return [sd.SDFG("_")]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        return True

    def apply(self, _, sdfg: sd.SDFG):
        sdfg.apply_gpu_transformations(validate=False, simplify=self.simplify, host_maps=self.host_maps)
