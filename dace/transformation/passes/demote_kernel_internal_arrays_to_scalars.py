# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Inverse of the GPU scalar promotion: a value living inside a kernel stays a ``Scalar``, not a ``double*``."""

from typing import Any

from dace import data, dtypes, properties
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
from dace.sdfg import SDFG, infer_types
from dace.sdfg.scope import is_in_scope
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import is_inside_gpu_device_kernel
from dace.transformation.passes.length_one_array_scalar_conversion import ConvertLengthOneArraysToScalars
from dace.transformation.passes.scalar_promotion import written_by_gpu_map_exit


def all_accesses_within_gpu_kernel(sdfg: SDFG, name: str) -> bool:
    """Whether ``name`` is accessed at least once, and only inside ``GPU_Device`` maps."""
    accesses = [(state, node) for state in sdfg.states() for node in state.data_nodes() if node.data == name]
    return bool(accesses) and all(
        is_in_scope(sdfg, state, node, [dtypes.ScheduleType.GPU_Device]) for state, node in accesses
    )


def kernel_internal_len1_array(sdfg: SDFG, name: str, desc: data.Data, device_function: bool) -> bool:
    """Whether ``name`` is a kernel-internal single value held in a length-1 array."""
    if not (isinstance(desc, data.Array) and tuple(desc.shape) == (1,)):
        return False
    # GPU-resident memory stays addressable; a kernel output crosses the kernel boundary.
    if desc.storage in GPU_RESIDENT_STORAGES or written_by_gpu_map_exit(sdfg, name):
        return False
    return device_function or all_accesses_within_gpu_kernel(sdfg, name)


def kernel_internal_scalars(sdfg: SDFG, device_function: bool) -> set[str]:
    """The ``Scalar``s of ``sdfg`` that live inside a GPU kernel: every one in a device function, else those only
    accessed inside ``GPU_Device`` maps and not written out by one (a kernel output crosses the kernel boundary)."""
    return {
        name
        for name, desc in sdfg.arrays.items()
        if type(desc) is data.Scalar
        and (
            device_function or (all_accesses_within_gpu_kernel(sdfg, name) and not written_by_gpu_map_exit(sdfg, name))
        )
    }


def nested_length_one_arrays(sdfg: SDFG) -> int:
    """How many length-1 ``Array``s the nested SDFGs below ``sdfg`` hold."""
    return sum(
        1
        for sub in sdfg.all_sdfgs_recursive()
        if sub is not sdfg
        for desc in sub.arrays.values()
        if type(desc) is data.Array and tuple(desc.shape) == (1,)
    )


def reset_parent_connectors(sub: SDFG, names: set[str]) -> None:
    """Reset the parent ``NestedSDFG`` connectors of the scalarized descriptors for re-inference."""
    node = sub.parent_nsdfg_node
    if node is None:
        return
    for connectors in (node.in_connectors, node.out_connectors):
        for name in names & connectors.keys():
            connectors[name] = dtypes.typeclass(None)


@properties.make_properties
@transformation.explicit_cf_compatible
class DemoteKernelInternalArraysToScalars(ppl.Pass):
    """Scalarize kernel-internal length-1 ``Array``s (inverse of the GPU scalar promotion)."""

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors | ppl.Modifies.Memlets | ppl.Modifies.Nodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        """Demote every kernel-internal length-1 array; returns how many, or ``None``."""
        demoted = 0
        for sub in list(sdfg.all_sdfgs_recursive()):
            device_function = is_inside_gpu_device_kernel(sub)
            names = {
                name
                for name, desc in sub.arrays.items()
                if kernel_internal_len1_array(sub, name, desc, device_function)
            }
            converter = ConvertLengthOneArraysToScalars(recursive=False, filter=names)
            if names:
                converted = converter.apply_pass(sub, {}) or set()
                reset_parent_connectors(sub, set(converted))
                demoted += len(converted)
            # A kernel-internal value is a Scalar in the nested SDFGs it is passed to as well: the callee takes
            # ``T&`` (or ``const T``), not a ``T*`` it indexes at ``[0]``. A scalar the conversion above did not make
            # (already a Scalar) is followed here.
            scalars = kernel_internal_scalars(sub, device_function)
            if scalars:
                before = nested_length_one_arrays(sub)
                converter.scalarize_connectors(sub, scalars)
                demoted += before - nested_length_one_arrays(sub)

        if demoted == 0:
            return None
        for sub in sdfg.all_sdfgs_recursive():
            infer_types.infer_connector_types(sub)
        return demoted
