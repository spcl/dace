# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Auto-optimization passes that set where data is stored and when it is allocated, and offload SDFGs to devices."""

from typing import Any

from dace import SDFG, config, dtypes, properties, symbolic
from dace import data as dt
from dace.codegen import shared_arrays
from dace.transformation import helpers as xfh
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.interstate import GPUTransformSDFG


@properties.make_properties
@transformation.explicit_cf_compatible
class ApplyGPUStorage(ppl.Pass):
    """Changes the storage of the SDFG's input and output data to GPU global memory."""

    CATEGORY: str = "Optimization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.Descriptors | ppl.Modifies.AccessNodes))

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> set[str] | None:
        """
        Changes the storage of non-transient data with default storage. Scalars that are only read are not changed.

        :param sdfg: The SDFG to modify.
        :param pipeline_results: The results of previous pipeline steps.
        :return: The names of the modified data descriptors, or None if there were none.
        """
        written_scalars = set()
        for state in sdfg.states():
            for node in state.data_nodes():
                desc = node.desc(sdfg)
                if isinstance(desc, dt.Scalar) and not desc.transient and state.in_degree(node) > 0:
                    written_scalars.add(node.data)

        modified = set()
        for name, desc in sdfg.arrays.items():
            if not desc.transient and desc.storage == dtypes.StorageType.Default:
                if isinstance(desc, dt.Scalar) and name not in written_scalars:
                    continue
                desc.storage = dtypes.StorageType.GPU_Global
                modified.add(name)
        return modified or None


@properties.make_properties
@transformation.explicit_cf_compatible
class OffloadToGPU(ppl.Pass):
    """Transforms the whole SDFG to run on the GPU."""

    CATEGORY: str = "Optimization"

    sequential_innermaps = properties.Property(
        dtype=bool, default=True, category="Parameters", desc="Make all internal maps Sequential."
    )
    register_transients = properties.Property(
        dtype=bool, default=True, category="Parameters", desc="Make all transients inside GPU maps registers."
    )
    host_maps = properties.ListProperty(
        element_type=str,
        default=None,
        allow_none=True,
        category="Applicability",
        desc="GUIDs of maps that are not offloaded to the GPU.",
    )
    host_data = properties.ListProperty(
        element_type=str,
        default=None,
        allow_none=True,
        category="Applicability",
        desc="Names of data that is not offloaded to the GPU.",
    )

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False  # Offloading cannot be repeated

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """
        Offloads the given SDFG.

        :param sdfg: The SDFG to modify.
        :param pipeline_results: The results of previous pipeline steps.
        :return: The number of times the transformation was applied, or None if it did not apply.
        """
        options = dict(
            sequential_innermaps=self.sequential_innermaps,
            register_trans=self.register_transients,
            host_maps=self.host_maps,
            host_data=self.host_data,
        )
        return sdfg.apply_transformations(GPUTransformSDFG, options=options, validate=False) or None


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


@properties.make_properties
@transformation.explicit_cf_compatible
class MakeTransientsPersistent(ppl.Pass):
    """
    Makes the lifetime of transient arrays persistent, so that they are allocated once when the SDFG is initialized.

    The only arrays that are made persistent by default are ones that do not exist inside a scope (and thus may be
    allocated multiple times), and whose symbols are always given as parameters to the SDFG (so that they can be
    allocated in a persistent manner). On the GPU, the pass also resets nonatomic WCR edges.
    """

    CATEGORY: str = "Optimization"

    device = properties.EnumProperty(
        dtype=dtypes.DeviceType,
        default=dtypes.DeviceType.CPU,
        category="Parameters",
        desc="The device to optimize for.",
    )
    toplevel_only = properties.Property(
        dtype=bool,
        default=True,
        category="Applicability",
        desc="Only convert data whose access nodes do not appear in any scope.",
    )

    def __init__(self, device: dtypes.DeviceType = dtypes.DeviceType.CPU, toplevel_only: bool = True):
        self.device = device
        self.toplevel_only = toplevel_only

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.Descriptors | ppl.Modifies.AccessNodes))

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[int, set[str]]:
        """
        Changes the lifetime of transients in the given SDFG and its nested SDFGs.

        :param sdfg: The SDFG to modify.
        :param pipeline_results: The results of previous pipeline steps.
        :return: A dictionary mapping SDFG IDs to a set of transient arrays that were made persistent.
        """
        result: dict[int, set[str]] = {}
        # Python can still refer to an array that a callback received when the program is called again
        shared = shared_arrays.find_shared_arrays(sdfg)
        for nsdfg in sdfg.all_sdfgs_recursive():
            persistent = self._find_persistent_data(nsdfg)
            persistent -= {name for owner, name in shared if owner is nsdfg}
            for name in persistent:
                nsdfg.arrays[name].lifetime = dtypes.AllocationLifetime.Persistent
            result[nsdfg.cfg_id] = persistent

        if self.device == dtypes.DeviceType.GPU:
            # Reset nonatomic WCR edges
            for state in sdfg.states():
                for edge in state.edges():
                    edge.data.wcr_nonatomic = False

        return result

    def _find_persistent_data(self, sdfg: SDFG) -> set[str]:
        """Returns the names of the data in an SDFG (without its nested SDFGs) that can be made persistent."""
        fsyms: set[str] = sdfg.free_symbols
        persistent: set[str] = set()
        not_persistent: set[str] = set()

        for state in sdfg.states():
            for dnode in state.data_nodes():
                if dnode.data in not_persistent:
                    continue
                # The memory of persistent arrays is only allocated, and thus set to zero, before the first call
                if dnode.setzero:
                    not_persistent.add(dnode.data)
                    continue
                desc = dnode.desc(sdfg)
                # Skip members of a non-persistent struct, unless they are compile-time constants (see below)
                if (
                    dnode.data not in sdfg.constants_prop
                    and dnode.root_data != dnode.data
                    and sdfg.arrays[dnode.root_data].lifetime != dtypes.AllocationLifetime.Persistent
                ):
                    continue
                in_scope = xfh.get_parent_map(state, dnode) is not None
                if (
                    # Only convert arrays and scalars that are not compile-time constants or registers
                    dnode.data in sdfg.constants_prop
                    or not desc.transient
                    or type(desc) not in {dt.Array, dt.Scalar}
                    or desc.storage == dtypes.StorageType.Register
                    # Only convert arrays where the size depends on SDFG parameters
                    or set(map(str, symbolic.pystr_to_symbolic(desc.total_size).free_symbols)) - fsyms
                    # Only convert arrays with top-level access nodes
                    or (in_scope and (self.toplevel_only or desc.lifetime.is_automatic))
                    or desc.lifetime == dtypes.AllocationLifetime.External
                ):
                    not_persistent.add(dnode.data)
                else:
                    persistent.add(dnode.data)

        return persistent - not_persistent
