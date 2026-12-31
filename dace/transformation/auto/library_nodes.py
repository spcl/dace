# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Auto-optimization passes that choose and expand the implementations of library nodes."""

from typing import Any

from dace import SDFG, dtypes, properties
from dace.codegen import common
from dace.libraries.blas.environments import intel_mkl as mkl
from dace.libraries.blas.environments import openblas
from dace.libraries.fft import environments as fft_environments
from dace.libraries.standard.nodes import Reduce
from dace.sdfg import infer_types, nodes
from dace.sdfg.scope import is_devicelevel_gpu_kernel
from dace.sdfg.state import SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation


def find_fast_library(device: dtypes.DeviceType) -> list[str]:
    """
    Returns the optimized library node implementations for the given target device.

    :param device: The device to optimize for.
    :return: A list of implementation names, from highest to lowest priority.
    """
    if device == dtypes.DeviceType.GPU:
        try:
            backend = common.get_gpu_backend()
        except RuntimeError:
            backend = "none"

        if backend == "cuda":
            return ["cuBLAS", "cuSolverDn", "GPUAuto", "cuTENSOR", "cuFFT", "CUB", "pure"]
        elif backend == "hip":
            return ["hipBLAS", "GPUAuto", "hipFFT", "pure"]
        else:
            return ["GPUAuto", "pure"]
    elif device == dtypes.DeviceType.CPU:
        result = []

        # BLAS calls
        if mkl.IntelMKL.is_installed():
            result.append("MKL")
        if openblas.OpenBLAS.is_installed():
            result.append("OpenBLAS")
        # FFT: after MKL, whose FFTW3 interface serves the FFT nodes wherever MKL is installed
        if fft_environments.FFTW3.is_installed():
            result.append("FFTW3")

        return result + ["pure"]

    return ["pure"]


@properties.make_properties
@transformation.explicit_cf_compatible
class SetFastImplementations(ppl.Pass):
    """Sets the implementation of every library node to the fastest one that is available on a device."""

    CATEGORY: str = "Optimization"

    device = properties.EnumProperty(
        dtype=dtypes.DeviceType,
        default=dtypes.DeviceType.CPU,
        category="Parameters",
        desc="The device to optimize for.",
    )
    library_priority = properties.ListProperty(
        element_type=str,
        default=[],
        category="Parameters",
        desc="Implementation names that take priority over the ones detected for the device, in order.",
    )
    library_blocklist = properties.ListProperty(
        element_type=str, default=[], category="Parameters", desc="Implementation names that must not be used."
    )

    def __init__(
        self,
        device: dtypes.DeviceType = dtypes.DeviceType.CPU,
        library_priority: list[str] | None = None,
        library_blocklist: list[str] | None = None,
    ):
        self.device = device
        self.library_priority = list(library_priority or [])
        self.library_blocklist = list(library_blocklist or [])

    def modifies(self) -> ppl.Modifies:
        # Specialized nodes are expanded
        return ppl.Modifies.Descriptors | ppl.Modifies.Nodes | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & ppl.Modifies.Nodes)

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """
        Sets the library node implementations in the given SDFG and its nested SDFGs.

        :param sdfg: The SDFG to modify.
        :param pipeline_results: The results of previous pipeline steps.
        :return: The number of library nodes that were visited, or None if there were none.
        """
        priority = [
            impl
            for impl in self.library_priority + find_fast_library(self.device)
            if impl not in self.library_blocklist
        ]

        # Specialized nodes: pre-expand
        visited = 0
        for nsdfg in sdfg.all_sdfgs_recursive():
            for state in nsdfg.states():
                for node in state.nodes():
                    if (
                        isinstance(node, nodes.LibraryNode)
                        and node.default_implementation == "specialize"
                        and not set(node.implementations) & set(priority)
                    ):
                        node.expand(state)
                        visited += 1

        for node, state in sdfg.all_nodes_recursive():
            if isinstance(node, nodes.LibraryNode):
                self._set_implementation(node, state, priority)
                visited += 1
        return visited or None

    def _set_implementation(self, node: nodes.LibraryNode, state: SDFGState, priority: list[str]):
        on_gpu = self.device == dtypes.DeviceType.GPU
        # NOTE: LibraryNodes with sequential schedule on GPU must be expanded to CUDA kernel-compatible code.
        # NOTE: Pure implementations are a safe choice for now but this should be revisited in the future.
        if on_gpu and node.schedule == dtypes.ScheduleType.Sequential:
            node.implementation = "pure"
            return

        if not (isinstance(node, Reduce) and node.implementation == "CUDA (block)"):
            for impl in priority:
                if impl in node.implementations:
                    node.implementation = impl
                    break

        # Outside of kernels, use the automatic GPU expansion or CUB for device-level reductions if applicable
        if on_gpu:
            for impl in ("GPUAuto", "CUDA (device)"):
                if impl in node.implementations:
                    if state.scope_dict()[node] is None and not is_devicelevel_gpu_kernel(state.sdfg, state, node):
                        node.implementation = impl
                    break


@properties.make_properties
@transformation.explicit_cf_compatible
class ExpandLibraryNodes(ppl.Pass):
    """Infers types, schedules, and storage locations, and expands all library nodes with their implementations."""

    CATEGORY: str = "Optimization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & ppl.Modifies.Nodes)

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int:
        """
        Expands the library nodes in the given SDFG and its nested SDFGs.

        :param sdfg: The SDFG to modify.
        :param pipeline_results: The results of previous pipeline steps.
        :return: The number of library nodes before expansion. Never None, as types are inferred in any case.
        """
        library_nodes = sum(isinstance(node, nodes.LibraryNode) for node, _ in sdfg.all_nodes_recursive())
        # NOTE: Types must be inferred in case a library node expands to other library nodes (e.g., np.linalg.solve)
        infer_types.infer_connector_types(sdfg)
        infer_types.set_default_schedule_and_storage_types(sdfg, None)
        sdfg.expand_library_nodes()
        return library_nodes
