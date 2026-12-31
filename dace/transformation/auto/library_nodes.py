# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Auto-optimization passes that choose and expand the implementations of library nodes."""

from collections.abc import Callable
from typing import Any

from dace import SDFG, dtypes, library, properties
from dace.codegen import common
from dace.config import Config
from dace.libraries.blas.environments import intel_mkl as mkl
from dace.libraries.blas.environments import openblas
from dace.libraries.fft import environments as fft_environments
from dace.libraries.linalg.environments import cutensor, hiptensor
from dace.libraries.standard.nodes import Reduce
from dace.sdfg import infer_types, nodes
from dace.sdfg.scope import is_devicelevel_gpu_kernel
from dace.sdfg.state import SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.canonicalize.libnode_parallelism import apply_cpu_library_parallelism

#: Implementations that call a library on the host, or loop there.
HOST_LIBRARIES = frozenset({"CPU", "FFTW3", "HPTT", "LIBXSMM", "MKL", "OpenBLAS", "OpenMP", "PBLAS", "TBLIS"})


def calls_host_library(node: nodes.LibraryNode) -> bool:
    """Whether ``node`` expands to host code: with the implementation it has, else with its default, as
    :meth:`~dace.sdfg.nodes.LibraryNode.expand` resolves it."""
    implementation = node.implementation or type(node).default_implementation
    if implementation is None:
        name = type(node)._dace_library_name
        implementation = library._DACE_REGISTERED_LIBRARIES[name].default_implementation
        if implementation is None and name in Config.get("library"):
            implementation = Config.get("library", name, "default_implementation")
    return implementation in HOST_LIBRARIES


def replace_host_libraries_on_device(sdfg: SDFG) -> None:
    """Gives each library node that is scheduled on the device and would call a host library, which cannot read device
    memory, a device implementation. Raises if there is none."""

    def misplaced(node: nodes.LibraryNode, state: SDFGState) -> bool:
        return node.schedule in dtypes.GPU_SCHEDULES and calls_host_library(node)

    if not any(isinstance(n, nodes.LibraryNode) and misplaced(n, s) for n, s in sdfg.all_nodes_recursive()):
        return
    SetFastImplementations(dtypes.DeviceType.GPU).set_implementations(sdfg, misplaced)
    left = [n.label for n, s in sdfg.all_nodes_recursive() if isinstance(n, nodes.LibraryNode) and misplaced(n, s)]
    if left:
        raise NotImplementedError(
            f"the library calls {left} have no implementation for the GPU backend: give them one, or "
            "move the call out of the offloaded program"
        )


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
            # ``CUDA`` for the same reason the CPU branch below carries everything past the vendor
            # BLAS: it is the key the CUB-backed nodes register under (``Scan``'s ``gpucub::DeviceScan``,
            # the sorts' ``DeviceRadixSort``, ``ArgReduce``'s ``DeviceReduce::ArgMax``,
            # ``FindFirst``, ``ScatterConflictCheck``, ``Symmetrize``'s parallel bounding box). Without
            # it every one of them fell through to the serial ``pure`` loop here while canonicalize
            # took the device form, so the GPU column compared library selection, not pipelines.
            #
            # The tensor library is listed only where this host can build against it. A caller's
            # own priority list is followed by this one (``set_fast_implementations``), so a vendor
            # listed here unconditionally is picked whenever the caller's list names nothing the node
            # implements: a TensorDot took hipTENSOR on ROCm 6.3, whose hipTensor lacks the v2
            # header the expansion includes, and cp2k_grid_integrate failed to compile on mi200.
            tensor = ["cuTENSOR"] if cutensor.cuTensor.is_installed() else []
            return ["cuBLAS", "cuSolverDn", "GPUAuto", *tensor, "TTGT", "cuFFT", "CUB", "CUDA", "pure"]
        elif backend == "hip":
            # Mirrors the CUDA row entry for entry, and must keep doing so. The two backends are
            # compared column against column, so a node that takes a tuned expansion under one and
            # the serial ``pure`` loop under the other measures the priority LIST rather than the
            # hardware. ``CUB`` and ``CUDA`` earn their place here for the same reason they do
            # above: they are the keys the device-primitive nodes register under (``Scan``,
            # ``Sort``, ``IntegerSort``, ``ArgReduce``, ``FindFirst``, ``ScatterConflictCheck``,
            # ``Symmetrize``), and their emitted code names the backend-neutral ``gpucub`` /
            # ``gpu*`` aliases, so one expansion serves both. Each node's own environment still
            # gates whether the library is actually present, except the tensor library's, which is
            # gated here as in the CUDA row.
            tensor = ["hipTENSOR"] if hiptensor.hipTensor.is_installed() else []
            return ["hipBLAS", "hipSolverDn", "GPUAuto", *tensor, "TTGT", "hipFFT", "CUB", "CUDA", "pure"]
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

        # Same order as canonicalize's ``canonicalize_fast_library_priority``, deliberately: the two
        # pipelines are compared column against column, so a node that lowers to a tuned expansion
        # under one and to the serial ``pure`` loop under the other measures the priority list rather
        # than the pipeline. Everything past the vendor BLAS was previously missing here, which left
        # a tensor transpose/contraction or a threaded reduction falling through to ``pure`` under
        # auto_optimize while canonicalize took the fast form.
        #
        # TTGT is transpose+GEMM with no external dependency; ``CPU`` covers the Reduce / ArgReduce /
        # OpenMP-5 Scan / sorts / ScatterConflictCheck and the tensor transpose (``dace::ttranspose``;
        # HPTT only when a node names it). ``apply_cpu_library_parallelism`` still has the last word on
        # the scope-dependent types, so a node nested in a parallel map keeps its sequential expansion.
        result.append("TTGT")

        return result + ["CPU", "pure"]

    return ["pure"]


@properties.make_properties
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
        return self.set_implementations(sdfg) or None

    def set_implementations(
        self, sdfg: SDFG, selects: Callable[[nodes.LibraryNode, SDFGState], bool] | None = None
    ) -> int:
        """
        Sets the implementations of (a part of) the library nodes in an SDFG and its nested SDFGs. Nodes without
        ``auto_select_implementation`` keep theirs: a transformation chose it.

        :param sdfg: The SDFG to modify.
        :param selects: If given, only the library nodes it accepts (node, state) are touched.
        :return: The number of library nodes that were visited.
        """
        priority = [
            impl
            for impl in self.library_priority + find_fast_library(self.device)
            if impl not in self.library_blocklist
        ]

        def selected(node: nodes.Node, state: SDFGState) -> bool:
            return isinstance(node, nodes.LibraryNode) and (selects is None or selects(node, state))

        def selectable() -> list[tuple[nodes.LibraryNode, SDFGState]]:
            return [(n, s) for n, s in sdfg.all_nodes_recursive() if selected(n, s) and n.auto_select_implementation]

        # Specialized nodes: pre-expand
        visited = 0
        for nsdfg in sdfg.all_sdfgs_recursive():
            for state in nsdfg.states():
                for node in state.nodes():
                    if (
                        selected(node, state)
                        and node.default_implementation == "specialize"
                        and not set(node.implementations) & set(priority)
                    ):
                        node.expand(state)
                        visited += 1
        visited += sum(selected(node, state) for node, state in sdfg.all_nodes_recursive())

        for node, state in selectable():
            self._set_by_priority(node, state, priority)

        # A composite expansion builds further library nodes (TTGT: transposes and a Gemm), which would
        # expand with their class default -- a pure GEMM loop. Expanded here, they are picked like the rest.
        composites = [
            (node, state)
            for node, state in selectable()
            if node.implementation in type(node).implementations
            and type(node).implementations[node.implementation].composite
        ]
        for node, state in composites:
            node.expand(state)
        if composites:
            for node, state in selectable():
                self._set_by_priority(node, state, priority)

        # The lowerings that depend on scope have the last word over the priorities
        for node, state in selectable():
            if self.device == dtypes.DeviceType.CPU:
                apply_cpu_library_parallelism(node, state, sdfg)
            elif self.device == dtypes.DeviceType.GPU:
                self._set_device_level(node, state)
        return visited

    def _needs_kernel_code(self, node: nodes.LibraryNode) -> bool:
        # NOTE: LibraryNodes with sequential schedule on GPU must be expanded to CUDA kernel-compatible code.
        return self.device == dtypes.DeviceType.GPU and node.schedule == dtypes.ScheduleType.Sequential

    def _set_by_priority(self, node: nodes.LibraryNode, state: SDFGState, priority: list[str]):
        """Sets the first implementation in ``priority`` that supports the node."""
        if self._needs_kernel_code(node):
            # NOTE: Pure implementations are a safe choice for now but this should be revisited in the future.
            # Not every node has one: a Copy has none, and its own selector already picks the in-kernel form.
            if "pure" in node.implementations:
                node.implementation = "pure"
            return
        if isinstance(node, Reduce) and node.implementation == "CUDA (block)":
            return
        for impl in priority:
            if impl in node.implementations and node.implementations[impl].unsupported(node, state, state.sdfg) is None:
                node.implementation = impl
                break

    def _set_device_level(self, node: nodes.LibraryNode, state: SDFGState):
        """Outside of kernels, uses the automatic GPU expansion, CUB for device-level reductions, or the ``CUDA``
        lowering of the whole-array algorithms (Scan, FindFirst, ScatterConflictCheck), if applicable."""
        if self._needs_kernel_code(node):
            return
        if state.scope_dict()[node] is not None or is_devicelevel_gpu_kernel(state.sdfg, state, node):
            return
        for impl in ("GPUAuto", "CUDA (device)", "CUDA"):
            if impl in node.implementations and node.implementations[impl].unsupported(node, state, state.sdfg) is None:
                node.implementation = impl
                break


@properties.make_properties
class ExpandLibraryNodes(ppl.Pass):
    """Infers types, schedules, and storage locations, and expands all library nodes with their implementations."""

    CATEGORY: str = "Optimization"

    expand = properties.Property(
        dtype=bool,
        default=True,
        category="Parameters",
        desc="Expand the library nodes. If False, only the inference runs and code generation expands them.",
    )

    def __init__(self, expand: bool = True):
        self.expand = expand

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & ppl.Modifies.Nodes)

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int:
        """
        Expands the library nodes in the given SDFG and its nested SDFGs.

        :param sdfg: The SDFG to modify.
        :param pipeline_results: The results of previous pipeline steps.
        :return: The number of library nodes (before expansion). Never None, as types are inferred in any case.
        """
        library_nodes = sum(isinstance(node, nodes.LibraryNode) for node, _ in sdfg.all_nodes_recursive())
        # NOTE: Types must be inferred in case a library node expands to other library nodes (e.g., np.linalg.solve)
        infer_types.infer_connector_types(sdfg)
        infer_types.set_default_schedule_and_storage_types(sdfg, None)
        if self.expand:
            sdfg.expand_library_nodes()
        return library_nodes
