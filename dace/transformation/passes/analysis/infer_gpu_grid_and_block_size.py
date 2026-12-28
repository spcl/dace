# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Analysis pass that infers CUDA grid and block dimensions for GPU device maps."""

import warnings

from dace import SDFG, dtypes
from dace.sdfg import nodes
from dace.transformation import gpu_helpers
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow.add_threadblock_map import to_3d_dims, validate_block_size_limits


class InferGPUGridAndBlockSize(ppl.Pass):
    """The 3D grid and block sizes of every kernel (:func:`~dace.transformation.gpu_helpers.kernel_dimensions`), checked
    against ``gpu_block_size`` and the device limits."""

    def apply_pass(
        self, sdfg: SDFG, kernels_with_added_tb_maps: set[nodes.MapEntry]
    ) -> dict[nodes.MapEntry, tuple[list, list]]:
        """Map each kernel entry to ``(grid, block)``.

        :param kernels_with_added_tb_maps: The kernels whose thread-block map ``AddThreadBlockMap`` sized, which may be
            smaller than their ``gpu_block_size``.
        :raises ValueError: Explicit and inferred block sizes conflict.
        """
        kernel_dimensions_map: dict[nodes.MapEntry, tuple[list, list]] = {}
        for _, state, kernel in gpu_helpers.gpu_kernels(sdfg):
            if kernel.map.schedule != dtypes.ScheduleType.GPU_Device:
                raise NotImplementedError(f"Cannot size the {kernel.map.schedule.name} kernel {kernel.map.label}")
            dims = gpu_helpers.kernel_dimensions(kernel, state.scope_subgraph(kernel))
            preset = kernel.map.gpu_block_size
            differ = len(dims.detected_block_sizes) > 1
            if preset is not None and kernel not in kernels_with_added_tb_maps:
                # The maximum hides a preset size below that of a thread-block map
                if differ or to_3d_dims(list(preset)) != dims.block_size:
                    raise ValueError(
                        f'The `gpu_block_size` {preset} of kernel "{kernel.map.label}" conflicts with its thread-block '
                        f"maps, which need {dims.block_size}. Use `gpu_block_size` only without thread-block maps. For "
                        "more information, see https://spcldace.readthedocs.io/en/latest/optimization/gpu.html"
                    )
            elif differ:
                warnings.warn(
                    f'Thread-block maps of different sizes in kernel "{kernel.map.label}": {dims.detected_block_sizes}. '
                    f"Over-approximating to block size {dims.block_size}. If this was not the intent, try tiling one of "
                    "the thread-block maps to match."
                )
            validate_block_size_limits(kernel, dims.block_size)
            kernel_dimensions_map[kernel] = (dims.grid_size, dims.block_size)
        return kernel_dimensions_map
