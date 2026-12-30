# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``ComputePersistentKernelRange``: the host computes how many thread blocks of a cooperative kernel fit the device,
before launching it."""

import dace
from dace import dtypes, library, nodes, properties
from dace.sdfg.scope import is_devicelevel_gpu
from dace.transformation.transformation import ExpandTransformation

#: The out-connector that receives the number of blocks
RESIDENT_BLOCKS_CONNECTOR = "resident_blocks"


def persistent_blocks_name(handle: str) -> str:
    """The host function returning how many blocks of the persistent kernel whose map is labeled ``handle`` fit the
    device, which the CUDA/HIP code generator emits next to the kernel's launcher."""
    return f"__dace_persistent_blocks_{handle}"


def sizing_code(handle: str, dynamic_shared_bytes: str = "0") -> str:
    """The C++ code that sizes the kernel labeled ``handle``, whose blocks use ``dynamic_shared_bytes`` of dynamic shared
    memory. The code generator, which plans the shared memory, sets them."""
    return f"{RESIDENT_BLOCKS_CONNECTOR} = {persistent_blocks_name(handle)}(__state, {dynamic_shared_bytes});"


def is_sizing_code(code: str, handle: str) -> bool:
    """Whether ``code`` is :func:`sizing_code` of the kernel labeled ``handle``, for any amount of shared memory."""
    return code.startswith(f"{RESIDENT_BLOCKS_CONNECTOR} = {persistent_blocks_name(handle)}(")


@library.node
class ComputePersistentKernelRange(nodes.LibraryNode):
    """Writes to :data:`RESIDENT_BLOCKS_CONNECTOR` how many blocks of the cooperative kernel whose map is labeled
    ``kernel_handle`` are resident on the device at once, within the configured share
    (``persistent_map_SM_fraction`` and ``persistent_map_occupancy``). The kernel's map range takes this count, so
    all its blocks are resident and its grid barriers are legal.
    """

    implementations = {}
    default_implementation = "native"

    kernel_handle = properties.Property(dtype=str, default="", desc="The label of the cooperative kernel map.")

    def __init__(self, name: str, *, kernel_handle: str = "", **kwargs):
        super().__init__(name, outputs={RESIDENT_BLOCKS_CONNECTOR}, **kwargs)
        self.kernel_handle = kernel_handle

    def validate(self, sdfg: dace.SDFG, state: dace.SDFGState) -> None:
        if not self.kernel_handle:
            raise ValueError(f"ComputePersistentKernelRange {self.name}: no kernel_handle")
        if self.in_connectors or list(self.out_connectors) != [RESIDENT_BLOCKS_CONNECTOR]:
            raise ValueError(
                f"ComputePersistentKernelRange {self.name}: takes no input and writes {RESIDENT_BLOCKS_CONNECTOR}"
            )
        if is_devicelevel_gpu(sdfg, state, self):
            raise ValueError(f"ComputePersistentKernelRange {self.name}: runs on the host, not in a kernel")
        if not any(
            isinstance(n, nodes.MapEntry) and n.map.label == self.kernel_handle
            for n, parent in sdfg.all_nodes_recursive()
        ):
            raise ValueError(f"ComputePersistentKernelRange {self.name}: no kernel map is labeled {self.kernel_handle}")


@library.register_expansion(ComputePersistentKernelRange, "native")
class ExpandNative(ExpandTransformation):
    """Calls the host function the CUDA/HIP code generator emits next to the kernel's launcher."""

    environments = []

    @staticmethod
    def expansion(
        node: ComputePersistentKernelRange, parent_state: dace.SDFGState, parent_sdfg: dace.SDFG
    ) -> nodes.Tasklet:
        return nodes.Tasklet(
            node.name,
            {},
            {RESIDENT_BLOCKS_CONNECTOR: dtypes.int32},
            sizing_code(node.kernel_handle),
            language=dtypes.Language.CPP,
            side_effects=True,
        )
