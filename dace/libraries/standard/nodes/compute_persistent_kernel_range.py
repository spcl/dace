# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Before the launch of a cooperative kernel, the host counts how many of its blocks fit the device."""

import dace
from dace import dtypes, library, nodes, properties
from dace.sdfg.scope import is_devicelevel_gpu
from dace.transformation.transformation import ExpandTransformation

#: The out-connector that receives the number of blocks
RESIDENT_BLOCKS_CONNECTOR = "resident_blocks"


def persistent_blocks_name(handle: str) -> str:
    """Returns the name of the host function that counts the blocks of the kernel with map label ``handle``."""
    return f"__dace_persistent_blocks_{handle}"


def sizing_code(handle: str, block_threads: str = "0", dynamic_shared_bytes: str = "0") -> str:
    """Returns the C++ code that sizes kernel ``handle``. The code generator sets the threads and bytes per block."""
    arguments = f"__state, {block_threads}, {dynamic_shared_bytes}"
    return f"{RESIDENT_BLOCKS_CONNECTOR} = {persistent_blocks_name(handle)}({arguments});"


def is_sizing_code(code: str, handle: str) -> bool:
    """Whether ``code`` is :func:`sizing_code` of the kernel labeled ``handle``, for any block."""
    return code.startswith(f"{RESIDENT_BLOCKS_CONNECTOR} = {persistent_blocks_name(handle)}(")


@library.node
class ComputePersistentKernelRange(nodes.LibraryNode):
    """Writes how many blocks of a cooperative kernel fit the device to :data:`RESIDENT_BLOCKS_CONNECTOR`.

    ``kernel_handle`` is the label of the kernel map. The map ranges over this count, so grid barriers are legal.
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
    """Calls the host function of :func:`persistent_blocks_name`."""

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
