# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``ScatterReduce``: a GPU kernel folding into an array at data-dependent indices, ``A[idx[i]] (op)= v``.

The node holds the kernel as its ``body``, with the same connectors as the kernel's boundary, and names the ``targets``
of the scatter, the arrays the kernel reduces into with a WCR at an index its threads pick differently. Its
implementation is chosen by the size of the targets
(:class:`~dace.transformation.passes.gpu_specialization.scatter_reduce_passes.SpecializeScatterReduce`):

* ``atomics``: the kernel as it is, one global atomic per write.
* ``block_private_shared``: each block folds into a copy of the target in shared memory, initialized to the identity
  of the operator, and commits each element with one global atomic.
* ``block_private_global``: the same with the block's slice of a ``[num_blocks, *shape]`` buffer in global memory.
"""

import copy

from ordered_set import OrderedSet

from dace import SDFG, SDFGState, library, properties
from dace.sdfg import nodes
from dace.transformation.transformation import ExpandTransformation


@library.expansion
class ExpandAtomics(ExpandTransformation):
    """The kernel as it was: a global atomic per write."""

    environments: list[type] = []

    @staticmethod
    def expansion(node: "ScatterReduce", state: SDFGState, sdfg: SDFG) -> SDFG:
        return copy.deepcopy(node.body)


@library.expansion
class ExpandBlockPrivateShared(ExpandTransformation):
    """A copy of each target per block in shared memory."""

    environments: list[type] = []

    @staticmethod
    def expansion(node: "ScatterReduce", state: SDFGState, sdfg: SDFG) -> SDFG:
        # The lowering imports the transformations, which import this library
        from dace.transformation.passes.gpu_specialization import scatter_reduce_lowering

        return scatter_reduce_lowering.privatize_shared(node.body, list(node.targets))


@library.expansion
class ExpandBlockPrivateGlobal(ExpandTransformation):
    """A slice of a ``[num_blocks, *shape]`` buffer in global memory per block, for each target."""

    environments: list[type] = []

    @staticmethod
    def expansion(node: "ScatterReduce", state: SDFGState, sdfg: SDFG) -> SDFG:
        # The lowering imports the transformations, which import this library
        from dace.transformation.passes.gpu_specialization import scatter_reduce_lowering

        body, buffers = scatter_reduce_lowering.privatize_global(node.body, list(node.targets))
        for buffer in buffers:
            scatter_reduce_lowering.hoist_buffer(body, buffer, node, state)
        return body


@library.node
class ScatterReduce(nodes.LibraryNode):
    """A GPU kernel with a WCR scatter, whose implementation picks where the scatter accumulates."""

    implementations = {
        "atomics": ExpandAtomics,
        "block_private_shared": ExpandBlockPrivateShared,
        "block_private_global": ExpandBlockPrivateGlobal,
    }
    default_implementation = "atomics"

    body = properties.SDFGReferenceProperty(
        allow_none=True, desc="The kernel, with the connectors of the node as its arrays."
    )
    targets = properties.ListProperty(
        element_type=str, desc="The arrays of the kernel the scatter reduces into, each a connector of the node."
    )

    def __init__(self, name: str, body: SDFG, targets: list[str], inputs: set[str], outputs: set[str], **kwargs):
        super().__init__(name, inputs=inputs, outputs=outputs, **kwargs)
        self.body = body
        self.targets = list(targets)

    @property
    def free_symbols(self) -> set[str]:
        """The node's own symbols and the ones its kernel reads from outside."""
        return super().free_symbols | (self.body.free_symbols - OrderedSet(self.body.arrays))

    def validate(self, sdfg: SDFG, state: SDFGState) -> None:
        if not self.targets:
            raise ValueError(f"{self.label}: a scatter reduction names at least one target")
        for target in self.targets:
            if target not in self.out_connectors or target not in self.body.arrays:
                raise ValueError(f"{self.label}: the target {target} is no output connector of the kernel")
        # The lowering imports the transformations, which import this library
        from dace.transformation.passes.gpu_specialization import scatter_reduce_lowering

        scatter_reduce_lowering.find_kernel(self.body)
