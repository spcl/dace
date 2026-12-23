# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``ScatterReduce``: a parallel map folding into an array at data-dependent indices, ``A[idx[i]] (op)= v``.

The node holds the map, a GPU kernel or a parallel CPU map, as its ``body``, with the same connectors as the map's
boundary, and names the ``targets`` of the scatter, the arrays the map reduces into with a WCR at an index its threads
pick differently. Its implementation is chosen by the device and the size of the targets
(:class:`~dace.transformation.passes.gpu_specialization.scatter_reduce_passes.SpecializeScatterReduce`):

* ``atomics``: the map as it is, one atomic per write.
* ``one_thread`` (CPU): the map in order, without atomics or copies, where the team has one thread.
* ``thread_private`` (CPU): each thread of one OpenMP team folds into a copy of its own and commits it with one atomic
  per element.
* ``range_private`` (CPU): the same with a copy of only the rows the thread's share writes, found by a pre-pass over
  the share; for a target too large to copy whole per thread.
* ``warp_private``: each warp of a block folds into a copy of the target in shared memory, initialized to the identity
  of the operator; the block commits each warp's element with one global atomic.
* ``block_private_shared``: each block folds into a copy of the target in shared memory, initialized to the identity
  of the operator, and commits each element with one global atomic.
* ``block_private_global``: the same with the block's slice of a ``[num_blocks, *shape]`` buffer in global memory.
"""

import copy

from ordered_set import OrderedSet

from dace import SDFG, SDFGState, dtypes, library, properties
from dace.sdfg import nodes
from dace.transformation.transformation import ExpandTransformation


@library.expansion
class ExpandAtomics(ExpandTransformation):
    """The map as it was: an atomic per write."""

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
class ExpandWarpPrivate(ExpandTransformation):
    """A copy of each target per warp of a block in shared memory."""

    environments: list[type] = []

    @staticmethod
    def expansion(node: "ScatterReduce", state: SDFGState, sdfg: SDFG) -> SDFG:
        # The lowering imports the transformations, which import this library
        from dace.transformation.passes.gpu_specialization import scatter_reduce_lowering

        return scatter_reduce_lowering.privatize_warps(node.body, list(node.targets))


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


@library.expansion
class ExpandOneThread(ExpandTransformation):
    """The map run in order by the one thread there is."""

    environments: list[type] = []

    @staticmethod
    def expansion(node: "ScatterReduce", state: SDFGState, sdfg: SDFG) -> SDFG:
        # The lowering imports the transformations, which import this library
        from dace.transformation.passes.cpu_specialization import thread_private_scatter

        body = copy.deepcopy(node.body)
        scatter, entry = thread_private_scatter.find_parallel_map(body)
        entry.map.schedule = dtypes.ScheduleType.Sequential
        entry.map.omp_parallel_if = None
        entry.map.collapse = 1
        # Two lanes of one vector may hit one element
        entry.map.omp_simd = False
        # Marked, not implied by the schedule: the code generator emits one function for nested SDFGs of equal content,
        # and the versions a team runs need theirs with atomics
        for nested in scatter.nodes():
            if isinstance(nested, nodes.NestedSDFG):
                thread_private_scatter.rename_nested(nested, "_one_thread")
        for inner in body.all_sdfgs_recursive():
            for inner_state in inner.states():
                for edge in inner_state.edges():
                    thread_private_scatter.mark_alone(edge)
        return body


@library.expansion
class ExpandThreadPrivate(ExpandTransformation):
    """A copy of each target per thread of one OpenMP team."""

    environments: list[type] = []

    @staticmethod
    def expansion(node: "ScatterReduce", state: SDFGState, sdfg: SDFG) -> SDFG:
        # The lowering imports the transformations, which import this library
        from dace.transformation.passes.cpu_specialization import thread_private_scatter

        return thread_private_scatter.privatize_threads(
            node.body, list(node.targets), set(node.in_connectors), set(node.out_connectors)
        )


@library.expansion
class ExpandRangePrivate(ExpandTransformation):
    """A copy per thread of one OpenMP team of only the rows of each target the thread writes."""

    environments: list[type] = []

    @staticmethod
    def expansion(node: "ScatterReduce", state: SDFGState, sdfg: SDFG) -> SDFG:
        # The lowering imports the transformations, which import this library
        from dace.transformation.passes.cpu_specialization import range_private_scatter

        return range_private_scatter.privatize_ranges(
            node.body, list(node.targets), set(node.in_connectors), set(node.out_connectors)
        )


@library.node
class ScatterReduce(nodes.LibraryNode):
    """A parallel map with a WCR scatter, whose implementation picks where the scatter accumulates."""

    implementations = {
        "atomics": ExpandAtomics,
        "one_thread": ExpandOneThread,
        "thread_private": ExpandThreadPrivate,
        "range_private": ExpandRangePrivate,
        "warp_private": ExpandWarpPrivate,
        "block_private_shared": ExpandBlockPrivateShared,
        "block_private_global": ExpandBlockPrivateGlobal,
    }
    default_implementation = "atomics"

    body = properties.SDFGReferenceProperty(
        allow_none=True, desc="The parallel map, with the connectors of the node as its arrays."
    )
    targets = properties.ListProperty(
        element_type=str, desc="The arrays of the map the scatter reduces into, each a connector of the node."
    )

    def __init__(self, name: str, body: SDFG, targets: list[str], inputs: set[str], outputs: set[str], **kwargs):
        super().__init__(name, inputs=inputs, outputs=outputs, **kwargs)
        self.body = body
        self.targets = list(targets)

    @property
    def free_symbols(self) -> set[str]:
        """The node's own symbols and the ones its map reads from outside."""
        return super().free_symbols | (self.body.free_symbols - OrderedSet(self.body.arrays))

    def validate(self, sdfg: SDFG, state: SDFGState) -> None:
        if not self.targets:
            raise ValueError(f"{self.label}: a scatter reduction names at least one target")
        for target in self.targets:
            if target not in self.out_connectors or target not in self.body.arrays:
                raise ValueError(f"{self.label}: the target {target} is no output connector of the map")
        # The lowering imports the transformations, which import this library
        from dace.transformation.passes.gpu_specialization import scatter_reduce_passes

        scatter_reduce_passes.on_cpu(self.body)
