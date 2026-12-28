# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Reads the elements in the range of a GPU kernel once, on the host, before the launch."""

from typing import Any

from dace import SDFG, Memlet, data, dtypes, properties, symbolic
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
from dace.sdfg import SDFGState, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.transformation import gpu_helpers, transformation
from dace.transformation import pass_pipeline as ppl


def is_passed_by_value(desc: data.Data) -> bool:
    """Whether a kernel takes ``desc`` as a value: a scalar in host memory, or a stream handle."""
    return desc.dtype == dtypes.gpuStream_t or (
        isinstance(desc, data.Scalar) and desc.storage not in GPU_RESIDENT_STORAGES
    )


def rename_range_connector(kernel: nodes.MapEntry, edge: MultiConnectorEdge[Memlet], name: str) -> None:
    """Renames the range connector ``edge`` enters, in the range of the map as well."""
    old = edge.dst_conn
    kernel.add_in_connector(name, kernel.in_connectors[old])
    kernel.remove_in_connector(old)
    edge.dst_conn = name
    symbols = {
        s for dim in kernel.map.range for bound in dim for s in symbolic.symlist(bound).values() if str(s) == old
    }
    kernel.map.range.replace({s: symbolic.symbol(name, s.dtype) for s in symbols})


@properties.make_properties
@transformation.explicit_cf_compatible
class ReadRangeElementsOnHost(ppl.Pass):
    """Copies every array element that a range connector of a kernel reads into a host scalar before the kernel.

    The launch evaluates the range for the grid and the kernel evaluates it for its bounds. Through the array, the
    kernel would read host memory for ``h[5]``, or the launch device memory. The copy also gives the scheduler an
    edge to wait on.
    """

    CATEGORY: str = "Code Generation"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: the number of elements read, or ``None``."""
        read = 0
        for owner, state, kernel in gpu_helpers.gpu_kernels(sdfg):
            for edge in sdutil.dynamic_map_inputs(state, kernel):
                if not is_passed_by_value(owner.arrays[edge.data.data]):
                    self.read_before_launch(state, kernel, edge)
                    read += 1
        return read or None

    @staticmethod
    def read_before_launch(state: SDFGState, kernel: nodes.MapEntry, edge: MultiConnectorEdge[Memlet]) -> None:
        sdfg, name = state.sdfg, edge.data.data
        if edge.data.subset.num_elements() != 1:
            raise ValueError(
                f'The range connector "{edge.dst_conn}" of kernel "{kernel.map.label}" must read one element, not '
                f"{name}[{edge.data.subset}]"
            )
        value, _ = sdfg.add_scalar(
            f"{name}_bound",
            sdfg.arrays[name].dtype,
            storage=dtypes.StorageType.CPU_Heap,
            transient=True,
            find_new_name=True,
        )
        if edge.dst_conn in sdfg.arrays:
            # The kernel may take that array as well
            rename_range_connector(kernel, edge, value)
        staged = state.add_access(value)
        state.remove_edge(edge)
        state.add_edge(edge.src, edge.src_conn, staged, None, Memlet(data=name, subset=edge.data.subset))
        state.add_edge(staged, None, kernel, edge.dst_conn, Memlet(data=value, subset="0"))
