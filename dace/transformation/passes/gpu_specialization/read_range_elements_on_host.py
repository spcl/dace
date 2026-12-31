# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Reads the array elements in a kernel range into host scalars before the launch."""

from typing import Any

from dace import SDFG, Memlet, data, dtypes, properties, symbolic
from dace.sdfg import SDFGState, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.transformation import gpu_helpers
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import Side, operand_users


def rename_range_connector(kernel: nodes.MapEntry, edge: MultiConnectorEdge[Memlet], name: str) -> None:
    """Renames the range connector of ``edge``, also in the map range."""
    old = edge.dst_conn
    kernel.add_in_connector(name, kernel.in_connectors[old])
    kernel.remove_in_connector(old)
    edge.dst_conn = name
    symbols = {
        s for dim in kernel.map.range for bound in dim for s in symbolic.symlist(bound).values() if str(s) == old
    }
    kernel.map.range.replace({s: symbolic.symbol(name, s.dtype) for s in symbols})


@properties.make_properties
class ReadRangeElementsOnHost(ppl.Pass):
    """Copies each array element that a range connector reads into a host scalar.

    Both the host (grid size) and the kernel (loop bounds) evaluate the range. A scalar is readable for both. An array
    is not: the kernel cannot read host memory, and the host cannot read device memory. The copy is also visible to
    :class:`~.insert_host_waits.InsertHostWaits`.
    """

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: the number of elements read, or ``None``."""
        read = 0
        for owner, state, kernel in gpu_helpers.gpu_kernels(sdfg):
            for edge in sdutil.dynamic_map_inputs(state, kernel):
                desc = owner.arrays[edge.data.data]
                if desc.dtype == dtypes.gpuStream_t:
                    continue
                if not isinstance(desc, data.Scalar) or Side.HOST not in operand_users(kernel, desc, None):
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
            # The connector has the name of an array, which the kernel may also use
            rename_range_connector(kernel, edge, value)
        staged = state.add_access(value)
        state.remove_edge(edge)
        state.add_edge(edge.src, edge.src_conn, staged, None, Memlet(data=name, subset=edge.data.subset))
        state.add_edge(staged, None, kernel, edge.dst_conn, Memlet(data=value, subset="0"))
