# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Hand a GPU kernel the values of its range connectors, read once ahead of the launch."""

from typing import Any

from dace import SDFG, Memlet, data, dtypes, properties
from dace.sdfg import SDFGState
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.transformation import gpu_helpers, transformation
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.scalar_promotion import rename_same_named_range_inputs


def is_passed_by_value(desc: data.Data) -> bool:
    """Whether a kernel takes ``desc`` as a value: a scalar in host memory, or a stream handle."""
    return desc.dtype == dtypes.gpuStream_t or (
        isinstance(desc, data.Scalar)
        and desc.storage not in (dtypes.StorageType.GPU_Global, dtypes.StorageType.GPU_Shared)
    )


@properties.make_properties
@transformation.explicit_cf_compatible
class ReadRangeElementsOnHost(ppl.Pass):
    """Copy each array element that a range connector of a GPU kernel reads into a host scalar ahead of the kernel.

    The launch evaluates the range for its grid and the kernel evaluates it for its bounds. Both read the element
    through the array's pointer, so for ``r = ends[2]`` the kernel read host memory, or the launch read device memory.
    A map inside a kernel reads its connectors there and is left alone.
    """

    CATEGORY: str = "Lowering"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: the number of elements read, or ``None`` if there was none."""
        read = 0
        for owner, state, kernel in gpu_helpers.gpu_kernels(sdfg):
            for name in {e.data.data: None for e in sdutil.dynamic_map_inputs(state, kernel)}:
                if not is_passed_by_value(owner.arrays[name]):
                    # The connector becomes a value: it cannot keep the name of the array
                    rename_same_named_range_inputs(state, name)
            for edge in sdutil.dynamic_map_inputs(state, kernel):
                if not is_passed_by_value(owner.arrays[edge.data.data]):
                    self.read_ahead(owner, state, edge)
                    read += 1
        return read or None

    def read_ahead(self, sdfg: SDFG, state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> None:
        """Put a host scalar with the element on ``edge``, which enters a range connector."""
        name, subset = edge.data.data, edge.data.subset
        if subset.num_elements() != 1:
            raise ValueError(
                f'The range connector "{edge.dst_conn}" of the kernel "{edge.dst.map.label}" reads {name}[{subset}], '
                "which is not one element"
            )
        value, _ = sdfg.add_scalar(
            edge.dst_conn,
            sdfg.arrays[name].dtype,
            storage=dtypes.StorageType.CPU_Heap,
            transient=True,
            find_new_name=True,
        )
        staged = state.add_access(value)
        state.remove_edge(edge)
        state.add_edge(edge.src, edge.src_conn, staged, None, Memlet(data=name, subset=subset))
        state.add_edge(staged, None, edge.dst, edge.dst_conn, Memlet(data=value, subset="0"))
