# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``CopyLibraryNode``: an explicit copy between two data containers."""

from typing import TYPE_CHECKING

from dace import data, dtypes, library, nodes, properties, subsets
from dace.libraries.standard import block_reduce
from dace.libraries.standard.helper import CURRENT_STREAM_NAME, GPU_RESIDENT_STORAGES, host_storages
from dace.libraries.standard.nodes.copy.common import (
    INPUT_CONNECTOR_NAME,
    MEMORY_ENGINE_BARRIER_INPUT_NAME,
    OUTPUT_CONNECTOR_NAME,
    copy_assignment_code,
)
from dace.sdfg.scope import is_devicelevel_gpu

if TYPE_CHECKING:
    pass


@library.node
class CopyLibraryNode(nodes.LibraryNode):
    """Library node representing a data copy between two access nodes. Implementations:
    ``MappedTasklet`` (element-wise tasklet, also the rank-mismatch/reshape and large-CPU-copy
    path), ``Tasklet`` (bare assignment, no map), ``MemcpyCPU`` (single ``std::memcpy``),
    ``MemcpyCUDA1D``/``2D`` (``gpuMemcpyAsync``/``cudaMemcpy2DAsync``), ``MemcpyCUDANDStrided``
    (Sequential map of ``gpuMemcpyAsync``), ``SharedMemoryCollective`` (block-collective
    ``dace::GlobalToShared1D`` / ``dace::SharedToGlobal1D`` for a static 1-D transfer, else
    ``dace::BlockCollective3D`` for rank 1-3, with a trailing ``__syncthreads()`` controlled
    by ``sync``), ``Cast`` (the only implementation that may change dtype: an element-wise cast,
    staged through a pooled device buffer across the CPU/GPU boundary), ``MemoryEngineBulk``
    (block-collective TMA copy between ``GPU_Global`` and ``GPU_Shared`` on compute capability
    9.0+, leading ``__syncthreads()`` controlled by ``sync``, loads are asynchronous when
    ``asynchronous`` is set and ``InsertAsyncWaits`` placed their wait).

    Does NOT accept dynamic (Scalar) input connectors -- subset expressions must use symbols
    already in scope at construction time, so the auto selector reasons purely from static
    memlet subsets.
    """

    #: Its expansions read the operands from the memlet subsets, element by element in row-major order
    operand_subsets = "squeeze"

    implementations = {}
    default_implementation = "Auto"
    bridges_storage = True

    INPUT_CONNECTOR_NAME = "_cpy_in"
    OUTPUT_CONNECTOR_NAME = "_cpy_out"

    sync = properties.Property(
        dtype=bool,
        default=True,
        category="Scheduling",
        desc="Emit the trailing __syncthreads() after the SharedMemoryCollective "
        "copy (default True). A pass chaining several staged copies clears it on "
        "all but the last so the chain costs one barrier.",
    )

    aligned_words = properties.Property(
        dtype=bool,
        default=False,
        category="Scheduling",
        desc="SharedMemoryCollective only: when the rows of the region are contiguous on both sides, move "
        "the global side in aligned 16-byte words (two doubles, four floats, eight halves), peeling the "
        "unaligned head and tail of each row (dace::BlockCollective3DVec).",
    )

    asynchronous = properties.Property(
        dtype=bool,
        default=True,
        category="Scheduling",
        desc="Let a MemoryEngineBulk load only issue the copy; ``InsertAsyncWaits`` places the wait before the "
        "first reader. Stores and other implementations ignore it, and so does a load whose wait was not placed.",
    )

    def __init__(self, name, *args, sync=True, aligned_words=False, asynchronous=True, **kwargs):
        super().__init__(name, *args, inputs={INPUT_CONNECTOR_NAME}, outputs={OUTPUT_CONNECTOR_NAME}, **kwargs)
        self.sync = sync
        self.aligned_words = aligned_words
        self.asynchronous = asynchronous

    def src_storage(self, state) -> dtypes.StorageType:
        """Storage of the array feeding ``_cpy_in``, or ``Default`` if unwired.

        :param state: state containing this libnode (owning SDFG is ``state.sdfg``).
        :returns: the source :class:`~dace.dtypes.StorageType`.
        """
        in_edges = [e for e in state.in_edges(self) if e.dst_conn == INPUT_CONNECTOR_NAME]
        if not in_edges:
            return dtypes.StorageType.Default
        outer = state.memlet_path(in_edges[0])[0].src
        if not isinstance(outer, nodes.AccessNode):
            return dtypes.StorageType.Default
        return state.sdfg.arrays[outer.data].storage

    def dst_storage(self, state) -> dtypes.StorageType:
        """Storage of the array fed by ``_cpy_out``, or ``Default`` if unwired.

        :param state: state containing this libnode (owning SDFG is ``state.sdfg``).
        :returns: the destination :class:`~dace.dtypes.StorageType`.
        """
        out_edges = [e for e in state.out_edges(self) if e.src_conn == OUTPUT_CONNECTOR_NAME]
        if not out_edges:
            return dtypes.StorageType.Default
        outer = state.memlet_path(out_edges[0])[-1].dst
        if not isinstance(outer, nodes.AccessNode):
            return dtypes.StorageType.Default
        return state.sdfg.arrays[outer.data].storage

    def validate(self, sdfg, state, allow_cross_storage=True):
        """Resolve in/out edges, names, and subsets: ``(inp_name, inp, in_subset, out_name, out,
        out_subset)``. Raises ``ValueError`` if not wired with exactly one input and one output
        data edge, the dtypes differ under an implementation other than ``Auto`` or ``Cast``, an
        extraneous non-reserved input connector wired, or (when ``allow_cross_storage`` is False) the
        two storages differ.

        :param sdfg: SDFG containing ``state``.
        :param state: state containing this libnode.
        :param allow_cross_storage: when False, require matching src/dst storages.
        :returns: ``(inp_name, inp, in_subset, out_name, out, out_subset)``.
        :raises ValueError: see above.
        """
        out_edges = [oe for oe in state.out_edges(self) if oe.src_conn == OUTPUT_CONNECTOR_NAME]
        if len(out_edges) != 1:
            raise ValueError(f"{type(self).__name__} expects exactly one ``{OUTPUT_CONNECTOR_NAME}`` output edge.")
        oe = out_edges[0]
        out = sdfg.arrays[oe.data.data]
        out_subset = oe.data.subset
        out_name = oe.src_conn

        # The mbarrier of an asynchronous memory engine copy is wired by ``InsertAsyncWaits``
        reserved = {INPUT_CONNECTOR_NAME, CURRENT_STREAM_NAME, MEMORY_ENGINE_BARRIER_INPUT_NAME}
        extra = [ie.dst_conn for ie in state.in_edges(self) if ie.dst_conn not in reserved and not ie.data.is_empty()]
        if extra:
            raise ValueError(
                f"{type(self).__name__} does not accept dynamic input connectors; got {extra}. "
                f"Subset expressions must use symbols already in scope."
            )

        in_edges = [ie for ie in state.in_edges(self) if ie.dst_conn == INPUT_CONNECTOR_NAME]
        if len(in_edges) != 1:
            raise ValueError(
                f"{type(self).__name__} expects exactly one data input edge "
                f"connected to the ``{INPUT_CONNECTOR_NAME}`` connector."
            )
        ie = in_edges[0]
        inp = sdfg.arrays[ie.data.data]
        in_subset = ie.data.subset
        inp_name = ie.dst_conn

        # Only ``Cast`` converts; ``Auto`` dispatches a dtype change to it, every other implementation moves bytes.
        implementation = self.implementation or self.default_implementation
        if inp.dtype != out.dtype and implementation not in ("Auto", "Cast"):
            raise ValueError(
                f"Input and output data types must match for implementation '{implementation}' "
                f"(got {inp.dtype} vs {out.dtype}); a converting copy uses implementation 'Cast'."
            )
        complex_types = (dtypes.complex64, dtypes.complex128)
        if inp.dtype in complex_types and out.dtype not in complex_types:
            raise ValueError(
                f"Copy '{self.label}' cannot convert {inp.dtype} to {out.dtype}: a complex value has no single "
                "real or boolean conversion; take its real part or magnitude explicitly."
            )

        # Two host storages differ only in the allocator, so a plain memcpy between them is correct;
        # only a CPU/GPU (or other target-specific) pairing genuinely needs a different expansion.
        host_pair = {inp.storage, out.storage} <= host_storages(self, state)
        if not allow_cross_storage and inp.storage != out.storage and not host_pair:
            raise ValueError(
                f"Input and output storage types must match for this expansion "
                f"(got {inp.storage} vs {out.storage}). Use a cross-storage "
                f"expansion or the pure fallback."
            )

        return inp_name, inp, in_subset, out_name, out, out_subset


def copy_node(
    state,
    label: str,
    anchor: nodes.Node,
    inp: data.Data,
    in_subset: subsets.Subset,
    out: data.Data,
    out_subset: subsets.Subset,
) -> nodes.CodeNode:
    """The node to copy ``inp[in_subset]`` into ``out[out_subset]`` with, wired through ``_cpy_in``/``_cpy_out``: the
    assignment tasklet ``_cpy_out = _cpy_in`` when one element moves on one side of the CPU/GPU boundary, else a
    :class:`CopyLibraryNode`. The caller adds it to ``state``.

    :param anchor: A node of ``state`` in the scope the copy goes into.
    """
    one = in_subset.num_elements_exact() == 1 and out_subset.num_elements_exact() == 1
    if one and (
        is_devicelevel_gpu(state.sdfg, state, anchor) or not {inp.storage, out.storage} & GPU_RESIDENT_STORAGES
    ):
        code = copy_assignment_code(inp, out, INPUT_CONNECTOR_NAME, OUTPUT_CONNECTOR_NAME)
        return nodes.Tasklet(label, {INPUT_CONNECTOR_NAME: inp.dtype}, {OUTPUT_CONNECTOR_NAME: out.dtype}, code)
    return CopyLibraryNode(label)


block_reduce.LANE_MAP_NODES.append(CopyLibraryNode)
