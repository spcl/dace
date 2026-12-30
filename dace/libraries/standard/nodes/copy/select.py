# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Implementation selection for ``CopyLibraryNode``."""

import itertools
from typing import TYPE_CHECKING

import dace
from dace import dtypes, symbolic
from dace.codegen.common import get_gpu_backend
from dace.libraries.standard.block_reduce import in_kernel_block_implementation, release_kernel_block_size
from dace.libraries.standard.helper import (
    CPU_RESIDENT_STORAGES,
    collapse_shape_and_strides,
    host_storages,
    is_parallel_cpu_transfer_size,
    transfer_runs_on_one_core,
)
from dace.libraries.standard.nodes.copy.common import (
    _both_packed_same_layout,
    _is_cross_cpu_gpu,
    cuda2d_pitch_params,
    same_memory_order,
)
from dace.sdfg.scope import is_devicelevel_gpu, is_in_scope

if TYPE_CHECKING:
    from dace.libraries.standard.nodes.copy.node import CopyLibraryNode


def select_copy_implementation(node: "CopyLibraryNode", parent_state: dace.SDFGState) -> str:
    """Resolve ``CopyLibraryNode.implementation`` when set to ``'Auto'`` (the default); never
    returns ``'Auto'`` itself.

    :param node: the :class:`CopyLibraryNode` being expanded.
    :param parent_state: state containing ``node``.
    :returns: a concrete implementation name from ``CopyLibraryNode.implementations``.
    """
    inp_name, inp, in_subset, out_name, out, out_subset = node.validate(
        parent_state.sdfg, parent_state, allow_cross_storage=True
    )

    # Only Cast converts, and it picks its own lowering.
    if inp.dtype != out.dtype:
        return "Cast"

    # A 0-D map crashes memlet propagation, so single-element copies use Tasklet/MemcpyCUDA1D.
    single_elt = in_subset.num_elements_exact() == 1 and out_subset.num_elements_exact() == 1

    # GPU_Shared: SharedMemoryCollective, unless thread-level (Register endpoint or in a map).
    if inp.storage == dtypes.StorageType.GPU_Shared or out.storage == dtypes.StorageType.GPU_Shared:
        if is_block_collective(inp, out, node, parent_state):
            return "SharedMemoryCollective"
        return "Tasklet" if single_elt else "MappedTasklet"

    # Single-element non-Shared: MemcpyCUDA1D crossing CPU/GPU or GPU<->GPU from host; else Tasklet.
    if single_elt:
        # Device code cannot issue gpuMemcpyAsync at all, so an in-kernel single-element transfer
        # is a plain assignment whichever storages it spans -- a host scalar reaches the kernel as
        # a by-value argument, and CPU_Pinned is directly device-addressable.
        inside_kernel = is_devicelevel_gpu(parent_state.sdfg, parent_state, node)
        if inside_kernel:
            return "Tasklet"
        if _is_cross_cpu_gpu(inp.storage, out.storage, node, parent_state):
            return "MemcpyCUDA1D"
        both_gpu_global = inp.storage == dtypes.StorageType.GPU_Global and out.storage == dtypes.StorageType.GPU_Global
        if both_gpu_global:
            return "MemcpyCUDA1D"
        return "Tasklet"

    # gpuMemcpyAsync can't issue from device code, so in-kernel multi-element copies map instead --
    # but only where the kernel can dereference both ends. Crossing the boundary it cannot: there is
    # no implementation of a host-to-device copy issued from inside a kernel, neither a mapped
    # tasklet nor a Memcpy variant, so the answer is that the copy does not belong in the kernel.
    # Saying so here keeps the refusal at the point the choice is made, instead of returning an
    # implementation that then reports the boundary as its own limitation and suggests a Memcpy
    # variant that is just as impossible in device code.
    if is_devicelevel_gpu(parent_state.sdfg, parent_state, node):
        if _is_cross_cpu_gpu(inp.storage, out.storage, node, parent_state):
            raise ValueError(
                f"No copy implementation crosses the CPU/GPU boundary inside a kernel "
                f"(got {inp.storage} -> {out.storage} for '{node.label}' in state "
                f"'{parent_state.label}'). Device code cannot address host memory and "
                f"cannot issue a Memcpy; place the copy outside the kernel."
            )

        # Lanes split the elements only of data the block shares, not of a thread's own copy
        shared = not out.transient or out.storage == dtypes.StorageType.GPU_Shared
        block = in_kernel_block_implementation(node, parent_state) if shared else None
        if block is not None:
            release_kernel_block_size(node, parent_state)
            return block
        return "MappedTasklet"

    # Host CPU-resident: same-shape/contiguous/same-layout below the parallel-transfer threshold
    # is one MemcpyCPU; otherwise falls through to a parallel MappedTasklet. The threshold only
    # applies where the copy runs once on a team: on one core (sequential, or re-entered by a parallel map
    # or a long loop) the mapped form is an element loop, strictly worse than the single call at any size.
    same_shape = len(inp.shape) == len(out.shape) and not any(
        itertools.starmap(symbolic.inequal_symbols, zip(in_subset.size(), out_subset.size()))
    )
    if (
        {inp.storage, out.storage} <= host_storages(node, parent_state)
        and same_shape
        and same_memory_order(in_subset, inp, out_subset, out)
        and _both_packed_same_layout(inp, out)
        and not (
            is_parallel_cpu_transfer_size(in_subset.num_elements(), parent_state.facts_at(node))
            and not transfer_runs_on_one_core(node, parent_state)
        )
    ):
        return "MemcpyCPU"

    # Anything that crosses the boundary is a Memcpy: no mapped tasklet can dereference both ends,
    # so a copy that gets here strided or rank-mismatched belongs to the refinement below, which
    # answers with the pitched 2-D form or a loop of ``cudaMemcpyAsync`` per contiguous chunk.
    # ``Register`` is outside ``allowed`` yet reaches here at host level, where it IS host memory.
    gpu = dtypes.StorageType.GPU_Global
    allowed = CPU_RESIDENT_STORAGES | {dtypes.StorageType.Default, gpu}
    crosses_boundary = _is_cross_cpu_gpu(inp.storage, out.storage, node, parent_state)
    both_gpu_or_host = inp.storage in allowed and out.storage in allowed
    impl = (
        "MemcpyCUDA1D"
        if (crosses_boundary or ((inp.storage == gpu or out.storage == gpu) and both_gpu_or_host))
        else None
    )

    if impl == "MemcpyCUDA1D":
        refined = _refine_cuda_impl_for_subsets(node, parent_state)
        if refined is not None:
            impl = refined

    # Rank-mismatched copies (e.g. (2,3,4) -> (8,3)) fall through to the MappedTasklet 1-D walker.
    return impl or "MappedTasklet"


def is_block_collective(
    inp: dace.data.Data, out: dace.data.Data, node: "CopyLibraryNode", parent_state: dace.SDFGState
) -> bool:
    """True if a copy touching ``GPU_Shared`` is block-level (every thread of the block shares it), not thread-level."""
    shared = dtypes.StorageType.GPU_Shared
    register = dtypes.StorageType.Register
    return (
        shared in (inp.storage, out.storage)
        and register not in (inp.storage, out.storage)
        and not is_in_scope(parent_state.sdfg, parent_state, node, [dtypes.ScheduleType.GPU_ThreadBlock])
    )


def _refine_cuda_impl_for_subsets(node: "CopyLibraryNode", parent_state: dace.SDFGState) -> str | None:
    """Upgrade ``MemcpyCUDA1D`` to a more specific impl for non-contiguous subsets.

      both subsets contiguous, same element order    -> ``None`` (keep CUDA1D)
      collapsed rank 2, 2D pitched layout matches    -> ``MemcpyCUDA2D``
      collapsed rank 1, both sides equal length      -> ``MemcpyCUDA2D`` (degenerate ``(1, N)``)
      same-side (no CPU/GPU boundary)                -> ``MappedTasklet`` (per-element loop nest)
      cross CPU/GPU, pooled HIP, common stride-1 axis -> ``MemcpyCUDANDStrided`` (one call per row)
      cross CPU/GPU, same rank, common stride-1 axis -> ``MemcpyCUDANDStrided`` (a loop of pitched 2D/3D calls)
      cross CPU/GPU, stepped slice of equal shape    -> ``MemcpyCUDANDStrided`` (pitched copies of one element rows)
      cross CPU/GPU, otherwise                       -> raise

    :param node: the :class:`CopyLibraryNode` being expanded.
    :param parent_state: state containing ``node``.
    :returns: the refined impl name, or ``None`` when both subsets are contiguous (keeps
        ``MemcpyCUDA1D``).
    :raises ValueError: cross-CPU/GPU strided pattern without a common stride-1 axis that is no stepped slice
        of equal shape.
    """
    _, inp, in_subset, _, out, out_subset = node.validate(parent_state.sdfg, parent_state, allow_cross_storage=True)

    # One flat gpuMemcpyAsync moves the bytes in order. A C-packed and a Fortran-packed array are both
    # contiguous, but they order their elements differently, so a flat copy between them permutes them.
    if same_memory_order(in_subset, inp, out_subset, out):
        return None

    # HIP refuses a pitched copy out of stream-ordered (pooled) memory whose rows end exactly at the pitch,
    # e.g. the last level of a (species, level, column) array, with "invalid argument". A device-side
    # strided copy needs no gpuMemcpy at all: a copy kernel moves it, as CuPy does for strided device copies.
    if get_gpu_backend() == "hip" and not _is_cross_cpu_gpu(inp.storage, out.storage, node, parent_state):
        return "MappedTasklet"

    crosses_boundary = _is_cross_cpu_gpu(inp.storage, out.storage, node, parent_state)

    in_shape_collapsed, in_strides_collapsed = collapse_shape_and_strides(in_subset, inp.strides)
    out_shape_collapsed, out_strides_collapsed = collapse_shape_and_strides(out_subset, out.strides)

    src_rank, dst_rank = len(in_shape_collapsed), len(out_shape_collapsed)
    # The pitched copies walk the source's box on both sides
    same_box = src_rank == dst_rank and not any(
        symbolic.equal(a, b) is False for a, b in zip(in_shape_collapsed, out_shape_collapsed)
    )
    common_row = same_box and any(a == 1 and b == 1 for a, b in zip(in_strides_collapsed, out_strides_collapsed))

    # HIP refuses pitched copies of pooled memory whose rows end at the pitch; ``MemcpyCUDANDStrided`` copies its rows
    # one by one there.
    pooled_hip = get_gpu_backend() == "hip" and (getattr(inp, "pool", False) or getattr(out, "pool", False))
    if crosses_boundary and pooled_hip and common_row and src_rank >= 2:
        return "MemcpyCUDANDStrided"

    if same_box and src_rank == 2:
        # Shared with the expander so selector and expander cannot disagree.
        if cuda2d_pitch_params(in_shape_collapsed, in_strides_collapsed, out_strides_collapsed) is not None:
            return "MemcpyCUDA2D"

    elif src_rank == 1 and dst_rank == 1:
        # Degenerate (1, N) case: neither side needs stride-1, e.g. `a[:, 1] = b[4, :]` (C order).
        if not symbolic.inequal_symbols(in_shape_collapsed[0], out_shape_collapsed[0]):
            return "MemcpyCUDA2D"

    if not crosses_boundary:
        return "MappedTasklet"

    # A stepped slice has no contiguous axis on its side: with equal shapes, its elements go as pitched copies.
    # Two contiguous layouts that order their axes differently stay refused.
    stepped = (
        src_rank == dst_rank
        and not any(symbolic.inequal_symbols(a, b) for a, b in zip(in_shape_collapsed, out_shape_collapsed))
        and (1 not in in_strides_collapsed or 1 not in out_strides_collapsed)
    )
    if common_row or stepped:
        return "MemcpyCUDANDStrided"

    raise ValueError(
        f"CopyLibraryNode '{node.name}' has a strided cross-CPU/GPU copy pattern that "
        f"cannot be lowered to a single gpuMemcpy or cudaMemcpy2DAsync and has no "
        f"common stride-1 axis for chunked memcpy "
        f"(src_shape={in_shape_collapsed}, src_strides={in_strides_collapsed}, "
        f"dst_shape={out_shape_collapsed}, dst_strides={out_strides_collapsed}); "
        f"pick an explicit implementation manually."
    )
