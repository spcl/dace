# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Implementation selection for ``FillLibraryNode``."""

from typing import TYPE_CHECKING

import dace
from dace.libraries.standard.block_reduce import in_kernel_block_implementation, release_kernel_block_size
from dace.libraries.standard.helper import host_storages, is_parallel_cpu_transfer_size, transfer_runs_on_one_core
from dace.libraries.standard.nodes.fill.common import byte_pattern
from dace.sdfg.scope import is_devicelevel_gpu

if TYPE_CHECKING:
    from dace.libraries.standard.nodes.fill.node import FillLibraryNode


def select_fill_implementation(node: "FillLibraryNode", parent_state: dace.SDFGState) -> str:
    """Resolve an ``'Auto'`` ``FillLibraryNode`` implementation to a concrete one.

    ``'CUDA (block)'``: inside a kernel whose block can run it collectively
    (:func:`~dace.libraries.standard.block_reduce.in_kernel_block_implementation`).
    ``'pure'``: other device scope (no ``gpuMemsetAsync`` from a kernel), non-contiguous subsets, a GPU
    destination whose value is not a byte-splat constant (any dynamic value), a dynamic value wider
    than 32 bits, or a contiguous CPU fill that is not provably sub-threshold. ``'CUDA'``: host-issued
    byte-splat fill of GPU memory. ``'CPU'``: a single ``memset``/``std::fill_n``. ``'tasklet'``: a
    single element.

    :param node: The fill library node being expanded.
    :param parent_state: The state containing ``node``.
    :returns: One of ``'CUDA (block)'``, ``'pure'``, ``'CUDA'``, ``'CPU'``, or ``'tasklet'``.
    """
    _out_name, out, out_subset = node.validate(parent_state.sdfg, parent_state)
    facts = parent_state.facts_at(node)
    value_info = node.value_descriptor(parent_state)
    is_dynamic = value_info is not None

    if is_devicelevel_gpu(parent_state.sdfg, parent_state, node):
        if out_subset.num_elements_exact() == 1:
            return "tasklet"

        # Lanes split the elements only of data the block shares, not of a thread's own copy
        shared = not out.transient or out.storage == dace.dtypes.StorageType.GPU_Shared
        block = in_kernel_block_implementation(node, parent_state) if shared else None
        if block is not None:
            release_kernel_block_size(node, parent_state)
            return block
        return "pure"

    if out_subset.num_elements_exact() == 1 and out.storage in host_storages(node, parent_state) - {
        dace.dtypes.StorageType.Default
    }:
        return "tasklet"

    if not out_subset.is_contiguous_subset(out):
        return "pure"

    if is_dynamic:
        # A dynamic value wider than 32 bits has no single-call runtime-API memset on either host or
        # GPU; route it to the parallel map-based fill.
        if out.dtype.bytes > 4:
            return "pure"
        # gpuMemsetAsync writes ONE byte over the range, so a runtime value fills by kernel
        if out.storage == dace.dtypes.StorageType.GPU_Global:
            return "pure"
        # Contiguous CPU/Default/Register destination with a dynamic <=32-bit value.
        allowed = host_storages(node, parent_state)
        if out.storage in allowed and not (
            is_parallel_cpu_transfer_size(out_subset.num_elements(), facts)
            and not transfer_runs_on_one_core(node, parent_state)
        ):
            return "CPU"
        return "pure"

    if out.storage == dace.dtypes.StorageType.GPU_Global:
        # gpuMemsetAsync writes ONE byte over the range; dace links only the CUDA runtime API, and
        # the 32-bit setter (cuMemsetD32Async) is driver-API. A non-byte-splat value fills by kernel.
        return "CUDA" if byte_pattern(node.value, out.dtype) is not None else "pure"

    # CPU main-memory fill: the element map ('pure') is the DEFAULT, taken unless the count is
    # PROVABLY below parallel_transfer_min_elements, which keeps the single call ('CPU'). A symbolic
    # count is assumed big. Inside a parallel map the element map is sequentialized anyway, so the
    # single call wins there at any size.
    allowed = host_storages(node, parent_state)
    if (
        out.storage in allowed
        and is_parallel_cpu_transfer_size(out_subset.num_elements(), facts)
        and not transfer_runs_on_one_core(node, parent_state)
    ):
        return "pure"
    return "CPU"
