# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The one rule for whether a kernel whose iterations each sum over an inner axis runs a thread or a block per sum.

The threads of a block belong to the kernel's own iterations when there are enough of them. A block serves one sum only
when the sums alone do not fill the device and each has a term for every lane: a stencil's sum over a few neighbours
would leave all but a few lanes of a block per grid point idle. Counts only the run knows version the state on them.
"""

from typing import Any

import sympy

from dace import symbolic
from dace.libraries.standard.block_reduce import BLOCK_COLLECTIVE_THREADS
from dace.sdfg.state import SDFGState
from dace.transformation.passes.gpu_specialization.resident_blocks import DeviceLimits, device_limits
from dace.transformation.passes.loop_specialization import own_local_transients, version_block


def at_least(size: Any, limit: int, facts: symbolic.Facts) -> bool | None:
    """Whether ``size``, a product of extents, reaches ``limit``; ``None`` where only the run knows."""
    if not symbolic.issymbolic(size):
        return bool(size >= limit)
    if all(factor.is_number or symbolic.is_small_extent(factor, facts) for factor in sympy.Mul.make_args(size)):
        return False
    lower, upper = symbolic.numeric_bounds(size)
    if (lower is not None and lower >= limit) or symbolic.provably_le(limit, size, facts):
        return True
    return False if (upper is not None and upper < limit) or symbolic.provably_le(size, limit - 1, facts) else None


def block_per_sum(count: Any, summed: Any, facts: symbolic.Facts, limits: list[DeviceLimits]) -> bool | str:
    """Whether a block for each of ``count`` sums of ``summed`` terms pays. A condition for the run where the sizes do
    not decide it.

    :param limits: The device's limits, asked for here the first time they decide and kept in the list."""
    wide = at_least(summed, BLOCK_COLLECTIVE_THREADS, facts)
    if wide is False:
        return False
    limits[:] = limits or [device_limits()]
    resident = limits[0].resident_threads
    full = at_least(count, resident, facts)
    if full is True:
        return False
    tests = [f"({symbolic.symstr(count)}) < {resident}"] if full is None else []
    tests += [f"({symbolic.symstr(summed)}) >= {BLOCK_COLLECTIVE_THREADS}"] if wide is None else []
    return " and ".join(tests) or True


def version_by_owners(blocks: SDFGState, threads: SDFGState, condition: str) -> None:
    """Run ``blocks``, whose kernels give each sum a block, when ``condition`` holds, else its copy ``threads``."""
    version_block(
        blocks,
        f"{blocks.label}_by_owners",
        (condition, blocks, f"{blocks.label}_block_per_owner"),
        (None, threads, f"{blocks.label}_thread_per_owner"),
    )
    own_local_transients(blocks, [threads])
    blocks.sdfg.root_sdfg.reset_cfg_list()
