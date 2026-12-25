# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Split a loop that one GPU thread runs over independent work into a loop per part.

Canonicalization joins loops over the same range. In a kernel each thread runs such a loop alone, and every array it walks
element by element needs a cache line per thread. A block has hundreds of threads, so the lines of all arrays do not fit
the first-level cache together, and a line is loaded again for the next element. Apart, the parts need the cache one after
the other: the two block scans of max_filter over 53 elements took 18.6 ms joined and 13.3 ms apart (RTX 4050).

Only for parts that share no array: a shared one would be walked twice.
"""

from ordered_set import OrderedSet

from dace import SDFG, data, dtypes, subsets, symbolic
from dace.sdfg import nodes
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.state import LoopRegion, SDFGState
from dace.transformation.passes.loop_fission import LoopFission, independent_groups, single_compute_state


def walks_by_element(desc: data.Array, subset: subsets.Subset | None, variable: str) -> bool:
    """Whether ``subset`` is one element of ``desc`` that moves to a neighbour in memory with each step of ``variable``."""
    if not isinstance(subset, subsets.Range) or any(dim[0] != dim[1] for dim in subset.ranges):
        return False
    offset = sum(stride * dim[0] for stride, dim in zip(desc.strides, subset.ranges, strict=True))
    step = {symbol: symbol + 1 for symbol in offset.free_symbols if str(symbol) == variable}
    return bool(step) and symbolic.simplify(offset.subs(step) - offset) in (1, -1)


def walked_arrays(state: SDFGState, group: list[nodes.Node], variable: str) -> OrderedSet[str] | None:
    """The arrays in memory the nodes of ``group`` access, or ``None`` if an access does not walk by element."""
    walked: OrderedSet[str] = OrderedSet()
    for node in group:
        if isinstance(node, nodes.Tasklet):
            continue
        if not isinstance(node, nodes.AccessNode):
            return None
        desc = node.desc(state.sdfg)
        if desc.transient and (isinstance(desc, data.Scalar) or desc.storage == dtypes.StorageType.Register):
            continue
        if type(desc) is not data.Array:
            return None
        accessed = [e.data.get_dst_subset(e, state) for e in state.in_edges(node) if not e.data.is_empty()]
        accessed += [e.data.get_src_subset(e, state) for e in state.out_edges(node) if not e.data.is_empty()]
        if not all(walks_by_element(desc, subset, variable) for subset in accessed):
            return None
        walked.add(node.data)
    return walked


def parts_walk_apart(loop: LoopRegion) -> bool:
    """Whether the independent parts of ``loop`` walk arrays of their own, at least two each."""
    state = single_compute_state(loop)
    if state is None or not loop.loop_variable:
        return False
    groups = independent_groups(state, loop, loop.sdfg)
    if len(groups) < 2:
        return False
    walked = [walked_arrays(state, group, loop.loop_variable) for group in groups]
    if any(arrays is None or len(arrays) < 2 for arrays in walked):
        return False
    return len(OrderedSet().union(*walked)) == sum(len(arrays) for arrays in walked)


def split_thread_loops(sdfg: SDFG) -> int:
    """Split the loops of ``sdfg`` that a single thread of a kernel runs over parts with arrays of their own.

    :returns: the number of loops split."""
    split = 0
    for nested in list(sdfg.all_sdfgs_recursive()):
        node = nested.parent_nsdfg_node
        if node is None or not is_devicelevel_gpu(nested.parent_sdfg, nested.parent, node):
            continue
        for region in list(nested.all_control_flow_regions()):
            if isinstance(region, LoopRegion) and parts_walk_apart(region):
                split += LoopFission.fission(region)
    return split
