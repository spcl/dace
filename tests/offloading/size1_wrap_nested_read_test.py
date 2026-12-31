# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A size-1 kernel never wraps an access node a nested SDFG outside it reads.

The exit of the wrapping map would end the nested SDFG's input path at the map exit, which validation rejects (and
consolidating the exit's edges asserts on). distribution_search's GPU canon hit it through ``__map_fusion_count_c``.
"""

from ordered_set import OrderedSet

import dace
from dace.transformation.passes.offloading.size1_wrappers import (
    convex_pieces,
    remove_all_outer_access_nodes_from_group,
    wrap_region_in_size1_map,
)


def reader_sdfg() -> dace.SDFG:
    inner = dace.SDFG("inner")
    inner.add_array("x", [1], dace.float64)
    inner.add_array("z", [1], dace.float64)
    state = inner.add_state()
    task = state.add_tasklet("copy", {"a"}, {"b"}, "b = a")
    state.add_edge(state.add_read("x"), None, task, "a", dace.Memlet("x[0]"))
    state.add_edge(task, "b", state.add_write("z"), None, dace.Memlet("z[0]"))
    return inner


def test_nested_reader_access_node_stays_outside_the_wrap() -> None:
    sdfg = dace.SDFG("size1_wrap_nested_read")
    for name in ("a", "y", "z"):
        sdfg.add_array(name, [1], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("x", [1], dace.float64, transient=True, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    first = state.add_tasklet("first", {"i"}, {"o"}, "o = i + 1")
    second = state.add_tasklet("second", {"i"}, {"o"}, "o = 2 * i")
    xnode = state.add_access("x")
    nested = state.add_nested_sdfg(reader_sdfg(), {"x"}, {"z"})
    state.add_edge(state.add_read("a"), None, first, "i", dace.Memlet("a[0]"))
    state.add_edge(first, "o", xnode, None, dace.Memlet("x[0]"))
    state.add_edge(xnode, None, second, "i", dace.Memlet("x[0]"))
    state.add_edge(second, "o", state.add_write("y"), None, dace.Memlet("y[0]"))
    state.add_edge(xnode, None, nested, "x", dace.Memlet("x[0]"))
    state.add_edge(nested, "z", state.add_write("z"), None, dace.Memlet("z[0]"))

    region = OrderedSet(
        n for n in state.nodes() if n is not nested and not (isinstance(n, dace.nodes.AccessNode) and n.data == "z")
    )
    remove_all_outer_access_nodes_from_group(state, region)
    assert xnode not in region
    for piece in convex_pieces(state, region):
        wrap_region_in_size1_map(state, piece)
    sdfg.validate()


if __name__ == "__main__":
    test_nested_reader_access_node_stays_outside_the_wrap()
