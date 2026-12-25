# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A chain whose map writes a transient whole, not at its own iteration's element, is not fused."""

from ordered_set import OrderedSet

import dace
from dace.transformation.passes.cpu_specialization.fuse_iteration_chains import FuseIterationChains, element_marks

N = dace.symbol("N", dtype=dace.int64, positive=True)


def whole_write_chain() -> dace.SDFG:
    sdfg = dace.SDFG("whole_write_chain")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("out", [N], dace.float64)
    sdfg.add_transient("t", [N], dace.float64)
    sdfg.add_transient("w", [N], dace.float64)
    first = sdfg.add_state(is_start_block=True)
    first.add_mapped_tasklet(
        "p", {"i": "0:N"}, {"x": dace.Memlet("a[i]")}, "y = x", {"y": dace.Memlet("t[i]")}, external_edges=True
    )
    second = sdfg.add_state_after(first)
    second.add_mapped_tasklet(
        "q", {"i": "0:N"}, {}, "y = 1.0", {"y": dace.Memlet("w[0:N]", dynamic=True)}, external_edges=True
    )
    third = sdfg.add_state_after(second)
    third.add_mapped_tasklet(
        "r",
        {"i": "0:N"},
        {"x": dace.Memlet("t[i]"), "z": dace.Memlet("w[i]")},
        "y = x + z",
        {"y": dace.Memlet("out[i]")},
        external_edges=True,
    )
    return sdfg


def test_whole_write_has_no_element_mark():
    local = OrderedSet(["w"])
    assert element_marks([("w", None, True), ("w", (0, "0"), False)], local) is None


def test_whole_write_chain_is_not_fused():
    sdfg = whole_write_chain()
    sdfg.validate()
    assert FuseIterationChains().apply_pass(sdfg, {}) is None


if __name__ == "__main__":
    test_whole_write_has_no_element_mark()
    test_whole_write_chain_is_not_fused()
