# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Duplicate reads share a scalar copy only when nothing else in the state writes that scalar."""

import dace
from dace.transformation.passes.canonicalize.common_subexpressions import copied_scalar


# Reproducer (never remove): a reader was redirected to a scalar a later node of the state overwrites.
def test_a_scalar_written_twice_in_the_state_is_no_shared_copy():
    sdfg = dace.SDFG("scalar_written_twice")
    sdfg.add_array("a", [1], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state()
    copy = state.add_tasklet("copy", {"x"}, {"o"}, "o = x")
    state.add_edge(state.add_read("a"), None, copy, "x", dace.Memlet("a[0]"))
    first = state.add_access("s")
    state.add_edge(copy, "o", first, None, dace.Memlet("s[0]"))
    (read,) = state.in_edges(copy)
    assert copied_scalar(sdfg, state, read) is first
    other = state.add_tasklet("other", {}, {"o"}, "o = 100")
    second = state.add_access("s")
    state.add_edge(other, "o", second, None, dace.Memlet("s[0]"))
    state.add_nedge(first, other, dace.Memlet())
    assert copied_scalar(sdfg, state, read) is None


if __name__ == "__main__":
    test_a_scalar_written_twice_in_the_state_is_no_shared_copy()
