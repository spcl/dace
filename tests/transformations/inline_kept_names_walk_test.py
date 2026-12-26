# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An inlining whose caller keeps the names of the SDFG does not walk it for the names scopes bind."""

from unittest import mock

import pytest

import dace
from dace.sdfg import sdfg as sdfg_module
from dace.transformation.interstate import multistate_inline


def nest_that_assigns_a_symbol() -> tuple[dace.SDFG, dace.SDFGState, dace.nodes.NestedSDFG]:
    inner = dace.SDFG("inner")
    inner.add_symbol("k", dace.int64)
    inner.add_array("y", [4], dace.float64)
    first = inner.add_state(is_start_block=True)
    second = inner.add_state()
    inner.add_edge(first, second, dace.InterstateEdge(assignments={"k": "2"}))
    tasklet = second.add_tasklet("one", {}, {"out"}, "out = 1.0")
    second.add_edge(tasklet, "out", second.add_write("y"), None, dace.Memlet("y[k]"))
    outer = dace.SDFG("outer")
    outer.add_array("B", [4], dace.float64)
    state = outer.add_state()
    nest = state.add_nested_sdfg(inner, set(), {"y"})
    state.add_edge(nest, "y", state.add_write("B"), None, dace.Memlet("B[0:4]"))
    return outer, state, nest


def inline_keeping_names(sdfg: dace.SDFG, state: dace.SDFGState, nest: dace.nodes.NestedSDFG) -> None:
    inline = multistate_inline.InlineMultistateSDFG()
    match = {multistate_inline.InlineMultistateSDFG.nested_sdfg: state.node_id(nest)}
    inline.setup_match(sdfg, sdfg.cfg_id, sdfg.node_id(state), match, 0)
    assert inline.can_be_applied(state, 0, sdfg)
    inline.names = multistate_inline.OuterNames(sdfg)
    inline.apply(state, sdfg)


def test_kept_names_spare_the_walk():
    sdfg, state, nest = nest_that_assigns_a_symbol()
    collect = multistate_inline.scope_bound_names

    def of_the_nest_only(walked: dace.SDFG):
        assert walked is not sdfg, "walked the outer SDFG for scope-bound names"
        return collect(walked)

    refused = AssertionError("walked the SDFG for one scope-bound name")
    with mock.patch.object(sdfg_module, "is_scope_bound_name", autospec=True, side_effect=refused):
        with mock.patch.object(multistate_inline, "scope_bound_names", autospec=True, side_effect=of_the_nest_only):
            inline_keeping_names(sdfg, state, nest)
    assert "k" in sdfg.symbols
    sdfg.validate()


def test_a_scope_bound_name_is_still_refused():
    sdfg = dace.SDFG("bound")
    with pytest.raises(dace.sdfg.sdfg.NameCollisionError):
        sdfg.add_symbol("i", dace.int64, scope_bound={"i"})


if __name__ == "__main__":
    test_kept_names_spare_the_walk()
    test_a_scope_bound_name_is_still_refused()
