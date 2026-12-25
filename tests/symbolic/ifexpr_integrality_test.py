# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A conditional expression of integer arms is integer arithmetic: its predicate is no value of it.

HoistInterstateAssignments folds ICON's ``get_indices`` into ``e = (e_in if jb == endblk else nproma)``; a buffer sized
``e - s + 1`` (LiftScans' mask) was rejected as a non-integral extent.
"""

import dace
from dace import symbolic


# Reproducer: VT canonicalize failed in LiftScans after HoistSymbolAssignments
def test_an_extent_of_conditional_bounds_is_integral():
    sdfg = dace.SDFG("ifexpr_extent")
    for name in ("jb", "endblk", "e_in", "nproma", "s"):
        sdfg.add_symbol(name, dace.int32)
    end = symbolic.pystr_to_symbolic("e_in if jb == endblk else nproma")
    extent = symbolic.pystr_to_symbolic("Max(0, e - s + 1)").subs(symbolic.symbol("e"), end)
    assert symbolic.integral_index_expression(extent)
    sdfg.add_array("mask", [extent], dace.int8, transient=True)


def test_a_conditional_with_a_fractional_arm_is_not_integral():
    assert not symbolic.integral_index_expression(symbolic.pystr_to_symbolic("0.5 if jb == endblk else nproma"))


if __name__ == "__main__":
    test_an_extent_of_conditional_bounds_is_integral()
    test_a_conditional_with_a_fractional_arm_is_not_integral()
