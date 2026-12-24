# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Index spellings a valid graph may hold: the passes read or refuse them, and never raise."""

import pytest

from dace import subsets, symbolic
from dace.transformation.passes.analysis.recurrence import classify_subset
from dace.transformation.passes.canonicalize.dependences import parsed_bound
from dace.transformation.passes.canonicalize.reroll_unrolled_loops import assignment_offset
from dace.transformation.passes.loop_fission import per_iter_axes


def approximated_point() -> subsets.Range:
    """The element ``i``, known to the propagation only as ``N``."""
    index = symbolic.SymExpr("i", "N")
    return subsets.Range([(index, index, 1)])


def test_an_approximated_bound_is_read_by_its_exact_form():
    [(begin, *unused)] = approximated_point().ndrange()
    assert parsed_bound(begin) == symbolic.pystr_to_symbolic("i")
    assert per_iter_axes(approximated_point(), "i") == {0}
    axis, offset, *unused = classify_subset(approximated_point(), "i")
    assert (axis, offset) == (0, 0)


@pytest.mark.parametrize(
    "rhs, offset",
    [
        ("b[i + 2]", 2),
        ("i + 1", 1),
        ("b[a[i]]", None),
        ("b[i] < c[i]", None),
        ("b[0, i + 1]", None),
        ("b[i] + c[i + 1]", None),
    ],
)
def test_an_assigned_value_has_an_offset_or_none(rhs, offset):
    assert assignment_offset(rhs, "i") == offset


if __name__ == "__main__":
    test_an_approximated_bound_is_read_by_its_exact_form()
    for case in (
        ("b[i + 2]", 2),
        ("i + 1", 1),
        ("b[a[i]]", None),
        ("b[i] < c[i]", None),
        ("b[0, i + 1]", None),
        ("b[i] + c[i + 1]", None),
    ):
        test_an_assigned_value_has_an_offset_or_none(*case)
