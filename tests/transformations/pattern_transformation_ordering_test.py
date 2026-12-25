# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pattern transformations are ordered by class name and both matches' node IDs."""

import pytest

from dace.transformation import transformation as xf


class AlphaTransformation(xf.PatternTransformation):
    pass


class BetaTransformation(xf.PatternTransformation):
    pass


def make_match(
    transformation_type: type[xf.PatternTransformation], node_ids: tuple[int, ...]
) -> xf.PatternTransformation:
    match = transformation_type()
    match.setup_match(None, 0, 0, dict(enumerate(node_ids)), 0, override=True)
    return match


def test_same_class_matches_sort_by_both_node_id_sequences():
    matches = [
        make_match(AlphaTransformation, (1, 3)),
        make_match(AlphaTransformation, (1, 2)),
        make_match(AlphaTransformation, (0, 9)),
    ]

    ordered = sorted(matches)

    assert [tuple(match.subgraph.values()) for match in ordered] == [(0, 9), (1, 2), (1, 3)]


BOUNDARY_CASES = [
    ((1,), (1, 2), True, False),
    ((1, 2), (1,), False, True),
    ((1, 2), (1, 2), False, False),
    ((), (), True, True),
    ((), (1,), True, False),
    ((1,), (), False, True),
]


@pytest.mark.parametrize("self_ids, other_ids, expected, reverse_expected", BOUNDARY_CASES)
def test_same_class_prefix_equality_and_empty_boundaries_are_preserved(
    self_ids: tuple[int, ...], other_ids: tuple[int, ...], expected: bool, reverse_expected: bool
):
    sut = make_match(AlphaTransformation, self_ids)
    other = make_match(AlphaTransformation, other_ids)

    assert (sut < other, other < sut) == (expected, reverse_expected)


def test_different_classes_keep_class_name_precedence_over_node_ids():
    sut = make_match(AlphaTransformation, (99,))
    other = make_match(BetaTransformation, (0,))

    assert (sut < other, other < sut) == (True, False)


if __name__ == "__main__":
    test_same_class_matches_sort_by_both_node_id_sequences()
    for boundary_case in BOUNDARY_CASES:
        test_same_class_prefix_equality_and_empty_boundaries_are_preserved(*boundary_case)
    test_different_classes_keep_class_name_precedence_over_node_ids()
