# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A Range keeps its hash and its free symbols while its bounds stay the same objects, and follows a bound changed in
place."""

import copy
from unittest import mock

import dace
from dace import subsets, symbolic


def test_equal_ranges_hash_alike_and_an_edited_range_rehashes():
    first = subsets.Range.from_string("i:N, 0:M")
    second = copy.deepcopy(first)
    assert first == second and hash(first) == hash(second)
    before = hash(first)
    first.ranges[0] = (first.ranges[0][0] + 1, first.ranges[0][1], first.ranges[0][2])
    assert hash(first) != before and hash(first) == hash(subsets.Range.from_string("i + 1:N, 0:M"))
    # Same-named symbols with other assumptions compare equal, so they hash alike
    renamed = subsets.Range(
        [(dace.symbol("i", dace.int64, nonnegative=True), dace.symbol("N") - 1, 1), (0, "M - 1", 1)]
    )
    assert renamed == second and hash(renamed) == hash(second)


def test_free_symbols_are_read_once_per_bounds_and_follow_an_edit():
    box = subsets.Range.from_string("i:N, 0:M")
    with mock.patch.object(symbolic, "symlist", autospec=True, side_effect=symbolic.symlist) as read:
        assert box.free_symbols == {"i", "N", "M"}
        first = read.call_count
        box.free_symbols.add("caller's own copy")
        assert box.free_symbols == {"i", "N", "M"} and read.call_count == first
    box.ranges[0] = (dace.symbol("k"), box.ranges[0][1], 1)
    assert box.free_symbols == {"k", "N", "M"}
    box[1] = (0, dace.symbol("K"), 1)
    assert box.free_symbols == {"k", "N", "K"}
    assert copy.deepcopy(box).free_symbols == box.free_symbols


if __name__ == "__main__":
    test_equal_ranges_hash_alike_and_an_edited_range_rehashes()
    test_free_symbols_are_read_once_per_bounds_and_follow_an_edit()
