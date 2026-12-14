# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Equality contract of :class:`dace.ordered.OrderedSet`."""

from ordered_set import OrderedSet as SequenceOrderedSet

from dace.ordered import OrderedSet


def test_two_sets_built_in_different_orders_are_equal():
    assert OrderedSet([1, 2, 3]) == OrderedSet([3, 1, 2])
    assert not (OrderedSet([1, 2, 3]) != OrderedSet([3, 1, 2]))


def test_equality_still_distinguishes_the_members():
    assert OrderedSet([1, 2, 3]) != OrderedSet([1, 2, 4])
    assert OrderedSet([1, 2]) != OrderedSet([1, 2, 3])
    assert OrderedSet([1, 2, 3]) != OrderedSet([1, 2])


def test_an_upstream_ordered_set_compares_the_same_way():
    assert OrderedSet([1, 2, 3]) == SequenceOrderedSet([3, 1, 2])


def test_comparison_against_a_real_sequence_still_reads_order():
    assert OrderedSet([1, 2, 3]) == [1, 2, 3]
    assert OrderedSet([1, 2, 3]) != [3, 1, 2]


def test_iteration_order_is_still_insertion_order():
    assert list(OrderedSet([3, 1, 2])) == [3, 1, 2]
    assert list(OrderedSet([3, 1, 2]) | OrderedSet([4])) == [3, 1, 2, 4]


def test_set_operators_return_ordered_sets_in_insertion_order():
    left, right = OrderedSet([3, 1, 2]), OrderedSet([2, 5, 3])
    for result, expected in (
        (left | right, [3, 1, 2, 5]),
        (left & right, [3, 2]),
        (left - right, [1]),
        (left ^ right, [1, 5]),
        (left.union([9]), [3, 1, 2, 9]),
        (left.intersection(right), [3, 2]),
        (left.difference(right), [1]),
        (left.copy(), [3, 1, 2]),
    ):
        assert type(result) is OrderedSet
        assert list(result) == expected


def test_the_set_stays_unhashable():
    assert OrderedSet.__hash__ is None


def test_two_upstream_sets_keep_their_order_sensitive_equality():
    assert SequenceOrderedSet([1, 2, 3]) != SequenceOrderedSet([3, 1, 2])


if __name__ == "__main__":
    test_two_sets_built_in_different_orders_are_equal()
    test_equality_still_distinguishes_the_members()
    test_an_upstream_ordered_set_compares_the_same_way()
    test_comparison_against_a_real_sequence_still_reads_order()
    test_iteration_order_is_still_insertion_order()
    test_set_operators_return_ordered_sets_in_insertion_order()
    test_the_set_stays_unhashable()
    test_two_upstream_sets_keep_their_order_sensitive_equality()
