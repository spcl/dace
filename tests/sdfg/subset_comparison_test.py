# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests comparisons of subsets with integers and symbols, replacing symbols in memlets, and dictionaries of memlets."""

import itertools

import pytest

import dace
from dace import subsets, symbolic
from dace.sdfg.memlet_utils import MemletDict


@pytest.mark.parametrize("symbolic_positive", (False, True))
def test_covers_and_intersects_of_integer_ranges(symbolic_positive: bool):
    ranges = [(begin, end) for begin in range(4) for end in range(begin, 4)]
    with dace.config.set_temporary("optimizer", "symbolic_positive", value=symbolic_positive):
        for (a, b), (c, d) in itertools.product(ranges, ranges):
            first, second = subsets.Range([(0, 5, 1), (a, b, 1)]), subsets.Range([(0, 5, 1), (c, d, 1)])
            covered = set(range(c, d + 1)) <= set(range(a, b + 1))
            assert first.covers(second) == covered
            assert first.covers_precise(second) == covered
            assert subsets.intersects(first, second) == bool(set(range(c, d + 1)) & set(range(a, b + 1)))


@pytest.mark.parametrize("symbolic_positive", (False, True))
def test_covers_of_symbolic_ranges(symbolic_positive: bool):
    with dace.config.set_temporary("optimizer", "symbolic_positive", value=symbolic_positive):
        whole = subsets.Range.from_string("0:N, 0:M")
        assert whole.covers(subsets.Range.from_string("0:N, 0:M"))
        assert whole.covers_precise(subsets.Range.from_string("0:N, 0:M"))
        assert not whole.covers(subsets.Range.from_string("0:N, -1:M"))
        assert not whole.covers(subsets.Range.from_string("0:N + 1, 0:M"))
        assert not subsets.Range.from_string("0:N, 2").covers(whole)
        assert whole.covers(subsets.Range.from_string("0:N - 1, 0:M"))
    assert subsets.intersects(subsets.Range.from_string("0:N, 2"), subsets.Range.from_string("0:N, 3")) is False
    assert subsets.intersects(subsets.Range.from_string("i"), subsets.Range.from_string("j")) is None


def test_steps_are_compared():
    assert not subsets.Range([(0, 8, 2)]).covers_precise(subsets.Range([(0, 8, 1)]))
    assert subsets.Range([(0, 8, 2)]).covers_precise(subsets.Range([(0, 8, 4)]))


def test_replace_swaps_symbols_and_ignores_others():
    memlet = dace.Memlet("A[i:j, k]", volume=symbolic.pystr_to_symbolic("j - i"))
    memlet.replace({"i": "j", "j": "i", "unused": "other", "k": "k"})
    assert str(memlet.subset) == "j:i, k"
    assert str(memlet.volume) == "i - j"


def test_replace_names_in_functions_and_other_subset():
    memlet = dace.Memlet(data="A", subset="B[i]", other_subset="n + m")
    memlet.replace({"i": "2*n", "n": "p"})
    assert str(memlet.subset) == "B[2*n]"
    assert str(memlet.other_subset) in ("m + p", "p + m")


def test_replace_in_subset_union():
    union = subsets.SubsetUnion([subsets.Range.from_string("i"), subsets.Range.from_string("0:N")])
    assert union.substitutable_names() == {"i", "N"}
    memlet = dace.Memlet("A[0]")
    memlet.subset = union
    memlet.replace({"N": "M"})
    assert [str(subset) for subset in memlet.subset.subset_list] == ["i", "0:M"]


def test_memlet_dictionary():
    accesses: MemletDict[list[int]] = MemletDict()
    assert accesses.get(dace.Memlet("A[0:5]")) is None
    assert accesses.get(dace.Memlet("A[0:5]"), ()) == ()
    accesses.setdefault(dace.Memlet("A[0:5]"), []).append(1)
    accesses.setdefault(dace.Memlet("A[2]"), []).append(2)
    accesses.setdefault(dace.Memlet("A[7]"), []).append(3)
    assert accesses.get(dace.Memlet("A[3]")) == [1, 2]
    assert accesses[dace.Memlet("A[7]")] == [3]
    assert accesses.get(dace.Memlet("B[3]")) is None
    assert accesses.get(dace.Memlet("A[i]")) == [1, 2]  # May intersect


if __name__ == "__main__":
    for positive in (False, True):
        test_covers_and_intersects_of_integer_ranges(positive)
        test_covers_of_symbolic_ranges(positive)
    test_steps_are_compared()
    test_replace_swaps_symbols_and_ignores_others()
    test_replace_names_in_functions_and_other_subset()
    test_replace_in_subset_union()
    test_memlet_dictionary()
