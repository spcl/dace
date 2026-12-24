# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Propagated subsets of strided and tiled accesses hold every element the map accesses."""

import pytest

import dace
from dace import subsets, symbolic
from dace.sdfg.propagation import propagate_subset


def elements(subset: subsets.Range) -> set[int]:
    """The indices of a one-dimensional subset with constant bounds."""
    begin, end, step = map(int, subset[0])
    tile = int(subset.tile_sizes[0])
    return {start + offset for start in range(begin, end - tile + 2, step) for offset in range(tile)}


def propagated(access: str, map_range: str, size: int | str = 200) -> subsets.Range:
    array = dace.data.Array(dace.float64, [dace.symbol(size) if isinstance(size, str) else size])
    memlet = dace.Memlet(data="A", subset=access)
    facts = symbolic.Facts((), frozenset({"M", "N"}))
    return propagate_subset([memlet], array, ["i"], subsets.Range.from_string(map_range), facts).subset


def accessed(access: str, map_range: str) -> set[int]:
    result = set()
    for i in elements(subsets.Range.from_string(map_range)):
        window = subsets.Range.from_string(access)
        window.replace({"i": i})
        result |= elements(window)
    return result


@pytest.mark.parametrize("map_range", ["1:6:2", "0:6:2", "0:7:2", "0:9:2"])
def test_strided_windows_are_covered_exactly(map_range):
    assert elements(propagated("i:i+2", map_range)) == accessed("i:i+2", map_range)


@pytest.mark.parametrize("size", [1, 6, 7])
def test_strided_windows_with_a_symbolic_size(size):
    subset = propagated("i:i+2", "1:N:2")
    subset.replace({"N": size})
    assert elements(subset) == accessed("i:i+2", f"1:{size}:2")


@pytest.mark.parametrize("map_range,size", [("0:4*N:4", "M"), ("0:N:4", "N")])
def test_the_end_of_the_map_stays_the_end_of_the_subset(map_range, size):
    begin, end, _ = subsets.Range.from_string(map_range)[0]
    assert propagated("i:i+4", map_range, size) == subsets.Range([(begin, end, 1)])


@pytest.mark.parametrize("access", ["i:i+6:4:2", "3*i:3*i+6:4:2"])
def test_shifted_tiles_are_covered(access):
    assert elements(propagated(access, "0:5")) >= accessed(access, "0:5")


if __name__ == "__main__":
    for strided_range in ("1:6:2", "0:6:2", "0:7:2", "0:9:2"):
        test_strided_windows_are_covered_exactly(strided_range)
    for map_end in (1, 6, 7):
        test_strided_windows_with_a_symbolic_size(map_end)
    test_the_end_of_the_map_stays_the_end_of_the_subset("0:4*N:4", "M")
    test_the_end_of_the_map_stays_the_end_of_the_subset("0:N:4", "N")
    for tiled_access in ("i:i+6:4:2", "3*i:3*i+6:4:2"):
        test_shifted_tiles_are_covered(tiled_access)
