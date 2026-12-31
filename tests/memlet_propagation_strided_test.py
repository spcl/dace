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


def test_windows_that_divide_the_map_end_with_it():
    assert propagated("i:i+4", "0:4*N:4", "M") == subsets.Range.from_string("0:4*N")


@pytest.mark.parametrize("size", [1, 9, 12])
@pytest.mark.parametrize("access", ["i:i+4", "i:min(i+4,N)"])
def test_tiles_with_a_symbolic_size(access, size):
    """Full tiles run past ``N``, clipped tiles end at it."""
    subset = propagated(access, "0:N:4", "N")
    subset.replace({"N": size})
    assert elements(subset) == accessed(access.replace("N", str(size)), f"0:{size}:4")


@pytest.mark.parametrize("offset", ["j", "15*j", "20*j"])
def test_nested_strided_windows_keep_an_integer_step(offset):
    """``A[3*i + j:3*i + j + 2]`` over two nested maps had step 3/2."""
    access = f"3*i+{offset}:3*i+{offset}+2"
    array = dace.data.Array(dace.float64, [200])
    inner = propagate_subset([dace.Memlet(data="A", subset=access)], array, ["i"], subsets.Range.from_string("0:5"))
    outer = propagate_subset([inner], array, ["j"], subsets.Range.from_string("0:4")).subset
    assert outer[0][2] == 1
    assert elements(outer) >= set().union(*(accessed(access.replace("j", str(j)), "0:5") for j in range(4)))


@pytest.mark.parametrize("access", ["20-i", "20-2*i", "20-i:22-i", "20-2*i:22-2*i"])
@pytest.mark.parametrize("map_range", ["0:5", "0:7:2", "0:8:3"])
def test_negative_factors_are_covered(access, map_range):
    assert elements(propagated(access, map_range)) >= accessed(access, map_range)


if __name__ == "__main__":
    for strided_range in ("1:6:2", "0:6:2", "0:7:2", "0:9:2"):
        test_strided_windows_are_covered_exactly(strided_range)
    for map_end in (1, 6, 7):
        test_strided_windows_with_a_symbolic_size(map_end)
    test_windows_that_divide_the_map_end_with_it()
    for tile_access in ("i:i+4", "i:min(i+4,N)"):
        for tiled_size in (1, 9, 12):
            test_tiles_with_a_symbolic_size(tile_access, tiled_size)
    for nested_offset in ("j", "15*j", "20*j"):
        test_nested_strided_windows_keep_an_integer_step(nested_offset)
    for mirrored_access in ("20-i", "20-2*i", "20-i:22-i", "20-2*i:22-2*i"):
        for mirrored_range in ("0:5", "0:7:2", "0:8:3"):
            test_negative_factors_are_covered(mirrored_access, mirrored_range)
