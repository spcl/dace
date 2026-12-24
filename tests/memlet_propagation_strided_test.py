# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The propagated subset of a strided or tiled access holds every element the map accesses, by brute force."""

import itertools

import pytest

import dace
from dace import subsets, symbolic
from dace.sdfg.propagation import propagate_subset

LENGTH = 200


def elements(dimension: subsets.Range) -> set[int]:
    """The indices of a one-dimensional subset with constant bounds."""
    begin, end, step = map(int, dimension[0])
    tile = int(dimension.tile_sizes[0])
    return {start + k for start in range(begin, end - tile + 2, step) for k in range(tile)}


def image(
    accesses: list[str], params: list[str], map_range: str, values: dict[str, int]
) -> tuple[list[set], list[set]]:
    """Per dimension of ``accesses``: the elements of the propagated subset and those the iterations access."""
    space = subsets.Range.from_string(map_range)
    array = dace.data.Array(dace.float64, [LENGTH] * len(accesses))
    memlet = dace.Memlet(data="A", subset=subsets.Range.from_string(", ".join(accesses)))
    result = propagate_subset([memlet], array, params, space, symbolic.Facts((), frozenset(values))).subset

    def at(subset: subsets.Range, names: dict[str, int]) -> list[set]:
        dimensions = []
        for bounds, tile in zip(subset.ndrange(), subset.tile_sizes):
            dimension = subsets.Range([(*bounds, tile)])
            dimension.replace(names)
            dimensions.append(elements(dimension))
        return dimensions

    accessed = [set() for _ in accesses]
    for point in itertools.product(*at(space, values)):
        for seen, touched in zip(accessed, at(memlet.subset, values | dict(zip(params, point)))):
            seen |= touched
    return at(result, values), accessed


STRIDED_WINDOWS = [
    ("i:i+2", "1:6:2", {}),
    ("i:i+2", "0:6:2", {}),
    ("i:i+3", "0:8:3", {}),
    ("i:i+5", "0:9:3", {}),
    ("i+4:i+7", "0:8:3", {}),
    ("60-i:60-i+2", "1:6:2", {}),
    ("i:i+2", "0:N:2", {"N": 7}),
    ("i:i+2", "0:N:2", {"N": 8}),
    ("i:i+2", "R:N:2", {"R": 1, "N": 6}),
    ("i:i+2", "1:N:2", {"N": 1}),
    ("i:i+S", "1:N:S", {"S": 3, "N": 9}),
    ("i:i+S", "1:N:S", {"S": 3, "N": 10}),
]


@pytest.mark.parametrize("access,map_range,values", STRIDED_WINDOWS)
def test_a_window_moved_by_a_strided_map_is_covered_exactly(access, map_range, values):
    """Reproducer (never remove): over 1:6:2, A[i:i+2] propagated to A[1:6], but the last iteration accesses A[6]."""
    propagated, accessed = image([access], ["i"], map_range, values)
    assert propagated == accessed


@pytest.mark.parametrize("access,map_range", [("i:i+2", "0:9:3"), ("2*i:2*i+2", "0:5:2")])
def test_windows_with_gaps_propagate_to_their_bounds(access, map_range):
    propagated, accessed = image([access], ["i"], map_range, {})
    assert propagated[0] == set(range(min(accessed[0]), max(accessed[0]) + 1))


@pytest.mark.parametrize(
    "size,window,map_range",
    [
        ("M", "W", "0:W*N:W"),
        ("M", "4", "0:4*N:4"),
        ("M", "4", "0:4*(N//4):4"),
        ("M", "4", "N:N+8:4"),
        ("N", "W", "0:N:W"),
    ],
)
def test_the_end_of_the_map_stays_the_end_of_the_subset(size, window, map_range):
    """The windows divide the map, or the array ends where the map does: no rounded length enters the subset."""
    array = dace.data.Array(dace.float64, [dace.symbol(size)])
    space = subsets.Range.from_string(map_range)
    facts = symbolic.Facts((), frozenset({"M", "N", "W"}))
    result = propagate_subset([dace.Memlet(f"A[i:i+{window}]")], array, ["i"], space, facts).subset
    assert result == subsets.Range([(space[0][0], space[0][1], 1)])


@pytest.mark.parametrize("access", ["i:i+6:4:2", "3*i:3*i+6:4:2", "60-i:60-i+6:4:2"])
@pytest.mark.parametrize("map_range,values", [("0:5", {}), ("3:N", {"N": 5}), ("0:N", {"N": 9})])
def test_shifted_tiles_are_covered(access, map_range, values):
    """Reproducer (never remove): the step became the tile step over the length of the map, 0 or a fraction."""
    propagated, accessed = image([access], ["i"], map_range, values)
    assert propagated[0] >= accessed[0]


def test_every_dimension_covers_its_window():
    propagated, accessed = image(["i:i+2", "60-j:60-j+3", "j:j+3"], ["i", "j"], "1:6:2, 0:N:3", {"N": 7})
    assert propagated == accessed


if __name__ == "__main__":
    for case in STRIDED_WINDOWS:
        test_a_window_moved_by_a_strided_map_is_covered_exactly(*case)
    test_windows_with_gaps_propagate_to_their_bounds("i:i+2", "0:9:3")
    test_windows_with_gaps_propagate_to_their_bounds("2*i:2*i+2", "0:5:2")
    test_the_end_of_the_map_stays_the_end_of_the_subset("M", "W", "0:W*N:W")
    test_the_end_of_the_map_stays_the_end_of_the_subset("M", "4", "0:4*N:4")
    test_the_end_of_the_map_stays_the_end_of_the_subset("M", "4", "0:4*(N//4):4")
    test_the_end_of_the_map_stays_the_end_of_the_subset("M", "4", "N:N+8:4")
    test_the_end_of_the_map_stays_the_end_of_the_subset("N", "W", "0:N:W")
    for tiled_access in ("i:i+6:4:2", "3*i:3*i+6:4:2", "60-i:60-i+6:4:2"):
        for tiled_map in (("0:5", {}), ("3:N", {"N": 5}), ("0:N", {"N": 9})):
            test_shifted_tiles_are_covered(tiled_access, *tiled_map)
    test_every_dimension_covers_its_window()
