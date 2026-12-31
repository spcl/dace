# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The propagated subset of a strided or tiled access holds every element the map accesses, by brute force."""

import itertools

import pytest
import sympy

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


@pytest.mark.parametrize("access", ["i:i+4", "i:min(i+4,N)", "i:min(N,i+4)", "i:min(i+6,N)"])
@pytest.mark.parametrize("size", [1, 9, 12])
def test_clipped_tiles_end_with_the_map(access, size):
    """Full tiles run past ``N``, clipped tiles end at it."""
    propagated, accessed = image([access], ["i"], "0:N:4", {"N": size})
    assert propagated == accessed


@pytest.mark.parametrize("map_range", ["0:N:4", "0:M:4"])
def test_a_tile_shorter_than_the_step_or_clipped_elsewhere_is_covered(map_range):
    propagated, accessed = image(["i:min(i+2,N)"], ["i"], map_range, {"N": 9, "M": 7})
    assert propagated[0] >= accessed[0]


@pytest.mark.parametrize("offset", ["j", "15*j", "20*j"])
def test_nested_strided_windows_keep_an_integer_step(offset):
    """Reproducer (never remove): A[3*i+j:3*i+j+2] over two nested maps had step 3/2."""
    access = f"3*i+{offset}:3*i+{offset}+2"
    array = dace.data.Array(dace.float64, [LENGTH])
    subset = dace.Memlet(data="A", subset=access)
    for param, map_range in (("i", "0:5"), ("j", "0:4")):
        subset = propagate_subset([subset], array, [param], subsets.Range.from_string(map_range), symbolic.Facts.none())
    accessed = {3 * i + eval(offset, {"j": j}) + k for i in range(5) for j in range(4) for k in range(2)}
    assert subset.subset[0][2] == 1
    assert elements(subset.subset) >= accessed


@pytest.mark.parametrize("access", ["20-i", "20-2*i", "20-i:22-i", "20-2*i:22-2*i"])
@pytest.mark.parametrize("map_range", ["0:5", "0:7:2", "0:8:3"])
def test_negative_factors_are_covered(access, map_range):
    propagated, accessed = image([access], ["i"], map_range, {})
    assert propagated[0] >= accessed[0]


# Reproducer (never remove): a[base + 3] over base = 0:4*N:4 reached a[4*N + 2], as if base took the value 4*N - 1
# (tsvc_2_s31111 with auto_optimize)
@pytest.mark.parametrize(
    "map_range, expected", [("0:4*N:4", "0:4*N"), ("2:4*N + 2:4", "2:4*N + 2"), ("0:4*N + 1:4", "0:4*N + 4")]
)
def test_a_strided_map_ends_at_its_last_iteration(map_range, expected):
    array = dace.data.Array(dace.float64, [symbolic.pystr_to_symbolic("4*N + 8")])
    memlets = [dace.Memlet(data="A", subset=f"i+{offset}") for offset in range(4)]
    out = propagate_subset(memlets, array, ["i"], subsets.Range.from_string(map_range), symbolic.Facts.none())
    assert out.subset == subsets.Range.from_string(expected)


# Reproducer (never remove): the partial last tile of 0:156:32 reached 160, and validation refused the memory engine copy
def test_a_partial_last_tile_ends_at_the_bound():
    memlet = dace.Memlet(data="A", subset="i:i+32")
    array = dace.data.Array(dace.float64, [156])
    out = propagate_subset([memlet], array, ["i"], subsets.Range.from_string("0:156:32"), symbolic.Facts.none())
    assert out.subset == subsets.Range.from_string("0:156")


if __name__ == "__main__":
    test_a_partial_last_tile_ends_at_the_bound()
    test_a_strided_map_ends_at_its_last_iteration("0:4*N:4", "0:4*N")
    test_a_strided_map_ends_at_its_last_iteration("2:4*N + 2:4", "2:4*N + 2")
    test_a_strided_map_ends_at_its_last_iteration("0:4*N + 1:4", "0:4*N + 4")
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
    for tile_access in ("i:i+4", "i:min(i+4,N)", "i:min(N,i+4)", "i:min(i+6,N)"):
        for tiled_size in (1, 9, 12):
            test_clipped_tiles_end_with_the_map(tile_access, tiled_size)
    test_a_tile_shorter_than_the_step_or_clipped_elsewhere_is_covered("0:N:4")
    test_a_tile_shorter_than_the_step_or_clipped_elsewhere_is_covered("0:M:4")
    for nested_offset in ("j", "15*j", "20*j"):
        test_nested_strided_windows_keep_an_integer_step(nested_offset)
    for mirrored_access in ("20-i", "20-2*i", "20-i:22-i", "20-2*i:22-2*i"):
        for mirrored_range in ("0:5", "0:7:2", "0:8:3"):
            test_negative_factors_are_covered(mirrored_access, mirrored_range)


# Reproducer: the end of a block's coarsened tiles kept a floor over a span shorter than the step, and the clipped
# end of its columns became the array's last index beside a symbolic begin, so StageThreadBlockData found no extent
@pytest.mark.parametrize(
    "tile, step, expected",
    [(6, 6, "b:Min(96, b + 6)"), (1024, 2, "b:Min(95, b + 1023) + 1")],
)
def test_the_clipped_tiles_of_one_block_end_where_the_block_does(tile, step, expected):
    b = symbolic.symbol("b")
    facts = symbolic.Facts([symbolic.Relation(symbolic.RelationKind.LE, sympy.Integer(0), b)], frozenset({"b"}))
    rng = subsets.Range([(b, sympy.Min(95, b + tile - 1), step)])
    memlet = dace.Memlet(f"A[c:Min(96, c + {step})]")

    out = propagate_subset([memlet], dace.data.Array(dace.float64, [96]), ["c"], rng, facts)

    assert str(out.subset) == expected
