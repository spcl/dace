# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
import numpy
import pytest

import dace
from dace.sdfg import nodes
from dace.sdfg.utils import consolidate_edges
from dace.transformation.dataflow import MapCollapse


@dace.program
def tocollapse(A: dace.float64[3, 3], B: dace.float64[2, 2]):
    for i in dace.map[0:2]:
        for j in dace.map[0:2]:
            with dace.tasklet:
                a1 << A[i, j]
                a2 << A[i + 1, j]
                a3 << A[i, j + 1]
                a4 << A[i + 1, j + 1]
                b >> B[i, j]
                b = a1 + a2 + a3 + a4


@dace.program
def memset_map(A: dace.float64[5, 5, 5]):
    for i in dace.map[0:5]:
        for j in dace.map[0:5]:
            for k in dace.map[0:5]:
                A[i, j, k] = 0.0


def test_mapcollapse_tree():
    sdfg: dace.SDFG = tocollapse.to_sdfg()
    sdfg.simplify()
    sdfg.validate()
    assert sdfg.apply_transformations(MapCollapse) == 1
    sdfg.validate()


def test_mapcollapse_consolidated():
    sdfg: dace.SDFG = tocollapse.to_sdfg()
    sdfg.simplify()
    consolidate_edges(sdfg)
    sdfg.validate()
    assert sdfg.apply_transformations(MapCollapse) == 1
    sdfg.validate()


def test_mapcollapse_dep_edges():
    sdfg: dace.SDFG = memset_map.to_sdfg()
    sdfg.simplify()
    sdfg.validate()
    sdfg.apply_transformations_repeated(MapCollapse)

    maps = {n for n, g in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)}
    assert len(maps) == 1
    map_entry = maps.pop()
    assert map_entry.map.range == dace.subsets.Range([(0, 4, 1), (0, 4, 1), (0, 4, 1)]), (
        f"Excepted 3 ranges all with range 0:5:1, got {map_entry.map.range}"
    )
    assert map_entry.map.params == ["i", "j", "k"]
    sdfg.validate()


rows = dace.symbol("rows")
columns = dace.symbol("columns")
entries = dace.symbol("entries")


@dace.program
def weigh_rows(
    out: dace.float64[rows, columns, entries], offsets: dace.int32[rows + 1], weights: dace.float64[columns]
):
    for i in dace.map[0:rows:1]:
        for j in dace.map[0:columns:1]:
            for k in dace.map[offsets[i] : offsets[i + 1] : 1]:
                out[i, j, k] = weights[j] * (i + 1)


@dace.program
def weigh_row_tails(
    out: dace.float64[rows, columns, entries], offsets: dace.int32[rows + 1], weights: dace.float64[columns]
):
    for i in dace.map[0:rows:1]:
        for j in dace.map[0:columns:1]:
            for k in dace.map[offsets[i + 1] : entries : 1]:
                out[i, j, k] = weights[j] * (i + 1) + offsets[i]


@pytest.mark.parametrize("program", [weigh_rows, weigh_row_tails])
def test_mapcollapse_inner_range_from_array(program):
    """
    The range of the inner map is read from an array that passes through the outer map: twice through the same
    connector, or once next to a read of the same array in the body. The merged map reads each value itself.
    """

    def run(sdfg: dace.SDFG) -> numpy.ndarray:
        out = numpy.zeros((4, 3, 9))
        offsets = numpy.array([0, 2, 2, 5, 9], dtype=numpy.int32)
        weights = numpy.array([1.0, 10.0, 100.0])
        sdfg(out=out, offsets=offsets, weights=weights, rows=4, columns=3, entries=9)
        return out

    reference = run(program.to_sdfg(simplify=True))

    sdfg = program.to_sdfg(simplify=True)
    sdfg.name = program.name + "_collapsed"
    state = next(iter(sdfg.states()))
    entry_of = {node.map.params[0]: node for node in state.nodes() if isinstance(node, nodes.MapEntry)}
    merged_entry, _ = MapCollapse.apply_to(sdfg, outer_map_entry=entry_of["j"], inner_map_entry=entry_of["k"])
    assert merged_entry.map.params == ["j", "k"]
    sdfg.validate()
    assert numpy.allclose(run(sdfg), reference)


if __name__ == "__main__":
    test_mapcollapse_tree()
    test_mapcollapse_consolidated()
    test_mapcollapse_dep_edges()
    test_mapcollapse_inner_range_from_array(weigh_rows)
    test_mapcollapse_inner_range_from_array(weigh_row_tails)
