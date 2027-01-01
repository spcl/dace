# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A test for the MapToForLoop transformation."""

import numpy as np

import dace
from dace.transformation.dataflow import MapExpansion, MapToForLoop


@dace.program
def map2for(A: dace.float64[20, 20, 20]):
    for k in range(1, 19):
        for i, j in dace.map[0:20, 0:20]:
            with dace.tasklet:
                inp << A[i, j, k]
                inp2 << A[i, j, k - 1]
                out >> A[i, j, k + 1]
                out = inp + inp2


def test_map2for_overlap():
    A = np.random.rand(20, 20, 20)
    expected = np.copy(A)
    for k in range(1, 19):
        expected[:, :, k + 1] = expected[:, :, k] + expected[:, :, k - 1]

    sdfg = map2for.to_sdfg()
    assert sdfg.apply_transformations([MapExpansion, MapToForLoop]) == 2
    sdfg(A=A)
    assert np.allclose(A, expected)


def test_dynamic_range():
    """The range is read from elements of an array, whose index may be negative."""

    @dace.program
    def program(row: dace.int64[4], values: dace.float64[6], result: dace.float64[1], index: dace.int64):
        for i in dace.map[row[index - 1] : row[index]]:
            result[0] += values[i]

    row, values = np.array([0, 1, 4, 6]), np.arange(6, dtype=np.float64)
    for index in (1, 2, -1):
        sdfg = program.to_sdfg(simplify=True)
        sdfg.name = f"dynamic_range_{index}".replace("-", "m")
        assert sdfg.apply_transformations(MapToForLoop) == 1
        result = np.zeros(1)
        sdfg(row=row, values=values, result=result, index=index)
        assert result[0] == values[row[index - 1] : row[index]].sum()


if __name__ == "__main__":
    test_map2for_overlap()
    test_dynamic_range()
