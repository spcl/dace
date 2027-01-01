# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests write-conflict resolution tiling"""

import numpy as np

import dace
from dace.transformation.auto import auto_optimize as aopt

N = dace.symbol("N")


def _runtest(sdfg: dace.SDFG, n: int, add_symbol: bool = True):
    A = np.random.rand(n).astype(np.float32)
    output = np.zeros([1], dtype=np.float32)
    if add_symbol:
        sdfg(A=A, output=output, N=n)
    else:
        sdfg(A=A, output=output)
    assert np.allclose(output, np.sum(A))


def _runtest2d(sdfg: dace.SDFG, n: int, m: int):
    A = np.random.rand(n, m).astype(np.float32)
    output = np.zeros([m], dtype=np.float32)
    sdfg(A=A, output=output, N=n)
    assert np.allclose(output, np.sum(A, axis=0))


def test_shortmap():

    @dace.program
    def sum(A: dace.float32[4], output: dace.float32[1]):
        for i in dace.map[0:4]:
            output += A[i]

    sdfg = sum.to_sdfg()
    aopt.auto_optimize(sdfg, dace.DeviceType.CPU)
    assert "atomic" not in sdfg.generate_code()[0].code
    _runtest(sdfg, 4, False)
    del sdfg


def test_symmap():

    @dace.program
    def sum(A: dace.float32[N], output: dace.float32[1]):
        for i in dace.map[0:N]:
            output += A[i]

    sdfg = sum.to_sdfg()
    aopt.auto_optimize(sdfg, dace.DeviceType.CPU)
    code: str = sdfg.generate_code()[0].code
    assert "reduce(" in code and code.count("atomic") == 1
    _runtest(sdfg, 257)
    del sdfg


def test_libnode():

    @dace.program
    def sum(A: dace.float32[N], output: dace.float32[1]):
        dace.reduce(lambda a, b: a + b, A, output, identity=0)

    sdfg = sum.to_sdfg()
    sdfg.expand_library_nodes()
    aopt.auto_optimize(sdfg, dace.DeviceType.CPU)
    code: str = sdfg.generate_code()[0].code
    assert "reduce(" in code and code.count("atomic") == 1
    _runtest(sdfg, 257)
    del sdfg


def test_block_reduction():

    @dace.program
    def sum(A: dace.float32[N, N], output: dace.float32[N]):
        for i, j in dace.map[0:N, 0:N]:
            output[j] += A[i, j]

    sdfg = sum.to_sdfg()
    aopt.auto_optimize(sdfg, dace.DeviceType.CPU)
    code: str = sdfg.generate_code()[0].code
    if dace.Config.get_bool("optimizer", "autotile_partial_parallelism"):
        assert "reduce(" in code and code.count("atomic") == 0
    _runtest2d(sdfg, 257, 257)
    del sdfg


def test_block_reduction_short():

    @dace.program
    def sum(A: dace.float32[N, 2], output: dace.float32[2]):
        for i, j in dace.map[0:N, 0:2]:
            output[j] += A[i, j]

    sdfg = sum.to_sdfg()
    aopt.auto_optimize(sdfg, dace.DeviceType.CPU, validate_all=True)
    # Only the reduced dimension is tiled
    params = {p for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry) for p in n.map.params}
    assert "tile_i" in params and "tile_j" not in params, params
    code: str = sdfg.generate_code()[0].code
    assert "reduce(" in code and code.count("atomic") == 1
    _runtest2d(sdfg, 257, 2)
    del sdfg


def _is_tiled(sdfg: dace.SDFG) -> bool:
    maps = [n.map for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    return any(step != 1 for m in maps for _, _, step in m.range)


def test_map_in_loop():
    """Maps in loops are tiled as well."""

    @dace.program
    def sum_in_loop(A: dace.float64[N], output: dace.float64[1], T: dace.int64):
        for t in range(T):
            for i in dace.map[0:N]:
                output += A[i] * t

    sdfg = sum_in_loop.to_sdfg(simplify=True)
    aopt.tile_wcrs(sdfg, validate_all=True)
    assert _is_tiled(sdfg)
    A, output = np.random.rand(300), np.zeros(1)
    sdfg(A=A, output=output, T=4, N=300)
    assert np.allclose(output, np.sum(A) * 6)


def test_map_in_branch():
    """Maps in conditional branches are tiled as well."""

    @dace.program
    def sum_in_branch(A: dace.float64[N], output: dace.float64[1], T: dace.int64):
        if T > 3:
            for i in dace.map[0:N]:
                output += A[i]

    sdfg = sum_in_branch.to_sdfg(simplify=True)
    aopt.tile_wcrs(sdfg, validate_all=True)
    assert _is_tiled(sdfg)
    A, output = np.random.rand(300), np.zeros(1)
    sdfg(A=A, output=output, T=3, N=300)
    assert output[0] == 0
    sdfg(A=A, output=output, T=4, N=300)
    assert np.allclose(output, np.sum(A))


def test_partial_parallelism_preference():
    """The preference is respected for entire SDFGs, and not only for single states."""

    @dace.program
    def column_sums(A: dace.float64[N, N], output: dace.float64[N]):
        for i, j in dace.map[0:N, 0:N]:
            output[j] += A[i, j]

    for prefer in (True, False):
        sdfg = column_sums.to_sdfg(simplify=True)
        sdfg.name = f"column_sums_{prefer}"
        aopt.tile_wcrs(sdfg, validate_all=True, prefer_partial_parallelism=prefer)
        assert _is_tiled(sdfg) != prefer
        A, output = np.random.rand(150, 150), np.zeros(150)
        sdfg(A=A, output=output, N=150)
        assert np.allclose(output, np.sum(A, axis=0))


if __name__ == "__main__":
    test_symmap()
    test_shortmap()
    test_libnode()
    test_block_reduction()
    test_block_reduction_short()
    test_map_in_loop()
    test_map_in_branch()
    test_partial_parallelism_preference()
