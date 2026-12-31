# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A red-black half-sweep (``if (i + j) % 2 == c: u[i, j] = f(u[i +- 1, j], u[i, j +- 1])``) is parallel in both
``i`` and ``j``: a neighbour has the other parity, so no iteration reads what another one writes. LoopToMap's guarded
solver check took only one-dimensional subsets and only the read's guard, so both loops stayed sequential (bench
``rb_sor``). Once they were maps, MoveLoopIntoMap hoisted them out of the time loop, so each point ran every sweep
alone: the point write ``u[i + 1, j + 1]`` behind the nested SDFG hid its neighbour reads from the lane check."""

import numpy as np

import dace
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion, SDFGState
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N", dtype=dace.int64)
TSTEPS = dace.symbol("TSTEPS", dtype=dace.int64)


@dace.program
def red_black(u: dace.float64[N, N], f: dace.float64[N, N], omega: dace.float64):
    for t in range(TSTEPS):
        for i in range(1, N - 1):
            for j in range(1, N - 1):
                if (i + j) % 2 == 0:
                    g = (u[i - 1, j] + u[i + 1, j] + u[i, j - 1] + u[i, j + 1] + f[i, j]) / 4.0
                    u[i, j] = (1.0 - omega) * u[i, j] + omega * g
        for i in range(1, N - 1):
            for j in range(1, N - 1):
                if (i + j) % 2 == 1:
                    g = (u[i - 1, j] + u[i + 1, j] + u[i, j - 1] + u[i, j + 1] + f[i, j]) / 4.0
                    u[i, j] = (1.0 - omega) * u[i, j] + omega * g


def reference(u: np.ndarray, f: np.ndarray, omega: float, steps: int) -> None:
    n = u.shape[0]
    for step in range(steps):
        for color in (0, 1):
            for i in range(1, n - 1):
                for j in range(1, n - 1):
                    if (i + j) % 2 == color:
                        g = (u[i - 1, j] + u[i + 1, j] + u[i, j - 1] + u[i, j + 1] + f[i, j]) / 4.0
                        u[i, j] = (1.0 - omega) * u[i, j] + omega * g


def test_red_black_half_sweeps_are_two_dimensional_maps_inside_the_time_loop():
    sdfg = red_black.to_sdfg(simplify=True)
    canonicalize(sdfg, validate_all=False)

    top_loops = [b for b in sdfg.nodes() if isinstance(b, LoopRegion)]
    assert len(top_loops) == 1, "the time loop must stay sequential and outermost"
    maps = [n for n, _ in top_loops[0].all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    assert len(maps) == 2 and all(len(m.map.params) == 2 for m in maps), [m.map.label for m in maps]
    top_states = [b for b in sdfg.nodes() if isinstance(b, SDFGState)]
    assert not any(isinstance(n, nodes.MapEntry) for s in top_states for n in s.nodes()), "a map left the time loop"

    rng = np.random.default_rng(0)
    u0, f = rng.random((12, 12)), rng.random((12, 12))
    expected, got = u0.copy(), u0.copy()
    reference(expected, f, 1.5, 3)
    sdfg(u=got, f=f, omega=1.5, N=12, TSTEPS=3)
    assert np.allclose(got, expected, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    test_red_black_half_sweeps_are_two_dimensional_maps_inside_the_time_loop()
