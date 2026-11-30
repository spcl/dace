# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""An OpenMP array-section reduction inside a thread team names the accumulator's extent, which the team's outlined
body must take as an argument even though no other statement of the body reads it (``qe_addusxx_g``: ``rhoc[0:nnr]``
in a ``HoistParallelRegion`` team body that did not take ``nnr``)."""

import ctypes

import numpy as np

import dace
from dace.codegen.cpf import render
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.cpu_specialization.hoist_parallel_region import outline
from tests.codegen.cpf.conftest import build_standalone, call_standalone

N = dace.symbol("N", dtype=dace.int64)
M = dace.symbol("M", dtype=dace.int64)
THREADS = 4


@dace.program
def team_scatter(idx: dace.int64[M], x: dace.complex128[M], out: dace.complex128[N]):
    for _ in range(2):
        for j in dace.map[0:M]:
            out[idx[j]] += x[j]


def test_team_body_takes_the_extent_its_reduction_section_names():
    sdfg = team_scatter.to_sdfg(simplify=True)
    sdfg.name = "team_reduction_section"
    sdfg.openmp_array_reductions = True
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry):
            node.map.schedule = dace.ScheduleType.CPU_Multicore
    loop = next(block for block in sdfg.all_control_flow_regions() if isinstance(block, LoopRegion))
    outline(loop, sdfg, set())

    code = render(sdfg, language="c").code
    assert "out[0:N]" in code, code
    library = build_standalone(code, sdfg.name, language="c")
    ctypes.CDLL("libgomp.so.1").omp_set_num_threads(THREADS)
    rng = np.random.default_rng(7)
    n, m = 16, 64
    idx = rng.integers(0, n, m)
    x = rng.random(m) + 1j * rng.random(m)
    out = rng.random(n) + 1j * rng.random(n)
    want = out.copy()
    np.add.at(want, idx, 2 * x)
    call_standalone(library, sdfg, {"idx": idx, "x": x, "out": out, "N": n, "M": m})
    np.testing.assert_allclose(out, want, err_msg=code)


if __name__ == "__main__":
    test_team_body_takes_the_extent_its_reduction_section_names()
