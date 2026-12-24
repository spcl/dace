# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A scatter folded into a copy per thread inside a thread team sizes the copy by the accumulator's extent, which the
team's outlined body must take as an argument even though no other statement of the body reads it (``qe_addusxx_g``:
``rhoc[0:nnr]`` in a ``HoistParallelRegion`` team body that did not take ``nnr``)."""

import ctypes
from unittest import mock

import numpy as np

import dace
from dace.codegen.cpf import render
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.analysis import scatter_privatization
from dace.transformation.passes.cpu_specialization.hoist_parallel_region import outline
from dace.transformation.passes.gpu_specialization.scatter_reduce_passes import privatize_cpu_scatters
from tests.codegen.cpf.conftest import build_standalone, call_standalone

N = dace.symbol("N", dtype=dace.int64)
M = dace.symbol("M", dtype=dace.int64)
THREADS = 4


@dace.program
def team_scatter(idx: dace.int64[M], x: dace.complex128[M], out: dace.complex128[N]):
    for _ in range(2):
        for j in dace.map[0:M]:
            out[idx[j]] += x[j]


def test_team_body_takes_the_extent_its_copy_per_thread_names():
    sdfg = team_scatter.to_sdfg(simplify=True)
    sdfg.name = "team_reduction_section"
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry):
            node.map.schedule = dace.ScheduleType.CPU_Multicore
    # As CPU specialization orders them: the copies first, then the team around the loop
    assert privatize_cpu_scatters(sdfg) == 1
    loop = next(block for block in sdfg.all_control_flow_regions() if isinstance(block, LoopRegion))
    outline(loop, sdfg, set())

    code = render(sdfg, language="c").code
    assert "out_thread_private" in code, code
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


@dace.program
def repeated_scatter(idx: dace.int64[M], x: dace.float64[M], out: dace.float64[N]):
    for _ in range(20):
        for j in dace.map[0:M]:
            out[idx[j]] += x[j]


def joined_team_program(name: str):
    """``repeated_scatter`` with range-private copies, its team joined to one around the loop over the repetitions."""
    sdfg = repeated_scatter.to_sdfg(simplify=True)
    sdfg.name = name
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry):
            node.map.schedule = dace.ScheduleType.CPU_Multicore
    with mock.patch.object(scatter_privatization, "THREAD_PRIVATE_BYTES", 0):
        assert privatize_cpu_scatters(sdfg) == 1
    outline(next(block for block in sdfg.all_control_flow_regions() if isinstance(block, LoopRegion)), sdfg, set())
    assert any("_range_private" in array for _, array, _ in sdfg.arrays_recursive())
    return sdfg.compile()


def wrong_runs(program, repetitions: int) -> int:
    """How many runs lose an update. The first half of the iterations hits four elements, so its threads copy them, and the
    second half those four and many others, so its threads fold into them with atomics at the same time."""
    rng, wrong = np.random.default_rng(20261224), 0
    n, m = 60000, 4096
    for repetition in range(repetitions):
        ctypes.CDLL("libgomp.so.1").omp_set_num_threads((1, 2, 4, 8, 37)[repetition % 5])
        idx = np.where((np.arange(m) < m // 2) | (np.arange(m) % 2 == 0), rng.integers(0, 4, m), rng.integers(0, n, m))
        x, out = rng.integers(1, 100, m).astype(np.float64), np.zeros(n)
        want = np.zeros(n)
        np.add.at(want, idx, 20 * x)
        program(idx=idx, x=x, out=out, N=n, M=m)
        wrong += not np.array_equal(out, want)
    return wrong


def test_copies_and_atomics_of_a_joined_team_lose_no_update():
    """Reproducer (CI on ac6a61b007): a team joined to an outer one gets a barrier by hand, and no loop in it then has its
    own. The plain adds of the copies relied on the one behind the fold."""
    assert wrong_runs(joined_team_program("joined_team_scatter"), 200) == 0


if __name__ == "__main__":
    test_team_body_takes_the_extent_its_copy_per_thread_names()
    test_copies_and_atomics_of_a_joined_team_lose_no_update()
