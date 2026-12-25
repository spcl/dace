# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""CPF units lower ``range_private`` ScatterReduce scatters to per-thread copies of the rows each thread writes
instead of a whole-array ``reduction(+:f[0:M])`` clause, in plain C that is also C++ (no DaCe runtime header)."""

from unittest import mock

import numpy as np
import pytest

import dace
from dace.codegen.cpf import render as render_sdfg
from dace.transformation.passes.analysis import scatter_privatization
from dace.transformation.passes.gpu_specialization.scatter_reduce_passes import privatize_cpu_scatters
from tests.codegen.cpf.conftest import (
    assert_matches,
    assert_standalone,
    build_standalone,
    call_standalone,
    compile_diagnostics,
)

N = dace.symbol("N")
M = dace.symbol("M")


@dace.program
def element_scatter(f: dace.float64[M], conn: dace.int64[N * 8], v: dace.float64[N, 8]):
    for e in dace.map[0:N]:
        for k in range(8):
            f[conn[e * 8 + k]] += v[e, k]


@dace.program
def element_scatter_steps(
    f: dace.float64[M], g: dace.float64[M], conn: dace.int64[N * 8], v: dace.float64[N, 8], steps: dace.int64
):
    for t in range(steps):
        for e in dace.map[0:N]:
            for k in range(8):
                f[conn[e * 8 + k]] += v[e, k]
        for e in dace.map[0:N]:
            for k in range(8):
                g[conn[e * 8 + k]] += f[conn[e * 8 + k]] * v[e, k]


def render_range_private(
    program, name: str, language: str, range_privatize: bool = True, parallel_if: str | None = None
):
    """``(sdfg, code)`` of ``program`` with its maps parallel and, with ``range_privatize``, range-privatized, as CPU
    specialization leaves them."""
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name = name
    for node, parent in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry):
            node.map.schedule = dace.ScheduleType.CPU_Multicore
            node.map.omp_parallel_if = parallel_if
    if range_privatize:
        # Every array fold takes the copies of only the rows a thread writes
        with mock.patch.object(scatter_privatization, "THREAD_PRIVATE_BYTES", 0):
            assert privatize_cpu_scatters(sdfg)
    rendering = render_sdfg(sdfg, language=language)
    assert_standalone(rendering.code, name, language=language)
    # The lowering adds no warning (unprivatized, the entry's unused extent ``M`` warns, which is not its own)
    if range_privatize:
        assert not compile_diagnostics(rendering.code, name, language=language), rendering.code
    return rendering.sdfg, rendering.code


def hex_mesh(elements: int) -> tuple[np.ndarray, int]:
    """LULESH-like connectivity: element ``e`` of a 1-D strip of hexahedra touches 8 nodes near ``4 * e``."""
    corners = np.array([0, 1, 5, 4, 2, 3, 7, 6])
    conn = (4 * np.arange(elements)[:, None] + corners[None, :]).reshape(-1)
    return conn.astype(np.int64), int(conn.max()) + 1


@pytest.mark.parametrize("language", ["c", "c++"])
def test_a_lulesh_scatter_takes_private_rows_not_a_whole_array_clause(language: str):
    name = f"cpf_rp_scatter_{'c' if language == 'c' else 'cxx'}"
    sdfg, code = render_range_private(element_scatter, name, language)
    assert "reduction(+:f" not in code, code
    assert "f_range_private" in code, code
    assert "dace::" not in code, code
    conn, nodes = hex_mesh(997)
    v = np.random.default_rng(3).random((997, 8))
    f = np.random.default_rng(4).random(nodes)
    expected = f.copy()
    np.add.at(expected, conn, v.reshape(-1))
    call_standalone(
        build_standalone(code, name, language=language), sdfg, {"f": f, "conn": conn, "v": v, "M": nodes, "N": 997}
    )
    assert_matches({"f": expected}, {"f": f}, name)


@pytest.mark.parametrize("language", ["c", "c++"])
def test_an_unprivatized_scatter_takes_atomics_not_a_whole_array_clause(language: str):
    name = f"cpf_rp_atomic_{'c' if language == 'c' else 'cxx'}"
    sdfg, code = render_range_private(element_scatter, name, language, range_privatize=False)
    assert "reduction(+:f" not in code and "_range_private" not in code, code
    assert "#pragma omp atomic update" in code, code
    conn, nodes = hex_mesh(301)
    v = np.random.default_rng(6).random((301, 8))
    f = np.random.default_rng(7).random(nodes)
    expected = f.copy()
    np.add.at(expected, conn, v.reshape(-1))
    call_standalone(
        build_standalone(code, name, language=language), sdfg, {"f": f, "conn": conn, "v": v, "M": nodes, "N": 301}
    )
    assert_matches({"f": expected}, {"f": f}, name)


@pytest.mark.parametrize("language", ["c", "c++"])
def test_two_scatters_of_one_index_in_a_time_loop_take_row_copies(language: str):
    name = f"cpf_rp_steps_{'c' if language == 'c' else 'cxx'}"
    sdfg, code = render_range_private(element_scatter_steps, name, language)
    assert "reduction(+:" not in code, code
    assert "f_range_private" in code and "g_range_private" in code, code
    conn, nodes = hex_mesh(501)
    v = np.random.default_rng(5).random((501, 8))
    f, g = np.zeros(nodes), np.zeros(nodes)
    expected_f, expected_g = f.copy(), g.copy()
    for step in range(3):
        np.add.at(expected_f, conn, v.reshape(-1))
        np.add.at(expected_g, conn, expected_f[conn] * v.reshape(-1))
    call_standalone(
        build_standalone(code, name, language=language),
        sdfg,
        {"f": f, "g": g, "conn": conn, "v": v, "M": nodes, "N": 501, "steps": 3},
    )
    assert_matches({"f": expected_f, "g": expected_g}, {"f": f, "g": g}, name)


@pytest.mark.parametrize("language", ["c", "c++"])
def test_a_serial_scatter_opens_its_team_only_past_the_threshold(language: str):
    name = f"cpf_rp_serial_{'c' if language == 'c' else 'cxx'}"
    sdfg, code = render_range_private(element_scatter_steps, name, language, parallel_if="N >= 256")
    # Below the threshold the team is one thread, which folds into its rows alone. With no capacity for whole copies
    # each scatter takes only row copies: two teams, each with the threshold
    assert code.count("#pragma omp parallel if(") == code.count("#pragma omp parallel") == 2, code
    conn, nodes = hex_mesh(7)
    v = np.random.default_rng(15).random((7, 8))
    f, g = np.zeros(nodes), np.zeros(nodes)
    expected_f, expected_g = f.copy(), g.copy()
    for step in range(3):
        np.add.at(expected_f, conn, v.reshape(-1))
        np.add.at(expected_g, conn, expected_f[conn] * v.reshape(-1))
    call_standalone(
        build_standalone(code, name, language=language),
        sdfg,
        {"f": f, "g": g, "conn": conn, "v": v, "M": nodes, "N": 7, "steps": 3},
    )
    assert_matches({"f": expected_f, "g": expected_g}, {"f": f, "g": g}, name)


if __name__ == "__main__":
    test_a_lulesh_scatter_takes_private_rows_not_a_whole_array_clause("c")
    test_a_lulesh_scatter_takes_private_rows_not_a_whole_array_clause("c++")
    test_an_unprivatized_scatter_takes_atomics_not_a_whole_array_clause("c")
    test_an_unprivatized_scatter_takes_atomics_not_a_whole_array_clause("c++")
    test_two_scatters_of_one_index_in_a_time_loop_take_row_copies("c")
    test_two_scatters_of_one_index_in_a_time_loop_take_row_copies("c++")
    test_a_serial_scatter_opens_its_team_only_past_the_threshold("c")
    test_a_serial_scatter_opens_its_team_only_past_the_threshold("c++")
