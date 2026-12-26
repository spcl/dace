# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``UnrollStraightLineMaps`` and ``SplitConstantIndexedBuffers(scopes=True)``: a pair loop's three-coordinate
accumulator becomes three scalars, and the loop over pairs takes ``simd reduction``."""

import numpy as np

import dace
from dace.codegen.cpf import render
from dace.sdfg import nodes
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.cpu_specialization.unroll_straight_line_maps import UnrollStraightLineMaps
from dace.transformation.passes.finalize.finalize import finalize_for_target
from dace.transformation.passes.vectorization.split_constant_indexed_buffers import SplitConstantIndexedBuffers
from tests.codegen.cpf.conftest import assert_matches, build_standalone, call_standalone

N = dace.symbol("N", dtype=dace.int64, positive=True)


@dace.program
def pair_forces(pos: dace.float64[N, 3], cutoff: dace.float64, force: dace.float64[N, 3]):
    dpos = pos[:, None, :] - pos[None, :, :]
    rsq = np.sum(dpos * dpos, axis=2)
    in_range = (rsq < cutoff * cutoff) & (rsq > 0.0)
    r2inv = np.where(in_range, 1.0 / np.where(in_range, rsq, 1.0), 0.0)
    fpair = r2inv * r2inv * r2inv * r2inv
    force[:] = np.sum(fpair[:, :, None] * dpos, axis=1)


def reference(pos: np.ndarray, cutoff: float) -> np.ndarray:
    dpos = pos[:, None, :] - pos[None, :, :]
    rsq = np.sum(dpos * dpos, axis=2)
    in_range = (rsq < cutoff * cutoff) & (rsq > 0.0)
    r2inv = np.where(in_range, 1.0 / np.where(in_range, rsq, 1.0), 0.0)
    return np.sum((r2inv**4)[:, :, None] * dpos, axis=1)


def finalized(name: str) -> dace.SDFG:
    sdfg = pair_forces.to_sdfg(simplify=True)
    sdfg.name = name
    canonicalize(sdfg, target="cpu", validate=True, validate_all=False)
    finalize_for_target(sdfg, "cpu")
    return sdfg


def small_maps(sdfg: dace.SDFG) -> list[nodes.MapEntry]:
    return [
        n
        for n, parent in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.MapEntry) and str(n.map.range.num_elements()) == "3"
    ]


# Reproducer: force_lj's accumulator acc[3] stayed an array behind two 3-trip loops, so its j loop took no simd (0.50x)
def test_a_three_coordinate_accumulator_becomes_scalars_and_the_pair_loop_takes_simd_reduction():
    sdfg = finalized("cpf_unroll_pair_forces")
    assert not small_maps(sdfg), small_maps(sdfg)
    rendering = render(sdfg, language="c")
    code = rendering.code
    assert "#pragma omp simd reduction(+:" in code, code
    assert "#pragma omp atomic" not in code, code
    # The loop-kind comment on the simd-reduction loop names the reduction, not independence
    simd_line = code.splitlines().index(next(line for line in code.splitlines() if "omp simd reduction(+:" in line))
    assert "parallel -- reduction: +" in code.splitlines()[simd_line - 1], code
    rng = np.random.default_rng(2)
    pos = rng.random((97, 3)) * 4.0
    force = np.zeros((97, 3))
    call_standalone(
        build_standalone(code, sdfg.name, language="c"),
        rendering.sdfg,
        {"pos": pos, "cutoff": 1.5, "force": force, "N": 97},
    )
    assert_matches({"force": reference(pos, 1.5)}, {"force": force}, sdfg.name)


def accumulate_rows(name: str) -> dace.SDFG:
    """``for i: acc[0:2] = 0; for j: for k in 0:2: acc[k] += a[i, j, k]; out[i, 0:2] += acc[0:2]``, built by hand."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("a", [5, 7, 2], dace.float64)
    sdfg.add_array("out", [5, 2], dace.float64)
    sdfg.add_array("acc", [2], dace.float64, transient=True)
    state = sdfg.add_state()
    a, out = state.add_read("a"), state.add_write("out")
    outer_entry, outer_exit = state.add_map("rows", {"i": "0:5"}, schedule=dace.ScheduleType.CPU_Multicore)
    init_entry, init_exit = state.add_map("init", {"z": "0:2"}, schedule=dace.ScheduleType.Sequential)
    zero = state.add_tasklet("zero", {}, {"o"}, "o = 0.0")
    start = state.add_access("acc")
    state.add_edge(outer_entry, None, init_entry, None, dace.Memlet())
    state.add_edge(init_entry, None, zero, None, dace.Memlet())
    state.add_memlet_path(zero, init_exit, start, src_conn="o", memlet=dace.Memlet("acc[z]"))
    loop_entry, loop_exit = state.add_map("cols", {"j": "0:7"}, schedule=dace.ScheduleType.Sequential)
    inner_entry, inner_exit = state.add_map("coord", {"k": "0:2"}, schedule=dace.ScheduleType.Sequential)
    add = state.add_tasklet("add", {"x"}, {"o"}, "o = x")
    total = state.add_access("acc")
    state.add_edge(start, None, loop_entry, None, dace.Memlet())
    state.add_memlet_path(a, outer_entry, loop_entry, inner_entry, add, dst_conn="x", memlet=dace.Memlet("a[i, j, k]"))
    state.add_memlet_path(
        add, inner_exit, loop_exit, total, src_conn="o", memlet=dace.Memlet("acc[k]", wcr="lambda x, y: x + y")
    )
    state.add_memlet_path(
        total,
        outer_exit,
        out,
        memlet=dace.Memlet(data="out", subset="i, 0:2", other_subset="0:2", wcr="lambda x, y: x + y"),
    )
    sdfg.validate()
    return sdfg


# Reproducer: SplitConstantIndexedBuffers refused an accumulator written through a map exit and copied out through one
def test_an_accumulator_written_and_copied_out_through_map_exits_splits_into_scalars():
    sdfg = accumulate_rows("split_scoped_accumulator")
    assert UnrollStraightLineMaps().apply_pass(sdfg, {}) == 2
    assert SplitConstantIndexedBuffers().apply_pass(sdfg, {}) is None  # without scopes: the exits refuse
    assert SplitConstantIndexedBuffers(scopes=True).apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert "acc" not in sdfg.arrays
    assert all(isinstance(sdfg.arrays[f"acc_{k}"], dace.data.Scalar) for k in range(2))
    a = np.random.default_rng(4).random((5, 7, 2))
    out = np.ones((5, 2))
    sdfg(a=a, out=out)
    np.testing.assert_allclose(out, 1.0 + a.sum(axis=1))


@dace.program
def one_row_of_a_square(A: dace.float64[8, 8], B: dace.float64[8]):
    T = np.empty((8, 8), dtype=np.float64)
    for i, k in dace.map[0:8, 0:8]:
        T[i, k] = A[i, k] * 2.0
    for j in dace.map[0:8]:
        B[j] = T[3, j] + 1.0


# Reproducer: the unrolled copies of rows nothing reads split into scalars with no reader, which codegen emitted
# after the column map with its parameter undeclared ('k' was not declared in this scope)
def test_an_unrolled_copy_nothing_reads_stays_inside_its_map():
    sdfg = one_row_of_a_square.to_sdfg(simplify=True)
    sdfg.name = "unrolled_dead_copy_stays_in_scope"
    canonicalize(sdfg, target="cpu", validate=True)
    finalize_for_target(sdfg, "cpu", validate=True)
    a = np.random.default_rng(5).random((8, 8))
    b = np.zeros(8)
    sdfg(A=a, B=b)
    np.testing.assert_allclose(b, 2.0 * a[3, :] + 1.0)


if __name__ == "__main__":
    test_a_three_coordinate_accumulator_becomes_scalars_and_the_pair_loop_takes_simd_reduction()
    test_an_accumulator_written_and_copied_out_through_map_exits_splits_into_scalars()
    test_an_unrolled_copy_nothing_reads_stays_inside_its_map()
