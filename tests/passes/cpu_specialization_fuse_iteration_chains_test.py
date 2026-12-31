# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""CPU specialization fuses a chain of guarded per-element maps over one range into one map over it, so the
intermediates between them stay in the iteration."""

import numpy as np
import pytest

import dace
from dace import symbolic
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.cpu_specialization.fuse_iteration_chains import (
    FuseConditionalWriters,
    FuseIterationChains,
)
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu
from tests.helpers.premises import nonnegative

N = dace.symbol("N", dtype=dace.int64, positive=True)
O = dace.symbol("O", dtype=dace.int64)


@dace.program
def guarded_shape_gather(xp: dace.float64[N], typ: dace.int32[3], grid: dace.float64[64], out: dace.float64[N]):
    x = (xp - 1.0) * 2.0
    sx_node = np.zeros((O + 1, N), dtype=np.float64)
    sx_cell = np.zeros((O + 1, N), dtype=np.float64)
    j_node = np.zeros(N, dtype=np.int64)
    j_cell = np.zeros(N, dtype=np.int64)
    if typ[0] == 1 or typ[1] == 1:
        idx = np.zeros(N, dtype=np.int64)
        if O == 1:
            j = x.astype(np.int64)
            xint = x - j
            sx_node[0, :] = 1.0 - xint
            sx_node[1, :] = xint
            idx[:] = j
        if O == 2:
            r = x + 0.5
            j2 = r.astype(np.int64)
            xint2 = x - j2
            sx_node[0, :] = 0.5 * (0.5 - xint2) * (0.5 - xint2)
            sx_node[1, :] = 0.75 - xint2 * xint2
            sx_node[2, :] = 0.5 * (0.5 + xint2) * (0.5 + xint2)
            idx[:] = j2 - 1
        j_node[:] = idx
    if typ[0] == 0 or typ[1] == 0:
        xm = x - 0.5
        idx2 = np.zeros(N, dtype=np.int64)
        if O == 1:
            j3 = xm.astype(np.int64)
            xint3 = xm - j3
            sx_cell[0, :] = 1.0 - xint3
            sx_cell[1, :] = xint3
            idx2[:] = j3
        if O == 2:
            r2 = xm + 0.5
            j4 = r2.astype(np.int64)
            xint4 = xm - j4
            sx_cell[0, :] = 0.5 * (0.5 - xint4) * (0.5 - xint4)
            sx_cell[1, :] = 0.75 - xint4 * xint4
            sx_cell[2, :] = 0.5 * (0.5 + xint4) * (0.5 + xint4)
            idx2[:] = j4 - 1
        j_cell[:] = idx2
    sx = np.where(typ[2] == 1, sx_node, sx_cell)
    jj = np.where(typ[2] == 1, j_node, j_cell)
    for p in dace.map[0:N]:
        acc = 0.0
        for t in range(O + 1):
            acc += sx[t, p] * grid[jj[p] + t]
        out[p] += acc


def reference(xp: np.ndarray, typ: np.ndarray, grid: np.ndarray, out: np.ndarray, order: int) -> None:
    for p, x in enumerate((xp - 1.0) * 2.0):
        xm = x if typ[2] == 1 else x - 0.5
        if order == 1:
            j = int(xm)
            xint = xm - j
            factors, base = [1.0 - xint, xint], j
        else:
            j = int(xm + 0.5)
            xint = xm - j
            factors, base = [0.5 * (0.5 - xint) ** 2, 0.75 - xint * xint, 0.5 * (0.5 + xint) ** 2], j - 1
        out[p] += sum(f * grid[base + t] for t, f in enumerate(factors))


def particle_sized_transients(sdfg: dace.SDFG) -> list[str]:
    return [
        name
        for sd in sdfg.all_sdfgs_recursive()
        for name, desc in sd.arrays.items()
        if desc.transient and any(symbolic.symlist(size).get("N") is not None for size in desc.shape)
    ]


# Reproducer: per-particle shape-factor tables materialized as (taps, N) arrays between guarded maps
# (warpx_field_gather, 0.14x numba at L, cache-z7-L)
def test_guarded_per_particle_maps_fuse_into_one_map():
    sdfg = guarded_shape_gather.to_sdfg(simplify=True)
    sdfg.add_premise("O", dace.PremiseKind.SMALL)
    canonicalize(nonnegative(sdfg, ["N", "O"]), target="cpu")
    finalize_for_target(sdfg, "cpu", validate=True)

    top = [
        n
        for state in sdfg.nodes()
        if isinstance(state, SDFGState)
        for n in state.nodes()
        if isinstance(n, nodes.MapEntry) and state.entry_node(n) is None
    ]
    assert len(top) == 1, f"the per-particle maps stayed apart: {[str(e.map) for e in top]}"
    assert not particle_sized_transients(sdfg), particle_sized_transients(sdfg)

    rng = np.random.default_rng(0)
    for order in (1, 2):
        for typ in ([1, 0, 1], [0, 1, 0], [1, 1, 1], [0, 0, 0]):
            n = 37
            xp = rng.uniform(5.0, 20.0, n)
            types = np.array(typ, dtype=np.int32)
            grid = rng.random(64)
            out = rng.random(n)
            expected = out.copy()
            reference(xp, types, grid, expected, order)
            sdfg(xp=xp, typ=types, grid=grid, out=out, N=n, O=order)
            assert np.allclose(out, expected), (order, typ)


def chain_with_an_ordering_edge() -> dace.SDFG:
    """``t[i] = 2 a[i]; out[i] = t[i] + 1`` over two states, the first ordering a read of ``a`` before ``t``."""
    sdfg = dace.SDFG("chain_with_an_ordering_edge")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("out", [N], dace.float64)
    sdfg.add_transient("t", [N], dace.float64)
    first = sdfg.add_state(is_start_block=True)
    first.add_mapped_tasklet(
        "p", {"i": "0:N"}, {"x": dace.Memlet("a[i]")}, "y = 2.0 * x", {"y": dace.Memlet("t[i]")}, external_edges=True
    )
    (written,) = [n for n in first.data_nodes() if n.data == "t"]
    first.add_nedge(first.add_read("a"), written, dace.Memlet())
    second = sdfg.add_state_after(first)
    second.add_mapped_tasklet(
        "r", {"i": "0:N"}, {"x": dace.Memlet("t[i]")}, "y = x + 1.0", {"y": dace.Memlet("out[i]")}, external_edges=True
    )
    return sdfg


# Reproducer: an empty edge between access nodes read as a copy kept warpx_field_gather's chain apart
def test_an_ordering_edge_between_access_nodes_is_no_copy_and_the_chain_fuses():
    sdfg = chain_with_an_ordering_edge()
    sdfg.validate()
    assert FuseIterationChains().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    a, out = np.random.default_rng(0).random(9), np.zeros(9)
    sdfg(a=a, out=out, N=9)
    assert np.allclose(out, 2.0 * a + 1.0)


def chain_with_a_scalar_load(source: str) -> dace.SDFG:
    """``t[i] = 2 a[i]``, then ``out[i] = t[i] + s`` beside the load ``s = source[3]``."""
    sdfg = chain_with_an_ordering_edge()
    sdfg.add_scalar("s", dace.float64, transient=True)
    (second,) = [state for state in sdfg.states() if sdfg.out_degree(state) == 0]
    load = second.add_tasklet("load", {"x"}, {"y"}, "y = x")
    loaded = second.add_access("s")
    second.add_edge(second.add_read(source), None, load, "x", dace.Memlet(f"{source}[3]"))
    second.add_edge(load, "y", loaded, None, dace.Memlet("s[0]"))
    (tasklet,) = [n for n in second.nodes() if isinstance(n, nodes.Tasklet) and n.label == "r"]
    (entry,) = [n for n in second.nodes() if isinstance(n, nodes.MapEntry)]
    tasklet.add_in_connector("v")
    tasklet.code.as_string = "y = x + v"
    second.add_memlet_path(loaded, entry, tasklet, dst_conn="v", memlet=dace.Memlet("s[0]"))
    return sdfg


@pytest.mark.parametrize("source,fused", [("a", 1), ("t", None)])
def test_a_scalar_load_fuses_only_when_the_chain_never_writes_its_source(source: str, fused):
    sdfg = chain_with_a_scalar_load(source)
    sdfg.validate()
    assert FuseIterationChains().apply_pass(sdfg, {}) == fused
    sdfg.validate()
    a, out = np.random.default_rng(0).random(9), np.zeros(9)
    sdfg(a=a, out=out, N=9)
    assert np.allclose(out, 2.0 * a + (a[3] if source == "a" else 2.0 * a[3]))


# Reproducer: the two sweeps of a vertical solve ran as two maps over the columns, with every column of the coefficients
# in memory between them (vadv, 1.6x the time of 1.1.10 on 64 cores)
def test_two_column_sweeps_in_one_state_keep_one_column_of_coefficients():
    rows, columns, levels = (dace.symbol(s, dtype=dace.int64, positive=True) for s in "IJK")

    @dace.program
    def column_sweeps(a: dace.float64[rows, columns, levels], x: dace.float64[rows, columns, levels]):
        c = np.empty_like(a)
        c[:, :, 0] = a[:, :, 0]
        for k in range(1, levels):
            c[:, :, k] = a[:, :, k] / (2.0 + c[:, :, k - 1])
        x[:, :, levels - 1] = c[:, :, levels - 1]
        for k in range(levels - 2, -1, -1):
            x[:, :, k] = c[:, :, k] - 0.5 * x[:, :, k + 1]

    sdfg = column_sweeps.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu", validate=True)
    planes = {
        name
        for name, desc in sdfg.arrays.items()
        if desc.transient and {"I", "J"} & {str(s) for size in desc.shape for s in symbolic.symlist(size)}
    }
    assert not planes, planes
    top = [n for state in sdfg.states() for n in state.scope_children()[None] if isinstance(n, nodes.MapEntry)]
    assert [(len(n.map.params), n.map.schedule.collapse) for n in top] == [(2, 2)], [str(n.map) for n in top]

    a, x = np.random.default_rng(3).random((5, 4, 9)), np.zeros((5, 4, 9))
    c, expected = a.copy(), np.zeros_like(a)
    for k in range(1, 9):
        c[:, :, k] = a[:, :, k] / (2.0 + c[:, :, k - 1])
    expected[:, :, 8] = c[:, :, 8]
    for k in range(7, -1, -1):
        expected[:, :, k] = c[:, :, k] - 0.5 * expected[:, :, k + 1]
    sdfg(a=a, x=x, I=5, J=4, K=9)
    np.testing.assert_allclose(x, expected, rtol=1e-12)


@dace.program
def guarded_updates_then_a_sum(
    a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], d: dace.float64[N], e: dace.float64[N]
):
    for i in range(N):
        if a[i] > 0.0:
            c[i] = -c[i] + e[i] * e[i]
        else:
            b[i] = -b[i] + d[i] * d[i]
            if b[i] > a[i]:
                c[i] = c[i] + d[i] * e[i]
        a[i] = b[i] + c[i] * d[i]


# Reproducer: tsvc_2_s279, its arrays taken through memory by two loops where 1.1.10 had one, 1.5x slower
def test_a_map_reading_what_another_writes_under_a_condition_joins_it():
    sdfg = guarded_updates_then_a_sum.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True)
    finalize_for_target(sdfg, "cpu")

    assert sum(isinstance(node, nodes.MapEntry) for node, parent in sdfg.all_nodes_recursive()) == 1
    a, b, c, d, e = (row.copy() for row in np.random.default_rng(7).uniform(-1.0, 1.0, (5, 1000)))
    b_ref = np.where(a > 0.0, b, -b + d * d)
    c_ref = np.where(a > 0.0, -c + e * e, np.where(b_ref > a, c + d * e, c))
    got = [a.copy(), b.copy(), c.copy()]
    sdfg(a=got[0], b=got[1], c=got[2], d=d, e=e, N=1000)
    np.testing.assert_allclose(got[1], b_ref, rtol=0, atol=1e-15)
    np.testing.assert_allclose(got[2], c_ref, rtol=0, atol=1e-15)
    np.testing.assert_allclose(got[0], b_ref + c_ref * d, rtol=0, atol=1e-15)


# Reproducer: tsvc_2_s279 on the GPU, two kernels that take the arrays they share through memory twice, 1.3x slower
@pytest.mark.gpu
def test_a_gpu_program_is_one_kernel_where_a_map_reads_what_another_writes_under_a_condition():
    import cupy  # optional: only a machine with a GPU has it

    sdfg = guarded_updates_then_a_sum.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu", validate=True)
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu")

    kernels = [
        n
        for n, parent in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.MapEntry) and n.map.schedule == dace.ScheduleType.GPU_Device
    ]
    assert len(kernels) == 1
    a, b, c, d, e = (row.copy() for row in np.random.default_rng(7).uniform(-1.0, 1.0, (5, 1000)))
    b_ref = np.where(a > 0.0, b, -b + d * d)
    c_ref = np.where(a > 0.0, -c + e * e, np.where(b_ref > a, c + d * e, c))
    got = [cupy.asarray(row) for row in (a, b, c)]
    sdfg(a=got[0], b=got[1], c=got[2], d=cupy.asarray(d), e=cupy.asarray(e), N=1000)
    a_got, b_got, c_got = (cupy.asnumpy(row) for row in got)
    np.testing.assert_allclose(b_got, b_ref, rtol=0, atol=1e-15)
    np.testing.assert_allclose(c_got, c_ref, rtol=0, atol=1e-15)
    np.testing.assert_allclose(a_got, b_ref + c_ref * d, rtol=0, atol=1e-15)


def two_maps(name: str, conditional: bool, read: str, second_range: str = "0:N") -> dace.SDFG:
    """``for i: if x[i] > 0: y[i] = x[i]`` (always with ``conditional`` off), then ``for i: z[i] = y[read]``."""
    sdfg = dace.SDFG(name)
    for array in "xyz":
        sdfg.add_array(array, [N], dace.float64)
    state = sdfg.add_state("body", is_start_block=True)
    y = state.add_access("y")
    code = "if _x > 0.0:\n    _y = _x" if conditional else "_y = _x"
    state.add_mapped_tasklet(
        "store",
        {"i": "0:N"},
        {"_x": dace.Memlet("x[i]")},
        code,
        {"_y": dace.Memlet("y[i]", dynamic=conditional)},
        external_edges=True,
        output_nodes={"y": y},
    )
    state.add_mapped_tasklet(
        "load",
        {"i": second_range},
        {"_y": dace.Memlet(f"y[{read}]")},
        "_z = 2.0 * _y",
        {"_z": dace.Memlet("z[i]")},
        external_edges=True,
        input_nodes={"y": y},
    )
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize(
    "conditional, read, second_range, fused",
    [
        (True, "i", "0:N", 1),
        (False, "i", "0:N", None),  # vertical map fusion's case, decided before this pass
        (True, "N - 1 - i", "0:N", None),
        (True, "i", "0:N - 1", None),
    ],
    ids=["conditional", "unconditional", "element of another iteration", "other range"],
)
def test_only_a_conditional_write_the_same_iteration_reads_joins_two_maps(conditional, read, second_range, fused):
    sdfg = two_maps(f"two_maps_{conditional}_{len(read)}_{len(second_range)}", conditional, read, second_range)

    assert FuseIterationChains().apply_pass(sdfg, {}) == fused

    sdfg.validate()
    x, y, z = (row.copy() for row in np.random.default_rng(8).uniform(-1.0, 1.0, (3, 100)))
    y_ref = np.where(x > 0.0, x, y) if conditional else x.copy()
    z_ref = z.copy()
    last = 100 if second_range == "0:N" else 99
    z_ref[:last] = 2.0 * (y_ref if read == "i" else y_ref[::-1])[:last]
    sdfg(x=x, y=y, z=z, N=100)
    np.testing.assert_array_equal(y, y_ref)
    np.testing.assert_array_equal(z, z_ref)


@pytest.mark.parametrize("unrelated, fused", [(False, 1), (True, None)], ids=["pair alone", "beside an unrelated map"])
def test_a_gpu_chain_joins_only_when_every_map_takes_part_in_a_conditional_write(unrelated, fused):
    sdfg = two_maps(f"gpu_chain_{unrelated}", conditional=True, read="i")
    if unrelated:
        sdfg.add_array("w", [N], dace.float64)
        sdfg.start_block.add_mapped_tasklet(
            "other",
            {"i": "0:N"},
            {"_x": dace.Memlet("x[i]")},
            "_w = 3.0 * _x",
            {"_w": dace.Memlet("w[i]")},
            external_edges=True,
        )

    assert FuseConditionalWriters().apply_pass(sdfg, {}) == fused


if __name__ == "__main__":
    test_a_gpu_chain_joins_only_when_every_map_takes_part_in_a_conditional_write(False, 1)
    test_a_gpu_chain_joins_only_when_every_map_takes_part_in_a_conditional_write(True, None)
    test_a_gpu_program_is_one_kernel_where_a_map_reads_what_another_writes_under_a_condition()
    test_guarded_per_particle_maps_fuse_into_one_map()
    test_an_ordering_edge_between_access_nodes_is_no_copy_and_the_chain_fuses()
    test_a_scalar_load_fuses_only_when_the_chain_never_writes_its_source("a", 1)
    test_a_scalar_load_fuses_only_when_the_chain_never_writes_its_source("t", None)
    test_two_column_sweeps_in_one_state_keep_one_column_of_coefficients()
