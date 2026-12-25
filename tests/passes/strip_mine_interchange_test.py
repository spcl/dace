# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Strip-mining a carried loop nest into tiles outside the carry: one barrier for the nest instead of one per trip.

The emitted text IS the product here, so the structural assertions read the generated C++ -- a
numeric check alone passes on the untiled form this replaces. Every legality case is paired with
a numeric check as well, because the failure mode of getting the predicate wrong is a WRONG ANSWER
at a tile boundary, not a crash.
"""

import re

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.sdfg.propagation import propagate_memlets_sdfg
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.cpu_specialization import strip_mine_interchange as smi
from dace.transformation.passes.cpu_specialization.supply_num_threads import SupplyNumThreads
from dace.transformation.passes.finalize.finalize import finalize_for_target
from dace.transformation.passes.gpu_specialization.scatter_reduce_passes import privatize_cpu_scatters

N = dace.symbol("N")


def finalized(program, tag):
    """``program`` put through canonicalize and the CPU perf tail."""
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name = tag
    canonicalize(sdfg, validate=True)
    finalize_for_target(sdfg, "cpu")
    return sdfg


def emitted(sdfg):
    return sdfg.generate_code()[0].clean_code


def is_tiled(sdfg):
    return "__dace_tile" in emitted(sdfg)


@dace.program
def column_scan(aa: dace.float64[N, N], bb: dace.float64[N, N]):
    """TSVC ``s231``: the carry runs down ``j``, the columns ``i`` are independent."""
    for i in range(N):
        for j in range(1, N):
            aa[j, i] = aa[j - 1, i] + bb[j, i]


@dace.program
def diagonal_carry(aa: dace.float64[N, N], bb: dace.float64[N, N]):
    """TSVC ``s119``: ``aa[i-1, j-1]`` reaches one column LEFT, across a tile boundary."""
    for i in range(1, N):
        for j in range(1, N):
            aa[i, j] = aa[i - 1, j - 1] + bb[i, j]


@dace.program
def skewed_carry(a: dace.float64[N, N], b: dace.float64[N, N]):
    """``wf_diff_skew``: ``a[i-1, j+1]`` reaches one column RIGHT, across a tile boundary."""
    for i in range(1, N):
        for j in range(0, N - 1):
            a[i, j] = a[i - 1, j + 1] + b[i, j]


def reference_column_scan(aa, bb):
    out = aa.copy()
    for j in range(1, out.shape[0]):
        out[j, :] = out[j - 1, :] + bb[j, :]
    return out


def reference_diagonal_carry(aa, bb):
    out = aa.copy()
    for i in range(1, out.shape[0]):
        for j in range(1, out.shape[1]):
            out[i, j] = out[i - 1, j - 1] + bb[i, j]
    return out


def reference_skewed_carry(a, b):
    out = a.copy()
    for i in range(1, out.shape[0]):
        for j in range(0, out.shape[1] - 1):
            out[i, j] = out[i - 1, j + 1] + b[i, j]
    return out


def test_a_distance_zero_carry_is_tiled():
    """The whole point: the worksharing loop moves OUTSIDE the carry.

    ``#pragma omp parallel for`` over the tiles, and inside it a plain sequential carry -- so the
    nest reaches one barrier, at the end, instead of one per trip.
    """
    code = emitted(finalized(column_scan, "tile_s231"))
    assert "__dace_tile" in code, "a distance-zero carry must be tiled"
    tile_loop = re.search(r"#pragma omp parallel for\s*\n\s*for \(\w+ __dace_tile", code)
    assert tile_loop, f"the tile loop must be the worksharing construct:\n{code}"
    # No worksharing construct may remain INSIDE the carry -- that is the barrier being removed.
    assert not re.search(r"#pragma omp for", code), "no per-trip worksharing loop may survive"
    assert "nowait" not in code, "tiling removes the barrier by structure, never by nowait"


def test_the_tiles_cover_the_axis_exactly_once():
    """Bounds must partition the axis: no gap (lost work) and no overlap (a race). Tile ``t`` starts at
    ``t * T`` and stops before ``(t + 1) * T``, so consecutive tiles abut, and the last one stops at the
    axis end."""
    code = emitted(finalized(column_scan, "tile_cover"))
    # The tile size is a multiple of the minimum tile, so the printer may group it with the tile index first:
    # ``(16 * __dace_tile) * T`` as well as ``__dace_tile * T``.
    assert re.search(r"__dace_tile\)? \* ", code), "tile lower bound missing"
    assert re.search(r"\(__dace_tile \+ 1\)\)? \* ", code), "tile upper bound missing"
    assert "Min(" in code, "the last tile must stop at the axis end"


# Reproducer: CPF: render and canonicalization fixes for v1.0.1 (6db8721f3d)
def test_a_tile_size_is_one_ceiling_division():
    """The tile is ``ceil(size / (P * r))`` rounded up to a multiple of ``MIN_TILE``: one ``int_ceil`` by
    ``P * r * MIN_TILE``, not a ceiling of a ceiling an agent re-checks by hand (tsvc_2_s2233)."""
    code = emitted(finalized(column_scan, "tile_one_ceiling"))
    assert "__dace_tile" in code and "int_ceil(" in code, code
    assert not re.search(r"int_ceil\(\s*int_ceil\(", code), code


@pytest.mark.parametrize(
    "program,reference,names,tag",
    [
        (column_scan, reference_column_scan, ("aa", "bb"), "num_s231"),
        (diagonal_carry, reference_diagonal_carry, ("aa", "bb"), "num_s119"),
        (skewed_carry, reference_skewed_carry, ("a", "b"), "num_skew"),
    ],
)
def test_the_finalized_kernel_matches_the_reference(program, reference, names, tag):
    """Tiled or refused, the values are the reference's.

    The refused kernels matter most: a predicate that wrongly accepted them would return a wrong
    answer only at the tile boundaries, which a coarse tolerance would hide.
    """
    sdfg = finalized(program, tag)
    rng = np.random.default_rng(7)
    size = 61  # not a multiple of any plausible thread count, so the tiles come out ragged
    carried, addend = names
    first = rng.random((size, size))
    second = rng.random((size, size))
    expected = reference(first, second)
    got = first.copy()
    sdfg.compile()(**{carried: got, addend: second}, N=size)
    assert np.allclose(got, expected), f"{tag}: value mismatch, max |diff| {np.abs(got - expected).max()}"


@pytest.mark.parametrize("program,tag", [(diagonal_carry, "refuse_s119"), (skewed_carry, "refuse_skew")])
def test_a_carry_that_crosses_a_tile_boundary_is_refused(program, tag):
    """``aa[i-1, j-1]`` and ``a[i-1, j+1]`` read a NEIGHBOUR's column.

    Distance one in the map parameter, so the value a tile needs was produced by a different tile
    on the previous trip. Only a barrier orders that, which is what the plain team hoist keeps.
    """
    sdfg = finalized(program, tag)
    assert not is_tiled(sdfg), "a dependence crossing a tile boundary must not be tiled"


def test_a_target_shared_by_every_tile_is_refused():
    """A destination naming no map parameter is one location the whole team writes.

    TSVC ``s115``'s shape: every tile needs a scalar only one tile writes. Tiling would race on
    it however the columns are cut, so the write's own subset -- not just the distances -- has to
    mention the axis being cut.
    """

    @dace.program
    def shared_scalar(a: dace.float64[N, N], s: dace.float64[1]):
        for i in range(1, N):
            for j in range(N):
                a[i, j] = a[i - 1, j] + s[0]
            s[0] = a[i, 0]

    sdfg = finalized(shared_scalar, "refuse_shared")
    assert not is_tiled(sdfg), "a location every tile writes must not be tiled"


def test_a_store_two_tiles_make_on_different_trips_is_refused():
    """``a[i + j]`` is never read back, but trip ``i`` and trip ``i + 1`` store one element from two columns: the
    later trip's store lasts. Cut into tiles, the two columns can belong to different threads and the earlier
    trip's store can land last."""

    @dace.program
    def overlapping_rows(a: dace.float64[2 * N], b: dace.float64[N, N]):
        for i in range(N):
            for j in range(N):
                a[i + j] = b[i, j]

    sdfg = finalized(overlapping_rows, "refuse_overlap")
    assert not is_tiled(sdfg), "stores that meet across tiles must not be tiled"


def cloudsc_covptot_numpy(ztp1, za, pap, paph, zcovptot, zcovpmax, ncldtop):
    """Plain-numpy oracle for :func:`cloudsc_covptot`, level by level.

    The vertical loop is written out because it IS the carry under test; the horizontal axis is a
    slice, which is exactly the claim the tiling makes about it.
    """
    ztp1, za = ztp1.copy(), za.copy()
    zcovptot, zcovpmax = zcovptot.copy(), zcovpmax.copy()
    for jk in range(ncldtop, ztp1.shape[0]):
        zdtdp = 0.285 * 0.5 * (ztp1[jk - 1, :] + ztp1[jk, :]) / paph[jk, :]
        zdtforc = zdtdp * (pap[jk, :] - pap[jk - 1, :])
        ztp1[jk, :] = ztp1[jk - 1, :] + zdtforc
        zcovptot[:] = 1.0 - (1.0 - zcovptot) * (1.0 - np.maximum(za[jk, :], za[jk - 1, :]))
        zcovptot[:] = np.maximum(zcovptot, 1e-06)
        zcovpmax[:] = np.maximum(zcovptot, zcovpmax)
    return ztp1, zcovptot, zcovpmax


def test_the_cloudsc_vertical_carry_is_tiled_and_matches_numpy():
    """A real CLOUDSC block: sequential over levels, parallel over columns, tiled.

    Reduced from ``tests/corpus/cloudsc/cloudsc.py`` -- the ``zdtdp`` / ``zdtforc`` level-offset
    read at :603 and the ``zcovptot`` / ``zcovpmax`` per-column carry at :903-909 -- with the
    external constants replaced by literals, the way ``cloudsc_python_extracts_test`` does. The
    loop structure, which is what is under test, is the source's: ``for jk in NCLDTOP:KLEV`` around
    ``for jl in KIDIA:KFDIA`` (cloudsc.py:454).

    Every carried reference is at the SAME column -- ``ztp1[jk-1, jl]``, ``za[jk-1, jl]``,
    ``zcovptot[jl]``. The reference Fortran (``ecmwf-ifs/dwarf-p-cloudsc``,
    ``src/cloudsc_fortran/cloudsc.F90``) has no ``JL+-1`` anywhere either: the vertical carries and
    the horizontal is DOALL. So a tile owns whole columns and the carry never leaves it.

    Two carry shapes appear together here, and the second is the one that makes the level loop
    sequential at all: a 2-D array read one level back, and per-column state in a 1-D array indexed
    by ``jl`` alone.
    """
    ncldtop = 2

    @dace.program
    def cloudsc_covptot(
        ztp1: dace.float64[N, N],
        za: dace.float64[N, N],
        pap: dace.float64[N, N],
        paph: dace.float64[N, N],
        zcovptot: dace.float64[N],
        zcovpmax: dace.float64[N],
    ):
        for jk in range(2, N):
            for jl in range(N):
                zdtdp = 0.285 * 0.5 * (ztp1[jk - 1, jl] + ztp1[jk, jl]) / paph[jk, jl]
                zdtforc = zdtdp * (pap[jk, jl] - pap[jk - 1, jl])
                ztp1[jk, jl] = ztp1[jk - 1, jl] + zdtforc
                zcovptot[jl] = 1.0 - (1.0 - zcovptot[jl]) * (1.0 - max(za[jk, jl], za[jk - 1, jl]))
                zcovptot[jl] = max(zcovptot[jl], 1e-06)
                zcovpmax[jl] = max(zcovptot[jl], zcovpmax[jl])

    sdfg = finalized(cloudsc_covptot, "tile_cloudsc_covptot")
    assert is_tiled(sdfg), "the CLOUDSC vertical carry must tile: every reference is distance-0 in jl"
    assert "nowait" not in sdfg.generate_code()[0].clean_code

    size = 61
    rng = np.random.default_rng(11)
    ztp1 = rng.random((size, size)) + 250.0
    za = rng.random((size, size))
    pap = rng.random((size, size)) + 1.0
    paph = rng.random((size, size)) + 1.0
    zcovptot, zcovpmax = rng.random(size), rng.random(size)
    want_t, want_ct, want_cm = cloudsc_covptot_numpy(ztp1, za, pap, paph, zcovptot, zcovpmax, ncldtop)
    got_t, got_ct, got_cm = ztp1.copy(), zcovptot.copy(), zcovpmax.copy()
    sdfg.compile()(ztp1=got_t, za=za.copy(), pap=pap, paph=paph, zcovptot=got_ct, zcovpmax=got_cm, N=size)
    assert np.allclose(got_t, want_t, equal_nan=True), f"ztp1 mismatch, max |diff| {np.abs(got_t - want_t).max()}"
    assert np.allclose(got_ct, want_ct, equal_nan=True), "zcovptot mismatch"
    assert np.allclose(got_cm, want_cm, equal_nan=True), "zcovpmax mismatch"


def test_a_gather_on_the_carried_array_is_refused():
    """``a[k, i] = a[k-1, idx[i]]``: the carried array is read through an index array.

    Tile ``p`` writes column ``i`` and next trip reads column ``idx[i]``, which no local test can
    bound to ``p``'s own columns -- so the value it needs may be one another tile wrote, and only a
    barrier orders that. An unknown distance must refuse, never be mistaken for a zero one.

    Interchanging the two loops is no way around it either: the distance vector is ``(1, unknown)``,
    and putting ``i`` outside makes it ``(unknown, 1)``, which admits ``(-1, 1)`` -- lexicographically
    negative, so the interchange reverses a dependence.
    """

    @dace.program
    def gather_carried(a: dace.float64[N, N], idx: dace.int64[N]):
        for k in range(1, N):
            for i in range(N):
                a[k, i] = a[k - 1, idx[i]] + 1.0

    assert not is_tiled(finalized(gather_carried, "refuse_gather_carried")), (
        "a gather on the carried array must not be tiled"
    )


def test_a_gather_on_a_read_only_operand_still_tiles():
    """A gather does not block tiling by itself -- only a gather on what the loop CARRIES does.

    ``a[k, i] = a[k-1, i] + b[idx[i]]``: ``b`` is read through an index array, but nothing writes
    ``b`` in the nest, so wherever the gather lands that value is the same for every tile and no
    ordering between tiles is needed. Only the carried array ``a`` constrains the cut, and it is at
    the same column on both sides.

    This is worth pinning because it is the shape a stencil on an unstructured mesh takes: ICON's
    ``velocity_tendencies`` reaches its horizontal neighbours through
    ``A[idx[:, :, n], jk, blk[:, :, n]]``, and every one of those gathered arrays is produced by an
    earlier, already-finished loop. Refusing on the mere presence of a gather would give up every
    such kernel for nothing.
    """

    @dace.program
    def gather_readonly(a: dace.float64[N, N], b: dace.float64[N], idx: dace.int64[N]):
        for k in range(1, N):
            for i in range(N):
                a[k, i] = a[k - 1, i] + b[idx[i]]

    sdfg = finalized(gather_readonly, "tile_gather_readonly")
    assert is_tiled(sdfg), "a gather on a read-only operand must not block tiling"

    size = 61
    rng = np.random.default_rng(5)
    a = rng.random((size, size))
    b = rng.random(size)
    idx = rng.permutation(size).astype(np.int64)
    want = a.copy()
    for k in range(1, size):
        want[k, :] = want[k - 1, :] + b[idx]
    got = a.copy()
    sdfg.compile()(a=got, b=b, idx=idx, N=size)
    assert np.allclose(got, want), f"value mismatch, max |diff| {np.abs(got - want).max()}"


B = dace.symbol("B")


@dace.program
def cube_sweep(out: dace.float64[N, N, N, B], inp: dace.float64[N, N, N, B], w: dace.float64[4]):
    """vector_stencil_4d: a sequential loop over a map whose three leading axes all have extent ``N``."""
    for r in range(4):
        out += w[r] * inp


def test_a_short_constant_loop_over_a_cube_moves_into_the_map():
    """The four trips of ``r`` move into the cube map whole (``MoveLoopIntoMapGated``'s short constant trip): one
    parallel sweep over the ``N^3 * B`` volume, a stripe of ``B`` at a time, instead of four strip-mined sweeps."""
    sdfg = finalized(cube_sweep, "smi_cube_sweep")
    code = emitted(sdfg)
    body = code[code.index("_internal(") :]
    assert "__dace_tile" not in body, code
    assert re.search(
        r"#pragma omp parallel for( if\(.*\))?( collapse\(\d\))?\s*\n\s*for \(int (?:tile_)?__i\d", body
    ), code
    n, b = 7, 3
    rng = np.random.default_rng(0)
    out, inp, w = rng.random((n, n, n, b)), rng.random((n, n, n, b)), rng.random(4)
    expected = out + w.sum() * inp
    sdfg(out=out, inp=inp, w=w, N=n, B=b)
    assert np.allclose(out, expected)


def write_through_view(state, writer):
    """``state`` writes ``A[0]`` through the view ``V`` of it: a tasklet writes ``V`` (``writer="tasklet"``) or
    copies the transient ``tmp`` into ``V`` (``writer="copy"``)."""
    sdfg = state.sdfg
    sdfg.add_scalar("tmp", dace.float64, transient=True)
    sdfg.add_view("V", [1], dace.float64)
    view = state.add_access("V")
    state.add_edge(view, None, state.add_write("A"), None, dace.Memlet("A[0]"))
    tasklet = state.add_tasklet("set", {}, {"o"}, "o = 1.0")
    if writer == "tasklet":
        state.add_edge(tasklet, "o", view, None, dace.Memlet("V[0]"))
        return
    tmp = state.add_access("tmp")
    state.add_edge(tasklet, "o", tmp, None, dace.Memlet("tmp[0]"))
    state.add_edge(tmp, None, view, None, dace.Memlet("V[0]"))


@pytest.mark.parametrize("writer", ["copy", "tasklet"])
def test_a_nested_statement_writing_outside_data_through_a_view_is_refused(writer):
    """Every tile would repeat the write of the outside ``A[0]``."""
    inner = dace.SDFG(f"smi_view_write_inner_{writer}")
    inner.add_array("A", [1], dace.float64)
    write_through_view(inner.add_state(), writer)
    sdfg = dace.SDFG(f"smi_view_write_{writer}")
    sdfg.add_array("A", [1], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("tiles", dict(i="0:N"))
    nested = state.add_nested_sdfg(inner, {}, {"A": None})
    state.add_nedge(entry, nested, dace.Memlet())
    state.add_memlet_path(nested, exit_, state.add_write("A"), src_conn="A", memlet=dace.Memlet("A[0]"))
    sdfg.validate()
    assert smi.inner_nests(state, entry) is None


def test_a_copy_beside_the_maps_into_a_view_of_shared_data_is_not_replicated():
    """A view of shared ``A`` is no tile-private scalar."""
    sdfg = dace.SDFG("smi_view_replicated")
    sdfg.add_array("A", [1], dace.float64)
    state = sdfg.add_state()
    write_through_view(state, "copy")
    sdfg.validate()
    assert not smi.collect_replicated_reads(state, state.scope_children()[None], {"tmp"}, {})


# Reproducer: icon_zekin_gather_scatter (CPF SciComp): 53 levels were cut into four tiles of 16, four threads of 24 busy
def test_a_tile_never_leaves_a_thread_without_one_while_the_axis_has_a_position_each():
    """An axis with fewer than ``MIN_TILE`` positions per thread is cut into tiles of ``ceil(size / P)``; a longer one
    keeps tiles that are a multiple of ``MIN_TILE``."""
    size = dace.symbol("size")
    cut = smi.Cut([], size, True, 8)
    tile = smi.tile_size(cut)
    threads = smi.THREADS_SYMBOL
    for positions, team in [(53, 24), (53, 64), (96, 24), (20000, 24), (768, 12)]:
        value = int(tile.subs({size: positions, threads: team}))
        tiles = -(-positions // value)
        if positions >= team * smi.MIN_TILE:
            assert value % smi.MIN_TILE == 0, (positions, team, value)
        else:
            assert tiles >= min(positions, team) // 2 and tiles <= team, (positions, team, value)
    assert int(tile.subs({size: 53, threads: 24})) == 3


if __name__ == "__main__":
    test_a_distance_zero_carry_is_tiled()
    test_the_tiles_cover_the_axis_exactly_once()
    test_a_tile_size_is_one_ceiling_division()
    test_a_tile_never_leaves_a_thread_without_one_while_the_axis_has_a_position_each()
    test_the_finalized_kernel_matches_the_reference(column_scan, reference_column_scan, ("aa", "bb"), "num_s231")
    test_the_finalized_kernel_matches_the_reference(diagonal_carry, reference_diagonal_carry, ("aa", "bb"), "num_s119")
    test_the_finalized_kernel_matches_the_reference(skewed_carry, reference_skewed_carry, ("a", "b"), "num_skew")
    test_a_carry_that_crosses_a_tile_boundary_is_refused(diagonal_carry, "refuse_s119")
    test_a_carry_that_crosses_a_tile_boundary_is_refused(skewed_carry, "refuse_skew")
    test_a_target_shared_by_every_tile_is_refused()
    test_the_cloudsc_vertical_carry_is_tiled_and_matches_numpy()
    test_a_gather_on_the_carried_array_is_refused()
    test_a_gather_on_a_read_only_operand_still_tiles()
    test_a_short_constant_loop_over_a_cube_moves_into_the_map()
    test_a_nested_statement_writing_outside_data_through_a_view_is_refused("copy")
    test_a_nested_statement_writing_outside_data_through_a_view_is_refused("tasklet")
    test_a_copy_beside_the_maps_into_a_view_of_shared_data_is_not_replicated()


M = dace.symbol("M")


@dace.program
def stencil_steps(u: dace.float64[N, M, M], T: dace.int64):
    for _ in range(T):
        u[1 : N - 1, :, 1 : M - 1] = u[1 : N - 1, :, 1 : M - 1] + 0.1 * (
            u[2:N, :, 1 : M - 1] - u[0 : N - 2, :, 1 : M - 1]
        )


def test_a_time_step_loop_is_not_tiled():
    """bout_elm_pb's shape: a step loop whose iterator indexes nothing over a stencil with an x-neighbour carry. The
    middle axis would tile, running every step per plane at stride ``M * M``; a step costs one barrier instead."""
    sdfg = finalized(stencil_steps, "stencil_steps")
    assert not is_tiled(sdfg), "a time-step loop must keep its per-step team, not tile a strided axis"


def test_the_thread_count_reaches_a_map_two_nested_sdfgs_down():
    """The thread count is declared at the top level only (frame code defines it); a nested SDFG two levels down
    that sizes its stripes by it declares it, and every nested SDFG above maps it by name (qe_vexx_k)."""
    top, middle, inner = dace.SDFG("top"), dace.SDFG("middle"), dace.SDFG("inner")
    top.add_symbol(smi.THREADS_SYMBOL.name, dace.int64)
    outer_node = top.add_state().add_nested_sdfg(middle, {}, {})
    inner_node = middle.add_state().add_nested_sdfg(inner, {}, {})

    smi.reach(inner, smi.THREADS_SYMBOL)

    assert smi.THREADS_SYMBOL.name in inner.symbols and smi.THREADS_SYMBOL.name in middle.symbols
    assert str(inner_node.symbol_mapping[smi.THREADS_SYMBOL.name]) == smi.THREADS_SYMBOL.name
    assert str(outer_node.symbol_mapping[smi.THREADS_SYMBOL.name]) == smi.THREADS_SYMBOL.name


def lane_carry(point: bool) -> tuple[dace.SDFG, "dace.sdfg.state.LoopRegion"]:
    """``for k: map i: nested { map j in i:i+1 (point) or 0:N: nested { A[k, j] = A[k - 1, j] + 1 } }``: graupel's
    lane maps, a nested map over one point of the column whose body is a nested SDFG reading the point by name."""
    leaf = dace.SDFG("smi_lane_leaf")
    leaf.add_array("A", [N, N], dace.float64)
    for name in ("j", "k"):
        leaf.add_symbol(name, dace.int64)
    statement = leaf.add_state()
    tasklet = statement.add_tasklet("lane", {"a"}, {"b"}, "b = a + 1")
    statement.add_edge(statement.add_read("A"), None, tasklet, "a", dace.Memlet("A[k - 1, j]"))
    statement.add_edge(tasklet, "b", statement.add_write("A"), None, dace.Memlet("A[k, j]"))
    inner = dace.SDFG("smi_lane_inner")
    inner.add_array("A", [N, N], dace.float64)
    for name in ("i", "k"):
        inner.add_symbol(name, dace.int64)
    body = inner.add_state()
    lane_entry, lane_exit = body.add_map("lane", dict(j="i" if point else "0:N"))
    call = body.add_nested_sdfg(leaf, {"A"}, {"A"}, symbol_mapping=dict(j="j", k="k", N="N"))
    body.add_memlet_path(body.add_read("A"), lane_entry, call, dst_conn="A", memlet=dace.Memlet("A[0:N, 0:N]"))
    body.add_memlet_path(call, lane_exit, body.add_write("A"), src_conn="A", memlet=dace.Memlet("A[0:N, 0:N]"))
    sdfg = dace.SDFG(f"smi_lane_carry_{point}")
    sdfg.add_array("A", [N, N], dace.float64)
    loop = dace.sdfg.state.LoopRegion("levels", "k < N", "k", "k = 1", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("level", is_start_block=True)
    entry, exit_ = state.add_map("columns", dict(i="0:N"), schedule=dace.ScheduleType.CPU_Multicore)
    nested = state.add_nested_sdfg(inner, {"A"}, {"A"}, symbol_mapping=dict(i="i", k="k", N="N"))
    state.add_memlet_path(state.add_read("A"), entry, nested, dst_conn="A", memlet=dace.Memlet("A[0:N, 0:N]"))
    state.add_memlet_path(nested, exit_, state.add_write("A"), src_conn="A", memlet=dace.Memlet("A[0:N, 0:N]"))
    propagate_memlets_sdfg(sdfg)
    sdfg.validate()
    return sdfg, loop


# Reproducer: a nested map over one point of the cut column read as an axis of its own, so graupel's level loop kept a
# team per map instead of carrying the levels inside each column tile
def test_a_nested_map_over_one_point_of_the_cut_column_is_that_column():
    sdfg, loop = lane_carry(point=True)
    cut = smi.tileable_maps(loop, sdfg)
    assert cut is not None
    # the store names the column every tile owns, not a stand-in of its own
    assert {tuple(str(index) for index in write) for write in cut.writes["A"]} == {("k", str(smi.axis_symbol(0)))}


def test_a_nested_map_over_the_whole_column_is_still_an_axis_of_its_own():
    """Every lane of such a map writes every column: one tile would race another."""
    sdfg, loop = lane_carry(point=False)
    assert smi.tileable_maps(loop, sdfg) is None


def species_levels() -> tuple[dace.SDFG, "dace.sdfg.state.LoopRegion"]:
    """``for k: { map s in 0:6 (sequential): map j: q[k, s, j] = q[k - 1, s, j] + 1; map j: t[k, j] = q[k, 0, j] }``:
    graupel's species map over its column maps inside the level loop."""
    sdfg = dace.SDFG("smi_species_levels")
    sdfg.add_array("q", [N, 6, N], dace.float64)
    sdfg.add_array("t", [N, N], dace.float64)
    loop = dace.sdfg.state.LoopRegion("levels", "k < N", "k", "k = 1", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("level", is_start_block=True)
    species_entry, species_exit = state.add_map("species", dict(s="0:6"), schedule=dace.ScheduleType.Sequential)
    column_entry, column_exit = state.add_map("columns", dict(j="0:N"), schedule=dace.ScheduleType.CPU_Multicore)
    step = state.add_tasklet("step", {"a"}, {"b"}, "b = a + 1")
    q_in, q_out = state.add_read("q"), state.add_access("q")
    state.add_memlet_path(q_in, species_entry, column_entry, step, dst_conn="a", memlet=dace.Memlet("q[k - 1, s, j]"))
    state.add_memlet_path(step, column_exit, species_exit, q_out, src_conn="b", memlet=dace.Memlet("q[k, s, j]"))
    copy_entry, copy_exit = state.add_map("copy", dict(j="0:N"), schedule=dace.ScheduleType.CPU_Multicore)
    take = state.add_tasklet("take", {"a"}, {"b"}, "b = a")
    state.add_memlet_path(q_out, copy_entry, take, dst_conn="a", memlet=dace.Memlet("q[k, 0, j]"))
    state.add_memlet_path(take, copy_exit, state.add_write("t"), src_conn="b", memlet=dace.Memlet("t[k, j]"))
    propagate_memlets_sdfg(sdfg)
    sdfg.validate()
    return sdfg, loop


# Reproducer: a sequential species map holding column maps refused the level loop's team (replication_free), so
# graupel forked one team per map, per species, per level
def test_a_small_sequential_map_over_column_maps_is_unfolded_and_the_levels_tiled():
    sdfg, loop = species_levels()
    smi.StripMineInterchange().apply_pass(sdfg, {})
    assert is_tiled(sdfg)
    q = np.random.rand(20, 6, 20)
    t = np.zeros((20, 20))
    want_q, want_t = q.copy(), t.copy()
    for k in range(1, 20):
        want_q[k] = want_q[k - 1] + 1
        want_t[k] = want_q[k, 0]
    sdfg(q=q, t=t, N=20)
    assert np.allclose(q, want_q) and np.allclose(t, want_t)


# Reproducer: the empty ordering tasklet the inliner leaves beside the maps read as a statement every tile repeats,
# and refused graupel's level loop
def test_an_ordering_tasklet_beside_the_maps_is_replicable():
    sdfg = dace.SDFG("smi_ordering_tasklet")
    sdfg.add_array("A", [N], dace.float64)
    state = sdfg.add_state()
    order = state.add_tasklet("order", {}, {}, "")
    state.add_nedge(order, state.add_access("A"), dace.Memlet())
    sdfg.validate()
    assert smi.collect_replicated_reads(state, state.scope_children()[None], set(), {})


def column_fold_in_nested_sdfg() -> dace.SDFG:
    """A sequential loop over ``it`` around a map over ``j`` whose nested SDFG folds ``x[j, it]`` into ``tmp[j]``."""
    k = dace.symbol("K")
    sdfg = dace.SDFG("smi_nested_column_fold")
    sdfg.add_array("x", [N, k], dace.float64)
    sdfg.add_array("tmp", [N], dace.float64)
    loop = LoopRegion("sweep", "it < K", "it", "it = 0", "it = it + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("fold", is_start_block=True)
    inner = dace.SDFG("inner")
    inner.add_array("a", [N, k], dace.float64)
    inner.add_array("o", [N], dace.float64)
    inner_state = inner.add_state()
    task = inner_state.add_tasklet("f", {"v"}, {"r"}, "r = v")
    inner_state.add_edge(inner_state.add_read("a"), None, task, "v", dace.Memlet("a[j, it]"))
    inner_state.add_edge(task, "r", inner_state.add_write("o"), None, dace.Memlet("o[j]", wcr="lambda p, q: p + q"))
    entry, exit_node = state.add_map("cols", {"j": "0:N"}, schedule=dtypes.ScheduleType.CPU_Multicore)
    nested = state.add_nested_sdfg(inner, {"a"}, {"o"}, symbol_mapping={"j": "j", "it": "it", "N": "N", "K": "K"})
    state.add_memlet_path(state.add_read("x"), entry, nested, dst_conn="a", memlet=dace.Memlet("x[j, it]"))
    state.add_memlet_path(
        nested, exit_node, state.add_write("tmp"), src_conn="o", memlet=dace.Memlet("tmp[j]", wcr="lambda p, q: p + q")
    )
    sdfg.validate()
    return sdfg


# Reproducer: a fold a nested SDFG writes inside the tiled map kept its atomic: the owned-fold mark stopped at the
# nested SDFG node (QE vexx_k's ``tmp[j] += ...`` under the tile loop)
def test_a_fold_a_nested_sdfg_writes_into_the_tile_s_own_column_needs_no_atomic():
    sdfg = column_fold_in_nested_sdfg()
    SupplyNumThreads().apply_pass(sdfg, {})
    assert smi.StripMineInterchange().apply_pass(sdfg, {})
    code = emitted(sdfg)
    assert "__dace_tile" in code and "atomic" not in code, code
    rng = np.random.default_rng(0)
    x = rng.random((37, 5))
    tmp = rng.random(37)
    expected = tmp + x.sum(axis=1)
    sdfg(x=x, tmp=tmp, N=37, K=5)
    np.testing.assert_allclose(tmp, expected, rtol=1e-12)


# Reproducer: the tile loop's exit kept an atomic fold into a column each tile owns, so finalize copied the whole
# array once per thread and added it back with one atomic per element (CLOUDSC's zqpretot, once per level)
def test_a_column_a_tile_owns_takes_no_copy_per_thread():
    sdfg = column_fold_in_nested_sdfg()
    SupplyNumThreads().apply_pass(sdfg, {})
    assert smi.StripMineInterchange().apply_pass(sdfg, {})
    privatize_cpu_scatters(sdfg)
    code = emitted(sdfg)
    assert "__dace_tile" in code and "thread_private" not in code and "atomic" not in code, code
    rng = np.random.default_rng(0)
    x = rng.random((37, 5))
    tmp = rng.random(37)
    expected = tmp + x.sum(axis=1)
    sdfg(x=x, tmp=tmp, N=37, K=5)
    np.testing.assert_allclose(tmp, expected, rtol=1e-12)


@pytest.mark.parametrize(
    "inner, first, second, owned",
    [
        ({}, "j", "j", {"tmp"}),
        ({}, "j", "j + 1", set()),
        ({"k": "0:N"}, "k, j", "k, j", {"tmp"}),
        ({"k": "0:N"}, "k, j", "k + 1, j + 1", set()),
    ],
)
def test_two_folds_of_one_column_own_it_only_at_one_position(inner, first, second, owned):
    """Tiles of ``j`` own ``tmp`` only while its two folds name one element per ``j``: ``tmp[j]`` and ``tmp[j + 1]``
    put neighbouring tiles' threads on one element, and so do ``tmp[k, j]`` and ``tmp[k + 1, j + 1]`` under a map over
    ``k``. A structural check: no program found reaches this through
    :func:`~dace.transformation.passes.cpu_specialization.strip_mine_interchange.tile_local`."""
    sdfg = dace.SDFG("smi_two_folds")
    sdfg.add_array("tmp", [N + 1] * (len(inner) + 1), dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("cols", {"j": "0:N"}, schedule=dtypes.ScheduleType.CPU_Multicore)
    entries, exits = [entry], [exit_node]
    if inner:
        inner_entry, inner_exit = state.add_map("levels", inner, schedule=dtypes.ScheduleType.Sequential)
        state.add_nedge(entry, inner_entry, dace.Memlet())
        entries.append(inner_entry)
        exits.insert(0, inner_exit)
    for index in (first, second):
        task = state.add_tasklet("f", {}, {"r"}, "r = 1.0")
        state.add_nedge(entries[-1], task, dace.Memlet())
        state.add_memlet_path(
            task,
            *exits,
            state.add_write("tmp"),
            src_conn="r",
            memlet=dace.Memlet(f"tmp[{index}]", wcr="lambda p, q: p + q"),
        )
    sdfg.validate()
    statement = smi.Statement(state, entry, [smi.Target(entry, "j", None)])
    assert smi.column_owned_folds(smi.Cut([statement], N, True, 8)) == owned


def test_a_short_axis_under_the_columns_leaves_them_the_vector():
    """Columns that also sum five species are still the innermost axis: cut into blocks, not moved out whole."""
    sdfg = dace.SDFG("columns_over_species")
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_symbol("NL", dace.int64)
    k, nl = dace.symbol("K", dace.int64), dace.symbol("NL", dace.int64)
    sdfg.add_array("a", [k, nl], dace.float64)
    sdfg.add_array("b", [5, nl], dace.float64)
    loop = LoopRegion("levels", "k < K", "k", "k = 1", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("sum", is_start_block=True)
    state.add_mapped_tasklet(
        "sum",
        {"i": "0:NL", "o": "0:5"},
        {"x": dace.Memlet("b[o, i]")},
        "y = x",
        {"y": dace.Memlet("a[k, i]", wcr="lambda u, v: u + v")},
        schedule=dace.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    carry = loop.add_state_after(state, "carry")
    carry.add_mapped_tasklet(
        "carry",
        {"i": "0:NL"},
        {"x": dace.Memlet("a[k - 1, i]"), "z": dace.Memlet("a[k, i]")},
        "y = x + z",
        {"y": dace.Memlet("a[k, i]")},
        schedule=dace.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    SupplyNumThreads().apply_pass(sdfg, {})
    assert smi.StripMineInterchange().apply_pass(sdfg, {}) is not None
    sdfg.validate()

    code = emitted(sdfg)
    assert re.search(r"__dace_tile\)? \* ", code), code

    rng = np.random.default_rng(0)
    a, b = rng.random((4, 700)), rng.random((5, 700))
    expected = a.copy()
    for level in range(1, 4):
        expected[level] += b.sum(axis=0) + expected[level - 1]
    sdfg(a=a, b=b, K=4, NL=700)
    np.testing.assert_allclose(a, expected)


def edges_and_cells(coupled: bool) -> dace.SDFG:
    """``for k: { map (e, p): x[e, k, p] = x[e, k - 1, p] + 1; map (c, p): y[c, k, p] = y[c, k - 1, p] + 1 }``, one state
    each. ``coupled``: the cells read ``x[0, k, p]`` too."""
    sdfg = dace.SDFG(f"smi_edges_and_cells_{coupled}")
    sdfg.add_array("x", ["E", N, "P"], dace.float64)
    sdfg.add_array("y", ["C", N, "P"], dace.float64)
    loop = LoopRegion("levels", "k < N", "k", "k = 1", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    previous = None
    for name, block, extent in (("x", "e", "E"), ("y", "c", "C")):
        state = loop.add_state(f"level_{name}", is_start_block=previous is None)
        if previous is not None:
            loop.add_edge(previous, state, dace.InterstateEdge())
        previous = state
        entry, exit_ = state.add_map(
            f"blocks_{name}", {block: f"0:{extent}", "p": "0:P"}, schedule=dace.ScheduleType.CPU_Multicore
        )
        both = coupled and name == "y"
        step = state.add_tasklet("step", {"a", "b"} if both else {"a"}, {"o"}, "o = a + b" if both else "o = a + 1")
        above = dace.Memlet(f"{name}[{block}, k - 1, p]")
        state.add_memlet_path(state.add_read(name), entry, step, dst_conn="a", memlet=above)
        if both:
            state.add_memlet_path(state.add_read("x"), entry, step, dst_conn="b", memlet=dace.Memlet("x[0, k, p]"))
        here = dace.Memlet(f"{name}[{block}, k, p]")
        state.add_memlet_path(step, exit_, state.add_write(name), src_conn="o", memlet=here)
    propagate_memlets_sdfg(sdfg)
    sdfg.validate()
    return sdfg


# Reproducer: viterbi's column argmax, inside a time loop with other parallel maps, got ``parallel for if(false)``
def test_a_tile_loop_between_other_parallel_maps_runs_in_parallel() -> None:
    """The team's guard counts the iterations its maps share out, and strip-mined there are none left inside."""
    sdfg, levels = lane_carry(point=True)
    steps = LoopRegion("steps", "t < 2", "t", "t = 0", "t = t + 1")
    sdfg.remove_node(levels)
    sdfg.add_node(steps, is_start_block=True)
    fill = steps.add_state("fill", is_start_block=True)
    fill.add_mapped_tasklet(
        "first_row",
        dict(j="0:N"),
        {},
        "a = t",
        {"a": dace.Memlet("A[0, j]")},
        external_edges=True,
        schedule=dace.ScheduleType.CPU_Multicore,
    )
    steps.add_node(levels)
    steps.add_edge(fill, levels, dace.InterstateEdge())
    assert smi.StripMineInterchange().apply_pass(sdfg, {}) == 1
    code = emitted(sdfg)
    assert re.search(r"#pragma omp parallel for\s*\n\s*for \(\w+ __dace_tile", code), code


# Reproducer: ICON's velocity tendencies shared out the 64 columns of a block instead of its 1788 blocks, one column of
# every block per thread, since the level loop computes over edges and over cells
@pytest.mark.parametrize("coupled, teams", [(False, ["C", "E"]), (True, ["P"])])
def test_independent_statements_without_a_common_block_axis_are_tiled_apart(coupled: bool, teams: list[str]) -> None:
    sdfg = edges_and_cells(coupled)
    smi.StripMineInterchange().apply_pass(sdfg, {})
    shared = [n.map for n, state in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    shared = [m.range.size()[0] for m in shared if m.schedule == dace.ScheduleType.CPU_Multicore]
    assert sorted({str(s) for size in shared for s in size.free_symbols} - {"__dace_num_threads"}) == teams
    rng = np.random.default_rng(0)
    x, y = rng.random((5, 9, 33)), rng.random((3, 9, 33))
    want_x, want_y = x.copy(), y.copy()
    for k in range(1, 9):
        want_x[:, k] = want_x[:, k - 1] + 1
        want_y[:, k] = want_y[:, k - 1] + (want_x[0, k] if coupled else 1)
    sdfg(x=x, y=y, E=5, C=3, P=33, N=9)
    assert np.array_equal(x, want_x) and np.array_equal(y, want_y)


if __name__ == "__main__":
    test_a_column_a_tile_owns_takes_no_copy_per_thread()
    test_a_fold_a_nested_sdfg_writes_into_the_tile_s_own_column_needs_no_atomic()
    test_a_short_axis_under_the_columns_leaves_them_the_vector()
