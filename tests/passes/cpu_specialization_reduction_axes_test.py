# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A parallel CPU map that reduces over one of its axes shares out the OTHER axis (tsvc s176).

``for j: for i: a[i] += b[i + n - j - 1] * c[j]`` is one parallel map over ``(j, i)`` resolving the write
to ``a[i]`` over ``j``. Shared out by ``j``, every thread wrote every ``a[i]`` through an ``omp atomic``
(7.1 s against numba's 1.0 s); shared out by ``i``, each thread owns its elements and needs none.
"""

import re

import numpy as np
import pytest

import dace
from dace import dtypes, subsets, symbolic
from dace.libraries.linalg.nodes.solve import Solve
from dace.libraries.standard.nodes.fill import FillLibraryNode
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation import helpers
from dace.transformation.helpers import collapsed_dimensions, get_parent_map_and_loop_scopes
from dace.transformation.passes.analysis.owner_axes import owned_by_iteration
from dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes import DecideCpuParallelAxes, stripe_seed
from dace.transformation.passes.finalize.finalize import finalize_for_target
from dace.transformation.passes.gpu_specialization.scatter_reduce_passes import privatize_cpu_scatters

N = 64


def accumulated_convolution() -> dace.SDFG:
    sdfg = dace.SDFG("cpu_reduction_axes_s176")
    for name in ("a", "b", "c"):
        sdfg.add_array(name, [2 * N], dace.float64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "s176",
        {"j": f"0:{N}", "i": f"0:{N}"},
        {"bv": dace.Memlet(f"b[i + {N} - j - 1]"), "cv": dace.Memlet("c[j]")},
        "out = bv * cv",
        {"out": dace.Memlet("a[i]", wcr="lambda x, y: x + y")},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


def test_the_reduced_axis_becomes_an_inner_sequential_loop_and_the_write_needs_no_atomic():
    sdfg = accumulated_convolution()
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) == 1
    maps = [
        (node.map.params, node.map.schedule)
        for node, _ in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry)
    ]
    assert sorted(maps) == [(["i"], dtypes.ScheduleType.CPU_Multicore), (["j"], dtypes.ScheduleType.Sequential)], maps
    code = "".join(obj.clean_code for obj in sdfg.generate_code())
    assert "atomic" not in code, "the outer map writes disjoint elements, so no write needs an atomic"

    rng = np.random.default_rng(20261006)
    a, b, c = (rng.random(2 * N) for _ in range(3))
    expected = a.copy()
    for j in range(N):
        expected[:N] += b[N - j - 1 : 2 * N - j - 1] * c[j]
    sdfg(a=a, b=b, c=c)
    np.testing.assert_allclose(a, expected, rtol=1e-12)


def test_every_indexing_axis_is_shared_out_in_one_collapsed_map():
    """gem's blocks of points, reduced over atoms: ``sums[128*b + i]`` is indexed by ``b`` and ``i``. Sharing out
    ``b`` alone leaves threads idle when blocks are few; both go into one parallel map, collapsed, ``j`` inside."""
    sdfg = dace.SDFG("cpu_reduction_axes_blocks")
    sdfg.add_symbol("B", dace.int64)
    sdfg.add_array("x", ["128 * B", N], dace.float64)
    sdfg.add_array("sums", ["128 * B"], dace.float64)
    sdfg.add_state().add_mapped_tasklet(
        "block_sums",
        {"b": "0:B", "i": "0:128", "j": f"0:{N}"},
        {"v": dace.Memlet("x[128*b + i, j]")},
        "out = v",
        {"out": dace.Memlet("sums[128*b + i]", wcr="lambda x, y: x + y")},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) == 1
    maps = sorted(
        (node.map.params, node.map.schedule, collapsed_dimensions(node.map))
        for node, _ in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry)
    )
    assert maps == [
        (["b", "i"], dtypes.ScheduleType.CPU_Multicore, 2),
        (["j"], dtypes.ScheduleType.Sequential, 1),
    ], maps
    code = "".join(obj.clean_code for obj in sdfg.generate_code())
    assert "collapse(2)" in code and "atomic" not in code

    x = np.random.default_rng(20261112).random((256, N))
    sums = np.ones(256)
    sdfg(x=x, sums=sums, B=2)
    np.testing.assert_allclose(sums, 1.0 + x.sum(axis=1), rtol=1e-12)


def test_a_reduction_to_one_element_is_left_to_the_openmp_reduction_clause():
    sdfg = dace.SDFG("cpu_reduction_axes_scalar")
    sdfg.add_array("a", [N, N], dace.float64)
    sdfg.add_array("s", [1], dace.float64)
    sdfg.add_state().add_mapped_tasklet(
        "total",
        {"i": f"0:{N}", "j": f"0:{N}"},
        {"v": dace.Memlet("a[i, j]")},
        "out = v",
        {"out": dace.Memlet("s[0]", wcr="lambda x, y: x + y")},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) is None


def fold_atomics(code: str) -> list[str]:
    """The atomics of ``code`` outside the commit of a copy per thread: the fold itself must take none."""
    return [line for line in code.splitlines() if "atomic" in line and "_thread_private_commit" not in line]


def test_a_reduction_indexed_by_a_small_axis_loops_over_it_outside_one_parallel_map():
    """ICON velocity's ``max_abs_vcfl[blk]`` over few blocks, reduced over levels and cells: sharing out the blocks
    leaves the threads idle, so the blocks become the outer loop and the reduced axes one parallel map inside, whose
    write names none of its own parameters and so reduces through a clause on that one element."""
    sdfg = dace.SDFG("cpu_reduction_axes_small_index")
    sdfg.add_symbol("nblks", dace.int64)
    sdfg.add_premise("nblks", dace.PremiseKind.SMALL)
    sdfg.add_array("a", ["nblks", N, N], dace.float64)
    sdfg.add_array("m", ["nblks"], dace.float64)
    sdfg.add_state().add_mapped_tasklet(
        "peak",
        {"b": "0:nblks", "k": f"0:{N}", "i": f"0:{N}"},
        {"v": dace.Memlet("a[b, k, i]")},
        "out = abs(v)",
        {"out": dace.Memlet("m[b]", wcr="lambda x, y: max(x, y)")},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) == 1
    maps = sorted(
        (node.map.params, node.map.schedule)
        for node, _ in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry)
    )
    assert maps == [(["b"], dtypes.ScheduleType.Sequential), (["k", "i"], dtypes.ScheduleType.CPU_Multicore)], maps
    # The inner map folds into the one element ``m[b]``: an OpenMP clause on that element, as for a scalar
    assert privatize_cpu_scatters(sdfg) is None
    code = "".join(obj.clean_code for obj in sdfg.generate_code())
    assert "reduction(max:m[b:1])" in code and not fold_atomics(code), code

    a = np.random.default_rng(7).standard_normal((3, N, N))
    m = np.full(3, -np.inf)
    sdfg(a=a, m=m, nblks=3)
    np.testing.assert_allclose(m, np.abs(a).max(axis=(1, 2)))


def per_atom_forces(name: str, read_back: bool) -> dace.SDFG:
    """``f[:] = 1`` then ``f[i, c] += x[i, k, c]`` over a map ``(i, k)`` around a map over ``c`` (examinimd)."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("x", [N, N, 3], dace.float64)
    sdfg.add_array("f", [N, 3], dace.float64)
    fill = sdfg.add_state()
    fill.add_mapped_tasklet(
        "fill", {"i": f"0:{N}", "c": "0:3"}, {}, "out = 1.0", {"out": dace.Memlet("f[i, c]")}, external_edges=True
    )
    state = sdfg.add_state_after(fill)
    pairs, pairs_exit = state.add_map("pairs", {"i": f"0:{N}", "k": f"0:{N}"})
    comps, comps_exit = state.add_map("comps", {"c": "0:3"})
    inputs = {"v": None, "g": None} if read_back else {"v": None}
    tasklet = state.add_tasklet("force", inputs, {"out": None}, "out = v + g" if read_back else "out = v")
    state.add_memlet_path(state.add_read("x"), pairs, comps, tasklet, dst_conn="v", memlet=dace.Memlet("x[i, k, c]"))
    if read_back:
        state.add_memlet_path(state.add_read("f"), pairs, comps, tasklet, dst_conn="g", memlet=dace.Memlet("f[i, c]"))
    state.add_memlet_path(
        tasklet,
        comps_exit,
        pairs_exit,
        state.add_write("f"),
        src_conn="out",
        memlet=dace.Memlet("f[i, c]", wcr="lambda a, b: a + b"),
    )
    sdfg.validate()
    return sdfg


def test_the_reduced_walk_accumulates_in_a_register_and_resolves_into_the_output_once():
    sdfg = per_atom_forces("cpu_reduction_axes_register_accumulator", read_back=False)
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) == 1
    registers = [n for n, d in sdfg.arrays.items() if d.transient and d.storage == dtypes.StorageType.Register]
    assert len(registers) == 1, sdfg.arrays
    state = list(sdfg.states())[1]
    writes = [e for e in state.edges() if e.data.data == "f" and e.data.wcr is not None]
    assert writes and all(
        isinstance(e.src, nodes.AccessNode) and e.src.data == registers[0] or isinstance(e.src, nodes.MapExit)
        for e in writes
    ), "only the accumulator resolves into f"
    sdfg.validate()

    x = np.random.default_rng(20261112).random((N, N, 3))
    f = np.zeros((N, 3))
    sdfg(x=x, f=f)
    np.testing.assert_allclose(f, 1.0 + x.sum(axis=1), rtol=1e-12)


def test_an_output_the_reduced_walk_reads_keeps_accumulating_in_memory():
    sdfg = per_atom_forces("cpu_reduction_axes_read_back", read_back=True)
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) == 1
    assert not [n for n, d in sdfg.arrays.items() if d.transient and d.storage == dtypes.StorageType.Register]


def versions(sdfg: dace.SDFG) -> dict[str, list[tuple[list[str], dtypes.ScheduleType]]]:
    """The maps of each version :meth:`DecideCpuParallelAxes.version_stripes` made, outermost first."""
    found: dict[str, list[tuple[list[str], dtypes.ScheduleType]]] = {}
    for node, state in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.MapEntry) and state.parent_graph.label in ("stripes", "per_thread_copies"):
            depth = len([e for e in [state.entry_node(node)] if e is not None])
            found.setdefault(state.parent_graph.label, []).append((depth, node.map.params, node.map.schedule))
    return {
        label: [(params, schedule) for _, params, schedule in sorted(maps, key=lambda m: m[0])]
        for label, maps in found.items()
    }


# The stripes pay only when the indexing axis is long: the shape is versioned on the stripe count, the other version
# sharing out the reduced axis with a copy of the output per thread (kmeans' clusters, a short axis)
def test_a_contiguous_indexing_axis_is_shared_out_in_stripes_walked_inside_the_reduced_axis():
    """rayleigh_ritz_rotation's column argmax: ``m[j] = max_i |h[i, j]|`` shares out ``j``, the contiguous axis.
    Whole, each thread walks one column down ``i`` at stride ``N``; in stripes of ``j`` it walks ``i`` outside and
    the stripe inside, along the rows, and still owns every element it writes."""
    sdfg = dace.SDFG("cpu_reduction_axes_column_peak")
    sdfg.add_symbol(symbolic.NUM_THREADS_SYMBOL, dace.int64)
    sdfg.add_array("h", [N, 3 * N], dace.float64)
    sdfg.add_array("m", [3 * N], dace.float64)
    sdfg.add_state().add_mapped_tasklet(
        "peak",
        {"i": f"0:{N}", "j": f"0:{3 * N}"},
        {"v": dace.Memlet("h[i, j]")},
        "out = abs(v)",
        {"out": dace.Memlet("m[j]", wcr="lambda x, y: max(x, y)")},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) == 1
    assert versions(sdfg) == {
        "stripes": [(["tile_j"], dtypes.ScheduleType.CPU_Multicore), (["i", "j"], dtypes.ScheduleType.Sequential)],
        "per_thread_copies": [(["i"], dtypes.ScheduleType.CPU_Multicore), (["j"], dtypes.ScheduleType.Sequential)],
    }, versions(sdfg)
    # Before the copies: the versions are the axes' decision, the copies the lowering of one version
    assert privatize_cpu_scatters(sdfg) == 1
    code = "".join(obj.clean_code for obj in sdfg.generate_code())
    assert "m_thread_private" in code, code
    assert not fold_atomics(code), "each stripe is one iteration's own, and each thread folds into its own copy"

    h = np.random.default_rng(11).standard_normal((N, 3 * N))
    m = np.zeros(3 * N)
    sdfg(h=h, m=m)
    np.testing.assert_allclose(m, np.abs(h).max(axis=0))


# Reproducer: the stripes map and the striped map took different schedules, so their collapse refused and the pass
# raised (gather_columns, a fold over t collapsed with its j and i maps on every target since c7debe6ca8)
def test_stripes_beside_a_second_indexing_axis_collapse_with_it():
    """``out[j, i] += h[t, j, i]`` over ``(t, j, i)``: ``j`` and ``i`` index the write, ``i`` contiguous. ``i`` is
    cut into stripes, which collapse with ``j`` into the shared-out map around the walk over ``t``."""
    sdfg = dace.SDFG("cpu_reduction_axes_stripes_and_rows")
    sdfg.add_symbol(symbolic.NUM_THREADS_SYMBOL, dace.int64)
    sdfg.add_array("h", [2, N, 3 * N], dace.float64)
    sdfg.add_array("out", [N, 3 * N], dace.float64)
    sdfg.add_state().add_mapped_tasklet(
        "fold",
        {"t": "0:2", "j": f"0:{N}", "i": f"0:{3 * N}"},
        {"v": dace.Memlet("h[t, j, i]")},
        "o = v",
        {"o": dace.Memlet("out[j, i]", wcr="lambda x, y: x + y")},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) == 1
    entries = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry)]
    shared = [e for e in entries if e.map.schedule == dtypes.ScheduleType.CPU_Multicore]
    assert len(shared) == 1 and len(shared[0].map.params) == 2, [(e.map.params, e.map.schedule) for e in entries]
    h = np.random.default_rng(12).standard_normal((2, N, 3 * N))
    out = np.zeros((N, 3 * N))
    sdfg(h=h, out=out)
    np.testing.assert_allclose(out, h.sum(axis=0))


def filled_then_summed(name: str, fill_read: str, fold_read: str, fold_write: str) -> tuple[dace.SDFG, nodes.MapEntry]:
    """``map i, j: y[i, j] = 2 * fill_read``, then ``map i, j, r: fold_write += fold_read``, and the latter's entry."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol(symbolic.NUM_THREADS_SYMBOL, dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_array("A", ["K", "M", "M"], dace.float64)
    sdfg.add_array("y", ["M", "M"], dace.float64)
    state = sdfg.add_state()
    fill, fill_exit = state.add_map("fill", {"i": "0:M", "j": "0:M"})
    fold, fold_exit = state.add_map("fold", {"i": "0:M", "j": "0:M", "r": "0:K"})
    seed = state.add_tasklet("seed", {"v"}, {"o"}, "o = 2 * v")
    add = state.add_tasklet("add", {"v"}, {"o"}, "o = v")
    filled = state.add_access("y")
    state.add_memlet_path(state.add_read(fill_read.split("[")[0]), fill, seed, dst_conn="v", memlet=Memlet(fill_read))
    state.add_memlet_path(seed, fill_exit, filled, src_conn="o", memlet=Memlet("y[i, j]"))
    state.add_memlet_path(state.add_read(fold_read.split("[")[0]), fold, add, dst_conn="v", memlet=Memlet(fold_read))
    state.add_memlet_path(
        add, fold_exit, state.add_write("y"), src_conn="o", memlet=Memlet(fold_write, wcr="lambda a, b: a + b")
    )
    state.add_nedge(fill_exit, fold, Memlet())
    sdfg.validate()
    return sdfg, fold


def test_each_stripe_fills_its_elements_right_before_it_sums_into_them():
    """Reproducer (stencil_3d): the fill split off the sum stayed a map of its own beside the stripes, so the whole
    grid was written and then read back."""
    sdfg, _ = filled_then_summed("cpu_reduction_axes_filled_stripes", "A[0, i, j]", "A[r, i, j]", "y[i, j]")
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) == 1
    tops = {
        state.parent_graph.label: [n for n in state.scope_children()[None] if isinstance(n, nodes.MapEntry)]
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry) and state.parent_graph.label in ("stripes", "per_thread_copies")
    }
    assert not any(isinstance(n, nodes.MapEntry) for s in sdfg.states() for n in s.nodes()), (
        "the fill left the outer state"
    )
    assert [n.map.params[0] for n in tops["stripes"]] == ["tile_j"], tops
    [stripes] = [state for node, state in sdfg.all_nodes_recursive() if node is tops["stripes"][0]]
    filling = [n for n in stripes.nodes() if isinstance(n, nodes.Tasklet) and n.label == "seed"]
    assert filling and stripes.entry_node(stripes.entry_node(filling[0])) is tops["stripes"][0], filling
    assert len(tops["per_thread_copies"]) == 2, "the version that shares out the sum fills before it"
    assert all(n.map.schedule == dtypes.ScheduleType.CPU_Multicore for n in tops["per_thread_copies"]), tops
    code = "".join(obj.clean_code for obj in sdfg.generate_code())

    rng = np.random.default_rng(20261226)
    for size in (1, 64):  # too few stripes for two threads, and enough
        a = rng.random((3, size, size))
        y = np.full((size, size), np.nan)
        sdfg(A=a, y=y, M=size, K=3)
        np.testing.assert_allclose(y, 2 * a[0] + a.sum(axis=0), rtol=1e-12, err_msg=code)


@pytest.mark.parametrize(
    "fill_read, fold_read, fold_write",
    [
        ("A[0, i, j]", "y[0, 0]", "y[i, j]"),
        ("y[0, 0]", "A[r, i, j]", "y[i, j]"),
        ("A[0, i, j]", "A[r, i, j]", "y[j, i]"),
    ],
    ids=["the sum reads the filled array", "the fill reads another element of it", "the sum adds into other elements"],
)
def test_a_fill_the_sum_cannot_follow_stripe_by_stripe_stays_apart(fill_read: str, fold_read: str, fold_write: str):
    sdfg, fold = filled_then_summed("cpu_reduction_axes_filled_apart", fill_read, fold_read, fold_write)
    assert stripe_seed(sdfg.start_block, fold, {"i", "j"}) is None


def project_rows(name: str) -> dace.SDFG:
    """``S[k, i] += A[k, j] * B[j, i]`` over ``(k, i, j)``."""
    K, I, J = (dace.symbol(name, dace.int64, positive=True) for name in ("K", "I", "J"))
    sdfg = dace.SDFG(name)
    sdfg.add_symbol(symbolic.NUM_THREADS_SYMBOL, dace.int64)
    sdfg.add_array("A", [K, J], dace.float64)
    sdfg.add_array("B", [J, I], dace.float64)
    sdfg.add_array("S", [K, I], dace.float64)
    sdfg.add_state().add_mapped_tasklet(
        "project",
        {"k": "0:K", "i": "0:I", "j": "0:J"},
        {"a": dace.Memlet("A[k, j]"), "b": dace.Memlet("B[j, i]")},
        "s = a * b",
        {"s": dace.Memlet("S[k, i]", wcr="lambda x, y: x + y")},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    return sdfg


# Reproducer: the version test counted the stripes of i alone, so S[k, i] over many k and a short i took the copies:
# OpenMP's array reduction over the few projectors j (qe_regterg CPU zero config, 17.8 ms to 42.6 ms on GH200)
def test_the_stripe_count_includes_the_indexing_axes_collapsed_with_the_stripes():
    """``k`` and ``i`` index the write, ``i`` is cut into stripes collapsed with ``k``. With ``K = 64`` rows and one
    stripe of ``I = 8``, the stripes give 16 threads work."""
    sdfg = project_rows("cpu_reduction_axes_rows_and_stripes")
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) == 1
    [versioned] = [
        block
        for block in sdfg.all_control_flow_blocks(recursive=True)
        if isinstance(block, ConditionalBlock) and block.label.endswith("stripes_or_copies")
    ]
    condition = symbolic.pystr_to_symbolic(versioned.branches[0][0].as_string)
    at = {symbolic.symbol(name): value for name, value in (("K", 64), ("I", 8), ("J", 64))}
    at[symbolic.symbol(symbolic.NUM_THREADS_SYMBOL)] = 16
    assert bool(condition.subs(at)), condition

    rng = np.random.default_rng(20261207)
    a, b = rng.random((64, 64)), rng.random((64, 8))
    s = np.zeros((64, 8))
    sdfg(A=a, B=b, S=s, K=64, I=8, J=64)
    np.testing.assert_allclose(s, a @ b, rtol=1e-12)


# Reproducer: the stripes were cut for the whole team although the rows beside them fill it (stencil_4d, 8 threads:
# 57 ms, 26 ms in 1.1.10)
def test_an_axis_beside_enough_rows_is_not_cut_for_the_team():
    """``i`` of 96 columns stays whole beside ``K = 64`` rows for 8 threads, and is cut into 8 beside one row."""
    sdfg = project_rows("cpu_reduction_axes_rows_fill_the_team")
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) == 1
    [width] = [
        symbolic.pystr_to_symbolic(value)
        for nested in sdfg.all_sdfgs_recursive()
        for edge in nested.all_interstate_edges()
        for name, value in edge.data.assignments.items()
        if name == "i_stripe_width"
    ]
    # The maps name the width and do not spell it out: the innermost bound is evaluated on every iteration
    ranges = [str(n.map.range) for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    assert any("i_stripe_width" in r for r in ranges) and not any("int_ceil" in r for r in ranges), ranges
    at = {symbolic.symbol("I"): 96, symbolic.symbol(symbolic.NUM_THREADS_SYMBOL): 8}
    widths = [int(width.subs(at | {symbolic.symbol("K"): rows})) for rows in (64, 1)]
    assert widths == [96, 12], width


# Reproducer: only b ran inside r, so every step of k opened the rows of all neighbours for one short row of b each
# (vector_stencil_4d, rows of 8, 1 thread: 284 ms, 54 ms in 1.1.10)
@pytest.mark.parametrize(
    ("read", "inside"), [("x[Max(i - r, 0), k, b]", ["r", "k", "b"]), ("x[i, k, b]", ["k", "r", "b"])]
)
def test_a_second_axis_runs_inside_a_sum_whose_reads_move_between_rows(read: str, inside: list[str]):
    """``out[i, k, b] += w[r, k] * x[...]``: ``k`` joins ``b`` inside ``r`` when ``r`` picks the row, else it is shared
    out."""
    sdfg = dace.SDFG(f"cpu_reduction_axes_rows_{'_'.join(inside)}")
    sdfg.add_symbol(symbolic.NUM_THREADS_SYMBOL, dace.int64)
    rows, columns, taps = N, 3 * N, 5
    for name in ("x", "out"):
        sdfg.add_array(name, [rows, columns, columns], dace.float64)
    sdfg.add_array("w", [taps, columns], dace.float64)
    sdfg.add_state().add_mapped_tasklet(
        "stencil",
        {"i": f"0:{rows}", "k": f"0:{columns}", "b": f"0:{columns}", "r": f"0:{taps}"},
        {"a": dace.Memlet("w[r, k]"), "v": dace.Memlet(read)},
        "o = a * v",
        {"o": dace.Memlet("out[i, k, b]", wcr="lambda p, q: p + q")},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) == 1
    walked = [
        node.map.params
        for node, _ in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry) and "b" in node.map.params and "tile_b" not in node.map.params
    ]
    assert [p for p in walked[0] if p != "i"] == [p for p in inside if p in walked[0]], walked
    assert ("k" in walked[0]) == (inside[0] == "r"), walked

    rng = np.random.default_rng(20261223)
    x, w = rng.random((rows, columns, columns)), rng.random((taps, columns))
    out = np.zeros((rows, columns, columns))
    sdfg(x=x, w=w, out=out)
    source = [np.maximum(np.arange(rows) - r, 0) if inside[0] == "r" else np.arange(rows) for r in range(taps)]
    np.testing.assert_allclose(out, sum(w[r, :, None] * x[source[r]] for r in range(taps)), rtol=1e-12)


# Reproducer: the rows of 287 of conv_3d were cut in two for the cache although the planes fill 64 threads, and every
# step of the window walked half rows (64 threads: 63 ms, 44 ms in 1.1.10)
def test_the_rows_of_a_plane_walked_inside_a_sum_are_cut_for_idle_threads_only():
    """``out[i, k, b] += w[r] * x[Max(i - r, 0), k, b]``: with 287 planes for 64 threads ``b`` stays whole, with 4 planes
    it is cut into 16 shares."""
    sdfg = dace.SDFG("cpu_reduction_axes_whole_rows_of_a_plane")
    for name in ("P", "C", symbolic.NUM_THREADS_SYMBOL):
        sdfg.add_symbol(name, dace.int64)
    for name in ("x", "out"):
        sdfg.add_array(name, ["P", "C", "C"], dace.float64)
    sdfg.add_array("w", [5], dace.float64)
    sdfg.add_state().add_mapped_tasklet(
        "stencil",
        {"i": "0:P", "k": "0:C", "b": "0:C", "r": "0:5"},
        {"a": dace.Memlet("w[r]"), "v": dace.Memlet("x[Max(i - r, 0), k, b]")},
        "o = a * v",
        {"o": dace.Memlet("out[i, k, b]", wcr="lambda p, q: p + q")},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) == 1
    [width] = [
        symbolic.pystr_to_symbolic(value)
        for nested in sdfg.all_sdfgs_recursive()
        for edge in nested.all_interstate_edges()
        for name, value in edge.data.assignments.items()
        if name == "b_stripe_width"
    ]
    at = {symbolic.symbol("C"): 287, symbolic.symbol(symbolic.NUM_THREADS_SYMBOL): 64}
    stripes = [-(-287 // int(width.subs(at | {symbolic.symbol("P"): planes}))) for planes in (287, 4)]
    assert stripes[0] == 1 and 8 < stripes[1] <= 16, width


# Reproducer: conv_3d summed its window in a register and opened every row of the window for each element (24 threads:
# 184 ms, 82 ms in 1.1.10)
@pytest.mark.parametrize(("rows", "striped"), [(3, True), (1, False)])
def test_a_tie_goes_to_the_output_axis_only_when_the_sum_moves_between_rows(rows: int, striped: bool):
    """``out[i, b] += w[r, s] * x[i + r, b + s]``: ``b`` and ``s`` are both contiguous. ``b`` runs innermost, in stripes,
    when ``r`` moves the read to another row. Without ``r`` the sum over ``s`` stays in a register."""
    sdfg = dace.SDFG(f"cpu_reduction_axes_window_{rows}")
    sdfg.add_symbol(symbolic.NUM_THREADS_SYMBOL, dace.int64)
    lines, columns, taps = N, 3 * N, 3
    sdfg.add_array("x", [lines + rows - 1, columns + taps - 1], dace.float64)
    sdfg.add_array("out", [lines, columns], dace.float64)
    window = {"r": f"0:{rows}", "s": f"0:{taps}"} if striped else {"s": f"0:{taps}"}
    sdfg.add_array("w", [rows, taps], dace.float64)
    row = "r" if striped else "0"
    sdfg.add_state().add_mapped_tasklet(
        "window",
        {"i": f"0:{lines}", "b": f"0:{columns}", **window},
        {"a": dace.Memlet(f"w[{row}, s]"), "v": dace.Memlet(f"x[i + {row}, b + s]")},
        "o = a * v",
        {"o": dace.Memlet("out[i, b]", wcr="lambda p, q: p + q")},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) == 1
    params = [p for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry) for p in n.map.params]
    assert ("tile_b" in params) == striped, params

    rng = np.random.default_rng(20261223)
    x, w = rng.random((lines + rows - 1, columns + taps - 1)), rng.random((rows, taps))
    out = np.zeros((lines, columns))
    sdfg(x=x, w=w, out=out)
    expected = sum(w[r, s] * x[r : r + lines, s : s + columns] for r in range(rows) for s in range(taps))
    np.testing.assert_allclose(out, expected, rtol=1e-12)


npoints, dim, nclusters, niter = (
    dace.symbol(name, dace.int64, positive=True) for name in ("npoints", "dim", "nclusters", "niter")
)


@dace.program
def kmeans(X: dace.float64[npoints, dim], centroids: dace.float64[nclusters, dim], xs: dace.float64[npoints, 1]):
    """HPCAgent-Bench's kmeans as its numpy translator spells it, with ``x_sqnorm`` returned in ``xs``."""
    ids = np.arange(nclusters)
    squares = X * X
    sums = np.empty((npoints, 1), squares.dtype)
    for k in range(npoints):
        sums[k, 0] = 0
        for j in range(dim):
            sums[k, 0] = sums[k, 0] + squares[k, j]
    x_sqnorm = sums
    for iteration in range(niter):
        c_sqnorm = np.sum(centroids * centroids, axis=1)
        dist = x_sqnorm - 2.0 * (X @ centroids.T) + c_sqnorm[None, :]
        labels = np.empty((npoints,), np.int64)
        for k in range(npoints):
            best = dist[k, 0]
            labels[k] = 0
            for j in range(1, nclusters):
                if dist[k, j] < best:
                    best = dist[k, j]
                    labels[k] = j
        onehot = (labels[:, None] == ids[None, :]).astype(X.dtype)
        counts = np.empty((nclusters,), onehot.dtype)
        for c in range(nclusters):
            counts[c] = 0
            for k in range(npoints):
                counts[c] = counts[c] + onehot[k, c]
        centroids[:] = onehot.T @ X / np.maximum(counts[:, None], 1.0)
    xs[:] = x_sqnorm


# Reproducer: the walk over j folded into x_sqnorm[k] through an omp atomic although the map over k gives every
# element to one thread (kmeans, L recheck 927127)
def test_a_fold_into_an_element_its_iteration_owns_needs_no_atomic():
    from dace.transformation.passes.canonicalize.pipeline import canonicalize
    from dace.transformation.passes.finalize.finalize import finalize_for_target

    sdfg = kmeans.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu")
    code = "".join(obj.clean_code for obj in sdfg.generate_code())
    atomic = [line for line in code.splitlines() if "reduce_atomic" in line and "x_sqnorm" in line]
    assert not atomic, "every element of x_sqnorm has one writing iteration of the parallel map"

    rng = np.random.default_rng(20261129)
    X, centroids = rng.random((300, 5)), rng.random((4, 5))
    xs = np.zeros((300, 1))
    sdfg(X=X, centroids=centroids, xs=xs, npoints=300, dim=5, nclusters=4, niter=2)
    np.testing.assert_allclose(xs, (X * X).sum(axis=1, keepdims=True), rtol=1e-12)


# Reproducer: counts = sum(onehot, axis=0) shared its clusters out and walked the points inside, each thread writing a
# column of onehot nclusters apart: the stride tie with labels[i0] refused the stripes, and so did the thread count
# pruned before the decision (kmeans, L sweep Lg106 guillotined at 0.5x)
# Reproducer: without the CPU collapse (21aa5aa378) the points map fills a row buffer its plane maps read and copies it
# out to onehot[i0, :]; the level demotion scored only the planes, so it ran the points one by one inside a map over
# the clusters, a column of onehot per thread again
def test_a_column_sum_beside_a_row_read_is_striped_along_the_columns():
    from dace.transformation.passes.canonicalize.pipeline import canonicalize
    from dace.transformation.passes.finalize.finalize import finalize_for_target

    sdfg = kmeans.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu")
    folds = [
        (node, owner)
        for node, owner in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry)
        and owner.entry_node(node) is not None
        and any(e.data.data == "counts" and e.data.wcr is not None for e in owner.in_edges(owner.exit_node(node)))
    ]
    assert folds, "counts is folded into one cluster at a time inside a map"
    # Collapsed to [points, clusters], the fold is versioned on the stripe count: with a few clusters the points are
    # shared out, every thread walking whole rows of onehot into its own copy of counts
    shared = [
        node
        for node, owner in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry)
        and owner.entry_node(node) is None
        and node.map.schedule == dtypes.ScheduleType.CPU_Multicore
        and any(
            e.data.data == "counts_thread_private" and e.data.wcr is not None
            for e in owner.in_edges(owner.exit_node(node))
        )
    ]
    assert len(shared) == 1, shared
    assert shared[0].map.range.size() == [npoints], shared[0].map.range

    rng = np.random.default_rng(20261130)
    X, centroids = rng.random((300, 5)), rng.random((4, 5))
    expected = centroids.copy()
    for iteration in range(2):
        labels = np.argmin(((X[:, None, :] - expected[None, :, :]) ** 2).sum(axis=2), axis=1)
        onehot = (labels[:, None] == np.arange(4)[None, :]).astype(X.dtype)
        expected = onehot.T @ X / np.maximum(onehot.sum(axis=0)[:, None], 1.0)
    xs = np.zeros((300, 1))
    sdfg(X=X, centroids=centroids, xs=xs, npoints=300, dim=5, nclusters=4, niter=2)
    np.testing.assert_allclose(centroids, expected, rtol=1e-12)


NSPECIES = dace.symbol("NSPECIES", dace.int64, positive=True)


@dace.program
def guarded_species_sum(
    q: dace.float64[NSPECIES, npoints], f: dace.bool_[npoints], w: dace.float64[npoints], acc: dace.float64[npoints]
):
    for s, j in dace.map[0:NSPECIES, 0:npoints]:
        if f[j]:
            acc[j] += q[s, j] * w[j]
        else:
            acc[j] += q[s, j]


# Reproducer: ICON graupel's species sum, guarded per column, folded into arr175[j] through an omp atomic although the
# stripes over j give each column to one thread: the stripe split marked only the folds outside the guard's nested SDFG
def test_a_guarded_fold_inside_the_column_stripes_needs_no_atomic():
    from dace.transformation.passes.canonicalize.pipeline import canonicalize
    from dace.transformation.passes.finalize.finalize import finalize_for_target

    sdfg = guarded_species_sum.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu")
    code = "".join(obj.clean_code for obj in sdfg.generate_code())
    assert "atomic" not in code, code

    rng = np.random.default_rng(20261130)
    q, f, w = rng.random((6, 1000)), rng.random(1000) < 0.5, rng.random(1000)
    acc = rng.random(1000)
    expected = acc + np.where(f, (q * w).sum(axis=0), q.sum(axis=0))
    sdfg(q=q, f=f, w=w, acc=acc, npoints=1000, NSPECIES=6)
    np.testing.assert_allclose(acc, expected, rtol=1e-12)


def test_only_an_element_per_iteration_counts_as_owned():
    assert owned_by_iteration(dace.subsets.Range.from_string("j + 1, i"), ["i", "j"])
    assert not owned_by_iteration(dace.subsets.Range.from_string("i + j, 0"), ["i", "j"]), "i + j repeats"
    assert not owned_by_iteration(dace.subsets.Range.from_string("0, i"), ["i", "j"]), "every j writes s[0, i]"
    assert not owned_by_iteration(dace.subsets.Range.from_string("i, 0:4"), ["i"]), "a row, not an element"


# Reproducer: a fold into a row-major flattened ``out[(i * NH + j) * NH + k]`` kept its atomic in the stripes, as the
# one dimension names three axes (QE vexx_k's ``arr66[i * nh^2 + j * nh + k] += ...``)
@pytest.mark.parametrize("contiguous", ["l", "k"])
def test_a_fold_into_a_flattened_element_the_axes_own_needs_no_atomic(contiguous):
    """``a`` contiguous in the reduced ``l`` sums in a register per element, in ``k`` it is folded in stripes of ``k``."""
    na, nh, mb = (dace.symbol(name, dtype=dace.int64, positive=True) for name in ("NA", "NH", "MB"))
    sdfg = dace.SDFG(f"cpu_reduction_axes_flattened_{contiguous}")
    sdfg.add_array("a", [na, nh, nh, mb] if contiguous == "l" else [na, nh, mb, nh], dace.float64)
    sdfg.add_array("b", [na, mb], dace.float64)
    sdfg.add_array("out", [na * nh * nh], dace.float64)
    sdfg.add_state().add_mapped_tasklet(
        "flat_fold",
        {"i": "0:NA", "j": "0:NH", "k": "0:NH", "l": "0:MB"},
        {"x": dace.Memlet("a[i, j, k, l]" if contiguous == "l" else "a[i, j, l, k]"), "y": dace.Memlet("b[i, l]")},
        "o = x * y",
        {"o": dace.Memlet("out[(i * NH + j) * NH + k]", wcr="lambda p, q: p + q")},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) == 1
    # The original layout: no stripes, since k strides through a. The top map over (i, j, k) owns its elements
    top = "tile" if contiguous == "k" else "i"
    owned = [
        edge
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry) and node.map.params[0].startswith(top) and state.entry_node(node) is None
        for edge in (
            state.scope_subgraph(node, include_entry=False, include_exit=False).edges()
            if contiguous == "k"
            else state.in_edges(state.exit_node(node)) + state.out_edges(state.exit_node(node))
        )
        if edge.data.wcr is not None
    ]
    assert bool(versions(sdfg)) is (contiguous == "k")
    assert owned and all(edge.data.wcr_nonatomic for edge in owned), "the fold has one writer per element"
    rng = np.random.default_rng(20261201)
    a, b, out = rng.random((3, 4, 4, 5) if contiguous == "l" else (3, 4, 5, 4)), rng.random((3, 5)), rng.random(48)
    expected = out + np.einsum("ijkl,il->ijk" if contiguous == "l" else "ijlk,il->ijk", a, b).reshape(-1)
    sdfg(a=a, b=b, out=out, NA=3, NH=4, MB=5)
    np.testing.assert_allclose(out, expected, rtol=1e-12)


def test_a_flattened_index_is_owned_only_when_the_strides_nest():
    ranges = {"i": (0, 2, 1), "j": (0, 3, 1)}
    assert owned_by_iteration(dace.subsets.Range.from_string("4 * i + j"), ["i", "j"], ranges)
    assert not owned_by_iteration(dace.subsets.Range.from_string("3 * i + j"), ["i", "j"], ranges), "rows overlap"
    assert not owned_by_iteration(dace.subsets.Range.from_string("4 * i + j"), ["i", "j"]), "extents unknown"


def test_a_map_of_few_iterations_hands_the_team_to_the_inner_map_that_owns_the_sums():
    """contour_integral's ``Tz[i, j] += zz[n] * Ham[n, i, j]`` over three ``n``: each thread copied the whole matrix."""
    sdfg = dace.SDFG("cpu_reduction_axes_few_trips")
    for symbol in ("K", "M"):
        sdfg.add_symbol(symbol, dace.int64)
    sdfg.add_array("ham", ["K", "M", "M"], dace.float64)
    sdfg.add_array("weight", ["K"], dace.float64)
    sdfg.add_array("total", ["M", "M"], dace.float64)
    sdfg.add_scalar("factor", dace.float64, transient=True)
    state = sdfg.add_state()
    outer, outer_exit = state.add_map("terms", {"n": "0:K"})
    inner, inner_exit = state.add_map("matrix", {"i": "0:M", "j": "0:M"})
    root = state.add_tasklet("root", {"w"}, {"f"}, "f = w * w")
    scaled = state.add_tasklet("scaled", {"f", "h"}, {"out"}, "out = f * h")
    factor = state.add_access("factor")
    state.add_memlet_path(state.add_read("weight"), outer, root, dst_conn="w", memlet=dace.Memlet("weight[n]"))
    state.add_edge(root, "f", factor, None, dace.Memlet("factor[0]"))
    state.add_memlet_path(factor, inner, scaled, dst_conn="f", memlet=dace.Memlet("factor[0]"))
    state.add_memlet_path(state.add_read("ham"), outer, inner, scaled, dst_conn="h", memlet=dace.Memlet("ham[n, i, j]"))
    fold = dace.Memlet("total[i, j]", wcr="lambda x, y: x + y")
    state.add_memlet_path(scaled, inner_exit, outer_exit, state.add_write("total"), src_conn="out", memlet=fold)
    sdfg.validate()

    assert DecideCpuParallelAxes().apply_pass(sdfg, {})
    shared = {
        tuple(node.map.params)
        for node, _ in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.CPU_Multicore
    }
    assert ("n",) in shared, "many iterations still share out"
    assert any("i" in params for params in shared), shared
    privatize_cpu_scatters(sdfg)
    rng = np.random.default_rng(20261223)
    for terms in (1, 3, 300):
        ham, weight, total = rng.random((terms, 20, 20)), rng.random(terms), rng.random((20, 20))
        expected = total + np.einsum("n,nij->ij", weight**2, ham)
        sdfg(ham=ham, weight=weight, total=total, K=terms, M=20)
        np.testing.assert_allclose(total, expected, rtol=1e-12)


def spinor_folds(nested: bool, block: tuple[str, str] = ("bands", "waves")) -> dace.SDFG:
    """``out[j, p * stride + i] += scaled[j, i]`` for ``p < P``, ``scaled`` filled by a map of the same body: per spinor
    component ``p``, one ``block`` of bands and waves, in a nested SDFG or directly in the map over ``p``."""
    sizes = {name: dace.symbol(name, dace.int64) for name in ("P", "bands", "waves", "stride")}
    shape = [sizes["bands"], sizes["P"] * sizes["stride"]]
    sdfg = dace.SDFG(f"spinor_folds_{'nested' if nested else 'direct'}")
    body = dace.SDFG("component") if nested else sdfg
    for graph in dict.fromkeys((sdfg, body)):
        for name in sizes:
            graph.add_symbol(name, dace.int64)
        graph.add_array("psi", shape, dace.float64)
        graph.add_array("out", shape, dace.float64)
    if nested:
        body.add_symbol("p", dace.int64)
    body.add_transient("scaled", [sizes["bands"], sizes["waves"]], dace.float64)
    state = sdfg.add_state()
    outer, outer_exit = state.add_map("components", {"p": "0:P"})
    inside = body.add_state() if nested else state
    before, behind = ([], []) if nested else ([outer], [outer_exit])
    ranges = {"j": f"0:{block[0]}", "i": f"0:{block[1]}"}
    fill, fill_exit = inside.add_map("fill", ranges)
    fold, fold_exit = inside.add_map("fold", ranges)
    twice = inside.add_tasklet("twice", {"a"}, {"b"}, "b = 2 * a")
    add = inside.add_tasklet("add", {"a"}, {"b"}, "b = a")
    scaled = inside.add_access("scaled")
    element = dace.Memlet("psi[j, p * stride + i]")
    inside.add_memlet_path(inside.add_read("psi"), *before, fill, twice, dst_conn="a", memlet=element)
    inside.add_memlet_path(twice, fill_exit, scaled, src_conn="b", memlet=dace.Memlet("scaled[j, i]"))
    inside.add_memlet_path(scaled, fold, add, dst_conn="a", memlet=dace.Memlet("scaled[j, i]"))
    written = dace.Memlet("out[j, p * stride + i]", wcr="lambda x, y: x + y")
    inside.add_memlet_path(add, fold_exit, *behind, inside.add_write("out"), src_conn="b", memlet=written)
    if nested:
        node = state.add_nested_sdfg(body, {"psi"}, {"out"}, {name: name for name in (*sizes, "p")})
        whole = dace.Memlet(f"psi[0:{shape[0]}, 0:{shape[1]}]")
        state.add_memlet_path(state.add_read("psi"), outer, node, dst_conn="psi", memlet=whole)
        block = dace.Memlet("out[0:bands, p * stride:p * stride + waves]", wcr="lambda x, y: x + y")
        state.add_edge(node, "out", outer_exit, "IN_out", block)
        everything = dace.Memlet(f"out[0:{shape[0]}, 0:{shape[1]}]", wcr="lambda x, y: x + y")
        state.add_edge(outer_exit, "OUT_out", state.add_write("out"), None, everything)
        outer_exit.add_in_connector("IN_out")
        outer_exit.add_out_connector("OUT_out")
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("nested", [False, True])
def test_a_short_axis_of_blocks_it_may_not_own_hands_the_team_to_the_maps_inside(nested: bool):
    """Reproducer (qe_cegterg): the team shared out the one or two spinor components, into copies it added back, and one
    thread did the work over bands and plane waves. On fewer components than threads, the maps inside share out."""
    sdfg = spinor_folds(nested)
    assert DecideCpuParallelAxes().apply_pass(sdfg, {})
    schedules = {
        region.label: {
            node.map.label: node.map.schedule
            for node, _ in region.all_nodes_recursive()
            if isinstance(node, nodes.MapEntry)
        }
        for region in sdfg.all_control_flow_regions(recursive=True)
        if region.label in ("few_trips", "many_trips")
    }
    team, in_order = dtypes.ScheduleType.CPU_Multicore, dtypes.ScheduleType.Sequential
    assert schedules == {
        "few_trips": {"components": in_order, "fill": team, "fold": team},
        "many_trips": {"components": team, "fill": in_order, "fold": in_order},
    }
    privatize_cpu_scatters(sdfg)
    rng = np.random.default_rng(20261224)
    for components in (1, 2, 100):
        psi, out = rng.random((7, components * 30)), rng.random((7, components * 30))
        expected = out.copy()
        for p in range(components):
            expected[:, p * 30 : p * 30 + 25] += 2 * psi[:, p * 30 : p * 30 + 25]
        sdfg(psi=psi, out=out, P=components, bands=7, waves=25, stride=30)
        np.testing.assert_allclose(out, expected, rtol=1e-12)


# Reproducer: omen_distributed and scattering_self_energies fold blocks of 10 x 10 orbitals. The version for few trips
# gave the team to maps of 100 iterations, too few to pay for a region
@pytest.mark.parametrize(("block", "versioned"), [(("10", "10"), False), (("16", "16"), True)])
def test_maps_inside_with_too_few_literal_iterations_get_no_version_of_their_own(
    block: tuple[str, str], versioned: bool
):
    sdfg = spinor_folds(nested=True, block=block)
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    assert ("few_trips" in {region.label for region in sdfg.all_control_flow_regions(recursive=True)}) == versioned
    if not versioned:
        code = sdfg.generate_code()[0].clean_code
        [pragma] = [line.strip() for line in code.splitlines() if "#pragma omp parallel" in line]
        following = code[code.index(pragma) :].split("for (", 1)[1]
        assert following.split("{")[0].count("p < P") == 1, code


def test_a_library_node_in_a_short_axis_keeps_its_team():
    """Reproducer (qe_cegterg): under a map, also a sequential one, the products and copies of a spinor component expand
    to sequential loops. In the version for few components they are in a loop, and share out."""
    sdfg = spinor_folds(nested=True)
    body = next(node.sdfg for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.NestedSDFG))
    [state] = body.states()
    clear = body.add_state_before(state, "clear")
    fill = FillLibraryNode("clear_scaled")
    clear.add_node(fill)
    whole = dace.Memlet("scaled[0:bands, 0:waves]")
    clear.add_edge(fill, FillLibraryNode.OUTPUT_CONNECTOR_NAME, clear.add_write("scaled"), None, whole)
    sdfg.validate()

    assert DecideCpuParallelAxes().apply_pass(sdfg, {})
    enclosing = {
        region.label: {
            type(scope)
            for node, parent in region.all_nodes_recursive()
            if isinstance(node, FillLibraryNode)
            for scope in get_parent_map_and_loop_scopes(parent.sdfg, node, parent)
        }
        for region in sdfg.all_control_flow_regions(recursive=True)
        if region.label in ("few_trips", "many_trips")
    }
    assert enclosing == {"few_trips": {LoopRegion}, "many_trips": {nodes.MapEntry}}


def test_a_library_node_in_a_map_of_two_dimensions_keeps_its_team():
    """Reproducer (conv2d's product per tap ``(ky, kx)``): only the first dimension became a loop, the second was lost."""
    sdfg = dace.SDFG("cpu_reduction_axes_two_dimensional_taps")
    for symbol in ("KY", "KX", "M"):
        sdfg.add_symbol(symbol, dace.int64)
    sdfg.add_array("weight", ["KY", "KX"], dace.float64)
    sdfg.add_array("total", ["M", "M"], dace.float64)
    sdfg.add_transient("product", ["M", "M"], dace.float64)
    state = sdfg.add_state()
    taps, taps_exit = state.add_map("taps", {"ky": "0:KY", "kx": "0:KX"})
    clear = FillLibraryNode("clear")
    state.add_node(clear)
    fold, fold_exit = state.add_map("fold", {"i": "0:M", "j": "0:M"})
    add = state.add_tasklet("add", {"w", "x"}, {"out"}, "out = w + x")
    product = state.add_access("product")
    state.add_nedge(taps, clear, dace.Memlet())
    state.add_edge(clear, FillLibraryNode.OUTPUT_CONNECTOR_NAME, product, None, dace.Memlet("product[0:M, 0:M]"))
    state.add_memlet_path(state.add_read("weight"), taps, fold, add, dst_conn="w", memlet=dace.Memlet("weight[ky, kx]"))
    state.add_memlet_path(product, fold, add, dst_conn="x", memlet=dace.Memlet("product[i, j]"))
    owned = dace.Memlet("total[i, j]", wcr="lambda x, y: x + y")
    state.add_memlet_path(add, fold_exit, taps_exit, state.add_write("total"), src_conn="out", memlet=owned)
    sdfg.validate()

    assert DecideCpuParallelAxes().apply_pass(sdfg, {})
    sdfg.validate()

    loops = {
        region.loop_variable
        for region in sdfg.all_control_flow_regions(recursive=True)
        if isinstance(region, LoopRegion)
    }
    assert loops == {"ky", "kx"}
    privatize_cpu_scatters(sdfg)
    rng = np.random.default_rng(20261224)
    for size in (20, 600):
        weight, total = rng.random((3, 3)), rng.random((size, size))
        expected = total + weight.sum()
        sdfg(weight=weight, total=total, KY=3, KX=3, M=size)
        np.testing.assert_allclose(total, expected, rtol=1e-12)


def test_no_transient_is_renamed_when_one_of_the_inner_maps_cannot_have_its_own():
    """``left``'s ``t`` could be its own, ``right``'s ``u`` could not: a later state reads what it left."""
    sdfg = dace.SDFG("cpu_reduction_axes_all_or_nothing")
    for symbol in ("K", "M"):
        sdfg.add_symbol(symbol, dace.int64)
    sdfg.add_array("a", ["K", "M"], dace.float64)
    sdfg.add_array("last", [2], dace.float64)
    state = sdfg.add_state()
    outer, outer_exit = state.add_map("terms", {"n": "0:K"})
    read = state.add_read("a")
    for label, scalar in (("left", "t"), ("right", "u")):
        sdfg.add_array(label, ["M"], dace.float64)
        sdfg.add_scalar(scalar, dace.float64, transient=True)
        inner, inner_exit = state.add_map(label, {"i": "0:M"})
        square = state.add_tasklet("square", {"x"}, {"out"}, "out = x * x")
        add = state.add_tasklet("add", {"x"}, {"out"}, "out = x")
        access = state.add_access(scalar)
        state.add_memlet_path(read, outer, inner, square, dst_conn="x", memlet=dace.Memlet("a[n, i]"))
        state.add_edge(square, "out", access, None, dace.Memlet(f"{scalar}[0]"))
        state.add_edge(access, None, add, "x", dace.Memlet(f"{scalar}[0]"))
        fold = dace.Memlet(f"{label}[i]", wcr="lambda x, y: x + y")
        state.add_memlet_path(add, inner_exit, outer_exit, state.add_write(label), src_conn="out", memlet=fold)
    later = sdfg.add_state_after(state, "later")
    seven = later.add_tasklet("seven", set(), {"out"}, "out = 7.0")
    fresh = later.add_access("t")
    later.add_edge(seven, "out", fresh, None, dace.Memlet("t[0]"))
    later.add_edge(fresh, None, later.add_write("last"), None, dace.Memlet("t[0] -> [0]"))
    later.add_edge(later.add_read("u"), None, later.add_write("last"), None, dace.Memlet("u[0] -> [1]"))
    sdfg.validate()

    DecideCpuParallelAxes().apply_pass(sdfg, {})

    assert {name for name, desc in sdfg.arrays.items() if desc.transient} == {"t", "u"}


# Reproducer: qe_cegterg's grids per spinor component, in a nested SDFG in the map over the components
@pytest.mark.parametrize("nested", [False, True])
def test_the_large_buffers_of_a_body_count_wherever_they_are(nested: bool):
    sdfg = spinor_folds(nested)
    if nested:  # the nested SDFG has its own name for the number of waves
        [node] = [node for node, parent in sdfg.all_nodes_recursive() if isinstance(node, nodes.NestedSDFG)]
        node.sdfg.replace("waves", "length")
        node.symbol_mapping["length"] = node.symbol_mapping.pop("waves")
        sdfg.validate()

    assert DecideCpuParallelAxes().apply_pass(sdfg, {})

    [versions] = [b for b in sdfg.all_control_flow_blocks(recursive=True) if isinstance(b, ConditionalBlock)]
    condition = versions.branches[0][0].as_string
    runs_in_order = lambda **sizes: eval(condition, {symbolic.NUM_THREADS_SYMBOL: 2, **sizes})
    assert runs_in_order(P=9, bands=100, waves=1000), "each thread would hold 800 KB"
    assert not runs_in_order(P=9, bands=10, waves=100)


# Reproducer: conv2d and 26 other convolutions at size L, a product over the whole batch per tap of the kernel on every
# thread's stack, up to 1.5 GB
@pytest.mark.parametrize("shift", ["", " + n"], ids=["same elements", "rows moved by the iteration"])
def test_a_map_whose_iterations_fill_large_buffers_runs_in_order_around_the_maps_that_own_the_sums(shift: str):
    sdfg = dace.SDFG(f"cpu_reduction_axes_large_buffer_{len(shift)}")
    for symbol in ("K", "M"):
        sdfg.add_symbol(symbol, dace.int64)
    sdfg.add_array("ham", ["K", "M", "M"], dace.float64)
    sdfg.add_array("total", ["M + K", "M"], dace.float64)
    sdfg.add_transient("product", ["M", "M"], dace.float64)
    state = sdfg.add_state()
    outer, outer_exit = state.add_map("terms", {"n": "0:K"})
    fill, fill_exit = state.add_map("fill", {"i": "0:M", "j": "0:M"})
    fold, fold_exit = state.add_map("fold", {"i": "0:M", "j": "0:M"})
    square = state.add_tasklet("square", {"h"}, {"out"}, "out = h * h")
    add = state.add_tasklet("add", {"x"}, {"out"}, "out = x")
    product = state.add_access("product")
    state.add_memlet_path(state.add_read("ham"), outer, fill, square, dst_conn="h", memlet=dace.Memlet("ham[n, i, j]"))
    state.add_memlet_path(square, fill_exit, product, src_conn="out", memlet=dace.Memlet("product[i, j]"))
    state.add_memlet_path(product, fold, add, dst_conn="x", memlet=dace.Memlet("product[i, j]"))
    owned = dace.Memlet(f"total[i{shift}, j]", wcr="lambda x, y: x + y")
    state.add_memlet_path(add, fold_exit, outer_exit, state.add_write("total"), src_conn="out", memlet=owned)
    sdfg.validate()

    assert DecideCpuParallelAxes().apply_pass(sdfg, {})

    [versions] = [b for b in sdfg.all_control_flow_blocks(recursive=True) if isinstance(b, ConditionalBlock)]
    (in_order, first), (otherwise, second) = versions.branches
    assert otherwise is None
    schedules = [
        {n.map.label: n.map.schedule for n, parent in version.all_nodes_recursive() if isinstance(n, nodes.MapEntry)}
        for version in (first, second)
    ]
    sequential, parallel = dtypes.ScheduleType.Sequential, dtypes.ScheduleType.CPU_Multicore
    assert schedules[0] == {"terms": sequential, "fill": parallel, "fold": parallel}
    assert schedules[1]["terms"] == parallel
    runs_in_order = lambda threads=8, **sizes: eval(in_order.as_string, {symbolic.NUM_THREADS_SYMBOL: threads, **sizes})
    assert runs_in_order(K=3, M=20), "few iterations"
    # Reproducer: qe_cegterg's one spinor component on one thread, a copy and an atomic per element for nothing
    assert runs_in_order(threads=1, K=1, M=20), "as many iterations as threads"
    assert runs_in_order(K=9, M=2000), "each thread would hold 32 MB"
    assert not runs_in_order(K=100000, M=20), "many iterations of little work"
    privatize_cpu_scatters(sdfg)
    rng = np.random.default_rng(20261224)
    for terms, size in ((1, 20), (3, 20), (300, 20), (9, 600)):
        ham, total = rng.random((terms, size, size)), rng.random((size + terms, size))
        expected = total.copy()
        for n in range(terms):
            first = n if shift else 0
            expected[first : first + size] += ham[n] ** 2
        sdfg(ham=ham, total=total, K=terms, M=size)
        np.testing.assert_allclose(total, expected, rtol=1e-12)


def test_a_released_map_hands_the_team_on_past_an_inner_map_of_few_iterations():
    """contour_integral on its 32 points: the points run in order, and on each the rows share out, not the slabs."""
    sdfg = dace.SDFG("cpu_reduction_axes_released_few_trips")
    for symbol in ("K", "M"):
        sdfg.add_symbol(symbol, dace.int64)
    sdfg.add_array("ham", ["K", "M", "M"], dace.float64)
    sdfg.add_array("total", [2, "M", "M"], dace.float64)
    state = sdfg.add_state()
    points, points_exit = state.add_map("points", {"p": "0:2"})
    outer, outer_exit = state.add_map("terms", {"n": "0:K"})
    inner, inner_exit = state.add_map("matrix", {"i": "0:M", "j": "0:M"})
    scaled = state.add_tasklet("scaled", {"h"}, {"out"}, "out = (p + 1) * h")
    read = state.add_read("ham")
    state.add_memlet_path(read, points, outer, inner, scaled, dst_conn="h", memlet=dace.Memlet("ham[n, i, j]"))
    fold = dace.Memlet("total[p, i, j]", wcr="lambda x, y: x + y")
    write = state.add_write("total")
    state.add_memlet_path(scaled, inner_exit, outer_exit, points_exit, write, src_conn="out", memlet=fold)
    sdfg.validate()

    assert DecideCpuParallelAxes().apply_pass(sdfg, {})
    few = next(region for region in sdfg.all_control_flow_regions(recursive=True) if region.label == "few_trips")
    schedules = {
        tuple(node.map.params): node.map.schedule
        for node, unused_state in few.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry)
    }
    assert schedules[("n",)] == dtypes.ScheduleType.Sequential
    assert any("i" in p and s == dtypes.ScheduleType.CPU_Multicore for p, s in schedules.items()), schedules
    rng = np.random.default_rng(20261223)
    privatize_cpu_scatters(sdfg)
    for terms in (1, 3, 300):
        ham, total = rng.random((terms, 20, 20)), rng.random((2, 20, 20))
        expected = total + np.arange(1, 3)[:, None, None] * ham.sum(axis=0)
        sdfg(ham=ham, total=total, K=terms, M=20)
        np.testing.assert_allclose(total, expected, rtol=1e-12)


@pytest.mark.parametrize("points", ["p", "p, q"])
def test_a_released_map_hands_the_team_to_the_library_nodes_in_its_body(points: str):
    """contour_integral on its 32 points: each solve copied its matrix and right-hand sides on one core, since a library
    node expands to sequential maps under any map, a sequential one included."""
    axes = points.split(", ")
    sdfg = dace.SDFG(f"cpu_reduction_axes_released_library_node_{len(axes)}")
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("ham", ["M", "M"], dace.float64)
    sdfg.add_array("rhs", ["M", "M"], dace.float64)
    sdfg.add_array("solved", [*[2 for _ in axes], "M", "M"], dace.float64)
    sdfg.add_transient("matrix", ["M", "M"], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("points", dict.fromkeys(axes, "0:2"))
    rows, rows_exit = state.add_map("rows", {"i": "0:M", "j": "0:M"})
    shifted = state.add_tasklet("shifted", {"h"}, {"out"}, f"out = ({' + 2 * '.join(axes)} + 1) * h")
    solve = Solve("solve")
    state.add_node(solve)
    matrix, whole = state.add_access("matrix"), "0:M, 0:M"
    state.add_memlet_path(state.add_read("ham"), entry, rows, shifted, dst_conn="h", memlet=dace.Memlet("ham[i, j]"))
    state.add_memlet_path(shifted, rows_exit, matrix, src_conn="out", memlet=dace.Memlet("matrix[i, j]"))
    state.add_edge(matrix, None, solve, "_ain", dace.Memlet(f"matrix[{whole}]"))
    state.add_memlet_path(state.add_read("rhs"), entry, solve, dst_conn="_bin", memlet=dace.Memlet(f"rhs[{whole}]"))
    write = state.add_write("solved")
    result = dace.Memlet(f"solved[{points}, {whole}]")
    state.add_memlet_path(solve, exit_node, write, src_conn="_bout", memlet=result)
    sdfg.validate()

    finalize_for_target(sdfg, "cpu")
    code = sdfg.generate_code()[0].clean_code
    copies = re.findall(r"^inline void copy_\w+\(.*?^}", code, re.DOTALL | re.MULTILINE)
    assert len(copies) == 3 and all("omp parallel for" in copy for copy in copies), "copies on one core"
    rng = np.random.default_rng(20261224)
    ham, rhs = rng.random((20, 20)) + 20 * np.eye(20), rng.random((20, 20))
    solved = np.zeros((*[2 for _ in axes], 20, 20))
    sdfg(ham=ham, rhs=rhs, solved=solved, M=20)
    for point in np.ndindex(*[2 for _ in axes]):
        scale = sum(weight * index for weight, index in zip((1, 2), point, strict=False)) + 1
        np.testing.assert_allclose(solved[point], np.linalg.solve(scale * ham, rhs), rtol=1e-10)


def test_two_maps_of_one_state_become_loops():
    """The first map turned into a loop splits the state, so the second one is in another state than before."""
    sdfg = dace.SDFG("cpu_reduction_axes_two_maps_to_loops")
    sdfg.add_array("a", [3, 4], dace.float64)
    sdfg.add_array("b", [3, 4], dace.float64)
    state = sdfg.add_state()
    middle = state.add_access("b")
    axes, element = {"i": "0:3", "j": "0:4"}, "i, j"
    entries = []
    for source, target, code in (
        (state.add_read("a"), middle, "y = 2 * x"),
        (middle, state.add_write("a"), "y = x + i"),
    ):
        entry, exit_node = state.add_map("nest", axes)
        step = state.add_tasklet("step", {"x"}, {"y"}, code)
        state.add_memlet_path(source, entry, step, dst_conn="x", memlet=dace.Memlet(f"{source.data}[{element}]"))
        state.add_memlet_path(step, exit_node, target, src_conn="y", memlet=dace.Memlet(f"{target.data}[{element}]"))
        entries.append(entry)
    for entry in reversed(entries):
        helpers.map_to_loops(sdfg, entry)
    sdfg.validate()
    assert not [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry)]
    a, b = np.arange(12.0).reshape(3, 4), np.zeros((3, 4))
    expected = 2 * a + np.arange(3)[:, None]
    sdfg(a=a, b=b)
    np.testing.assert_array_equal(a, expected)


# Reproducer: ``a[j] += x; a[j + 1] += y`` over ``(k, j)`` was shared out by ``j`` without atomics, as both writes name
# ``j``: the next thread updates ``a[j + 1]`` too, and 28 of 60 runs with 8 threads lost a sum.
@pytest.mark.parametrize(
    "first, second, owned",
    [
        ("a[j, 0]", "a[j + 1, 0]", False),
        ("a[i, j]", "a[j, i]", False),
        ("a[j, 0]", "a[j, 0]", True),
        ("a[j, 0]", "a[j + 1, 1]", True),
    ],
)
@pytest.mark.parametrize("reduced", [True, False])
def test_two_folds_that_meet_in_one_element_stay_atomic(first: str, second: str, owned: bool, reduced: bool):
    sdfg = dace.SDFG("cpu_reduction_axes_two_folds")
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("a", [N + 1, N + 1], dace.float64)
    state = sdfg.add_state()
    axes = {"k": "0:40"} if reduced else {}
    axes |= {axis: f"0:{N}" for axis in ("i", "j") if axis in first}
    fold = "lambda p, q: p + q"
    state.add_mapped_tasklet(
        "two_folds",
        axes,
        {"v": dace.Memlet("x[j]")},
        "o = v\nu = 2 * v",
        {"o": dace.Memlet(first, wcr=fold), "u": dace.Memlet(second, wcr=fold)},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    code = "".join(obj.clean_code for obj in sdfg.generate_code())
    assert "omp parallel for" in code
    assert ("reduce_atomic" not in code) is owned, code


def test_a_tiled_bound_owns_its_element_by_its_exact_form():
    """CloudSC's finalization: a memlet bound that carries an overapproximation is a ``SymExpr``, which has no
    ``free_symbols``."""
    index = symbolic.SymExpr("i + 1", "i + 8")
    assert owned_by_iteration(subsets.Range([(index, index, 1)]), ["i"])
    assert not owned_by_iteration(subsets.Range([(index, index, 1)]), ["i", "j"])


if __name__ == "__main__":
    test_the_reduced_axis_becomes_an_inner_sequential_loop_and_the_write_needs_no_atomic()
    test_every_indexing_axis_is_shared_out_in_one_collapsed_map()
    test_a_reduction_to_one_element_is_left_to_the_openmp_reduction_clause()
    test_a_reduction_indexed_by_a_small_axis_loops_over_it_outside_one_parallel_map()
    test_the_reduced_walk_accumulates_in_a_register_and_resolves_into_the_output_once()
    test_an_output_the_reduced_walk_reads_keeps_accumulating_in_memory()
    test_a_contiguous_indexing_axis_is_shared_out_in_stripes_walked_inside_the_reduced_axis()
    test_a_fold_into_an_element_its_iteration_owns_needs_no_atomic()
    test_a_column_sum_beside_a_row_read_is_striped_along_the_columns()
    test_a_guarded_fold_inside_the_column_stripes_needs_no_atomic()
    test_only_an_element_per_iteration_counts_as_owned()
    test_stripes_beside_a_second_indexing_axis_collapse_with_it()
    test_the_stripe_count_includes_the_indexing_axes_collapsed_with_the_stripes()
    test_an_axis_beside_enough_rows_is_not_cut_for_the_team()
    test_a_second_axis_runs_inside_a_sum_whose_reads_move_between_rows("x[Max(i - r, 0), k, b]", ["r", "k", "b"])
    test_a_second_axis_runs_inside_a_sum_whose_reads_move_between_rows("x[i, k, b]", ["k", "r", "b"])
    test_the_rows_of_a_plane_walked_inside_a_sum_are_cut_for_idle_threads_only()
    for contiguous_axis in ("l", "k"):
        test_a_fold_into_a_flattened_element_the_axes_own_needs_no_atomic(contiguous_axis)
    test_a_flattened_index_is_owned_only_when_the_strides_nest()
    test_a_map_of_few_iterations_hands_the_team_to_the_inner_map_that_owns_the_sums()
    for in_a_nested_sdfg in (False, True):
        test_a_short_axis_of_blocks_it_may_not_own_hands_the_team_to_the_maps_inside(in_a_nested_sdfg)
    test_a_library_node_in_a_short_axis_keeps_its_team()
    test_a_released_map_hands_the_team_on_past_an_inner_map_of_few_iterations()
    for point_axes in ("p", "p, q"):
        test_a_released_map_hands_the_team_to_the_library_nodes_in_its_body(point_axes)
    test_two_maps_of_one_state_become_loops()
    for writes in (("a[j, 0]", "a[j + 1, 0]", False), ("a[i, j]", "a[j, i]", False), ("a[j, 0]", "a[j, 0]", True)):
        for with_reduced_axis in (True, False):
            test_two_folds_that_meet_in_one_element_stay_atomic(*writes, with_reduced_axis)
    test_a_tiled_bound_owns_its_element_by_its_exact_form()
    test_each_stripe_fills_its_elements_right_before_it_sums_into_them()
    for case in (
        ("A[0, i, j]", "y[0, 0]", "y[i, j]"),
        ("y[0, 0]", "A[r, i, j]", "y[i, j]"),
        ("A[0, i, j]", "A[r, i, j]", "y[j, i]"),
    ):
        test_a_fill_the_sum_cannot_follow_stripe_by_stripe_stays_apart(*case)
