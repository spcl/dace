# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``LoopToMap`` and transients that live only inside the loop body.

``apply`` privatizes every such transient into the loop-body NestedSDFG, so ``can_be_applied``
exempts them from its dependence analysis. That exemption is sound only while each iteration writes
the transient before it reads it. A partially-guarded write (``if c: t = x`` followed by an
unconditional ``use(t)``) leaves the previous iteration's value visible, and privatizing it silently
dropped the carry -- the loop lifted to a Map and produced zeros where the carry should have been.

The first test pins that refusal. The remaining three pin the shapes that must keep parallelizing,
because the cheap fix (never privatize) would cost the pipeline most of its parallelism: a plain
per-iteration scratch value, an exhaustive if/else that writes on every branch, and the CloudSC
shape where one inner loop fills a scratch row and the next reads it back.
"""

import copy
import os
import platform
import subprocess
import sys
from unittest import mock

import numpy as np
import pytest
from ordered_set import OrderedSet

import dace
from dace import dtypes
from dace.libraries.standard.environments.mimalloc import MiMalloc
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.auto.auto_optimize import auto_optimize
from dace.transformation.interstate.loop_to_map import (
    LoopToMap,
    build_lift_context,
    carried_local_transients,
    split_loop_containers,
)
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.parallelization.wavefront.statements import state_accesses

N = dace.symbol("N")
M = dace.symbol("M")
F = dace.symbol("F")


def n_maps(sdfg: dace.SDFG) -> int:
    return sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))


@dace.program
def guarded_carry(A: dace.float64[N], B: dace.float64[N]):
    for i in range(N):
        if i % 2 == 0:
            t = A[i]
        B[i] = t


@dace.program
def private_scratch(A: dace.float64[N], B: dace.float64[N]):
    for i in range(N):
        t = A[i] * 2.0
        B[i] = t + 1.0


@dace.program
def exhaustive_branches(A: dace.float64[N], B: dace.float64[N]):
    for i in range(N):
        if A[i] > 0.5:
            t = A[i]
        else:
            t = -A[i]
        B[i] = t


@dace.program
def scratch_row_refilled(A: dace.float64[N, M], B: dace.float64[N, M]):
    for i in range(N):
        row = np.ndarray((M,), dtype=np.float64)
        for j in range(M):
            row[j] = A[i, j] * 3.0
        for j in range(M):
            B[i, j] = row[j] + 1.0


@dace.program
def same_guard_twice(A: dace.float64[N], B: dace.float64[N], flag: dace.int64):
    for i in range(N):
        if flag > 0:
            t = A[i] * 2.0
        B[i] = A[i]
        if flag > 0:
            B[i] = t + 1.0


@dace.program
def per_iteration_guard_in_branch(A: dace.float64[N], B: dace.float64[N], M: dace.float64[N], flag: dace.int64):
    for i in range(N):
        if flag > 0:
            c = M[i] > 0.5
            if c:
                t = A[i] * 2.0
            B[i] = A[i]
            if c:
                B[i] = t + 1.0


@dace.program
def guard_rewritten_between(A: dace.float64[N], B: dace.float64[N]):
    for i in range(N):
        c = A[i] > 0.5
        if c:
            t = A[i] * 2.0
        c = A[i] < 0.2
        if c:
            B[i] = t + 1.0


@dace.program
def varying_guard_twice(A: dace.float64[N], B: dace.float64[N]):
    for i in range(N):
        if i % 2 == 0:
            t = A[i] * 2.0
        B[i] = A[i]
        if i % 2 == 0:
            B[i] = t + 1.0


@dace.program
def same_guard_inside_inner_map(A: dace.float64[N], B: dace.float64[N, M], C: dace.float64[M]):
    for i in range(N):
        if F > 0:
            t = A[i] * 2.0
        for j in range(M):
            if F > 0:
                B[i, j] = t + C[j]


@dace.program
def refilled_scratch(A: dace.float64[N], W: dace.float64[3], B: dace.float64[N]):
    counts = np.zeros(3, dtype=np.float64)
    for i in range(N):
        c = A[i]
        counts[0] = c
        counts[1] = c * 2.0
        counts[2] = c * 3.0
        s = 0.0
        for k in range(8):
            s = s * 0.5 + counts[0] * W[0]
        if s > 0.0:
            B[i] = s + counts @ W
        else:
            B[i] = -s


@dace.program
def refilled_problem_sized_scratch(A: dace.float64[N, M], B: dace.float64[N, M]):
    row = np.zeros(M, dtype=np.float64)
    for i in range(N):
        row[1:] = A[i, 1:] * 2.0
        for j in range(1, M):
            B[i, j] = row[j] + row[j - 1]


@dace.program
def produced_outside(A: dace.float64[N], W: dace.float64[3], B: dace.float64[N]):
    scaled = A * 2.0
    for i in range(N):
        s = 0.0
        for k in range(8):
            s = s * 0.5 + scaled[i] * W[0]
        B[i] = s


@dace.program
def initialized_carry(A: dace.float64[N], B: dace.float64[N]):
    t = np.zeros(1, dtype=np.float64)
    for i in range(N):
        B[i] = t[0]
        t[0] = A[i]


# Reproducer: LoopToMap: carried-local-transient and nested-header-container fixes (e1bceef71f)
def test_guarded_write_carry_is_refused():
    """The guarded write leaves ``t`` carrying the previous iteration, so the loop is not DOALL."""
    sdfg = guarded_carry.to_sdfg(simplify=False)
    assert sdfg.apply_transformations_repeated(LoopToMap) == 0
    sdfg.validate()

    rng = np.random.default_rng(0)
    a = rng.random(8)
    b = np.zeros(8)
    sdfg(A=a, B=b, N=8)

    ref = np.zeros(8)
    carried = 0.0
    for i in range(8):
        if i % 2 == 0:
            carried = a[i]
        ref[i] = carried
    assert np.array_equal(b, ref)


# Reproducer: LoopToMap: carried-local-transient and nested-header-container fixes (e1bceef71f)
def test_private_scratch_still_maps():
    sdfg = private_scratch.to_sdfg(simplify=False)
    assert sdfg.apply_transformations_repeated(LoopToMap) > 0
    sdfg.validate()
    assert n_maps(sdfg) > 0

    rng = np.random.default_rng(1)
    a = rng.random(8)
    b = np.zeros(8)
    sdfg(A=a, B=b, N=8)
    assert np.allclose(b, a * 2.0 + 1.0)


# Reproducer: LoopToMap: carried-local-transient and nested-header-container fixes (e1bceef71f)
def test_exhaustive_branches_still_map():
    """Every branch of an if/else writes ``t``, so no iteration can observe an older value."""
    sdfg = exhaustive_branches.to_sdfg(simplify=False)
    assert sdfg.apply_transformations_repeated(LoopToMap) > 0
    sdfg.validate()
    assert n_maps(sdfg) > 0

    rng = np.random.default_rng(2)
    a = rng.random(8)
    b = np.zeros(8)
    sdfg(A=a, B=b, N=8)
    assert np.allclose(b, np.where(a > 0.5, a, -a))


# Reproducer: LoopToMap: carried-local-transient and nested-header-container fixes (e1bceef71f)
def test_scratch_filled_by_inner_loop_still_maps():
    """A nested loop's write counts as written: the CloudSC fill-then-read-back scratch row."""
    sdfg = scratch_row_refilled.to_sdfg(simplify=False)
    assert sdfg.apply_transformations_repeated(LoopToMap) > 0
    sdfg.validate()
    assert n_maps(sdfg) > 0

    rng = np.random.default_rng(3)
    a = rng.random((4, 5))
    b = np.zeros((4, 5))
    sdfg(A=a, B=b, N=4, M=5)
    assert np.allclose(b, a * 3.0 + 1.0)


def test_a_read_under_the_same_invariant_guard_as_its_write_still_maps():
    """warpx's two ``if rz_modes:`` blocks: the first fills a scratch the second reads. On a loop-invariant
    condition both run in the same iterations, so the scratch is the iteration's own."""
    sdfg = same_guard_twice.to_sdfg(simplify=False)
    assert sdfg.apply_transformations_repeated(LoopToMap) > 0
    sdfg.validate()
    rng = np.random.default_rng(4)
    a = rng.random(8)
    for flag in (0, 1):
        b = np.zeros(8)
        sdfg(A=a, B=b, flag=flag, N=8)
        assert np.allclose(b, a * 2.0 + 1.0 if flag else a)


def test_a_read_under_the_same_varying_guard_still_maps():
    """The guard reads the loop variable, which keeps its value within an iteration: both branches run in the
    same iterations, so the scratch is still the iteration's own."""
    sdfg = varying_guard_twice.to_sdfg(simplify=False)
    assert sdfg.apply_transformations_repeated(LoopToMap) > 0
    sdfg.validate()
    rng = np.random.default_rng(5)
    a = rng.random(8)
    b = np.zeros(8)
    sdfg(A=a, B=b, N=8)
    assert np.allclose(b, np.where(np.arange(8) % 2 == 0, a * 2.0 + 1.0, a))


def test_a_per_iteration_guard_pair_inside_a_branch_still_maps():
    """velocity_tendencies' ``continue`` guard: inside ``if lextra_diffu:`` a value set at the top of the iteration
    guards both the write of a scratch and its read; both run in the same iterations."""
    sdfg = per_iteration_guard_in_branch.to_sdfg(simplify=False)
    assert sdfg.apply_transformations_repeated(LoopToMap) > 0
    sdfg.validate()
    rng = np.random.default_rng(6)
    a, m = rng.random(8), rng.random(8)
    for flag in (0, 1):
        b = np.zeros(8)
        sdfg(A=a, B=b, M=m, flag=flag, N=8)
        assert np.allclose(b, np.where(m > 0.5, a * 2.0 + 1.0, a) if flag else 0.0)


def test_a_guard_whose_scalar_is_rewritten_between_the_branches_is_refused():
    """``c`` changes between the two ``if c:`` blocks: the read may see the ``t`` of an earlier iteration."""
    sdfg = guard_rewritten_between.to_sdfg(simplify=False)
    loops = [r for r in sdfg.all_control_flow_regions() if isinstance(r, dace.sdfg.state.LoopRegion)]
    from dace.transformation.interstate.loop_to_map import read_before_written

    names = {name for name, desc in sdfg.arrays.items() if desc.transient}
    assert any("t" in read_before_written(loop, names) for loop in loops)


def test_a_read_under_the_same_guard_inside_a_map_is_not_carried():
    """warpx's azimuthal-mode loop after ``MoveIfIntoLoop``: the scratch is written under ``if F > 0:`` and read by
    an inner map whose body repeats that guard, so the map's outer read runs only when the write did."""
    from dace.transformation.interstate.loop_to_map import read_before_written

    sdfg = same_guard_inside_inner_map.to_sdfg(simplify=False)
    loops = [r for r in sdfg.all_control_flow_regions() if isinstance(r, dace.sdfg.state.LoopRegion)]
    inner = next(r for r in loops if r.loop_variable == "j")
    outer = next(r for r in loops if r.loop_variable == "i")
    xform = LoopToMap()
    xform.setup_match(sdfg, -1, -1, {LoopToMap.loop: inner}, 0, override=True)
    assert xform.can_be_applied(inner.parent_graph, 0, sdfg)
    xform.apply(inner.parent_graph, sdfg)
    names = {name for name, desc in sdfg.arrays.items() if desc.transient}
    assert "t" not in read_before_written(outer, names)


@dace.program
def carry_beside_a_nested_fill(X: dace.float64[N], O: dace.float64[N]):
    t = dace.define_local([2, N], dace.float64)
    for i in range(1, N):
        for j in range(N):
            t[0, j] = X[j] + i
        if i > 1:
            O[i] = t[1, i]
        for j in range(N):
            t[1, j] = t[0, j]


@dace.program
def carry_through_the_written_node(X: dace.float64[N], O: dace.float64[N]):
    t = dace.define_local([N + 1], dace.float64)
    for i in range(N):
        t[i + 1] = X[i]
        O[i] = t[i] * 2


@pytest.mark.parametrize("program", [carry_beside_a_nested_fill, carry_through_the_written_node])
def test_a_store_of_other_elements_covers_no_read(program):
    from dace.transformation.interstate.loop_to_map import read_before_written

    sdfg = program.to_sdfg(simplify=True)
    outer = next(r for r in sdfg.nodes() if isinstance(r, dace.sdfg.state.LoopRegion))
    assert "t" in read_before_written(outer, {"t"})


@dace.program
def head_read_in_a_map(X: dace.float64[N], O: dace.float64[N, N]):
    t = dace.define_local([N], dace.float64)
    for i in range(N):
        t[0] = X[i]
        for j in dace.map[0:N]:
            O[i, j] = t[j]


@dace.program
def head_written_in_a_map(X: dace.float64[N], O: dace.float64[N, N]):
    t = dace.define_local([N], dace.float64)
    for i in range(N):
        for j in dace.map[0:1]:
            t[j] = X[i]
        O[i, :] = t[:]


def loop_state(sdfg: dace.SDFG) -> tuple[dace.sdfg.state.LoopRegion, dace.SDFGState, nodes.MapEntry]:
    outer = next(r for r in sdfg.nodes() if isinstance(r, dace.sdfg.state.LoopRegion))
    (state,) = [
        s
        for s in outer.all_control_flow_blocks()
        if isinstance(s, dace.SDFGState) and any(isinstance(n, nodes.MapEntry) for n in s.nodes())
    ]
    (entry,) = [n for n in state.nodes() if isinstance(n, nodes.MapEntry)]
    return outer, state, entry


def test_a_read_inside_a_map_that_only_an_ordering_edge_enters_is_checked():
    """The map reads ``t`` through an access node in its body that only an empty edge from the entry reaches: that
    node writes nothing, and its read of every row but the first sees the previous iteration."""
    from dace.transformation.interstate.loop_to_map import read_before_written

    sdfg = head_read_in_a_map.to_sdfg(simplify=True)
    outer, state, entry = loop_state(sdfg)
    (feed,) = [e for e in state.in_edges(entry) if e.data.data == "t"]
    (inner,) = state.out_edges_by_connector(entry, "OUT_" + feed.dst_conn[len("IN_") :])
    state.remove_edge(feed)
    state.remove_edge(inner)
    entry.remove_in_connector(feed.dst_conn)
    entry.remove_out_connector(inner.src_conn)
    body = state.add_access("t")
    state.add_nedge(entry, body, dace.Memlet())
    state.add_edge(body, None, inner.dst, inner.dst_conn, inner.data)
    sdfg.validate()
    assert "t" in read_before_written(outer, {"t"})


def test_a_write_inside_a_map_stores_only_its_own_elements():
    """The map writes ``t[0]`` through an access node in its body; the copy of all of ``t`` after it reads the other
    rows from the previous iteration."""
    from dace.transformation.interstate.loop_to_map import read_before_written

    sdfg = head_written_in_a_map.to_sdfg(simplify=True)
    outer, state, entry = loop_state(sdfg)
    exit_node = state.exit_node(entry)
    (store,) = [e for e in state.in_edges(exit_node) if e.data.data == "t"]
    state.remove_edge(store)
    body = state.add_access("t")
    state.add_edge(store.src, store.src_conn, body, None, dace.Memlet(data="t", subset=store.data.subset))
    state.add_edge(
        body, None, exit_node, store.dst_conn, dace.Memlet(data="t", subset=copy.deepcopy(store.data.subset))
    )
    sdfg.validate()
    assert "t" in read_before_written(outer, {"t"})


# Reproducer: distribution_search (CPF SciComp): the ``counts = np.zeros(3)`` ahead of the loop that refills it every
# iteration kept ``counts`` shared, and the 144-iteration loop of independent root searches ran on one thread
def test_a_scratch_array_only_zero_filled_outside_the_loop_is_private():
    """The fill is the only access outside the loop and nothing reads it: every iteration writes ``counts`` before it
    reads it, so each takes its own copy and the outer loop becomes a map."""
    sdfg = refilled_scratch.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True, target="cpu")
    loops = [
        r.loop_variable
        for sd in sdfg.all_sdfgs_recursive()
        for r in sd.all_control_flow_regions()
        if isinstance(r, LoopRegion)
    ]
    assert n_maps(sdfg) > 0 and "_loop_it_0" not in loops, loops
    rng = np.random.default_rng(1)
    a, w = rng.random(8), rng.random(3)
    b = np.zeros(8)
    sdfg(A=a, W=w, B=b, N=8)
    ref = np.zeros(8)
    for i, c in enumerate(a):
        s = c * w[0] * sum(0.5**j for j in range(8))
        ref[i] = s + c * (w[0] + 2.0 * w[1] + 3.0 * w[2]) if s > 0.0 else -s
    assert np.allclose(b, ref)


def sequential_loops(sdfg: dace.SDFG) -> list[str]:
    return [
        r.loop_variable
        for sd in sdfg.all_sdfgs_recursive()
        for r in sd.all_control_flow_regions()
        if isinstance(r, LoopRegion)
    ]


# Reproducer: icon_aes_graupel (CPF SciComp): the level loop took a private copy of each nvec-sized buffer zero-filled
# ahead of it, overflowed the 512 MiB OpenMP thread stacks (SIGSEGV) and left the GPU offload a host map it refuses.
# qe_vloc_psi_k_acc: keeping the loop sequential made its FFTs run one at a time (4.3x slower on the CPU)
def test_a_problem_sized_buffer_only_zero_filled_outside_the_loop_is_private_on_the_heap_on_the_cpu():
    """``row`` grows with ``M``: each iteration of the CPU map gets its own copy, on the heap, not the thread stack."""
    sdfg = refilled_problem_sized_scratch.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True, target="cpu")
    assert not sequential_loops(sdfg)
    rows = [desc for sd in sdfg.all_sdfgs_recursive() for name, desc in sd.arrays.items() if name == "row"]
    assert rows and all(desc.storage == dtypes.StorageType.CPU_Heap for desc in rows)
    a = np.random.default_rng(4).random((6, 5))
    b = np.zeros((6, 5))
    sdfg(A=a, B=b, N=6, M=5)
    ref = np.zeros((6, 5))
    ref[:, 1] = a[:, 1] * 2.0
    ref[:, 2:] = a[:, 2:] * 2.0 + a[:, 1:-1] * 2.0
    assert np.allclose(b, ref)


# Reproducer: qe_vloc_psi_k_acc auto_optimize on the CPU (the baseline) kept the loop sequential, 10x slower than before
def test_auto_optimize_lifts_a_loop_refilling_a_problem_sized_buffer_on_the_cpu():
    sdfg = refilled_problem_sized_scratch.to_sdfg(simplify=True)
    auto_optimize(sdfg, dace.DeviceType.CPU)
    assert not sequential_loops(sdfg)
    rows = [desc for sd in sdfg.all_sdfgs_recursive() for name, desc in sd.arrays.items() if name == "row"]
    assert rows and all(desc.storage == dtypes.StorageType.CPU_Heap for desc in rows)
    a = np.random.default_rng(4).random((6, 5))
    b = np.zeros((6, 5))
    sdfg(A=a, B=b, N=6, M=5)
    ref = np.zeros((6, 5))
    ref[:, 1] = a[:, 1] * 2.0
    ref[:, 2:] = a[:, 2:] * 2.0 + a[:, 1:-1] * 2.0
    assert np.allclose(b, ref)


def run_on_a_filled_heap(flow: str) -> None:
    """Runs the refilled scratch and compares its values. For a child process under ``MALLOC_PERTURB_``, which overwrites
    what glibc hands out: mimalloc would not see it."""
    MiMalloc.enabled = staticmethod(lambda: False)
    sdfg = refilled_problem_sized_scratch.to_sdfg(simplify=True)
    sdfg.name = f"refilled_scratch_on_a_filled_heap_{flow}"
    if flow == "canonicalize":
        canonicalize(sdfg, validate=True, target="cpu")
    else:
        auto_optimize(sdfg, dace.DeviceType.CPU)
    assert not sequential_loops(sdfg)
    a, b, ref = np.random.default_rng(4).random((6, 5)), np.zeros((6, 5)), np.zeros((6, 5))
    sdfg(A=a, B=b, N=6, M=5)
    ref[:, 1] = a[:, 1] * 2.0
    ref[:, 2:] = a[:, 2:] * 2.0 + a[:, 1:-1] * 2.0
    assert np.allclose(b, ref), b


@pytest.mark.skipif(platform.libc_ver()[0] != "glibc", reason="MALLOC_PERTURB_ is glibc's")
@pytest.mark.parametrize("flow", ["canonicalize", "auto_optimize"])
def test_a_privatized_buffer_reads_no_heap_memory_nothing_stored(flow):
    """``row[0]`` holds the zero of the fill ahead of the loop, whatever the heap held before."""
    env = dict(os.environ, MALLOC_PERTURB_="165", OMP_NUM_THREADS="4")
    code = f"import runpy; runpy.run_path({__file__!r}, run_name='filled_heap')['run_on_a_filled_heap']({flow!r})"
    child = subprocess.run([sys.executable, "-W", "ignore", "-c", code], env=env, capture_output=True, text=True)
    assert child.returncode == 0, child.stderr[-2000:]


def test_the_zero_fill_of_a_privatized_buffer_stays_where_its_element_is_read():
    """``row[0]`` is read and only the fill writes it. Without the fill the values depend on what the heap holds."""
    sdfg = refilled_problem_sized_scratch.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True, target="cpu")
    writes = [
        edge.data.get_dst_subset(edge, state)
        for sd in sdfg.all_sdfgs_recursive()
        for state in sd.states()
        for node in state.data_nodes()
        if node.data == "row"
        for edge in state.in_edges(node)
    ]
    assert any(subset.min_element()[0] == 0 for subset in writes)


def test_a_problem_sized_buffer_only_zero_filled_outside_the_loop_stays_shared_on_the_gpu():
    sdfg = refilled_problem_sized_scratch.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True, target="gpu")
    assert sequential_loops(sdfg)


def test_an_array_produced_outside_the_loop_and_read_in_it_stays_shared():
    """The loop only reads ``scaled``, which a state ahead of it writes: privatizing it would hand every iteration
    an uninitialized copy."""
    sdfg = produced_outside.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True, target="cpu")
    rng = np.random.default_rng(3)
    a, w = rng.random(8), rng.random(3)
    b = np.zeros(8)
    sdfg(A=a, W=w, B=b, N=8)
    ref = np.zeros(8)
    for i, v in enumerate(2.0 * a):
        ref[i] = v * w[0] * sum(0.5**j for j in range(8))
    assert np.allclose(b, ref)


def test_a_zero_fill_the_loop_reads_before_writing_keeps_its_value():
    """The loop reads ``t[0]`` before writing it, so the first iteration needs the fill and later ones the previous
    iteration's value."""
    sdfg = initialized_carry.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True, target="cpu")
    a = np.random.default_rng(2).random(8)
    b = np.zeros(8)
    sdfg(A=a, B=b, N=8)
    assert np.array_equal(b, np.concatenate(([0.0], a[:-1])))


# Reproducer: the copy's memlet names ``t``, so it read as ``t`` handed through the map entry: ``t`` counted as read
# before it was written, and the wavefront model lost the read of ``A``
def test_a_copy_through_a_map_entry_stores_into_the_container_its_memlet_names():
    sdfg = dace.SDFG("copy_named_by_its_target")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", ["N", "N"], dace.float64)
    sdfg.add_transient("t", [1], dace.float64)
    loop = LoopRegion("rows", "i < N", "i", "i = 1", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("row", is_start_block=True)
    entry, exit_ = state.add_map("cells", {"j": "0:N"})
    scratch = state.add_access("t")
    halve = state.add_tasklet("halve", {"x": None}, {"y": None}, "y = 0.5 * x")
    entry.add_in_connector("IN_A")
    entry.add_out_connector("OUT_A")
    state.add_edge(state.add_read("A"), None, entry, "IN_A", dace.Memlet("A[i - 1, 0:N]"))
    state.add_edge(entry, "OUT_A", scratch, None, dace.Memlet(data="t", subset="0", other_subset="i - 1, j"))
    state.add_edge(scratch, None, halve, "x", dace.Memlet("t[0]"))
    state.add_memlet_path(halve, exit_, state.add_write("A"), src_conn="y", memlet=dace.Memlet("A[i, j]"))
    sdfg.validate()

    assert not carried_local_transients(loop, {"t"})
    accesses = state_accesses(state, list(state.scope_subgraph(entry).edges()), entry, [], [])
    assert ["i - 1", "j"] in [[str(x) for x in a.lo] for a in accesses if a.data == "A" and not a.write]


def test_the_buffers_of_a_loop_are_held_against_one_record_of_the_facts():
    """The facts walk the whole SDFG, and were derived for every buffer filled ahead of the loop."""
    sdfg = dace.SDFG("filled_ahead")
    ahead = sdfg.add_state("ahead")
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(ahead, loop, dace.InterstateEdge())
    body = loop.add_state("body")
    for name in ("first", "second", "third"):
        sdfg.add_transient(name, [M], dace.float64)
        for state in (ahead, body):
            fill = state.add_tasklet(f"fill_{name}", {}, {"o"}, "o = 0.0")
            state.add_edge(fill, "o", state.add_access(name), None, dace.Memlet(f"{name}[0]"))
    context = build_lift_context(sdfg)
    with mock.patch.object(dace.SDFG, "derive_facts", autospec=True, side_effect=dace.SDFG.derive_facts) as derived:
        assert split_loop_containers(sdfg, OrderedSet([body]), context) == ({"first", "second", "third"}, set())
    assert derived.call_count == 1


if __name__ == "__main__":
    test_the_buffers_of_a_loop_are_held_against_one_record_of_the_facts()
    test_guarded_write_carry_is_refused()
    test_private_scratch_still_maps()
    test_exhaustive_branches_still_map()
    test_scratch_filled_by_inner_loop_still_maps()
    test_a_read_under_the_same_invariant_guard_as_its_write_still_maps()
    test_a_read_under_the_same_varying_guard_still_maps()
    test_a_per_iteration_guard_pair_inside_a_branch_still_maps()
    test_a_guard_whose_scalar_is_rewritten_between_the_branches_is_refused()
    test_a_read_under_the_same_guard_inside_a_map_is_not_carried()
    test_a_store_of_other_elements_covers_no_read(carry_beside_a_nested_fill)
    test_a_store_of_other_elements_covers_no_read(carry_through_the_written_node)
    test_a_read_inside_a_map_that_only_an_ordering_edge_enters_is_checked()
    test_a_write_inside_a_map_stores_only_its_own_elements()
    test_a_scratch_array_only_zero_filled_outside_the_loop_is_private()
    test_a_problem_sized_buffer_only_zero_filled_outside_the_loop_is_private_on_the_heap_on_the_cpu()
    test_auto_optimize_lifts_a_loop_refilling_a_problem_sized_buffer_on_the_cpu()
    test_a_problem_sized_buffer_only_zero_filled_outside_the_loop_stays_shared_on_the_gpu()
    test_an_array_produced_outside_the_loop_and_read_in_it_stays_shared()
    test_a_zero_fill_the_loop_reads_before_writing_keeps_its_value()
    test_the_zero_fill_of_a_privatized_buffer_stays_where_its_element_is_read()
    test_a_copy_through_a_map_entry_stores_into_the_container_its_memlet_names()
