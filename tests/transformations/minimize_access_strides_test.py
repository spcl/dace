# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the ``MinimizeAccessStrides`` canonicalization pass: map nests and loop nests.

The pass permutes perfectly-nested, single-parameter map dimensions so the
innermost parameter indexes the smallest-stride (contiguous) array axis. It
only emits ``MapInterchange`` applications, so the result is unchanged.

Reordering is decided symbolically. An array's strides are products of its
shape extents and an extent is at least one wherever the array exists, so
``1`` versus ``M`` and ``11`` versus ``11*N`` both follow from the shape
contract and are permuted exactly like concrete strides, and so are ``M``
versus ``N*M``. A pair the pass does not manage to decide (``N*M`` versus
``M + K``) leaves the nest untouched instead -- a safe, idempotent no-op
rather than a guess. Each scenario therefore has an
integer-dimension variant and a symbolic one, and both reorder unless the
pass declines the comparison.

Kernels use the dace Python frontend only. A single multi-dimensional
``dace.map`` is split into a clean nested single-parameter nest with the
standard ``MapExpansion`` transformation.

Perfect loop nests interchange so a unit-stride DOALL loop is innermost, certified by the ``LoopToMap`` oracle at the
loop's ORIGINAL level (a dependence of mixed direction is parallel innermost yet its interchange reverses it, so such
nests stay as they are). A triangular bound on a bubbled-past iterator is rebuilt as a trapezoid, and a rectangular
pair swaps its loop control. Each loop scenario builds the raw nest with the Python frontend, runs it for a reference,
applies the pass and re-runs; the adversarial ones compare bit-exact against a numpy sequential reference. Each
``@dace.program`` compiles once, to avoid the shared-cache build race.
"""

import copy
import re
import time

import numpy as np
import pytest

import dace
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.dataflow import MapExpansion
from dace.transformation.passes.minimize_access_strides import (
    NO_HOME_SCORE,
    MinimizeAccessStrides,
    UndecidableStride,
    score_accesses,
    score_to_float,
    stride_difference_sign,
)

K, N, M = (dace.symbol(s) for s in ("K", "N", "M"))
NN = dace.symbol("N", nonnegative=True)
K_NONNEGATIVE = dace.symbol("K_NONNEGATIVE", nonnegative=True)
K_ANY = dace.symbol("K_ANY")


@dace.program
def transposed_2d_int(A: dace.float64[7, 11], B: dace.float64[7, 11]):
    for i, j in dace.map[0:11, 0:7]:
        B[j, i] = A[j, i] * 2.0


@dace.program
def transposed_2d_sym(A: dace.float64[N, M], B: dace.float64[N, M]):
    for i, j in dace.map[0:M, 0:N]:
        B[j, i] = A[j, i] * 2.0


@dace.program
def canonical_2d_int(A: dace.float64[11, 7], B: dace.float64[11, 7]):
    for i, j in dace.map[0:11, 0:7]:
        B[i, j] = A[i, j] * 2.0


@dace.program
def transposed_3d_int(A: dace.float64[5, 7, 11], B: dace.float64[5, 7, 11]):
    for i, j, k in dace.map[0:11, 0:7, 0:5]:
        B[k, j, i] = A[k, j, i] + 1.0


@dace.program
def transposed_3d_sym(A: dace.float64[K, N, M], B: dace.float64[K, N, M]):
    for i, j, k in dace.map[0:M, 0:N, 0:K]:
        B[k, j, i] = A[k, j, i] + 1.0


@dace.program
def transposed_2d_mixed(A: dace.float64[7, M], B: dace.float64[7, M]):
    # Strides (M, 1): 1 <= M for every extent, so the order follows.
    for i, j in dace.map[0:M, 0:7]:
        B[j, i] = A[j, i] * 2.0


@dace.program
def transposed_3d_mixed(A: dace.float64[5, N, 11], B: dace.float64[5, N, 11]):
    # Strides (N*11, 11, 1): outermost symbolic, inner two concrete.
    # 11 <= 11*N follows from N >= 1, so the order follows.
    for i, j, k in dace.map[0:11, 0:N, 0:5]:
        B[k, j, i] = A[k, j, i] + 1.0


@dace.program
def transposed_3d_mixed_inner_symbolic(A: dace.float64[7, 5, M], B: dace.float64[7, 5, M]):
    # Strides (5*M, M, 1): two symbolic, one concrete; M <= 5*M for every M.
    for i, j, k in dace.map[0:M, 0:5, 0:7]:
        B[k, j, i] = A[k, j, i] - 1.0


def _expanded(program) -> dace.SDFG:
    """Build the program's SDFG and split its multi-dimensional map into a
    clean nested single-parameter map nest.

    :param program: The ``@dace.program`` to compile.
    :return: The SDFG with the map expanded into a perfect nest.
    """
    sdfg = program.to_sdfg(simplify=True)
    sdfg.apply_transformations_repeated(MapExpansion)
    return sdfg


def _nest_param_order(sdfg: dace.SDFG):
    """Return the single-parameter map params, outermost to innermost, of the
    first perfect map nest found in ``sdfg``.

    :param sdfg: The SDFG to inspect.
    :return: The list of parameter names from outer to inner.
    """
    for state in sdfg.states():
        children = state.scope_children()
        for node in children[None]:
            if not isinstance(node, nodes.MapEntry) or state.entry_node(node) is not None:
                continue
            order, current = [], node
            while current is not None:
                if len(current.map.params) != 1:
                    break
                order.append(current.map.params[0])
                exit_node = state.exit_node(current)
                body = [c for c in children.get(current, []) if c is not exit_node]
                nxt = [c for c in body if isinstance(c, nodes.MapEntry)]
                current = nxt[0] if len(body) == 1 and len(nxt) == 1 else None
            if len(order) >= 2:
                return order
    return []


def test_integer_dims_two_level_reordered():
    rng = np.random.default_rng(42)
    sdfg = _expanded(transposed_2d_int)
    assert _nest_param_order(sdfg) == ["i", "j"]

    a = rng.random((7, 11))
    ref = np.zeros((7, 11))
    copy.deepcopy(sdfg)(A=a.copy(), B=ref)

    assert MinimizeAccessStrides().apply_pass(sdfg, {}) is not None
    # Strides (11, 1): ``i`` (unit) must become innermost.
    assert _nest_param_order(sdfg) == ["j", "i"]

    out = np.zeros((7, 11))
    sdfg(A=a.copy(), B=out)
    assert np.allclose(out, ref) and np.allclose(out, a * 2.0)


def test_integer_dims_already_canonical_is_noop():
    sdfg = _expanded(canonical_2d_int)
    assert _nest_param_order(sdfg) == ["i", "j"]
    assert MinimizeAccessStrides().apply_pass(sdfg, {}) is None
    assert _nest_param_order(sdfg) == ["i", "j"]


def test_integer_dims_three_level_reordered():
    rng = np.random.default_rng(42)
    sdfg = _expanded(transposed_3d_int)
    assert _nest_param_order(sdfg) == ["i", "j", "k"]

    a = rng.random((5, 7, 11))
    ref = np.zeros((5, 7, 11))
    copy.deepcopy(sdfg)(A=a.copy(), B=ref)

    MinimizeAccessStrides().apply_pass(sdfg, {})
    # Strides (77, 11, 1): ``i`` innermost, ``k`` outermost.
    assert _nest_param_order(sdfg) == ["k", "j", "i"]

    out = np.zeros((5, 7, 11))
    sdfg(A=a.copy(), B=out)
    assert np.allclose(out, ref) and np.allclose(out, a + 1.0)


def test_symbolic_dims_two_level_reordered():
    """Strides ``(M, 1)``: ``M >= 1`` wherever the array exists, so ``1 <= M``
    follows from the shape contract and ``i`` (the unit-stride parameter)
    belongs innermost -- the same order the concrete ``(11, 1)`` nest gets.
    """
    rng = np.random.default_rng(42)
    n, m = 12, 17
    sdfg = _expanded(transposed_2d_sym)
    assert _nest_param_order(sdfg) == ["i", "j"]

    a = rng.random((n, m))
    ref = np.zeros((n, m))
    copy.deepcopy(sdfg)(A=a.copy(), B=ref, N=n, M=m)

    # One adjacent interchange realizes the two-level reversal.
    applied = MinimizeAccessStrides().apply_pass(sdfg, {})
    assert applied == 1
    assert _nest_param_order(sdfg) == ["j", "i"]
    # The permuted nest is canonical: a second run finds nothing to swap.
    assert MinimizeAccessStrides().apply_pass(sdfg, {}) is None
    assert _nest_param_order(sdfg) == ["j", "i"]

    out = np.zeros((n, m))
    sdfg(A=a.copy(), B=out, N=n, M=m)
    assert np.allclose(out, ref) and np.allclose(out, a * 2.0)


def test_symbolic_dims_three_level_reordered():
    """Strides ``(N*M, M, 1)``: ``N*M - M`` factors to ``M*(N - 1)``, nonnegative for extents of at least one, so
    the fully symbolic nest reaches the ``k, j, i`` order its concrete twin does."""
    _assert_mixed_reordered(transposed_3d_sym, (5, 7, 11), dict(K=5, N=7, M=11), ["i", "j", "k"], ["k", "j", "i"], 3)


def _assert_mixed_reordered(program, shape, symbols, order_before, order_after, interchanges):
    """A nest mixing static-integer and symbolic dimensions still has a
    deducible stride order, because every stride is a product of extents that
    are each at least one. The pass must reach ``order_after``, be idempotent
    there, and preserve the numerical result.

    :param program: The ``@dace.program``.
    :param shape: Concrete array shape for the run.
    :param symbols: Symbol kwargs (e.g. ``dict(M=17)``).
    :param order_before: Expected parameter order before the pass.
    :param order_after: Expected parameter order after the pass.
    :param interchanges: Expected number of adjacent ``MapInterchange``
                         applications (1 for a two-level reversal, 3 for a
                         three-level one).
    """
    rng = np.random.default_rng(42)
    sdfg = _expanded(program)
    assert _nest_param_order(sdfg) == order_before

    a = rng.random(shape)
    ref = np.zeros(shape)
    copy.deepcopy(sdfg)(A=a.copy(), B=ref, **symbols)

    applied = MinimizeAccessStrides().apply_pass(sdfg, {})
    assert applied == interchanges
    assert _nest_param_order(sdfg) == order_after
    # The permuted nest is canonical, so a second run is a no-op (idempotent).
    assert MinimizeAccessStrides().apply_pass(sdfg, {}) is None
    assert _nest_param_order(sdfg) == order_after

    out = np.zeros(shape)
    sdfg(A=a.copy(), B=out, **symbols)
    assert np.allclose(out, ref)


def test_mixed_dims_2d_one_symbolic_reordered():
    """Static dim 7 + symbolic dim M, strides (M, 1): ``1 <= M`` holds for
    every extent the array exists at, so ``i`` moves innermost. At the
    degenerate ``M == 1`` the two strides tie and either order is equally
    contiguous; at ``M == 0`` the map is empty."""
    _assert_mixed_reordered(transposed_2d_mixed, (7, 17), dict(M=17), ["i", "j"], ["j", "i"], 1)


def test_mixed_dims_3d_outer_symbolic_reordered():
    """Strides (N*11, 11, 1): one symbolic stride does not block the order,
    because ``11 <= 11*N`` follows from ``N >= 1``. The nest reaches the same
    ``k, j, i`` order as its all-concrete (77, 11, 1) twin."""
    _assert_mixed_reordered(transposed_3d_mixed, (5, 7, 11), dict(N=7), ["i", "j", "k"], ["k", "j", "i"], 3)


def test_mixed_dims_3d_two_symbolic_reordered():
    """Strides (5*M, M, 1): two symbolic strides still order, because they
    share the symbolic factor and ``M <= 5*M`` for every M."""
    _assert_mixed_reordered(
        transposed_3d_mixed_inner_symbolic, (7, 5, 13), dict(M=13), ["i", "j", "k"], ["k", "j", "i"], 3
    )


def test_all_concrete_mixed_magnitudes_still_reorders():
    """Sanity: when every dimension is a concrete integer (even with very
    different magnitudes) the order IS deducible, so the pass still
    permutes -- the symbolic guard does not over-suppress."""
    rng = np.random.default_rng(42)
    sdfg = _expanded(transposed_3d_int)
    assert _nest_param_order(sdfg) == ["i", "j", "k"]
    a = rng.random((5, 7, 11))
    ref = np.zeros((5, 7, 11))
    copy.deepcopy(sdfg)(A=a.copy(), B=ref)
    assert MinimizeAccessStrides().apply_pass(sdfg, {}) is not None
    assert _nest_param_order(sdfg) == ["k", "j", "i"]
    out = np.zeros((5, 7, 11))
    sdfg(A=a.copy(), B=out)
    assert np.allclose(out, ref) and np.allclose(out, a + 1.0)


@dace.program
def level_map_over_plane_map(A: dace.float64[N, K, M], B: dace.float64[N, K, M]):
    for k in dace.map[0:K]:
        for i, j in dace.map[0:N, 0:M]:
            B[i, k, j] = A[i, k, j] + 1.0


def _flat_param_order(sdfg: dace.SDFG) -> list[str]:
    """Every parameter of the first top-level map nest, outermost first, across multi-parameter levels."""
    for state in sdfg.states():
        children = state.scope_children()
        for node in children[None]:
            if isinstance(node, nodes.MapEntry):
                order, current = [], node
                while current is not None:
                    order += current.map.params
                    body = [c for c in children[current] if c is not state.exit_node(current)]
                    current = body[0] if len(body) == 1 and isinstance(body[0], nodes.MapEntry) else None
                return order
    return []


def test_multi_parameter_map_is_split_and_reordered():
    """A two-parameter map over ``B[j, i]`` (strides ``(M, 1)``) is split into one map per parameter so ``i``, the
    unit-stride one, can move innermost; nothing pre-expands it."""
    rng = np.random.default_rng(42)
    sdfg = transposed_2d_sym.to_sdfg(simplify=True)
    assert _flat_param_order(sdfg) == ["i", "j"]
    a = rng.random((12, 17))
    ref = np.zeros((12, 17))
    copy.deepcopy(sdfg)(A=a.copy(), B=ref, N=12, M=17)

    assert MinimizeAccessStrides().apply_pass(sdfg, {}) is not None
    assert _flat_param_order(sdfg) == ["j", "i"]
    assert MinimizeAccessStrides().apply_pass(sdfg, {}) is None

    out = np.zeros((12, 17))
    sdfg(A=a.copy(), B=out, N=12, M=17)
    assert np.allclose(out, ref)


def test_level_map_moves_between_the_plane_axes():
    """A map over the middle axis ``k`` around a plane map over ``(i, j)`` of ``B[i, k, j]``: ``k``'s stride ``M``
    sits between ``i``'s ``K*M`` and ``j``'s 1, so the nest becomes ``i, k, j`` -- the plane's outer axis outside
    the level, its contiguous axis still innermost."""
    rng = np.random.default_rng(42)
    sdfg = level_map_over_plane_map.to_sdfg(simplify=True)
    assert _flat_param_order(sdfg) == ["k", "i", "j"]
    a = rng.random((6, 5, 7))
    ref = np.zeros((6, 5, 7))
    copy.deepcopy(sdfg)(A=a.copy(), B=ref, N=6, K=5, M=7)

    assert MinimizeAccessStrides().apply_pass(sdfg, {}) is not None
    assert _flat_param_order(sdfg) == ["i", "k", "j"]

    out = np.zeros((6, 5, 7))
    sdfg(A=a.copy(), B=out, N=6, K=5, M=7)
    assert np.allclose(out, ref) and np.allclose(out, a + 1.0)


@dace.program
def plane_map_over_level_map(A: dace.float64[N, K, M], B: dace.float64[N, K, M]):
    for i, j in dace.map[0:N, 0:M]:
        for k in dace.map[0:K]:
            B[i, k, j] = A[i, k, j] + 1.0


# Reproducer: MinimizeAccessStrides: a nest does not cross a GPU schedule boundary (9ddd337c94)
def test_a_kernel_around_each_threads_loop_is_not_a_nest():
    """A GPU kernel over ``(i, j)`` of ``B[i, k, j]`` around a ``Sequential`` map over ``k`` (qe_vexx_k's offloaded
    fill: each thread walks a SMALL axis) stays as it is: the order across the device boundary is the offload's, and
    moving ``k`` between ``i`` and ``j`` would leave ``j`` a nested kernel."""
    sdfg = plane_map_over_level_map.to_sdfg(simplify=True)
    state = sdfg.start_state
    plane = next(n for n in state.scope_children()[None] if isinstance(n, nodes.MapEntry))
    level = next(n for n in state.scope_children()[plane] if isinstance(n, nodes.MapEntry))
    plane.map.schedule, level.map.schedule = dace.ScheduleType.GPU_Device, dace.ScheduleType.Sequential
    assert _flat_param_order(sdfg) == ["i", "j", "k"]

    assert MinimizeAccessStrides().apply_pass(sdfg, {}) is None
    assert plane.map.params == ["i", "j"] and _flat_param_order(sdfg) == ["i", "j", "k"]


@dace.program
def rotated_3d_int(A: dace.float64[5, 7, 11], B: dace.float64[5, 7, 11]):
    for k, i, j in dace.map[0:11, 0:5, 0:7]:
        B[i, j, k] = A[i, j, k] + 1.0


def test_three_level_cycle_reordered():
    """``k, i, j`` over ``B[i, j, k]`` (strides ``(77, 11, 1)``) targets ``i, j, k``: a cycle, not a transposition.
    Bubble-sorting the target order itself realizes its inverse ``j, k, i`` (``i`` innermost, the largest stride), and
    a second run then returns to ``k, i, j``."""
    rng = np.random.default_rng(42)
    sdfg = _expanded(rotated_3d_int)
    assert _nest_param_order(sdfg) == ["k", "i", "j"]
    a = rng.random((5, 7, 11))
    ref = np.zeros((5, 7, 11))
    copy.deepcopy(sdfg)(A=a.copy(), B=ref)

    assert MinimizeAccessStrides().apply_pass(sdfg, {}) is not None
    assert _nest_param_order(sdfg) == ["i", "j", "k"]
    assert MinimizeAccessStrides().apply_pass(sdfg, {}) is None

    out = np.zeros((5, 7, 11))
    sdfg(A=a.copy(), B=out)
    assert np.allclose(out, ref) and np.allclose(out, a + 1.0)


@dace.program
def offset_tie_2d(x: dace.float64[9], y: dace.float64[7], B: dace.float64[5, 7]):
    for i, j in dace.map[0:5, 0:7]:
        B[i, j] = x[i + 3] * y[j]


def test_nest_inside_a_nested_sdfg_is_reordered():
    """A nest in a nested SDFG is reordered like a top-level one."""
    rng = np.random.default_rng(42)
    inner = _expanded(transposed_2d_int)
    outer = dace.SDFG("outer_of_transposed_2d")
    outer.add_array("A", [7, 11], dace.float64)
    outer.add_array("B", [7, 11], dace.float64)
    state = outer.add_state()
    node = state.add_nested_sdfg(inner, {"A"}, {"B"})
    state.add_edge(state.add_read("A"), None, node, "A", dace.Memlet("A[0:7, 0:11]"))
    state.add_edge(node, "B", state.add_write("B"), None, dace.Memlet("B[0:7, 0:11]"))
    assert _nest_param_order(inner) == ["i", "j"]

    assert MinimizeAccessStrides().apply_pass(outer, {}) is not None
    assert _nest_param_order(inner) == ["j", "i"]

    a = rng.random((7, 11))
    out = np.zeros((7, 11))
    outer(A=a.copy(), B=out)
    assert np.allclose(out, a * 2.0)


def test_equal_strides_keep_the_order_whatever_the_offsets():
    """``i`` and ``j`` both index a unit stride (``x[i + 3]``, ``B[i, j]``'s last axis), so the nest stays as it is:
    the constant offset ``3`` is no reason to move ``i`` inward and make ``B``'s writes strided."""
    sdfg = _expanded(offset_tie_2d)
    assert _nest_param_order(sdfg) == ["i", "j"]
    assert MinimizeAccessStrides().apply_pass(sdfg, {}) is None
    assert _nest_param_order(sdfg) == ["i", "j"]


@dace.program
def unit_stride_tie_2d(A: dace.float64[3, 5], B: dace.float64[5, 3], C: dace.float64[3, 5]):
    for k, i in dace.map[0:5, 0:3]:
        C[i, k] = A[i, k] + B[k, i]


def test_equal_minimal_strides_go_by_their_total():
    """``k`` and ``i`` both index a unit stride once; ``i`` also indexes ``A`` and ``C`` at stride 5 where ``k``
    indexes ``B`` at stride 3, so ``k`` goes inside: two of three accesses contiguous instead of one."""
    rng = np.random.default_rng(42)
    sdfg = _expanded(unit_stride_tie_2d)
    assert _nest_param_order(sdfg) == ["k", "i"]
    a, b = rng.random((3, 5)), rng.random((5, 3))

    assert MinimizeAccessStrides().apply_pass(sdfg, {}) is not None
    assert _nest_param_order(sdfg) == ["i", "k"]
    assert MinimizeAccessStrides().apply_pass(sdfg, {}) is None

    out = np.zeros((3, 5))
    sdfg(A=a.copy(), B=b.copy(), C=out)
    assert np.allclose(out, a + b.T)


@dace.program
def mixed_dtype_einsum(a: dace.complex128[3, 4, 5], b: dace.float64[5, 3, 4]):
    return np.einsum("ijk,kij->ij", a, b)


def test_pure_einsum_map_is_emitted_in_min_stride_order():
    """The scalar einsum nest (operands of two dtypes) takes the operands' layouts, not the letters' order: ``i``
    (stride 4 at least) outermost, ``j`` (unit stride in ``b`` and the output) innermost."""
    rng = np.random.default_rng(42)
    sdfg = mixed_dtype_einsum.to_sdfg(simplify=False)
    orders = [
        node.map.params
        for node, _ in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry) and node.map.params[0].startswith("__einsum_") and len(node.map.params) == 3
    ]
    assert orders == [["__einsum_i", "__einsum_k", "__einsum_j"]]
    a = rng.random((3, 4, 5)) + 1j * rng.random((3, 4, 5))
    b = rng.random((5, 3, 4))
    assert np.allclose(sdfg(a=a, b=b), np.einsum("ijk,kij->ij", a, b))


# Reproducer: a map whose body is a nested SDFG reading through whole-array boundary memlets (ICON velocity
# tendencies through dace-fortran) gave the pass no stride information, so the level stayed innermost on
# column-major arrays and the GPU kernel put it on threadIdx.x
def test_a_nested_body_decides_the_order_on_column_major_arrays():
    inner = dace.SDFG("stride_nested_body")
    inner.add_array("a", [N, M], dace.float64, strides=[1, N])
    inner.add_array("b", [N, M], dace.float64, strides=[1, N])
    body = inner.add_state()
    task = body.add_tasklet("scale", {"x"}, {"y"}, "y = 2 * x")
    body.add_edge(body.add_read("a"), None, task, "x", dace.Memlet("a[jc, jk]"))
    body.add_edge(task, "y", body.add_write("b"), None, dace.Memlet("b[jc, jk]"))

    sdfg = dace.SDFG("stride_nested_kernel")
    sdfg.add_array("a", [N, M], dace.float64, strides=[1, N])
    sdfg.add_array("b", [N, M], dace.float64, strides=[1, N])
    state = sdfg.add_state()
    entry, exit_node = state.add_map("cols", {"jc": "0:N", "jk": "0:M"})
    nested = state.add_nested_sdfg(inner, {"a": None}, {"b": None}, symbol_mapping={"jc": "jc", "jk": "jk", "N": "N"})
    state.add_memlet_path(state.add_read("a"), entry, nested, dst_conn="a", memlet=dace.Memlet("a[0:N, 0:M]"))
    state.add_memlet_path(nested, exit_node, state.add_write("b"), src_conn="b", memlet=dace.Memlet("b[0:N, 0:M]"))
    sdfg.validate()

    MinimizeAccessStrides().apply_pass(sdfg, {})
    sdfg.validate()
    scopes = state.scope_dict()
    entries = [n for n in state.nodes() if isinstance(n, nodes.MapEntry)]
    innermost = [e for e in entries if not any(scopes[o] is e for o in entries)]
    assert [p for e in innermost for p in e.map.params][-1] == "jc"
    a = np.asfortranarray(np.random.default_rng(3).random((5, 4)))
    b = np.asfortranarray(np.zeros((5, 4)))
    sdfg(a=a, b=b, N=5, M=4)
    assert np.allclose(b, 2 * a)


def loop_nest_order(sdfg: dace.SDFG):
    """Loop variables from outermost to innermost across the (single) nest."""
    order = []

    def walk(region):
        for blk in region.nodes():
            if isinstance(blk, LoopRegion):
                order.append(blk.loop_variable)
                walk(blk)

    walk(sdfg)
    return order


def loop_control_tokens(sdfg: dace.SDFG, variable: str):
    """Identifiers appearing anywhere in the loop control of the loop owning ``variable``."""
    found = []

    def walk(region):
        for blk in region.nodes():
            if isinstance(blk, LoopRegion):
                if blk.loop_variable == variable:
                    text = " ".join(
                        code.as_string
                        for code in (blk.init_statement, blk.loop_condition, blk.update_statement)
                        if code is not None
                    )
                    found.append(set(re.findall(r"\b[A-Za-z_]\w*\b", text)))
                walk(blk)

    walk(sdfg)
    assert len(found) == 1, f"expected exactly one loop over {variable}, found {len(found)}"
    return found[0]


#  Rectangular recurrence: i is the unit-stride parallel axis (outer), j carries
#  the recurrence (inner). Interchange must move i innermost.
@dace.program
def recurrence_unit_stride_outer(aa: dace.float64[N, N], bb: dace.float64[N, N]):
    for i in range(N):
        for j in range(1, N):
            aa[j, i] = aa[j - 1, i] + bb[j, i]


def test_interchange_moves_unit_stride_loop_innermost():
    sdfg = recurrence_unit_stride_outer.to_sdfg(simplify=True)
    assert loop_nest_order(sdfg) == ["i", "j"]

    rng = np.random.default_rng(0)
    aa0 = rng.standard_normal((16, 16))
    bb = rng.standard_normal((16, 16))
    ref_aa = aa0.copy()
    sdfg(aa=ref_aa, bb=bb.copy(), N=16)

    applied = MinimizeAccessStrides().apply_pass(sdfg, {})
    assert applied == 1, "the unit-stride DOALL loop i should be interchanged innermost"
    assert loop_nest_order(sdfg) == ["j", "i"], "j (recurrence) outer, i (unit-stride) inner"

    got_aa = aa0.copy()
    sdfg(aa=got_aa, bb=bb.copy(), N=16)
    assert np.allclose(got_aa, ref_aa), "interchange must preserve the result"


#  Triangular nest: the inner bound references the outer loop var, so a metadata
#  swap would change the iteration set. The lower-bound (trapezoidal) form is
#  rebuilt; the upper-bound form is refused.
@dace.program
def trapezoid_lower_bound(aa: dace.float64[N, N], bb: dace.float64[N, N]):
    for j in range(N):
        for i in range(8 * j, N):
            aa[i, j] = aa[i, j] + bb[i, j]


def test_trapezoidal_nest_is_interchanged_by_bound_rewrite():
    """TSVC s1232: the inner loop STARTS at 8*j, so the unit-stride axis (j) is the outer one.
    A metadata swap alone would change the iteration set; the bounds are rebuilt instead."""
    sdfg = trapezoid_lower_bound.to_sdfg(simplify=True)
    assert loop_nest_order(sdfg) == ["j", "i"]
    assert "j" in loop_control_tokens(sdfg, "i"), "the i bound must start out referencing j"

    assert MinimizeAccessStrides().apply_pass(sdfg, {}) == 1
    assert loop_nest_order(sdfg) == ["i", "j"]
    # The trapezoid REWRITE, asserted on the bounds rather than on a stopwatch: the dependence
    # between the two bounds has to change direction with the loops. A metadata swap that left
    # `i in range(8 * j, N)` under a j loop would enumerate a different iteration set.
    assert "j" not in loop_control_tokens(sdfg, "i"), "the i bound must no longer reference j"
    assert "i" in loop_control_tokens(sdfg, "j"), "the rebuilt j bound must be capped by i"
    sdfg.validate()

    n = 64
    aa = np.arange(n * n, dtype=np.float64).reshape(n, n).copy()
    bb = np.arange(n * n, dtype=np.float64).reshape(n, n).copy() * 0.5
    expected = aa.copy()
    for j in range(n):
        for i in range(8 * j, n):
            expected[i, j] = aa[i, j] + bb[i, j]
    sdfg(aa=aa, bb=bb, N=n)
    assert np.allclose(aa, expected)


@dace.program
def trapezoid_from_nonnegative_symbol(aa: dace.float64[N, N], bb: dace.float64[N, N]):
    for j in range(K_NONNEGATIVE, N):
        for i in range(8 * j, N):
            aa[i, j] = aa[i, j] + bb[i, j]


@dace.program
def trapezoid_from_unknown_sign_symbol(aa: dace.float64[N, N], bb: dace.float64[N, N]):
    for j in range(K_ANY, N):
        for i in range(8 * j, N):
            aa[i, j] = aa[i, j] + bb[i, j]


def test_trapezoid_start_proven_nonnegative_by_the_sdfg_facts_is_interchanged():
    """The rewrite needs ``8 * K >= 0``; the sign of ``K`` is a registry fact, not a SymPy assumption."""
    sdfg = trapezoid_from_nonnegative_symbol.to_sdfg(simplify=True)
    assert MinimizeAccessStrides().apply_pass(sdfg, {}) == 1
    assert loop_nest_order(sdfg) == ["i", "j"]
    sdfg.validate()

    n, k = 64, 3
    aa = np.arange(n * n, dtype=np.float64).reshape(n, n).copy()
    bb = np.arange(n * n, dtype=np.float64).reshape(n, n).copy() * 0.5
    expected = aa.copy()
    for j in range(k, n):
        for i in range(8 * j, n):
            expected[i, j] = aa[i, j] + bb[i, j]
    sdfg(aa=aa, bb=bb, N=n, K_NONNEGATIVE=k)
    assert np.allclose(aa, expected)


def test_trapezoid_start_of_unknown_sign_is_refused():
    sdfg = trapezoid_from_unknown_sign_symbol.to_sdfg(simplify=True)
    assert not MinimizeAccessStrides().apply_pass(sdfg, {})
    assert loop_nest_order(sdfg) == ["j", "i"]


@dace.program
def triangular_upper_bound(aa: dace.float64[N, N], bb: dace.float64[N, N]):
    for j in range(N):
        for i in range(0, j + 1):
            aa[i, j] = aa[i, j] + bb[i, j]


def test_reject_triangular_upper_bound():
    """The outer variable in the inner CONDITION is outside the rewrite: the interchanged upper
    bound is not an affine function of the new outer iterate."""
    sdfg = triangular_upper_bound.to_sdfg(simplify=True)
    before = loop_nest_order(sdfg)
    assert not MinimizeAccessStrides().apply_pass(sdfg, {})
    assert loop_nest_order(sdfg) == before


#  Already canonical: the unit-stride axis (i) is already innermost -> no-op.
@dace.program
def unit_stride_already_inner(aa: dace.float64[N, N], bb: dace.float64[N, N]):
    for j in range(1, N):
        for i in range(N):
            aa[j, i] = aa[j - 1, i] + bb[j, i]


def test_noop_when_unit_stride_already_innermost():
    sdfg = unit_stride_already_inner.to_sdfg(simplify=True)
    applied = MinimizeAccessStrides().apply_pass(sdfg, {})
    assert not applied, "no interchange needed when the unit-stride loop is already innermost"
    assert loop_nest_order(sdfg) == ["j", "i"]


#  Unit-stride loop is NOT DOALL: the outer (unit-stride) loop carries the
#  recurrence, so moving it inward is not provably legal -> rejected.
@dace.program
def unit_stride_outer_carries_recurrence(aa: dace.float64[N, N], bb: dace.float64[N, N]):
    for i in range(1, N):
        for j in range(N):
            aa[j, i] = aa[j, i - 1] + bb[j, i]


def test_reject_when_unit_stride_loop_not_doall():
    sdfg = unit_stride_outer_carries_recurrence.to_sdfg(simplify=True)
    before = loop_nest_order(sdfg)
    applied = MinimizeAccessStrides().apply_pass(sdfg, {})
    assert not applied, "a non-DOALL unit-stride loop must not be moved (not provably legal)"
    assert loop_nest_order(sdfg) == before


#  N-level (3-deep) nest: the unit-stride DOALL axis (i) is outermost and must
#  bubble all the way to innermost, past the two recurrence-carrying loops j, k.
@dace.program
def three_level_unit_stride_outer(aa: dace.float64[N, N, N], bb: dace.float64[N, N, N]):
    for i in range(N):
        for j in range(1, N):
            for k in range(1, N):
                aa[k, j, i] = aa[k - 1, j, i] + aa[k, j - 1, i] + bb[k, j, i]


def test_interchange_bubbles_unit_stride_through_three_levels():
    sdfg = three_level_unit_stride_outer.to_sdfg(simplify=True)
    assert loop_nest_order(sdfg) == ["i", "j", "k"]

    rng = np.random.default_rng(1)
    aa0 = rng.standard_normal((10, 10, 10))
    bb = rng.standard_normal((10, 10, 10))
    ref_aa = aa0.copy()
    sdfg(aa=ref_aa, bb=bb.copy(), N=10)

    applied = MinimizeAccessStrides().apply_pass(sdfg, {})
    assert applied == 1, "the unit-stride DOALL axis i must bubble to innermost"
    order = loop_nest_order(sdfg)
    assert order[-1] == "i", f"i (unit-stride) must be innermost, got {order}"
    assert set(order) == {"i", "j", "k"}

    got_aa = aa0.copy()
    sdfg(aa=got_aa, bb=bb.copy(), N=10)
    assert np.allclose(got_aa, ref_aa), "N-level interchange must preserve the result"


#  N-level: the unit-stride DOALL axis sits in the MIDDLE of a 3-deep nest and
#  must bubble one level inward (past the inner recurrence loop) to innermost.
@dace.program
def three_level_unit_stride_middle(bb: dace.float64[N, N, N], cc: dace.float64[N, N, N]):
    for i in range(1, N):
        for j in range(N):
            for k in range(1, N):
                bb[i, k, j] = bb[i - 1, k, j] + bb[i, k - 1, j] + cc[i, k, j]


def test_interchange_bubbles_middle_axis_to_innermost():
    sdfg = three_level_unit_stride_middle.to_sdfg(simplify=True)
    assert loop_nest_order(sdfg) == ["i", "j", "k"]

    rng = np.random.default_rng(2)
    bb0 = rng.standard_normal((10, 10, 10))
    cc = rng.standard_normal((10, 10, 10))
    ref = bb0.copy()
    sdfg(bb=ref, cc=cc.copy(), N=10)

    applied = MinimizeAccessStrides().apply_pass(sdfg, {})
    assert applied == 1, "the unit-stride DOALL middle axis j must bubble to innermost"
    assert loop_nest_order(sdfg) == ["i", "k", "j"], "j (unit-stride) innermost, k stays a sequential loop"

    got = bb0.copy()
    sdfg(bb=got, cc=cc.copy(), N=10)
    assert np.allclose(got, ref), "middle-axis interchange must preserve the result"


#  N-level reject: the unit-stride axis (i, outermost) itself carries a
#  recurrence (aa[k, j, i-1]), so it is not DOALL once innermost -> whole bubble
#  reverts, nest untouched.
@dace.program
def three_level_unit_stride_outer_carries(aa: dace.float64[N, N, N], bb: dace.float64[N, N, N]):
    for i in range(1, N):
        for j in range(1, N):
            for k in range(1, N):
                aa[k, j, i] = aa[k, j, i - 1] + aa[k - 1, j, i] + bb[k, j, i]


def test_reject_three_level_when_moved_axis_not_doall():
    sdfg = three_level_unit_stride_outer_carries.to_sdfg(simplify=True)
    before = loop_nest_order(sdfg)
    applied = MinimizeAccessStrides().apply_pass(sdfg, {})
    assert not applied, "a unit-stride axis that carries a dependence must not be moved"
    assert loop_nest_order(sdfg) == before


#  Imperfect nest (TSVC s2233 shape): the outer body holds TWO sibling inner
#  loops, so it is not a perfect nest -> MinimizeAccessStrides is a no-op here
#  (this shape needs LoopFission first, handled later in the pipeline).
@dace.program
def imperfect_two_sibling_inner(aa: dace.float64[N, N], bb: dace.float64[N, N], cc: dace.float64[N, N]):
    for i in range(1, N):
        for j in range(1, N):
            aa[j, i] = aa[j - 1, i] + cc[j, i]
        for j in range(1, N):
            bb[i, j] = bb[i, j - 1] + cc[i, j]


def test_noop_on_imperfect_nest_two_sibling_inner_loops():
    sdfg = imperfect_two_sibling_inner.to_sdfg(simplify=True)
    before = loop_nest_order(sdfg)
    applied = MinimizeAccessStrides().apply_pass(sdfg, {})
    assert not applied, "an imperfect nest (sibling inner loops) is not a perfect-nest chain"
    assert loop_nest_order(sdfg) == before


#  2D wavefront (TSVC s2111 shape): the unit-stride axis i is ALREADY innermost
#  (and carries a dependence). No axis to move inward -> no-op (skewing, not
#  permutation, is what unlocks this one).
@dace.program
def wavefront_unit_stride_inner(aa: dace.float64[N, N]):
    for j in range(1, N):
        for i in range(1, N):
            aa[j, i] = (aa[j, i - 1] + aa[j - 1, i]) / 1.9


def test_noop_on_wavefront_unit_stride_already_inner():
    sdfg = wavefront_unit_stride_inner.to_sdfg(simplify=True)
    applied = MinimizeAccessStrides().apply_pass(sdfg, {})
    assert not applied, "unit-stride already innermost -> nothing to interchange"
    assert loop_nest_order(sdfg) == ["j", "i"]


#  Rectangular mixed-direction dependence (i:<, j:>): unit-stride i is OUTER,
#  write a[j, i] reads a[j+1, i-1]. Moving i innermost reverses the anti-
#  dependence -> the interchange is ILLEGAL. i is "parallelizable innermost"
#  (for fixed j the write row j and read row j+1 never alias) but NOT freely
#  interchangeable. Must be refused.
@dace.program
def mixed_dir_2d(a: dace.float64[NN, N], b: dace.float64[NN, N]):
    for i in range(1, NN):
        for j in range(NN - 1):
            a[j, i] = a[j + 1, i - 1] + b[j, i]


def ref_mixed_dir_2d(a, b, n):
    for i in range(1, n):
        for j in range(n - 1):
            a[j, i] = a[j + 1, i - 1] + b[j, i]


def test_reject_mixed_direction_interchange_2d():
    n = 9
    rng = np.random.default_rng(0)
    a0 = rng.standard_normal((n, n))
    bb = rng.standard_normal((n, n))
    a_ref = a0.copy()
    ref_mixed_dir_2d(a_ref, bb, n)

    sdfg = mixed_dir_2d.to_sdfg(simplify=True)
    before = loop_nest_order(sdfg)
    applied = MinimizeAccessStrides().apply_pass(sdfg, {})
    assert not applied, "an interchange-illegal (<, >) dependence must not be committed"
    assert loop_nest_order(sdfg) == before

    a_got = a0.copy()
    sdfg(a=a_got, b=bb.copy(), N=n)
    assert np.array_equal(a_ref, a_got), "refused nest must compute the original result bit-exact"


#  3-level mixed-direction (i:<, j:>): unit-stride i outermost must bubble past
#  j and k. The i-past-j swap is illegal (read a[k, j+1, i-1]). The DOALL oracle
#  on the FINAL innermost position must not wrongly certify it.
@dace.program
def mixed_dir_3d(a: dace.float64[NN, N, N], b: dace.float64[NN, N, N]):
    for i in range(1, NN):
        for j in range(NN - 1):
            for k in range(NN):
                a[k, j, i] = a[k, j + 1, i - 1] + b[k, j, i]


def ref_mixed_dir_3d(a, b, n):
    for i in range(1, n):
        for j in range(n - 1):
            for k in range(n):
                a[k, j, i] = a[k, j + 1, i - 1] + b[k, j, i]


def test_reject_mixed_direction_interchange_3d():
    n = 7
    rng = np.random.default_rng(1)
    a0 = rng.standard_normal((n, n, n))
    bb = rng.standard_normal((n, n, n))
    a_ref = a0.copy()
    ref_mixed_dir_3d(a_ref, bb, n)

    sdfg = mixed_dir_3d.to_sdfg(simplify=True)
    before = loop_nest_order(sdfg)
    applied = MinimizeAccessStrides().apply_pass(sdfg, {})
    assert not applied, "a 3-level illegal i-past-j swap must not be certified by the innermost oracle"
    assert loop_nest_order(sdfg) == before

    a_got = a0.copy()
    sdfg(a=a_got, b=bb.copy(), N=n)
    assert np.array_equal(a_ref, a_got)


#  Triangular between the moved axis and a non-adjacent bubbled-past axis:
#  unit-stride i is DOALL (recurrence lives in j), but the innermost loop k has
#  a bound k in range(i, NN) that references i. A metadata swap of the i-k pair
#  would change the iteration SET, so `bounds_independent` refuses it and
#  `swap_loop_trapezoid` rebuilds both bounds to enumerate the same set instead.
@dace.program
def triangular_i_k(a: dace.float64[NN, N, N], b: dace.float64[NN, N, N]):
    for i in range(NN):
        for j in range(1, NN):
            for k in range(i, NN):
                a[k, j, i] = a[k, j - 1, i] + b[k, j, i]


def ref_triangular_i_k(a, b, n):
    for i in range(n):
        for j in range(1, n):
            for k in range(i, n):
                a[k, j, i] = a[k, j - 1, i] + b[k, j, i]


def test_trapezoid_bound_on_bubbled_axis_is_interchanged():
    """The i-k pair is triangular, so the swap must rebuild the bounds rather than relabel them."""
    n = 8
    rng = np.random.default_rng(2)
    a0 = rng.standard_normal((n, n, n))
    bb = rng.standard_normal((n, n, n))
    a_ref = a0.copy()
    ref_triangular_i_k(a_ref, bb, n)

    sdfg = triangular_i_k.to_sdfg(simplify=True)
    assert loop_nest_order(sdfg) == ["i", "j", "k"]
    assert "i" in loop_control_tokens(sdfg, "k"), "the k bound must start out referencing i"

    applied = MinimizeAccessStrides().apply_pass(sdfg, {})
    assert applied, "a trapezoidal pair is interchangeable and must not be refused"
    # Unit-stride i innermost, and the j-carried recurrence pushed outermost, where it is safe.
    assert loop_nest_order(sdfg) == ["j", "k", "i"]
    # The dependence between the two bounds must have MOVED, not merely been renamed: a metadata
    # swap that left `k in range(i, NN)` under an i loop would enumerate a different set.
    assert "i" not in loop_control_tokens(sdfg, "k"), "the k bound must no longer reference i"
    assert "k" in loop_control_tokens(sdfg, "i"), "the rebuilt i bound must be capped by k"

    a_got = a0.copy()
    sdfg(a=a_got, b=bb.copy(), N=n)
    assert np.array_equal(a_ref, a_got)


@pytest.mark.parametrize("n", [1, 2, 5, 13])
def test_trapezoid_interchange_preserves_the_iteration_set(n):
    """The rewritten bounds must enumerate the same set at sizes the N=8 case cannot distinguish."""
    rng = np.random.default_rng(n)
    a0 = rng.standard_normal((n, n, n))
    bb = rng.standard_normal((n, n, n))
    a_ref = a0.copy()
    ref_triangular_i_k(a_ref, bb, n)

    sdfg = triangular_i_k.to_sdfg(simplify=True)
    assert MinimizeAccessStrides().apply_pass(sdfg, {})
    a_got = a0.copy()
    sdfg(a=a_got, b=bb.copy(), N=n)
    assert np.array_equal(a_ref, a_got)


#  Positive control: a genuinely DOALL unit-stride axis IS interchanged, and the
#  result is bit-exact (no reduction reordering, no data movement change).
@dace.program
def legal_doall_3d(a: dace.float64[NN, N, N], b: dace.float64[NN, N, N]):
    for i in range(NN):
        for j in range(1, NN):
            for k in range(1, NN):
                a[k, j, i] = a[k - 1, j, i] + a[k, j - 1, i] + b[k, j, i]


def ref_legal_doall_3d(a, b, n):
    for i in range(n):
        for j in range(1, n):
            for k in range(1, n):
                a[k, j, i] = a[k - 1, j, i] + a[k, j - 1, i] + b[k, j, i]


def test_legal_doall_interchange_is_bit_exact():
    n = 8
    rng = np.random.default_rng(3)
    a0 = rng.standard_normal((n, n, n))
    bb = rng.standard_normal((n, n, n))
    a_ref = a0.copy()
    ref_legal_doall_3d(a_ref, bb, n)

    sdfg = legal_doall_3d.to_sdfg(simplify=True)
    applied = MinimizeAccessStrides().apply_pass(sdfg, {})
    assert applied == 1
    assert loop_nest_order(sdfg)[-1] == "i", "unit-stride i must be innermost"

    a_got = a0.copy()
    sdfg(a=a_got, b=bb.copy(), N=n)
    assert np.array_equal(a_ref, a_got), "a legal DOALL interchange must be bit-exact vs the sequential reference"


#  A/B: the interchange is the whole difference between the two binaries, so the
#  measurement isolates access order (both nests stay sequential, same work).
@dace.program
def s1232(aa: dace.float64[N, N], bb: dace.float64[N, N], cc: dace.float64[N, N]):
    for j in range(N):
        for i in range(8 * j, N):
            aa[i, j] = bb[i, j] + cc[i, j]


@pytest.mark.perf
def test_trapezoid_interchange_is_faster():
    """Same iteration set, same arithmetic, opposite access order: the strided nest touches a new
    cache line per iteration. Measured 16x (N=1024) and 28x (N=2048) here; assert only 2x, which
    no cache hierarchy inverts."""
    n = 1024
    rng = np.random.default_rng(0)
    bb = rng.random((n, n))
    cc = rng.random((n, n))

    def build(permute: bool):
        sdfg = s1232.to_sdfg(simplify=True)
        if permute:
            assert MinimizeAccessStrides().apply_pass(sdfg, {}) == 1
        return sdfg.compile()

    def best(csdfg) -> tuple:
        aa = np.zeros((n, n))
        csdfg(aa=aa, bb=bb, cc=cc, N=n)  # warm the caches and the first-call overhead
        times = []
        for repeat in range(25):  # The fastest of many: under a loaded node a few repetitions all see other processes
            start = time.perf_counter()
            csdfg(aa=aa, bb=bb, cc=cc, N=n)
            times.append(time.perf_counter() - start)
        return min(times), aa

    strided, aa_strided = best(build(False))
    unit, aa_unit = best(build(True))
    assert np.allclose(aa_strided, aa_unit)
    assert unit * 2 < strided, f"unit-stride {unit:.4f}s not faster than strided {strided:.4f}s"


def test_constant_strides_score_as_a_number():
    """``i`` strides 320 in one array and 64 in the other: its score is 64, which the passes compare with ``<``. With a
    symbolic stride among them the score stays unknown to :func:`score_to_float`."""
    sdfg = dace.SDFG("constant_strides")
    begins = [dace.symbolic.pystr_to_symbolic(index) for index in ("i", "0")]
    accesses = []
    for name, row in (("wide", 320), ("narrow", 64), ("by_symbol", N)):
        _, desc = sdfg.add_array(name, [8, row], dace.float64)
        accesses.append((desc, dace.Memlet(f"{name}[i, 0]"), begins))
    smallest = score_accesses(accesses[:2], ["i"])["i"][0]
    assert smallest == 64 and smallest < 65
    assert score_to_float(score_accesses(accesses, ["i"])["i"][0]) == float("inf")


# Reproducer: QE cegterg's residual update lost collapse(2). ``ew[j]`` indexes j with stride 1, and the Min of that and
# the row length of resid, an IfExpr, compared as strictly smaller than the unit stride of i
@pytest.mark.parametrize("params", [("j", "i"), ("i", "j")])
def test_a_unit_stride_tie_is_broken_by_the_total_stride_under_a_conditional_extent(params: tuple[str, str]):
    sdfg = dace.SDFG("conditional_extent_" + "".join(params))
    for symbol in ("M", "p", "n0", "nx"):
        sdfg.add_symbol(symbol, dace.int64)
    row = dace.symbolic.pystr_to_symbolic("IfExpr(Eq(p, 1), n0, p * nx)")
    sdfg.add_array("ew", [dace.symbol("M")], dace.float64)
    sdfg.add_array("resid", [dace.symbol("M"), row], dace.float64)
    ranges = {"j": "0:M", "i": "0:IfExpr(Eq(p, 1), n0, p * nx)"}
    sdfg.add_state().add_mapped_tasklet(
        "update",
        {name: ranges[name] for name in params},
        {"e": dace.Memlet("ew[j]")},
        "r = e",
        {"r": dace.Memlet("resid[j, i]")},
        external_edges=True,
    )
    sdfg.apply_transformations_repeated(MapExpansion)

    MinimizeAccessStrides().apply_pass(sdfg, {})

    (state,) = sdfg.states()
    outer = next(n for n in state.nodes() if isinstance(n, nodes.MapEntry) and state.entry_node(n) is None)
    assert outer.map.params == ["j"]


# Reproducer: canonical_gpu left bitonic merge's inner loop to one thread per row. idx indexes no axis with a unit
# coefficient, and that missing stride compared as larger than the row length
@pytest.mark.parametrize("stride", [1024, dace.symbol("N")])
def test_a_parameter_without_a_unit_stride_is_not_ordered_against_a_long_stride(stride):
    with pytest.raises(UndecidableStride):
        stride_difference_sign(stride, NO_HOME_SCORE)
    assert stride_difference_sign(1, NO_HOME_SCORE) == -1
    assert stride_difference_sign(NO_HOME_SCORE, 1) == 1
    assert stride_difference_sign(NO_HOME_SCORE, NO_HOME_SCORE) == 0


if __name__ == "__main__":
    test_a_parameter_without_a_unit_stride_is_not_ordered_against_a_long_stride(1024)
    test_a_unit_stride_tie_is_broken_by_the_total_stride_under_a_conditional_extent(("j", "i"))
    test_integer_dims_two_level_reordered()
    test_integer_dims_already_canonical_is_noop()
    test_integer_dims_three_level_reordered()
    test_symbolic_dims_two_level_reordered()
    test_symbolic_dims_three_level_reordered()
    test_mixed_dims_2d_one_symbolic_reordered()
    test_mixed_dims_3d_outer_symbolic_reordered()
    test_mixed_dims_3d_two_symbolic_reordered()
    test_all_concrete_mixed_magnitudes_still_reorders()
    test_multi_parameter_map_is_split_and_reordered()
    test_level_map_moves_between_the_plane_axes()
    test_a_kernel_around_each_threads_loop_is_not_a_nest()
    test_three_level_cycle_reordered()
    test_nest_inside_a_nested_sdfg_is_reordered()
    test_equal_strides_keep_the_order_whatever_the_offsets()
    test_equal_minimal_strides_go_by_their_total()
    test_pure_einsum_map_is_emitted_in_min_stride_order()
    test_a_nested_body_decides_the_order_on_column_major_arrays()
    test_interchange_moves_unit_stride_loop_innermost()
    test_trapezoidal_nest_is_interchanged_by_bound_rewrite()
    test_trapezoid_start_proven_nonnegative_by_the_sdfg_facts_is_interchanged()
    test_trapezoid_start_of_unknown_sign_is_refused()
    test_reject_triangular_upper_bound()
    test_noop_when_unit_stride_already_innermost()
    test_reject_when_unit_stride_loop_not_doall()
    test_interchange_bubbles_unit_stride_through_three_levels()
    test_interchange_bubbles_middle_axis_to_innermost()
    test_reject_three_level_when_moved_axis_not_doall()
    test_noop_on_imperfect_nest_two_sibling_inner_loops()
    test_noop_on_wavefront_unit_stride_already_inner()
    test_trapezoid_interchange_is_faster()
    test_reject_mixed_direction_interchange_2d()
    test_reject_mixed_direction_interchange_3d()
    test_trapezoid_bound_on_bubbled_axis_is_interchanged()
    test_trapezoid_interchange_preserves_the_iteration_set(1)
    test_trapezoid_interchange_preserves_the_iteration_set(2)
    test_trapezoid_interchange_preserves_the_iteration_set(5)
    test_trapezoid_interchange_preserves_the_iteration_set(13)
    test_legal_doall_interchange_is_bit_exact()
