# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for the ``MinimizeStridePermutation`` canonicalization pass.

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
"""

import copy

import numpy as np

import dace
from dace.sdfg import nodes
from dace.transformation.dataflow import MapExpansion
from dace.transformation.passes.minimize_stride_permutation import MinimizeStridePermutation

K, N, M = (dace.symbol(s) for s in ("K", "N", "M"))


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

    assert MinimizeStridePermutation().apply_pass(sdfg, {}) is not None
    # Strides (11, 1): ``i`` (unit) must become innermost.
    assert _nest_param_order(sdfg) == ["j", "i"]

    out = np.zeros((7, 11))
    sdfg(A=a.copy(), B=out)
    assert np.allclose(out, ref) and np.allclose(out, a * 2.0)


def test_integer_dims_already_canonical_is_noop():
    sdfg = _expanded(canonical_2d_int)
    assert _nest_param_order(sdfg) == ["i", "j"]
    assert MinimizeStridePermutation().apply_pass(sdfg, {}) is None
    assert _nest_param_order(sdfg) == ["i", "j"]


def test_integer_dims_three_level_reordered():
    rng = np.random.default_rng(42)
    sdfg = _expanded(transposed_3d_int)
    assert _nest_param_order(sdfg) == ["i", "j", "k"]

    a = rng.random((5, 7, 11))
    ref = np.zeros((5, 7, 11))
    copy.deepcopy(sdfg)(A=a.copy(), B=ref)

    MinimizeStridePermutation().apply_pass(sdfg, {})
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
    applied = MinimizeStridePermutation().apply_pass(sdfg, {})
    assert applied is not None and sum(applied.values()) == 1
    assert _nest_param_order(sdfg) == ["j", "i"]
    # The permuted nest is canonical: a second run finds nothing to swap.
    assert MinimizeStridePermutation().apply_pass(sdfg, {}) is None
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

    applied = MinimizeStridePermutation().apply_pass(sdfg, {})
    assert applied is not None and sum(applied.values()) == interchanges
    assert _nest_param_order(sdfg) == order_after
    # The permuted nest is canonical, so a second run is a no-op (idempotent).
    assert MinimizeStridePermutation().apply_pass(sdfg, {}) is None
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
    assert MinimizeStridePermutation().apply_pass(sdfg, {}) is not None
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

    assert MinimizeStridePermutation().apply_pass(sdfg, {}) is not None
    assert _flat_param_order(sdfg) == ["j", "i"]
    assert MinimizeStridePermutation().apply_pass(sdfg, {}) is None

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

    assert MinimizeStridePermutation().apply_pass(sdfg, {}) is not None
    assert _flat_param_order(sdfg) == ["i", "k", "j"]

    out = np.zeros((6, 5, 7))
    sdfg(A=a.copy(), B=out, N=6, K=5, M=7)
    assert np.allclose(out, ref) and np.allclose(out, a + 1.0)


@dace.program
def plane_map_over_level_map(A: dace.float64[N, K, M], B: dace.float64[N, K, M]):
    for i, j in dace.map[0:N, 0:M]:
        for k in dace.map[0:K]:
            B[i, k, j] = A[i, k, j] + 1.0


# Reproducer: MinimizeStridePermutation: a nest does not cross a GPU schedule boundary (9ddd337c94)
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

    assert MinimizeStridePermutation().apply_pass(sdfg, {}) is None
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

    assert MinimizeStridePermutation().apply_pass(sdfg, {}) is not None
    assert _nest_param_order(sdfg) == ["i", "j", "k"]
    assert MinimizeStridePermutation().apply_pass(sdfg, {}) is None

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

    assert MinimizeStridePermutation().apply_pass(outer, {}) is not None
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
    assert MinimizeStridePermutation().apply_pass(sdfg, {}) is None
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

    assert MinimizeStridePermutation().apply_pass(sdfg, {}) is not None
    assert _nest_param_order(sdfg) == ["i", "k"]
    assert MinimizeStridePermutation().apply_pass(sdfg, {}) is None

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

    MinimizeStridePermutation().apply_pass(sdfg, {})
    sdfg.validate()
    scopes = state.scope_dict()
    entries = [n for n in state.nodes() if isinstance(n, nodes.MapEntry)]
    innermost = [e for e in entries if not any(scopes[o] is e for o in entries)]
    assert [p for e in innermost for p in e.map.params][-1] == "jc"
    a = np.asfortranarray(np.random.default_rng(3).random((5, 4)))
    b = np.asfortranarray(np.zeros((5, 4)))
    sdfg(a=a, b=b, N=5, M=4)
    assert np.allclose(b, 2 * a)


if __name__ == "__main__":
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
