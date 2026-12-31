# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The production scalar-spec and library-contraction recognizers on their canonical input shapes.

Scalar (tasklet) bodies use ``scalar_specs`` on ``to_sdfg(simplify=True)``; nests around a contraction library node
use ``library_contraction`` on the ``ingest`` + ``normalize_statements`` prefix of ``canonicalize``.
"""

import numpy as np

import dace
from dace import SDFG
from dace.frontend.python.parser import DaceProgram
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion, SDFGState
from dace.transformation.passes.canonicalize.idiom_recognition import contraction as analysis
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N")
NB, K, M = (dace.symbol(s) for s in ("NB", "K", "M"))
P = dace.symbol("P")


@dace.program
def matmul(A: dace.float64[N, N], B: dace.float64[N, N], C: dace.float64[N, N]):
    for i in range(N):
        for j in range(N):
            for k in range(N):
                C[i, j] += A[i, k] * B[k, j]


@dace.program
def alpha_matmul(A: dace.float64[N, N], B: dace.float64[N, N], C: dace.float64[N, N]):
    for i in range(N):
        for j in range(N):
            for k in range(N):
                C[i, j] += 2.5 * A[i, k] * B[k, j]


@dace.program
def map_matmul(A: dace.float64[N, N], B: dace.float64[N, N], C: dace.float64[N, N]):
    for i, j, k in dace.map[0:N, 0:N, 0:N]:
        with dace.tasklet:
            a << A[i, k]
            b << B[k, j]
            c >> C(1, lambda x, y: x + y)[i, j]
            c = a * b


@dace.program
def mixed_loop_map_matmul(A: dace.float64[N, N], B: dace.float64[N, N], C: dace.float64[N, N]):
    for i in range(N):
        for j, k in dace.map[0:N, 0:N]:
            with dace.tasklet:
                a << A[i, k]
                b << B[k, j]
                c >> C(1, lambda x, y: x + y)[i, j]
                c = a * b


@dace.program
def elementwise(x: dace.float64[N], y: dace.float64[N]):
    for i in range(N):
        y[i] = x[i] + 1.0


@dace.program
def matrix_transpose(A: dace.float64[N, N], B: dace.float64[N, N]):
    for i in range(N):
        for j in range(N):
            B[i, j] = A[j, i]


@dace.program
def triangular_matvec(A: dace.float64[N, N], x: dace.float64[N], y: dace.float64[N]):
    for i in range(N):
        for j in range(i):
            y[i] += A[i, j] * x[j]


@dace.program
def self_referential_matmul(C: dace.float64[N, N], B: dace.float64[N, N]):
    for i in range(N):
        for j in range(N):
            for k in range(N):
                C[i, j] += C[i, k] * B[k, j]


@dace.program
def n2c_map_gemm(A: dace.float64[NB, N, K], B: dace.float64[K, M], C: dace.float64[NB, N, M]):
    for b in dace.map[0:NB]:
        C[b] = A[b] @ B


@dace.program
def n2c_loop_dot_scalar(A: dace.float64[N, K], out: dace.float64[1]):
    s = 0.0
    for i in range(N):
        s = s + A[i, :] @ A[i, :]
    out[0] = s


@dace.program
def n2c_loop_init(A: dace.float64[NB, N, K], B: dace.float64[NB, K, M], C: dace.float64[N, M]):
    C[:] = 0
    for k in range(NB):
        C += A[k] @ B[k]


@dace.program
def n2c_strided(A: dace.float64[2 * NB, N, K], B: dace.float64[K, M], C: dace.float64[NB, N, M]):
    for b in dace.map[0:NB]:
        C[b] = A[2 * b] @ B


@dace.program
def n2c_second_tasklet(
    A: dace.float64[NB, N, K], B: dace.float64[K, M], C: dace.float64[NB, N, M], D: dace.float64[NB]
):
    for b in dace.map[0:NB]:
        C[b] = A[b] @ B
        D[b] = A[b, 0, 0] * 2.0


@dace.program
def fixed_coordinate_overlap(X: dace.complex128[N, M], V: dace.complex128[P, N, M], C: dace.complex128[N, N]):
    for i in range(N):
        for j in range(N):
            for l in range(M):
                C[i, j] += X[i, l] * np.conj(V[K - 1, j, l])


@dace.program
def part_overlap(A: dace.complex128[N, M], B: dace.complex128[N, M], C: dace.float64[N, N]):
    for i in range(N):
        for j in range(N):
            for l in range(M):
                C[i, j] += np.real(A[i, l]) * np.real(B[j, l]) + np.imag(A[i, l]) * np.imag(B[j, l])


def simplified(program: DaceProgram) -> SDFG:
    """The SDFG the scalar matcher reads in its tests."""
    return program.to_sdfg(simplify=True)


def normalized(program: DaceProgram) -> SDFG:
    """The SDFG the library matcher reads: normalized, but nothing lifted yet."""
    return canonicalize(program.to_sdfg(simplify=False), stages=["ingest", "normalize_statements"])


def outermost_loop(sdfg: SDFG) -> LoopRegion:
    """The loop a nest is rooted at: the one no other loop contains."""
    loops = [
        region
        for region in sdfg.all_control_flow_regions(recursive=True)
        if isinstance(region, LoopRegion) and region.loop_variable
    ]
    return next(loop for loop in loops if not isinstance(loop.parent_graph, LoopRegion))


def top_maps(sdfg: SDFG) -> list[tuple[SDFGState, nodes.MapEntry]]:
    """Every ``(state, entry)`` whose map sits at its state's top level."""
    return [
        (state, node)
        for state in sdfg.states()
        for node in state.scope_children()[None]
        if isinstance(node, nodes.MapEntry)
    ]


def test_scalar_loop_matmul_is_a_contraction() -> None:
    sdfg = simplified(matmul)
    loop = outermost_loop(sdfg)
    found = analysis.scalar_specs(sdfg, loop)
    assert isinstance(found, list) and len(found) == 1
    spec = found[0]
    assert spec.einsum_str == "ij,jk->ik"
    assert float(spec.alpha) == 1.0 and float(spec.beta) == 1.0
    assert [operand[1] for operand in spec.inputs] == ["A", "B"] and spec.output[1] == "C"
    record = analysis.scalar_record(loop)
    assert record is not None and [axis.param for axis in record.axes] == ["i", "j", "k"]
    assert record.entry is None
    assert analysis.loop_axis(loop) is not None and analysis.loop_axis(loop).parallel is False


def test_scalar_loop_alpha_folds_into_alpha() -> None:
    sdfg = simplified(alpha_matmul)
    loop = outermost_loop(sdfg)
    found = analysis.scalar_specs(sdfg, loop)
    assert isinstance(found, list) and len(found) == 1
    assert found[0].einsum_str == "ij,jk->ik" and float(found[0].alpha) == 2.5
    assert [operand[1] for operand in found[0].inputs] == ["A", "B"] and found[0].output[1] == "C"
    record = analysis.scalar_record(loop)
    assert record is not None and [axis.param for axis in record.axes] == ["i", "j", "k"]
    assert analysis.loop_axis(loop) is not None and analysis.loop_axis(loop).parallel is False


def test_scalar_map_form_is_a_contraction() -> None:
    sdfg = simplified(map_matmul)
    (state, entry) = top_maps(sdfg)[0]
    found = analysis.scalar_specs(sdfg, entry, state)
    assert isinstance(found, list) and len(found) == 1
    assert found[0].einsum_str == "ij,jk->ik" and float(found[0].beta) == 1.0
    assert [operand[1] for operand in found[0].inputs] == ["A", "B"] and found[0].output[1] == "C"
    record = analysis.scalar_record(entry, state)
    assert record is not None and [axis.param for axis in record.axes] == ["i", "j", "k"]
    axes = analysis.map_axes(entry)
    assert axes is not None and [axis.param for axis in axes] == ["i", "j", "k"]
    assert all(axis.parallel for axis in axes)


def test_scalar_mixed_nest_is_a_contraction() -> None:
    sdfg = simplified(mixed_loop_map_matmul)
    loop = outermost_loop(sdfg)
    found = analysis.scalar_specs(sdfg, loop)
    assert isinstance(found, list) and len(found) == 1
    assert found[0].einsum_str == "ij,jk->ik"
    assert [operand[1] for operand in found[0].inputs] == ["A", "B"] and found[0].output[1] == "C"
    (state, entry) = top_maps(sdfg)[0]
    axes = analysis.checked_axes([loop], [entry])
    assert axes is not None and set(axes) == {"i", "j", "k"}
    assert axes["i"].parallel is False
    assert axes["j"].parallel is True and axes["k"].parallel is True


def test_scalar_inner_map_sees_outer_indices_as_points() -> None:
    """The inner map contracts over its own params; the outer loop index is a fixed point."""
    sdfg = simplified(mixed_loop_map_matmul)
    (state, entry) = top_maps(sdfg)[0]
    found = analysis.scalar_specs(sdfg, entry, state)
    assert isinstance(found, list) and len(found) == 1
    spec = found[0]
    assert spec.einsum_str == "i,ij->j"
    assert spec.inputs[0][2][0] == (dace.symbol("i"), dace.symbol("i"), 1)
    axes = {axis.param: axis for axis in analysis.map_axes(entry)}
    dims = analysis.spec_operand_dims(sdfg, spec.inputs[0][1], spec.inputs[0][2], axes)
    assert dims is not None and isinstance(dims[0], analysis.Point)


def test_library_map_of_gemms_is_a_contraction() -> None:
    sdfg = simplified(n2c_map_gemm)
    (state, entry) = top_maps(sdfg)[0]
    found = analysis.library_contraction(sdfg, entry, state)
    assert found is not None
    assert found.einsum_str == "aik,kj->aij" and float(found.beta) == 0.0
    assert [op.array for op in found.operands] == ["A", "B"] and found.output.array == "C"


def test_library_loop_of_dots_is_a_contraction() -> None:
    sdfg = normalized(n2c_loop_dot_scalar)
    found = analysis.library_contraction(sdfg, outermost_loop(sdfg))
    assert found is not None
    assert found.einsum_str == "ak,ak->" and float(found.beta) == 1.0


def test_library_zero_init_folds_beta_and_kills_zeros() -> None:
    sdfg = normalized(n2c_loop_init)
    found = analysis.library_contraction(sdfg, outermost_loop(sdfg))
    assert found is not None
    assert found.einsum_str == "aik,akj->ij" and float(found.beta) == 0.0
    assert found.dead_zeros is not None


def test_elementwise_is_no_contraction() -> None:
    sdfg = simplified(elementwise)
    assert analysis.scalar_specs(sdfg, outermost_loop(sdfg)) is None


def test_transpose_uses_transpose_spec() -> None:
    sdfg = simplified(matrix_transpose)
    assert isinstance(analysis.scalar_specs(sdfg, outermost_loop(sdfg)), analysis.TransposeSpec)


def test_triangular_bound_is_no_contraction() -> None:
    sdfg = simplified(triangular_matvec)
    assert analysis.scalar_specs(sdfg, outermost_loop(sdfg)) is None


def test_self_reference_is_no_contraction() -> None:
    sdfg = simplified(self_referential_matmul)
    assert analysis.scalar_specs(sdfg, outermost_loop(sdfg)) is None


def test_strided_library_index_is_no_contraction() -> None:
    sdfg = normalized(n2c_strided)
    assert analysis.library_contraction(sdfg, outermost_loop(sdfg)) is None


def test_second_tasklet_in_body_is_no_contraction() -> None:
    sdfg = normalized(n2c_second_tasklet)
    assert analysis.library_contraction(sdfg, outermost_loop(sdfg)) is None


def test_map_entry_without_its_state_is_no_contraction() -> None:
    """A map entry names no state or SDFG on its own, so the analysis needs the state passed in."""
    sdfg = simplified(n2c_map_gemm)
    (state, entry) = top_maps(sdfg)[0]
    assert state is not None and analysis.scalar_specs(sdfg, entry) is None


def test_conjugated_operand_is_a_prepared_spec() -> None:
    sdfg = simplified(fixed_coordinate_overlap)
    found = analysis.scalar_specs(sdfg, outermost_loop(sdfg))
    assert isinstance(found, list) and len(found) == 1 and found[0].prepared


@dace.program
def loop_matmul_epilogue_copy(
    A: dace.float64[NB, N, K],
    B: dace.float64[NB, K, M],
    C: dace.float64[N, M],
    Pin: dace.float64[N, M],
    Q: dace.float64[N, M],
):
    for b in range(NB):
        tmp = np.matmul(A[b], B[b])
        for i in range(N):
            for j in range(M):
                C[i, j] += tmp[i, j]
                Q[i, j] = Pin[i, j]


# Reproducer: an epilogue state holding a copy beside the accumulation dropped the copy when the nest lifted.
def test_an_epilogue_beside_the_accumulation_is_not_dropped() -> None:
    sdfg = loop_matmul_epilogue_copy.to_sdfg(simplify=False)
    sdfg.name = "contraction_epilogue_copy"
    canonicalize(sdfg, validate=True)
    rng = np.random.default_rng(0)
    a, b = rng.random((3, 4, 5)), rng.random((3, 5, 2))
    pin, c0 = rng.random((4, 2)), rng.random((4, 2))
    c, q = c0.copy(), np.zeros_like(pin)
    sdfg(A=a, B=b, C=c, Pin=pin, Q=q, NB=3, N=4, K=5, M=2)
    assert np.allclose(c, c0 + (a @ b).sum(axis=0))
    assert np.allclose(q, pin)


@dace.program
def loop_matmul_epilogue(
    A: dace.float64[NB, N, K],
    B: dace.float64[NB, K, M],
    C: dace.float64[N, M],
):
    for b in range(NB):
        tmp = np.matmul(A[b], B[b])
        for i in range(N):
            for j in range(M):
                C[i, j] += tmp[i, j]


# Reproducer: an ordering-only edge in the epilogue state is not data content and must not block the lift.
def test_an_ordering_only_edge_in_the_epilogue_still_lifts() -> None:
    sdfg = loop_matmul_epilogue.to_sdfg(simplify=False)
    sdfg.name = "contraction_epilogue_ordering"
    canonicalize(sdfg, validate=True, stages=["ingest", "normalize_statements"])
    state = next(st for st in sdfg.states() if any(isinstance(n, nodes.Tasklet) for n in st.nodes()))
    read = next(n for n in state.data_nodes() if n.data == "tmp")
    accumulator = next(n for n in state.data_nodes() if n.data == "C" and state.out_edges(n))
    state.add_edge(read, None, accumulator, None, dace.Memlet())
    canonicalize(
        sdfg,
        validate=True,
        stages=["lift_semantics", "cleanup", "derive_parallelism", "recompose", "finish", "hoist_guards"],
    )
    assert sum(type(n).__name__ == "Einsum" for st in sdfg.states() for n in st.nodes()) == 1
    rng = np.random.default_rng(0)
    a, b = rng.random((3, 4, 5)), rng.random((3, 5, 2))
    c0 = rng.random((4, 2))
    c = c0.copy()
    sdfg(A=a, B=b, C=c, NB=3, N=4, K=5, M=2)
    assert np.allclose(c, c0 + (a @ b).sum(axis=0))


def test_sum_of_products_has_two_specs() -> None:
    sdfg = simplified(part_overlap)
    found = analysis.scalar_specs(sdfg, outermost_loop(sdfg))
    assert isinstance(found, list) and len(found) == 2


@dace.program
def repeated_factor(A: dace.float64[N, M], B: dace.float64[M, N], C: dace.float64[N, N]):
    for i in range(N):
        for j in range(N):
            for k in range(M):
                with dace.tasklet:
                    a << A[i, k]
                    b << B[k, j]
                    o = a * a * b
                    o >> C(1, lambda x, y: x + y)[i, j]


# Reproducer (never remove): a connector repeated in a product became the Einsum's alpha, an undeclared symbol
# (canonicalize review argmax-contraction-1)
def test_a_repeated_factor_is_no_coefficient():
    sdfg = repeated_factor.to_sdfg()
    canonicalize(sdfg)
    sdfg.validate()
    rng = np.random.default_rng(0)
    A, B, C = rng.random((4, 3)), rng.random((3, 4)), np.zeros((4, 4))
    sdfg(A=A, B=B, C=C, N=4, M=3)
    assert np.allclose(C, (A * A) @ B)


if __name__ == "__main__":
    test_scalar_loop_matmul_is_a_contraction()
    test_scalar_loop_alpha_folds_into_alpha()
    test_scalar_map_form_is_a_contraction()
    test_scalar_mixed_nest_is_a_contraction()
    test_scalar_inner_map_sees_outer_indices_as_points()
    test_library_map_of_gemms_is_a_contraction()
    test_library_loop_of_dots_is_a_contraction()
    test_library_zero_init_folds_beta_and_kills_zeros()
    test_elementwise_is_no_contraction()
    test_transpose_uses_transpose_spec()
    test_triangular_bound_is_no_contraction()
    test_self_reference_is_no_contraction()
    test_strided_library_index_is_no_contraction()
    test_second_tasklet_in_body_is_no_contraction()
    test_map_entry_without_its_state_is_no_contraction()
    test_conjugated_operand_is_a_prepared_spec()
    test_sum_of_products_has_two_specs()
    test_an_epilogue_beside_the_accumulation_is_not_dropped()
    test_an_ordering_only_edge_in_the_epilogue_still_lifts()
    test_a_repeated_factor_is_no_coefficient()
