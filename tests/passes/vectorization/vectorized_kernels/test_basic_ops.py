# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.

import numpy
import pytest

import dace
from tests.passes.vectorization.helpers.harness import (
    N,
    run_vectorization_test,
)

# Core elementwise/op kernels — also exercise the K-dim tile-op config.
pytestmark = pytest.mark.tile_nodes


@dace.program
def add_sq_cpu(A: dace.float64[N, N], B: dace.float64[N, N]):
    for i, j in dace.map[0:N, 0:N]:
        A[i, j] = A[i, j] + B[i, j]
    for i, j in dace.map[0:N, 0:N]:
        B[i, j] = 3 * B[i, j] ** 2.0 + 2.0


@dace.program
def unary_symbol(A: dace.float64[N, N]):
    for i, j in dace.map[0:N, 0:N]:
        A[i, j] = -999


@dace.program
def add_mixed_types(A: dace.int64[N, N], B: dace.float64[N, N]):
    for i, j in dace.map[0:N, 0:N]:
        A[i, j] = A[i, j] + B[i, j]
    for i, j in dace.map[0:N, 0:N]:
        B[i, j] = 3 * B[i, j] * 2 + 20


@dace.program
def add_int_scalars(A: dace.int64[N, N], B: dace.int64[N, N], c1: dace.int64, c2: dace.int64):
    for i, j in dace.map[0:N, 0:N]:
        c3 = c1 * c2
        A[i, j] = A[i, j] + B[i, j] + c3
    for i, j in dace.map[0:N, 0:N]:
        c4 = c1 + c2
        B[i, j] = 3 * B[i, j] * 2 + 20 + c4


@dace.program
def vsubs_two_cpu(A: dace.float64[N, N], B: dace.float64[N, N]):
    for i, j in dace.map[0:N, 0:N]:
        A[i, j] = B[i, j] - A[i, j]


@dace.program
def v_const_subs_two_cpu(A: dace.float64[N, N]):
    for i, j in dace.map[0:N, 0:N]:
        A[i, j] = 1.0 - A[i, j]


@dace.program
def memset(A: dace.float64[N, N]):
    for i in dace.map[0:N]:
        for j in dace.map[0:N]:
            A[i, j] = 0.0


@dace.program
def v_const_subs_4d(A: dace.float64[N, N, N, N]):
    for i, j, k, m in dace.map[0:N, 0:N, 0:N, 0:N]:
        A[i, j, k, m] = 1.0 - A[i, j, k, m]


@dace.program
def v_const_subs_4d_indirect_access(A: dace.float64[N, N, N, N], c: dace.int64):
    for i, j, k in dace.map[0:N, 0:N, 0:N]:
        A[c + 1, i, j, k] = 1.0 - A[c + 1, i, j, k]


@dace.program
def memset_4d(A: dace.float64[N, N, N, N]):
    for i in dace.map[0:N]:
        for j in dace.map[0:N]:
            for k in dace.map[0:N]:
                for m in dace.map[0:N]:
                    A[i, j, k, m] = 0.0


def test_memset_4d(remainder_strategy):
    N = 8
    A = numpy.random.random((N, N, N, N))
    c = 0.8

    run_vectorization_test(
        dace_func=memset_4d,
        arrays={
            "A": A,
        },
        params={
            "N": N,
        },
        vector_width=8,
        sdfg_name="memset_4d",
        canon_lift_copy=False,
        remainder_strategy=remainder_strategy,
    )


def test_v_const_subs_4d(remainder_strategy):
    N = 8
    A = numpy.random.random((N, N, N, N))

    run_vectorization_test(
        dace_func=v_const_subs_4d,
        arrays={
            "A": A,
        },
        params={
            "N": N,
        },
        vector_width=8,
        sdfg_name="v_const_subs_4d",
        remainder_strategy=remainder_strategy,
    )


def test_v_const_subs_4d_indirect_access(remainder_strategy):
    N = 8
    A = numpy.random.random((N, N, N, N))

    run_vectorization_test(
        dace_func=v_const_subs_4d_indirect_access,
        arrays={
            "A": A,
        },
        params={
            "N": N,
            "c": 0,
        },
        vector_width=8,
        sdfg_name="v_const_subs_4d_indirect_access",
        remainder_strategy=remainder_strategy,
    )


def foo(A):
    A = 0.0


@dace.program
def nested_memset(A: dace.float64[N, N]):
    for i in dace.map[0:N]:
        for j in dace.map[0:N]:
            foo(A[i, j])


@dace.program
def max_with_constant_reversed_order(A: dace.float64[N, N], c: dace.float64):
    for i in dace.map[0:N]:
        for j in dace.map[0:N]:
            A[i, j] = max(A[i, j], c)


def test_max_with_constant_reversed_order(remainder_strategy):
    N = 64
    A = numpy.random.random((N, N))
    c = 0.8

    run_vectorization_test(
        dace_func=max_with_constant_reversed_order,
        arrays={
            "A": A,
        },
        params={"N": N, "c": c},
        vector_width=8,
        sdfg_name="max_with_constant_reversed_order",
        remainder_strategy=remainder_strategy,
    )


def test_memset(remainder_strategy):
    N = 64
    A = numpy.random.random((N, N))

    run_vectorization_test(
        dace_func=memset,
        arrays={
            "A": A,
        },
        params={"N": N},
        vector_width=8,
        sdfg_name="memset",
        exact=0.0,
        canon_lift_copy=False,
        remainder_strategy=remainder_strategy,
    )


# Reproducer: a nested call writing through an output slice (foo(A[i, j])) returned the assignment visit instead of
# the (results, arguments) pair visit_Call unpacks (35d6335fb9, reverted by 3bf8b8b730).
def test_nested_memset_with_fuse_and_copyin_enabled(remainder_strategy):
    N = 64
    A = numpy.random.random((N, N))

    run_vectorization_test(
        dace_func=nested_memset,
        arrays={
            "A": A,
        },
        params={"N": N},
        vector_width=8,
        sdfg_name="nested_memset_with_fuse_and_copy_in_enabled",
        simplify=False,
        exact=0.0,
        canon_lift_copy=False,
        remainder_strategy=remainder_strategy,
    )


def test_vsubs_two_cpu(remainder_strategy):
    N = 64
    A = numpy.random.random((N, N))
    B = numpy.random.random((N, N))

    run_vectorization_test(
        dace_func=vsubs_two_cpu,
        arrays={"A": A, "B": B},
        params={"N": N},
        vector_width=8,
        sdfg_name="vsubs_two",
        remainder_strategy=remainder_strategy,
    )


def test_v_const_subs_two_cpu(remainder_strategy):
    N = 64
    A = numpy.random.random((N, N))

    run_vectorization_test(
        dace_func=v_const_subs_two_cpu,
        arrays={"A": A},
        params={"N": N},
        vector_width=8,
        sdfg_name="v_const_subs_two",
        remainder_strategy=remainder_strategy,
    )


def test_simple_cpu(remainder_strategy, vectorize_config):
    A = numpy.random.random((64, 64))
    B = numpy.random.random((64, 64))

    run_vectorization_test(
        dace_func=add_sq_cpu,
        arrays={"A": A, "B": B},
        params={"N": 64},
        vector_width=4,
        sdfg_name="simple_cpu",
        remainder_strategy=remainder_strategy,
        vectorize_config=vectorize_config,
    )


def test_unary_symbol(remainder_strategy):
    N = 64
    A = numpy.random.random((N, N))

    run_vectorization_test(
        dace_func=unary_symbol,
        arrays={
            "A": A,
        },
        params={
            "N": N,
        },
        vector_width=8,
        sdfg_name="unary_symbol",
        remainder_strategy=remainder_strategy,
    )


def test_vadd_with_different_types(remainder_strategy):
    """Mixed-dtype operands (int64 + float64) are HANDLED: ``ResolveMixedDtypeBinops``
    inserts cast tasklets after ``SplitTasklets`` so the tile pipeline still sees one
    dtype per lib node (design 6.2), following NumPy promotion. The result must be
    bit-exact with the unvectorized reference (which computes the same int/float mix)."""
    N = 64
    A = numpy.random.randint(-1000, 1000, (N, N)).astype(numpy.int64)
    B = numpy.random.random((N, N)).astype(numpy.float64) * 10.0

    run_vectorization_test(
        dace_func=add_mixed_types,
        arrays={"A": A, "B": B},
        params={"N": N},
        vector_width=8,
        sdfg_name="add_mixed_types",
        remainder_strategy=remainder_strategy,
    )


def test_vadd_with_scalars_int(remainder_strategy):
    N = 64
    A = numpy.random.randint(-1000, 1000, (N, N), dtype=numpy.int64)
    B = numpy.random.randint(-1000, 1000, (N, N), dtype=numpy.int64)
    c1 = numpy.int64(5)
    c2 = numpy.int64(7)

    run_vectorization_test(
        dace_func=add_int_scalars,
        arrays={"A": A, "B": B},
        params={"N": N, "c1": c1, "c2": c2},
        vector_width=8,
        sdfg_name="add_int_scalars",
        remainder_strategy=remainder_strategy,
    )
