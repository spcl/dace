# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import json
import tempfile

import numpy as np
import pytest

import dace
from dace.frontend.python.common import DaceSyntaxError
from dace.sdfg.state import LoopRegion


def _assert_roundtrip_json_stable(sdfg):
    with tempfile.TemporaryDirectory() as tmpdir:
        path1 = f"{tmpdir}/test.sdfg"
        path2 = f"{tmpdir}/test2.sdfg"
        sdfg.save(path1, hash=False)
        dace.SDFG.from_file(path1).save(path2, hash=False)

        with open(path1) as fp1, open(path2) as fp2:
            assert json.load(fp1) == json.load(fp2)


@dace.program
def for_loop():
    A = dace.ndarray([10], dtype=dace.int32)
    A[:] = 0
    for i in range(0, 10, 2):
        A[i] = i
    return A


def test_for_loop():
    for_loop.use_explicit_cf = True

    sdfg = for_loop.to_sdfg()
    assert any(isinstance(x, LoopRegion) for x in sdfg.nodes())

    A = sdfg()
    A_ref = np.array([0, 0, 2, 0, 4, 0, 6, 0, 8, 0], dtype=np.int32)
    assert np.array_equal(A, A_ref)


@dace.program
def for_loop_with_break_continue():
    A = dace.ndarray([10], dtype=dace.int32)
    A[:] = 0
    for i in range(20):
        if i >= 10:
            break
        if i % 2 == 1:
            continue
        A[i] = i
    return A


def test_for_loop_with_break_continue():
    for_loop_with_break_continue.use_explicit_cf = True

    sdfg = for_loop_with_break_continue.to_sdfg()
    assert any(isinstance(x, LoopRegion) for x in sdfg.nodes())

    A = sdfg()
    A_ref = np.array([0, 0, 2, 0, 4, 0, 6, 0, 8, 0], dtype=np.int32)
    assert np.array_equal(A, A_ref)


@dace.program
def nested_for_loop():
    A = dace.ndarray([10, 10], dtype=dace.int32)
    A[:] = 0
    for i in range(20):
        if i >= 10:
            break
        if i % 2 == 1:
            continue
        for j in range(20):
            if j >= 10:
                break
            if j % 2 == 1:
                continue
            A[i, j] = j
    return A


def test_nested_for_loop():
    nested_for_loop.use_explicit_cf = True

    sdfg = nested_for_loop.to_sdfg()
    assert any(isinstance(x, LoopRegion) for x in sdfg.nodes())

    A = sdfg()
    A_ref = np.zeros([10, 10], dtype=np.int32)
    for i in range(0, 10, 2):
        A_ref[i] = [0, 0, 2, 0, 4, 0, 6, 0, 8, 0]
    assert np.array_equal(A, A_ref)


@dace.program
def while_loop():
    A = dace.ndarray([10], dtype=dace.int32)
    A[:] = 0
    i = 0
    while i < 10:
        A[i] = i
        i += 2
    return A


def test_while_loop():
    while_loop.use_explicit_cf = True

    sdfg = while_loop.to_sdfg()
    assert any(isinstance(x, LoopRegion) for x in sdfg.nodes())

    A = sdfg()
    A_ref = np.array([0, 0, 2, 0, 4, 0, 6, 0, 8, 0], dtype=np.int32)
    assert np.array_equal(A, A_ref)


def test_while_loop_roundtrip_is_stable():
    while_loop.use_explicit_cf = True
    _assert_roundtrip_json_stable(while_loop.to_sdfg())


@dace.program
def while_loop_with_break_continue():
    A = dace.ndarray([10], dtype=dace.int32)
    A[:] = 0
    i = -1
    while i < 20:
        i += 1
        if i >= 10:
            break
        if i % 2 == 1:
            continue
        A[i] = i
    return A


def test_while_loop_with_break_continue():
    while_loop_with_break_continue.use_explicit_cf = True

    sdfg = while_loop_with_break_continue.to_sdfg()
    assert any(isinstance(x, LoopRegion) for x in sdfg.nodes())

    A = sdfg()
    A_ref = np.array([0, 0, 2, 0, 4, 0, 6, 0, 8, 0], dtype=np.int32)
    assert np.array_equal(A, A_ref)


@dace.program
def nested_while_loop():
    A = dace.ndarray([10, 10], dtype=dace.int32)
    A[:] = 0
    i = -1
    while i < 20:
        i += 1
        if i >= 10:
            break
        if i % 2 == 1:
            continue
        j = -1
        while j < 20:
            j += 1
            if j >= 10:
                break
            if j % 2 == 1:
                continue
            A[i, j] = j
    return A


def test_nested_while_loop():
    nested_while_loop.use_explicit_cf = True

    sdfg = nested_while_loop.to_sdfg()
    assert any(isinstance(x, LoopRegion) for x in sdfg.nodes())

    A = sdfg()
    A_ref = np.zeros([10, 10], dtype=np.int32)
    for i in range(0, 10, 2):
        A_ref[i] = [0, 0, 2, 0, 4, 0, 6, 0, 8, 0]
    assert np.array_equal(A, A_ref)


@dace.program
def nested_for_while_loop():
    A = dace.ndarray([10, 10], dtype=dace.int32)
    A[:] = 0
    for i in range(20):
        if i >= 10:
            break
        if i % 2 == 1:
            continue
        j = -1
        while j < 20:
            j += 1
            if j >= 10:
                break
            if j % 2 == 1:
                continue
            A[i, j] = j
    return A


def test_nested_for_while_loop():
    nested_for_while_loop.use_explicit_cf = True

    sdfg = nested_for_while_loop.to_sdfg()
    assert any(isinstance(x, LoopRegion) for x in sdfg.nodes())

    A = sdfg()
    A_ref = np.zeros([10, 10], dtype=np.int32)
    for i in range(0, 10, 2):
        A_ref[i] = [0, 0, 2, 0, 4, 0, 6, 0, 8, 0]
    assert np.array_equal(A, A_ref)


@dace.program
def nested_while_for_loop():
    A = dace.ndarray([10, 10], dtype=dace.int32)
    A[:] = 0
    i = -1
    while i < 20:
        i += 1
        if i >= 10:
            break
        if i % 2 == 1:
            continue
        for j in range(20):
            if j >= 10:
                break
            if j % 2 == 1:
                continue
            A[i, j] = j
    return A


def test_nested_while_for_loop():
    nested_while_for_loop.use_explicit_cf = True

    sdfg = nested_while_for_loop.to_sdfg()
    assert any(isinstance(x, LoopRegion) for x in sdfg.nodes())

    A = sdfg()
    A_ref = np.zeros([10, 10], dtype=np.int32)
    for i in range(0, 10, 2):
        A_ref[i] = [0, 0, 2, 0, 4, 0, 6, 0, 8, 0]
    assert np.array_equal(A, A_ref)


@dace.program
def map_with_break_continue():
    A = dace.ndarray([10], dtype=dace.int32)
    A[:] = 0
    for i in dace.map[0:20]:
        if i >= 10:
            break
        if i % 2 == 1:
            continue
        A[i] = i
    return A


def test_map_with_break_continue():
    with pytest.raises(DaceSyntaxError):
        map_with_break_continue.use_explicit_cf = True
        map_with_break_continue()


@dace.program
def nested_map_for_loop():
    A = np.ndarray([10, 10], dtype=np.int64)
    for i in dace.map[0:10]:
        for j in range(10):
            A[i, j] = i * 10 + j
    return A


def test_nested_map_for_loop():
    ref = np.zeros([10, 10], dtype=np.int64)
    for i in range(10):
        for j in range(10):
            ref[i, j] = i * 10 + j
    nested_map_for_loop.use_explicit_cf = True
    val = nested_map_for_loop()
    assert np.array_equal(val, ref)


@dace.program
def nested_map_for_for_loop():
    A = np.ndarray([10, 10, 10], dtype=np.int64)
    for i in dace.map[0:10]:
        for j in range(10):
            for k in range(10):
                A[i, j, k] = i * 100 + j * 10 + k
    return A


def test_nested_map_for_for_loop():
    ref = np.zeros([10, 10, 10], dtype=np.int64)
    for i in range(10):
        for j in range(10):
            for k in range(10):
                ref[i, j, k] = i * 100 + j * 10 + k
    nested_map_for_for_loop.use_explicit_cf = True
    val = nested_map_for_for_loop()
    assert np.array_equal(val, ref)


@dace.program
def nested_for_map_for_loop():
    A = np.ndarray([10, 10, 10], dtype=np.int64)
    for i in range(10):
        for j in dace.map[0:10]:
            for k in range(10):
                A[i, j, k] = i * 100 + j * 10 + k
    return A


def test_nested_for_map_for_loop():
    ref = np.zeros([10, 10, 10], dtype=np.int64)
    for i in range(10):
        for j in range(10):
            for k in range(10):
                ref[i, j, k] = i * 100 + j * 10 + k
    nested_for_map_for_loop.use_explicit_cf = True
    val = nested_for_map_for_loop()
    assert np.array_equal(val, ref)


@dace.program
def nested_map_for_loop_with_tasklet():
    A = np.ndarray([10, 10], dtype=np.int64)
    for i in dace.map[0:10]:
        for j in range(10):

            @dace.tasklet
            def comp():
                out >> A[i, j]
                out = i * 10 + j

    return A


def test_nested_map_for_loop_with_tasklet():
    ref = np.zeros([10, 10], dtype=np.int64)
    for i in range(10):
        for j in range(10):
            ref[i, j] = i * 10 + j
    nested_map_for_loop_with_tasklet.use_explicit_cf = True
    val = nested_map_for_loop_with_tasklet()
    assert np.array_equal(val, ref)


@dace.program
def nested_map_for_for_loop_with_tasklet():
    A = np.ndarray([10, 10, 10], dtype=np.int64)
    for i in dace.map[0:10]:
        for j in range(10):
            for k in range(10):

                @dace.tasklet
                def comp():
                    out >> A[i, j, k]
                    out = i * 100 + j * 10 + k

    return A


def test_nested_map_for_for_loop_with_tasklet():
    ref = np.zeros([10, 10, 10], dtype=np.int64)
    for i in range(10):
        for j in range(10):
            for k in range(10):
                ref[i, j, k] = i * 100 + j * 10 + k
    nested_map_for_for_loop_with_tasklet.use_explicit_cf = True
    val = nested_map_for_for_loop_with_tasklet()
    assert np.array_equal(val, ref)


@dace.program
def nested_for_map_for_loop_with_tasklet():
    A = np.ndarray([10, 10, 10], dtype=np.int64)
    for i in range(10):
        for j in dace.map[0:10]:
            for k in range(10):

                @dace.tasklet
                def comp():
                    out >> A[i, j, k]
                    out = i * 100 + j * 10 + k

    return A


def test_nested_for_map_for_loop_with_tasklet():
    ref = np.zeros([10, 10, 10], dtype=np.int64)
    for i in range(10):
        for j in range(10):
            for k in range(10):
                ref[i, j, k] = i * 100 + j * 10 + k
    nested_for_map_for_loop_with_tasklet.use_explicit_cf = True
    val = nested_for_map_for_loop_with_tasklet()
    assert np.array_equal(val, ref)


@dace.program
def nested_map_for_loop_2(B: dace.int64[10, 10]):
    A = np.ndarray([10, 10], dtype=np.int64)
    for i in dace.map[0:10]:
        for j in range(10):
            A[i, j] = 2 * B[i, j] + i * 10 + j
    return A


def test_nested_map_for_loop_2():
    B = np.ones([10, 10], dtype=np.int64)
    ref = np.zeros([10, 10], dtype=np.int64)
    for i in range(10):
        for j in range(10):
            ref[i, j] = 2 + i * 10 + j
    nested_map_for_loop_2.use_explicit_cf = True
    val = nested_map_for_loop_2(B)
    assert np.array_equal(val, ref)


@dace.program
def nested_map_for_loop_with_tasklet_2(B: dace.int64[10, 10]):
    A = np.ndarray([10, 10], dtype=np.int64)
    for i in dace.map[0:10]:
        for j in range(10):

            @dace.tasklet
            def comp():
                inp << B[i, j]
                out >> A[i, j]
                out = 2 * inp + i * 10 + j

    return A


def test_nested_map_for_loop_with_tasklet_2():
    B = np.ones([10, 10], dtype=np.int64)
    ref = np.zeros([10, 10], dtype=np.int64)
    for i in range(10):
        for j in range(10):
            ref[i, j] = 2 + i * 10 + j
    nested_map_for_loop_with_tasklet_2.use_explicit_cf = True
    val = nested_map_for_loop_with_tasklet_2(B)
    assert np.array_equal(val, ref)


@dace.program
def nested_map_with_symbol():
    A = np.zeros([10, 10], dtype=np.int64)
    for i in dace.map[0:10]:
        for j in dace.map[i:10]:
            A[i, j] = i * 10 + j
    return A


def test_nested_map_with_symbol():
    ref = np.zeros([10, 10], dtype=np.int64)
    for i in range(10):
        for j in range(i, 10):
            ref[i, j] = i * 10 + j
    nested_map_with_symbol.use_explicit_cf = True
    val = nested_map_with_symbol()
    assert np.array_equal(val, ref)


def test_for_else():

    @dace.program
    def for_else(A: dace.float64[20]):
        for i in range(1, 20):
            if A[i] >= 10:
                A[0] = i
                break
            if i % 2 == 1:
                continue
            A[i] = i
        else:
            A[0] = -1.0

    A = np.random.rand(20)
    A_2 = np.copy(A)
    expected_1 = np.copy(A)
    expected_2 = np.copy(A)

    expected_2[6] = 20.0
    for_else.f(expected_1)
    for_else.f(expected_2)

    for_else.use_explicit_cf = True

    for_else(A)
    assert np.allclose(A, expected_1)

    A_2[6] = 20.0
    for_else(A_2)
    assert np.allclose(A_2, expected_2)


def test_while_else():

    @dace.program
    def while_else(A: dace.float64[2]):
        while A[0] < 5.0:
            if A[1] < 0.0:
                A[0] = -1.0
                break
            A[0] += 1.0
        else:
            A[1] = 1.0
            A[1] = 1.0

    while_else.use_explicit_cf = True

    A = np.array([0.0, 0.0])
    expected = np.array([5.0, 1.0])
    while_else(A)
    assert np.allclose(A, expected)

    A = np.array([0.0, -1.0])
    expected = np.array([-1.0, -1.0])
    while_else(A)
    assert np.allclose(A, expected)


@dace.program
def branch_in_for(cond: dace.int32):
    for i in range(10):
        if cond > 0:
            break
        else:
            continue


def test_branch_in_for():
    branch_in_for.use_explicit_cf = True
    sdfg = branch_in_for.to_sdfg(simplify=False)
    assert len(sdfg.source_nodes()) == 1


@dace.program
def branch_in_while(cond: dace.int32):
    i = 0
    while i < 10:
        if cond > 0:
            break
        else:
            i += 1
            continue


def test_branch_in_while():
    branch_in_while.use_explicit_cf = True
    sdfg = branch_in_while.to_sdfg(simplify=False)
    assert len(sdfg.source_nodes()) == 1


def test_for_with_return():

    @dace.program
    def for_with_return(A: dace.int32[10]):
        for i in range(10):
            if A[i] < 0:
                return 1
        return 0

    for_with_return.use_explicit_cf = True
    sdfg = for_with_return.to_sdfg()

    A = np.full((10,), 1).astype(np.int32)
    A2 = np.full((10,), 1).astype(np.int32)
    A2[5] = -1
    rval1 = sdfg(A)
    expected1 = for_with_return.f(A)
    rval2 = sdfg(A2)
    expected2 = for_with_return.f(A2)
    assert rval1 == expected1
    assert rval2 == expected2


def test_for_while_with_return():

    @dace.program
    def for_while_with_return(A: dace.int32[10, 10]):
        for i in range(10):
            j = 0
            while j < 10:
                if A[i, j] < 0:
                    return 1
                j += 1
        return 0

    for_while_with_return.use_explicit_cf = True
    sdfg = for_while_with_return.to_sdfg()

    A = np.full((10, 10), 1).astype(np.int32)
    A2 = np.full((10, 10), 1).astype(np.int32)
    A2[5, 5] = -1
    rval1 = sdfg(A)
    expected1 = for_while_with_return.f(A)
    rval2 = sdfg(A2)
    expected2 = for_while_with_return.f(A2)
    assert rval1 == expected1
    assert rval2 == expected2


def test_for_with_field():
    struct = dace.data.Structure({"data": dace.float64[20], "length": dace.int32}, name="MyStruct")

    @dace.program
    def for_with_field(S: struct):
        for i in range(S.length):
            S.data[i] = S.data[i] + 1.0

    A = np.random.rand(20)
    inp_struct = struct.make_argument(data=A, length=10)
    expected = np.copy(A)
    expected[:10] += 1.0
    for_with_field(inp_struct)
    assert np.allclose(A, expected)


def test_a_loop_counter_does_not_rebind_a_captured_extent_of_the_same_name():
    """A program built inside a library expansion captures its extent from the caller, where the symbol
    can be named like one of the program's own counters (Cholesky's ``k``); the extent must stay fixed."""
    n = dace.symbol("k")

    @dace.program
    def lower_row_sums(a: dace.float64[n, n], out: dace.float64[n]):
        for j in range(n):
            total = 0.0
            for k in range(j):
                total = total + a[j, k]
            out[j] = total

    a = np.arange(1, 26, dtype=np.float64).reshape(5, 5).copy()
    out = np.zeros(5)
    lower_row_sums(a, out, k=5)
    expected = np.array([a[j, :j].sum() for j in range(5)])
    assert np.array_equal(out, expected), (out, expected)


def test_an_inner_loop_bound_keeps_a_captured_extent_named_like_the_outer_counter():
    """The pure linalg expansions run ``for k in range(n)`` around ``for i in range(k + 1, n)``; when the
    caller's extent is itself named ``k``, the inner bound must still read the extent, not the counter."""
    n = dace.symbol("k")

    @dace.program
    def strict_lower_counts(out: dace.float64[n]):
        for k in range(n):
            for i in range(k + 1, n):
                out[i] = out[i] + 1

    out = np.zeros(5)
    strict_lower_counts(out, k=5)
    assert np.array_equal(out, np.arange(5, dtype=np.float64)), out


if __name__ == "__main__":
    pytest.main([__file__])
