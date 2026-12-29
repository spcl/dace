# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import numpy as np
import pytest

import dace
from dace.frontend.python.common import DaceSyntaxError


@dace.program
def single_target(a: dace.float32[1]):
    b = dace.ndarray((1,), dtype=dace.float32)
    if a[0] < 0:
        b[:] = 0
    elif a[0] < 1:
        b[:] = 1
    else:
        b = a
    return b


def test_single_target():
    a = np.zeros((1,), dtype=np.float32)
    a[0] = np.pi
    b = single_target(a=a)
    assert b[0] == np.float32(np.pi)


@dace.program
def single_target_parentheses(a: dace.float32[1]):
    (b) = a
    return b


def test_single_target_parentheses():
    a = np.zeros((1,), dtype=np.float32)
    a[0] = np.pi
    b = single_target_parentheses(a=a)
    assert b[0] == np.float32(np.pi)


@dace.program
def multiple_targets(a: dace.float32[1]):
    b, c = a, 2 * a
    return b, c


def test_multiple_targets():
    a = np.zeros((1,), dtype=np.float32)
    a[0] = np.pi
    b, c = multiple_targets(a=a)
    assert b[0] == np.float32(np.pi)
    assert c[0] == np.float32(2) * np.float32(np.pi)


@dace.program
def multiple_targets_parentheses(a: dace.float32[1]):
    (b, c) = (a, 2 * a)
    return b, c


def test_multiple_targets_parentheses():
    a = np.zeros((1,), dtype=np.float32)
    a[0] = np.pi
    b, c = multiple_targets_parentheses(a=a)
    assert b[0] == np.float32(np.pi)
    assert c[0] == np.float32(2) * np.float32(np.pi)


@dace.program
def multiple_targets_unpacking(a: dace.float32[2]):
    b, c = a
    return b, c


def test_multiple_targets_unpacking():
    a = np.zeros((2,), dtype=np.float32)
    a[0] = np.pi
    a[1] = 2 * np.pi
    b, c = multiple_targets_unpacking(a=a)
    assert b[0] == a[0]
    assert c[0] == a[1]


@dace.program
def multiple_targets_unpacking_multidim(a: dace.float64[2, 3, 4]):
    b, c = a
    return b, c


def test_multiple_targets_unpacking_multidim():
    a = np.random.rand(2, 3, 4)
    b, c = multiple_targets_unpacking_multidim(a)
    bref, cref = a
    assert np.allclose(b, bref)
    assert np.allclose(c, cref)


@dace.program
def multiple_targets_unpacking_func(a: dace.float64[2, 3, 4]):
    b, c = np.square(a)
    return b, c


def test_multiple_targets_unpacking_func():
    a = np.random.rand(2, 3, 4)
    b, c = multiple_targets_unpacking_func(a)
    bref, cref = np.square(a)
    assert np.allclose(b, bref)
    assert np.allclose(c, cref)


def test_multiple_targets_unpacking_invalid():

    @dace.program
    def tester(a: dace.float64[2, 3, 4]):
        b, c, d = np.square(a)
        return b, c, d

    if dace.Config.get_bool("frontend", "use_nextgen"):  # The same exception as in Python, when the program runs
        with pytest.raises(ValueError, match="not enough values to unpack"):
            tester(np.ones((2, 3, 4)))
    else:
        with pytest.raises(DaceSyntaxError):
            tester.to_sdfg()


@dace.program
def nested_multiple_targets(a: dace.float32[1]):
    b, (c, d), e = a, (2 * a, 3 * a), 4 * a
    return b, c, d, e


def test_nested_multiple_targets():
    a = np.zeros((1,), dtype=np.float32)
    a[0] = np.pi
    b, c, d, e = nested_multiple_targets(a=a)
    assert b[0] == np.float32(np.pi)
    assert c[0] == np.float32(2) * np.float32(np.pi)
    assert d[0] == np.float32(3) * np.float32(np.pi)
    assert e[0] == np.float32(4) * np.float32(np.pi)


@dace.program
def starred_target(a: dace.float32[1]):
    b, *c, d, e = a, 2 * a, 3 * a, 4 * a, 5 * a, 6 * a
    return b, c, d, e


@pytest.mark.skip("Returning the starred group needs structured (nested) return values")
def test_starred_target():
    a = np.zeros((1,), dtype=np.float32)
    a[0] = np.pi
    b, c, d, e = starred_target(a=a)
    assert b[0] == np.float32(np.pi)
    assert c[0] == np.float32(2) * np.float32(np.pi)
    assert c[1] == np.float32(3) * np.float32(np.pi)
    assert c[2] == np.float32(4) * np.float32(np.pi)
    assert d[0] == np.float32(5) * np.float32(np.pi)
    assert e[0] == np.float32(6) * np.float32(np.pi)


@pytest.mark.skipif(not dace.Config.get_bool("frontend", "use_nextgen"), reason="Not supported by the classic frontend")
def test_starred_target_unpacking():
    """A starred target used inside the program, rather than returned."""

    @dace.program
    def starred_use(a: dace.float32[1], out: dace.float32[1]):
        b, *c, d, e = a, 2 * a, 3 * a, 4 * a, 5 * a, 6 * a
        out[:] = b + c[0] + c[1] + c[2] + d + e

    @dace.program
    def starred_first(a: dace.float32[1], out: dace.float32[1]):
        *c, d = 2 * a, 3 * a, 4 * a
        out[:] = c[0] + c[1] + d

    a = np.full((1,), 2, dtype=np.float32)
    out = np.zeros((1,), dtype=np.float32)

    starred_use(a=a, out=out)
    assert out[0] == np.float32(2) * np.float32(1 + 2 + 3 + 4 + 5 + 6)

    starred_first(a=a, out=out)
    assert out[0] == np.float32(2) * np.float32(2 + 3 + 4)


mystruct = dace.struct("mystruct", a=dace.int32, b=dace.float32)


@dace.program
def attribute_reference(a: mystruct[1]):
    a.a[0] = 5
    a.b[0] = 6


@pytest.mark.skipif(not dace.Config.get_bool("frontend", "use_nextgen"), reason="Not supported by the classic frontend")
def test_attribute_reference():
    a = np.ndarray((1,), dtype=np.dtype(mystruct.as_ctypes()))
    attribute_reference(a=a)
    assert a[0]["a"] == np.int32(5)
    assert a[0]["b"] == np.float32(6)


@dace.program
def ann_assign_supported_type():
    a: dace.uint16 = 5
    return a


def test_ann_assign_supported_type():
    a = ann_assign_supported_type()
    assert a.dtype == np.uint16


def test_assignment_to_nonexistent_variable():

    @dace.program
    def badprog(B: dace.float64):
        A[...] = B

    with pytest.raises(DaceSyntaxError):
        badprog.to_sdfg()


def test_assign_return_symbols():

    @dace.program
    def assign_symbols():
        a = 6
        for i in range(10):
            a = 5
        a -= 1
        return i, a

    result = assign_symbols()
    a = result[1][0]
    assert a == 4


def test_assign_to_compiletime_scalar():

    class MyScalar:
        def __init__(self) -> None:
            self.scalar = 5

        @dace.method
        def method(self):
            self.scalar = 1

    obj = MyScalar()
    if dace.Config.get_bool("frontend", "use_nextgen"):  # The attribute can change without the hint dace.compiletime
        obj.method()
        assert obj.scalar == 1
        return
    with pytest.raises(DaceSyntaxError):
        obj.method()


def test_augassign_to_compiletime_scalar():

    class MyScalar:
        def __init__(self) -> None:
            self.scalar = 5

        @dace.method
        def method(self):
            self.scalar += 1

    obj = MyScalar()
    if dace.Config.get_bool("frontend", "use_nextgen"):  # The attribute can change without the hint dace.compiletime
        obj.method()
        assert obj.scalar == 6
        return
    with pytest.raises(DaceSyntaxError):
        obj.method()


def test_slice_assignment_converts_the_element_type():
    """``out[0] = x`` with a float32 ``x`` and a float64 ``out`` stores the converted values, as numpy does, also
    without simplification (a plain copy cannot convert)."""

    @dace.program
    def upcast(x: dace.float32[10], out: dace.float64[2, 10]):
        out[0] = x

    x = np.random.rand(10).astype(np.float32)
    out = np.zeros((2, 10))
    with dace.config.set_temporary("optimizer", "automatic_simplification", value=False):
        upcast(x=x, out=out)
    assert np.array_equal(out[0], x.astype(np.float64))
    assert not out[1].any()


if __name__ == "__main__":
    test_single_target()
    test_single_target_parentheses()
    test_multiple_targets()
    test_multiple_targets_parentheses()
    test_multiple_targets_unpacking()
    test_multiple_targets_unpacking_multidim()
    test_multiple_targets_unpacking_func()
    test_multiple_targets_unpacking_invalid()
    test_nested_multiple_targets()

    # test_starred_target()
    test_starred_target_unpacking()
    test_attribute_reference()

    test_ann_assign_supported_type()
    test_assignment_to_nonexistent_variable()

    test_assign_return_symbols()

    test_assign_to_compiletime_scalar()
    test_augassign_to_compiletime_scalar()
    test_slice_assignment_converts_the_element_type()
