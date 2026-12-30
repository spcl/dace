# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests of which names refer to the same memory: rebinding, results of inlined functions, views in both directions,
references, overlapping reads and writes, and the identity of arrays. Every program must have the same results as in
CPython, and as many callbacks as given.
"""

import ast
import warnings

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.frontend.python.nextgen.semantics.aliases import UNKNOWN, AliasRegistry
from dace.frontend.python.nextgen.semantics.liveness import annotate_liveness, live_after, live_in_next_iteration
from dace.memlet import Memlet

PROGRAMS = []


def program(*arguments, callbacks=0):
    """Registers a program, with functions that create its arguments and its expected number of callbacks."""

    def register(function):
        PROGRAMS.append(pytest.param(function, arguments, callbacks, id=function.__name__))
        return function

    return register


def a10():
    return np.arange(10.0)


@program(a10)
def view_rebind(A):
    y = A[0:5]
    y = y * 2.0
    return y


@program(a10)
def view_aug(A):
    y = A[0:5]
    y *= 2.0
    return y


@program(a10, lambda: 1)
def ref_aug(A, c):
    B = A + 10.0
    if c > 0:
        x = A
    else:
        x = B
    x += 1.0
    return x


@program(a10, lambda: 1)
def ref_rebind_base(A, c):
    A0 = A * 1.0
    B = A + 10.0
    if c > 0:
        x = A0
    else:
        x = B
    A0 = A0 + 5.0
    return x + A0


@program(a10, callbacks=1)
def loop_capture_back(A):
    x = A + 1.0
    y = np.zeros(10)
    s = 0.0
    for i in range(3):
        x = x + 1.0
        s += y[0]
        y = x
    return s


@program(a10, callbacks=1)
def loop_view_after(A):
    x = A + 1.0
    for i in range(3):
        b = x[2:5]
        x = x + 1.0
    return b[0] + x[0]


@program(a10)
def loop_reuse(A):
    x = A + 1.0
    s = 0.0
    for i in range(3):
        x = x * 2.0
        b = x[2:5]
        s += b[0]
    return s


@program(a10)
def swap(A):
    u = A * 1.0
    v = A * 0.0
    for i in range(5):
        v[1:-1] = 0.5 * (u[:-2] + u[2:])
        u, v = v, u
    return u


@program(a10)
def swap_mid_alias(A):
    u = A * 1.0
    v = A * 0.0
    for i in range(3):
        t = u
        u = v
        u[1:] = v[:-1] + 1.0
        v = t
    return u + v


@program(a10)
def view_loopcarried_last(A):
    b = A[0:3]
    x = A + 1.0
    s = 0.0
    for i in range(3):
        s += b[0]
        x = x + 1.0
        b = x[2:5]
    return s


@program(a10)
def scalar_overwrite(A):
    x = A + 1.0
    x = 0
    return x


def pick(X, Y, c):
    if c > 0:
        return X
    return Y


@program(a10, a10, lambda: 1)
def multi_ret(A, B, c):
    r = pick(A, B, c)
    r[0] = 77.0
    return A[0] + B[0]


def find(X, n):
    for i in range(n):
        if X[i] > 3:
            return X
    return X


@program(a10)
def loop_ret(A):
    r = find(A, 10)
    r[0] = 77.0
    return A[0]


def two(X):
    return X, X[1:3], X + 1


@program(a10)
def tuple_ret(A):
    a, b, c = two(A)
    a[0] = 5.0
    b[0] = 6.0
    c[0] = 7.0
    return A[0] + c[0]


def tr(X):
    return X.T


@program(lambda: np.arange(12.0).reshape(3, 4).copy())
def transposed_ret(A):
    b = tr(A)
    b[0, 1] = 50.0
    return A[1, 0]


def fresh(X):
    L = X * 2.0
    L = L + 1.0
    return L


@program(a10)
def fresh_ret_loop(A):
    s = 0.0
    prev = A
    for i in range(3):
        cur = fresh(A)
        cur[0] = i
        s += prev[0]
        prev = cur
    return s


@program(a10)
def callee_param_rebind(A):
    v = A[0:5]
    r = fresh_in(v)
    return r


def fresh_in(X):
    X = X + 1.0
    X = X * 2.0
    return X


@program(a10)
def subs_target(A):
    A[1:6] = shifted(A)
    return A[3]


def shifted(X):
    return X[0:5]


@program(lambda: np.arange(10, dtype=np.float32), a10)
def view_aug_f32(A, B):
    y = A[0:5]
    y += B[0:5] * 2.0
    return y


@program(a10, callbacks=1)
def view_loop_var(A):
    for i in range(4):
        b = A[i : i + 3]
    b[0] = 100.0
    return b


@program(a10)
def view_of_swapped(A):
    u = A * 1.0
    v = A * 0.0
    s = 0.0
    for i in range(3):
        w = u[1:4]
        u, v = v, u
        s += w[0]
        u[1] = 5.0 + i
    return s


@program(a10, lambda: 1)
def branch_views(A, c):
    if c > 0:
        x = A[0:3]
    else:
        x = A[3:6]
    x[0] = 55.0
    return x + 0.0


@program(a10)
def overlap_view_ref(A):
    cur = A * 2.0
    for t in range(2):
        A[1:] = cur[:-1] * 2.0
        cur = A


@program(a10)
def identity_ret(A):
    B = ident(A)
    r = 0
    if B is A:
        r += 1
    C = A
    if C is not B:
        r += 4
    D = A + 1
    if D is A:
        r += 8
    if D is not A:
        r += 16
    return r


def ident(X):
    return X


@program(a10, a10, callbacks=1)
def identity_args(A, B):
    if A is B:
        return 1
    return 2


@program(a10)
def rev_write(A):
    B = A[::-1]
    B[0] = 5.0
    return A[9]


@program(a10)
def rev_loop(A):
    B = A[::-1]
    s = 0.0
    for i in range(3):
        s += B[0]
        A[9] = 100.0
    return s


@program(a10)
def rev_alias(A):
    B = A[::-1]
    V = A[5:10]
    V[4] = 100.0
    return B[0]


@program(a10)
def rev_branch(A):
    B = A[::-1]
    r = 0.0
    if A[1] > 0:
        A[0] = 1.0
    else:
        r = B[0]
    return r + B[9]


@program(a10)
def rev_uses(A):
    B = A[::-1]
    C = B[2:8]
    D = B[::2]
    E = B[::-1]
    A[4] = -1.0
    C[0] = 50.0
    D[0] = 60.0
    E[1] = 70.0
    return np.sum(B) + B[3] + (B + 1.0)[5], C + 0.0, D * 1.0, E * 1.0


@program(a10)
def rev_return(A):
    B = A[::-1]
    return B


@program(lambda: np.arange(12.0).reshape(3, 4).copy())
def rev_2d(A):
    B = A[::-1, 1:3]
    B[0, :] = 5.0
    B[1] = 7.0
    B[2, 0] += 3.0
    return B[0, 1] + B[2, 1]


@program(a10)
def rev_call(A):
    B = A[::-1]
    setfirst(B)
    return A[9]


def setfirst(X):
    X[0] = 33.0


@program(a10)
def rev_aug(A):
    B = A[::-1]
    B += np.arange(10.0)
    B[1:] = B[:-1]
    return B[4]


@program(a10)
def rev_rebind(A):
    x = A + 1.0
    B = x[::-1]
    x = A * 2.0
    return B[0] + x[0]


@program(a10)
def asarr(A):
    B = np.asarray(A)
    B[0] = 3.0
    C = np.asarray(A, dtype=np.float32)
    C[1] = 9.0
    return A[0] + A[1]


@program(a10, callbacks=1)
def loop_param_rebind(A):
    x = A
    for i in range(3):
        x[0] = 5.0
        x = x + 1.0
    return x


@program(a10)
def simple_loops(A):
    x = A
    for i in range(3):
        x = x * 2.0
    return x


@program(a10)
def old_new(A):
    x = A * 1.0
    err = 0.0
    for t in range(4):
        old = x
        x = 0.5 * x + 1.0
        err = np.max(np.abs(x - old))
    return x, err


@program(a10)
def old_copy_view(A):
    x = A * 1.0
    for t in range(4):
        l = x[:-1]
        r = x[1:]
        x = np.concatenate((l + r, x[9:10]))
    return x


@program(a10)
def id_same_arg(A):
    return same2(A, A) + 10 * same2(A, A + 1.0)


def same2(X, Y):
    if X is Y:
        return 1
    return 2


@program(a10, a10, lambda: 1, callbacks=4)
def id_ref(A, B, c):
    if c > 0:
        x = A
    else:
        x = B
    r = 0
    if x is A:
        r += 1
    if x is B:
        r += 2
    same = x is A
    if same:
        r += 4
    if x is not B:
        r += 8
    return r


@program(a10, a10, callbacks=1)
def id_while(A, B):
    u, v = A, B
    n = 0
    while u is not B:
        u, v = v, u
        n += 1
    return n


@program(a10, callbacks=1)
def rev_cb(A):
    B = A[::-1]
    pokes(B)
    B[2] = 40.0
    return A[9] + A[7]


def pokes(X):
    exec("X[0] = 11.0", {}, {"X": X})


@program(lambda: np.arange(12.0).reshape(3, 4).copy(), lambda: np.array([2, 0]), callbacks=2)
def rev_misc(A, idx):
    B = A[::-1, ::-2]
    C = B[:, None, 1]
    C[0, 0] = 50.0
    D = B.T
    D[0, 0] = 60.0
    E = B[idx]
    s = 0.0
    for row in B:
        s += row[0]
    B[idx[0], 0] = -5.0
    return s + E[0, 1] + np.reshape(B, (6,))[3]


@program(a10, lambda: 3)
def rev_symbolic(A, n):
    B = A[n:0:-1]
    B[0] = 90.0
    C = B[1:n]
    C[0] = 80.0
    return A[3] + A[2]


def _part(X):
    return X[1:4]


@program(a10)
def reversed_result(A):
    b = _part(A[::-1])
    b[0] = 60.0
    return b + 0.0


@program(a10)
def loop_reference_with_other_strides(A):
    x = A + 1.0
    w = A[3:6]
    for i in range(3):
        w = A[0:3]
    w = x[:6:2]
    v = A[3:6]
    for i in range(3):
        v = A[0:3]
    v = x[2::-1]
    return w + 0.0, v + 0.0


@program(a10, callbacks=1)
def identity_of_known_branch(A):
    x = A + 1.0
    y = A * 2.0
    S = 0.0
    z = pick(x, y, S)
    if z is y:
        S = S + 1.0
    return S


@program(a10, callbacks=2)
def object_refers_to_array(A):
    x = A + 1.0
    z = x
    if A[1] > A[2]:
        z = A
    else:
        z = z[::-1]
    x[1] = x[2] + 7.0
    z[0] = 5.0
    return z + x


@program(a10)
def constant_for_defined_array(A):
    b = dace.ndarray([10], dtype=dace.float64)
    b[:] = 1.0
    c = b
    b = 0
    return b + 2, c + A


@program(a10)
def constant_for_array_with_one_element(A):
    x = np.zeros(1)
    y = x
    x = 3.0
    return x + A[1], y


@program(a10)
def constant_for_declared_array(A):
    b: dace.float64[10] = A + 1.0
    v = b[2:4]
    b = 5
    return b, v + 0.0


def _equal(expected, actual):
    if isinstance(expected, tuple):
        return len(expected) == len(actual) and all(map(_equal, expected, actual))
    if expected is None:
        return actual is None
    return np.array_equal(np.squeeze(expected), np.squeeze(actual))


@pytest.mark.parametrize("function, arguments, callbacks", PROGRAMS)
def test_program(function, arguments, callbacks):
    expected_arguments, given = [[create() for create in arguments] for _ in range(2)]
    expected = function(*expected_arguments)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compiled = dace.program(function)
        assert _equal(expected, compiled(*given))
        assert all(map(_equal, expected_arguments, given))
        # Checks of slices raise exceptions, which SDFGs represent like callbacks
        with dace.config.set_temporary("frontend", "runtime_slice_checks", value=False):
            sdfg = compiled.to_sdfg(*[create() for create in arguments], simplify=False)
    assert sum(isinstance(each, dtypes.callback) for each in sdfg.symbols.values()) == callbacks


def test_rebinding_in_loop_reuses_memory():
    @dace.program
    def iterate(A: dace.float64[20]):
        x = A + 1.0
        for _ in range(10):
            part = x[1:3]
            x = x * 2.0 + part[0]
        return x

    tree = iterate.to_schedule_tree()
    assert not [name for name in tree.containers if name.startswith("x_")]


def test_inlined_result_is_not_copied():
    @dace.program
    def compute(A: dace.float64[20]):
        return A * 2.0

    @dace.program
    def caller(A: dace.float64[20], B: dace.float64[20]):
        B[:] = compute(A) + compute(B)

    text = caller.to_schedule_tree().as_string()
    assert text.count("map ") == 3 and "copy" not in text


def _memlet(name):
    return Memlet(f"{name}[0:5]")


def test_registry_roots():
    aliases = AliasRegistry()
    aliases.record_view("v", _memlet("a"))
    aliases.record_view("w", _memlet("v"))
    aliases.record_reference("r", "a")
    aliases.record_reference("r", "b")
    assert aliases.roots("w") == {"a"} and aliases.roots("r") == {"a", "b"} and aliases.roots("c") == {"c"}
    assert aliases.may_alias("w", "r") and aliases.may_alias("r", "b") and aliases.may_alias("a", "a")
    assert not aliases.may_alias("w", "b") and not aliases.may_alias("a", "c")
    assert aliases.objects("r") == {"a", "b"} and aliases.objects("w") == {"w"}
    aliases.record_escape("w")
    assert aliases.escaped == {"a"}


def test_registry_unknown_reference():
    aliases = AliasRegistry()
    aliases.record_reference("r", UNKNOWN)
    aliases.record_view("v", _memlet("r"))
    assert aliases.may_alias("v", "a")


def test_registry_distinct_references():
    aliases = AliasRegistry()
    for reference in ("r", "s"):
        aliases.record_reference(reference, "a", "b")
    assert aliases.may_alias("r", "s")
    aliases.record_distinct(["r", "s"])
    aliases.record_view("v", _memlet("r"))
    assert not aliases.may_alias("v", "s") and aliases.may_alias("r", "a")
    aliases.record_reference("r", "b")
    assert aliases.may_alias("r", "s")


def test_liveness():
    body = ast.parse(
        """
x = a
while x:
    b = c
    if b:
        continue
    d = b
    c = d
y = d
"""
    ).body
    names = annotate_liveness(body)
    assert names == {"a", "b", "c", "d", "x", "y"}
    loop = body[1]
    assert live_after(body[0]) == {"x", "c", "d"}
    assert live_in_next_iteration(loop) == {"x", "c", "d"}  # The iteration can end before it assigns ``d``
    assert live_after(loop.body[0]) == {"b", "x", "c", "d"}
    assert live_after(loop.body[2]) == {"x", "d"}
    assert live_after(loop) == {"d"} and live_after(body[2]) == set()


if __name__ == "__main__":
    pytest.main([__file__])
