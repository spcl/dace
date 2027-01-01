"""Edge cases of Python and NumPy semantics: aliasing, containers, evaluation order, callbacks and array operations.
The docstring of each probe states the expected behavior."""

import typing

import numpy as np
from harness import probe

import dace

V = lambda: (np.arange(10, dtype=np.float64),)
VI = lambda: (np.arange(10, dtype=np.int64),)
N, M = dace.symbol("N"), dace.symbol("M")
STATE = {"n": 0, "kept": [], "cfg": {"n": 3}}


def _reset():
    STATE["n"] = 0
    STATE["kept"] = []
    MODEL.scale = 2.0
    PENDING.clear()


def tick():
    STATE["n"] += 1
    return float(STATE["n"])


def nxt():
    STATE["n"] += 1
    return STATE["n"]


def bump(arr):
    d = {"v": 10.0}
    arr[0] += d["v"]
    return 1.0


def keep(arr):
    STATE["kept"].append(arr)


def kept_total():
    return float(STATE["kept"][0].sum())


def check(x):
    if x >= 3:
        raise ValueError("boom at %d" % x)
    return x + 1


def ident(X):
    return X


def head(X):
    return X[:5]


def get_float():
    return {"v": 2.5}["v"]


def get_float_array():
    return np.array([0.5, 1.5, 2.5])


def get_n():
    return STATE["cfg"].get("n")


# --------------------------------------------------------------------------- aliasing and rebinding


@probe("edge.aliasing", V)
def rebinding_alias_to_scalar_zero_fills_argument(A):
    """`b = A; b = 0` rebinds `b` and does not write 0 into the caller's array."""
    b = A
    b = 0
    return b + A.sum()


@probe("edge.aliasing", V)
def rebinding_argument_to_scalar(A):
    """`A = 0` only rebinds the local name."""
    A = 0
    return A


@probe("edge.aliasing", V)
def view_survives_rebinding_of_base(A):
    """A view keeps its values after the name of its base array is assigned again."""
    b = A[2:5]
    A = A + 1
    return b.sum(), A[2]


@probe("edge.aliasing", V)
def inlined_call_returns_alias(A):
    """A helper that returns its argument, or a view of it, returns the same memory."""
    B = ident(A)
    B[0] = 42.0
    C = head(A)
    C[1] = 43.0
    return A[0], A[1]


@probe("edge.aliasing", V)
def overlap_through_name_alias(A):
    """The right-hand side of `A[1:] = cur[:-1]` is read before the assignment, also if `cur` is another name of `A`."""
    cur = A
    A[1:] = cur[:-1]
    return A.copy()


@probe("edge.aliasing", V)
def reversed_view_written_in_loop(A):
    """`B = A[::-1]` is a view: writes to either array are visible through the other."""
    B = A[::-1]
    s = 0.0
    for i in range(3):
        A[i] = 100.0 + i
        s += B[9 - i]  # B is a view: sees the new A[i]
    B[0] = -1.0  # writes A[9]
    return s, A[9]


@probe("edge.aliasing", V)
def asarray_is_not_a_copy(A):
    """numpy.asarray returns its argument if it is an array, unlike numpy.array, which copies it."""
    B = np.asarray(A)
    B[0] = 77.0
    return A[0]


@probe("edge.aliasing", VI)
def index_array_aliases_target(A):
    """An assignment whose index array is the target or a view of it reads the indices before it overwrites them."""
    A[A[::-1]] = 7
    B = np.arange(5)
    B[B] = B[::-1]
    return A.copy(), B


@probe("edge.aliasing", V)
def array_identity_test(A):
    """`A is B` compares the identity of arrays, not their elements."""
    B = A
    C = A.copy()
    r = 0
    if B is A:
        r += 1
    if C is A:
        r += 10
    return r


@probe("edge.aliasing", lambda: (np.zeros(5), np.array([0, 0, 0, 2]), np.array([1.0, 2.0, 3.0, 4.0])))
def scatter_duplicates_last_wins(A, idx, vals):
    """`A[idx] = B` with repeated indices keeps the last value."""
    for rep in range(50):
        A[idx] = vals
        if A[0] != 3.0:
            return rep, A[0]
    return -1, A[0]


# ------------------------------------------------------------------------- compile-time containers


@probe("edge.static", V)
def tuple_captures_values_not_names(A):
    """A tuple keeps the values that its elements had when it was created."""
    x = A[1]
    t = (x, A[2])
    x = x + 100.0
    A[2] = 50.0
    return t[0] + t[1]


@probe("edge.static", V)
def list_literal_in_loop(A):
    """`pair = [x, x]` keeps the value of `x` although a loop assigns `x` later."""
    x = 1.0
    pair = [x, x]
    for i in range(3):
        x = x * 2.0
    return pair[0] + x


@probe("edge.static", V)
def list_append_then_use(A):
    """Later uses of a list see the element that was appended to it."""
    xs = [1, 2, 3]
    xs.append(4)
    for i in range(len(xs)):
        A[i] = xs[i]
    return len(xs)


@probe("edge.static", V)
def list_alias_append(A):
    """Two names of one list refer to the same object."""
    xs = []
    ys = xs
    ys.append(A[1])
    ys.append(A[2])
    return len(xs)


@probe("edge.static", V)
def list_accumulator(A):
    """A list keeps the elements that a loop appends."""
    acc = [0.0]
    for i in range(4):
        acc.append(acc[-1] + A[i])
    return acc[-1]


@probe("edge.static", V)
def list_item_assignment(A):
    """A loop assigns the items of a list."""
    out = [None] * 3
    for i in range(3):
        out[i] = A[i] * 2
    return out[2]


@probe("edge.static", lambda: ({1: 10, 0: 20}, np.array([5.0, 6.0, 7.0])))
def unpacking_iterates(d, A3):
    """`a, b = value` iterates over the value: dicts unpack their keys, and the length must match."""
    a, b = d
    try:
        p, q = A3  # ValueError: too many values to unpack
        r = -1
    except ValueError:
        r = 1
    return a, b, r


# ------------------------------------------------------------------------- evaluation order / folding


@probe("edge.order", V, reset=_reset, state=lambda: STATE["n"])
def lambda_argument_evaluated_once(A):
    """The argument of a lambda is evaluated once, also if the lambda uses it twice."""
    sq = lambda v: v * v
    return sq(tick())


@probe("edge.order", V, reset=_reset)
def read_before_call_order(A):
    """An element that is read before a call in the same expression has the value from before the call."""
    A[0] = 1.0
    return A[0] + bump(A)


@probe("edge.order", V, reset=_reset, state=lambda: STATE["n"])
def augassign_index_evaluated_once(A):
    """`A[nxt()] += 1` evaluates the index expression once."""
    A[nxt()] += 1.0
    return A[1], A[2]


@probe("edge.order", VI)
def chained_assignment_value(A):
    """`A[0] = x = 2.7` on an int array must leave x == 2.7."""
    A[0] = x = 2.7
    return x, A[0]


@probe("edge.order", V)
def for_else_break_in_handler(A):
    """A break inside an except handler suppresses the else clause of the loop."""
    r = 0
    for i in range(5):
        try:
            if i == 2:
                raise KeyError(i)
        except KeyError:
            r = 100 + i
            break
    else:
        r = -1
    return r


@probe("edge.order", V)
def scalar_assigned_inside_try(A):
    """A scalar that a `try` statement assigns has its new value after the statement."""
    k = 0
    try:
        k = k + 3
    except ValueError:
        k = 9
    return A[k]


@probe("edge.order", lambda: (np.arange(4.0), np.arange(4.0), 0))
def none_test_joined_over_branches(A, B, c):
    """After an `if` whose branches assign different `None` tests, the name has the result of the branch that ran."""
    if c > 0:
        present = A is not None
    else:
        present = B is not None
    r = 0
    if present:
        r = 1
    return r


@probe("edge.order", lambda: (np.array([2, 5]), 0))
def promoted_scalar_after_branches(idx, c):
    """After an `if` whose branches assign `n` and use it as a size, `n` has the value of the branch that ran."""
    if c > 0:
        n = idx[0]
        T1 = np.ones((n,))
    else:
        n = idx[1]
        T2 = np.ones((n,))
    return n + 0


@probe("edge.order", lambda: (3,))
def annotation_is_not_a_cast(a):
    """The type hint of a local variable does not convert the values that are assigned to it later."""
    x: int = 0
    x = a * 0.5
    return x


@probe("edge.order", lambda: (True,))
def conditional_import_alias(c):
    """Two imports under one alias in different branches: `fn` is the function that the branch that ran has imported."""
    if c:
        from math import cos as fn
    else:
        from math import sin as fn
    return fn(0.0)


@probe("edge.order", lambda: (None, np.arange(4.0)))
def optional_rebound_under_none_test(x, A):
    """After `if x is None: x = ...`, the name refers to the new value."""
    if x is None:
        x = A[1] * 2
    return x + 1


@probe("edge.order", lambda: (3, np.arange(6.0)))
def return_none_or_array(n, A):
    """A program returns None on one path and an array on the other."""
    if n > 2:
        return None
    return A + 1


# ----------------------------------------------------------------------------------------- callbacks


@probe("edge.callbacks", V, reset=_reset)
def callback_exception_stops_loop(A):
    """An exception in a callback ends the loop that calls it, also if the loop condition depends on the callback."""
    i = 0
    while i < 5:
        i = check(i)
        A[i] += 1.0
    return i


@probe("edge.callbacks", V, reset=_reset)
def callback_exception_stops_later_writes(A):
    """Statements before a callback that raises an exception have run, and statements after it do not run."""
    A[0] = 1.0
    check(7)
    A[1] = 99.0
    return 0


@probe("edge.callbacks", lambda: (4,), reset=_reset)
def callback_result_keeps_its_type(n):
    """A callback result that is assigned to a bound name keeps its own type."""
    x = n
    x = get_float()
    B = np.zeros(3, dtype=np.int64)
    B = get_float_array()
    return x, B


@probe("edge.callbacks", lambda: (100000,), reset=_reset)
def callback_keeps_program_array(n):
    """An array that the program allocates and a callback keeps is still valid after the program returns."""
    B = np.ones(n)
    keep(B)
    return 0


def _kept_after():
    junk = [np.full(100000, 7.0) for _ in range(20)]
    return float(STATE["kept"][0][:1000].sum()) if STATE["kept"] else None


from harness import REGISTRY  # noqa: E402

REGISTRY["callback_keeps_program_array"].state = _kept_after


@probe("edge.callbacks", lambda: (1000,), reset=_reset)
def write_seen_by_later_callback(n):
    """A write that only a later callback observes is not eliminated."""
    B = np.ones(n)
    keep(B)
    B[0] = 100.0
    return kept_total()


@probe("edge.callbacks", V, reset=_reset)
def fallback_of_branch_containing_return(A):
    """An `if` contains a `return`, and its branches assign arrays of different shapes."""
    c = 1
    if c > 0:
        x = np.zeros(3)
        if A[0] > 100.0:
            return 111.0
    else:
        x = np.zeros(5)
    s = np.sum(x) + 1.0
    return s


@probe("edge.callbacks", V, reset=_reset)
def loop_bound_from_callback_nested(A):
    """The bound of an inner loop is an object from a callback, and the outer loop changes the type of a scalar."""
    n = get_n()
    x = 0
    for i in range(2):
        for j in range(n):
            A[j] += 1.0
        x = x + 0.5
    return x


class Model:
    def __init__(self):
        self.scale = 2.0


MODEL = Model()
PENDING = []


def set_scale(v):
    try:
        typing.cast(Model, MODEL).scale = v
    finally:
        pass


@probe("edge.callbacks", lambda: (np.ones(4), 5.0), reset=_reset)
def attribute_set_by_callee(A, v):
    """A callee assigns an attribute through typing.cast: the program uses the new value after the call."""
    set_scale(v)
    A *= MODEL.scale
    return A.copy()


def _grow_pending(i):
    if i == 1:
        PENDING.append(1)


@probe("edge.callbacks", V, calls=2, before=_grow_pending, reset=_reset)
def folded_global_list_between_calls(A):
    """A module-level list grows between calls: each call uses its current length."""
    if len(PENDING) > 0:
        return 1
    return 0


# ----------------------------------------------------------------------------------- NumPy semantics


@probe("edge.numpy", V)
def positional_ufunc_output(A):
    """A ufunc writes its result to a positional `out` argument."""
    D = np.zeros(10)
    C = np.add(A, A, D)
    return D.sum(), C.sum()


@probe("edge.numpy", lambda: (np.arange(5.0), 2, 10))
def runtime_slice_bounds_clamp(A, n, m):
    """NumPy clamps run-time slice bounds past the end of the array. DaCe raises an IndexError."""
    B = A[n:m]
    return B.shape[0], B.sum()


@probe("edge.numpy", lambda: (np.arange(6.0), np.array([10.0])))
def symbolic_broadcast_size_one(A: dace.float64[N], B: dace.float64[M]):
    """Arrays whose sizes are different symbols are broadcast if one of the sizes is 1 at run time."""
    return A + B


@probe("edge.numpy", lambda: (np.arange(6.0).reshape(6, 1).copy(),))
def boolean_mask_keeps_rank(A):
    """A boolean mask over the first axis of a (6, 1) array must keep rank 2."""
    m = A[:, 0] > 2.0
    B = np.zeros((6, 1))
    B[m] = A[m] * 2
    return A[m].shape, B


@probe("edge.numpy", lambda: (np.arange(12.0).reshape(3, 4).copy(),))
def nested_loops_depth_five(A):
    """The result of a deep loop nest (loop_depth_test.py bounds the parse time of such nests)."""
    s = 0.0
    for a in range(2):
        for b in range(2):
            for c in range(2):
                for d in range(3):
                    for e in range(4):
                        s += A[d, e] * (a + b + c)
    return s
