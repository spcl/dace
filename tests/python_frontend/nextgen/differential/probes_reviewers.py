"""Repros for defects found by reading the code, re-expressed as probes so the harness confirms each one
independently against CPython. The docstring of each probe names the code location believed responsible."""
import typing

import dace
import numpy as np

from harness import probe

V = lambda: (np.arange(10, dtype=np.float64), )
VI = lambda: (np.arange(10, dtype=np.int64), )
N, M = dace.symbol('N'), dace.symbol('M')
STATE = {'n': 0, 'kept': [], 'cfg': {'n': 3}}


def _reset():
    STATE['n'] = 0
    STATE['kept'] = []
    MODEL.scale = 2.0
    PENDING.clear()


def tick():
    STATE['n'] += 1
    return float(STATE['n'])


def nxt():
    STATE['n'] += 1
    return STATE['n']


def bump(arr):
    d = {'v': 10.0}
    arr[0] += d['v']
    return 1.0


def keep(arr):
    STATE['kept'].append(arr)


def kept_total():
    return float(STATE['kept'][0].sum())


def check(x):
    if x >= 3:
        raise ValueError('boom at %d' % x)
    return x + 1


def ident(X):
    return X


def head(X):
    return X[:5]


def get_float():
    return {'v': 2.5}['v']


def get_float_array():
    return np.array([0.5, 1.5, 2.5])


def get_n():
    return STATE['cfg'].get('n')


# --------------------------------------------------------------------------- aliasing and rebinding


@probe('rv.aliasing', V)
def rebinding_alias_to_scalar_zero_fills_argument(A):
    """semantics F1 (lowering/rules/assign.py:804): `b = A; b = 0` writes 0 into the caller's array."""
    b = A
    b = 0
    return b + A.sum()


@probe('rv.aliasing', V)
def rebinding_argument_to_scalar(A):
    """semantics F1: `A = 0` must only rebind the local name."""
    A = 0
    return A


@probe('rv.aliasing', V)
def view_survives_rebinding_of_base(A):
    """lowering-rules F2 (assign.py:793-798): the old container is reused although a view still refers to it."""
    b = A[2:5]
    A = A + 1
    return b.sum(), A[2]


@probe('rv.aliasing', V)
def inlined_call_returns_alias(A):
    """lowering-rules F1 (returns.py:224-254): a helper that returns its argument returns the same array."""
    B = ident(A)
    B[0] = 42.0
    C = head(A)
    C[1] = 43.0
    return A[0], A[1]


@probe('rv.aliasing', V)
def overlap_through_name_alias(A):
    """lowering-mechanisms F2 (mechanisms/overlap.py): overlap analysis does not follow `cur = A`."""
    cur = A
    A[1:] = cur[:-1]
    return A.copy()


@probe('rv.aliasing', V)
def reversed_view_written_in_loop(A):
    """lowering-core F2 (emitter.py:143-167): `B = A[::-1]` is treated as a copy."""
    B = A[::-1]
    s = 0.0
    for i in range(3):
        A[i] = 100.0 + i
        s += B[9 - i]  # B is a view: sees the new A[i]
    B[0] = -1.0  # writes A[9]
    return s, A[9]


@probe('rv.aliasing', V)
def asarray_is_not_a_copy(A):
    """toplevel F4 (replacements): numpy.asarray is registered like the copying numpy.array."""
    B = np.asarray(A)
    B[0] = 77.0
    return A[0]


@probe('rv.aliasing', VI)
def index_array_aliases_target(A):
    """lowering-mechanisms F3: `A[A] = v` reads the indices while overwriting them."""
    A[A[::-1]] = 7
    B = np.arange(5)
    B[B] = B[::-1]
    return A.copy(), B


@probe('rv.aliasing', V)
def array_identity_test(A):
    """semantics F9: `A is B` is compiled as an elementwise comparison."""
    B = A
    C = A.copy()
    r = 0
    if B is A:
        r += 1
    if C is A:
        r += 10
    return r


@probe('rv.aliasing', lambda: (np.zeros(5), np.array([0, 0, 0, 2]), np.array([1.0, 2.0, 3.0, 4.0])))
def scatter_duplicates_last_wins(A, idx, vals):
    """lowering-mechanisms F7: `A[idx] = B` with repeated indices must keep the last value."""
    for rep in range(50):
        A[idx] = vals
        if A[0] != 3.0:
            return rep, A[0]
    return -1, A[0]


# ------------------------------------------------------------------------- compile-time containers


@probe('rv.static', V)
def tuple_captures_values_not_names(A):
    """architecture F1 / semantics F3 (semantics/values.py:24-28): tuple elements are stored as expressions."""
    x = A[1]
    t = (x, A[2])
    x = x + 100.0
    A[2] = 50.0
    return t[0] + t[1]


@probe('rv.static', V)
def list_literal_in_loop(A):
    """architecture F1: `pair = [x, x]` re-reads x at each use."""
    x = 1.0
    pair = [x, x]
    for i in range(3):
        x = x * 2.0
    return pair[0] + x


@probe('rv.static', V)
def list_append_then_use(A):
    """architecture F1 / lowering-rules F5 (rules/callbacks.py:344-352): the list is re-created at every callback."""
    xs = [1, 2, 3]
    xs.append(4)
    for i in range(len(xs)):
        A[i] = xs[i]
    return len(xs)


@probe('rv.static', V)
def list_alias_append(A):
    """architecture F1: aliases of a list are separate copies."""
    xs = []
    ys = xs
    ys.append(A[1])
    ys.append(A[2])
    return len(xs)


@probe('rv.static', V)
def list_accumulator(A):
    """architecture F1: appends inside a loop are lost."""
    acc = [0.0]
    for i in range(4):
        acc.append(acc[-1] + A[i])
    return acc[-1]


@probe('rv.static', V)
def list_item_assignment(A):
    """architecture F3a (rules/callbacks.py:346): the callback rule itself raises instead of falling back."""
    out = [None] * 3
    for i in range(3):
        out[i] = A[i] * 2
    return out[2]


@probe('rv.static', lambda: ({1: 10, 0: 20}, np.array([5.0, 6.0, 7.0])))
def unpacking_iterates(d, A3):
    """canonical F5: `a, b = value` becomes value[0], value[1]; dicts unpack their keys, length must match."""
    a, b = d
    try:
        p, q = A3  # ValueError: too many values to unpack
        r = -1
    except ValueError:
        r = 1
    return a, b, r


# ------------------------------------------------------------------------- evaluation order / folding


@probe('rv.order', V, reset=_reset, state=lambda: STATE['n'])
def lambda_argument_evaluated_once(A):
    """canonical F1 (canonical/passes.py InlineLambdas): arguments are substituted textually."""
    sq = lambda v: v * v
    return sq(tick())


@probe('rv.order', V, reset=_reset)
def read_before_call_order(A):
    """canonical F2: ANF hoists the call ahead of the earlier element read."""
    A[0] = 1.0
    return A[0] + bump(A)


@probe('rv.order', V, reset=_reset, state=lambda: STATE['n'])
def augassign_index_evaluated_once(A):
    """canonical F3: `A[nxt()] += 1` evaluates the index expression twice."""
    A[nxt()] += 1.0
    return A[1], A[2]


@probe('rv.order', VI)
def chained_assignment_value(A):
    """canonical F3: `A[0] = x = 2.7` on an int array must leave x == 2.7."""
    A[0] = x = 2.7
    return x, A[0]


@probe('rv.order', V)
def for_else_break_in_handler(A):
    """canonical F4 (canonical/exits.py): a break inside an except handler does not suppress the else clause."""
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


@probe('rv.order', V)
def scalar_assigned_inside_try(A):
    """semantics F2 (semantics/context.py:173-227): assignments inside opaque statements are invisible to folding."""
    k = 0
    try:
        k = k + 3
    except ValueError:
        k = 9
    return A[k]


@probe('rv.order', lambda: (np.arange(4.0), np.arange(4.0), 0))
def none_test_joined_over_branches(A, B, c):
    """semantics F5 (context.py:50 same_meaning): the merge after `if` keeps the first branch's symbol."""
    if c > 0:
        present = A is not None
    else:
        present = B is not None
    r = 0
    if present:
        r = 1
    return r


@probe('rv.order', lambda: (np.array([2, 5]), 0))
def promoted_scalar_after_branches(idx, c):
    """lowering-core F1 (lowering/registry.py:161-169): stale promoted_scalars rebinds n after the if/else."""
    if c > 0:
        n = idx[0]
        T1 = np.ones((n, ))
    else:
        n = idx[1]
        T2 = np.ones((n, ))
    return n + 0


@probe('rv.order', lambda: (3, ))
def annotation_is_not_a_cast(a):
    """semantics F8: type hints on locals act as casts."""
    x: int = 0
    x = a * 0.5
    return x


@probe('rv.order', lambda: (True, ))
def conditional_import_alias(c):
    """toplevel F3 (preprocessing.py ImportResolver): two imports under one alias both resolve to the first."""
    if c:
        from math import cos as fn
    else:
        from math import sin as fn
    return fn(0.0)


@probe('rv.order', lambda: (None, np.arange(4.0)))
def optional_rebound_under_none_test(x, A):
    """probe suite: after `if x is None: x = ...` the name is still treated as None."""
    if x is None:
        x = A[1] * 2
    return x + 1


@probe('rv.order', lambda: (3, np.arange(6.0)))
def return_none_or_array(n, A):
    """architecture F2 (rules/returns.py:32-34): `return None` on one path returns uninitialized memory."""
    if n > 2:
        return None
    return A + 1


# ----------------------------------------------------------------------------------------- callbacks


@probe('rv.callbacks', V, reset=_reset)
def callback_exception_stops_loop(A):
    """non-frontend F1 / lowering-rules F3 (dtypes.py:1327-1337): after a callback raises, later callbacks
    return 0 and native code keeps running; a loop controlled by the callback never ends."""
    i = 0
    while i < 5:
        i = check(i)
        A[i] += 1.0
    return i


@probe('rv.callbacks', V, reset=_reset)
def callback_exception_stops_later_writes(A):
    """non-frontend F6: statements after the failing callback still execute before the exception surfaces."""
    A[0] = 1.0
    check(7)
    A[1] = 99.0
    return 0


@probe('rv.callbacks', lambda: (4, ), reset=_reset)
def callback_result_keeps_its_type(n):
    """lowering-rules F4 (rules/callbacks.py:83-87): a callback result assigned to a bound name is forced
    into the old type."""
    x = n
    x = get_float()
    B = np.zeros(3, dtype=np.int64)
    B = get_float_array()
    return x, B


@probe('rv.callbacks', lambda: (100000, ), reset=_reset)
def callback_keeps_program_array(n):
    """non-frontend F2 / lowering-rules F8 (dtypes.py:1241-1251): an array allocated by the program and kept
    by a callback points to freed memory once the program returns."""
    B = np.ones(n)
    keep(B)
    return 0


def _kept_after():
    junk = [np.full(100000, 7.0) for _ in range(20)]
    return float(STATE['kept'][0][:1000].sum()) if STATE['kept'] else None


from harness import REGISTRY  # noqa: E402

REGISTRY['callback_keeps_program_array'].state = _kept_after


@probe('rv.callbacks', lambda: (1000, ), reset=_reset)
def write_seen_by_later_callback(n):
    """non-frontend F3 (config frontend.conservative_callbacks=false): a write that only a later callback
    observes is eliminated as dead."""
    B = np.ones(n)
    keep(B)
    B[0] = 100.0
    return kept_total()


@probe('rv.callbacks', V, reset=_reset)
def fallback_of_branch_containing_return(A):
    """lowering-rules F6 (lowering/fallback.py:39-56): an `if` that falls back at lowering time and contains
    `return` becomes an invalid callback."""
    c = 1
    if c > 0:
        x = np.zeros(3)
        if A[0] > 100.0:
            return 111.0
    else:
        x = np.zeros(5)
    s = np.sum(x) + 1.0
    return s


@probe('rv.callbacks', V, reset=_reset)
def loop_bound_from_callback_nested(A):
    """lowering-rules F7 (rules/control_flow.py:198-200): lower_for mutates the canonical AST, so a retried
    loop has a dangling bound."""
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


@probe('rv.callbacks', lambda: (np.ones(4), 5.0), reset=_reset)
def attribute_set_by_callee(A, v):
    """toplevel F1 (call_analysis.py): an attribute assigned in a callee through typing.cast is missed, so
    the folded old value is used."""
    set_scale(v)
    A *= MODEL.scale
    return A.copy()


def _grow_pending(i):
    if i == 1:
        PENDING.append(1)


@probe('rv.callbacks', V, calls=2, before=_grow_pending, reset=_reset)
def folded_global_list_between_calls(A):
    """toplevel F6 (parser.py cache key): a module-level list mutated between calls keeps its folded length."""
    if len(PENDING) > 0:
        return 1
    return 0


# ----------------------------------------------------------------------------------- NumPy semantics


@probe('rv.numpy', V)
def positional_ufunc_output(A):
    """lowering-core F3 (lowering/call_dispatch.py:240,268-280): a positional `out` argument is never written."""
    D = np.zeros(10)
    C = np.add(A, A, D)
    return D.sum(), C.sum()


@probe('rv.numpy', lambda: (np.arange(5.0), 2, 10))
def runtime_slice_bounds_clamp(A, n, m):
    """lowering-core F4 (lowering/access.py:172-201): run-time slice bounds past the end are not clamped."""
    B = A[n:m]
    return B.shape[0], B.sum()


@probe('rv.numpy', lambda: (np.arange(6.0), np.array([10.0])))
def symbolic_broadcast_size_one(A: dace.float64[N], B: dace.float64[M]):
    """lowering-mechanisms F4 / semantics F6: differently named symbolic sizes are assumed equal."""
    return A + B


@probe('rv.numpy', lambda: (np.arange(6.0).reshape(6, 1).copy(), ))
def boolean_mask_keeps_rank(A):
    """lowering-mechanisms F5: a boolean mask over the first axis of a (6, 1) array must keep rank 2."""
    m = A[:, 0] > 2.0
    B = np.zeros((6, 1))
    B[m] = A[m] * 2
    return A[m].shape, B


@probe('rv.numpy', lambda: (np.arange(12.0).reshape(3, 4).copy(), ))
def nested_loops_depth_five(A):
    """lowering-mechanisms F10: correctness check for a deep loop nest (its lowering cost is measured separately)."""
    s = 0.0
    for a in range(2):
        for b in range(2):
            for c in range(2):
                for d in range(3):
                    for e in range(4):
                        s += A[d, e] * (a + b + c)
    return s
