"""Callback-boundary probes: what happens to state, ordering and side effects where compiled code meets the
Python interpreter. Helpers here are deliberately *not* compilable (they use Python objects), so they must be
called back into the interpreter."""
import random
import time

import numpy as np

from harness import probe

V = lambda: (np.arange(10, dtype=np.float64), )
LOG = []
STATE = {'calls': 0, 'saved': None, 'factor': 2.0}
SCALE = 3.0
TABLE = np.array([1.0, 2.0, 3.0])


def _reset():
    global SCALE
    LOG.clear()
    STATE.update(calls=0, saved=None, factor=2.0)
    SCALE = 3.0
    TABLE[:] = [1.0, 2.0, 3.0]
    random.seed(1234)


def _state():
    return {'log': list(LOG), 'calls': STATE['calls'], 'factor': STATE['factor']}


def cb_log(*items):
    """Opaque helper: records what it was given (copies arrays so the record is a snapshot)."""
    LOG.append(tuple(x.copy().tolist() if isinstance(x, np.ndarray) else x for x in items))
    STATE['calls'] += 1


def cb_count():
    STATE['calls'] += 1
    return STATE['calls']


def cb_mutate_inplace(arr):
    """Opaque helper that writes to its array argument."""
    d = {'v': 1000.0}
    arr[1] += d['v']
    arr[-1] = -1.0


def cb_read_sum(arr):
    return float(sum(arr.tolist()))


def cb_keep_reference(arr):
    STATE['saved'] = arr  # keeps a reference, not a copy


def cb_read_saved():
    return STATE['saved'].tolist()


def cb_dynamic_array(n):
    return np.array([float(i) for i in range(n) if i % 2 == 0])


def cb_polymorphic(i):
    return [1, 2.5, 'three', None, (4, 5)][i % 5]


def cb_raise(i):
    if i == 3:
        raise KeyError('boom at %d' % i)
    return i


# ------------------------------------------------------------------------------------ data crossing over


@probe('cb.data', V, reset=_reset, state=_state)
def callback_mutates_array_then_native_reads(A):
    A[1] = 5.0
    cb_mutate_inplace(A)  # A[1] += 1000, A[-1] = -1
    s = 0.0
    for i in range(A.shape[0]):
        s += A[i]  # native read must see the callback's writes
    return s, A[1], A[-1]


@probe('cb.data', V, reset=_reset, state=_state)
def native_writes_then_callback_reads(A):
    for i in range(A.shape[0]):
        A[i] = A[i] * 2.0 + 1.0
    t = cb_read_sum(A)  # must see the loop's writes
    A[0] = -100.0
    u = cb_read_sum(A)
    return t, u


@probe('cb.data', V, reset=_reset, state=_state)
def callback_on_local_array(A):
    B = np.zeros(4)
    B[2] = 7.0
    cb_mutate_inplace(B)
    C = A[2:6]
    cb_mutate_inplace(C)  # a view of the argument: writes must land in A
    return B, A[3], A[5]


@probe('cb.data', V, reset=_reset, state=_state)
def callback_keeps_reference(A):
    cb_keep_reference(A)
    A[0] = 123.0  # in CPython the saved reference sees this
    A += 1.0
    return cb_read_saved()


@probe('cb.data', V, reset=_reset, state=_state)
def callback_returns_dynamic_array(A):
    R = cb_dynamic_array(7)
    R[0] = 9.0
    S = cb_dynamic_array(int(A[3]))
    return R, R.shape[0], S.sum() + A[1]


@probe('cb.data', V, reset=_reset, state=_state)
def callback_returns_varying_types(A):
    out = []
    for i in range(5):
        v = cb_polymorphic(i)
        out.append(v)
    x = cb_polymorphic(1)
    return out, x * 2, cb_polymorphic(3) is None


@probe('cb.data', V, reset=_reset, state=_state)
def callback_result_feeds_native(A):
    k = cb_count()  # 1
    A[k] = 50.0
    w = cb_read_sum(A) / A.shape[0]
    for i in range(A.shape[0]):
        A[i] -= w
    return A.sum(), k


@probe('cb.data', lambda: (np.arange(6, dtype=np.float64), [1, 2], {'a': 1}), reset=_reset, state=_state)
def python_objects_through_native_code(A, lst, d):
    for i in range(A.shape[0]):
        A[i] += 1.0
    lst.append(A[0])
    d['sum'] = A.sum()
    for i in range(A.shape[0]):
        A[i] *= len(lst)
    return len(lst), d['sum']


# ----------------------------------------------------------------------------------- ordering and counts


@probe('cb.order', V, reset=_reset, state=_state)
def callbacks_interleaved_with_loop(A):
    for i in range(4):
        A[i] = i * 10.0
        cb_log('iter', i, A[i])  # must run in order 0,1,2,3, each seeing its own write
    cb_log('done', A[:4])
    return 0


@probe('cb.order', V, reset=_reset, state=_state)
def callback_in_parallelizable_loop(A):
    B = np.zeros(8)
    for i in range(8):
        B[i] = A[i] * 2.0  # independent iterations: a natural parallel map
        print(i, B[i])  # but output order must stay sequential
    return B.sum()


@probe('cb.order', V, reset=_reset, state=_state)
def unused_callback_results_still_run(A):
    for i in range(3):
        cb_count()  # result unused; the call has side effects
    x = cb_count()  # result dead
    y = cb_count()
    return y


@probe('cb.order', V, reset=_reset, state=_state)
def repeated_calls_not_merged(A):
    a = cb_count()
    b = cb_count()  # same expression, must be a second call
    c = random.random()
    d = random.random()
    return a, b, c != d


@probe('cb.order', V, reset=_reset, state=_state)
def loop_invariant_callback_not_hoisted(A):
    vals = np.zeros(4)
    for i in range(4):
        vals[i] = cb_count()  # looks loop-invariant, must be called 4 times
    return vals


@probe('cb.order', V, reset=_reset, state=_state)
def argument_evaluation_order(A):
    def tag(name, v):
        LOG.append(name)
        return v

    r = tag('f', lambda a, b, c: a + b * c)(tag('a', 1), tag('b', 2), c=tag('c', 3))
    s = tag('l', 1) + tag('r', 2) * tag('m', 3)
    return r, s


@probe('cb.order', V, reset=_reset, state=_state)
def short_circuit_skips_callbacks(A):
    a = A[0] > 5 and cb_count() > 0  # not called
    b = A[9] > 5 or cb_count() > 0  # not called
    c = cb_count() if A[0] > 5 else -1  # not called
    d = A[9] > 5 and cb_count() > 0  # called once
    return bool(a), bool(b), c, bool(d)


@probe('cb.order', V, reset=_reset, state=_state)
def callback_in_conditional_branch(A):
    for i in range(6):
        if A[i] % 2 == 0:
            cb_log('even', i)
        elif i == 3:
            cb_log('three')
    return STATE['calls']


@probe('cb.order', V, reset=_reset, state=_state)
def print_between_native_updates(A):
    s = 0.0
    for i in range(3):
        s += A[i + 1]
        print('partial', s)
        A[i] = s
    print('final', A[:3].sum())
    return s


@probe('cb.order', V, reset=_reset, state=_state)
def time_and_random_are_live(A):
    t0 = time.perf_counter()
    acc = 0.0
    for i in range(3):
        acc += random.random()  # three different draws
    t1 = time.perf_counter()
    return acc, t1 >= t0, random.randint(1, 1000000)


# ----------------------------------------------------------------------------------------- exceptions


@probe('cb.exceptions', V, reset=_reset, state=_state)
def exception_from_callback_propagates(A):
    for i in range(6):
        A[i] = -1.0
        cb_raise(i)  # KeyError at i == 3: A[0..3] written, A[4..] untouched
    return 0


@probe('cb.exceptions', V, reset=_reset, state=_state)
def exception_from_callback_caught(A):
    caught = -1
    for i in range(6):
        try:
            cb_raise(i)
            A[i] = 100.0
        except KeyError:
            caught = i
            A[i] = -100.0
    return caught, A[:6].copy()


@probe('cb.exceptions', V, reset=_reset, state=_state)
def exception_in_nested_native_call(A):
    def inner(k):
        if k > 2:
            raise ValueError('k too large')
        return k * 2

    tot = 0
    for i in range(5):
        tot += inner(i)
        A[i] = tot
    return tot


@probe('cb.exceptions', V, reset=_reset, state=_state)
def cleanup_runs_after_callback_error(A):
    try:
        A[0] = 1.0
        cb_raise(3)
        A[1] = 1.0
    finally:
        cb_log('cleanup', A[0], A[1])
    return 0


# ---------------------------------------------------------------------- globals, closures, recompilation


def _set_scale(i):
    global SCALE
    SCALE = 3.0 + i  # the module-level scalar changes between calls


@probe('cb.globals', V, calls=3, before=_set_scale, reset=_reset, state=_state)
def global_scalar_changes_between_calls(A):
    return A[2] * SCALE


def _set_table(i):
    TABLE[:] = [1.0 + i, 2.0, 3.0]  # mutated in place between calls


@probe('cb.globals', V, calls=3, before=_set_table, reset=_reset, state=_state)
def global_array_mutated_between_calls(A):
    return A[2] * TABLE[0] + TABLE.sum()


def _set_factor(i):
    STATE['factor'] = 2.0 + i


@probe('cb.globals', V, calls=3, before=_set_factor, reset=_reset, state=_state)
def global_dict_changes_between_calls(A):
    return A[2] * STATE['factor']


@probe('cb.globals', V, reset=_reset, state=_state)
def global_array_written_natively(A):
    for i in range(3):
        TABLE[i] = A[i] + 10.0  # write to a module-level array
    return TABLE.sum()


_TABLE_STATE = lambda: TABLE.tolist()


class Config:
    gain = 1.5

    def __init__(self):
        self.offset = 10.0


CFG = Config()


def _set_cfg(i):
    CFG.offset = 10.0 * (i + 1)
    Config.gain = 1.5 + i


def _reset_cfg():
    _reset()
    CFG.offset = 10.0
    Config.gain = 1.5


@probe('cb.globals', V, calls=3, before=_set_cfg, reset=_reset_cfg, state=_state)
def global_object_attribute_changes(A):
    return A[2] * CFG.gain + CFG.offset


def _make_closure(k):
    def inner(A):
        return A[1] * k

    return inner


@probe('cb.globals', V, reset=_reset, state=_state)
def closures_with_different_captures(A):
    f2 = _make_closure(2.0)
    f5 = _make_closure(5.0)
    return f2(A), f5(A), f2(A)


def _helper_swappable(x):
    return x + 1


def _swap_helper(i):
    global _helper_swappable
    if i == 1:

        def _helper_swappable(x):
            return x + 1000
    else:

        def _helper_swappable(x):
            return x + 1


@probe('cb.globals', V, calls=2, before=_swap_helper, reset=_reset, state=_state)
def global_function_rebound_between_calls(A):
    return _helper_swappable(A[1])


@probe('cb.globals', V, calls=2, reset=_reset, state=_state)
def callback_state_persists_across_calls(A):
    return cb_count()  # 1 on the first call, 2 on the second
