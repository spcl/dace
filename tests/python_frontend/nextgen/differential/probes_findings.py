"""Programs of the reviewers of PR #2352, ported to the probe API, for the findings that no other probe reproduces.

Probes named ``<probe>_reviewer`` are the reviewer's own program for a probe of ``probes_reviewers.py`` that passes.
Probes named ``<slice>_f<k>_<slug>`` reproduce finding F<k> of the review report of that slice. The docstring of each
probe names the finding and the code location believed responsible (line numbers refer to commit 73d56b1f8).
Annotations of arguments are part of the programs: some defects need a symbolic size or a fixed type.
"""
import sys
import types
from cmath import sqrt  # noqa: F401  (canonical name of a registered replacement, see semantics F12)

import dace
import numpy as np

from harness import probe

N = dace.symbol('N')
STATE = {'args': None, 'calls': 0, 'log': []}
STORE = {'v': 2.5, 'arr': np.array([0.5, 1.5, 2.5, 3.5])}
CFG = {'n': 5}


def _track(*args):
    """Keeps the arguments of a call, to compare their contents if the call raises an exception."""
    STATE['args'] = args
    return args


def _reset():
    STATE.update(args=None, calls=0, log=[])


def _set_config(name, value):
    dace.Config.set('frontend', name, value=value)


def boom(x):
    raise ValueError('boom')


def boom_at_three(i):
    if i == 3:
        raise ValueError('boom')


def get_n():
    return CFG.get('n')


def log_value(v):
    STATE['log'].append(v)
    return v


# ------------------------------------------- reviewers' programs for probes that pass in probes_reviewers


@probe('fd.aliasing', lambda: (3, ))
def view_survives_rebinding_of_base_reviewer(n: dace.int64):
    """lowering-rules F2 (lowering/rules/assign.py:793-798, semantics/context.py:550-561): `A = A + 1.0` writes into
    the old container of a local array although a view still refers to it."""
    A = np.zeros(10)
    b = A[2:5]
    A = A + 1.0
    return np.sum(b)


@probe('fd.aliasing', lambda: (np.arange(6.0), np.arange(10.0, 16.0)))
def overlap_through_name_alias_reviewer(A: dace.float64[6], B: dace.float64[6]):
    """lowering-mechanisms F2 (mechanisms/overlap.py:16-23,78-84): a name that a loop rebinds becomes a reference,
    which overlap analysis never relates to the array it points to."""
    cur = B
    for t in range(2):
        A[1:] = cur[:-1]
        cur = A


@probe('fd.aliasing', lambda: (np.array([1, 2, 3, 4, 0], dtype=np.int64), ))
def index_array_aliases_target_reviewer(A: dace.int64[5]):
    """lowering-mechanisms F3 (mechanisms/advanced_indexing.py:233-240): `A[A] = v` reads indices that it has already
    overwritten."""
    A[A] = 7


@probe('fd.fallback', lambda i: (np.array([2, 7], dtype=np.int64), 1 - i), calls=2)
def promoted_scalar_after_branches_reviewer(idx: dace.int64[2], c: dace.int64):
    """lowering-core F1 (lowering/registry.py:161-169): stale promoted_scalars bind `n` to the container of the else
    branch after the merge. The first call takes the other branch."""
    if c > 0:
        n = idx[0]
        T1 = np.ones((n, ))
    else:
        n = idx[1]
        T2 = np.ones((n, ))
    return n + 0


@probe('fd.folding', lambda i: (np.full(4, 0.5), 1 - i), calls=2)
def conditional_import_alias_reviewer(A: dace.float64[4], flag: dace.int64):
    """toplevel-frontend F3a (preprocessing.py:1981-2050 ImportResolver): two imports under one alias both resolve to
    the first."""
    if flag > 0:
        from math import sin as fn
    else:
        from math import cos as fn
    A[0] = fn(A[1])


@probe('fd.callbacks', lambda: _track(np.arange(10.0)), reset=_reset, state=lambda: STATE['args'])
def callback_exception_stops_later_writes_reviewer(A: dace.float64[10]):
    """lowering-rules F3 / non-frontend F6 (dace/dtypes.py:1327-1337): native code after a failing callback still
    runs. Both sides raise ValueError; the state compares the contents of the argument."""
    boom(A[0])
    A[:] = -1.0


@probe('fd.callbacks', lambda: (7, ))
def callback_result_keeps_its_type_reviewer(n: dace.int64):
    """lowering-rules F4 (lowering/rules/callbacks.py:83-87): a callback result assigned to a bound integer scalar is
    converted by ctypes, which fails and leaves garbage."""
    x = n
    x = STORE.get('v')
    return x * 2


@probe('fd.fallback', lambda: (np.array([500.0] + [1.0] * 9), 1))
def fallback_of_branch_containing_return_reviewer(A: dace.float64[10], c: dace.int64):
    """lowering-rules F6 (lowering/fallback.py:39-56): the `return` in an `if` that falls back at lowering time
    returns from the callback instead of the program."""
    if c > 0:
        x = np.zeros(3)
        if A[0] > 100.0:
            return 111.0
    else:
        x = np.zeros(5)
    s: dace.float64 = np.sum(x) + 1.0
    return s


# ------------------------------------------------------------------------------------------ lowering-core


@probe('fd.numpy', lambda: (np.arange(4.0), np.arange(4.0) * 10, np.zeros(4)))
def lowering_core_f3_positional_out(A: dace.float64[4], B: dace.float64[4], D: dace.float64[4]):
    """lowering-core F3 (lowering/call_dispatch.py:240,268-280): the positional output of a ufunc is dropped when the
    call also has an assignment target."""
    C = np.add(A, B, D)
    return C


@probe('fd.numpy', lambda i: (np.arange(10.0), ) + ((2, 6), (3, 20), (-3, 100))[i], calls=3)
def lowering_core_f4_slice_clamp(A: dace.float64[10], n: dace.int64, m: dace.int64):
    """lowering-core F4 (lowering/access.py:158,172-201): run-time slice bounds past the end are not clamped."""
    return np.sum(A[n:m])


@probe('fd.numpy', lambda: (np.arange(3.0), ))
def lowering_core_f8_if_array(A: dace.float64[3]):
    """lowering-core F8 (lowering/access.py:641-649): the truth value of an array becomes a test of its pointer.
    CPython raises ValueError."""
    r = 0.0
    if A:
        r = 1.0
    return r


# ------------------------------------------------------------------------------------ lowering-mechanisms


@probe('fd.aliasing', lambda: (np.array([1, 2, 3, 4, 0, 5], dtype=np.int64), ))
def lowering_mechanisms_f3_index_view_aliases_target(A: dace.int64[6]):
    """lowering-mechanisms F3 (mechanisms/advanced_indexing.py:233-240): as `A[A] = v`, with a view of the target as
    the index array."""
    idx = A[0:5]
    A[idx] = 5


@probe('fd.numpy', lambda: (np.arange(6.0).reshape(6, 1).copy(), np.array([True, False] * 3), np.zeros(1)))
def lowering_mechanisms_f5_mask_rank(A: dace.float64[6, 1], mask: dace.bool_[6], out: dace.float64[1]):
    """lowering-mechanisms F5 (mechanisms/advanced_indexing.py:383-391): a mask over the first axis of a (6, 1) array
    selects a (k, 1) array, not a (k,) array."""
    B = A[mask]
    out[0] = B.ndim


@probe('fd.numpy', lambda: (np.arange(5.0).reshape(5, 1).copy(), np.zeros(3, dtype=np.int64)))
def lowering_mechanisms_f6_size_one_axis(A: dace.float64[5, 1], cols: dace.int64[3]):
    """lowering-mechanisms F6 (mechanisms/advanced_indexing.py:168-174,209,243): an advanced index on an axis of
    size 1 gives an invalid SDFG."""
    return A[:, cols]


# ------------------------------------------------------------------------------------------ lowering-rules


@probe('fd.callbacks', lambda: (7, ))
def lowering_rules_f4_callback_result_array(n: dace.int64):
    """lowering-rules F4 (lowering/rules/callbacks.py:83-87,141-160): a float array from a callback is cast to the
    integer type of the array that the name referred to."""
    x = np.arange(4)
    x = STORE.get('arr')
    return x * 2


@probe('fd.fallback', lambda: (np.arange(10.0), ))
def lowering_rules_f6_break_in_fallback_if(A: dace.float64[10]):
    """lowering-rules F6 (lowering/fallback.py:39-56): the `break` in an `if` that falls back at lowering time ends
    up outside of a loop in the callback (SyntaxError)."""
    s = 0.0
    for i in range(10):
        if A[i] > 5.0:
            y = np.zeros(3)
            if i == 7:
                break
        else:
            y = np.zeros(5)
        s += A[i]
    return s


@probe('fd.fallback', lambda: (np.zeros(10), ))
def lowering_rules_f7_range_start_from_callback(A: dace.float64[10]):
    """lowering-rules F7 (lowering/rules/control_flow.py:198-200): as `loop_bound_from_callback_nested`, with the
    object as both the start and the bound of the inner range, whose arguments are rewritten in place."""
    n = get_n()
    x = 0
    for i in range(2):
        for j in range(n, n + 3):
            A[j] += 1.0
        x = x + 0.5
    return x


# -------------------------------------------------------------------------------------- canonical-pipeline


@probe('fd.canonical', lambda: (np.array([1.0, 2.0, -3.0, 4.0, 5.0]), 5))
def canonical_pipeline_f4_break_in_match_case(A: dace.float64[5], n: dace.int64):
    """canonical-pipeline F4 (canonical/passes.py:843-858 _flag_breaks): a `break` in a case of a `match` statement
    that becomes a callback does not suppress the `else` of the loop."""
    res = 0
    for i in range(n):
        match {'negative': bool(A[i] < 0)}:
            case {'negative': True}:
                res = 100 + i
                break
            case _:
                pass
    else:
        res = -1
    return res


@probe('fd.canonical', lambda: (2.0, ))
def canonical_pipeline_f5_unpack_generator(x: dace.float64):
    """canonical-pipeline F5 (canonical/passes.py:784-820 _desugar_sequence_unpack): `a, b = g` becomes `g[0]`,
    `g[1]`, which a generator does not support."""
    g = (x * k for k in range(2))
    a, b = g
    r: dace.float64 = a + b
    return r


@probe('fd.canonical', lambda: (np.zeros(10), ))
def canonical_pipeline_f6_loop_variable_in_region(A: dace.float64[10]):
    """canonical-pipeline F6 (canonical/cpa.py:172, canonical/passes.py:1300-1332 KeepLoopVariables): passes do not
    see the body of a named region, so the loop variable has the wrong value after the loop."""
    with dace.named('r'):
        for i in range(5):
            A[i] = i
        A[9] = i
    return A[9]


def prange(n):
    return range(0, n, 2)


@probe('fd.canonical', lambda: (np.arange(6.0) + 1, np.zeros(6)))
def canonical_pipeline_f7_user_prange(A: dace.float64[6], B: dace.float64[6]):
    """canonical-pipeline F7 (canonical/passes.py:1093-1097,1225-1240): any function with the name `prange` becomes a
    map over range(n)."""
    for i in prange(6):
        B[i] = A[i]
    return B[1]


@probe('fd.returns', lambda: (3.0, ))
def canonical_pipeline_f8_return_in_try(x: dace.float64):
    """canonical-pipeline F8 (canonical/exits.py:38-43): a `return` in a statement that becomes a callback disagrees
    with the type of a native `return`."""
    try:
        if x > 0:
            return x * 2.0
    finally:
        pass
    return 0.0


@probe('fd.canonical', lambda: (np.array([1.0, 7.0, 3.0, -2.0, 9.0, 4.0]), 6))
def canonical_pipeline_f9_chain_in_generator(A: dace.float64[6], n: dace.int64):
    """canonical-pipeline F9 (canonical/passes.py:488-491,1678-1688): a chained comparison in a generator expression
    raises NotImplementedError."""
    return sum(1 for i in range(n) if 0 < A[i] < 5)


class Box:

    def items(self):
        yield 1


def make_box():
    STATE['calls'] += 1
    return Box()


@probe('fd.canonical', calls=2, reset=_reset, state=lambda: STATE['calls'])
def canonical_pipeline_f10_generator_header_call():
    """canonical-pipeline F10 (canonical/generators.py:102-119 GeneratorInliner): `make_box()` runs once while the
    program is parsed, and never when it is called."""
    s = 0
    for x in make_box().items():
        s += x
    return s


def every_other(n):
    return np.arange(0, n, 2)


@probe('fd.canonical', lambda: (np.zeros(6), 6))
def canonical_pipeline_f13_shadowed_range(A: dace.float64[6], n: dace.int64):
    """canonical-pipeline F13 (canonical/passes.py:1261,1276,1390, canonical/cpa.py:422-436): a local variable with
    the name `range` is still treated as the builtin."""
    range = every_other
    for i in range(n):
        A[i] = 1.0


@probe('fd.canonical', lambda: (3, ))
def canonical_pipeline_f14_match_guard_capture(x: dace.int64):
    """canonical-pipeline F14 (canonical/passes.py:530-539): a capture pattern binds its name even if the guard
    fails."""
    y = -1
    match x:
        case y if y > 5:
            return 1000
    return y


@probe('fd.canonical', reset=_reset, state=lambda: STATE['log'])
def canonical_pipeline_f15_dict_display_order():
    """canonical-pipeline F15 (canonical/passes.py:1573-1579): a dict display evaluates all keys before all
    values."""
    d = {log_value(1): log_value(2), log_value(3): log_value(4)}
    return len(d)


# ----------------------------------------------------------------------------------------------- semantics


@probe('fd.aliasing', lambda: (np.arange(10.0), ))
def semantics_f7_view_of_overwritten_local(A: dace.float64[10]):
    """semantics F7 (semantics/context.py:550-561, lowering/rules/assign.py:795): the storage of a local array is
    reused although a view, which the program returns, refers to it."""
    x = A + 1.0
    y = x[0:5]
    x = A * 2.0
    return y


@probe('fd.types', lambda: (3.0, ))
def semantics_f8_local_hint(a: dace.float64):
    """semantics F8a (lowering/rules/assign.py:714-727,788-791): the hint of a local variable is a cast, also for the
    later assignments of the name."""
    x: int = a * 0.5
    y: int = 0
    y = a * 0.25
    return x + y


# Without a source file, the function always runs in the interpreter
_namespace = {}
exec('def halve(x) -> int:\n    return x / 2\n', _namespace)
halve = _namespace['halve']


@probe('fd.callbacks', lambda: (5.0, ))
def semantics_f8_callback_return_hint(a: dace.float64):
    """semantics F8b (lowering/rules/callbacks.py:420-432): a wrong return hint of a callback gives an uninitialized
    value."""
    y = halve(a)
    return y + 0.0


@probe('fd.types', lambda: (-4.0, ))
def semantics_f12_cmath_sqrt(x: dace.float64):
    """semantics F12 (semantics/calls.py:107-167,429-436): `sqrt` from cmath is matched to the real square root by the
    text of its name."""
    return sqrt(x)


# --------------------------------------------------------------------------------------- toplevel-frontend


def report_pandas(A):
    import pandas as pd
    print(pd.DataFrame({'a': A}).describe().shape)


@probe('fd.folding', lambda: (np.zeros(4), ), requires='pandas')
def toplevel_frontend_f2_pandas_callback(A: dace.float64[4]):
    """toplevel-frontend F2 (call_analysis.py:883-950,1215-1236): the analysis of a callee that uses pandas exceeds
    the recursion limit."""
    A += 1.0
    report_pandas(A)


sys.modules['differential_probe_config'] = types.ModuleType('differential_probe_config')


def _set_imported_value(i):
    sys.modules['differential_probe_config'].N = (2.0, 5.0)[i]


@probe('fd.folding', lambda: (np.ones(4), ), calls=2, before=_set_imported_value)
def toplevel_frontend_f3_local_import_value(A: dace.float64[4]):
    """toplevel-frontend F3b (preprocessing.py:2446-2451): values of a module that is imported in the program are not
    part of the cache key."""
    import differential_probe_config
    A *= differential_probe_config.N


class Simulation:

    def __init__(self):
        self.reset()

    def reset(self):
        self.cur = np.zeros(4)
        self.nxt = np.ones(4)

    def swap(self):
        self.cur, self.nxt = self.nxt, self.cur


SIMULATION = Simulation()


@probe('fd.folding', lambda: (np.zeros(4), ), reset=lambda: SIMULATION.reset())
def toplevel_frontend_f7_rebound_array_attribute(out: dace.float64[4]):
    """toplevel-frontend F7 (rebound_values.py:744-756): using an array attribute after a call that rebinds it is a
    DaceSyntaxError."""
    SIMULATION.swap()
    out[:] = SIMULATION.cur * 2.0


SLICE = slice(1, 2)


@probe('fd.legacy', lambda: (np.arange(20.0).reshape(5, 4).copy(), ),
       before=lambda i: _set_config('use_nextgen', False))
def toplevel_frontend_f9_slice_object_classic(A: dace.float64[5, 4]):
    """toplevel-frontend F9 (memlet_parser.py:222-240): the axis of a global slice object is dropped. Only the classic
    frontend is affected, so this probe always uses it."""
    return A[SLICE][0] + 0.0


# -------------------------------------------------------------------------------------------- non-frontend


def _tasklet_in_map():

    @dace.program
    def order_dependent_update(A: dace.float64[8], s: dace.float64[1]):
        for i in dace.map[0:8]:
            with dace.tasklet:
                a << A[i]
                x << s[0]
                o >> s[0]
                o = x * 0.5 + a

    return order_dependent_update


@probe('fd.wcr', lambda: (np.arange(8.0), np.array([1.0])), program=_tasklet_in_map)
def non_frontend_f4_combiner_in_tasklet(A, s):
    """non-frontend F4 (transformation/passes/write_conflict_resolution.py:1702-1715,1761-1764): an explicit tasklet
    with `o = x * 0.5 + a` becomes `x += a`. The plan (WP12) wants a map with such an update to run in the order of
    the Python loop."""
    for i in range(8):
        s[0] = s[0] * 0.5 + A[i]


def _tree_roundtrip():
    sdfg = dace.SDFG('differential_tree_roundtrip')
    sdfg.add_array('A', [8], dace.float64)
    sdfg.add_array('s', [1], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map('m', dict(i='0:8'), schedule=dace.ScheduleType.Sequential)
    tasklet = state.add_tasklet('t', {'a', 'x'}, {'o'}, 'o = x * 0.5 + a')
    state.add_memlet_path(state.add_read('A'), entry, tasklet, dst_conn='a', memlet=dace.Memlet('A[i]'))
    state.add_memlet_path(state.add_read('s'), entry, tasklet, dst_conn='x', memlet=dace.Memlet('s[0]'))
    state.add_memlet_path(tasklet, exit_, state.add_write('s'), src_conn='o', memlet=dace.Memlet('s[0]'))
    result = sdfg.as_schedule_tree().as_sdfg()

    def run(A, s):
        result(A=A, s=s)

    return run


@probe('fd.wcr', lambda: (np.arange(8.0), np.array([1.0])), program=_tree_roundtrip)
def non_frontend_f5_schedule_tree_roundtrip(A, s):
    """non-frontend F5 (sdfg/analysis/schedule_tree/tree_to_sdfg.py:1650-1651, write_conflict_resolution.py:250-274):
    a valid SDFG with a sequential map changes its result when it is converted to a schedule tree and back."""
    for i in range(8):
        s[0] = s[0] * 0.5 + A[i]


@probe('fd.callbacks', lambda: _track(np.zeros(16)), reset=_reset,
       state=lambda: (float(STATE['args'][0][3]), float(STATE['args'][0][0]) == -1.0))
def non_frontend_f6_exception_in_map(A: dace.float64[16]):
    """non-frontend F6 (treenodes.py:1107-1114, runtime/include/dace/exception.h:34-44): after a callback raises in a
    map, its iteration and the code after the map still run. The state only has the elements that do not depend on
    the order of the iterations: A[3] must stay 0, and A[0] must not be -1."""
    for i in dace.map[0:16]:
        boom_at_three(i)
        A[i] = i + 1.0
    A[0] = -1.0


# --------------------------------------------------------------------------------------------------- tests


def _stream_shifts():

    @dace.program
    def push_every_element(A: dace.float32[N]):
        ostream = dace.define_stream(dace.float32, N)
        oarray = dace.define_local([N], dace.float32)
        for i in dace.map[0:N]:
            A[i] >> ostream(-1)
        ostream >> oarray
        return oarray

    return push_every_element


@probe('fd.legacy', lambda: (np.arange(1, 9, dtype=np.float32), ), program=_stream_shifts)
def tests_f1_stream_shift(A):
    """tests F1 (canonicalization of shift statements): the legacy statement `A[i] >> ostream(-1)` becomes a callback
    that evaluates Python's shift operator, and the program never returns. The plan (WP13) wants a DaceSyntaxError."""
    from dace.frontend.python.common import DaceSyntaxError
    raise DaceSyntaxError(None, None, 'Memlet shifts are not supported as statements')


def _array_shift():

    @dace.program
    def array_shift(A: dace.int64[8], B: dace.int64[8]):
        tmp = np.zeros(8, dtype=np.int64)
        tmp << A
        B[:] = tmp + 1

    return array_shift


@probe('fd.legacy', lambda: (np.arange(8), np.zeros(8, dtype=np.int64)), program=_array_shift)
def tests_f1_array_shift(A, B):
    """tests F1: the legacy copy `tmp << A` of integer arrays silently does nothing. The plan (WP13) wants a
    DaceSyntaxError."""
    from dace.frontend.python.common import DaceSyntaxError
    raise DaceSyntaxError(None, None, 'Memlet shifts are not supported as statements')


def _recursive_program():

    global countdown

    @dace.program
    def countdown(a: dace.float64[4], n: dace.int64):
        if n > 0:
            a[0] += n
            countdown(a, n - 1)

    return countdown


@probe('fd.fallback', lambda: (np.zeros(4), 4), program=_recursive_program)
def tests_f7_recursive_program(a, n):
    """tests F7 (dace/frontend/python/parser.py): a @dace.program that calls itself is a TypeError ("Parsing failed
    due to recursion")."""
    if n > 0:
        a[0] += n
        tests_f7_recursive_program(a, n - 1)


# -------------------------------------------------------------------------------------------- architecture


@probe('fd.folding', lambda i: (np.arange(10.0), (200, 1)[i]), calls=2,
       before=lambda i: _set_config('raise_statements', ('ignore_all', 'support')[i]))
def architecture_f7_option_changed_between_calls(A: dace.float64[10], n: dace.int64):
    """architecture F7 (cached_program.py:126-140, parser.py:666-678): the program keeps the code that was compiled
    with `raise_statements: ignore_all` after the option changes to `support`."""
    assert n > 100, 'n too small'
    return A[0] + 1
