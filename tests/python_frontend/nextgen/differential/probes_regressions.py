"""Regression probes: small programs with aliasing, callbacks, type changes, imports and legacy syntax.

Annotations of arguments are part of the programs: some probes need a symbolic size or a fixed type.
"""

import sys
import types
from cmath import sqrt  # noqa: F401  (a registered replacement has the same name)

import numpy as np
from harness import probe

import dace

N = dace.symbol("N")
STATE = {"args": None, "calls": 0, "log": []}
STORE = {"v": 2.5, "arr": np.array([0.5, 1.5, 2.5, 3.5])}
CFG = {"n": 5}


def _track(*args):
    """Keeps the arguments of a call, to compare their contents if the call raises an exception."""
    STATE["args"] = args
    return args


def _reset():
    STATE.update(args=None, calls=0, log=[])


def _set_config(name, value):
    dace.Config.set("frontend", name, value=value)


def boom(x):
    raise ValueError("boom")


def boom_at_three(i):
    if i == 3:
        raise ValueError("boom")


def get_n():
    return CFG.get("n")


def log_value(v):
    STATE["log"].append(v)
    return v


# ----------------------------------------------------------------------- aliasing, branches and callbacks


@probe("reg.aliasing", lambda: (3,))
def view_survives_rebinding_of_local_base(n: dace.int64):
    """`A = A + 1.0` creates a new array: a view of the old local array keeps its values."""
    A = np.zeros(10)
    b = A[2:5]
    A = A + 1.0
    return np.sum(b)


@probe("reg.aliasing", lambda: (np.arange(6.0), np.arange(10.0, 16.0)))
def overlap_through_alias_rebound_in_loop(A: dace.float64[6], B: dace.float64[6]):
    """The right-hand side of `A[1:] = cur[:-1]` is read before the assignment, also where a loop rebinds `cur` to
    `A`."""
    cur = B
    for t in range(2):
        A[1:] = cur[:-1]
        cur = A


def numpy_reads_overwritten_indices():
    """
    The reason for which a probe that uses its target as the index array cannot be compared, or None. NumPy 2.2, the
    last version for Python 3.10, reads indices that the assignment has already overwritten. Later versions and DaCe
    read the indices before the assignment.
    """
    A = np.array([1, 2, 3, 4, 0])
    A[A] = 7
    return None if A[4] == 7 else "NumPy %s reads indices that the assignment has overwritten" % np.__version__


@probe("reg.aliasing", lambda: (np.array([1, 2, 3, 4, 0], dtype=np.int64),), requires=numpy_reads_overwritten_indices)
def index_array_is_target(A: dace.int64[5]):
    """`A[A] = v` reads the indices before the assignment, also where it overwrites them."""
    A[A] = 7


@probe("reg.fallback", lambda i: (np.array([2, 7], dtype=np.int64), 1 - i), calls=2)
def scalar_used_as_size_in_branches(idx: dace.int64[2], c: dace.int64):
    """After an `if` whose branches assign `n` and use it as a size, `n` has the value of the branch that ran. The two
    calls take different branches."""
    if c > 0:
        n = idx[0]
        T1 = np.ones((n,))
    else:
        n = idx[1]
        T2 = np.ones((n,))
    return n + 0


@probe("reg.folding", lambda i: (np.full(4, 0.5), 1 - i), calls=2)
def conditional_import_alias_between_calls(A: dace.float64[4], flag: dace.int64):
    """Two imports under one alias in different branches: `fn` is the function that the branch that ran has imported.
    The two calls take different branches."""
    if flag > 0:
        from math import sin as fn
    else:
        from math import cos as fn
    A[0] = fn(A[1])


@probe("reg.callbacks", lambda: _track(np.arange(10.0)), reset=_reset, state=lambda: STATE["args"])
def callback_exception_stops_later_array_write(A: dace.float64[10]):
    """Code after a callback that raises an exception does not run. Both sides raise ValueError; the state compares the
    contents of the argument."""
    boom(A[0])
    A[:] = -1.0


@probe("reg.callbacks", lambda: (7,))
def callback_result_rebinds_integer(n: dace.int64):
    """A name that refers to an integer takes the type of the callback result that is assigned to it."""
    x = n
    x = STORE.get("v")
    return x * 2


@probe("reg.fallback", lambda: (np.array([500.0] + [1.0] * 9), 1))
def return_in_branch_with_varying_shape(A: dace.float64[10], c: dace.int64):
    """A `return` in an `if` whose branches assign arrays of different shapes returns from the program."""
    if c > 0:
        x = np.zeros(3)
        if A[0] > 100.0:
            return 111.0
    else:
        x = np.zeros(5)
    s: dace.float64 = np.sum(x) + 1.0
    return s


# ----------------------------------------------------------------- ufunc outputs, slices and truth values


@probe("reg.numpy", lambda: (np.arange(4.0), np.arange(4.0) * 10, np.zeros(4)))
def positional_ufunc_output_with_assignment(A: dace.float64[4], B: dace.float64[4], D: dace.float64[4]):
    """The positional output of a ufunc is written, also if the result of the call is assigned."""
    C = np.add(A, B, D)
    return C


@probe("reg.numpy", lambda i: (np.arange(10.0),) + ((2, 6), (3, 20), (-3, 100))[i], calls=3)
def slice_bounds_clamp_in_reduction(A: dace.float64[10], n: dace.int64, m: dace.int64):
    """NumPy clamps run-time slice bounds past the end of the array. DaCe raises an IndexError."""
    return np.sum(A[n:m])


@probe("reg.numpy", lambda: (np.arange(3.0),))
def truth_value_of_array_raises(A: dace.float64[3]):
    """The truth value of an array with more than one element raises ValueError."""
    r = 0.0
    if A:
        r = 1.0
    return r


# -------------------------------------------------------------------------------------- advanced indexing


@probe(
    "reg.aliasing", lambda: (np.array([1, 2, 3, 4, 0, 5], dtype=np.int64),), requires=numpy_reads_overwritten_indices
)
def index_view_aliases_target(A: dace.int64[6]):
    """As `A[A] = v`, with a view of the target as the index array."""
    idx = A[0:5]
    A[idx] = 5


@probe("reg.numpy", lambda: (np.arange(6.0).reshape(6, 1).copy(), np.array([True, False] * 3), np.zeros(1)))
def mask_keeps_size_one_axis(A: dace.float64[6, 1], mask: dace.bool_[6], out: dace.float64[1]):
    """A mask over the first axis of a (6, 1) array selects a (k, 1) array, not a (k,) array."""
    B = A[mask]
    out[0] = B.ndim


@probe("reg.numpy", lambda: (np.arange(5.0).reshape(5, 1).copy(), np.zeros(3, dtype=np.int64)))
def advanced_index_on_size_one_axis(A: dace.float64[5, 1], cols: dace.int64[3]):
    """An advanced index on an axis of size 1 repeats the element of that axis."""
    return A[:, cols]


# --------------------------------------------------------------------------- callback results and branches


@probe("reg.callbacks", lambda: (7,))
def callback_result_rebinds_integer_array(n: dace.int64):
    """A name that refers to an integer array takes the type of the float array that a callback returns."""
    x = np.arange(4)
    x = STORE.get("arr")
    return x * 2


@probe("reg.fallback", lambda: (np.arange(10.0),))
def break_in_branch_with_varying_shape(A: dace.float64[10]):
    """A `break` in an `if` whose branches assign arrays of different shapes ends the loop around it."""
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


@probe("reg.fallback", lambda: (np.zeros(10),))
def range_start_from_callback(A: dace.float64[10]):
    """As `loop_bound_from_callback_nested`, with the object as both the start and the bound of the inner range."""
    n = get_n()
    x = 0
    for i in range(2):
        for j in range(n, n + 3):
            A[j] += 1.0
        x = x + 0.5
    return x


# ------------------------------------------------------------------------------ statements and expressions


@probe("reg.canonical", lambda: (np.array([1.0, 2.0, -3.0, 4.0, 5.0]), 5))
def break_in_match_case(A: dace.float64[5], n: dace.int64):
    """A `break` in a case of a `match` statement suppresses the `else` of the loop."""
    res = 0
    for i in range(n):
        match {"negative": bool(A[i] < 0)}:
            case {"negative": True}:
                res = 100 + i
                break
            case _:
                pass
    else:
        res = -1
    return res


@probe("reg.canonical", lambda: (2.0,))
def unpack_generator(x: dace.float64):
    """`a, b = g` iterates over a generator, which does not support indexing."""
    g = (x * k for k in range(2))
    a, b = g
    r: dace.float64 = a + b
    return r


@probe("reg.canonical", lambda: (np.zeros(10),))
def loop_variable_in_named_region(A: dace.float64[10]):
    """In a named region, a loop variable keeps the value of the last iteration after the loop."""
    with dace.named("r"):
        for i in range(5):
            A[i] = i
        A[9] = i
    return A[9]


def prange(n):
    return range(0, n, 2)


@probe("reg.canonical", lambda: (np.arange(6.0) + 1, np.zeros(6)))
def user_function_named_prange(A: dace.float64[6], B: dace.float64[6]):
    """A function of the user with the name `prange` is called: its range has a step of 2."""
    for i in prange(6):
        B[i] = A[i]
    return B[1]


@probe("reg.returns", lambda: (3.0,))
def return_in_try_and_after(x: dace.float64):
    """A `return` in a `try` statement and a `return` after it have the same type."""
    try:
        if x > 0:
            return x * 2.0
    finally:
        pass
    return 0.0


@probe("reg.canonical", lambda: (np.array([1.0, 7.0, 3.0, -2.0, 9.0, 4.0]), 6))
def chained_comparison_in_generator(A: dace.float64[6], n: dace.int64):
    """A chained comparison is the condition of a generator expression."""
    return sum(1 for i in range(n) if 0 < A[i] < 5)


class Box:
    def items(self):
        yield 1


def make_box():
    STATE["calls"] += 1
    return Box()


@probe("reg.canonical", calls=2, reset=_reset, state=lambda: STATE["calls"])
def generator_object_created_per_call():
    """Each call of the program evaluates the iterable of the loop once: `make_box()` runs twice in two calls."""
    s = 0
    for x in make_box().items():
        s += x
    return s


def every_other(n):
    return np.arange(0, n, 2)


@probe("reg.canonical", lambda: (np.zeros(6), 6))
def range_shadowed_by_local(A: dace.float64[6], n: dace.int64):
    """A local variable with the name `range` hides the builtin."""
    range = every_other
    for i in range(n):
        A[i] = 1.0


@probe("reg.canonical", lambda: (3,))
def match_guard_capture_binds_name(x: dace.int64):
    """A capture pattern binds its name even if the guard fails."""
    y = -1
    match x:
        case y if y > 5:
            return 1000
    return y


@probe("reg.canonical", reset=_reset, state=lambda: STATE["log"])
def dict_display_evaluation_order():
    """A dict display evaluates each key and its value before the next key."""
    d = {log_value(1): log_value(2), log_value(3): log_value(4)}
    return len(d)


# ----------------------------------------------------------------------------- views, type hints and names


@probe("reg.aliasing", lambda: (np.arange(10.0),))
def view_of_overwritten_local(A: dace.float64[10]):
    """A view that the program returns keeps its values after the name of the local array is assigned again."""
    x = A + 1.0
    y = x[0:5]
    x = A * 2.0
    return y


@probe("reg.types", lambda: (3.0,))
def local_hint_is_not_a_cast(a: dace.float64):
    """The type hint of a local variable does not convert values, neither in the annotated assignment nor in later
    ones."""
    x: int = a * 0.5
    y: int = 0
    y = a * 0.25
    return x + y


# Without a source file, the function always runs in the interpreter
_namespace = {}
exec("def halve(x) -> int:\n    return x / 2\n", _namespace)
halve = _namespace["halve"]


@probe("reg.callbacks", lambda: (5.0,))
def callback_return_hint_mismatch(a: dace.float64):
    """CPython ignores a return hint that does not match the returned value. DaCe checks the hint of a callback and
    raises an error."""
    y = halve(a)
    return y + 0.0


@probe("reg.types", lambda: (-4.0,))
def cmath_sqrt_of_negative(x: dace.float64):
    """`sqrt` from cmath is the complex square root, not the real function with the same name."""
    return sqrt(x)


# ---------------------------------------------------------------------------- imports, globals and objects


def report_pandas(A):
    import pandas as pd

    print(pd.DataFrame({"a": A}).describe().shape)


@probe("reg.folding", lambda: (np.zeros(4),), requires="pandas")
def callback_uses_pandas(A: dace.float64[4]):
    """A program calls a function that uses pandas."""
    A += 1.0
    report_pandas(A)


sys.modules["differential_probe_config"] = types.ModuleType("differential_probe_config")


def _set_imported_value(i):
    sys.modules["differential_probe_config"].N = (2.0, 5.0)[i]


@probe("reg.folding", lambda: (np.ones(4),), calls=2, before=_set_imported_value)
def imported_module_value_between_calls(A: dace.float64[4]):
    """A value of a module that is imported in the program changes between calls: each call uses the current value."""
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


@probe("reg.folding", lambda: (np.zeros(4),), reset=lambda: SIMULATION.reset())
def array_attributes_swapped_by_method(out: dace.float64[4]):
    """An array attribute that is used after a method call has rebound it refers to the new array."""
    SIMULATION.swap()
    out[:] = SIMULATION.cur * 2.0


SLICE = slice(1, 2)


@probe(
    "reg.legacy", lambda: (np.arange(20.0).reshape(5, 4).copy(),), before=lambda i: _set_config("use_nextgen", False)
)
def global_slice_object_classic(A: dace.float64[5, 4]):
    """Indexing with a global slice object keeps the axis. This probe always uses the classic frontend."""
    return A[SLICE][0] + 0.0


# ---------------------------------------------------------------------------------------------------- maps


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


@probe("reg.wcr", lambda: (np.arange(8.0), np.array([1.0])), program=_tasklet_in_map)
def order_dependent_tasklet_in_map(A, s):
    """A map over an explicit tasklet with `o = x * 0.5 + a`, whose result depends on the order of the iterations, runs
    in the order of the Python loop."""
    for i in range(8):
        s[0] = s[0] * 0.5 + A[i]


def _tree_roundtrip():
    sdfg = dace.SDFG("differential_tree_roundtrip")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("s", [1], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", dict(i="0:8"), schedule=dace.ScheduleType.Sequential)
    tasklet = state.add_tasklet("t", {"a", "x"}, {"o"}, "o = x * 0.5 + a")
    state.add_memlet_path(state.add_read("A"), entry, tasklet, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(state.add_read("s"), entry, tasklet, dst_conn="x", memlet=dace.Memlet("s[0]"))
    state.add_memlet_path(tasklet, exit_, state.add_write("s"), src_conn="o", memlet=dace.Memlet("s[0]"))
    result = sdfg.as_schedule_tree().as_sdfg()

    def run(A, s):
        result(A=A, s=s)

    return run


@probe("reg.wcr", lambda: (np.arange(8.0), np.array([1.0])), program=_tree_roundtrip)
def order_dependent_schedule_tree_roundtrip(A, s):
    """An SDFG with a sequential map keeps its result when it is converted to a schedule tree and back."""
    for i in range(8):
        s[0] = s[0] * 0.5 + A[i]


@probe(
    "reg.callbacks",
    lambda: _track(np.zeros(16)),
    reset=_reset,
    state=lambda: (float(STATE["args"][0][3]), float(STATE["args"][0][0]) == -1.0),
)
def callback_exception_in_map(A: dace.float64[16]):
    """After a callback raises an exception in a map, neither the rest of its iteration nor the code after the map runs.
    The state only has the elements that do not depend on the order of the iterations: A[3] must stay 0, and A[0] must
    not be -1."""
    for i in dace.map[0:16]:
        boom_at_three(i)
        A[i] = i + 1.0
    A[0] = -1.0


# ----------------------------------------------------------------------------- legacy syntax and recursion


@probe("reg.legacy", lambda: (np.arange(1, 9, dtype=np.float32),))
def stream_memlet_outside_tasklet(A: dace.float32[8]):
    """`A[i] >> ostream(-1)`, a memlet outside of a tasklet, raises an error instead of waiting for an element of the
    stream."""
    ostream = dace.define_stream(dace.float32, 8)
    oarray = dace.define_local([8], dace.float32)
    for i in dace.map[0:8]:
        A[i] >> ostream(-1)
    ostream >> oarray
    return oarray


@probe("reg.legacy", lambda: (np.arange(8), np.zeros(8, dtype=np.int64)))
def array_shift_statement(A: dace.int64[8], B: dace.int64[8]):
    """Outside of a tasklet, `tmp << A` is a shift whose result is not used, as in Python."""
    tmp = np.zeros(8, dtype=np.int64)
    tmp << A
    B[:] = tmp + 1


def _recursive_program():

    global countdown

    @dace.program
    def countdown(a: dace.float64[4], n: dace.int64):
        if n > 0:
            a[0] += n
            countdown(a, n - 1)

    return countdown


@probe("reg.fallback", lambda: (np.zeros(4), 4), program=_recursive_program)
def program_calls_itself(a, n):
    """A `@dace.program` that calls itself has the same result as the Python function."""
    if n > 0:
        a[0] += n
        program_calls_itself(a, n - 1)


# ------------------------------------------------------------------------------------------- configuration


@probe(
    "reg.folding",
    lambda i: (np.arange(10.0), (200, 1)[i]),
    calls=2,
    before=lambda i: _set_config("raise_statements", ("ignore_all", "support")[i]),
)
def config_option_changed_between_calls(A: dace.float64[10], n: dace.int64):
    """The option `raise_statements` changes from `ignore_all` to `support` between the calls: the second call raises
    the exception of the failed assertion."""
    assert n > 100, "n too small"
    return A[0] + 1
