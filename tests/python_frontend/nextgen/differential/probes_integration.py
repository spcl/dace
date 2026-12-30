"""Defects that were found while the work packages were integrated, with the smallest program that shows each of them.

The comments name the item of the brief of WP16 (see ``reports/wp16.md``).
"""
import contextlib
import functools

import dace
import numpy as np

from harness import probe

N = dace.symbol('N')
SEEN = []
KEPT = []


def _reset():
    SEEN.clear()
    KEPT.clear()


def _seen():
    return list(SEEN)


def _kept():
    return [np.array(each) for each in KEPT]


def note(x):
    SEEN.append(float(np.sum(x)))


def note_and_add(x):
    SEEN.append(float(np.sum(x)))
    return x + 9


def keep(x):
    KEPT.append(x)


class Note:
    def __call__(self, x):
        SEEN.append(float(np.sum(x)))


class NoteAndDouble:
    def __call__(self, x):
        SEEN.append(float(np.sum(x)))
        return x * 2


class CallableProgram:
    def __init__(self, factor):
        self.factor = factor

    @dace.method
    def __call__(self, x: dace.float64[4]):
        return x * self.factor


class Timer:
    def __init__(self, value):
        SEEN.append(('init', value))
        self.value = value

    def __enter__(self):
        SEEN.append(('enter', self.value))
        return self

    def __exit__(self, *args):
        SEEN.append(('exit', self.value))


@contextlib.contextmanager
def section(name):
    SEEN.append('enter ' + name)
    yield
    SEEN.append('exit ' + name)


# DaCe has replacements that are registered under these names
log = Note()
exp = NoteAndDouble()
sin = functools.partial(note_and_add)
tanh = CallableProgram(3.0)
sqrt = note_and_add
double_it = NoteAndDouble()
scale = CallableProgram(5.0)

A4 = lambda: (np.arange(4.0) + 1, )

# --------------------------------------------------------------------------------------------- A1: callable objects


@probe('integ.callable', A4, calls=2, reset=_reset, state=_seen)
def callable_object_named_log(A):
    log(A)
    return A + 1


@probe('integ.callable', A4, reset=_reset, state=_seen)
def callable_object_named_log_in_loop(A):
    for i in range(3):
        log(A[i])
    return A + 1


@probe('integ.callable', A4, reset=_reset, state=_seen)
def callable_object_named_exp_result(A):
    b = exp(A)
    return b + 1


@probe('integ.callable', A4, reset=_reset, state=_seen)
def partial_named_sin(A):
    return sin(A) * 2


@probe('integ.callable', A4, reset=_reset, state=_seen)
def function_named_sqrt(A):
    return sqrt(A) * 2


@probe('integ.callable', A4, reset=_reset, state=_seen)
def callable_object_result(A):
    b = double_it(A)
    return b + 1


@probe('integ.callable', A4)
def callable_object_with_program(A):
    return scale(A) + tanh(A)


# ------------------------------------------------------------------------------------------- A2: numbers of len()


@probe('integ.numbers', lambda: (np.arange(8.0), ))
def length_then_element(A):
    l = [1, 3]
    n = len(l)
    n = n + A[5]
    return n


@probe('integ.numbers', lambda: (np.arange(8.0), ))
def length_then_element_in_place(A):
    n = len([1, 3, 4])
    n += A[5]
    n = n * A[2]
    return n


@probe('integ.numbers', lambda: (np.arange(8.0), ))
def shape_then_element(A):
    n = A.shape[0]
    n = n + A[5]
    return n


@probe('integ.numbers', lambda: (np.arange(8.0), ))
def integer_then_maximum(A):
    n = 3
    n = max(n, A[1])
    return n


@probe('integ.numbers', lambda: (np.arange(8.0), ))
def integer_then_ufunc(A):
    n = 3
    n = np.maximum(n, A)
    return n


@probe('integ.numbers', lambda: (np.arange(8.0), ))
def length_then_filled_array(A):
    n = len(A)
    n = np.full(n, n)
    return n


# -------------------------------------------------------------------------------- A3: kept variables with a type


@probe('integ.kept', A4, reset=_reset, state=_kept)
def declared_variable_kept_in_loop(A):
    x: dace.float64[4] = A * 1.0
    for i in range(3):
        x = x + 1
        keep(x)
    x += 1
    return x


@probe('integ.kept', A4, reset=_reset, state=_kept)
def declared_variable_kept(A):
    x: dace.float64[4] = A * 1.0
    keep(x)
    x = x + 1
    keep(x)
    x += 1
    return x


# --------------------------------------------------------------------------------------- A4, B1: context managers


@probe('integ.context', A4, calls=3, reset=_reset, state=_seen)
def context_manager_with_arguments(A):
    with Timer(3.0):
        B = A + 1
    return B


@probe('integ.context', A4, calls=2, reset=_reset, state=_seen)
def context_manager_in_loop(A):
    for i in range(3):
        with Timer(3.0) as t:
            A[i] = A[i] + 1
    return A


@probe('integ.context', A4, calls=3, reset=_reset, state=_seen)
def generator_context_manager(A):
    with section('a'):
        B = A + 1
    return B


@probe('integ.context', A4, calls=2, reset=_reset, state=_seen)
def generator_context_manager_in_loop(A):
    for i in range(2):
        with section('b'):
            A[i] = A[i] + 1
    return A


# ----------------------------------------------------------------------------------- A5: persistent arrays

PERSISTENT = dace.AllocationLifetime.Persistent


class Box:
    def __init__(self, value):
        self.value = value


def _persistent_in_object(A: dace.float64[4]):
    B = dace.define_local([4], dace.float64, lifetime=PERSISTENT)
    B[:] = A * 2
    return Box(B)


def _persistent_in_dictionary(A: dace.float64[4]):
    B = dace.define_local([4], dace.float64, lifetime=PERSISTENT)
    B[:] = A * 2
    return {'whole': B, 'parts': [B[1:3]]}


def _persistent_kept(A: dace.float64[4]):
    B = dace.define_local([4], dace.float64, lifetime=PERSISTENT)
    B[:] = A * 2
    keep(B)
    return A + 1


# The harness compares the results after the last call


@probe('integ.persistent', lambda i: (np.arange(4.0) + i, ), calls=3, program=lambda: dace.program(_persistent_in_object))
def persistent_array_in_object(A):
    return Box(A * 2)


@probe('integ.persistent',
       lambda i: (np.arange(4.0) + i, ),
       calls=3,
       program=lambda: dace.program(_persistent_in_dictionary))
def persistent_array_in_dictionary(A):
    B = A * 2
    return {'whole': B, 'parts': [B[1:3]]}


@probe('integ.persistent',
       lambda i: (np.arange(4.0) + i, ),
       calls=3,
       reset=_reset,
       state=_kept,
       program=lambda: dace.program(_persistent_kept))
def persistent_array_kept(A):
    keep(A * 2)
    return A + 1


# --------------------------------------------------------------------------- A6: arguments that a loop rebinds


@probe('integ.numbers', lambda i: (np.arange(6.0) + 1, 2 + i % 2), calls=1)
def rebound_argument_in_empty_loop(A, n: dace.int64):
    x = A
    for i in range(n - 2):
        x = x + 1
    x[0] = 7
    return x


@probe('integ.numbers', lambda i: (np.arange(6.0) + 1, i), calls=3)
def rebound_parameter_in_loop(A, n: dace.int64):
    for i in range(n):
        A = A + 1
    A[0] = 7
    return A


# ---------------------------------------------------------------------------------------- B2, B3: loop variables


@probe('integ.loops', A4, reset=_reset, state=_seen)
def callback_assigns_variable_of_empty_loop(A):
    for i in range(3):
        pass
    try:
        i = int(note_and_add(A)[0])
    except ValueError:
        pass
    return A + 1


@probe('integ.loops', A4, reset=_reset, state=_seen)
def callback_reads_variable_of_empty_loop(A):
    for i in range(3):
        x = A[i]
    note(i)
    return A + 1


@probe('integ.loops', A4, reset=_reset, state=_seen)
def loop_variable_in_later_callback(A):
    b = A * 2
    x = 0.0
    z = 0.0
    for i in range(2):
        x = b[1]
    else:
        z, x = two(x)
    t = (A[0] * x, np.zeros(3) + tick(i))
    return t


def two(x):
    SEEN.append(float(x))
    return x, x + 1


def tick(x):
    SEEN.append(float(x))
    return x + 0.5


# Found with the previous ones: loops over lists were unrolled although they contain ``break`` or ``continue``


@probe('integ.loops', A4)
def break_in_loop_over_list(A):
    for j in range(3):
        for x in [A[1], 4.0]:
            if x > 3:
                break
            A[0] += 1
        A[2] += 1
    return A


@probe('integ.loops', A4)
def continue_and_else_in_loop_over_list(A):
    for i in (1, 2, 3):
        if i == 2:
            continue
        A[i] += 1
    else:
        A[0] = 9
    return A


# ----------------------------------------------------------------------------------------------- B4: isolated nodes


@probe('integ.unused', lambda i: (np.arange(4.0) + 1, i), calls=2)
def unused_results_in_branch(A, n: dace.int64):
    b = A * 3
    a = A
    c = A + 2
    if n > 0:
        a, c = a + c, a * b[1]
    return a


# -------------------------------------------------------------------------------------------------- B5: C++ names


@probe('integ.names', lambda: (np.arange(4.0), 3))
def parameters_named_like_keywords(double, int: dace.int64):
    return double * int


@probe('integ.names', lambda: (np.arange(4.0), ))
def modified_parameter_named_like_keyword(register):
    register[1:] = register[:-1] * 2
    return register + 1


# ----------------------------------------------------------------------------------- B6: sizes of nested programs


@dace.program(inline=False)
def plus_one(A: dace.float64[N]):
    return A + 1


@dace.program(inline=False)
def first_half(A: dace.float64[N]):
    return A[:N // 2] * 2


@probe('integ.nested', lambda: (np.arange(6.0), ))
def nested_program_with_symbolic_result(A):
    return plus_one(A)


@probe('integ.nested', lambda: (np.arange(6.0), ))
def nested_program_with_symbolic_part(A: dace.float64[N]):
    return first_half(A) + plus_one(A[:3] * 2)


# ---------------------------------------------------------------------------------------------------- B7: hints


def describe(x) -> str:
    return 'sum %g' % np.sum(x)


@probe('integ.hints', A4, reset=_reset, state=_seen)
def callback_with_text_hint(A):
    s = describe(A)
    SEEN.append(s)
    return A + 1


@probe('integ.hints', A4)
def callback_with_text_hint_returned(A):
    return describe(A)


# ------------------------------------------------------------------------------------------- Slices outside of arrays


@probe('integ.slices', lambda: (np.arange(10.0), np.zeros(10), 10, 4))
def blocks_with_incomplete_last_block(A, B, n, k):
    for i in range(0, n, k):
        B[i:i + k] = A[i:i + k] * 2
    return B


@probe('integ.slices', lambda: (np.arange(10.0), np.zeros(10), 10, 4))
def blocks_with_minimum(A, B, n, k):
    for i in range(0, n, k):
        end = min(i + k, n)
        B[i:end] = A[i:end] * 2
    return B
