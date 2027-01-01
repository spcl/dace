# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests that wrong uses of DaCe constructs and options are errors, even if the Python interpreter could run the program or a
function that it calls instead.
"""

import warnings

import numpy as np
import pytest

import dace
from dace.codegen.exceptions import CompilationError
from dace.frontend.python.common import CallbackNotAllowedError, DaceUsageError

N = dace.symbol("N")
F10 = dace.float64[10]
Pair = dace.struct("Pair", x=dace.float64)


@pytest.fixture(autouse=True)
def allow_fallback():
    with dace.config.set_temporary("frontend", "strict_fallback", value=False):
        yield


# Maps


@dace.program
def map_return(A: F10):
    for i in dace.map[0:10]:
        if A[i] > 5.0:
            return i
    return -1


@dace.program
def map_break(A: F10):
    for i in dace.map[0:10]:
        if A[i] > 5.0:
            break
        A[i] = 1


@dace.program
def map_continue(A: F10):
    for i in dace.map[0:10]:
        if A[i] > 5.0:
            continue
        A[i] = 1


@dace.program
def map_return_in_loop(A: F10):
    for i in dace.map[0:10]:
        for _ in range(3):
            if A[i] > 5.0:
                return i
    return -1


@dace.program
def map_return_in_opaque_statement(A: F10):
    try:
        for i in dace.map[0:10]:
            if A[i] > 5.0:
                return i
    except ValueError:
        pass
    return -1


@dace.program
def mapscope_return(A: F10):
    @dace.mapscope
    def scope(i: _[0:10]):  # noqa: F821
        return A[i]


@dace.program
def map_without_bound(A: F10):
    for i in dace.map[0:]:
        A[i] = 1


@dace.program
def map_function_without_range(A: F10):
    @dace.map
    def scope(i):
        out >> A[i]  # noqa: F821
        out = 1  # noqa: F841


@dace.program
def mapscope_without_range(A: F10):
    @dace.mapscope
    def scope(i):
        A[i] = 1


# Streams and consume scopes


@dace.program
def consume_break(A: F10):
    S = dace.define_stream(dace.float64, 10)
    for element, pe in dace.consume(S, 4):
        if element > 2:
            break


@dace.program
def consume_else(A: F10):
    S = dace.define_stream(dace.float64, 10)
    for element, pe in dace.consume(S, 4):
        A[pe] = element
    else:
        A[0] = 1


@dace.program
def consume_one_target(A: F10):
    S = dace.define_stream(dace.float64, 10)
    for element in dace.consume(S, 4):
        A[0] = element


@dace.program
def consume_target_not_a_name(A: F10):
    S = dace.define_stream(dace.float64, 10)
    for A[0], pe in dace.consume(S, 4):
        pass


@dace.program
def consume_array(A: F10):
    for element, pe in dace.consume(A, 4):
        A[pe] = element


@dace.program
def consume_function_without_stream(A: F10):
    @dace.consumescope
    def scope(element, pe):
        A[pe] = element


@dace.program
def stream_pop_count(A: F10):
    S = dace.define_stream(dace.float64, 10)
    A[:] = S.pop(A)


# Tasklets and memlets


@dace.program
def tasklet_symbol_target(A: dace.float64[N]):
    with dace.tasklet:
        a << A[0]  # noqa: F821
        b = a  # noqa: F821, F841
        b >> N


@dace.program
def tasklet_assigns_symbol(A: dace.float64[N]):
    with dace.tasklet:
        b >> A[0]  # noqa: F821
        N = 5  # noqa: F841
        b = 1.0  # noqa: F841


@dace.program
def tasklet_reads_container(A: F10):
    with dace.tasklet:
        b >> A[0]  # noqa: F821
        b = A[1]  # noqa: F841


array_callback = dace.symbol("array_callback", dace.callback(dace.float64[5]))


@dace.program
def tasklet_calls_array_function(A: F10):
    with dace.tasklet:
        b >> A[0]  # noqa: F821
        c = array_callback()
        b = c[0]  # noqa: F841


@dace.program
def tasklet_duplicate_connector(A: F10):
    with dace.tasklet:
        a << A[0]  # noqa: F821
        a << A[1]  # noqa: F821
        b >> A[2]  # noqa: F821
        b = a  # noqa: F821, F841


@dace.program
def tasklet_two_codes(A: F10):
    with dace.tasklet:
        b >> A[0]  # noqa: F821
        "b = 1;"
        "b = 2;"


@dace.program
def tasklet_language(A: F10):
    with dace.tasklet("NoLanguage"):
        b >> A[0]  # noqa: F821
        "b = 1;"


@dace.program
def memlet_volume(A: F10):
    with dace.tasklet:
        b >> A(1, 2, 3, 4)[0]  # noqa: F821
        b = 1  # noqa: F841


@dace.program
def memlet_local_variables(A: F10):
    with dace.tasklet:
        b >> c  # noqa: F821
        b = 1  # noqa: F841


@dace.program
def memlet_two_containers(A: F10):
    with dace.tasklet:
        A[0] >> A[1]


# Compile-time values


@dace.program
def assigns_compiletime(A: F10, n: dace.compiletime):
    n += 1
    A[0] = n


@dace.program
def unroll_break(A: F10):
    for i in dace.unroll(range(3)):
        if A[i] > 1:
            break


@dace.program
def inline_runtime(A: F10):
    A[0] = dace.inline(A[1])


@dace.program
def inline_without_argument(A: F10):
    A[0] = dace.inline()


@dace.always_inline
def identity(x):
    return x


@dace.always_inline
def create_object():
    return object()


@dace.program
def always_inline_runtime(A: F10):
    A[0] = identity(A[1])


@dace.program
def always_inline_object(A: F10):
    A[0] = create_object()


@dace.program
def struct_fields(A: F10):
    pair = Pair(y=1.0)
    A[0] = pair.y


@dace.program
def invalid_reduction(A: F10):
    dace.reduce(lambda a: a, A, A[0:1])


@dace.program
def invalid_atomic(A: F10):
    dace.atomic.custom(3, A, 0, 1)


USAGE_ERRORS = [
    (map_return, "A map cannot be left with a return statement. Use a loop instead"),
    (map_break, '"break" is not allowed inside a dace.map'),
    (map_continue, '"continue" is not allowed inside a dace.map'),
    (map_return_in_loop, "A map cannot be left"),
    (map_return_in_opaque_statement, "A map cannot be left"),
    (mapscope_return, "A map cannot be left"),
    (map_without_bound, "require an upper bound"),
    (map_function_without_range, "do not match its parameters"),
    (mapscope_without_range, "do not match its parameters"),
    (consume_break, '"break" is not allowed inside a dace.consume'),
    (consume_else, "cannot have an else clause"),
    (consume_one_target, "for x, pe in"),
    (consume_target_not_a_name, "must be names"),
    (consume_array, "requires a stream"),
    (consume_function_without_stream, "requires two parameters"),
    (stream_pop_count, "constant or symbolic element count"),
    (tasklet_symbol_target, "Symbolic variables cannot be used"),
    (tasklet_assigns_symbol, "Cannot store into symbol"),
    (tasklet_reads_container, "is a data container and cannot be accessed directly"),
    (tasklet_calls_array_function, "callbacks that return arrays"),
    (tasklet_duplicate_connector, "is already a tasklet input or output"),
    (tasklet_two_codes, "more than one intrinsic implementation"),
    (tasklet_language, "Unknown tasklet language"),
    (memlet_volume, "Number of accesses in memlet"),
    (memlet_local_variables, "cannot both be local variables"),
    (memlet_two_containers, "connects a container to a local variable"),
    (unroll_break, "Cannot unroll loop"),
    (inline_runtime, "Cannot inline expression"),
    (inline_without_argument, "must be called with one argument"),
    (always_inline_runtime, "Cannot evaluate the call"),
    (always_inline_object, "cannot be inlined"),
    (struct_fields, "Mismatch in fields"),
    (invalid_reduction, "two positional parameters"),
    (invalid_atomic, "lambda of two arguments"),
]


@pytest.mark.parametrize("program,message", USAGE_ERRORS, ids=lambda each: getattr(each, "name", ""))
def test_usage_error(program, message):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(DaceUsageError) as raised:
            program(np.ones(10))
        assert message in str(raised.value)


@pytest.mark.parametrize("program,message", USAGE_ERRORS, ids=lambda each: getattr(each, "name", ""))
def test_usage_error_in_callee(program, message):
    """The error of a called program does not turn the call into a callback."""

    @dace.program
    def middle(A: F10):
        program(A)

    @dace.program
    def caller(A: F10):
        middle(A)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(DaceUsageError) as raised:
            caller(np.ones(10))
        assert message in str(raised.value)


def test_assigns_compiletime():
    with pytest.raises(DaceUsageError, match="compile-time constant"):
        assigns_compiletime(np.ones(10), 3)


def test_compiletime_changed_by_callee():

    class Model:
        def __init__(self):
            self.size: dace.compiletime = 1

        def change(self):
            self.size = 2

        @dace.method
        def run(self, A: F10):
            self.change()
            A[0] = self.size

    with pytest.raises(DaceUsageError, match="declared as constant"):
        Model().run(np.ones(10))


class Limits:
    def __init__(self):
        self.count = 2

    def change(self):
        self.count = 3

    @dace.method
    def run(self, A: F10):
        self.change()
        for i in dace.unroll(range(self.count)):
            A[i] = 5


def test_unroll_of_changed_value():
    with pytest.raises(DaceUsageError, match="after a function call that changes it"):
        Limits().run(np.ones(10))


def test_argument_too_small():

    @dace.program
    def callee(A: F10):
        A[9] = 1

    @dace.program
    def caller(A: dace.float64[5]):
        callee(A)

    with pytest.raises(DaceUsageError, match="declared with 10 elements"):
        caller(np.ones(5))


def test_inconsistent_symbols():

    @dace.program
    def program(A: dace.float64[N], B: dace.float64[N]):
        A[:] = B

    with pytest.raises(DaceUsageError, match="Cannot infer values for symbols") as raised:
        program(np.ones(3), np.ones(4))
    assert isinstance(raised.value, ValueError)


def _opaque(a):
    return str(a)


def test_no_callbacks():

    @dace.program(no_callbacks=True)
    def nested(A: F10):
        text = _opaque(A)  # noqa: F841

    @dace.program
    def caller(A: F10):
        nested(A)

    for program in (nested, caller):
        with pytest.raises(CallbackNotAllowedError, match="no_callbacks=True") as raised:
            program(np.ones(10))
        assert isinstance(raised.value, DaceUsageError)


def test_typed_callbacks_only():

    @dace.program
    def program(A: F10):
        text = _opaque(A)  # noqa: F841

    with dace.config.set_temporary("frontend", "typed_callbacks_only", value=True):
        with pytest.raises(DaceUsageError, match="Cannot infer return type"):
            program(np.ones(10))


def test_compile_failure_falls_back(monkeypatch):

    @dace.program
    def program(A: F10):
        A[0] += 1
        return A[0]

    def fail(*args, **kwargs):
        raise CompilationError("Compiler failure")

    monkeypatch.setattr(dace.SDFG, "compile", fail)
    with pytest.warns(UserWarning, match="runs the entire program(.|\n)*Compiler failure"):
        assert program(np.ones(10)) == 2


def test_cpp_keyword_as_argument():
    """The name of the argument is a keyword in C++, which is not a wrong use of DaCe, and does not need a fallback."""

    @dace.program
    def program(double: F10):
        double[2] = double[0] * double[1] + 1
        return double[2]

    with dace.config.set_temporary("optimizer", "automatic_simplification", value=False):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert program(np.ones(10)) == 2


if __name__ == "__main__":
    pytest.main([__file__])
