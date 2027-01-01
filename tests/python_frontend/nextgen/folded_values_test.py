# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests for values that change between two calls of a program.

Parsing evaluates global variables, attributes, conditions, loops over lists and imports. The compiled program must not be
used again if one of them has another value. Each program runs with CPython and DaCe: with the initial values, after a
change, and with the initial values again.
"""

import copy
import sys
import types

import numpy as np
import pytest

import dace

SCENARIOS = {}


def scenario(change, reset, arguments=lambda: (np.ones(4),)):
    """
    Adds a program to the tests.

    :param change: Changes the values that the program uses.
    :param reset: Restores the initial values.
    :param arguments: Creates the arguments.
    """

    def decorator(function):
        SCENARIOS[function.__name__] = (function, change, reset, arguments)
        return function

    return decorator


def setg(**values):
    """Creates a function that assigns global variables."""

    def run():
        for name, value in values.items():
            globals()[name] = value if callable(value) else copy.deepcopy(value)

    return run


class Config:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class Other:
    pass


def h1(x):
    return x + 1.0


def h2(x):
    return x + 1000.0


WEIGHTS = [1.0, 2.0]


@scenario(lambda: WEIGHTS.append(3.0), setg(WEIGHTS=[1.0, 2.0]))
def list_grows(A):
    for w in WEIGHTS:
        A *= w


@scenario(setg(WEIGHTS=[1.0]), setg(WEIGHTS=[1.0, 2.0]))
def list_shrinks(A):
    for w in WEIGHTS:
        A += w


D = {"a": 1.0}


@scenario(lambda: D.update(b=5.0), setg(D={"a": 1.0}))
def dict_items(A):
    for k, v in D.items():  # noqa: PERF102
        A += v


@scenario(lambda: D.update(b=5.0), setg(D={"a": 1.0}))
def dict_contains(A):
    if "b" in D:
        A += 1


@scenario(lambda: D.update(a=5.0), setg(D={"a": 1.0}))
def dict_values_changed(A):
    for v in D.values():
        A += v


N = 1


@scenario(setg(N=1.0), setg(N=1), lambda: (np.ones(4, dtype=np.int64),))
def int_to_float(A):
    return A * N


@scenario(setg(SCALE=5.0), setg(SCALE=2.0))
def nested_constant(A):
    return outer_helper(A)


def outer_helper(A):
    return inner_helper(A) + 1


def inner_helper(A):
    return A * SCALE


SCALE = 2.0


@dace.program
def decorated(A):
    A *= SCALE


@scenario(setg(SCALE=5.0), setg(SCALE=2.0))
def nested_decorated(A):
    decorated(A)


@scenario(lambda: WEIGHTS.append(3.0), setg(WEIGHTS=[1.0, 2.0]))
def nested_list(A):
    nl(A)


def nl(A):
    for w in WEIGHTS:
        A *= w


fn = h1


@scenario(setg(fn=h2), setg(fn=h1))
def function_rebound(A):
    return fn(A[1])


@scenario(setg(fn=h2), setg(fn=h1))
def nested_function_rebound(A):
    return callfn(A)


def callfn(A):
    return fn(A[1])


@scenario(setg(fn=np.cos), setg(fn=np.sin))
def ufunc_rebound(A):
    return fn(A)


def c1(x):
    try:
        return float(x[0])
    finally:
        pass


def c2(x):
    try:
        return float(x[0]) + 7
    finally:
        pass


@scenario(setg(fn=c2), setg(fn=c1))
def callback_rebound(A):
    y: dace.float64 = fn(A)
    return y


ARR = np.zeros(4)


@scenario(setg(ARR=np.full(4, 3.0)), setg(ARR=np.zeros(4)))
def array_rebound(A):
    A += ARR


@scenario(setg(ARR=np.full(4, 3.0)), setg(ARR=np.zeros(4)))
def nested_array_rebound(A):
    arrh(A)


def arrh(A):
    A += ARR


ARR2 = ARR


def _same():
    global ARR, ARR2
    ARR = np.zeros(4)
    ARR2 = ARR


@scenario(setg(ARR2=np.full(4, 3.0)), _same)
def alias_arrays_split(A):
    A += ARR + 10 * ARR2


CFG = Config(flag=False, n=1, objs=[Config(v=1.0), Config(v=2.0)], opt=None, name="x")


def _cfg():
    global CFG
    CFG = Config(flag=False, n=1, objs=[Config(v=1.0), Config(v=2.0)], opt=None, name="x")


@scenario(lambda: CFG.objs.append(Config(v=4.0)), _cfg)
def object_list(A):
    for o in CFG.objs:
        A += o.v


def _swapobj():
    CFG.objs = [Config(v=5.0), Config(v=7.0)]


@scenario(_swapobj, _cfg)
def object_list_replaced(A):
    for o in CFG.objs:
        A += o.v


def _elem():
    CFG.objs[0].v = 50.0


@scenario(_elem, _cfg)
def object_list_element_attr(A):
    for o in CFG.objs:
        A += o.v


def _opt():
    CFG.opt = Other()


@scenario(_opt, _cfg)
def none_test(A):
    if CFG.opt is not None:
        A += 1


@scenario(lambda: setattr(CFG, "extra", 1), _cfg)
def hasattr_test(A):
    if hasattr(CFG, "extra"):
        A += 1


@scenario(lambda: setattr(CFG, "n", 1000), _cfg)
def chained_test(A):
    if CFG.n > 2 and CFG.flag is False:
        A += 1


@scenario(lambda: setattr(CFG, "n", 1000), _cfg)
def ifexp(A):
    A += 1 if CFG.n > 2 else 2


def ready():
    try:
        return CFG.flag
    finally:
        pass


@scenario(lambda: setattr(CFG, "flag", True), _cfg)
def callback_condition(A):
    if ready():
        A += 1


def ready2():
    return CFG.flag


@scenario(lambda: setattr(CFG, "flag", True), _cfg)
def helper_condition(A):
    if ready2():
        A += 1


@scenario(lambda: setattr(CFG, "name", "abc"), _cfg)
def fstring(A):
    print(f"name {CFG.name}")


@scenario(lambda: setattr(CFG, "n", 0), _cfg)
def assertion(A):
    assert CFG.n > 0, "bad"
    A += 1


OBJ = Config(v=1.0)


def useobj(o, A):
    try:
        A += o.v
    finally:
        pass


@scenario(setg(OBJ=Config(v=9.0)), setg(OBJ=Config(v=1.0)))
def object_rebound_callback(A):
    useobj(OBJ, A)


def useobj2(o, A):
    A += o.v


@scenario(setg(OBJ=Config(v=9.0)), setg(OBJ=Config(v=1.0)))
def object_rebound_helper(A):
    useobj2(OBJ, A)


@scenario(lambda: setattr(OBJ, "v", 9.0), setg(OBJ=Config(v=1.0)))
def object_attr_helper(A):
    useobj2(OBJ, A)


@scenario(lambda: WEIGHTS.append(3.0), setg(WEIGHTS=[1.0, 2.0]))
def list_to_array(A):
    A += np.sum(np.array(WEIGHTS))


@scenario(lambda: WEIGHTS.append(3.0), setg(WEIGHTS=[1.0, 2.0]))
def list_len(A):
    A += len(WEIGHTS)


T = (1.0, 2.0)


@scenario(setg(T=(1.0, 2.0, 3.0)), setg(T=(1.0, 2.0)))
def comp(A):
    A += sum([t * 2 for t in T])


sys.modules["folded_values_config"] = types.ModuleType("folded_values_config")


def _imp(v):
    def r():
        sys.modules["folded_values_config"].N = v
        sys.modules["folded_values_config"].F = h1 if v == 2.0 else h2
        sys.modules["folded_values_config"].L = [1.0] * int(v)

    return r


_imp(2.0)()


@scenario(_imp(5.0), _imp(2.0))
def import_value(A):
    import folded_values_config

    A *= folded_values_config.N


@scenario(_imp(5.0), _imp(2.0))
def import_from(A):
    from folded_values_config import F
    from folded_values_config import N as M

    A *= M
    A[0] = F(A[1])


@scenario(_imp(5.0), _imp(2.0))
def import_nested(A):
    impn(A)


def impn(A):
    from folded_values_config import L

    for x in L:
        A += x


def _results(program, change, reset, arguments, capsys):
    results = []
    reset()
    for step in (None, change, reset):
        if step is not None:
            step()
        given = arguments()
        capsys.readouterr()
        try:
            result = program(*given)
        except Exception as error:
            results.append(type(error))
            continue
        printed = [line for line in capsys.readouterr().out.splitlines() if line.startswith("name")]
        result = None if result is None else np.asarray(result).squeeze()  # Programs return scalars as arrays
        results.append((result, *given, printed))
    return results


@pytest.mark.parametrize("name", SCENARIOS)
def test_change_between_calls(name, capsys):
    function, *setup = SCENARIOS[name]
    expected = _results(function, *setup, capsys)
    actual = _results(dace.program(function), *setup, capsys)
    for expected_call, actual_call in zip(expected, actual, strict=True):
        if isinstance(expected_call, type):
            assert actual_call is expected_call
            continue
        assert not isinstance(actual_call, type), actual_call
        np.testing.assert_equal(actual_call, expected_call)
        if expected_call[0] is not None:
            assert actual_call[0].dtype == expected_call[0].dtype


def test_option_changes_between_calls():
    @dace.program
    def checked(A: dace.float64[4], n: dace.int64):
        assert n > 100, "too small"
        A += 1

    with dace.config.set_temporary("frontend", "raise_statements", value="ignore_all"):
        checked(np.ones(4), 1)
    with dace.config.set_temporary("frontend", "raise_statements", value="support"):
        with pytest.raises(AssertionError):
            checked(np.ones(4), 1)
    with dace.config.set_temporary("frontend", "raise_statements", value="ignore_all"):
        checked(np.ones(4), 1)


def test_alternating_values_are_compiled_once(monkeypatch):
    """Programs that evaluate different expressions remain in the cache."""
    config = Config(flag=True, first=1.0, second=2.0)

    @dace.program
    def alternating(A: dace.float64[4], settings: dace.compiletime):
        if settings.flag:
            A += settings.first
        else:
            A -= settings.second

    for flag in (True, False):
        config.flag = flag
        alternating(np.ones(4), config)

    def unexpected(*args, **kwargs):
        pytest.fail("Parsed the program again")

    monkeypatch.setattr(alternating, "_parse", unexpected)
    for flag, expected in ((True, 2.0), (False, -1.0), (True, 2.0)):
        config.flag = flag
        A = np.ones(4)
        alternating(A, config)
        assert np.all(A == expected)


def test_conditional_imports():
    def program(A: dace.float64[4], flag: dace.int64):
        if flag > 0:
            from math import sin as function
        else:
            from math import cos as function
        A[0] = function(A[1])

    compiled = dace.program(program)
    for flag in (1, 0, 1):
        expected, actual = np.full(4, 0.5), np.full(4, 0.5)
        program(expected, flag)
        compiled(actual, flag)
        assert np.array_equal(expected, actual)


def test_imports_of_one_package():
    """Two imports that define the same name do not become callbacks."""

    @dace.program(no_callbacks=True)
    def program(A: dace.float64[4]):
        import numpy
        import numpy.linalg

        A[:] = numpy.sin(A)

    A = np.full(4, 0.5)
    program(A)
    assert np.allclose(A, np.sin(0.5))


@dace.program
def _add_one(values: dace.float64[4]):
    return values + 1


@dace.program
def _parameter_named_as_builtin(input: dace.float64[4]):
    return _add_one(input) * 2


def test_parameter_with_the_name_of_a_builtin():
    """A called program passes on a parameter that has the name of a built-in function."""

    @dace.program(no_callbacks=True)
    def program(A: dace.float64[4]):
        return _parameter_named_as_builtin(A)

    A = np.full(4, 0.5)
    for _ in range(2):
        assert np.allclose(program(A), 3.0)


def test_function_of_generated_code_keeps_values():
    """A name without a value in Python is a function of the generated code, which cannot assign any value."""

    def create(offset):
        def program(A: dace.float64[4]):
            return dace.elementwise(lambda x: 1.0 / sqrt(x + offset), A)

        return dace.program(program)

    program = create(0.5)
    assert not program.to_sdfg().callback_mapping
    A = np.random.rand(4)
    assert np.allclose(program(A), 1.0 / np.sqrt(A + 0.5))


def test_member_that_a_library_creates_on_first_use():
    """A module of a library can create its members when they are used. Calling one is a call of the library."""
    members = {"negate": np.negative}
    library = types.ModuleType("dace.members_on_first_use")
    library.__getattr__ = members.__getitem__

    def create(offset):
        def program(A: dace.float64[4]):
            return library.negate(A) + offset

        return dace.program(program)

    program = create(0.5)
    assert not program.to_sdfg().callback_mapping
    A = np.random.rand(4)
    assert np.allclose(program(A), 0.5 - A)


if __name__ == "__main__":
    pytest.main([__file__])
