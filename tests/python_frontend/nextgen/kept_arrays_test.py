# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Arrays that functions in Python may keep: the results are the same as in Python, a ``KeptArrayWarning`` reports what this
costs, and there are three ways to declare that a function does not keep its arguments.
"""

import ast
import gc
import inspect
import warnings

import numpy as np
import pytest

import dace
from dace import readonly
from dace.frontend.python.common import KeptArrayWarning

KEPT = []
LOG = []


def in_python(function):
    """A decorator that DaCe does not know, so that the function runs in Python."""
    return function


@in_python
def keep(array):
    KEPT.append(array)


@in_python
def log(array, tag=None):
    LOG.append((float(np.sum(array)), tag))


@in_python
def increment(array) -> dace.float64[4]:
    return array + 1


@in_python
def total(array) -> float:
    return float(np.sum(array))


@pytest.fixture(params=[True, False], ids=["regions", "nested_sdfgs"], autouse=True)
def function_call_regions(request):
    with dace.config.set_temporary("frontend", "function_call_regions", value=request.param):
        yield request.param


def call(program, argument):
    """The result, the argument, and the kept arrays afterwards, and the warnings."""
    KEPT.clear()
    LOG.clear()
    argument = argument.copy()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = program(argument)
    gc.collect()
    junk = [np.full(argument.size, 7.0) for _ in range(20)]  # Uses the memory of arrays that do not exist anymore
    arrays = [np.copy(each) for each in KEPT]
    del junk
    return None if result is None else np.squeeze(result), argument, arrays, list(LOG), caught


def unmark():
    """Removes the attribute that ``dace.readonly`` sets if Python itself runs it."""
    for each in (log, total):
        vars(each).clear()


def compare(function, argument=None):
    """
    Compares a function with CPython.

    :return: The messages of the warnings about kept arrays, and whether a loop runs in Python.
    """
    argument = np.arange(4.0) + 2.5 if argument is None else argument
    expected, program = call(function, argument), dace.program(function)
    unmark()
    with dace.config.set_temporary("frontend", "strict_fallback", value=True):
        results = [call(program, argument) for _ in range(2)]
    for result in results:
        np.testing.assert_equal(result[:4], expected[:4])
    assert not any("uninitialized" in str(each.message) for each in results[0][4])
    kept = [str(each.message) for each in results[0][4] if each.category is KeptArrayWarning]
    return kept, any("[loop-stability]" in str(each.message) for each in results[0][4])


def line_of(function, code):
    """The line of a statement in a function."""
    lines, start = inspect.getsourcelines(function)
    return start + next(i for i, line in enumerate(lines) if line.strip().startswith(code))


# Loops


def new_array_in_loop(A):
    for i in range(3):
        B = A + i
        keep(B)


def existing_array_in_loop(A):
    B = A * 0
    for i in range(3):
        B = A + i
        keep(B)
    return B


def value_of_previous_iteration(A):
    x = A * 1.0
    for i in range(3):
        keep(x)
        x = x + 0.5
    return x


def expression_in_loop(A):
    for i in range(3):
        keep(A + i)


def while_loop(A):
    i = 0
    while i < 3:
        B = A + i
        keep(B)
        i += 1


def result_in_loop(A):
    for i in range(3):
        y = increment(A)
        y[0] = i
        keep(y)


@dace.program
def _keeps_local_array(A, i):
    B = A + i
    keep(B)
    B[0] = 9


def called_program_in_loop(A):
    for i in range(3):
        _keeps_local_array(A, i)


@dace.program
def _keeps_argument(X):
    keep(X)


def argument_of_called_program_in_loop(A):
    for i in range(3):
        B = A + i
        _keeps_argument(B)


@pytest.mark.parametrize(
    "function",
    [
        new_array_in_loop,
        existing_array_in_loop,
        value_of_previous_iteration,
        expression_in_loop,
        while_loop,
        result_in_loop,
        called_program_in_loop,
        argument_of_called_program_in_loop,
    ],
)
def test_loop_runs_in_python(function):
    messages, runs_in_python = compare(function)
    assert runs_in_python
    line = line_of(function, "while" if function is while_loop else "for")
    text = f"the whole loop at line {line} runs in the Python interpreter, because each iteration creates a new array"
    assert sum(text in message for message in messages) == 1


def outer_loop(A):
    """Only the inner loop runs in Python."""
    for t in range(2):
        for i in range(3):
            B = A + i
            keep(B)
        A[0] = t


def test_only_inner_loop_runs_in_python():
    messages, _ = compare(outer_loop)
    assert len(messages) == 1 and f"loop at line {line_of(outer_loop, 'for i')} " in messages[0]


def in_place(A):
    x = A * 1.0
    for i in range(3):
        keep(x)
        x += 0.5
        x[i] = 7
    return x


def changing_size(A):
    for i in range(3):
        B = A[: i + 1] * 2
        keep(B)


def array_of_map_iteration(A):
    for t in range(2):
        for i in dace.map[0:1]:
            local = np.full(5, 1.0 * i + t)
            keep(local)


@pytest.mark.parametrize("function", [in_place, changing_size, array_of_map_iteration])
def test_loop_is_compiled(function):
    """Changes in place affect the kept array as well, and some arrays have memory of their own in each iteration."""
    messages, runs_in_python = compare(function)
    assert not runs_in_python and len(messages) == 1


# Other consequences


def fused_calls(A):
    y = A * 1.0
    y = increment(y)
    keep(y)
    y += 1


def test_result_that_the_next_function_keeps():
    """Python must see the array of the program, and not the object that the first function returned."""
    messages, _ = compare(fused_calls)
    message = next(each for each in messages if 'function "keep"' in each)
    assert 'the call is not combined with the one that computes "y"' in message
    with dace.config.set_temporary("frontend", "dont_fuse_callbacks", value=True):
        messages, _ = compare(fused_calls)
    assert not any("not combined" in each for each in messages)


def last_element(A):
    B = A * 2
    keep(B)
    B[0] = 5
    return 1


def last_loop(A):
    B = A * 2
    keep(B)
    for i in range(3):
        B[i] = i


def last_update(A):
    B = A * 2
    keep(B[1:3])
    B += 1
    return 1


def last_view(A):
    B = np.zeros(4)
    keep(B)
    B[:] = A
    C = B[1:]
    C[0] = 7


def before_return(A):
    B = A * 2
    keep(B)
    if A[0] > 1:
        B[1] = 77
        return 1
    B[2] = 55
    return 2


def before_break(A):
    for i in range(3):
        B = A * 2
        if i == 1:
            dace.readonly(log)(B)
            break
    keep(B)
    for i in range(3):
        B[i] = 0
        if i == 1:
            break


def in_branch(A):
    if A[0] > 1:
        B = A * 2
        keep(B)
        B[3] = 1


@pytest.mark.parametrize("simplify", [True, False])
@pytest.mark.parametrize(
    "function", [last_element, last_loop, last_update, last_view, before_return, before_break, in_branch]
)
def test_last_changes(function, simplify):
    """Simplification must not remove changes that only Python sees."""
    with dace.config.set_temporary("optimizer", "automatic_simplification", value=simplify):
        messages, _ = compare(function)
    array = "B[1:3]" if function is last_update else "B"
    assert f'later changes of "{array}" are always computed, even if the program does not use them' in "".join(messages)


def test_last_changes_before_exception():
    @dace.program
    def program(A: dace.float64[4]):
        B = A * 2
        keep(B)
        B[1] = 77
        if A[0] > 1:
            raise ValueError("large")

    KEPT.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="large"):
            program(np.arange(4.0) + 2)
    assert KEPT[0].tolist() == [4, 77, 8, 10]


def new_value(A):
    x = A * 1.0
    keep(x)
    x = x + 1
    return x


def test_new_array():
    messages, _ = compare(new_value)
    line = line_of(new_value, "x = x + 1")
    assert len(messages) == 1
    assert f'the new value of "x" at line {line} needs another array' in messages[0]
    assert 'the memory of "x" stays allocated for as long as Python refers to it' in messages[0]


def copy_before_loop(A):
    x = A * 1.0
    keep(x)
    for i in range(3):
        x = x + 1
    return x


def test_copy_before_loop():
    messages, runs_in_python = compare(copy_before_loop)
    assert len(messages) == 1 and not runs_in_python
    assert f'"x" is copied before the loop at line {line_of(copy_before_loop, "for")}' in messages[0]


@in_python
def change_kept():
    if KEPT:
        KEPT[0][1] = 50


def changed_by_other_function(A):
    x = A * 3
    keep(x)
    for i in range(2):
        change_kept()
        x = A + x
    return x


def test_loop_with_function_that_may_change_array():
    messages, runs_in_python = compare(changed_by_other_function)
    assert len(messages) == 1 and runs_in_python
    line = line_of(changed_by_other_function, "for")
    assert f"the whole loop at line {line} runs in the Python interpreter, because a function in it may" in messages[0]


def separate_calls(A):
    x = A * 3
    keep(x)
    A[0] = x[0] + 1
    change_kept()
    return x[1]


def test_access_by_other_functions():
    messages, _ = compare(separate_calls)
    assert len(messages) == 1
    assert 'all other functions in Python can access "x" as well' in messages[0]
    assert "frontend.conservative_callbacks" in messages[0]


def list_in_loop(A):
    values = []
    for i in range(3):
        B = A + i
        values.append(B)
    return values[0][0] + values[2][0]


def test_list_in_loop():
    """No declaration helps if the program itself stores the array."""
    messages, _ = compare(list_in_loop)
    assert len(messages) == 1
    assert messages[0].startswith('Performance warning: Python may keep the array "B", which DaCe manages')
    assert "readonly" not in messages[0] and "store the values in an array" in messages[0]


# The warning


def test_message():
    line = line_of(new_array_in_loop, "for")
    messages, _ = compare(new_array_in_loop)
    assert messages == [
        'Performance warning: The function "keep" may keep the array "B", which DaCe manages\n'
        f'  in File "{__file__}", line {line + 2}\n'
        "  code: keep(B)\n"
        "Consequences:\n"
        f"  - the whole loop at line {line} runs in the Python interpreter, because each iteration creates a new array "
        'for "B", and Python may still use the previous one\n'
        'If "keep" neither modifies nor keeps its arguments, avoid this as follows:\n'
        "  1. Place the decorator @dace.readonly on the function, if you can change it.\n"
        "  2. Otherwise, write dace.readonly(keep)(...) instead of keep(...) in the program.\n"
        '  3. If no function in Python keeps an array, set the configuration entry "frontend.callbacks_may_keep_arrays" '
        "to False."
    ]


@pytest.mark.parametrize("strict", [True, False])
def test_warning_as_error(strict):
    """No fallback hides the error, also in the second call."""
    program = dace.program(new_value)
    with dace.config.set_temporary("frontend", "strict_fallback", value=strict), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.simplefilter("error", KeptArrayWarning)
        for _ in range(2):
            with pytest.raises(KeptArrayWarning, match='function "keep"'):
                program(np.arange(4.0))


def test_one_warning_after_late_failure(monkeypatch):
    """A program that is converted again after code generation failed does not repeat the warning."""
    from dace.frontend.python.nextgen import late_failures

    program, parsed = dace.program(new_value), []
    original = program._schedule_tree_from_closure

    def fail_once(*args, **kwargs):
        parsed.append(original(*args, **kwargs))
        if len(parsed) == 1:
            raise RuntimeError("late failure")
        return parsed[-1]

    monkeypatch.setattr(program, "_schedule_tree_from_closure", fail_once)
    monkeypatch.setattr(late_failures, "responsible_statement", lambda *_: ("file", 1, 0, 1, 0))
    with dace.config.set_temporary("frontend", "strict_fallback", value=False):
        caught = call(program, np.arange(4.0))[4]
    assert len(parsed) == 2
    assert sum(each.category is KeptArrayWarning for each in caught) == 1


@dace.program
def _keeps_in_loop(A):
    for i in range(3):
        B = A + i
        keep(B)


def calls_loop(A):
    _keeps_in_loop(A)


@pytest.mark.parametrize("function", [new_array_in_loop, calls_loop])
def test_callback_for_loop_is_impossible(function, function_call_regions, monkeypatch):
    """The function that contains the loop runs in Python, or the entire program."""
    from dace.frontend.python.nextgen.common import UnsupportedFeatureError
    from dace.frontend.python.nextgen.lowering.rules import callbacks

    if function is calls_loop and not function_call_regions:
        pytest.skip("Errors in nested SDFGs always lead to the last level")
    lower_opaque = callbacks.lower_opaque

    def fail(statement, state):
        if isinstance(statement.original, ast.For):
            raise UnsupportedFeatureError("not possible", node=statement)
        lower_opaque(statement, state)

    monkeypatch.setattr(callbacks, "lower_opaque", fail)
    with dace.config.set_temporary("frontend", "strict_fallback", value=False):
        result = call(dace.program(function), np.arange(4.0))
    np.testing.assert_equal(result[2], [np.arange(4.0) + i for i in range(3)])
    messages = [str(each.message) for each in result[4] if each.category is KeptArrayWarning]
    consequence = "the whole program runs in the Python interpreter"
    if function is calls_loop:
        line = line_of(calls_loop, "_keeps_in_loop(A)")
        consequence = f"the whole function that line {line} calls runs in the Python interpreter"
    assert len(messages) == 1 and consequence in messages[0] and "the whole loop" not in messages[0]


# Declarations


def inline(A):
    for i in range(3):
        B = A + i
        dace.readonly(log)(B, tag=i)


def imported_name(A):
    for i in range(3):
        B = A + i
        readonly(log)(B)


def in_expression(A):
    result = 0.0
    for i in range(3):
        B = A + i
        result = result + dace.readonly(total)(B) * 2
    return result


@dace.program
def _logs_argument(B):
    dace.readonly(log)(B)


def in_called_program(A):
    for i in range(3):
        B = A + i
        _logs_argument(B)


def in_statement_that_runs_in_python(A):
    for i in range(3):
        B = A + i
        try:
            dace.readonly(log)(B)
        finally:
            pass


def before_new_value(A):
    x = A * 1.0
    dace.readonly(log)(x)
    x = x + 1
    dace.readonly(log)(x)
    return x


@pytest.mark.parametrize(
    "function",
    [inline, imported_name, in_expression, in_called_program, in_statement_that_runs_in_python, before_new_value],
)
def test_declaration_of_one_call(function):
    messages, runs_in_python = compare(function)
    assert not messages and not runs_in_python
    assert not vars(log) and not vars(total)


def mixed_calls(A):
    for i in range(3):
        B = A + i
        dace.readonly(log)(B)
        keep(B)


def test_declaration_does_not_apply_to_other_calls():
    messages, runs_in_python = compare(mixed_calls)
    assert len(messages) == 1 and runs_in_python


def test_builtin_function():
    """Functions that do not support attributes, in the program and outside."""
    append = dace.readonly(LOG.append)
    assert append is not LOG.append and append.__name__ == "append"

    def function(A):
        for i in range(3):
            B = A + i
            append(B[1])
            dace.readonly(LOG.append)(B[0])
            dace.readonly(LOG.__contains__)(1)

    messages, runs_in_python = compare(function)
    assert not messages and not runs_in_python and len(LOG) == 6


def test_decorated_function():
    @dace.readonly
    @in_python
    def look(array):
        LOG.append(float(array[0]))

    def function(A):
        for i in range(3):
            B = A + i
            look(B)

    assert dace.readonly(look) is look
    messages, runs_in_python = compare(function)
    assert not messages and not runs_in_python


def log_in_loop(A):
    x = A * 1.0
    log(x)
    for i in range(3):
        log(x)
        x = x + 0.5
    return x


def test_configuration_entry():
    """The entry is a part of the key of cached programs."""
    program = dace.program(log_in_loop)
    results = []
    for may_keep in (True, False):
        with dace.config.set_temporary("frontend", "callbacks_may_keep_arrays", value=may_keep):
            results.append(call(program, np.arange(4.0)))
    kept = [[each for each in result[4] if each.category is KeptArrayWarning] for result in results]
    assert kept[0] and not kept[1]
    assert not any("[loop-stability]" in str(each.message) for each in results[1][4])
    np.testing.assert_equal(results[0][:4], results[1][:4])


# Automatic optimization


def kept_sum(A):
    B = A + 1.0
    keep(B)


def test_kept_array_is_not_persistent():
    """The next call would overwrite a kept array if automatic optimization allocated it once for all calls."""
    program = dace.program(auto_optimize=True)(kept_sum)
    KEPT.clear()
    for offset in (0.0, 10.0):
        program(np.arange(4.0) + offset)
    np.testing.assert_equal(KEPT, [np.arange(4.0) + 1.0, np.arange(4.0) + 11.0])


def test_array_of_removed_map():
    """Every iteration keeps an array of its own if automatic optimization removes the map around it."""
    program = dace.program(auto_optimize=True)(array_of_map_iteration)
    KEPT.clear()
    program(np.arange(4.0))
    np.testing.assert_equal(KEPT, [np.full(5, 0.0), np.full(5, 1.0)])


if __name__ == "__main__":
    pytest.main([__file__])
