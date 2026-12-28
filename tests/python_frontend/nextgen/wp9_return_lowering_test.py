# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Programs whose ``return`` statements do not agree on one type and shape, or that return Python objects. Every program is
compared with the same function in the Python interpreter.
"""

import copy
import json
from typing import Any

import numpy as np
import pytest

import dace
from dace.sdfg import SDFG
from dace.sdfg.analysis.schedule_tree import treenodes as tn


class Particle:
    def __init__(self, x):
        self.x = x
        self.table = {"x": x}


def make_particle(x):
    return Particle(x)


def identity(x):
    return x


def none_or_array(a, n: dace.int64):
    if n > 3:
        return None
    return a + 1


def bare_return(a, n: dace.int64):
    if n > 3:
        return
    return a + 1


def missing_return(a, n: dace.int64):
    if n > 3:
        return a * 2


def missing_return_with_hint(a, n: dace.int64) -> dace.float64:
    if n > 3:
        return a[0]


def missing_return_after_loop(a, n: dace.int64):
    for i in range(5):
        if a[i] > n:
            return i


def none_variable(a, n: dace.int64):
    result = None
    if n > 3:
        result = a
    return result


def always_none(a, n: dace.int64):
    result = None
    if n > 3:
        return None
    return result


def different_shapes(a, n: dace.int64):
    if n > 3:
        return a[0:2]
    return a


def different_types(a, n: dace.int64):
    if n > 3:
        return np.arange(8)
    return a


def text_or_array(a, n: dace.int64):
    if n > 3:
        return "text"
    return a


def different_lengths(a, n: dace.int64):
    if n > 3:
        return a[0], a
    return a[0], a, n


def list_or_tuple(a, n: dace.int64):
    if n > 3:
        return [a[0], a[1]]
    return a[0], a[1]


def one_element_differs(a, n: dace.int64):
    if n > 3:
        return a[0], a
    return a[1], None


def nested_sequences(a, n: dace.int64):
    return a[0], (a[1], None), [a, "x"], a.shape


def attribute_of_object(a, n: dace.int64):
    particle = make_particle(n)
    return particle.x


def mixed_tuple(a, n: dace.int64):
    particle = make_particle(n)
    return a * 2, particle.x, n, particle.table


def object_on_one_path(a, n: dace.int64):
    if n > 3:
        return a[0]
    return make_particle(n).x


def object_with_hint(a, n: dace.int64) -> dace.float64:
    return Particle(identity(a[0])).x


def boolean_mask(a, n: dace.int64):
    return a[a > n]


def boolean_mask_variable(a, n: dace.int64):
    selected = a[a > n]
    return selected * 2, a[:2], n


def runtime_size(a, n: dace.int64):
    b = np.zeros((int(a[1]) + 1,))
    b[0] = n
    return b


def dictionary_with_local_arrays(a, n: dace.int64):
    b = np.zeros(300)
    b[:] = n
    c = b.T
    return {"b": b, "nested": [c, (b, 1)]}


def slice_of_local_array(a, n: dace.int64):
    b = np.zeros(300)
    b[:] = n
    if n > 3:
        return b
    return b[2:200]


def return_in_try(a, n: dace.int64):
    try:
        if n > 3:
            return a[0] * 2.0
    finally:
        pass
    return 0.0


def return_in_try_with_hint(a, n: dace.int64) -> dace.float64:
    try:
        if n > 3:
            return a[0] * 2.0
    finally:
        pass
    return 0.0


def return_only_in_try_with_hint(a, n: dace.int64) -> dace.float64:
    try:
        if n > 3:
            return a[0] * 2.0
    finally:
        pass


def return_in_every_part_of_try(a, n: dace.int64):
    try:
        return int(a[0]) // int(n - 7), n
    except ZeroDivisionError:
        return a[1], n


def break_or_return_in_try(a, n: dace.int64):
    for i in range(5):
        try:
            if a[i] > n:
                break
            return i
        finally:
            pass
    return a


def return_in_with(a, n: dace.int64):
    with np.errstate(all="ignore"):
        return a / (n - 7), n


def return_tuple_in_try(a, n: dace.int64):
    try:
        if n > 3:
            return a[0] * 2.0, 1
    finally:
        pass
    return 0.0, 2


def return_tuple_in_try_with_hint(a, n: dace.int64) -> (dace.float64, dace.int64):
    try:
        if n > 3:
            return a[0] * 2.0, 1
    finally:
        pass
    return 0.0, 2


def attributes_of_numpy_types(a, n: dace.int64):
    return (a + 1).dtype.name, a.dtype.kind, a.astype(np.float32).dtype.itemsize, a.sum().dtype.name


@dace.program
def callee_shapes(a, n):
    if n > 3:
        return a[0:2]
    return a


@dace.program
def callee_none(a, n):
    if n > 3:
        return None
    return a + 1


@dace.program
def callee_only_none(a, n):
    a[0] = n
    return None


@dace.program
def callee_object(a, n):
    if n > 3:
        return a[0]
    return make_particle(n).x


@dace.program
def callee_mixed_tuple(a, n):
    return make_particle(n).x, a * 2


def call_with_shapes(a, n: dace.int64):
    result = callee_shapes(a, n)
    return result


def call_with_none(a, n: dace.int64):
    return callee_none(a, n)


def call_with_only_none(a, n: dace.int64):
    result = callee_only_none(a, n)
    return result


def call_with_object(a, n: dace.int64):
    return callee_object(a, n)


def call_with_mixed_tuple(a, n: dace.int64):
    first, second = callee_mixed_tuple(a, n)
    return second, first


FUNCTIONS = [
    none_or_array,
    bare_return,
    missing_return,
    missing_return_with_hint,
    missing_return_after_loop,
    none_variable,
    always_none,
    different_shapes,
    different_types,
    text_or_array,
    different_lengths,
    list_or_tuple,
    one_element_differs,
    nested_sequences,
    attribute_of_object,
    mixed_tuple,
    object_on_one_path,
    object_with_hint,
    boolean_mask,
    boolean_mask_variable,
    runtime_size,
    dictionary_with_local_arrays,
    slice_of_local_array,
    return_in_try,
    return_in_try_with_hint,
    return_only_in_try_with_hint,
    return_in_every_part_of_try,
    break_or_return_in_try,
    return_in_with,
    return_tuple_in_try,
    return_tuple_in_try_with_hint,
    attributes_of_numpy_types,
    call_with_shapes,
    call_with_none,
    call_with_only_none,
    call_with_object,
    call_with_mixed_tuple,
]


def assert_same(expected: Any, result: Any) -> None:
    """Compares two results. Numbers may be arrays with one element, as in all compiled programs."""
    if isinstance(expected, (list, tuple)):
        assert isinstance(result, (list, tuple)) and len(result) == len(expected)
        for pair in zip(expected, result):
            assert_same(*pair)
    elif isinstance(expected, dict):
        assert isinstance(result, dict) and result.keys() == expected.keys()
        for key, value in expected.items():
            assert_same(value, result[key])
    elif expected is None or isinstance(expected, str):
        assert result == expected if isinstance(expected, str) else result is None
    elif np.ndim(expected) == 0:
        assert np.shape(result) in ((), (1,)) and np.all(result == expected)
    else:
        assert np.shape(result) == np.shape(expected)
        np.testing.assert_array_equal(result, expected)
        assert np.asarray(result).dtype == expected.dtype


def callbacks_of(function, *args) -> list[tn.PythonCallbackNode]:
    tree = dace.program(function).to_schedule_tree(*args)
    return [node for node in tree.preorder_traversal() if isinstance(node, tn.PythonCallbackNode)]


@pytest.mark.parametrize("function", FUNCTIONS, ids=lambda function: function.__name__)
def test_same_as_python(function):
    program = dace.program(function)
    results = []
    for n in (2, 7, 2):  # The first result must not change when the program runs again
        arguments = np.arange(5.0) + 1, n
        expected = function(*copy.deepcopy(arguments))
        results.append((expected, program(*copy.deepcopy(arguments))))
        overwritten = [np.full(300, 77.0) for _ in range(50)]  # Reuses memory that the program freed
        assert_same(*results[-1])
        del overwritten
    for expected, result in results:
        assert_same(expected, result)


def test_local_array_in_object_after_loading(tmp_path):
    """The callback that copies the array also exists if the SDFG is loaded from a file."""
    program = dace.program(dictionary_with_local_arrays)
    sdfg = program.to_sdfg(np.ones(5))
    loaded = SDFG.from_json(json.loads(json.dumps(sdfg.to_json())))
    result = loaded(a=np.ones(5), n=4)
    overwritten = [np.full(300, 77.0) for _ in range(50)]
    assert_same(dictionary_with_local_arrays(np.ones(5), 4), result)
    del overwritten


def same_form(a, n: dace.int64):
    if n > 3:
        return a * 2, 1
    b = a + 1
    return b, 2.5


def test_same_form_is_native():
    """Callbacks are only necessary if the ``return`` statements disagree."""
    assert not callbacks_of(same_form, np.ones(5))
    program = dace.program(same_form)
    for n in (2, 7):
        assert_same(same_form(np.ones(5), n), program(np.ones(5), n))


def test_only_the_different_element_is_an_object():
    tree = dace.program(one_element_differs).to_schedule_tree(np.ones(5))
    assert tree.containers["__return_0"].dtype == dace.float64
    assert isinstance(tree.containers["__return_1"].dtype, dace.pyobject)


def test_one_callback_for_each_return():
    assert len(callbacks_of(return_in_every_part_of_try, np.ones(5))) == 1
    assert len(callbacks_of(none_or_array, np.ones(5))) == 1
    assert len(callbacks_of(boolean_mask, np.ones(5))) == 1


if __name__ == "__main__":
    pytest.main([__file__])
