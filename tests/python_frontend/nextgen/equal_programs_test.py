# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests that methods of objects with equal attributes are only parsed once, and that others are not mixed up."""

from unittest import mock

import numpy as np
import pytest

import dace
from dace.frontend.python import nextgen


@pytest.fixture(autouse=True)
def use_nextgen_frontend():
    with dace.config.set_temporary("frontend", "use_nextgen", value=True):
        yield


def _parsed_programs(program: dace.program, *args) -> tuple[dace.SDFG, list[str]]:
    """Parses a program, and returns the names of the programs for which a schedule tree was created."""
    with mock.patch.object(nextgen, "build_schedule_tree", wraps=nextgen.build_schedule_tree) as build:
        sdfg = program.to_sdfg(*args, simplify=False)
    return sdfg, [call.args[0].rsplit("_", 1)[-1] for call in build.call_args_list]


class Scale:
    def __init__(self, factor, offset=None):
        self.factor = factor
        self.offset = offset

    @dace.method(inline=False)
    def scale(self, values):
        values[:] = values * self.factor

    @dace.method(inline=False)
    def shift(self, values):
        values[:] = values + self.offset


class Both:
    def __init__(self, first: Scale, second: Scale):
        self.first = first
        self.second = second

    @dace.method(inline=False)
    def scale_both(self, a, b):
        self.first.scale(a)
        self.second.scale(b)

    @dace.method(inline=False)
    def shift_both(self, a, b):
        self.first.shift(a)
        self.second.shift(b)


def test_equal_constants_are_parsed_once():
    both = Both(Scale(3), Scale(3))
    a, b = np.ones(5), np.full(5, 2.0)
    _, parsed = _parsed_programs(both.scale_both, a, b)
    assert parsed.count("scale") == 1
    both.scale_both(a, b)
    assert np.all(a == 3) and np.all(b == 6)


@pytest.mark.parametrize("second", (4, 3.0, True))
def test_different_constants(second):
    """Values that compare equal can have different types."""
    both = Both(Scale(3 if second is not True else 1), Scale(second))
    a, b = np.ones(5), np.full(5, 2.0)
    _, parsed = _parsed_programs(both.scale_both, a, b)
    assert parsed.count("scale") == 2
    both.scale_both(a, b)
    assert np.all(a == both.first.factor) and np.all(b == 2 * second)


def test_different_argument_types():
    both = Both(Scale(3), Scale(3))
    a, b = np.ones(5), np.full(6, 2.0)
    _, parsed = _parsed_programs(both.scale_both, a, b)
    assert parsed.count("scale") == 2
    both.scale_both(a, b)
    assert np.all(a == 3) and np.all(b == 6)


def test_different_arrays_of_equal_types():
    both = Both(Scale(1, np.arange(5.0)), Scale(1, np.arange(5.0) * 10))
    a, b = np.ones(5), np.ones(5)
    both.shift_both(a, b)
    assert np.array_equal(a, np.arange(5) + 1) and np.array_equal(b, np.arange(5) * 10 + 1)


def test_same_array_in_two_objects():
    offset = np.arange(5.0)
    both = Both(Scale(1, offset), Scale(1, offset))
    a, b = np.ones(5), np.ones(5)
    both.shift_both(a, b)
    assert np.array_equal(a, offset + 1) and np.array_equal(b, offset + 1)


class Logger:
    def __init__(self):
        self.values = []

    def log(self, value):
        self.values.append(float(value))

    @dace.method(inline=False)
    def record(self, values):
        self.log(values[0])


def test_callbacks_belong_to_their_object():
    first, second = Logger(), Logger()

    @dace.program
    def record_both(a, b):
        first.record(a)
        second.record(b)

    record_both(np.full(3, 1.0), np.full(3, 2.0))
    assert first.values == [1.0] and second.values == [2.0]


class Text:
    def __init__(self, text):
        self.text = text

    @dace.method(inline=False)
    def length(self, values):
        values[0] = len(self.text.split(","))


def test_expressions_in_python_use_their_object():
    first, second = Text("a,b"), Text("a,b,c")

    @dace.program
    def lengths(a, b):
        first.length(a)
        second.length(b)

    a, b = np.zeros(1), np.zeros(1)
    lengths(a, b)
    assert a[0] == 2 and b[0] == 3


def test_modifying_one_copy():
    """Both nested SDFGs are separate, although the program was parsed once."""
    both = Both(Scale(3), Scale(3))
    sdfg, _ = _parsed_programs(both.scale_both, np.ones(5), np.ones(5))
    nested = [each for each in sdfg.all_sdfgs_recursive() if each.name.endswith("_scale")]
    assert len(nested) == 2 and nested[0] is not nested[1]
    nested[0].add_scalar("another", dace.float64, transient=True)
    assert "another" not in nested[1].arrays


if __name__ == "__main__":
    with dace.config.set_temporary("frontend", "use_nextgen", value=True):
        test_equal_constants_are_parsed_once()
        for value in (4, 3.0, True):
            test_different_constants(value)
        test_different_argument_types()
        test_different_arrays_of_equal_types()
        test_same_array_in_two_objects()
        test_callbacks_belong_to_their_object()
        test_expressions_in_python_use_their_object()
        test_modifying_one_copy()
