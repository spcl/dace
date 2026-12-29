# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests for the analysis of which attributes, global variables and arrays a Python function uses.
"""

import ast
import functools
import typing
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pytest

import dace
from dace.frontend.python.call_analysis import ANYTHING, CallAnalysis, ReboundValue, Scope, Source, Uses, source_of


class Part:
    def __init__(self, scale: float = 1.0):
        self.scale = scale
        self.array = np.ones(4)

    def set_scale(self, value):
        self.scale = value

    def __getitem__(self, index):
        self.scale = index
        return self.array[index]

    @property
    def itself(self):
        return self

    @property
    def counted(self):
        self.scale += 1
        return self.scale


class Holder:
    """An object that functions create, which refers to another object."""

    def __init__(self, part, factor=2.0):
        self.part = part
        self.factor = factor

    def __enter__(self):
        self.part.set_scale(self.factor)

    def __exit__(self, *_):
        pass

    def run(self):
        self.part.set_scale(3.0)


@dataclass
class Record:
    part: Part
    number: int = 0


class Timer:
    """Creates context managers of a class that is defined within a function."""

    def __init__(self):
        self.starts: dict = {}

    def start(self, name):
        self.starts[name] = 1

    def clock(self, name):
        def unchanged(function):
            return function

        class Clock:
            def __init__(self, timer, name):
                self.timer = timer
                self.name = name

            @unchanged
            def __enter__(self):
                self.timer.start(name)

            @unchanged
            def __exit__(self, kind, value, traceback):
                self.timer.start(name)

        return Clock(self, name)


PART, OTHER, TIMER = Part(), Part(), Timer()
PARTS = {"first": PART, "second": OTHER}
NAMES = ["scale", "array"]


def analyze(function, *arguments) -> Uses:
    """What a function assigns and reads if it is called with objects."""
    analysis = CallAnalysis()
    tree, source = source_of(function)
    values = {name: (value,) for name, value in zip(function.__code__.co_varnames, arguments)}
    return analysis.total(analysis.uses(tree, Scope(function, source, values, analysis)))


def assigned_scales(function, *arguments) -> set[str]:
    """Which of the global objects can receive a new ``scale``, and whether anything else could change."""
    result = analyze(function, *arguments).assigned
    names = {ReboundValue(PART, "scale"): "PART", ReboundValue(OTHER, "scale"): "OTHER", ANYTHING: "ANYTHING"}
    return {name for value, name in names.items() if value in result}


# ---- Functions that change nothing of interest


def uses_local_class():
    with TIMER.clock("a"):
        return 1


def index_into_new_list(order: "tuple[int, ...]"):
    result = [0] * len(order)
    for i, index in enumerate(np.argsort(order)):
        result[index] = i
    return tuple(result)


def methods_of_strings(names: Sequence[str]):
    result = []
    for name in names:
        name = name.removesuffix("_x")
        result.append(name.upper())
    return all(each.isdigit() for each in tuple(result))


def hinted(text: str, numbers: "tuple[int, ...]", optional: typing.Optional[float] = None, either: "str | None" = None):  # noqa: UP045
    text.encode()
    numbers.count(1)
    either.strip()
    return optional.is_integer()


def same_class(values: tuple[int, ...]):
    return values.__class__(values[i] for i in range(2)).index(1)


def iterate(names=None):
    if names is not None:
        for name in names:
            getattr(PART, name).unknown_method()


def iterates_nothing():
    iterate()


@functools.lru_cache
def cached(index):
    return {1: PART.set_scale, 2: OTHER.array}.get(index) is None


def calls_cached():
    return cached(1)


def nested_in_itself(index=1):
    if not isinstance(index, tuple):
        index = (index,)
    index = tuple(list(index) + [2] * (3 - len(index)))
    return [each.bit_length() for each in index]


def shape_of_array():
    shape = PART.array.shape
    for _ in range(3):
        shape = shape + PART.array.shape
    return shape.index(4)


def calls_nested_in_itself():
    return nested_in_itself()


@pytest.mark.parametrize(
    "function",
    [
        uses_local_class,
        index_into_new_list,
        methods_of_strings,
        hinted,
        same_class,
        iterates_nothing,
        calls_cached,
        calls_nested_in_itself,
        shape_of_array,
    ],
)
def test_harmless_functions(function):
    assert not assigned_scales(function)


# ---- Functions that assign an attribute of a known object


def through_new_object():
    Holder(PART).run()


def through_context_manager():
    with Holder(PART):
        pass


def through_local_class():
    class Local:
        def __init__(self, part):
            self.kept = part

        def run(self):
            self.kept.scale = 2

    Local(PART).run()


def through_local_function():
    part = PART

    def change(value):
        part.scale = value

    change(2)


def through_passed_local_function():
    def change(value):
        PART.scale = value

    return list(map(change, [1, 2]))


def through_decorated_local_function():
    def twice(function):
        def wrapper(value):
            function(value)
            function(value)

        return wrapper

    @twice
    def change(value):
        PART.scale = value

    change(2)


def through_appended_list():
    parts = []
    parts.append(PART)
    parts[0].scale = 2


def through_dictionary():
    parts = {}
    parts["a"] = PART
    for part in parts.values():
        part.scale = 2


def through_zip():
    for part, other, number in zip([PART], [OTHER], [1]):
        part.scale = number


def through_items():
    for name, part in {"a": PART}.items():
        part.scale = len(name)


def through_tuple():
    def both():
        return OTHER, PART

    _, part = both()
    part.scale = 2


def through_property():
    PART.itself.scale = 2


def in_property():
    return PART.counted


def in_getitem():
    return PART[0]


def keywords(**kwargs):
    kwargs.get("part").scale = 2


def through_keywords():
    keywords(part=PART)
    keywords(**{"part": PART})


def through_dataclass():
    Record(PART).part.scale = 2


def outside_of_class():
    holder = Holder(None)
    holder.part = PART
    holder.run()


def through_names():
    for name in ("first",):
        PARTS[name].__setattr__("ignored", 1) if False else PARTS[name].set_scale(2)


def through_method_in_variable():
    method = OTHER.array.fill
    for _ in range(2):
        method = PART.set_scale
    method(2)


def through_cycle():
    first, second = PART, None
    for _ in range(3):
        first, second = second, first
    second.scale = 2


def repeated_list():
    ([PART] * 2)[1].scale = 2


@pytest.mark.parametrize(
    "function",
    [
        through_new_object,
        through_context_manager,
        through_local_class,
        through_local_function,
        through_passed_local_function,
        through_decorated_local_function,
        through_appended_list,
        through_dictionary,
        through_zip,
        through_items,
        through_tuple,
        through_property,
        in_property,
        in_getitem,
        through_keywords,
        through_dataclass,
        outside_of_class,
        repeated_list,
        through_method_in_variable,
        through_cycle,
    ],
)
def test_finds_the_changed_object(function):
    assert assigned_scales(function) == {"PART"}


# ---- Functions that could change anything


def uses_setattr(value):
    setattr(PART, "scale", value)


def unknown_argument(part):
    part.update()


def hint_of_mutable_object(part: Part, values: list):
    part.unknown.update()


def assigns_unknown_object(part: Part):
    part.scale = 1


def derived_local_class():
    class Local(Part):
        pass

    Local().unknown_method()


def attribute_of_unknown_name(name):
    getattr(PART, name).unknown_method()


def nonlocal_object():
    part = 1

    def change(value):
        nonlocal part
        part = value

    change(PARTS)
    part.scale = 2


@pytest.mark.parametrize(
    "function",
    [
        uses_setattr,
        unknown_argument,
        hint_of_mutable_object,
        assigns_unknown_object,
        derived_local_class,
        attribute_of_unknown_name,
        nonlocal_object,
    ],
)
def test_functions_that_could_change_anything(function):
    assert "ANYTHING" in assigned_scales(function)


def test_many_dependent_variables():
    """The time does not depend on the number of paths between variables."""
    names = [f"x{i}" for i in range(60)]
    code = [f"    {name} = max({name}, {', '.join(names[i + 1 :] + names[:i])})" for i, name in enumerate(names)]
    source = "\n".join(["def function(part):", *(f"    {name} = part" for name in names), *code, "    x0.scale = 1"])
    tree = ast.parse(source).body[0]
    namespace = {}
    exec(source, namespace)
    analysis = CallAnalysis()
    function = namespace["function"]
    scope = Scope(function, Source.of(tree, function.__code__, is_program=False), {"part": (PART,)}, analysis)
    assert analysis.uses(tree, scope).assigned.keys() == {ReboundValue(PART, "scale")}


# ---- Arrays


def test_arrays_of_objects():
    def through_pairs():
        for part, name in zip([PART], ["array"]):
            part.array[:] = 1
            getattr(OTHER, name)[:] = 1

    result = analyze(through_pairs)
    assert set(result.arrays) >= {id(PART.array), id(OTHER.array)}
    assert not result.any_array and ANYTHING not in result.assigned


def test_hinted_array_can_be_any_array():
    def fill(array: np.ndarray, other: "np.ndarray | None" = None):
        array[:] = 1

    result = analyze(fill)
    assert result.any_array and ANYTHING not in result.assigned


# ---- Programs


class Buffer:
    def __init__(self, size):
        self.data = np.zeros(size)


class Exchange:
    """Exchanges the borders of fields, similar to a library for halo exchanges."""

    def __init__(self, fields: list, names: "list[str]", timer: Timer):
        self._fields = fields
        self._names = names
        self._timer = timer
        self._buffers = {rank: Buffer(len(fields)) for rank in range(2)}
        self._requests: list = []

    @functools.cache
    def _border(self, rank):
        return {0: 1, 1: -2}[rank]

    def start(self):
        with self._timer.clock("pack"):
            for rank, buffer in self._buffers.items():
                for i, (field, name) in enumerate(zip(self._fields, self._names)):
                    border = name.removesuffix("_x")
                    border = border.upper()
                    buffer.data[i] = field[self._border(rank)]
        self._requests.append(border)

    def wait(self):
        for rank, buffer in self._buffers.items():
            for value, field in zip(buffer.data, self._fields):
                field[rank - 1] = value


class Simulation:
    def __init__(self):
        self.first, self.second = np.arange(6.0), np.arange(6.0) * 2
        self.unrelated = np.ones(6)
        self.is_active = True
        self.steps = 2
        self.exchange = Exchange([self.first, self.second], ["a_x", "b_x"], Timer())

    @dace.method
    def run(self):
        for _ in range(self.steps):
            self.exchange.start()
            if self.is_active:
                self.unrelated += 1
            self.exchange.wait()
            if self.is_active:
                self.first[1:-1] += self.second[1:-1]


def test_halo_exchange():
    """The calls do not change ``is_active`` or ``steps``, so that the program does not read them again."""
    simulation, expected = Simulation(), Simulation()
    sdfg = simulation.run.to_sdfg(simplify=True)
    assert len(sdfg.callback_objects) <= 2
    # The only condition ends the program if the callback raised an exception
    blocks = [each for each in sdfg.all_control_flow_blocks() if isinstance(each, dace.sdfg.state.ConditionalBlock)]
    conditions = [condition.as_string for each in blocks for condition, _ in each.branches]
    assert conditions == ["__exception"] * len(sdfg.callback_objects)
    simulation.run()
    Simulation.run.f(expected)
    for name in ("first", "second", "unrelated"):
        assert np.allclose(getattr(simulation, name), getattr(expected, name)), name


if __name__ == "__main__":
    pytest.main([__file__])
