# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests for attributes that remain compile-time constants after a call to a function that could change anything.
"""

import dataclasses
import enum
import typing

import numpy as np
import pytest

import dace
from dace.frontend.python.common import DaceSyntaxError
from dace.sdfg import nodes
from dace.sdfg.analysis.schedule_tree.frontend_nodes import EXCEPTION_FLAG
from dace.sdfg.state import ConditionalBlock, ReturnBlock

LIMIT = 3
CHANGING_LIMIT = 3


def set_limit(value):
    global CHANGING_LIMIT
    CHANGING_LIMIT = value


@dataclasses.dataclass(frozen=True)
class FrozenConfig:
    is_periodic: bool = True
    size: int = 4


@dataclasses.dataclass
class Config:
    is_periodic: bool = True
    size: int = 4

    def __post_init__(self):
        self.half = self.size // 2


@dataclasses.dataclass
class ChangingConfig(Config):
    def double(self):
        self.size *= 2


class Pair(typing.NamedTuple):
    is_periodic: bool = True


class Kind(enum.Enum):
    FIRST = 1


class Model:
    limit = 5
    final: typing.Final[bool] = True
    annotated: dace.compiletime

    def __init__(self):
        self.frozen = FrozenConfig()
        self.config = Config()
        self.changing_config = ChangingConfig()
        self.compiletime_config: dace.compiletime = ChangingConfig()
        self.annotated_config: typing.Annotated[ChangingConfig, dace.compiletime] = ChangingConfig()
        self.annotated = True
        self.pair = Pair()
        self.kind = Kind.FIRST
        self.is_active = True
        self.counter = 1
        self.not_a_number = float("nan")
        self.array = np.ones(4)
        self.replaced = {}

    def reset(self):
        self.final = self.annotated = True
        self.counter = 1

    @property
    def is_large(self):
        return self.config.size > 3

    def unknown(self):
        """Could change anything, as far as the source code shows."""
        try:
            for path, value in self.replaced.items():
                *owners, name = path.split(".")
                owner = self
                for each in owners:
                    owner = getattr(owner, each)
                setattr(owner, name, value)
        finally:
            pass

    def change_annotated(self):
        try:
            self.compiletime_config.size = 8
        finally:
            pass

    # Constant values

    @dace.method
    def with_frozen_dataclass(self, a):
        self.unknown()
        if self.frozen.is_periodic:
            a += self.frozen.size

    @dace.method
    def with_constructor(self, a):
        self.unknown()
        if self.is_active and self.config.is_periodic:
            a += self.config.half

    @dace.method
    def with_property(self, a):
        self.unknown()
        if self.is_large:
            a += 1

    @dace.method
    def with_named_tuple(self, a):
        self.unknown()
        if self.pair.is_periodic and self.kind == Kind.FIRST:
            a += 1

    @dace.method
    def with_final(self, a):
        self.unknown()
        if self.final:
            a += 1

    @dace.method
    def with_class_attribute(self, a):
        self.unknown()
        if self.limit > 4 and LIMIT > 2:
            a += 1

    @dace.method
    def with_compiletime_object(self, a):
        self.unknown()
        if self.compiletime_config.size == 4:
            a += 1

    @dace.method
    def with_annotated_object(self, a):
        self.unknown()
        if self.annotated_config.size == 4:
            a += 1

    @dace.method
    def with_compiletime_attribute(self, a):
        self.unknown()
        if self.annotated:
            a += 1

    @dace.method
    def with_compiletime_argument(self, a, config: dace.compiletime = ChangingConfig()):
        self.unknown()
        if config.size == 4:
            a += 1

    @dace.method
    def with_nan(self, a):
        self.unknown()
        a[0] = self.not_a_number
        a[1:] += 1

    @dace.method
    def with_loop(self, a):
        self.unknown()
        for i in range(self.config.size):
            a[i] += i

    @dace.method
    def nested(self, a):
        if self.config.is_periodic:
            a += self.config.size

    @dace.method
    def with_nested_program(self, a):
        self.unknown()
        self.nested(a)

    # Other values

    @dace.method
    def with_counter(self, a):
        self.unknown()
        if self.counter > 1:
            a += 1

    @dace.method
    def with_changing_config(self, a):
        self.unknown()
        if self.changing_config.size > 4:
            a += 1

    @dace.method
    def with_changing_global(self, a):
        self.unknown()
        if CHANGING_LIMIT > 4:
            a += 1

    @dace.method
    def changes_compiletime(self, a):
        self.change_annotated()
        a += self.compiletime_config.size


CONSTANT = [
    "with_frozen_dataclass",
    "with_constructor",
    "with_property",
    "with_named_tuple",
    "with_final",
    "with_class_attribute",
    "with_compiletime_object",
    "with_annotated_object",
    "with_compiletime_attribute",
    "with_compiletime_argument",
    "with_nan",
    "with_loop",
    "with_nested_program",
]
VARIABLE = ["with_counter", "with_changing_config", "with_changing_global"]


def _conditions(program, *arguments) -> int:
    sdfg = program.to_sdfg(*arguments, simplify=True)
    blocks = [each for each in sdfg.all_control_flow_blocks(recursive=True) if isinstance(each, ConditionalBlock)]
    exits = [each for each in blocks if _is_exit_after_exception(each)]
    assert len(exits) <= len(sdfg.callback_objects)
    return len(blocks) - len(exits)


def _is_exit_after_exception(block: ConditionalBlock) -> bool:
    """Whether a condition only ends the program after an exception in a callback, which does not test a value."""
    if len(block.branches) != 1:
        return False
    condition, body = block.branches[0]
    return condition.as_string == EXCEPTION_FLAG and all(isinstance(each, ReturnBlock) for each in body.nodes())


@pytest.mark.parametrize("name", CONSTANT)
def test_constant_values(name):
    """Neither the condition nor the value is part of the compiled program."""
    model, a, expected = Model(), np.zeros(4), np.zeros(4)
    assert _conditions(getattr(model, name), a) == 0
    getattr(model, name)(a)
    getattr(Model, name).f(Model(), expected)
    assert np.allclose(a, expected, equal_nan=True)


@pytest.mark.parametrize("name", VARIABLE)
def test_variable_values(name):
    """Values that another method assigns are read again."""
    set_limit(3)
    model, a = Model(), np.zeros(4)
    assert _conditions(getattr(model, name), a) == 1
    getattr(model, name)(a)
    assert np.all(a == 0)
    model.replaced = {"counter": 7, "changing_config.size": 9}
    if name != "with_changing_global":
        getattr(model, name)(a)
        assert np.all(a == 1)


@pytest.mark.parametrize(
    ["name", "path", "value"],
    [
        ("with_constructor", "is_active", False),
        ("with_constructor", "config.half", 7),
        ("with_constructor", "config", Config(size=10)),
        ("with_property", "config.size", 1),
        ("with_final", "final", False),
        ("with_class_attribute", "limit", 1),
        ("with_compiletime_object", "compiletime_config.size", 5),
        ("with_annotated_object", "annotated_config.size", 5),
        ("with_loop", "config.size", 2),
        ("with_nested_program", "config.size", 5),
        ("with_nested_program", "config.is_periodic", False),
    ],
)
def test_changed_constant_is_an_error(name, path, value):
    model = Model()
    model.replaced = {path: value}
    with pytest.raises(RuntimeError, match=rf"assigned \"\w+\.{path.rpartition('.')[2]}\""):
        getattr(model, name)(np.zeros(4))


def test_new_value_between_calls():
    """Programs are compiled again if a constant changes between two calls, as without the unknown function."""
    model, a = Model(), np.zeros(4)
    model.with_constructor(a)
    assert np.all(a == 2)
    model.config.half = 5
    model.with_constructor(a)
    assert np.all(a == 7)


def test_assignment_to_compiletime_attribute():
    with pytest.raises(DaceSyntaxError, match="declared as constant"):
        Model().changes_compiletime.to_sdfg(np.zeros(4))


@pytest.mark.parametrize("separate", [False, True])
def test_checks_run_with_the_call(separate):
    """The check does not add another callback, also if several calls in a program use separate callbacks."""

    @dace.program
    def program(a: dace.float64[4], model: dace.compiletime):
        exec("pass")
        if model.is_active:
            a += 1

    with dace.config.set_temporary("frontend", "dont_fuse_callbacks", value=separate):
        sdfg = program.to_sdfg(model=Model(), simplify=True)
    tasklets = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.Tasklet) and node.side_effects]
    assert len(tasklets) == 1


def test_report_of_remaining_conditions(capsys):
    with dace.config.set_temporary("debugprint", value=True):
        Model().with_counter.to_sdfg(np.zeros(4))
    output = capsys.readouterr().out
    assert 'The value of "self.counter" in a condition is read when the program runs' in output
    assert "setattr(owner, name, value)" in output


if __name__ == "__main__":
    pytest.main([__file__])
