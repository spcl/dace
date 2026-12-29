# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests for attributes and global variables that change while a program runs, because a called function assigns them.

Each program also runs in Python, and must have the same results and leave the same values behind.
"""

import functools

import numpy as np
import pytest

import dace
from dace.frontend.python.call_analysis import ReboundValue
from dace.frontend.python.rebound_values import ValueGuard
from dace.sdfg.analysis.schedule_tree import treenodes as tn

SCALE = 3


def set_scale(value):
    global SCALE
    SCALE = value


def set_factor(model, value):
    model.factor = value


class Part:
    updates = 0

    def __init__(self):
        self.value = 1.0

    def update(self, value):
        self.value = value / 2
        Part.updates += 1


class Model:
    def __init__(self):
        self.factor: float = 1
        self.untyped = 1
        self.size: int = 2
        self.ready = False
        self.array = np.ones(4)
        self.table = {"a": 1.0}
        self.history = []
        self.parts = [Part(), Part()]
        self._hidden = 1.0

    @property
    def doubled(self):
        return self._hidden * 2

    @doubled.setter
    def doubled(self, value):
        self._hidden = value

    def update(self, value):
        self.factor = value * 10
        self.untyped = value * 10

    def update_if_changed(self, value):
        if value != self.factor:
            self.factor = value

    def prepare(self):
        self.factor = 5
        self.ready = True

    def resize(self, value):
        self.size = 3 if value > 10 else 1

    def replace_array(self, value):
        self.array = np.full(4, float(value))

    def replace_item(self, value):
        self.table["a"] = value

    def record(self, value):
        self.history.append(value)

    def set_property(self, value):
        self.doubled = value

    def set_by_name(self, value):
        setattr(self, "factor", value)

    def update_parts(self, value):
        for part in self.parts:
            part.update(value)

    @dace.method
    def nested_read(self, a):
        a[:] *= self.factor

    @dace.method
    def nested_update(self, value):
        self.update(value)

    @dace.method(inline=False)
    def separate_read(self, a):
        a[:] *= self.factor

    # Programs

    @dace.method
    def after_call(self, value, a):
        self.update(value)
        a[:] *= self.factor

    @dace.method
    def without_type(self, value, a):
        self.update(value)
        a[:] *= self.untyped

    @dace.method
    def before_and_after_call(self, value, a):
        a += self.factor
        self.update(value)
        a *= self.factor

    @dace.method
    def conditional_update(self, value, a):
        self.update_if_changed(value)
        a[:] *= self.factor

    @dace.method
    def in_loop(self, value, a):
        for i in range(3):
            a[i] = self.factor
            self.update(i)

    @dace.method
    def in_while_loop(self, value, a):
        i = 0
        while self.factor < 50 and i < 9:
            i += 1
            self.update(i)
        a += self.factor + i

    @dace.method
    def in_branch(self, value, a):
        if value > 10:
            self.update(value)
        a += self.factor

    @dace.method
    def in_condition(self, value, a):
        self.update(value)
        if self.factor > 100:
            a[:] = 1
        else:
            a[:] = 2

    @dace.method
    def first_call_prepares(self, value, a):
        if not self.ready:
            self.prepare()
        a[:] = self.factor

    @dace.method
    def as_size(self, value, a):
        self.resize(value)
        for i in range(self.size):
            a[i] += 1
        for i in dace.map[0 : self.size]:
            a[i] += self.size
        a[self.size] = 9
        a[: self.size] -= 1

    @dace.method
    def global_variable(self, value, a):
        set_scale(value)
        a[:] = SCALE

    @dace.method
    def object_as_argument(self, value, a):
        set_factor(self, value)
        a += self.factor

    @dace.method
    def item(self, value, a):
        self.replace_item(value)
        a += self.table["a"]

    @dace.method
    def array_assignment(self, value, a):
        self.array = a + value
        a += self.array

    @dace.method
    def list_contents(self, value, a):
        self.history.append(value)
        a += len(self.history)

    @dace.method
    def property_value(self, value, a):
        self.set_property(value)
        a += self.doubled

    @dace.method
    def assigned_by_name(self, value, a):
        self.set_by_name(value)
        a += self.factor

    @dace.method
    def list_of_objects(self, value, a):
        self.update_parts(value)
        for part in self.parts:
            a += part.value + part.updates

    @dace.method
    def unrolled_updates(self, value, a):
        for part in self.parts:
            part.update(value)
            a += part.value

    @dace.method
    def read_in_nested_program(self, value, a):
        self.update(value)
        self.nested_read(a)

    @dace.method
    def read_in_separate_program(self, value, a):
        self.update(value)
        self.separate_read(a)

    @dace.method
    def update_in_nested_program(self, value, a):
        self.nested_update(value)
        a[:] *= self.factor

    def state(self):
        parts = [part.value for part in self.parts]
        attributes = (self.factor, self.untyped, self.size, self.ready, self.doubled)
        return (
            *attributes,
            self.array.tolist(),
            dict(self.table),
            list(self.history),
            parts,
            Part.updates,
            SCALE,
        )


PROGRAMS = [
    name
    for name, value in vars(Model).items()
    if type(value).__name__ == "MethodWrapper" and name not in ("nested_read", "nested_update", "separate_read")
]


def _results(name, compiled):
    """Runs a program with several values, as the first call must not decide the results of the others."""
    Part.updates = 0
    set_scale(3)
    model, results = Model(), []
    program = getattr(model, name)
    for value in (20, 2, 20):
        a = np.ones(4)
        if compiled:
            program(value, a)
        else:
            program.f(model, value, a)
        results.append((a.tolist(), model.state()))
    return results


@pytest.mark.parametrize("name", PROGRAMS)
def test_same_results_as_python(name):
    assert _results(name, compiled=True) == _results(name, compiled=False)


class CallsBeforeAndAfter(Model):
    @dace.method
    def nested(self, value, a):
        self.nested_read(a)
        self.update(value)
        self.nested_read(a)

    @dace.method
    def separate(self, value, a):
        self.separate_read(a)
        self.update(value)
        self.separate_read(a)


@pytest.mark.parametrize("name", ["nested", "separate"])
def test_nested_program_before_and_after_update(name):
    """Only the second call of the nested program reads the attribute when it runs."""
    model, a = CallsBeforeAndAfter(), np.ones(4)
    model.factor = 3
    getattr(model, name)(20, a)
    assert np.all(a == 3 * 200)


class Rebinds:
    """Methods that replace something other than a number, which some of the programs use afterwards."""

    def __init__(self):
        self.array = np.ones(4)
        self.other = np.ones(4)
        self.part = Part()
        self.mode = "add"
        self.items = [1, 2]
        self.debug_array = None
        self.debug_text = ""

    def replace_array(self):
        self.array = np.zeros(4)

    def replace_part(self):
        self.part = Part()

    def replace_mode(self):
        self.mode = "multiply"

    def add_item(self):
        self.items.append(3)

    def debug(self, a):
        self.debug_array = a.copy()
        self.debug_text = f"{a.sum()}"

    @dace.method
    def array_attribute(self, a):
        self.replace_array()
        a += self.array

    @dace.method
    def array_in_loop(self, a):
        for _ in range(2):
            a += self.array
            self.replace_array()

    @dace.method
    def text(self, a):
        self.replace_mode()
        if self.mode == "add":
            a += 1

    @dace.method
    def list_contents(self, a):
        self.add_item()
        for item in self.items:
            a += item

    @dace.method
    def item_with_runtime_index(self, a):
        self.add_item()
        for i in range(2):
            a[i] += self.items[i]

    @dace.method
    def unrelated(self, a):
        a += self.array
        self.debug(a)
        a += self.other
        self.replace_array()
        self.replace_part()


@pytest.mark.parametrize(
    "name",
    ["array_attribute", "array_in_loop", "text", "list_contents", "item_with_runtime_index"],
)
def test_replaced_values_are_read_again(name):
    """Python runs the statements that use values other than numbers."""
    model, expected_model = Rebinds(), Rebinds()
    for _ in range(2):
        a, expected = np.ones(4), np.ones(4)
        getattr(model, name)(a)
        getattr(Rebinds, name).f(expected_model, expected)
        assert np.array_equal(a, expected)


def test_unrelated_assignments():
    """Values for debugging, and those that the program does not use after the call, have no effect."""
    model, a = Rebinds(), np.ones(4)
    model.unrelated(a)
    assert np.all(a == 3) and np.all(model.debug_array == 2) and model.debug_text == "8.0"
    assert not any("__check" in each.code.as_string for each in _callbacks(Rebinds().unrelated, a))


class Opaque:
    """Methods that could assign anything, as far as the source code shows."""

    def __init__(self):
        self.factor: float = 1
        self.count = 1
        self.array = np.ones(4)
        self.part = Part()
        self.mode = "add"
        self.replaced = {}

    def reset(self):
        """Numbers that only the constructor assigns are constants (see ``constant_attributes_test.py``)."""
        self.factor, self.count = 1, 1

    def set_attributes(self):
        for name, value in self.replaced.items():
            setattr(self, name, value)

    def set_dictionary(self):
        try:  # Cannot be compiled
            self.__dict__.update(self.replaced)
        finally:
            pass

    def set_global(self):
        globals()["SCALE"] = 7

    def call_unknown(self):
        for function in [getattr(self, name) for name in ("set_attributes",)]:
            function()

    def run_code(self):
        exec("self.set_attributes()", {"self": self})

    def update_array(self):
        try:  # Cannot be compiled
            self.array += 1
        finally:
            pass

    def update_any_array(self):
        try:
            getattr(self, next(iter(self.replaced)))[:] += 1
        finally:
            pass

    @dace.method
    def run(self, a, name: dace.compiletime):
        if name == "setattr":
            self.set_attributes()
        elif name == "dictionary":
            self.set_dictionary()
        elif name == "unknown":
            self.call_unknown()
        else:
            self.run_code()
        a[:] = a * self.factor + self.array + self.count
        if self.mode == "add":
            a += 1

    @dace.method
    def nested(self, a):
        a += self.array * self.factor

    @dace.method
    def run_nested(self, a):
        self.set_attributes()
        self.nested(a)

    @dace.method
    def change_and_add(self, a):
        self.set_dictionary()
        self.nested(a)

    @dace.method
    def run_twice(self, a):
        self.change_and_add(a)
        self.change_and_add(a)

    @dace.method
    def global_number(self, a):
        self.set_global()
        a[:] = SCALE

    @dace.method
    def contents(self, a):
        a[:] = self.array
        self.update_array()
        a += self.array

    @dace.method
    def any_contents(self, a):
        a[:] = self.array
        self.update_any_array()
        a += self.array


OPAQUE = pytest.mark.parametrize("name", ["setattr", "dictionary", "unknown", "code"])


@OPAQUE
def test_opaque_function(name):
    """Numbers are read again, and the other values are checked."""
    model, a = Opaque(), np.ones(4)
    model.replaced = {"factor": 2.5, "count": 3}
    model.run(a, name)
    assert np.all(a == 7.5)


@pytest.mark.parametrize("replaced", [{"array": np.zeros(4)}, {"mode": "multiply"}])
@OPAQUE
def test_opaque_function_replaces_used_value(name, replaced):
    model = Opaque()
    model.replaced = replaced
    with pytest.raises(RuntimeError, match=f"Opaque.{next(iter(replaced))}"):
        model.run(np.ones(4), name)


def test_opaque_function_replaces_unused_value():
    model, a = Opaque(), np.ones(4)
    model.replaced = {"part": None, "new": 1}
    model.run(a, "setattr")
    assert np.all(a == 4)


def test_opaque_function_before_nested_program():
    model, a = Opaque(), np.ones(4)
    model.replaced = {"factor": 3}
    model.run_nested(a)
    assert np.all(a == 4)
    model = Opaque()
    model.replaced = {"array": np.zeros(4)}
    with pytest.raises(RuntimeError, match="Opaque.array"):
        model.run_nested(a)


def test_opaque_function_and_global_number():
    set_scale(3)
    a = np.ones(4)
    Opaque().global_number(a)
    assert np.all(a == 7)


@pytest.mark.parametrize("name", ["contents", "any_contents"])
def test_contents_of_arrays(name):
    """Computations are not moved across a call that may modify an array, although it is not an argument."""
    model, a = Opaque(), np.zeros(4)
    model.replaced = {"array": None}
    program = getattr(model, name)
    with dace.config.set_temporary("frontend", "conservative_callbacks", value=False):
        (callback,) = _callbacks(program, a)
    assert callback.reachable_arrays == (["__g_self_array"] if name == "contents" else ["a", "__g_self_array"])
    program(a)
    assert np.all(a == 3)


def test_type_changes():
    """A number that no longer has its type is an error, and not converted."""
    model = Opaque()
    model.replaced = {"count": 1.5}
    with pytest.raises(TypeError, match="Declare the type"):
        model.run(np.ones(4), "setattr")


def test_numbers_are_read_with_the_call():
    """Reading a number in a loop does not call the interpreter in each iteration."""

    class Loop:
        def __init__(self):
            self.factor: float = 1

        def update(self, value):
            self.factor = value

        @dace.method
        def run(self, a):
            self.update(3)
            for i in range(4):
                a[i] = self.factor * i

    a = np.ones(4)
    (callback,) = _callbacks(Loop().run, a)
    assert isinstance(callback.parent, tn.ScheduleTreeRoot)
    Loop().run(a)
    assert np.allclose(a, [0, 3, 6, 9])


def _callbacks(program, *args):
    tree = program.to_schedule_tree(*args)
    return [node for node in tree.preorder_traversal() if isinstance(node, tn.PythonCallbackNode)]


def test_computation_is_compiled():
    """Only the attribute is read in Python. The computation is compiled."""
    model = Model()
    for program in (model.after_call, model.without_type):
        assert not any("a" in callback.inputs for callback in _callbacks(program, 20, np.ones(4)))


def test_unchanged_values_remain_constants():
    """Calls that change other attributes, or that run later, do not add callbacks."""

    class Unchanged:
        def __init__(self):
            self.factor = 2.0
            self.calls = 0

        def count(self):
            self.calls += 1

        def change(self):
            self.factor = 5.0

        @dace.method
        def run(self, a):
            a[:] *= self.factor
            self.count()
            a[:] *= self.factor
            self.change()

    model = Unchanged()
    callbacks = _callbacks(model.run, np.ones(4))
    assert not any("rebound-value" in callback.reason for callback in callbacks)
    a = np.ones(4)
    model.run(a)
    model.run(a)
    assert np.all(a == 4 * 25) and model.calls == 2


def test_other_items_and_updated_arrays_are_compiled():
    """Arrays that change in place, and items next to one that is replaced, are still arguments of the program."""

    class Fields:
        def __init__(self):
            self.fields = {"u": np.ones(4), "v": np.ones(4), "count": 0}
            self.total = np.zeros(4)

        def update(self):
            self.fields["count"] = 7
            self.fields["u"] += 1
            self.total += 1

        @dace.method
        def run(self, a):
            self.update()
            a[:] = self.fields["u"] + self.fields["v"] + self.total

        @dace.method
        def count(self, a):
            self.update()
            a[:] = self.fields["count"]

    model, a = Fields(), np.ones(4)
    assert not any("rebound-value" in callback.reason for callback in _callbacks(model.run, a))
    model.run(a)
    assert np.all(a == 4)
    model.count(a)
    assert np.all(a == 7)


def test_removed_call_changes_nothing():
    """Once the object is ready, the call that prepares it is not part of the program."""
    model, a = Model(), np.ones(4)
    assert _callbacks(model.first_call_prepares, 1, a)
    model.first_call_prepares(1, a)
    assert not _callbacks(model.first_call_prepares, 1, a)


class Lazy:
    """Computes a value when it is used for the first time, as in the package ``cached_property``."""

    def __init__(self):
        self.computed = 0

    def __get__(self, owner, owner_type=None):
        if owner is None:
            return self
        self.computed += 1
        return owner.compute


def test_parsing_does_not_compute_attributes():
    """Finding out what a called function assigns must not run code of the objects that it uses."""
    lazy = Lazy()

    class WithLazyAttribute:
        value = lazy

        def __init__(self):
            self.factor: float = 1

        def compute(self):
            self.factor = 5

        def update(self):
            try:  # Cannot be compiled, which would evaluate the attribute as well
                self.value()
            finally:
                self.factor = 3

        @dace.method
        def run(self, a):
            self.update()
            a[:] = self.factor

    model, a = WithLazyAttribute(), np.ones(4)
    program = model.run
    program.to_sdfg(a)
    assert lazy.computed == 0
    program(a)
    assert lazy.computed == 1 and np.all(a == 3)


def test_nonlocal_variable():
    factor = 1

    def change(value):
        nonlocal factor
        factor = value

    @dace.program
    def program(value, a):
        change(value)
        a[:] = factor

    a = np.ones(4)
    for value in (20, 2):
        program(value, a)
        assert np.all(a == value)


def test_loaded_sdfg(tmp_path):
    model, a = Model(), np.ones(4)
    model.after_call.to_sdfg(20, a).save(tmp_path / "program.sdfg")
    sdfg = dace.SDFG.from_file(str(tmp_path / "program.sdfg"))
    sdfg.name += "_loaded"
    sdfg(value=20, a=a, **model.after_call.__sdfg_closure__())
    assert np.all(a == 200)


def test_loaded_sdfg_with_checks(tmp_path):
    """The checks of nested programs have the same names in the closure and the program."""
    model, a = Opaque(), np.ones(4)
    model.replaced = {"factor": 3}
    model.run_twice.to_sdfg(a).save(tmp_path / "program.sdfg")
    sdfg = dace.SDFG.from_file(str(tmp_path / "program.sdfg"))
    sdfg.name += "_loaded"
    sdfg(a=a, **model.run_twice.__sdfg_closure__())
    assert np.all(a == 1 + 3 + 3)
    model.replaced = {"array": np.zeros(4)}
    with pytest.raises(RuntimeError, match="Opaque.array"):
        sdfg(a=a, **model.run_twice.__sdfg_closure__())


class Restricted:
    """Attributes that cannot be read in the usual way."""

    def __init__(self):
        self.array = np.ones(4)
        self.values = {}

    def __getattribute__(self, name):
        if name == "_hidden":
            raise RuntimeError("Forbidden access")
        return super().__getattribute__(name)

    def update(self):
        try:  # Cannot be compiled
            for name, value in self.values.items():
                setattr(self, name, value)
        finally:
            pass

    @dace.method
    def run(self, a):
        self.update()
        a += self.array


def test_checks_do_not_run_code_of_objects():
    model, a = Restricted(), np.ones(4)
    model._hidden = np.ones(4)
    guard = ValueGuard("program")
    guard.values = {ReboundValue(model, "_hidden"): "hidden"}
    guard.remember()
    guard.check()
    guard.remember()
    model._hidden = np.ones(4)
    with pytest.raises(RuntimeError, match="assigned hidden"):
        guard.check()
    model.run(a)
    assert np.all(a == 2)


@functools.singledispatch
def dispatched(value) -> float:
    return get_model(value).factor


@dispatched.register
def _(value: int) -> float:
    return 2.0


def get_model(model):
    return model.get()


def test_known_functions_are_not_opaque():
    """Decorators of the standard library, and methods of what another function returns."""

    class Known:
        def __init__(self):
            self.factor: float = 3
            self.debug = 0

        def get(self):
            return self

        def evaluate(self) -> float:
            try:  # Cannot be compiled
                get_model(self).get().debug = 1
                return dispatched(self) + dispatched(1)
            finally:
                pass

        @dace.method
        def run(self, a):
            value: dace.float64 = self.evaluate()
            a[:] = value * self.factor

    model, a = Known(), np.ones(4)
    assert not any("__read" in callback.code.as_string for callback in _callbacks(model.run, a))
    model.run(a)
    assert np.all(a == 15) and model.debug == 1


def test_library_objects_are_not_opaque():
    generator = np.random.default_rng(1)
    factor = 2

    class Draw:
        def draw(self) -> float:
            try:  # Cannot be compiled
                return generator.integers(0, 2) + len(f"{np.arange(3).max()}")
            finally:
                print("drawn")

        @dace.method
        def run(self, a):
            value: dace.float64 = self.draw()
            a[:] = value * factor

    a = np.ones(4)
    assert not any("__read" in callback.code.as_string for callback in _callbacks(Draw().run, a))


def test_update_with_untyped_result():
    """``a[:] *= f()`` runs in Python if the type of the result is not known."""

    def untyped():
        try:  # Cannot be compiled
            return 3.0
        finally:
            pass

    @dace.program
    def program(a):
        a[:] *= untyped()

    a = np.ones(4)
    program(a)
    assert np.all(a == 3)


if __name__ == "__main__":
    pytest.main([__file__])
