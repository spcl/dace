# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import numpy as np
import pytest

import dace
import dace.library
from dace.data import Scalar
from dace.frontend.common import op_repository
from dace.frontend.python.common import DaceSyntaxError, SDFGConvertible
from dace.properties import SDFGReferenceProperty
from dace.sdfg.nodes import LibraryNode, NestedSDFG
from dace.sdfg.replace import replace_datadesc_names
from dace.transformation.transformation import ExpandTransformation


def apply_callback(callback, array):
    """Apply a unary callback with the same input and output dtype."""
    result = np.empty_like(array)
    for index in np.ndindex(array.shape):
        result[index] = callback(array[index])
    return result


@dace.library.expansion
class ExpandScalarCallback(ExpandTransformation):
    environments = []

    @staticmethod
    def expansion(node, state, sdfg):
        return node.callback


@dace.library.node
class ScalarCallback(LibraryNode):
    implementations = {"SDFG": ExpandScalarCallback}
    default_implementation = "SDFG"

    callback = SDFGReferenceProperty(
        dtype=dace.SDFG, allow_none=True, desc="The typed graph implementing the scalar callback"
    )

    def __init__(self, callback, inputs, output):
        super().__init__("scalar_callback", inputs=dict.fromkeys(inputs), outputs={output: None})
        self.callback = callback


@op_repository.replaces(f"{__name__}.apply_callback")
def _replace_apply_callback(visitor, sdfg, state, callback, array):
    desc = sdfg.arrays[array]
    graph, captures = visitor.parse_sdfg_callback(callback, Scalar(desc.dtype))
    (scalar_arg,) = graph.arglist().keys() - graph.symbols.keys() - captures.keys() - {"__return"}

    output = dace.utils.find_new_name("result", graph.arrays)
    replace_datadesc_names(graph, {"__return": output})
    result, _ = visitor.add_temp_transient(desc.shape, desc.dtype, desc.storage)
    ranges = {f"__i{i}": f"0:{size}" for i, size in enumerate(desc.shape)}
    index = ",".join(ranges)
    entry, exit_node = state.add_map("apply_callback", ranges)
    node = ScalarCallback(graph, [scalar_arg, *captures], output)
    state.add_node(node)
    state.add_memlet_path(
        state.add_read(array), entry, node, dst_conn=scalar_arg, memlet=dace.Memlet(f"{array}[{index}]")
    )
    for connector, name in captures.items():
        memlet = dace.Memlet.from_array(name, sdfg.arrays[name])
        state.add_memlet_path(state.add_read(name), entry, node, dst_conn=connector, memlet=memlet)
    state.add_memlet_path(
        node, exit_node, state.add_write(result), src_conn=output, memlet=dace.Memlet(f"{result}[{index}]")
    )
    return result


N = dace.symbol("N")


def square(x):
    return x * x


@dace.program
def square_program(x: dace.float64):
    return x * x


class SquareConvertible(SDFGConvertible):
    def __sdfg__(self, x):
        assert x.dtype == dace.float64
        return square_program.to_sdfg(simplify=False)

    def __sdfg_signature__(self):
        return ["x"], []

    def __sdfg_closure__(self, reevaluate=None):
        return {}


@dace.program
def apply_program(array: dace.float64[N], callback: dace.compiletime):
    return apply_callback(array=array, callback=callback)


def _check_graph(sdfg):
    callbacks = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, ScalarCallback)]
    assert len(callbacks) == 1
    assert isinstance(callbacks[0].callback, dace.SDFG)
    assert not sdfg.callback_mapping
    sdfg.validate()
    return callbacks[0]


@pytest.mark.parametrize("kind", ["function", "program", "convertible", "sdfg", "lambda"])
def test_replacement_callback_types(kind):
    if kind == "sdfg":
        callback = dace.SDFG("explicit_square")
        callback.add_scalar("x", dace.float64)
        callback.add_scalar("__return", dace.float64)
        state = callback.add_state()
        tasklet = state.add_tasklet("square", {"a": None}, {"b": None}, "b = a * a")
        state.add_edge(state.add_read("x"), None, tasklet, "a", dace.Memlet("x"))
        state.add_edge(tasklet, "b", state.add_write("__return"), None, dace.Memlet("__return"))
    elif kind == "lambda":
        callback = lambda x: x * x
    else:
        callback = {"function": square, "program": square_program, "convertible": SquareConvertible()}[kind]

    sdfg = apply_program.to_sdfg(callback=callback, simplify=False)
    node = _check_graph(sdfg)
    if kind == "sdfg":
        assert node.callback is not callback
    values = np.arange(-3, 4, dtype=np.float64)
    np.testing.assert_allclose(sdfg(array=values, N=values.size), values**2)


def test_inline_definition_roundtrip():
    @dace.program
    def square_shifted(array: dace.float64[N], shift: dace.float64):
        def square(x):
            shifted = x + shift
            return shifted * shifted

        return apply_callback(square, array)

    sdfg = square_shifted.to_sdfg(simplify=False)
    assert "shift" in _check_graph(sdfg).in_connectors
    sdfg = dace.SDFG.from_json(sdfg.to_json())
    _check_graph(sdfg)
    sdfg.expand_library_nodes()
    assert any(isinstance(node, NestedSDFG) for node, _ in sdfg.all_nodes_recursive())
    sdfg.validate()
    values = np.arange(8, dtype=np.float64)
    compiled = sdfg.compile()
    np.testing.assert_allclose(compiled(array=values, N=values.size, shift=0.5), (values + 0.5) ** 2)
    np.testing.assert_allclose(compiled(array=values, N=values.size, shift=-1.0), (values - 1) ** 2)


def test_inline_lambda_captures_runtime_data():
    @dace.program
    def inline_lambda(array: dace.float64[N], coeffs: dace.float64[2], factor: dace.float64):
        shift = factor + coeffs[1]
        return apply_callback(lambda x: coeffs[0] * x + shift, array)

    sdfg = inline_lambda.to_sdfg(simplify=False)
    assert _check_graph(sdfg).in_connectors.keys() == {"x", "coeffs", "shift"}
    values = np.arange(8, dtype=np.float64)
    coeffs = np.array([2.0, 3.0])
    np.testing.assert_allclose(inline_lambda(values, coeffs, 0.5), 2 * values + 3.5)
    coeffs[:] = [-1.0, 1.5]
    np.testing.assert_allclose(inline_lambda(values, coeffs, 2.0), -values + 3.5)


def test_locally_bound_lambda():
    @dace.program
    def local_lambda(array: dace.float64[N], shift: dace.float64):
        shift_element = lambda x: x + shift
        return apply_callback(shift_element, array)

    values = np.arange(8, dtype=np.float64)
    np.testing.assert_allclose(local_lambda(values, 1.5), values + 1.5)


def test_cached_sdfg_conversion():
    @dace.program
    def higher_order(array: dace.float64[N], callback: dace.compiletime):
        return apply_callback(callback, array)

    def twice(x):
        return x + x

    values = np.arange(7, dtype=np.float64)
    for callback in (square, twice, square):
        sdfg = higher_order.to_sdfg(callback=callback, use_cache=True)
        np.testing.assert_allclose(sdfg(array=values, N=values.size), callback(values))


def test_python_closure_and_cache_specialization():
    def make_affine(coeffs, shift):
        def affine(x):
            return x * coeffs[0] + shift

        def change(new_coeffs, new_shift):
            nonlocal coeffs, shift
            coeffs, shift = new_coeffs, new_shift

        return affine, change

    coeffs = np.array([3.0, -1.0])
    affine, change = make_affine(coeffs, 0.5)
    other, _ = make_affine(np.array([7.0, -1.0]), 0.5)
    values = np.arange(7, dtype=np.float64)
    np.testing.assert_allclose(apply_program(values, affine), 3 * values + 0.5)
    coeffs[0] = 4.0
    np.testing.assert_allclose(apply_program(values, affine), 4 * values + 0.5)
    np.testing.assert_allclose(apply_program(values, other), 7 * values + 0.5)
    np.testing.assert_allclose(apply_program(values, affine), 4 * values + 0.5)
    change(np.array([5.0, -1.0]), 0.5)
    np.testing.assert_allclose(apply_program(values, affine), 5 * values + 0.5)
    change(np.array([5.0, -1.0]), 1.5)
    np.testing.assert_allclose(apply_program(values, affine), 5 * values + 1.5)
    np.testing.assert_allclose(apply_program(values, square), values**2)
    np.testing.assert_allclose(apply_program(values, affine), 5 * values + 1.5)


def test_reject_non_callable():
    if dace.Config.get_bool("frontend", "use_nextgen"):  # Python runs the call, and raises the error
        with pytest.raises(TypeError, match="not callable"):
            apply_program(np.arange(3, dtype=np.float64), 5)
        return

    with pytest.raises(DaceSyntaxError, match="expected a Python function, lambda, SDFG or SDFGConvertible"):
        apply_program.to_sdfg(callback=5)


def test_reject_python_interpreter_callback():
    def median(x):
        values = np.empty(1, dtype=np.float64)
        values[0] = x
        result: dace.float64 = np.median(values)
        return result

    if dace.Config.get_bool("frontend", "use_nextgen"):  # Python runs the call to the library function
        values = np.arange(3, dtype=np.float64)
        np.testing.assert_allclose(apply_program(values, median), values)
        return

    with pytest.warns(match="Automatically creating callback"):
        with pytest.raises(DaceSyntaxError, match="requires a call to the Python interpreter"):
            apply_program.to_sdfg(callback=median)


def test_existing_replacements_use_lambda_expressions():
    @dace.program
    def existing_replacements(array: dace.float64[N]):
        squared = dace.elementwise(lambda x: x * x, array)
        return dace.reduce(lambda x, y: x + y, squared, identity=0)

    values = np.arange(7, dtype=np.float64)
    np.testing.assert_allclose(existing_replacements(values), np.sum(values**2))


def test_external_lambda_cell_and_warm_lookup(monkeypatch):
    offset = 0.5
    coeff = np.array([2.0])
    fn = lambda x: coeff[0] * x + offset
    a = np.arange(3, dtype=np.float64)
    np.testing.assert_allclose(apply_program(a, fn), a * 2 + 0.5)
    with monkeypatch.context() as patch:

        def unexpected_parse(*args, **kwargs):
            pytest.fail("Reparsed the enclosing program on a cache hit")

        patch.setattr(apply_program, "_parse", unexpected_parse)
        np.testing.assert_allclose(apply_program(a, fn), a * 2 + 0.5)
        coeff = np.array([4.0])
        np.testing.assert_allclose(apply_program(a, fn), a * 4 + 0.5)
    offset = 1.5
    np.testing.assert_allclose(apply_program(a, fn), a * 4 + 1.5)


def test_shadowed_formal():
    @dace.program
    def parent(a: dace.float64[3], x: dace.float64):
        return apply_callback(lambda x: x * x, a) + x

    a = np.arange(3, dtype=np.float64)
    np.testing.assert_allclose(parent(a, 3.0), a**2 + 3.0)


def test_sibling_scope_reuses_function_name():
    @dace.program
    def parent(a: dace.float64[3], shift: dace.float64):
        def add(value):
            return value + shift

        def other(value):
            add = value * value
            return add + 1

        return apply_callback(add, a) + apply_callback(other, a)

    a = np.arange(3, dtype=np.float64)
    np.testing.assert_allclose(parent(a, 2.0), a + 2.0 + a * a + 1)


def test_custom_convertible_with_closure():
    @dace.program
    def add(x: dace.float64, bias: dace.float64[1]):
        return x + bias[0]

    class Custom(SDFGConvertible):
        def __init__(self):
            self.bias = np.array([2.0])

        def __sdfg_signature__(self):
            return ["x"], []

        def __sdfg__(self, x):
            return add.to_sdfg(simplify=False)

        def __sdfg_closure__(self, reevaluate=None):
            return {"bias": self.bias}

    op = Custom()
    a = np.arange(3, dtype=np.float64)
    np.testing.assert_allclose(apply_program(a, op), a + 2.0)
    op.bias = np.array([4.0])
    np.testing.assert_allclose(apply_program(a, op), a + 4.0)


def test_inline_lambda_invokes_captured_program():
    bias = np.array([1.0])

    @dace.program
    def scale(x: dace.float64):
        return 2 * x + bias[0]

    coeff = np.array([3.0])

    @dace.program
    def parent(a: dace.float64[3], shift: dace.float64):
        return apply_callback(lambda x: scale(x) + coeff[0] + shift, a)

    a = np.arange(3, dtype=np.float64)
    np.testing.assert_allclose(parent(a, 0.5), 2 * a + 4.5)


def test_reject_dynamic_function_binding():
    @dace.program
    def choose(values: dace.float64[N], select: dace.bool_):
        operation = lambda x: x * x
        if select:
            operation = lambda x: x + x
        return apply_callback(operation, values)

    if dace.Config.get_bool("frontend", "use_nextgen"):  # Python runs the call to the library function
        values = np.arange(3, dtype=np.float64)
        np.testing.assert_allclose(choose(values, False), values * values)
        np.testing.assert_allclose(choose(values, True), values + values)
        return

    with pytest.raises(DaceSyntaxError, match="single static binding"):
        choose.to_sdfg(simplify=False)


def test_nested_callback_closure():
    @dace.program
    def nested(values: dace.float64[N], operation: dace.compiletime):
        return apply_program(values, operation)

    coeff = np.array([2.0])
    offset = 0.5
    operation = lambda x: x * coeff[0] + offset
    values = np.arange(4, dtype=np.float64)
    for scale, offset in [(2.0, 0.5), (3.0, 0.5), (3.0, 1.5)]:
        coeff = np.array([scale])
        np.testing.assert_allclose(nested(values, operation), values * scale + offset)


def test_loaded_callback_closure(tmp_path, monkeypatch):
    def apply(values: dace.float64[N], operation: dace.compiletime):
        return apply_callback(operation, values)

    bias = np.array([2.0])
    operation = lambda x: x + bias[0]
    values = np.arange(4, dtype=np.float64)
    graph = dace.program(apply).to_sdfg(values, operation, simplify=False)
    path = str(tmp_path / "apply.sdfg")
    graph.save(path)
    loaded = dace.program(apply)
    loaded.load_sdfg(path, values, operation)
    bias = np.array([4.0])
    np.testing.assert_allclose(loaded(values, operation), values + 4.0)

    graph.compile()
    precompiled = dace.program(apply)
    precompiled.load_precompiled_sdfg(graph.build_folder, values, operation)

    def unexpected_parse(*args, **kwargs):
        pytest.fail("Reparsed a precompiled graph with matching callback dependencies")

    monkeypatch.setattr(precompiled, "_parse", unexpected_parse)
    bias = np.array([6.0])
    np.testing.assert_allclose(precompiled(values, operation), values + 6.0)


def test_function_capture_inside_map():
    bias = np.array([0.5])

    def affine(x):
        return x + bias[0]

    @dace.program
    def apply_rows(values: dace.float64[2, 4], out: dace.float64[2, 4]):
        for i in dace.map[0:2]:
            out[i, :] = apply_callback(affine, values[i, :])

    values = np.arange(8, dtype=np.float64).reshape(2, 4).copy()
    out = np.empty_like(values)
    apply_rows(values, out)
    np.testing.assert_allclose(out, values + 0.5)


def test_lambda_captures_function_with_nonlocal_constant():
    scale = 2.0

    def inner(x):
        return x * scale

    fn = lambda x: inner(x)
    values = np.arange(3, dtype=np.float64)
    np.testing.assert_allclose(apply_program(values, fn), 2 * values)
    scale = 3.0
    np.testing.assert_allclose(apply_program(values, fn), 3 * values)


def test_cache_tracks_convertible_captured_by_function():
    @dace.program
    def twice(x: dace.float64):
        return x + x

    class Operation(SquareConvertible):
        f = None  # A custom convertible can use this attribute for its own purposes.

        def __init__(self, program):
            self.program = program

        def __sdfg__(self, x):
            return self.program.to_sdfg(simplify=False)

    def callback(x):
        return operation(x)

    values = np.arange(4, dtype=np.float64)
    operation = Operation(square_program)
    np.testing.assert_allclose(apply_program(values, callback), values**2)
    operation = Operation(twice)
    np.testing.assert_allclose(apply_program(values, callback), values * 2)


def test_cold_hash_tracks_function_closure():
    def parent(values: dace.float64[N], fn: dace.compiletime):
        return apply_callback(fn, values)

    shift = 1.0
    fn = lambda x: x + shift
    program = dace.program(parent)
    before = program.get_program_hash(fn=fn)
    shift = 2.0
    assert program.get_program_hash(fn=fn) != before
    shift = 1.0
    assert program.get_program_hash(fn=fn) == before


def test_distinct_lambdas_on_same_line():
    add, subtract = (lambda x: x + 2), (lambda x: x - 2)

    @dace.program
    def both(values: dace.float64[N]):
        return apply_callback(add, values) - apply_callback(subtract, values)

    values = np.arange(4, dtype=np.float64)
    if not hasattr(add.__code__, "co_positions") and not dace.Config.get_bool("frontend", "use_nextgen"):
        with pytest.raises(TypeError, match="Cannot identify the source"):
            both.to_sdfg()
    else:
        # Before Python 3.11, the lambdas cannot be told apart in the source code, and are called in Python
        np.testing.assert_allclose(both(values), np.full_like(values, 4))


def test_capture_name_collides_with_caller_array():
    @dace.program
    def add(x: dace.float64, values: dace.float64[1]):
        return x + values[0]

    class Custom(SquareConvertible):
        def __sdfg__(self, x):
            return add.to_sdfg(simplify=False)

        def __sdfg_closure__(self, reevaluate=None):
            return {"values": bias}

    bias = np.array([3.0])
    callback = Custom()

    @dace.program
    def parent(values: dace.float64[4]):
        return apply_callback(callback, values)

    values = np.arange(4, dtype=np.float64)
    np.testing.assert_allclose(parent(values), values + 3)


def test_lambda_captures_local_assigned_after_definition(monkeypatch):
    monkeypatch.setitem(globals(), "offset", 100.0)

    @dace.program
    def parent(values: dace.float64[4], shift: dace.float64):
        operation = lambda x: x + offset
        offset = shift + 1
        return apply_callback(operation, values)

    values = np.arange(4, dtype=np.float64)
    np.testing.assert_allclose(parent(values, 2.0), values + 3)


def test_function_argument_in_unrolled_loop():
    bias = np.array([1.0])

    def add(x):
        return x + bias[0]

    @dace.program
    def fill(values: dace.float64[4], out: dace.float64[2, 4]):
        for i in dace.unroll(range(2)):
            out[i, :] = apply_callback(add, values)

    values = np.arange(4, dtype=np.float64)
    out = np.empty((2, 4))
    fill(values, out)
    np.testing.assert_allclose(out, np.broadcast_to(values + 1, out.shape))
