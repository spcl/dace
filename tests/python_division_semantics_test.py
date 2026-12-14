# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``%`` and ``//`` in the Python frontend, tasklets, inter-state edges, memlets and map ranges, against NumPy."""

import itertools

import numpy as np
import pytest
import sympy

import dace
from dace import symbolic

N = dace.symbol("N", dtype=dace.int64)
I = dace.symbol("I", dtype=dace.int64)
K = dace.symbol("K")  # nonnegative in the printing facts
M = dace.symbol("M")  # positive in the printing facts

VALUES = (-32, -7, -3, -1, 1, 3, 7, 32)

DTYPES = (
    ("int32", dace.int32, np.int32),
    ("int64", dace.int64, np.int64),
    ("float32", dace.float32, np.float32),
    ("float64", dace.float64, np.float64),
)
INTEGER_DTYPES = DTYPES[:2]

TARGETS = (pytest.param("host"), pytest.param("device", marks=pytest.mark.gpu))


def truncated_division(a, b):
    """C's ``/`` on integers: the quotient rounds toward zero."""
    return np.sign(a) * np.sign(b) * (np.abs(a) // np.abs(b))


# (label, spelling of ``a`` and ``b`` in Python code or a symbolic expression, NumPy function with the same rounding)
SPELLINGS = (
    ("percent", "{a} % {b}", np.fmod),  # a bare ``%`` in an SDFG is C's
    ("slashes", "{a} // {b}", np.floor_divide),  # in code a tasklet or an edge unparses; see SYMBOLIC_SPELLINGS
    ("py_floor", "py_floor({a}, {b})", np.floor_divide),
    ("PyMod", "PyMod({a}, {b})", np.mod),
    ("PyFloor", "PyFloor({a}, {b})", np.floor_divide),
    ("CMod", "CMod({a}, {b})", np.fmod),
)
#: The same spellings in a symbolic string (a memlet subset, a map range), where a bare ``//`` is C's division
SYMBOLIC_SPELLINGS = (
    *(
        (label, spelling, truncated_division if label == "slashes" else reference)
        for label, spelling, reference in SPELLINGS
    ),
    ("int_floor", "int_floor({a}, {b})", truncated_division),
)
OPERATORS = (("%", np.mod, "mod"), ("//", np.floor_divide, "floordiv"))

SYMBOLIC_VALUES = tuple(itertools.product((-7, 7), (-3, 3)))


def operand_pairs(nptype):
    pairs = list(itertools.product(VALUES, VALUES))
    return np.array([x for x, _ in pairs], dtype=nptype), np.array([y for _, y in pairs], dtype=nptype)


def operator_program(op: str, dtype, whole_arrays: bool):
    """``out = a <op> b`` on whole arrays, or elementwise in a map so that the GPU lowering is a real kernel."""
    if whole_arrays and op == "//":

        @dace.program
        def prog(a: dtype[N], b: dtype[N], out: dtype[N]):
            out[:] = a // b
    elif whole_arrays:

        @dace.program
        def prog(a: dtype[N], b: dtype[N], out: dtype[N]):
            out[:] = a % b
    elif op == "//":

        @dace.program
        def prog(a: dtype[N], b: dtype[N], out: dtype[N]):
            for i in dace.map[0:N]:
                out[i] = a[i] // b[i]
    else:

        @dace.program
        def prog(a: dtype[N], b: dtype[N], out: dtype[N]):
            for i in dace.map[0:N]:
                out[i] = a[i] % b[i]

    return prog


def run_elementwise(sdfg: dace.SDFG, nptype, target: str = "host"):
    a, b = operand_pairs(nptype)
    if target == "device":
        sdfg.apply_gpu_transformations()
    out = np.zeros(a.shape, dtype=nptype)
    sdfg(a=a, b=b, out=out, N=a.shape[0])
    return a, b, out


def assert_matches(a, b, out, expected, what: str):
    disagreements = [(a[i], b[i], out[i], expected[i]) for i in range(a.shape[0]) if out[i] != expected[i]]
    assert not disagreements, f"{what}: (a, b, got, want) {disagreements[:4]}"


@pytest.mark.parametrize("whole_arrays", (True, False))
@pytest.mark.parametrize("op,reference,label", OPERATORS)
@pytest.mark.parametrize("name,dtype,nptype", DTYPES)
@pytest.mark.parametrize("target", TARGETS)
def test_the_frontend_floors_modulo_and_division_like_numpy(
    whole_arrays, op, reference, label, name, dtype, nptype, target
):
    """``-32 // 7 == -5`` and ``-32 % 7 == 3``, where C gives ``-4`` for both."""
    sdfg = operator_program(op, dtype, whole_arrays).to_sdfg()
    sdfg.name = f"frontend_{label}_{name}_{target}_{'arrays' if whole_arrays else 'map'}"

    a, b, out = run_elementwise(sdfg, nptype, target)

    assert_matches(a, b, out, reference(a, b), f"{op} on {name}")


@pytest.mark.parametrize("op,reference,label", OPERATORS)
@pytest.mark.parametrize("name,dtype,nptype", DTYPES)
def test_the_frontend_floors_augmented_modulo_and_division_like_numpy(op, reference, label, name, dtype, nptype):
    if op == "//":

        @dace.program
        def prog(a: dtype[N], b: dtype[N], out: dtype[N]):
            out[:] = a
            out //= b
    else:

        @dace.program
        def prog(a: dtype[N], b: dtype[N], out: dtype[N]):
            out[:] = a
            out %= b

    sdfg = prog.to_sdfg()
    sdfg.name = f"frontend_augmented_{label}_{name}"

    a, b, out = run_elementwise(sdfg, nptype)

    assert_matches(a, b, out, reference(a, b), f"{op}= on {name}")


@pytest.mark.parametrize("op,call", (("//", "py_floor("), ("%", "py_mod(")))
def test_the_frontend_does_not_emit_an_infix_operator(op, call):
    """An infix ``%`` on floats does not compile, so the numeric table cannot catch it."""
    sdfg = operator_program(op, dace.int64, whole_arrays=False).to_sdfg()
    sdfg.name = "frontend_infix_floordiv" if op == "//" else "frontend_infix_mod"

    assert call in sdfg.generate_code()[0].clean_code


def tasklet_sdfg(name: str, code: str, dtype) -> dace.SDFG:
    """``z = <code>`` over ``a`` and ``b``, built with the SDFG API rather than a frontend."""
    sdfg = dace.SDFG(name)
    for array in ("a", "b", "out"):
        sdfg.add_array(array, [N], dtype)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("elements", dict(i="0:N"))
    tasklet = state.add_tasklet("remainder", {"x": dtype, "y": dtype}, {"z": dtype}, code)
    state.add_memlet_path(state.add_read("a"), entry, tasklet, dst_conn="x", memlet=dace.Memlet("a[i]"))
    state.add_memlet_path(state.add_read("b"), entry, tasklet, dst_conn="y", memlet=dace.Memlet("b[i]"))
    state.add_memlet_path(tasklet, exit_node, state.add_write("out"), src_conn="z", memlet=dace.Memlet("out[i]"))
    return sdfg


@pytest.mark.parametrize("label,spelling,reference", SPELLINGS)
@pytest.mark.parametrize("name,dtype,nptype", DTYPES)
def test_a_python_tasklet_names_the_rounding_of_its_modulo_and_division(
    label, spelling, reference, name, dtype, nptype
):
    sdfg = tasklet_sdfg(f"tasklet_{label}_{name}", "z = " + spelling.format(a="x", b="y"), dtype)

    a, b, out = run_elementwise(sdfg, nptype)

    assert_matches(a, b, out, reference(a, b), f"{spelling} on {name}")


@pytest.mark.parametrize("name,dtype,nptype", INTEGER_DTYPES)
def test_a_cpp_tasklet_keeps_cs_percent(name, dtype, nptype):
    sdfg = tasklet_sdfg(f"tasklet_cpp_percent_{name}", "z = x % y;", dtype)
    tasklet = next(node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.Tasklet))
    tasklet.code = dace.properties.CodeBlock("z = x % y;", dace.Language.CPP)

    a, b, out = run_elementwise(sdfg, nptype)

    assert_matches(a, b, out, np.fmod(a, b), f"% in a C++ tasklet on {name}")


@pytest.mark.parametrize("op,reference,label", OPERATORS)
@pytest.mark.parametrize("name,dtype,nptype", DTYPES)
def test_a_tasklet_of_a_python_program_has_pythons_semantics(op, reference, label, name, dtype, nptype):
    if op == "//":

        @dace.program
        def prog(a: dtype[N], b: dtype[N], out: dtype[N]):
            for i in dace.map[0:N]:
                with dace.tasklet:
                    x << a[i]
                    y << b[i]
                    z >> out[i]
                    z = x // y
    else:

        @dace.program
        def prog(a: dtype[N], b: dtype[N], out: dtype[N]):
            for i in dace.map[0:N]:
                with dace.tasklet:
                    x << a[i]
                    y << b[i]
                    z >> out[i]
                    z = x % y

    sdfg = prog.to_sdfg()
    sdfg.name = f"program_tasklet_{label}_{name}"

    a, b, out = run_elementwise(sdfg, nptype)

    assert_matches(a, b, out, reference(a, b), f"{op} in a tasklet on {name}")


def edge_condition_sdfg(name: str, condition: str, dtype) -> dace.SDFG:
    """Stores 1 if ``condition`` holds on the symbols ``a``, ``b`` and ``want``, else 0."""
    sdfg = dace.SDFG(name)
    for symbol in ("a", "b", "want"):
        sdfg.add_symbol(symbol, dtype)
    sdfg.add_array("out", [1], dace.int32)
    start = sdfg.add_state("start", is_start_block=True)
    for label, taken, value in (("yes", condition, 1), ("no", f"not ({condition})", 0)):
        state = sdfg.add_state(label)
        tasklet = state.add_tasklet("store", {}, {"o": dace.int32}, f"o = {value}")
        state.add_edge(tasklet, "o", state.add_write("out"), None, dace.Memlet("out[0]"))
        sdfg.add_edge(start, state, dace.InterstateEdge(condition=taken))
    return sdfg


def edge_holds(sdfg: dace.SDFG, nptype, a, b, want) -> bool:
    out = np.zeros(1, dtype=np.int32)
    sdfg(out=out, a=nptype(a), b=nptype(b), want=nptype(want))
    return bool(out[0])


@pytest.mark.parametrize("label,spelling,reference", SPELLINGS)
@pytest.mark.parametrize("name,dtype,nptype", DTYPES)
def test_an_interstate_edge_names_the_rounding_of_its_modulo_and_division(
    label, spelling, reference, name, dtype, nptype
):
    sdfg = edge_condition_sdfg(f"edge_{label}_{name}", spelling.format(a="a", b="b") + " == want", dtype)

    for a, b in SYMBOLIC_VALUES:
        want = reference(nptype(a), nptype(b))
        assert edge_holds(sdfg, nptype, a, b, want), f"{spelling} with ({a}, {b}) on {name}"
        assert not edge_holds(sdfg, nptype, a, b, want + 1), f"{spelling} with ({a}, {b}) on {name}"


@pytest.mark.parametrize("op,reference,label", OPERATORS)
@pytest.mark.parametrize("name,dtype,nptype", DTYPES)
def test_a_python_program_condition_has_pythons_semantics(op, reference, label, name, dtype, nptype):
    if op == "//":

        @dace.program
        def prog(a: dtype, b: dtype, want: dtype, out: dace.int32[1]):
            if a // b == want:
                out[0] = 1
            else:
                out[0] = 0
    else:

        @dace.program
        def prog(a: dtype, b: dtype, want: dtype, out: dace.int32[1]):
            if a % b == want:
                out[0] = 1
            else:
                out[0] = 0

    sdfg = prog.to_sdfg()
    sdfg.name = f"program_condition_{label}_{name}"

    for a, b in SYMBOLIC_VALUES:
        out = np.zeros(1, dtype=np.int32)
        sdfg(a=nptype(a), b=nptype(b), want=reference(nptype(a), nptype(b)), out=out)
        assert out[0] == 1, f"{op} on {name}: ({a}, {b})"


def subset_sdfg(name: str, subscript: str, dtype) -> dace.SDFG:
    """Reads ``A[<subscript> + 32]``, with the subscript a function of the symbols ``a`` and ``b``."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("a", dtype)
    sdfg.add_symbol("b", dtype)
    sdfg.add_array("A", [64], dace.int64)
    sdfg.add_array("out", [1], dace.int64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("copy", {"x"}, {"z"}, "z = x")
    state.add_edge(state.add_read("A"), None, tasklet, "x", dace.Memlet(f"A[{subscript} + 32]"))
    state.add_edge(tasklet, "z", state.add_write("out"), None, dace.Memlet("out[0]"))
    return sdfg


def range_sdfg(name: str, bound: str, dtype) -> dace.SDFG:
    """Sets ``out[i] = 1`` for ``i`` in ``0:<bound> + 8``, with the bound a function of ``a`` and ``b``."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("a", dtype)
    sdfg.add_symbol("b", dtype)
    sdfg.add_array("out", [64], dace.int64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "fill", dict(i=f"0:{bound} + 8"), {}, "z = 1", {"z": dace.Memlet("out[i]")}, external_edges=True
    )
    return sdfg


@pytest.mark.parametrize("label,spelling,reference", SYMBOLIC_SPELLINGS)
@pytest.mark.parametrize("name,dtype,nptype", INTEGER_DTYPES)
def test_a_memlet_and_a_map_range_name_the_rounding_of_their_modulo_and_division(
    label, spelling, reference, name, dtype, nptype
):
    expression = spelling.format(a="a", b="b")
    subset = subset_sdfg(f"subset_{label}_{name}", expression, dtype)
    extent = range_sdfg(f"range_{label}_{name}", expression, dtype)

    for a, b in SYMBOLIC_VALUES:
        want = int(reference(nptype(a), nptype(b)))
        out = np.zeros(1, dtype=np.int64)
        subset(A=np.arange(64, dtype=np.int64), out=out, a=nptype(a), b=nptype(b))
        assert out[0] == want + 32, f"{expression} with ({a}, {b}) as a subscript on {name}"
        filled = np.zeros(64, dtype=np.int64)
        extent(out=filled, a=nptype(a), b=nptype(b))
        assert filled.sum() == want + 8, f"{expression} with ({a}, {b}) as a range bound on {name}"


@pytest.mark.parametrize("name,dtype,nptype", INTEGER_DTYPES)
def test_a_python_program_subscript_and_range_have_pythons_semantics(name, dtype, nptype):

    @dace.program
    def subscript(A: dace.int64[64], out: dace.int64[1], a: dtype, b: dtype):
        out[0] = A[a % b + 32] + A[a // b + 32]

    @dace.program
    def extent(out: dace.int64[64], a: dtype, b: dtype):
        for i in dace.map[0 : a % b + 8]:
            out[i] = 1
        for i in dace.map[0 : a // b + 8]:
            out[i] += 1

    subscript_sdfg = subscript.to_sdfg()
    subscript_sdfg.name = f"program_subscript_{name}"
    extent_sdfg = extent.to_sdfg()
    extent_sdfg.name = f"program_range_{name}"

    for a, b in SYMBOLIC_VALUES:
        want = int(np.mod(nptype(a), nptype(b))) + int(np.floor_divide(nptype(a), nptype(b)))
        out = np.zeros(1, dtype=np.int64)
        subscript_sdfg(A=np.arange(64, dtype=np.int64), out=out, a=nptype(a), b=nptype(b))
        assert out[0] == want + 64, f"subscript with ({a}, {b}) on {name}"
        filled = np.zeros(64, dtype=np.int64)
        extent_sdfg(out=filled, a=nptype(a), b=nptype(b))
        assert filled.sum() == want + 16, f"range with ({a}, {b}) on {name}"


CONSTANTS = (
    ("(-7) % 3", -1),
    ("7 % (-3)", 1),
    ("CMod(-7, 3)", -1),
    ("FtnMod(-7, 3)", -1),
    ("Mod(-7, 3)", 2),
    ("PyMod(-7, 3)", 2),
    ("PyMod(7, -3)", -2),
    ("FtnModulo(-7, 3)", 2),
    ("(-7) // 3", -2),
    ("7 // (-3)", -2),
    ("int_floor(-7, 3)", -2),
    ("int_floor(7, -3)", -2),
    ("PyFloor(-7, 3)", -3),
    ("py_floor(7, -3)", -3),
)
READ_BACK = ("PyMod(I - 2, N)", "(I - 2) % N", "PyFloor(I - 2, N)", "(I - 2) // N", "CMod(I - 2, N)")


@pytest.mark.parametrize("text,value", CONSTANTS)
def test_a_constant_folds_with_the_rounding_its_spelling_names(text, value):
    assert symbolic.pystr_to_symbolic(text) == value


@pytest.mark.parametrize("function,dividend,divisor,value", (("CMod", -7.5, 2, -1.5), ("PyMod", -7.5, 2, 0.5)))
def test_a_floating_point_constant_folds_with_the_rounding_its_spelling_names(function, dividend, divisor, value):
    assert symbolic.pystr_to_symbolic(f"{function}({dividend}, {divisor})") == value


@pytest.mark.parametrize("text", READ_BACK)
def test_a_symbolic_expression_reads_back_from_its_string_with_its_own_rounding(text):
    """A saved SDFG must load with the rounding it was saved with."""
    i, n = dace.symbol("I", dtype=dace.int64), dace.symbol("N", dtype=dace.int64)
    expression = symbolic.pystr_to_symbolic(text)

    for rendered, parse in (
        (str(expression), symbolic.pystr_to_symbolic),
        (symbolic.symstr(expression), symbolic.pystr_to_symbolic),
        (symbolic.serialize_symbolic(expression), symbolic.deserialize_symbolic),
    ):
        back = parse(rendered)
        assert back == expression, rendered
        assert back.subs({i: 0, n: 5}) == expression.subs({i: 0, n: 5}), rendered


def test_the_sympy_mod_is_floored_and_prints_as_such():
    mod = sympy.Mod(dace.symbol("I", dtype=dace.int64) - 2, dace.symbol("N", dtype=dace.int64))

    assert "py_mod(" in symbolic.symstr(mod, cpp_mode=True)
    assert symbolic.deserialize_symbolic(symbolic.serialize_symbolic(mod)) == mod


def signs(nonnegative: tuple[str, ...] = (), positive: tuple[str, ...] = ()) -> symbolic.Facts:
    """Integer facts for the printer: symbols carry no sign of their own, the facts at the code being generated do."""
    from dace.symbolic import Facts, Predicate, predicate_relation

    relations = tuple(predicate_relation(Predicate.NONNEGATIVE, dace.symbol(n)) for n in nonnegative) + tuple(
        predicate_relation(Predicate.POSITIVE, dace.symbol(n)) for n in positive
    )
    return Facts(relations, frozenset((*nonnegative, *positive, "m")))


def test_a_provably_nonnegative_pair_prints_as_the_c_operator():
    k, m, p = dace.symbol("k"), dace.symbol("m"), dace.symbol("p")

    with symbolic.printing_facts(lambda: signs(nonnegative=("k",), positive=("p",))):
        assert "(p) % (4)" in symbolic.symstr(symbolic.PyMod(p, 4), cpp_mode=True)
        assert "(p) / (4)" in symbolic.symstr(symbolic.PyFloor(p, 4), cpp_mode=True)

        assert "(k) % (4)" in symbolic.symstr(symbolic.PyMod(k, 4), cpp_mode=True)
        assert "(k) / (4)" in symbolic.symstr(symbolic.PyFloor(k, 4), cpp_mode=True)
        assert "py_mod(m, 4)" in symbolic.symstr(symbolic.PyMod(m, 4), cpp_mode=True)
        assert "py_floor(m, 4)" in symbolic.symstr(symbolic.PyFloor(m, 4), cpp_mode=True)
        assert "(m) / (4)" in symbolic.symstr(symbolic.pystr_to_symbolic("m // 4"), cpp_mode=True)


@dace.program
def periodic_read(A: dace.int64[N], B: dace.int64[N]):
    for i in dace.map[0:N]:
        B[i] = A[(i + 1) % N]


@dace.program
def shifted_read(A: dace.int64[N], B: dace.int64[1], s: dace.int64):
    B[0] = A[(s + 1) % N]


def test_a_periodic_read_in_a_map_wraps_like_numpy():
    sdfg = periodic_read.to_sdfg()
    sdfg.name = "periodic_read"

    a = np.arange(8, dtype=np.int64)
    b = np.zeros(8, dtype=np.int64)
    sdfg(A=a, B=b, N=8)

    assert np.array_equal(b, np.roll(a, -1))


def test_a_symbol_that_is_not_known_nonnegative_prints_the_floored_helper():
    sdfg = shifted_read.to_sdfg()
    sdfg.name = "shifted_read"

    assert "py_mod(" in sdfg.generate_code()[0].clean_code


def test_the_modulo_functions_have_one_implementation_per_rounding():
    assert symbolic.FtnMod is symbolic.CMod
    assert symbolic.FtnModulo is symbolic.PyMod
    assert symbolic.PyFloor is symbolic.py_floor


@dace.program
def shifted_start(A: dace.int64[N], B: dace.int64[N, N]):
    for i in range(N):
        for j in range((i - 2) % N, N):
            B[i, j] = A[j] + i


@dace.program
def wrapped_read(A: dace.int64[N], B: dace.int64[N]):
    for i in dace.map[0:N]:
        B[i] = A[(i - 3) % N]


@pytest.mark.parametrize("n", (1, 2, 5, 7))
def test_a_negative_modulo_in_a_loop_bound_is_floored(n):
    """``% N`` in a range reaches C as sympy's ``Mod``, not as a tasklet ``%``. Truncated, ``(0 - 2) % 7``
    starts the loop at -2 and writes before the row."""
    A = np.arange(1, n + 1, dtype=np.int64)
    expected = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        for j in range((i - 2) % n, n):
            expected[i, j] = A[j] + i

    out = np.zeros((n, n), dtype=np.int64)
    shifted_start(A, out, N=n)

    assert np.array_equal(out, expected), (out, expected)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("n", (1, 2, 5, 7))
def test_a_negative_modulo_in_a_subscript_is_floored(n, target):
    """A subscript ``(i - 3) % N`` is printed from the memlet's symbolic ``Mod``; truncated, it reads
    ``A[-3]``."""
    A = np.arange(1, n + 1, dtype=np.int64)
    expected = np.array([A[(i - 3) % n] for i in range(n)], dtype=np.int64)

    sdfg = wrapped_read.to_sdfg()
    if target == "device":
        sdfg.apply_gpu_transformations()
    out = np.zeros(n, dtype=np.int64)
    sdfg(A=A, B=out, N=n)

    assert np.array_equal(out, expected), (out, expected)


@pytest.mark.parametrize(
    "dividend,divisor,infix",
    (
        (I - 2, N, False),
        (K, N, False),
        (I, M, False),
        (K, M, True),
    ),
)
def test_sympy_mod_prints_the_c_operator_only_where_no_sign_can_differ(dividend, divisor, infix):
    """Floored and truncated remainders agree exactly on a nonnegative dividend and a positive
    divisor; anywhere else the infix ``%`` is a different operation."""
    with symbolic.printing_facts(lambda: signs(nonnegative=("K",), positive=("M",))):
        printed = dace.symbolic.symstr(sympy.Mod(dividend, divisor, evaluate=False), cpp_mode=True)
    assert ("%" in printed and "py_mod" not in printed) == infix, printed
    assert ("py_mod(" in printed) == (not infix), printed


@dace.program
def floored_subscript(a: dace.int64[N], out: dace.int64[1]):
    out[0] = a[(I - 3) % N]


@dace.program
def floored_condition(out: dace.int64[1]):
    if (I - 3) % 4 == 1:
        out[0] = 1
    else:
        out[0] = 0


def test_a_python_program_modulo_in_a_subscript_floors():
    """``(0 - 3) % 8`` is ``5`` in Python and ``-3`` in C, an out-of-bounds read."""
    a = np.arange(8, dtype=np.int64)
    out = np.zeros(1, dtype=np.int64)
    floored_subscript(a=a, out=out, I=0, N=8)
    assert out[0] == 5


def test_a_python_program_modulo_in_a_condition_floors():
    """``(0 - 3) % 4`` is ``1`` in Python and ``-3`` in C."""
    out = np.zeros(1, dtype=np.int64)
    floored_condition(out=out, I=0)
    assert out[0] == 1


@dace.program
def called_modulos(
    a: dace.int64[N], b: dace.int64[N], python: dace.int64[N], truncated: dace.int64[N], floored: dace.int64[N]
):
    python[:] = PyMod(a, b)
    truncated[:] = FtnMod(a, b)
    floored[:] = FtnModulo(a, b)


def test_a_python_program_calls_each_modulo_spelling_like_a_builtin():
    """Fortran's ``MOD(-7, 3)`` is ``-1`` (as ``np.fmod``), ``MODULO(-7, 3)`` is ``2`` (as ``np.mod``)."""
    pairs = list(itertools.product(VALUES, VALUES))
    a = np.array([x for x, _ in pairs], dtype=np.int64)
    b = np.array([y for _, y in pairs], dtype=np.int64)
    python, truncated, floored = (np.zeros(a.shape, dtype=np.int64) for _ in range(3))
    sdfg = called_modulos.to_sdfg()

    code = sdfg.generate_code()[0].clean_code
    sdfg(a=a, b=b, python=python, truncated=truncated, floored=floored, N=a.shape[0])

    assert all(f"{function}(" in code for function in ("py_mod", "ftn_mod", "ftn_modulo"))
    assert np.array_equal(python, np.mod(a, b))
    assert np.array_equal(truncated, np.fmod(a, b))
    assert np.array_equal(floored, np.mod(a, b))


@dace.program
def clamped_subscript(a: dace.int64[N], out: dace.int64[1]):
    out[0] = a[min(I, N - 1)]


def test_a_call_in_a_subscript_indexes_with_its_result():
    a = np.arange(8, dtype=np.int64)
    out = np.zeros(1, dtype=np.int64)

    clamped_subscript(a=a, out=out, I=20, N=8)

    assert out[0] == 7


@pytest.mark.parametrize("ctype,nptype", [d[1:] for d in INTEGER_DTYPES], ids=[d[0] for d in INTEGER_DTYPES])
def test_floor_division_and_modulo_by_a_power_of_two_floor(ctype, nptype):
    """A power-of-two divisor takes a shift and a mask; both must round toward minus infinity as ``//`` and ``%`` do,
    for a literal divisor and for one only known at run time."""

    @dace.program
    def by_powers_of_two(a: ctype[64], d: ctype[1], q: ctype[64], r: ctype[64], qd: ctype[64], rd: ctype[64]):
        for i in dace.map[0:64]:
            q[i] = a[i] // 8
            r[i] = a[i] % 8
            qd[i] = a[i] // d[0]
            rd[i] = a[i] % d[0]

    a = np.arange(-32, 32, dtype=nptype) * 3
    outs = [np.zeros(64, dtype=nptype) for _ in range(4)]
    for divisor in (1, 4, 16, 3, -8):
        by_powers_of_two(a, np.array([divisor], dtype=nptype), *outs)
        np.testing.assert_array_equal(outs[0], np.floor_divide(a, 8))
        np.testing.assert_array_equal(outs[1], np.mod(a, 8))
        np.testing.assert_array_equal(outs[2], np.floor_divide(a, divisor))
        np.testing.assert_array_equal(outs[3], np.mod(a, divisor))


if __name__ == "__main__":
    for whole_arrays in (True, False):
        for op, reference, label in OPERATORS:
            for name, dtype, nptype in DTYPES:
                test_the_frontend_floors_modulo_and_division_like_numpy(
                    whole_arrays, op, reference, label, name, dtype, nptype, "host"
                )
    for op, reference, label in OPERATORS:
        for name, dtype, nptype in DTYPES:
            test_the_frontend_floors_augmented_modulo_and_division_like_numpy(op, reference, label, name, dtype, nptype)
            test_a_tasklet_of_a_python_program_has_pythons_semantics(op, reference, label, name, dtype, nptype)
            test_a_python_program_condition_has_pythons_semantics(op, reference, label, name, dtype, nptype)
    test_the_frontend_does_not_emit_an_infix_operator("//", "py_floor(")
    test_the_frontend_does_not_emit_an_infix_operator("%", "py_mod(")
    for label, spelling, reference in SPELLINGS:
        for name, dtype, nptype in DTYPES:
            test_a_python_tasklet_names_the_rounding_of_its_modulo_and_division(
                label, spelling, reference, name, dtype, nptype
            )
            test_an_interstate_edge_names_the_rounding_of_its_modulo_and_division(
                label, spelling, reference, name, dtype, nptype
            )
    for label, spelling, reference in SYMBOLIC_SPELLINGS:
        for name, dtype, nptype in INTEGER_DTYPES:
            test_a_memlet_and_a_map_range_name_the_rounding_of_their_modulo_and_division(
                label, spelling, reference, name, dtype, nptype
            )
    for name, dtype, nptype in INTEGER_DTYPES:
        test_a_cpp_tasklet_keeps_cs_percent(name, dtype, nptype)
        test_a_python_program_subscript_and_range_have_pythons_semantics(name, dtype, nptype)
    for text, value in CONSTANTS:
        test_a_constant_folds_with_the_rounding_its_spelling_names(text, value)
    for function, dividend, divisor, value in (("CMod", -7.5, 2, -1.5), ("PyMod", -7.5, 2, 0.5)):
        test_a_floating_point_constant_folds_with_the_rounding_its_spelling_names(function, dividend, divisor, value)
    for text in READ_BACK:
        test_a_symbolic_expression_reads_back_from_its_string_with_its_own_rounding(text)
    test_the_sympy_mod_is_floored_and_prints_as_such()
    test_a_provably_nonnegative_pair_prints_as_the_c_operator()
    test_the_modulo_functions_have_one_implementation_per_rounding()
    test_a_periodic_read_in_a_map_wraps_like_numpy()
    test_a_symbol_that_is_not_known_nonnegative_prints_the_floored_helper()
    for size in (1, 2, 5, 7):
        test_a_negative_modulo_in_a_loop_bound_is_floored(size)
        test_a_negative_modulo_in_a_subscript_is_floored(size, "host")
    for dividend, divisor, infix in ((I - 2, N, False), (K, N, False), (I, M, False), (K, M, True)):
        test_sympy_mod_prints_the_c_operator_only_where_no_sign_can_differ(dividend, divisor, infix)
    test_a_python_program_modulo_in_a_subscript_floors()
    test_a_python_program_modulo_in_a_condition_floors()
    test_a_python_program_calls_each_modulo_spelling_like_a_builtin()
    test_a_call_in_a_subscript_indexes_with_its_result()
