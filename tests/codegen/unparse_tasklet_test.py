# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest

import dace
from dace.codegen.cppunparse import tasklet_connector_memlets, unparse_tasklet_code


def test_integer_power():

    @dace.program
    def powint(A: dace.float64[20], B: dace.float64[20]):
        for i in dace.map[0:20]:
            with dace.tasklet:
                a << A[i]
                b >> B[i]
                c >> A[i]
                b = a**3
                c = a**3.0

    sdfg = powint.to_sdfg()

    assert ":pow(" not in sdfg.generate_code()[0].clean_code


def test_integer_power_constant():

    @dace.program
    def powint(A: dace.float64[20]):
        for i in dace.map[0:20]:
            with dace.tasklet:
                a << A[i]
                b >> A[i]
                b = a**myconst

    sdfg = powint.to_sdfg()
    sdfg.add_constant("myconst", dace.float32(2.0))

    assert ":pow(" not in sdfg.generate_code()[0].clean_code


def test_equality():

    @dace.program
    def nested(a, b, c):
        pass

    @dace.program
    def program(a: dace.float64[10], b: dace.float64[10]):
        for c in range(2):
            nested(a, b, (c == 1))

    program.to_sdfg(simplify=False).compile()


def test_pow_with_implicit_casting():

    @dace.program
    def f32_pow_failure(array):
        return array**3.3

    rng = np.random.default_rng(42)
    arr = rng.random((10,), dtype=np.float32)
    ref = f32_pow_failure.f(arr)
    val = f32_pow_failure(arr)
    assert np.allclose(ref, val)
    assert ref.dtype == val.dtype


@pytest.mark.gpu
def test_bitwise_call_spelling_lowers_to_operators():
    """A bitwise operator written as a CALL must reach C++ as the operator.

    ``dace.symbolic`` models every Python bitwise operator as a function -- ``a & b`` parses to
    ``__bitwise_and`` -- so a producer that renders a tasklet body with ``str()`` instead of
    ``symstr`` keeps the call spelling. C++ has no such function, and the body reached the
    compiler as a call to an undeclared name::

        error: '__bitwise_and' was not declared in this scope

    Runs the kernel as well as reading the emitted text: an operator that lowered to the WRONG
    operator would satisfy the text assertions below and still compute the wrong answer.
    """
    sdfg = dace.SDFG("bitwise_call_spelling")
    sdfg.add_array("A", (8,), dace.int64)
    sdfg.add_array("B", (8,), dace.int64)
    state = sdfg.add_state()

    read = state.add_read("A")
    write = state.add_write("B")
    tasklet = state.add_tasklet(
        name="crc_step",
        inputs={"_in"},
        outputs={"_out"},
        # The three shapes the crc16 corpus kernel produces: a shift, a xor and a mask.
        code="_out = __bitwise_or(__bitwise_xor(__right_shift(_in, 1), 33800), __bitwise_and(_in, 1))",
    )
    entry, exit_ = state.add_map("m", {"i": "0:8"})
    state.add_memlet_path(read, entry, tasklet, dst_conn="_in", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(tasklet, exit_, write, src_conn="_out", memlet=dace.Memlet("B[i]"))
    sdfg.validate()

    code = sdfg.generate_code()[0].clean_code
    assert "__bitwise" not in code, f"a bitwise call reached C++ unlowered:\n{code}"
    assert "__right_shift" not in code, f"a shift call reached C++ unlowered:\n{code}"

    a = np.arange(1, 9, dtype=np.int64)
    b = np.zeros(8, dtype=np.int64)
    sdfg(A=a, B=b)
    assert np.array_equal(b, ((a >> 1) ^ 33800) | (a & 1))


@pytest.mark.gpu
def test_tasklets_with_same_local_name():
    # A GPU_Device map over GPU_Global data, compiled: it needs nvcc, so it belongs to the GPU
    # selection. Unmarked it also ran in the CPU matrix, where cmake failed to find a CUDA
    # toolkit -- and, sharing the ``tester`` build directory with the other SDFGs of that name on
    # the same xdist worker, left its .cu in the file list for whichever test compiled there next.
    sdfg = dace.SDFG("tester")
    sdfg.add_array("A", [4], dace.float32, dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    me, mx = state.add_map("kernel", dict(i="0:1"), schedule=dace.ScheduleType.GPU_Device)
    t1 = state.add_tasklet(
        "sgn",
        {"a"},
        {"b"},
        """
mylocal: dace.float32
if a > 0:
    mylocal = 1
else:
    mylocal = -1
b = mylocal
    """,
    )
    t2 = state.add_tasklet(
        "sgn",
        {"a"},
        {"b"},
        """
mylocal: dace.float32
if a > 0:
    mylocal = 1
else:
    mylocal = -1
b = mylocal
    """,
    )

    a = state.add_read("A")
    b = state.add_write("A")
    state.add_memlet_path(a, me, t1, dst_conn="a", memlet=dace.Memlet("A[0]"))
    state.add_memlet_path(a, me, t2, dst_conn="a", memlet=dace.Memlet("A[1]"))
    state.add_memlet_path(t1, mx, b, src_conn="b", memlet=dace.Memlet("A[2]"))
    state.add_memlet_path(t2, mx, b, src_conn="b", memlet=dace.Memlet("A[3]"))

    sdfg.compile()


def test_a_method_called_on_an_expression():
    """``(a * b).real()``, the form the Fortran frontend writes ``REAL(a * b)`` in, names no callable to look up."""
    sdfg = dace.SDFG("method_on_an_expression")
    for name, dtype in (("A", dace.complex128), ("B", dace.complex128), ("C", dace.float64)):
        sdfg.add_array(name, [4], dtype)
    state = sdfg.add_state(is_start_block=True)
    state.add_mapped_tasklet(
        "real_of_product",
        {"i": "0:4"},
        {"a": dace.Memlet("A[i]"), "b": dace.Memlet("B[i]")},
        "c = (a * b).real()",
        {"c": dace.Memlet("C[i]")},
        external_edges=True,
    )
    a = np.arange(4) + 1j * np.arange(4)
    b = np.full(4, 2 - 1j)
    c = np.zeros(4)
    sdfg(A=a, B=b, C=c)
    assert np.allclose(c, (a * b).real)


def test_complex_parts():
    """
    The real and imaginary parts of complex numbers (connectors, locals and elements of array connectors) are member
    functions in C++.
    """
    sdfg = dace.SDFG("complex_parts")
    sdfg.add_array("A", [20], dace.complex128)
    sdfg.add_array("B", [20], dace.complex128)
    sdfg.add_array("C", [20], dace.complex64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "parts",
        {"i": "0:20"},
        {"a": dace.Memlet("A[i]"), "b": dace.Memlet("B[i]"), "row": dace.Memlet("B[0:20]")},
        """
re = a.real * b.real - a.imag * b.imag
im = a.real * b.imag + a.imag * b.real
product = dace.complex128(re, im)
c = dace.complex64(product.imag + row[0].real, product.real)
""",
        {"c": dace.Memlet("C[i]")},
        external_edges=True,
    )
    # The CPU code generator inlines connector ``a`` as its access ``A[A_idx(i)]``
    assert "A[A_idx(i)].real()" in sdfg.generate_code()[0].clean_code

    rng = np.random.default_rng(42)
    a = rng.random(20) + 1j * rng.random(20)
    b = rng.random(20) + 1j * rng.random(20)
    c = np.zeros(20, np.complex64)
    sdfg(A=a, B=b, C=c)
    product = a * b
    assert np.allclose(c, product.imag + b[0].real + 1j * product.real)


def one_tasklet_sdfg(language: dace.Language, code: str) -> tuple[dace.SDFG, dace.SDFGState, dace.nodes.Tasklet]:
    sdfg = dace.SDFG("unparse_accesses_" + language.name.lower())
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("B", [8], dace.float64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("t", {"a"}, {"b"}, code, language=language)
    state.add_edge(state.add_read("A"), None, tasklet, "a", dace.Memlet("A[3]"))
    state.add_edge(tasklet, "b", state.add_write("B"), None, dace.Memlet("B[2]"))
    return sdfg, state, tasklet


def test_tasklet_connector_memlets_map_each_connector_to_its_memlet():
    sdfg, state, tasklet = one_tasklet_sdfg(dace.Language.Python, "b = a + 1")
    reads, writes = tasklet_connector_memlets(state, tasklet)
    assert list(reads) == ["a"] and reads["a"].data == "A"
    assert list(writes) == ["b"] and writes["b"].data == "B"


def test_unparse_python_tasklet_with_accesses():
    sdfg, state, tasklet = one_tasklet_sdfg(dace.Language.Python, "b = a * 2.0 + abs(a)")
    lines = unparse_tasklet_code(tasklet, {"a": "A[3]", "b": "B[2]"})
    assert lines == ["B[2] = ((A[3] * 2.0) + abs(A[3]));"]


def test_unparse_cpp_tasklet_keeps_literals():
    sdfg, state, tasklet = one_tasklet_sdfg(dace.Language.CPP, "b = a; printf(\"a %d\", 1); char c = 'a';")
    (line,) = unparse_tasklet_code(tasklet, {"a": "A[3]", "b": "B[2]"})
    assert line == "B[2] = A[3]; printf(\"a %d\", 1); char c = 'a';"


def test_unparse_refuses_other_languages():
    sdfg, state, tasklet = one_tasklet_sdfg(dace.Language.MLIR, "b = a")
    with pytest.raises(ValueError, match="only Python and C"):
        unparse_tasklet_code(tasklet, {})


if __name__ == "__main__":
    test_integer_power()
    test_integer_power_constant()
    test_equality()
    test_pow_with_implicit_casting()
    test_tasklets_with_same_local_name()
    test_a_method_called_on_an_expression()
    test_complex_parts()
    test_tasklet_connector_memlets_map_each_connector_to_its_memlet()
    test_unparse_python_tasklet_with_accesses()
    test_unparse_cpp_tasklet_keeps_literals()
    test_unparse_refuses_other_languages()
