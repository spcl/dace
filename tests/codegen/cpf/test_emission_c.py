# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""End-to-end CPF rendering in C: SDFG in, self-contained C23 out, same numbers.

Every kernel here is the same shape as its counterpart in ``test_emission.py`` -- the patterns that
decide which printer, which allocation path and which lowering-table entry CPF reaches -- but
rendered with ``language='c'``, built by ``gcc -std=c23 -Wall -Wextra -fopenmp`` in an empty
directory with no ``-I`` at all, and run through the same ctypes harness.

Building with the C DRIVER is the point: ``g++`` would accept most of this file's output as C++ and
hide exactly the constructs the C dialect exists to avoid. What differs from C++ is not cosmetic --
templates, ``constexpr`` functions, aligned ``new``, ``std::max``, references and the type-generic
maths all have no C spelling -- so each kernel also asserts the C form it must have taken.
"""

import ast
import ctypes
import math
import re

import numpy as np
import pytest
import sympy

import dace
from dace import cpf, cpf_lowering
from dace.codegen import cpf as cpf_module
from dace.codegen.common import sym2cpp, unparse_interstate_edge
from dace.codegen.cpf import render as render_sdfg
from dace.codegen.cppunparse import cppunparse, pyexpr2cpp
from dace.codegen.targets.experimental_cpu import format_index_helper
from dace.libraries.standard.nodes import FindFirst
from dace.libraries.standard.nodes.fill import FillLibraryNode
from dace.transformation.passes.scatter_conflict_guard import insert_scatter_guard
from tests.codegen.cpf.conftest import (
    assert_matches,
    assert_standalone,
    build_standalone,
    call_standalone,
    cast_extent_sdfg,
    compile_diagnostics,
    compile_standalone,
    wcr_sdfg,
)
from tests.codegen.variable_length_array_test import split_declaration_sdfg

N = dace.symbol("N")
M = dace.symbol("M")


def render_c(program, name: str, simplify: bool = True, index_helpers: bool = False):
    """``(sdfg, code)`` for a ``@dace.program`` rendered as C under its own kernel name.

    The SDFG returned is the PREPARED one CPF rendered: expanding a library node can introduce an
    extent symbol, which makes the two argument lists differ (see ``dace.codegen.cpf.Rendering``).
    """
    sdfg = program.to_sdfg(simplify=simplify)
    sdfg.name = name
    rendering = render_sdfg(sdfg, language="c", index_helpers=index_helpers)
    return rendering.sdfg, rendering.code


def run_c(sdfg, code, arguments, name: str):
    """Build ``code`` as C and invoke it on ``arguments`` (in place, as CPF's entry point writes)."""
    assert_standalone(code, name, language="c")
    call_standalone(build_standalone(code, name, language="c"), sdfg, arguments)


@dace.program
def c_scale_add(a: dace.float64, x: dace.float64[N], y: dace.float64[N]):
    y[:] = a * x + y


@dace.program
def c_transpose_add(a: dace.float64[M, N], b: dace.float64[N, M]):
    for i, j in dace.map[0:M, 0:N]:
        b[j, i] = a[i, j] + 1.0


@dace.program
def c_total(x: dace.float64[N], out: dace.float64[1]):
    out[0] = np.sum(x)


@dace.program
def c_diffuse(a: dace.float64[N], steps: dace.int32):
    for _ in range(steps):
        a[1:-1] = 0.25 * (a[:-2] + 2.0 * a[1:-1] + a[2:])


@dace.program
def c_mixed_maths(x: dace.float64[N], y: dace.float64[N]):
    for i in dace.map[0:N]:
        with dace.tasklet:
            xin << x[i]
            yout >> y[i]
            yout = math.sqrt(math.fabs(xin)) + math.exp(-math.fabs(xin))


@dace.program
def c_halves(x: dace.int64[N], y: dace.int64[N // 2]):
    for i in dace.map[0 : N // 2]:
        y[i] = x[2 * i] + x[2 * i + 1]


@dace.program
def c_weighted(x: dace.float32[N], k: dace.int32[N], y: dace.float32[N]):
    for i in dace.map[0:N]:
        y[i] = x[i] * dace.float32(k[i])


@dace.program
def c_matmul(a: dace.float64[M, N], b: dace.float64[N, M], c: dace.float64[M, M]):
    c[:] = a @ b


@dace.program
def c_strided(a: dace.float64[M, N], b: dace.float64[N, M]):
    b[:] = np.transpose(a)


@dace.program
def c_prefix(x: dace.float64[N], y: dace.float64[N]):
    y[:] = np.cumsum(x)


@dace.program
def c_clamp(x: dace.float64[N], y: dace.float64[N]):
    for i in dace.map[0:N]:
        y[i] = min(max(x[i], 0.0), 1.0)


@dace.program
def c_fp32_maths(x: dace.float32[N], y: dace.float32[N]):
    for i in dace.map[0:N]:
        y[i] = math.sqrt(x[i])


def test_entry_point_has_no_language_linkage():
    """``extern "C"`` is a C++ construct; the C entry point is a plain definition with the same ABI."""
    sdfg, code = render_c(c_scale_add, "mprc_axpy")
    assert 'extern "C"' not in code, 'extern "C" does not exist in C'
    assert re.search(r"^void mprc_axpy\(", code, re.MULTILINE), "CPF must export the SDFG under its own name"
    assert "#pragma omp parallel for" in code, "a data-parallel map must render as an OpenMP loop"
    # C has no constexpr function; this unit's 1-D arrays are indexed directly (an identity helper is not emitted).
    assert "constexpr" not in code and "x_idx(" not in code, code

    n = 128
    x = np.random.rand(n)
    y = np.random.rand(n)
    expected = 2.5 * x + y
    run_c(sdfg, code, {"x": x, "y": y, "N": n, "a": 2.5}, "mprc_axpy")
    assert_matches({"y": expected}, {"y": y}, "mprc_axpy")


def test_two_dimensional_index_helper_carries_the_stride():
    """A 2-D index helper is a function taking each index in the helper's own integer type.

    Typed parameters are what the macro form bought with a parenthesize-and-cast pass over the
    body: an argument cannot re-associate into the stride expression, and an index wide enough to
    overflow int32 is widened at the call rather than inside arithmetic it was never evaluated in.
    """
    sdfg, code = render_c(c_transpose_add, "mprc_transpose", index_helpers=True)
    assert "#pragma omp parallel for" in code
    helper = re.search(
        r"^static inline int64_t a_idx\((int64_t i0, int64_t i1[^)]*)\) "
        r"\{ return (.*); \}$",
        code,
        re.MULTILINE,
    )
    assert helper is not None, f"expected a 2-index a_idx function in:\n{code}"
    assert "i0" in helper.group(2) and "i1" in helper.group(2), helper.group(2)
    assert "#define a_idx" not in code, "the index helper must not also be a macro"

    m, n = 12, 20
    a = np.random.rand(m, n)
    b = np.zeros((n, m))
    run_c(sdfg, code, {"a": a, "b": b, "M": m, "N": n}, "mprc_transpose")
    assert_matches({"b": a.T + 1.0}, {"b": b}, "mprc_transpose")


def test_wcr_folds_into_an_openmp_reduction():
    """A WCR accumulator must become a ``reduction`` clause here too, not a serialized atomic."""
    sdfg, code = render_c(c_total, "mprc_sum")
    assert "reduction(" in code, "a WCR accumulation must fold into an OpenMP reduction clause"

    n = 4096
    x = np.random.rand(n)
    out = np.zeros(1)
    run_c(sdfg, code, {"x": x, "out": out, "N": n}, "mprc_sum")
    assert_matches({"out": np.array([x.sum()])}, {"out": out}, "mprc_sum")


def test_heap_transients_use_aligned_alloc_and_free():
    """C++ aligned ``new[]``/``operator delete[]`` become ``aligned_alloc``/``free``.

    The byte count must be rounded UP to a multiple of the alignment: C11 requires the size to be an
    integral multiple of it, and an un-rounded call is undefined behaviour that happens to work.
    """
    sdfg, code = render_c(c_diffuse, "mprc_diffuse")
    allocations = re.findall(r"aligned_alloc\(64, \(\(sizeof\((\w+)\) \* \(([^;]*?)\) \+ 63\) / 64\) \* 64\)", code)
    assert allocations, f"this test needs a heap transient, or it asserts nothing:\n{code}"
    assert code.count("free(") == len(allocations), "every allocation must be released exactly once"
    assert "is_trivially_destructible" not in code, "C has no destructors for that assertion to be about"
    assert "#pragma omp parallel for" in code, "the inner stencil sweep is data-parallel"
    body = code[code.index("void mprc_diffuse(") :]
    assert body.index("for (") < body.index("#pragma omp parallel for"), (
        "the sequential time loop must enclose the parallel sweep"
    )

    n = 64
    a = np.random.rand(n)
    expected = a.copy()
    for _ in range(5):
        expected[1:-1] = 0.25 * (expected[:-2] + 2.0 * expected[1:-1] + expected[2:])
    run_c(sdfg, code, {"a": a, "N": n, "steps": 5}, "mprc_diffuse")
    assert_matches({"a": expected}, {"a": a}, "mprc_diffuse")


def test_maths_calls_the_math_h_function_for_the_argument_type():
    """Maths in a TASKLET body: C has no ``std::sqrt``, and the unit carries no macros, so the call
    names the ``<math.h>`` function for the argument's own type -- ``double`` here."""
    sdfg, code = render_c(c_mixed_maths, "mprc_maths")
    for function in ("sqrt", "exp", "fabs"):
        assert re.search(r"\b%s\(" % function, code), f"expected a call to {function} in:\n{code}"
    assert "#define" not in code, f"the maths must not reach the unit as a macro:\n{code}"

    n = 256
    x = np.random.rand(n) * 4.0 - 2.0
    y = np.zeros(n)
    expected = np.sqrt(np.abs(x)) + np.exp(-np.abs(x))
    run_c(sdfg, code, {"x": x, "y": y, "N": n}, "mprc_maths")
    assert_matches({"y": expected}, {"y": y}, "mprc_maths")


def test_a_nested_sdfg_function_takes_no_reference_and_agrees_with_cpp():
    """A nested SDFG emitted as a FUNCTION is where a C++ reference parameter would appear.

    ``prepare`` promotes a written signature scalar to a length-1 array before code generation, so
    the written connector arrives as a pointer; a read-only one binds by value in C. Neither leg may
    show a ``&``, and the two must produce identical integers -- an indirection that changed what
    the kernel computes would not show up in the text at all.
    """
    sdfg, code = render_c(c_halves, "mprc_halves")
    # ``static inline``, not ``inline``: the unit defines and calls this function itself, and an
    # inline function with external linkage may not reference the ``static`` index helpers it calls.
    nested = re.search(r"^static inline void \w+\(([^)]*)\)", code, re.MULTILINE)
    assert nested is not None, f"this test needs a nested SDFG function, or it asserts nothing:\n{code}"
    assert "&" not in nested.group(1), f"C has no reference parameters: {nested.group(1)}"

    n = 65
    x = np.arange(n, dtype=np.int64)
    y = np.zeros(n // 2, dtype=np.int64)
    expected = x[0 : 2 * (n // 2) : 2] + x[1 : 2 * (n // 2) : 2]
    run_c(sdfg, code, {"x": x, "y": y, "N": n}, "mprc_halves")
    assert_matches({"y": expected}, {"y": y}, "mprc_halves")

    cxx_sdfg = c_halves.to_sdfg(simplify=True)
    cxx_sdfg.name = "mprc_halves_cxx"
    cxx = render_sdfg(cxx_sdfg)
    y_cxx = np.zeros(n // 2, dtype=np.int64)
    call_standalone(build_standalone(cxx.code, "mprc_halves_cxx"), cxx.sdfg, {"x": x, "y": y_cxx, "N": n})
    assert np.array_equal(y, y_cxx), "the C and C++ renderings of one SDFG disagree"


def test_numeric_typecast_is_a_cast_expression():
    """``dace.float32(k)`` is a C++ functional cast; C needs the cast-expression form."""
    sdfg, code = render_c(c_weighted, "mprc_mixed_types")
    assert "((float)(" in code, f"expected a C cast expression in:\n{code}"
    assert not re.search(r"(?<![\w)])float\(", code), "a functional cast does not parse in C"

    n = 100
    x = np.random.rand(n).astype(np.float32)
    k = np.arange(n, dtype=np.int32)
    y = np.zeros(n, dtype=np.float32)
    run_c(sdfg, code, {"x": x, "k": k, "y": y, "N": n}, "mprc_mixed_types")
    assert_matches({"y": x * k.astype(np.float32)}, {"y": y}, "mprc_mixed_types")
    assert y.dtype == np.float32


def test_matrix_multiply_renders_as_one_blas_call():
    """A matmul is one ``cblas_dgemm``: CPF lowers BLAS nodes to OpenBLAS, which the environment provides."""
    sdfg, code = render_c(c_matmul, "mprc_matmul")
    assert "cblas_dgemm(" in code, "a matmul must render as the OpenBLAS call"
    assert "// BLAS gemm" in code, "the rendering must still say what the call computes"

    m, n = 24, 16
    a = np.random.rand(m, n)
    b = np.random.rand(n, m)
    c = np.zeros((m, m))
    run_c(sdfg, code, {"a": a, "b": b, "c": c, "M": m, "N": n}, "mprc_matmul")
    assert_matches({"c": a @ b}, {"c": c}, "mprc_matmul")


def test_strided_copy_renders_as_a_loop():
    """A non-contiguous copy is where ``dace::CopyND`` would appear."""
    sdfg, code = render_c(c_strided, "mprc_strided_copy")
    assert "for (" in code, "a strided copy cannot be a single memcpy"

    m, n = 9, 14
    a = np.random.rand(m, n)
    b = np.zeros((n, m))
    run_c(sdfg, code, {"a": a, "b": b, "M": m, "N": n}, "mprc_strided_copy")
    assert_matches({"b": a.T}, {"b": b}, "mprc_strided_copy")


def test_scan_keeps_its_parallel_inscan_form():
    """The prefix scan must stay the ``inscan`` form, not degrade to a sequential loop.

    That form IS the parallel scan, and it is the reason the scan helpers exist at all -- a rendering
    that quietly serialized every prefix sum would not be a canonical parallel form. The C helper is a
    function typed for its input, output and seed, so its directives are plain ``#pragma`` lines.
    """
    sdfg, code = render_c(c_prefix, "mprc_scan")
    assert re.search(r"cpf_scan_incl_sum_float64_float64_float64\(x, y, 0L, \(long\)\(N\), \(double\)\(0\)\);", code), (
        f"this test needs the typed scan helper, or it asserts nothing:\n{code}"
    )
    assert "#pragma omp simd reduction(inscan, +:acc)" in code, "the scan must keep its inscan clause"
    assert "#pragma omp scan inclusive(acc)" in code
    assert "#define" not in code and "_Pragma" not in code and "typeof" not in code, code

    n = 512
    x = np.random.rand(n)
    y = np.zeros(n)
    run_c(sdfg, code, {"x": x, "y": y, "N": n}, "mprc_scan")
    assert_matches({"y": np.cumsum(x)}, {"y": y}, "mprc_scan")


def test_output_builds_without_warnings():
    """``-Wall -Wextra`` clean under the C driver, including every unused typed helper it emits."""
    _, code = render_c(c_clamp, "mprc_clamp")
    assert "cpf_max_float64(" in code and "cpf_min_float64(" in code, f"min/max must call the double helpers:\n{code}"
    diagnostics = compile_diagnostics(code, "mprc_clamp", language="c")
    assert not diagnostics.strip(), f"CPF C output warns:\n{diagnostics}"


def test_rendering_is_deterministic():
    """The same SDFG renders to the same C text twice; CPF output exists to be read and diffed."""
    first = render_c(c_scale_add, "mprc_determinism")[1]
    second = render_c(c_scale_add, "mprc_determinism")[1]
    assert first == second, "CPF rendered the same SDFG two different ways"


def test_fp32_maths_does_not_double_round():
    """``<math.h>`` is not type-generic: bare ``sqrt`` on a float promotes to double and rounds twice.

    So the fp32 call has to reach ``sqrtf``. Asserted twice over, because either half alone is weak:
    the emitted call must BE ``sqrtf`` for a ``float``, and the C result must be BIT-identical
    to the C++ rendering of the same SDFG, which calls ``std::sqrt(float)``.
    """
    sdfg, code = render_c(c_fp32_maths, "mprc_fp32")
    assert re.search(r"\bsqrtf\(", code), f"a float argument must call sqrtf, not promote to double:\n{code}"
    assert not re.search(r"\bsqrt\(", code), f"the double sqrt must not be reached for a float:\n{code}"

    n = 257
    # Values whose fp32 square root is NOT representable, so a double rounding is observable.
    x = (np.arange(1, n + 1, dtype=np.float32) * np.float32(1.0000001)).astype(np.float32)
    y = np.zeros(n, dtype=np.float32)
    run_c(sdfg, code, {"x": x, "y": y, "N": n}, "mprc_fp32")

    cxx_sdfg = c_fp32_maths.to_sdfg(simplify=True)
    cxx_sdfg.name = "mprc_fp32_cxx"
    cxx = render_sdfg(cxx_sdfg)
    y_cxx = np.zeros(n, dtype=np.float32)
    call_standalone(build_standalone(cxx.code, "mprc_fp32_cxx"), cxx.sdfg, {"x": x, "y": y_cxx, "N": n})
    assert np.array_equal(y.view(np.uint32), y_cxx.view(np.uint32)), (
        "the C rendering rounded differently from the C++ one, which is what a promotion to double does"
    )


def test_complex_header_macro_is_undefined():
    """``<complex.h>`` defines ``I``, which is a plausible loop-index name in scientific code."""
    _, code = render_c(c_scale_add, "mprc_undef_i")
    assert "#include <complex.h>" in code, "this test asserts nothing unless complex.h is included"
    include = code.index("#include <complex.h>")
    undef = code.index("#undef I")
    assert include < undef, "the macro must be removed AFTER the header that defines it"
    assert undef < code.index("void mprc_undef_i("), "and before any code that could use the name"


@dace.program
def c_named_i(I: dace.float64[N], y: dace.float64[N]):
    for i in dace.map[0:N]:
        y[i] = I[i] * 2.0


def test_a_container_named_i_still_renders_and_runs():
    """The reason ``#undef I`` exists, exercised end to end rather than asserted on the text."""
    sdfg, code = render_c(c_named_i, "mprc_named_i")
    assert re.search(r"\bI\b", code), "this test needs the container name to survive into the output"

    n = 48
    data = np.random.rand(n)
    y = np.zeros(n)
    run_c(sdfg, code, {"I": data, "y": y, "N": n}, "mprc_named_i")
    assert_matches({"y": data * 2.0}, {"y": y}, "mprc_named_i")


def test_gpu_schedules_are_refused_with_a_reason():
    """CPF renders one host unit in either language."""

    sdfg = c_scale_add.to_sdfg(simplify=True)
    sdfg.name = "mprc_gpu"
    sdfg.apply_gpu_transformations()
    with pytest.raises(NotImplementedError, match=r"one translation unit.*'hip' language"):
        cpf(sdfg, language="c")


@pytest.mark.parametrize("language", ["c++", "c"])
def test_language_selects_the_dialect(language):
    """``dace.cpf`` and ``render`` take the same argument, and ``'c++'`` stays the default."""
    sdfg = c_scale_add.to_sdfg(simplify=True)
    sdfg.name = "mprc_language_%s" % ("cxx" if language == "c++" else "c")
    assert cpf(sdfg, language=language) == render_sdfg(sdfg, language=language).code
    if language == "c++":
        assert cpf(sdfg) == cpf(sdfg, language="c++"), "the default must not have moved"


def test_an_unknown_language_is_refused():
    """A typo must name what is available rather than silently rendering C++."""
    sdfg = c_scale_add.to_sdfg(simplify=True)
    sdfg.name = "mprc_bad_language"
    with pytest.raises(ValueError, match=r"\['c', 'c\+\+', 'cuda', 'hip'\]"):
        cpf(sdfg, language="fortran")


# the index helper, probed directly
#
# A helper that mis-parses its argument or narrows it is a WRONG ANSWER, not a compile error, so
# both are probed by building and RUNNING the generated helper rather than by matching its text.
# These outlived the macro they were written for: the spelling changed, the arithmetic did not.

_HELPER_PROBE = """
#include <stdint.h>
static inline int64_t cpf_probe_max_l(int64_t a, int64_t b) {{ return (a > b) ? a : b; }}
#define probe_max(a, b) _Generic((a) + (b), long: cpf_probe_max_l)(a, b)
{helper}
void probe(int64_t * out) {{ out[0] = {call}; }}
"""


@pytest.mark.parametrize(
    "call,expected",
    [
        ("probe_idx(2 + 1, 5)", 3 * 10 + 5),
        ("probe_idx(probe_max(3L, 7L), 5)", 7 * 10 + 5),
    ],
    ids=["compound-argument", "call-argument-with-a-comma"],
)
def test_index_helper_parses_its_arguments(call, expected):
    """``A_idx(i + 1, j)`` must mean what it says, and a comma inside a call is not a hazard.

    Both were macro hazards that a function cannot have -- which is the point of the change, and
    the reason the two cases are still RUN rather than deleted: they are the arithmetic the render
    depends on, and they have to keep giving the same answers whatever the helper is spelled as.
    """
    with cpf_lowering.dialect_scope(cpf_lowering.Dialect.STANDALONE_C):
        helper = format_index_helper("unused", "int64_t", "probe_idx", ["__d0", "__d1"], "((10 * __d0) + __d1)")
    assert helper.startswith("static inline int64_t probe_idx("), (
        f"the C dialect must emit a function, not a macro: {helper}"
    )

    code = _HELPER_PROBE.format(helper=helper, call=call)
    library = ctypes.CDLL(compile_standalone(code, "cpf_idx_probe", language="c"))
    out = np.zeros(1, dtype=np.int64)
    library.probe.argtypes = [ctypes.c_void_p]
    library.probe.restype = None
    library.probe(ctypes.c_void_p(out.ctypes.data))
    assert out[0] == expected, f"{call} expanded to a different expression than it reads as"


def test_index_helper_computes_in_int64():
    """The C++ helper returns ``int64_t``; the C one must too, or a large extent overflows."""
    with cpf_lowering.dialect_scope(cpf_lowering.Dialect.STANDALONE_C):
        helper = format_index_helper("unused", "int64_t", "probe_idx", ["__d0", "__d1"], "((10 * __d0) + __d1)")
    code = _HELPER_PROBE.format(helper=helper, call="probe_idx(300000000, 7)")
    library = ctypes.CDLL(compile_standalone(code, "cpf_idx_width", language="c"))
    out = np.zeros(1, dtype=np.int64)
    library.probe.argtypes = [ctypes.c_void_p]
    library.probe.restype = None
    library.probe(ctypes.c_void_p(out.ctypes.data))
    assert out[0] == 3000000007, "the index arithmetic wrapped through 32 bits"


# the typed min/max helpers

_MINMAX_PROBE = """
#include <stdint.h>
{definitions}
void probe({ctype} * out, {ctype} a, {ctype} b) {{ out[0] = {call}; }}
"""

#: ``(numpy dtype, C type, dace type, a, b)``. The int64 pair is the one that matters: both values
#: are exactly representable in double but their DIFFERENCE is not, so a helper that widened through
#: double would return the wrong one of the two. The uint64 pair is above ``INT64_MAX``.
MINMAX_CASES = [
    (np.int32, "int32_t", "int32", np.int32(-2147483648), np.int32(2147483647)),
    (np.int64, "int64_t", "int64", np.int64(2**53 + 1), np.int64(2**53 + 2)),
    (np.uint64, "uint64_t", "uint64", np.uint64(2**63 + 1), np.uint64(2**63)),
    (np.float32, "float", "float32", np.float32(1.5), np.float32(-2.25)),
    (np.float64, "double", "float64", 1.5, -2.25),
]


def run_minmax(helper, label, dtype, ctype, a, b):
    """``helper(a, b)``, built from the definition CPF emits for it and run."""
    definitions = "\n".join(cpf_lowering.definitions_for({helper}, cpf_lowering.Dialect.STANDALONE_C))
    code = _MINMAX_PROBE.format(definitions=definitions, ctype=ctype, call="%s(a, b)" % helper)
    library = ctypes.CDLL(compile_standalone(code, label, language="c"))
    out = np.zeros(1, dtype=dtype)
    scalar = np.ctypeslib.as_ctypes_type(dtype)
    library.probe.argtypes = [ctypes.c_void_p, scalar, scalar]
    library.probe.restype = None
    library.probe(ctypes.c_void_p(out.ctypes.data), a, b)
    return out[0]


@pytest.mark.parametrize("dtype,ctype,dace_type,a,b", MINMAX_CASES, ids=[case[2] for case in MINMAX_CASES])
@pytest.mark.parametrize("name", ["cpf_max", "cpf_min"])
def test_the_typed_minmax_helper_compares_at_its_full_width(name, dtype, ctype, dace_type, a, b):
    """The helper a printer names for a type must compare at that type, or two wide values collapse."""
    helper = "%s_%s" % (name, dace_type)
    got = run_minmax(helper, "cpf_width_" + helper, dtype, ctype, a, b)
    expected = max(a, b) if name == "cpf_max" else min(a, b)
    assert got == expected, f"{helper}({a!r}, {b!r}) gave {got!r}, expected {expected!r}"


#: ``(helper, a, b, expected)``. ``b`` wins only by comparing strictly better, so a tie and a false
#: comparison against NaN keep ``a`` -- down to the sign of a zero, which ``fmax`` does not promise.
FIRST_OPERAND_CASES = [
    ("cpf_max_float64", np.nan, 1.0, np.nan),
    ("cpf_max_float64", 1.0, np.nan, 1.0),
    ("cpf_min_float64", np.nan, 1.0, np.nan),
    ("cpf_min_float64", 1.0, np.nan, 1.0),
    ("cpf_max_float64", 0.0, -0.0, 0.0),
    ("cpf_max_float64", -0.0, 0.0, -0.0),
    ("cpf_min_float64", 0.0, -0.0, 0.0),
    ("cpf_min_float64", -0.0, 0.0, -0.0),
]


@pytest.mark.parametrize(
    "helper,a,b,expected",
    FIRST_OPERAND_CASES,
    ids=["%s(%r,%r)" % (helper, a, b) for helper, a, b, _ in FIRST_OPERAND_CASES],
)
def test_the_typed_minmax_keeps_the_first_operand_on_a_tie_or_a_nan(helper, a, b, expected):
    """Python's ``max``/``min`` keep the earlier operand, and the runtime and the C++ dialect do too."""
    label = "cpf_first_%s_%d" % (helper, FIRST_OPERAND_CASES.index((helper, a, b, expected)))
    got = run_minmax(helper, label, np.float64, "double", a, b)
    same = (np.isnan(got) and np.isnan(expected)) or (got == expected and np.signbit(got) == np.signbit(expected))
    assert same, f"{helper}({a!r}, {b!r}) gave {got!r}, expected {expected!r}"


@pytest.mark.parametrize(
    "types",
    [("complex128", "float64"), ("float16", "float64"), None, ("float64", None)],
    ids=["complex", "float16", "untyped", "one-untyped"],
)
def test_a_minmax_the_c_dialect_cannot_type_is_refused_not_guessed(types):
    """No dispatch macro is left to reject such a call at compile time, so the printer has to refuse
    it; picking a helper anyway would convert the operands to a type they do not have."""
    with pytest.raises(NotImplementedError):
        cpf_lowering.lowering_for("Max", ("a", "b"), cpf_lowering.Dialect.STANDALONE_C, types)


def test_a_typed_minmax_helper_is_a_function_not_a_macro():
    """The rendered unit carries no macros, so the helper a printer calls must be a plain function."""
    for helper, definition in cpf_lowering.C_TYPED_MINMAX_DEFINITIONS.items():
        assert "#define" not in definition and "_Generic" not in definition, f"{helper}: {definition}"


@pytest.mark.parametrize("operation", ["min", "max"])
def test_a_c_minmax_resolution_folds_through_the_typed_helper_and_keeps_the_accumulator(operation):
    """The code generator prints a resolution itself, so its operand types come from the accumulator
    and the value rather than from a printer. The accumulator is the FIRST operand, which a tie, a NaN
    and a signed zero must leave in place."""
    name = f"cpf_c_wcr_{operation}"
    rendering = render_sdfg(wcr_sdfg(name, f"lambda p, q: {operation}(p, q)", length=6), language="c")
    sdfg, code = rendering.sdfg, rendering.code
    assert f"cpf_{operation}_float64(" in code, f"the resolution does not call the double helper:\n{code}"
    assert not re.search(r"\bcpf_(min|max)\(", code), f"the untyped dispatch name survived:\n{code}"

    a = np.array([np.nan, 1.0, -0.0, 0.0, 3.0, 2.0])
    out = np.array([1.0, np.nan, 0.0, -0.0, 3.0, 5.0])
    fold = min if operation == "min" else max
    expected = np.array([fold(accumulated, value) for accumulated, value in zip(out, a)])
    run_c(sdfg, code, {"a": a, "out": out}, name)
    for index, (got, want) in enumerate(zip(out, expected)):
        same = (np.isnan(got) and np.isnan(want)) or (got == want and np.signbit(got) == np.signbit(want))
        assert same, f"element {index}: {operation}({expected[index]!r}) folded to {got!r}, Python gives {want!r}"


# the C verify() gate

#: ``(label, a line of C++ the C dialect must never emit)``. Each one BUILDS inside the DaCe tree,
#: so only this gate stands between it and a translation unit the C driver rejects.
LEAKS = [
    ("std", "x = std::max(a, b);"),
    ("template", "template <typename T> T f(T x) { return x; }"),
    ("extern-c", 'extern "C" void kernel(double * x)'),
    ("new", "p = new (std::align_val_t(64)) double[n];"),
    ("delete", "::operator delete[](p, std::align_val_t(64));"),
    ("constexpr-function", "static constexpr inline int64_t a_idx(int64_t __d0) { return __d0; }"),
    ("consteval-function", "static consteval inline int64_t a_size() { return 12; }"),
    ("reference-parameter", "inline void nest(const double&  x, double&  y) {"),
]


@pytest.mark.parametrize("label,line", LEAKS, ids=[label for label, _ in LEAKS])
def test_the_c_gate_rejects_each_cpp_construct(label, line):
    """Every construct the C dialect had to replace is caught by name, on the finished text."""
    with pytest.raises(RuntimeError, match="not self-contained"):
        cpf_module.verify(line + "\n", "probe", cpf_lowering.Dialect.STANDALONE_C)


#: What the C gate must NOT reject. A gate with a false positive gets disabled, so the two shapes
#: that look like a banned pattern are pinned here: ``constexpr`` on an OBJECT is how CPF emits an
#: SDFG constant in C23, and a bitwise ``&`` between two operands is not a reference declarator.
ACCEPTED = [
    ("constexpr-object", "constexpr double ztw1 = 1329.31;"),
    ("bitwise-and", "if (exponent & 1) { result *= base; }"),
    ("address-of-argument", "nest(&(x[0]), &(y[i]));"),
]


@pytest.mark.parametrize("label,line", ACCEPTED, ids=[label for label, _ in ACCEPTED])
def test_the_c_gate_accepts_what_the_c_dialect_emits(label, line):
    """The gate's own output must pass it."""
    cpf_module.verify(line + "\n", "probe", cpf_lowering.Dialect.STANDALONE_C)


def test_the_cpp_gate_still_allows_the_cpp_constructs():
    """The C table applies to the C dialect only; C++ output is unchanged."""
    for _, line in LEAKS:
        cpf_module.verify(line + "\n", "probe", cpf_lowering.Dialect.STANDALONE)


def thread_local_sdfg(name: str) -> dace.SDFG:
    """A parallel map with a ``CPU_ThreadLocal`` transient, which is allocated per OpenMP thread."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("a", [64], dace.float64)
    sdfg.add_array("b", [64], dace.float64)
    sdfg.add_array(
        "scratch",
        [8],
        dace.float64,
        transient=True,
        storage=dace.StorageType.CPU_ThreadLocal,
        lifetime=dace.AllocationLifetime.SDFG,
    )
    state = sdfg.add_state()
    entry, exit_node = state.add_map("outer", {"i": "0:64"}, schedule=dace.ScheduleType.CPU_Multicore)
    stage = state.add_tasklet("stage", {"i_"}, {"o"}, "o = i_ * 2.0")
    reread = state.add_tasklet("reread", {"i_"}, {"o"}, "o = i_ + 1.0")
    scratch = state.add_access("scratch")
    state.add_memlet_path(state.add_access("a"), entry, stage, dst_conn="i_", memlet=dace.Memlet("a[i]"))
    state.add_edge(stage, "o", scratch, None, dace.Memlet("scratch[0]"))
    state.add_edge(scratch, None, reread, "i_", dace.Memlet("scratch[0]"))
    state.add_memlet_path(reread, exit_node, state.add_access("b"), src_conn="o", memlet=dace.Memlet("b[i]"))
    return sdfg


def test_thread_local_storage_allocates_with_aligned_alloc():
    """``CPU_ThreadLocal`` builds its allocation on its own branch, which once bypassed the C form.

    The branch emitted a ``new``-expression directly instead of going through the statement builder
    every other storage uses, so C rendering produced a C++ allocation that the gate caught but
    could not spell. Both dialects are asserted, because the fix must not move the C++ output.
    """
    rendering = render_sdfg(thread_local_sdfg("cpf_c_threadlocal"), validate=False, language="c")
    assert "aligned_alloc(64," in rendering.code, "the thread-local allocation did not reach the C form"
    assert "free(scratch)" in rendering.code, "the matching free did not reach the C form"
    assert "#pragma omp threadprivate(scratch)" in rendering.code, "the storage stopped being thread-local"
    assert_standalone(rendering.code, "cpf_c_threadlocal", language="c")

    cpp = render_sdfg(thread_local_sdfg("cpf_cpp_threadlocal"), validate=False).code
    assert "new (std::align_val_t(64))" in cpp, "the C++ allocation changed shape"

    a = np.random.rand(64)
    b = np.zeros(64)
    call_standalone(
        build_standalone(rendering.code, "cpf_c_threadlocal", language="c"), rendering.sdfg, {"a": a, "b": b}
    )
    assert np.allclose(b, a * 2.0 + 1.0)


@dace.program
def c_gramschmidt(A: dace.float64[M, N], Q: dace.float64[M, N], R: dace.float64[N, N]):
    for k in range(N):
        nrm = np.dot(A[:, k], A[:, k])
        R[k, k] = np.sqrt(nrm)
        Q[:, k] = A[:, k] / R[k, k]
        R[k, k + 1 :] = Q[:, k] @ A[:, k + 1 :]
        A[:, k + 1 :] = A[:, k + 1 :] - Q[:, k][:, None] * R[k, k + 1 :][None, :]


# Reproducer: CPF fixes from the llr40 and scicomp prerender (f91e1cfe51)
def test_a_library_expansion_writing_a_scalar_takes_a_pointer_in_c():
    """The ``Dot`` inside gramschmidt's loop expands into a function that writes its result through a
    scalar connector. That expansion happens after the signature scalars are promoted, so it reached C
    as ``double& _result``; the promotion now sees it, and the result still reaches ``R``."""
    sdfg, code = render_c(c_gramschmidt, "cpf_c_gramschmidt")
    nested = re.findall(r"^static inline void \w+\(([^)]*)\)", code, re.MULTILINE)
    assert nested, f"this test needs a nested SDFG function, or it asserts nothing:\n{code}"
    assert not any("&" in params for params in nested), nested
    m, n = 12, 7
    A = np.random.default_rng(0).random((m, n)) + np.eye(m, n)
    Q, R = np.zeros((m, n)), np.zeros((n, n))
    want_Q, want_R = np.linalg.qr(A)
    signs = np.sign(np.diag(want_R))
    run_c(sdfg, code, {"A": A.copy(), "Q": Q, "R": R, "M": m, "N": n}, "cpf_c_gramschmidt")
    assert_matches({"Q": want_Q * signs, "R": want_R * signs[:, None]}, {"Q": Q, "R": R}, "cpf_c_gramschmidt")


def accumulating_copy_sdfg(name: str) -> dace.SDFG:
    """``out[2:N+2] += a[0:N]`` as ONE array-to-array edge carrying the accumulation."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("out", [N + 2], dace.float64)
    state = sdfg.add_state()
    memlet = dace.Memlet(data="a", subset="0:N", other_subset="2:N+2", wcr="lambda x, y: x + y")
    state.add_edge(state.add_read("a"), None, state.add_write("out"), None, memlet)
    return sdfg


@pytest.mark.parametrize("language", ["c", "c++"])
# Reproducer: CPF fixes from the llr40 and scicomp prerender (f91e1cfe51)
def test_an_accumulating_copy_renders_as_a_map_without_the_runtime(language: str):
    """An accumulating copy is a reduction, so no copy node takes it and the generator fell back to
    ``dace::CopyND::Accumulate``, refusing icon_scatter, seissol_tensor_contraction and spmm."""
    name = "cpf_accumulating_copy_%s" % language.replace("+", "x")
    rendering = render_sdfg(accumulating_copy_sdfg(name), language=language)
    assert "CopyND" not in rendering.code, rendering.code
    assert_standalone(rendering.code, name, language=language)
    n = 37
    a, out = np.random.default_rng(0).random(n), np.random.default_rng(1).random(n + 2)
    expected = out.copy()
    expected[2:] += a
    library = build_standalone(rendering.code, name, language=language)
    call_standalone(library, rendering.sdfg, {"a": a, "out": out, "N": n})
    assert_matches({"out": expected}, {"out": out}, name)


@pytest.mark.parametrize("language", ["c", "c++"])
# Reproducer: CPF fixes from the llr40 and scicomp prerender (f91e1cfe51)
def test_a_one_element_accumulating_copy_from_a_scalar_renders_without_the_runtime(language: str):
    """``out[3] += s`` from a Scalar: no map can index the scalar end, so it is one accumulating tasklet."""
    name = "cpf_scalar_accumulate_%s" % language.replace("+", "x")
    sdfg = dace.SDFG(name)
    sdfg.add_scalar("s", dace.float64)
    sdfg.add_array("out", [8], dace.float64)
    state = sdfg.add_state()
    memlet = dace.Memlet(data="s", subset="0", other_subset="3", wcr="lambda x, y: x + y")
    state.add_edge(state.add_read("s"), None, state.add_write("out"), None, memlet)
    rendering = render_sdfg(sdfg, language=language)
    assert "CopyND" not in rendering.code, rendering.code
    out = np.arange(8.0)
    call_standalone(build_standalone(rendering.code, name, language=language), rendering.sdfg, {"s": 2.5, "out": out})
    assert_matches({"out": np.arange(8.0) + np.eye(8)[3] * 2.5}, {"out": out}, name)


def find_first_sdfg(name: str, implementation: str):
    """An SDFG whose only node is the search an early-exit loop would lower to.

    Built from the library node rather than from a ``@dace.program`` with a ``break`` so that the
    test pins CPF against the node's own contract: which expansion ran, and what its C++ body says.
    """
    sdfg = dace.SDFG(name)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("out", [1], dace.int64)
    state = sdfg.add_state()
    node = FindFirst("ff", predicate="_a[__i] > 0.5", begin=0, end=N)
    node.implementation = implementation
    node.add_in_connector("_a", dace.pointer(dace.float64))
    state.add_node(node)
    state.add_edge(state.add_read("a"), None, node, "_a", dace.Memlet.from_array("a", sdfg.arrays["a"]))
    state.add_edge(node, "_out_idx", state.add_write("out"), None, dace.Memlet("out[0]"))
    return sdfg


#: Where the predicate fires, and the answer each position must produce. ``None`` is the no-hit
#: case, whose answer is the exclusive end -- the one a search that forgot its sentinel gets wrong.
#: The span is well past a single chunk, so the parallel expansion really does split it.
FIND_FIRST_SPAN = 100000
FIND_FIRST_HITS = (0, 1, 517, FIND_FIRST_SPAN - 1, None)


def find_first_input(hit):
    """``(a, expected)`` for a search whose predicate fires at ``hit`` and nowhere else."""
    a = np.zeros(FIND_FIRST_SPAN)
    if hit is not None:
        a[hit] = 1.0
    return a, FIND_FIRST_SPAN if hit is None else hit


@pytest.mark.parametrize("implementation", ["Auto", "CPU"])
def test_find_first_becomes_a_function_over_the_names_its_predicate_reads_in_c(implementation):
    """C has no lambda, so the search is a function of its own taking what the predicate reads.

    The predicate is pasted into that function's innermost loop, so the C form is asserted directly: no
    lambda survives, the call site assigns the function's answer, the array the predicate reads is a
    typed parameter, and the predicate still reads the index under the name the expansion subscripted
    with.
    """
    sdfg = find_first_sdfg("cpf_c_find_first_%s" % implementation.lower(), implementation)
    rendering = render_sdfg(sdfg, language="c")
    code = rendering.code
    assert "[&]" not in code, "a C++ lambda survived into the C rendering"
    call = re.search(r"out\[0\] = (cpf_find_first_\w+)\(\(0\), \(N\), (?:true|false), a\);", code)
    assert call is not None, f"the search did not become a call to its own C function:\n{code}"
    assert (
        "static inline long long %s(long long cpf_ff_begin, long long cpf_ff_end, bool cpf_ff_parallel, "
        "const double *a) {" % call.group(1)
    ) in code, code
    assert "const long long cpf_ff_v = (a[__i] > 0.5) ? __i : cpf_ff_end;" in code, code
    assert "schedule(dynamic, 1)" in code, "the C search lost its cancelling parallel form"
    assert "#define" not in code and "_Pragma" not in code, code

    assert_standalone(code, "cpf_c_find_first", language="c")
    library = build_standalone(code, "cpf_c_find_first_%s" % implementation.lower(), language="c")
    for hit in FIND_FIRST_HITS:
        a, expected = find_first_input(hit)
        out = np.zeros(1, dtype=np.int64)
        call_standalone(library, rendering.sdfg, {"a": a, "out": out, "N": FIND_FIRST_SPAN})
        assert out[0] == expected, f"search over a predicate firing at {hit} answered {out[0]}, not {expected}"


def test_custom_conflict_resolution_needs_no_lambda_in_c():
    """A custom WCR inlines its body, because C has nothing else to put there.

    The C++ path could have kept the runtime's shape -- unparse the resolution as a lambda and pass
    it to ``wcr_custom<T>::reduce``. C has neither, so the body is substituted at the AST into the
    accumulating statement. The C++ spelling in
    :func:`tests.codegen.cpf.test_emission.test_non_conflicting_wcr_renders_without_the_reduction_runtime`
    is asserted to be the same text; what is pinned HERE is that nothing lambda-shaped survives into
    a translation unit a C compiler has to accept, and that the inlined arithmetic still runs.
    """
    rendering = render_sdfg(wcr_sdfg("cpf_c_resolve", "lambda p, q: p * q + 1.0"), language="c")
    assert "out[i] = ((out[i] * (y)) + 1.0);" in rendering.code, "the resolution must be inlined"
    assert "[] (" not in rendering.code, "the C++ lambda spelling from unparse_cr must not reach the C dialect"

    rng = np.random.default_rng(0)
    a, out = rng.random(32) + 0.5, rng.random(32) + 0.5
    expected = out * a + 1.0
    run_c(rendering.sdfg, rendering.code, {"a": a, "out": out}, "cpf_c_resolve")
    assert_matches({"out": expected}, {"out": out}, "cpf_c_resolve")


@dace.program
def c_scatter(a: dace.float64[N], b: dace.float64[N], ip: dace.int32[N]):
    for i in range(N):
        a[ip[i]] = b[i]


def scatter_sdfg(name: str) -> dace.SDFG:
    """``a[ip[i]] = b[i]`` with the runtime permutation guard the parallelizer needs inserted."""
    sdfg = c_scatter.to_sdfg(simplify=True)
    sdfg.name = name
    insert_scatter_guard(sdfg, "ip")
    return sdfg


#: A fill small enough that the ``Auto`` selector keeps the single-call CPU expansion rather than
#: the OpenMP element map, so these tests reach the expansion whose body they are about.
FILL_EXTENT = 32


def fill_sdfg(name: str, value, dtype=dace.float64) -> dace.SDFG:
    """An SDFG whose one node fills a contiguous host array with ``value``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("B", [FILL_EXTENT], dtype, storage=dace.dtypes.StorageType.CPU_Heap)
    state = sdfg.add_state("main")
    node = FillLibraryNode(name="fill_b", value=value)
    state.add_edge(
        node, FillLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_access("B"), None, dace.Memlet("B[0:%d]" % FILL_EXTENT)
    )
    return sdfg


def test_a_zero_fill_renders_without_the_cxx_standard_library():
    """The single-call fill is ``std::fill_n``, which C cannot name and libstdc++ is what turns
    into a memset. A zero double is byte-splat, so the C dialect spells that memset itself."""
    rendering = render_sdfg(fill_sdfg("cpf_c_fill_zero", 0.0), language="c")
    code = rendering.code
    assert_standalone(code, "cpf_c_fill_zero", language="c")
    assert re.search(r"memset\(B, 0, \(%d\) \* sizeof\(B\[0\]\)\);" % FILL_EXTENT, code), (
        f"a byte-splat fill must be one memset:\n{code}"
    )

    b = np.full(FILL_EXTENT, 7.0)
    call_standalone(build_standalone(code, "cpf_c_fill_zero", language="c"), rendering.sdfg, {"B": b})
    assert_matches({"B": np.zeros(FILL_EXTENT)}, {"B": b}, "cpf_c_fill_zero")


def test_a_non_byte_splat_fill_renders_as_a_loop_rather_than_a_memset():
    """``memset`` writes ONE byte over the range, so it can only express a value whose object
    representation repeats that byte. ``1.0`` is ``3ff0000000000000`` and does not."""
    rendering = render_sdfg(fill_sdfg("cpf_c_fill_one", 1.0), language="c")
    code = rendering.code
    assert_standalone(code, "cpf_c_fill_one", language="c")
    assert "memset(B" not in code, f"1.0 is not byte-splat, so memset would write the wrong value:\n{code}"
    assert re.search(
        r"for \(long long __fill_i = 0; __fill_i < \(%d\); \+\+__fill_i\) "
        r"\{ B\[__fill_i\] = 1\.0; \}" % FILL_EXTENT,
        code,
    ), f"the fill must be a loop:\n{code}"

    b = np.zeros(FILL_EXTENT)
    call_standalone(build_standalone(code, "cpf_c_fill_one", language="c"), rendering.sdfg, {"B": b})
    assert_matches({"B": np.ones(FILL_EXTENT)}, {"B": b}, "cpf_c_fill_one")


def test_the_scatter_guard_renders_without_the_dace_runtime():
    """The guard's duplicate check is ``dace::detect_collision``, a runtime template CPF may not
    name. C has neither the template nor the overload pair, so the call names the function CPF
    instantiates for the index and tag types, and the scatter it guards still writes what the index
    says."""
    sdfg = scatter_sdfg("cpf_c_scatter_guard")
    rendering = render_sdfg(sdfg, language="c")
    code = rendering.code
    assert_standalone(code, "cpf_c_scatter_guard", language="c")
    # This guard aborts, so it asks for the exact answer: the parallel form reports a collision unchecked on one thread
    assert re.search(r"\w+ = cpf_detect_collision_int32_int64\(ip, \(N\), \w+, \(N\), false\);", code), (
        f"the check did not become a call to the typed C function:\n{code}"
    )
    assert "static inline long long cpf_detect_collision_int32_int64(const int32_t *idx," in code, code
    assert "reduction(| : c)" in code, "the C check lost its OR-reduced verify pass"
    assert "#define" not in code, code

    n = 64
    ip = np.random.default_rng(0).permutation(n).astype(np.int32)
    a, b = np.zeros(n), np.random.default_rng(1).random(n)
    expected = np.zeros(n)
    expected[ip] = b
    call_standalone(
        build_standalone(code, "cpf_c_scatter_guard", language="c"), rendering.sdfg, {"a": a, "b": b, "ip": ip, "N": n}
    )
    assert_matches({"a": expected}, {"a": a}, "cpf_c_scatter_guard")


@pytest.mark.parametrize("ctype", ["int64_t", "int", "double", "size_t"])
def test_a_cast_carried_through_a_symbolic_expression_renders_as_a_c_cast(ctype):
    """Sympy carries an unknown function by its name, so a cast that has been through a symbolic
    expression reaches the printer as a CALL to the type. That spelling is a C++ functional cast,
    and C has none -- a rendering that kept it is text no C compiler accepts."""
    expression = dace.symbolic.pystr_to_symbolic("%s(x) + 3" % ctype)
    with cpf_lowering.dialect_scope(cpf_lowering.Dialect.STANDALONE_C):
        assert sym2cpp(expression) == "(((%s)(x)) + 3)" % ctype
    # C++ has the functional cast, so its spelling is the one the printers already emit.
    with cpf_lowering.dialect_scope(cpf_lowering.Dialect.STANDALONE):
        assert sym2cpp(expression) == "(%s(x) + 3)" % ctype


@dace.program
def c_complex_scatter(idx: dace.int64[N], val: dace.complex128[N], out: dace.complex128[N]):
    for i in dace.map[0:N]:
        out[idx[i]] += val[i]


@dace.program
def c_real_scatter(idx: dace.int64[N], val: dace.float64[N], out: dace.float64[N]):
    for i in dace.map[0:N]:
        out[idx[i]] += val[i]


def test_a_conflicting_complex_accumulation_takes_one_atomic_per_component_and_a_real_one_one_atomic():
    """OpenMP ``atomic`` accepts only real arithmetic scalars; ``double _Complex`` under it does not
    compile, which refused quantum espresso's exchange kernel. A complex ``+`` accumulation adds each
    component under its own atomic -- never a critical section; a real one keeps the one atomic."""
    sdfg, code = render_c(c_complex_scatter, "cpf_c_complex_scatter")
    assert code.count("#pragma omp atomic update") == 2 and "critical" not in code, code
    rng = np.random.default_rng(0)
    idx = rng.integers(0, 32, size=256).astype(np.int64)
    val = rng.random(256) + 1j * rng.random(256)
    out = np.zeros(256, dtype=np.complex128)
    expected = np.zeros(256, dtype=np.complex128)
    np.add.at(expected, idx, val)
    run_c(sdfg, code, {"idx": idx, "val": val, "out": out, "N": 256}, "cpf_c_complex_scatter")
    assert_matches({"out": expected}, {"out": out}, "cpf_c_complex_scatter")
    _, real_code = render_c(c_real_scatter, "cpf_c_real_scatter")
    assert "#pragma omp atomic update\n" in real_code and "critical" not in real_code, real_code


@dace.program
def c_complex_sum(x: dace.complex128[N], out: dace.complex128[1]):
    out[0] = np.sum(x)


@dace.program
def c_real_sum(x: dace.float64[N], out: dace.float64[1]):
    out[0] = np.sum(x)


def render_c_array_reductions(program, name: str):
    """``(sdfg, code)`` for ``program`` rendered as C with array reductions on, as canonicalize sets them."""
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name = name
    rendering = render_sdfg(sdfg, language="c")
    return rendering.sdfg, rendering.code


def test_a_complex_sum_tree_reduces_through_its_own_declared_c_reduction():
    """C refuses ``declare reduction(+ : double _Complex ...)``: ``double _Complex`` is predeclared
    arithmetic, so the complex tree reduction did not compile. The combiner takes its own identifier
    and a C initializer; a real sum keeps OpenMP's built-in ``+``."""
    sdfg, code = render_c_array_reductions(c_complex_sum, "cpf_c_complex_sum")
    assert (
        "#pragma omp declare reduction(cpf_cadd : double _Complex : omp_out += omp_in) initializer(omp_priv = 0)"
    ) in code, code
    assert "reduction(cpf_cadd:" in code and "critical" not in code, code
    rng = np.random.default_rng(0)
    x = rng.random(1000) + 1j * rng.random(1000)
    out = np.zeros(1, dtype=np.complex128)
    run_c(sdfg, code, {"x": x, "out": out, "N": 1000}, "cpf_c_complex_sum")
    assert_matches({"out": np.array([x.sum()])}, {"out": out}, "cpf_c_complex_sum")
    _, real_code = render_c_array_reductions(c_real_sum, "cpf_c_real_sum")
    assert "reduction(+:" in real_code and "declare reduction" not in real_code, real_code


def test_a_map_holding_a_conflicting_accumulation_renders_without_simd():
    """vexx_k's complex scatter reaches a conflicting accumulation through the loop body, whose atomics
    keep ``simd`` off the map: it stays ``parallel for``; a conflict-free map keeps ``simd``."""
    _, code = render_c(c_complex_scatter, "cpf_c_scatter_no_simd")
    pragmas = [line.strip() for line in code.splitlines() if line.strip().startswith("#pragma omp")]
    assert "#pragma omp atomic update" in pragmas and "critical" not in code, pragmas
    assert any(p.startswith("#pragma omp parallel for") for p in pragmas), pragmas
    assert not any("simd" in p for p in pragmas), pragmas
    full_source, clean = render_c(c_scale_add, "cpf_c_scale_add_simd")
    assert any(line.strip().startswith("#pragma omp parallel for simd") for line in clean.splitlines()), clean


def test_a_literal_integer_power_of_an_untyped_symbol_renders_as_a_c_product():
    """A nested SDFG's symbol mapping can reach the printer as the text ``nh ** 2``, with no type for
    ``nh``. C spells ``ipow`` as one helper per type, so the rendering refused the whole unit
    (quantum espresso's exchange kernel); a product needs no type at all."""
    with cpf_lowering.dialect_scope(cpf_lowering.Dialect.STANDALONE_C):
        assert sym2cpp("nh**2") == "((nh) * (nh))"
        assert sym2cpp("nh**2 + 1") == "(((nh) * (nh)) + 1)"
    # The runtime keeps its ipow; only C needed the product.
    with cpf_lowering.dialect_scope(cpf_lowering.Dialect.RUNTIME):
        assert sym2cpp("nh**2") == "(dace::math::ipow(nh, 2))"


def test_the_expression_cache_does_not_serve_cpp_text_to_a_c_rendering():
    """``pyexpr2cpp`` is memoized, so the dialect has to reach its key. Canonicalization prints
    expressions under the RUNTIME dialect long before CPF renders; without the dialect in the key
    the first spelling wins for the life of the process and the C rendering reads back a C++
    functional cast, which no C compiler accepts."""
    expression = "int64_t(cache_order_probe) + 1"
    assert pyexpr2cpp(expression) == "(int64_t(cache_order_probe) + 1)"
    with cpf_lowering.dialect_scope(cpf_lowering.Dialect.STANDALONE_C):
        assert pyexpr2cpp(expression) == "(((int64_t)(cache_order_probe)) + 1)"


def test_a_cast_in_an_extent_renders_a_c_cast_expression_in_the_size_helper():
    """The C sibling of the C++ extent-helper case. C has no functional cast, so the helper must
    carry the cast-expression form -- and this is the control that says the C++ fix did not move
    the C spelling."""
    rendering = render_sdfg(cast_extent_sdfg("cpf_c_cast_extent"), language="c")
    code = rendering.code
    assert_standalone(code, "cpf_c_cast_extent", language="c")
    assert "static_cast" not in code, "static_cast is not a C construct"
    assert "((int64_t)(la))" in code, f"the C dialect spells the cast as a cast expression:\n{code}"

    la, lb = 5, 7
    rng = np.random.default_rng(0)
    a, out = rng.random(la + lb + 1), np.zeros(la + lb + 1)
    library = build_standalone(code, "cpf_c_cast_extent", language="c")
    call_standalone(library, rendering.sdfg, {"a": a, "out": out, "la": la, "lb": lb})
    assert_matches({"out": a * 2.0}, {"out": out}, "cpf_c_cast_extent")


#: ``(dialect, the text the cast must print as)``. The runtime entry is the one that must NOT move:
#: it is what every non-CPF caller already gets.
ATTRIBUTE_CAST_FORMS = {
    cpf_lowering.Dialect.RUNTIME: "(dace::int64(la) + 1)",
    cpf_lowering.Dialect.STANDALONE: "(int64_t(la) + 1)",
    cpf_lowering.Dialect.STANDALONE_C: "(((int64_t)(la)) + 1)",
}


@pytest.mark.parametrize("dialect", sorted(ATTRIBUTE_CAST_FORMS, key=lambda d: d.value), ids=lambda d: d.value)
def test_a_dace_typed_cast_on_an_interstate_edge_is_spelled_by_the_dialect(dialect):
    """A tasklet body's ``dace.int64(x)`` is rewritten to the bare ctype before any printer sees it;
    an interstate edge's is not, and printed as ``dace::int64(x)`` it slips past the
    self-containment gate -- the whole-unit type rename turns it into the C++ functional cast
    ``int64_t(x)``, which is valid C++ and is not C, so the C form is served and does not build."""
    sdfg = dace.SDFG("cpf_attribute_cast_%s" % dialect.value)
    sdfg.add_array("a", [4], dace.float64)
    with cpf_lowering.dialect_scope(dialect):
        rendered = unparse_interstate_edge("dace.int64(la) + 1", sdfg)
    assert rendered == ATTRIBUTE_CAST_FORMS[dialect], rendered


def test_a_min_over_a_dace_typed_cast_calls_the_helper_typed_for_the_cast():
    """``min(jmax, dace.int64(all_end[i]))`` on an interstate edge prints its cast as ``(int64_t)(...)``.
    The C printer resolved no type for that operand, so it could not pick a typed ``cpf_min`` and
    refused the whole unit (quantum espresso's exchange kernel)."""
    sdfg = dace.SDFG("cpf_min_over_cast")
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_symbol("i", dace.int64)
    sdfg.add_array("x", [4], dace.int32)
    with cpf_lowering.dialect_scope(cpf_lowering.Dialect.STANDALONE_C):
        rendered = unparse_interstate_edge("min(n, dace.int64(x[i]))", sdfg)
    assert rendered == "cpf_min_int64(n, ((int64_t)(x[i])))", rendered


@dace.program
def c_complex_literal(x: dace.complex128[N], y: dace.complex128[N]):
    for k in range(N):
        y[k] = 0j
        y[k] += x[k] * (1 - 2j)


def test_a_complex_literal_in_a_tasklet_body_is_built_component_wise():
    """A tasklet body's complex literal printed as ``double _Complex(re, im)`` is a C++ functional cast,
    which no C compiler accepts; C calls the unit's builder function for the literal's width."""
    name = "cpf_c_complex_literal"
    sdfg, code = render_c(c_complex_literal, name)
    assert "cpf_complex128(" in code and "CMPLX" not in code, code
    n = 16
    rng = np.random.default_rng(0)
    x = rng.random(n) + 1j * rng.random(n)
    y = np.zeros(n, dtype=np.complex128)
    run_c(sdfg, code, {"x": x, "y": y, "N": n}, name)
    assert_matches({"y": x * (1 - 2j)}, {"y": y}, name)


@pytest.mark.parametrize(
    "value,builder",
    [(np.complex64(1 - 2j), "cpf_complex64"), (np.complex128(1 - 2j), "cpf_complex128")],
    ids=["complex64", "complex128"],
)
def test_a_complex_constant_keeps_its_width_in_c(value, builder: str):
    """A ``double _Complex`` builder would widen a complex64 constant, so each width has its own."""
    with cpf_lowering.dialect_scope(cpf_lowering.Dialect.STANDALONE_C):
        assert cppunparse(ast.Constant(value=value), expr_semicolon=False) == "%s(1.0, -2.0)" % builder
        assert sym2cpp(value) == "%s(1.0, -2.0)" % builder
    assert "#define" not in cpf_lowering.C_INLINE_DEFINITIONS[builder]


@dace.program
def fft_1d_forward(x: dace.complex128[N], y: dace.complex128[N]):
    for k in range(N):
        y[k] = 0j
        for m in range(N):
            y[k] += x[m] * np.exp(-1j * (2.0 * 3.141592653589793 * k * m / np.float64(N)))


@pytest.mark.parametrize("language", ["c", "c++"])
def test_a_complex_exponential_keeps_its_imaginary_part(language: str):
    """fft_1d's transform: C's ``exp`` takes a ``double``, so a complex argument dispatched to it
    compiles and silently drops its imaginary part; C must call ``cexp``."""
    name = "cpf_fft_1d_forward_%s" % language.replace("+", "x")
    sdfg = fft_1d_forward.to_sdfg(simplify=True)
    sdfg.name = name
    rendering = render_sdfg(sdfg, language=language)
    assert_standalone(rendering.code, name, language=language)
    n = 16
    rng = np.random.default_rng(0)
    x = rng.random(n) + 1j * rng.random(n)
    y = np.zeros(n, dtype=np.complex128)
    call_standalone(build_standalone(rendering.code, name, language=language), rendering.sdfg, {"x": x, "y": y, "N": n})
    k, m = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    assert_matches({"y": (x[m] * np.exp(-2j * np.pi * k * m / n)).sum(axis=1)}, {"y": y}, name)


@dace.program
def c_modf_frexp(x: dace.float64[N], i: dace.float64[N], f: dace.float64[N], m: dace.float64[N], e: dace.int32[N]):
    f[:], i[:] = np.modf(x)
    m[:], e[:] = np.frexp(x)


def test_out_parameter_ufuncs_call_the_typed_helper_and_compute_what_numpy_does():
    """``np.modf`` / ``np.frexp`` are expression statements over inlined array accesses, typed only by the
    keyword remover; the C call must name the helper for their element type and pass each output's
    address, since C has no references and the unit carries no dispatch macro. numpy is the oracle for
    which output receives which part."""
    sdfg, code = render_c(c_modf_frexp, "mprc_modf_frexp")
    assert re.search(r"\bcpf_np_modf_float64\(", code) and re.search(r"\bcpf_np_frexp_float64\(", code), code
    assert "#define" not in code, f"the out-parameter helpers must not reach the unit as macros:\n{code}"

    n = 33
    x = np.random.default_rng(0).uniform(-8.0, 8.0, n)
    rendered = {"i": np.zeros(n), "f": np.zeros(n), "m": np.zeros(n), "e": np.zeros(n, dtype=np.int32)}
    run_c(sdfg, code, {"x": x.copy(), "N": n, **rendered}, "mprc_modf_frexp")

    fractional, integral = np.modf(x)
    mantissa, exponent = np.frexp(x)
    for name, want in (("i", integral), ("f", fractional), ("m", mantissa), ("e", exponent)):
        assert np.array_equal(rendered[name], want), f"{name}: CPF gives {rendered[name]}, numpy {want}"


def test_an_interstate_read_of_an_array_element_is_typed_in_c():
    """An interstate assignment that reads an array element (amg_setup's compaction loop hoists
    ``abs_x = Abs(cur[i])``) gives the C dialect no argument type unless the container supplies it."""
    sdfg = dace.SDFG("cpf_c_interstate_element_abs")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    first = sdfg.add_state("first", is_start_block=True)
    second = sdfg.add_state("second")
    sdfg.add_edge(first, second, dace.InterstateEdge(assignments={"magnitude": "Abs(A[2])"}))
    tasklet = second.add_tasklet("store", {}, {"o"}, "o = magnitude")
    second.add_edge(tasklet, "o", second.add_write("out"), None, dace.Memlet("out[0]"))

    code = render_sdfg(sdfg, language="c").code

    assert "fabs(" in code, code


def test_a_tasklet_call_on_a_symbol_an_interstate_edge_binds_is_typed_in_c():
    """gromacs clamps with ``max(rsq_0, b)`` where ``rsq_0`` is bound on an interstate edge ahead of the
    tasklet: it sits in no scoped table, so C could not pick the typed ``max`` without framecode's declaration."""
    sdfg = dace.SDFG("cpf_c_interstate_symbol_max")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    first = sdfg.add_state("first", is_start_block=True)
    middle = sdfg.add_state("middle")
    last = sdfg.add_state("last")
    sdfg.add_edge(first, middle, dace.InterstateEdge())
    sdfg.add_edge(middle, last, dace.InterstateEdge(assignments={"nearest": "A[1]"}))
    tasklet = last.add_tasklet("clamp", {}, {"o"}, "o = max(nearest, 1.5)")
    last.add_edge(tasklet, "o", last.add_write("out"), None, dace.Memlet("out[0]"))

    code = render_sdfg(sdfg, language="c").code

    assert "cpf_max_float64(" in code, code


@dace.program
def c_masked_store(a: dace.float64[N], eps: dace.float64, replacement: dace.float64):
    a[a <= eps] = replacement


def test_a_dynamic_scalar_read_binds_by_value_in_c():
    """correlation's ``stddev[stddev <= eps] = 1.0`` reads its value through a dynamic memlet, which the
    generator bound as a C++ reference that no C compiler accepts."""
    name = "cpf_c_masked_store"
    sdfg, code = render_c(c_masked_store, name)
    a = np.linspace(-1.0, 1.0, 9)
    expected = np.where(a <= 0.25, 7.0, a)
    run_c(sdfg, code, {"a": a, "eps": 0.25, "replacement": 7.0, "N": a.size}, name)
    assert_matches({"a": expected}, {"a": a}, name)


@dace.program
def c_fft_roundtrip(x: dace.complex128[N], y: dace.complex128[N], z: dace.complex128[N]):
    y[:] = np.fft.fft(x)
    z[:] = np.fft.ifft(y)


def test_the_pure_dft_types_its_local_across_statements_and_builds_its_twiddle_in_c():
    """fft_1d: the pure DFT's tasklet declares ``exponent`` in one statement and passes it to ``cos`` in the
    next, then builds the twiddle as ``decltype(b)(re, im)``; C must still know the local's type and call the
    complex builder."""
    name = "cpf_c_fft_roundtrip"
    sdfg, code = render_c(c_fft_roundtrip, name)
    assert "decltype" not in code, code
    n = 12
    rng = np.random.default_rng(3)
    x = rng.random(n) + 1j * rng.random(n)
    y, z = np.zeros(n, dtype=np.complex128), np.zeros(n, dtype=np.complex128)
    run_c(sdfg, code, {"x": x, "y": y, "z": z, "N": n}, name)
    assert_matches({"y": np.fft.fft(x), "z": np.fft.ifft(np.fft.fft(x))}, {"y": y, "z": z}, name)


def test_a_host_without_fftw3_renders_the_fft_as_the_pure_dft():
    """The render compiles its unit against this machine's headers, so on a host without FFTW3 an FFT rendered as
    an ``fftw_*`` call fails that check every time (``fftw3.h: No such file or directory`` on ault); the node's own
    DFT expansion renders and computes the same transform."""
    from dace.libraries.fft.environments.fftw3 import FFTW3

    name = "cpf_c_pure_fft"
    installed = FFTW3.is_installed
    FFTW3.is_installed = staticmethod(lambda: False)
    cpf_module.host_vendor_implementations.cache_clear()
    try:
        sdfg, code = render_c(c_fft_roundtrip, name)
    finally:
        FFTW3.is_installed = installed
        cpf_module.host_vendor_implementations.cache_clear()
    assert "fftw3.h" not in code and "fftw_" not in code, code
    n = 12
    x = np.random.default_rng(4).random(n) + 1j * np.random.default_rng(5).random(n)
    y, z = np.zeros(n, dtype=np.complex128), np.zeros(n, dtype=np.complex128)
    run_c(sdfg, code, {"x": x, "y": y, "z": z, "N": n}, name)
    assert_matches({"y": np.fft.fft(x), "z": np.fft.ifft(np.fft.fft(x))}, {"y": y, "z": z}, name)


@dace.program
def c_scatter_accumulate(bins: dace.float64[N], src: dace.float64[N], ip: dace.int32[N]):
    for i in dace.map[0:N]:
        bins[ip[i]] += src[i]


def test_a_scatter_sized_by_its_iteration_space_takes_atomics_not_an_array_reduction():
    """scatter_accum_dup: an array-section reduction over ``bins[0:N]`` gives every thread a private ``N``-element
    copy, which crashed at the benchmark size under its memory cap; such a section takes atomics."""
    name = "cpf_c_scatter_accumulate"
    sdfg, code = render_c_array_reductions(c_scatter_accumulate, name)
    assert "reduction(+:bins" not in code and "#pragma omp atomic" in code, code
    n = 64
    rng = np.random.default_rng(5)
    src, ip = rng.random(n), rng.integers(0, n // 4, n).astype(np.int32)
    bins = np.zeros(n)
    expected = bins.copy()
    np.add.at(expected, ip, src)
    run_c(sdfg, code, {"bins": bins, "src": src, "ip": ip, "N": n}, name)
    assert_matches({"bins": expected}, {"bins": bins}, name)


def test_a_stack_array_the_frame_allocates_is_cast_in_c():
    """warpx_esirkepov_deposition: a forced register array sized on an interstate edge is ``alloca``'d once per
    frame, and that pointer was cast with a ``static_cast``, which C has no spelling for."""
    name = "cpf_c_frame_alloca"
    sdfg = split_declaration_sdfg(name, False, dace.StorageType.Register(force=True))
    rendering = render_sdfg(sdfg, language="c")
    assert "tmp = (double*)(__builtin_alloca_with_align(" in rendering.code, rendering.code
    a, b = np.random.default_rng(1).random(8), np.zeros(8)
    run_c(rendering.sdfg, rendering.code, {"a": a, "b": b, "N": 8}, name)
    assert_matches({"b": a + 1.0}, {"b": b}, name)


def test_a_map_bounded_by_a_power_casts_its_bound_in_c():
    """spgemm_hash: a loop whose bound is a power of a symbol an interstate edge binds casts it to the loop's integer
    type, which was the C++ functional cast ``int64_t(...)``; C needs the cast expression."""
    name = "cpf_c_power_bound"
    sdfg = dace.SDFG(name)
    sdfg.add_array("a", (N,), dace.float64)
    sdfg.add_array("bins", (1,), dace.int64)
    init = sdfg.add_state("init", is_start_block=True)
    state = sdfg.add_state_after(init, "fill", assignments={"k": "bins[0]"})
    extent = dace.subsets.Range([(0, 2 * sympy.Pow(2, sympy.Max(0, dace.symbol("k", dace.int64))) - 1, 1)])
    state.add_mapped_tasklet("fill", {"i": extent}, {}, "o = 1.0", {"o": dace.Memlet("a[i]")}, external_edges=True)
    rendering = render_sdfg(sdfg, language="c")
    assert re.search(r"i < \(int\w*\)\(", rendering.code), rendering.code
    a = np.zeros(8)
    run_c(rendering.sdfg, rendering.code, {"a": a, "bins": np.array([2]), "N": 8}, name)
    assert_matches({"a": np.ones(8)}, {"a": a}, name)


def register_accumulator_sdfg(name: str) -> dace.SDFG:
    """``f[i, :] += x[i, :]`` through a register ``acc[3]`` that one WCR copy resolves into the outer map's exit, as
    ``accumulate_in_registers`` leaves it."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("x", (N, 3), dace.float64)
    sdfg.add_array("f", (N, 3), dace.float64)
    sdfg.add_transient("acc", (3,), dace.float64, storage=dace.StorageType.Register)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("outer", {"i": "0:N"}, schedule=dace.ScheduleType.CPU_Multicore)
    inner_entry, inner_exit = state.add_map("fill", {"j": "0:3"}, schedule=dace.ScheduleType.Sequential)
    tasklet = state.add_tasklet("move", {"inp"}, {"out"}, "out = inp")
    acc, f = state.add_access("acc"), state.add_write("f")
    state.add_memlet_path(
        state.add_read("x"), entry, inner_entry, tasklet, dst_conn="inp", memlet=dace.Memlet("x[i, j]")
    )
    state.add_memlet_path(tasklet, inner_exit, acc, src_conn="out", memlet=dace.Memlet("acc[j]"))
    exit_node.add_in_connector("IN_f")
    exit_node.add_out_connector("OUT_f")
    add = "lambda a, b: a + b"
    state.add_edge(acc, None, exit_node, "IN_f", dace.Memlet(data="f", subset="i, 0:3", other_subset="0:3", wcr=add))
    state.add_edge(exit_node, "OUT_f", f, None, dace.Memlet(data="f", subset="0:N, 0:3", wcr=add))
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("language", ["c", "c++"])
def test_an_accumulating_copy_into_a_scope_exit_becomes_tasklets(language: str):
    """examinimd: a register accumulator resolved into the outer map's exit by a WCR copy was emitted as
    ``dace::CopyND::Accumulate``, which no standalone unit can name."""
    name = "cpf_register_accumulator_%s" % language.replace("+", "x")
    rendering = render_sdfg(register_accumulator_sdfg(name), language=language)
    assert_standalone(rendering.code, name, language=language)
    rng = np.random.default_rng(2)
    x, f = rng.random((5, 3)), rng.random((5, 3))
    expected = f + x
    call_standalone(build_standalone(rendering.code, name, language=language), rendering.sdfg, {"x": x, "f": f, "N": 5})
    assert_matches({"f": expected}, {"f": f}, name)


if __name__ == "__main__":
    test_entry_point_has_no_language_linkage()
    test_two_dimensional_index_helper_carries_the_stride()
    test_wcr_folds_into_an_openmp_reduction()
    test_heap_transients_use_aligned_alloc_and_free()
    test_maths_calls_the_math_h_function_for_the_argument_type()
    test_a_nested_sdfg_function_takes_no_reference_and_agrees_with_cpp()
    test_numeric_typecast_is_a_cast_expression()
    test_matrix_multiply_renders_as_one_blas_call()
    test_strided_copy_renders_as_a_loop()
    test_scan_keeps_its_parallel_inscan_form()
    test_output_builds_without_warnings()
    test_rendering_is_deterministic()
    test_fp32_maths_does_not_double_round()
    test_complex_header_macro_is_undefined()
    test_a_container_named_i_still_renders_and_runs()
    test_gpu_schedules_are_refused_with_a_reason()
    test_language_selects_the_dialect("c++")
    test_language_selects_the_dialect("c")
    test_an_unknown_language_is_refused()
    test_index_helper_parses_its_arguments("probe_idx(2 + 1, 5)", 3 * 10 + 5)
    test_index_helper_parses_its_arguments("probe_idx(probe_max(3L, 7L), 5)", 7 * 10 + 5)
    test_index_helper_computes_in_int64()
    for minmax_name in ("cpf_max", "cpf_min"):
        for minmax_case in MINMAX_CASES:
            test_the_typed_minmax_helper_compares_at_its_full_width(minmax_name, *minmax_case)
    for first_operand_case in FIRST_OPERAND_CASES:
        test_the_typed_minmax_keeps_the_first_operand_on_a_tie_or_a_nan(*first_operand_case)
    test_a_minmax_the_c_dialect_cannot_type_is_refused_not_guessed(("complex128", "float64"))
    test_a_minmax_the_c_dialect_cannot_type_is_refused_not_guessed(("float16", "float64"))
    test_a_minmax_the_c_dialect_cannot_type_is_refused_not_guessed(None)
    test_a_minmax_the_c_dialect_cannot_type_is_refused_not_guessed(("float64", None))
    test_a_typed_minmax_helper_is_a_function_not_a_macro()
    test_a_c_minmax_resolution_folds_through_the_typed_helper_and_keeps_the_accumulator("min")
    test_a_c_minmax_resolution_folds_through_the_typed_helper_and_keeps_the_accumulator("max")
    for leak_label, leak_line in LEAKS:
        test_the_c_gate_rejects_each_cpp_construct(leak_label, leak_line)
    for accepted_label, accepted_line in ACCEPTED:
        test_the_c_gate_accepts_what_the_c_dialect_emits(accepted_label, accepted_line)
    test_the_cpp_gate_still_allows_the_cpp_constructs()
    test_thread_local_storage_allocates_with_aligned_alloc()
    test_a_library_expansion_writing_a_scalar_takes_a_pointer_in_c()
    test_an_accumulating_copy_renders_as_a_map_without_the_runtime("c")
    test_an_accumulating_copy_renders_as_a_map_without_the_runtime("c++")
    test_a_one_element_accumulating_copy_from_a_scalar_renders_without_the_runtime("c")
    test_a_one_element_accumulating_copy_from_a_scalar_renders_without_the_runtime("c++")
    test_find_first_becomes_a_function_over_the_names_its_predicate_reads_in_c("Auto")
    test_find_first_becomes_a_function_over_the_names_its_predicate_reads_in_c("CPU")
    test_custom_conflict_resolution_needs_no_lambda_in_c()
    test_a_zero_fill_renders_without_the_cxx_standard_library()
    test_a_non_byte_splat_fill_renders_as_a_loop_rather_than_a_memset()
    test_the_scatter_guard_renders_without_the_dace_runtime()
    for cast_ctype in ("int64_t", "int", "double", "size_t"):
        test_a_cast_carried_through_a_symbolic_expression_renders_as_a_c_cast(cast_ctype)
    test_a_conflicting_complex_accumulation_takes_one_atomic_per_component_and_a_real_one_one_atomic()
    test_a_complex_sum_tree_reduces_through_its_own_declared_c_reduction()
    test_a_map_holding_a_conflicting_accumulation_renders_without_simd()
    test_a_literal_integer_power_of_an_untyped_symbol_renders_as_a_c_product()
    test_the_expression_cache_does_not_serve_cpp_text_to_a_c_rendering()
    test_a_cast_in_an_extent_renders_a_c_cast_expression_in_the_size_helper()
    for cast_dialect in ATTRIBUTE_CAST_FORMS:
        test_a_dace_typed_cast_on_an_interstate_edge_is_spelled_by_the_dialect(cast_dialect)
    test_a_min_over_a_dace_typed_cast_calls_the_helper_typed_for_the_cast()
    test_a_complex_literal_in_a_tasklet_body_is_built_component_wise()
    test_a_complex_constant_keeps_its_width_in_c(np.complex64(1 - 2j), "cpf_complex64")
    test_a_complex_constant_keeps_its_width_in_c(np.complex128(1 - 2j), "cpf_complex128")
    test_a_complex_exponential_keeps_its_imaginary_part("c")
    test_a_complex_exponential_keeps_its_imaginary_part("c++")
    test_out_parameter_ufuncs_call_the_typed_helper_and_compute_what_numpy_does()
    test_an_interstate_read_of_an_array_element_is_typed_in_c()
    test_a_tasklet_call_on_a_symbol_an_interstate_edge_binds_is_typed_in_c()
    test_a_dynamic_scalar_read_binds_by_value_in_c()
    test_the_pure_dft_types_its_local_across_statements_and_builds_its_twiddle_in_c()
    test_a_host_without_fftw3_renders_the_fft_as_the_pure_dft()
    test_a_scatter_sized_by_its_iteration_space_takes_atomics_not_an_array_reduction()
    test_a_stack_array_the_frame_allocates_is_cast_in_c()
    test_a_map_bounded_by_a_power_casts_its_bound_in_c()
    test_an_accumulating_copy_into_a_scope_exit_becomes_tasklets("c")
    test_an_accumulating_copy_into_a_scope_exit_becomes_tasklets("c++")
