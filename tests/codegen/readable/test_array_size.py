# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``<array>_size`` helpers of the readable CPU generator: heap arrays with a constant or compound size allocate
through ``<array>_size(...)``; a bare single symbol stays inline."""

import re

import numpy as np
import pytest

import dace
from dace.config import Config
from dace.dtypes import StorageType
from tests.codegen.readable.common import assert_bit_exact, code_for, pipeline_sdfg

N, M = dace.symbol("N"), dace.symbol("M")


def nested_same_name_sdfg(name: str) -> dace.SDFG:
    """Outer transient ``T[N*M]`` beside a nested SDFG's transient ``T[N*N]``."""
    inner = dace.SDFG("inner")
    inner.add_array("a", [N], dace.float64)
    inner.add_array("b", [N], dace.float64)
    inner.add_transient("T", [N * N], dace.float64, storage=StorageType.CPU_Heap)
    iw = inner.add_state("write")
    ira, iwt = iw.add_read("a"), iw.add_write("T")
    itk = iw.add_tasklet("w", {"ai"}, {"to"}, "to = ai")
    iw.add_edge(ira, None, itk, "ai", dace.Memlet("a[0]"))
    iw.add_edge(itk, "to", iwt, None, dace.Memlet("T[0]"))
    ir = inner.add_state_after(iw, "read")
    irt, iwb = ir.add_read("T"), ir.add_write("b")
    itk2 = ir.add_tasklet("r", {"ti"}, {"bo"}, "bo = ti")
    ir.add_edge(irt, None, itk2, "ti", dace.Memlet("T[0]"))
    ir.add_edge(itk2, "bo", iwb, None, dace.Memlet("b[0]"))

    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_transient("T", [N * M], dace.float64, storage=StorageType.CPU_Heap)
    main = sdfg.add_state("main")
    nsdfg = main.add_nested_sdfg(inner, {"a"}, {"b"}, {"N": "N"})
    main.add_edge(main.add_read("A"), None, nsdfg, "a", dace.Memlet("A[0:N]"))
    main.add_edge(nsdfg, "b", main.add_write("B"), None, dace.Memlet("B[0:N]"))

    later = sdfg.add_state_after(main, "outer_t")
    outer_t = later.add_access("T")
    seed = later.add_tasklet("seed", {}, {"o"}, "o = 0.0")
    later.add_edge(seed, "o", outer_t, None, dace.Memlet("T[0]"))

    sdfg.validate()
    return sdfg


def size_helper_definition(code: str, array: str) -> str:
    pattern = re.compile(r"(?<!\w)%s_size\(" % re.escape(array))
    lines = [line.strip() for line in code.splitlines() if pattern.search(line) and "return" in line]
    assert lines, "no %s_size helper" % array
    return lines[0]


def allocation_line(code: str, array: str) -> str:
    pattern = re.compile(r"(?<!\w)%s = " % re.escape(array))
    lines = [line.strip() for line in code.splitlines() if "aligned_new_array" in line and pattern.search(line)]
    assert lines, "no aligned allocation of %s" % array
    return lines[0]


def constant_qualifier() -> str:
    return "consteval" if int(str(Config.get("compiler", "cpp_standard")).strip()) >= 20 else "constexpr"


@pytest.mark.parametrize(
    "case, shape, rng, symbols, helper, count",
    [
        (
            "symbolic",
            N * M,
            "0:N*M",
            dict(N=6, M=8),
            "constexpr int64_t T_size(int64_t M, int64_t N) { return (M * N); }",
            "T_size(M, N)",
        ),
        # RelaxIntegerPowers lowers N**2 to the constexpr ipow
        (
            "ipow",
            N * N,
            "0:N*N",
            dict(N=7),
            "constexpr int64_t T_size(int64_t N) { return (dace::math::ipow(N, 2)); }",
            "T_size(N)",
        ),
        ("constant", 200, "0:200", dict(), "int64_t T_size() { return 200; }", "T_size()"),
        ("bare_symbol", N, "0:N", dict(N=64), None, "N"),
    ],
)
def test_heap_size_helper(case, shape, rng, symbols, helper, count):
    alignment = 128 if case == "constant" else 0
    build = lambda name: pipeline_sdfg(
        name, [shape], dict(i=rng), "i", storage=StorageType.CPU_Heap, alignment=alignment
    )
    code = code_for(build, f"size_{case}_code")
    if helper is None:
        assert "T_size" not in code
    else:
        assert helper in size_helper_definition(code, "T")
        if case == "constant":
            assert constant_qualifier() in size_helper_definition(code, "T")
    assert f"dace::aligned_new_array<double>({count}, {alignment or 64})" in allocation_line(code, "T")
    size = int(dace.symbolic.evaluate(shape, symbols))
    base = dict(A=np.random.rand(size), B=np.zeros(size), **symbols)
    out = assert_bit_exact(build, f"size_{case}_run", base)[1]
    assert np.array_equal(out["B"], (base["A"] + 1.0) * 2.0)


def test_distinct_size_helpers_across_nested_sdfgs():
    """The same transient name at two sizes gets one helper per size."""
    base = dict(A=np.random.rand(5), B=np.zeros(5), N=5, M=3)
    experimental = assert_bit_exact(nested_same_name_sdfg, "nestedsize", base)[1]
    assert np.array_equal(experimental["B"][0], base["A"][0])
    code = code_for(nested_same_name_sdfg, "nestedsize_inspect")
    assert "ipow(N, 2)" in size_helper_definition(code, "inner_T")
    assert "(M * N)" in size_helper_definition(code, "T")
    assert "inner_T_size(N)" in allocation_line(code, "inner_T")
    assert "T_size(M, N)" in allocation_line(code, "T")


if __name__ == "__main__":
    for case, shape, rng, symbols, helper, count in [
        (
            "symbolic",
            N * M,
            "0:N*M",
            dict(N=6, M=8),
            "constexpr int64_t T_size(int64_t M, int64_t N) { return (M * N); }",
            "T_size(M, N)",
        ),
        (
            "ipow",
            N * N,
            "0:N*N",
            dict(N=7),
            "constexpr int64_t T_size(int64_t N) { return (dace::math::ipow(N, 2)); }",
            "T_size(N)",
        ),
        ("constant", 200, "0:200", dict(), "int64_t T_size() { return 200; }", "T_size()"),
        ("bare_symbol", N, "0:N", dict(N=64), None, "N"),
    ]:
        test_heap_size_helper(case, shape, rng, symbols, helper, count)
    test_distinct_size_helpers_across_nested_sdfgs()
