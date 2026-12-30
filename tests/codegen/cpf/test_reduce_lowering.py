# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``Reduce`` renders through its OpenMP CPU lowering: CPF spells ``dace::reduce`` as a ``reduction`` loop.

Rendered through ``pure`` instead, a full reduction is a parallel loop with a ``critical`` section per element,
which made canonicalized argmax_value take about half a second for six million doubles.
"""

import re

import numpy as np
import pytest

import dace
from dace.codegen import cpf
from dace.sdfg.state import LoopRegion
from tests.codegen.cpf.conftest import build_standalone, call_standalone

N = dace.symbol("N", dace.int64)
M = dace.symbol("M", dace.int64)
B = dace.symbol("B", dace.int64)
L = dace.symbol("L", dace.int64)


@dace.program
def full_max(a: dace.float64[N], out: dace.float64[1]):
    out[0] = np.max(a)


@dace.program
def full_sum(a: dace.int32[N], out: dace.int32[1]):
    out[0] = np.sum(a)


@dace.program
def complex_sum(a: dace.complex128[N], out: dace.complex128[1]):
    out[0] = np.sum(a)


@dace.program
def row_min(a: dace.float64[M, N], out: dace.float64[M]):
    out[:] = np.min(a, axis=1)


@pytest.mark.parametrize("language", ["c", "c++"])
@pytest.mark.parametrize(
    ("program", "clause", "dtype", "reference"),
    [
        (full_max, "reduction(cpf_max_or_nan:acc)", np.float64, lambda a: np.array([a.max()])),
        (full_sum, "reduction(+:acc)", np.int32, lambda a: np.array([a.sum()], dtype=np.int32)),
    ],
    ids=["max", "sum"],
)
def test_a_full_reduction_is_one_openmp_reduction_loop(language, program, clause, dtype, reference):
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name = f"cpf_reduce_{program.name}_{'c' if language == 'c' else 'cpp'}"
    a = (np.random.default_rng(3).random(1000) * 1000).astype(dtype)
    out = np.zeros(1, dtype=dtype)

    rendering = cpf.render(sdfg, language=language)
    call_standalone(
        build_standalone(rendering.code, sdfg.name, language=language),
        rendering.sdfg,
        {"a": a, "out": out, "N": a.size},
    )

    assert clause in rendering.code and "critical" not in rendering.code, rendering.code
    operator = clause.removeprefix("reduction(").split(":")[0].removeprefix("cpf_")
    assert f"// reduction: {operator} of a[0:N] over every axis into " in rendering.code, rendering.code
    assert np.array_equal(out, reference(a))


@pytest.mark.parametrize("language", ["c", "c++"])
def test_a_reduction_under_its_parallel_output_loop_folds_each_row_sequentially(language):
    sdfg = row_min.to_sdfg(simplify=True)
    sdfg.name = f"cpf_reduce_row_min_{'c' if language == 'c' else 'cpp'}"
    a = np.random.default_rng(4).random((7, 33))
    out = np.zeros(7)

    rendering = cpf.render(sdfg, language=language)
    call_standalone(
        build_standalone(rendering.code, sdfg.name, language=language),
        rendering.sdfg,
        {"a": a, "out": out, "M": 7, "N": 33},
    )

    assert "reduce_seq_min" in rendering.code and "critical" not in rendering.code, rendering.code
    assert np.array_equal(out, a.min(axis=1))


@dace.program
def slab_max(a: dace.float64[B, L, N], out: dace.float64[1]):
    out[0] = np.max(a[:, 2, :])


@dace.program
def slab_any(a: dace.bool_[B, L, N], out: dace.bool_[1]):
    out[0] = np.any(a[:, 2, :])


def slab(dtype):
    rng = np.random.default_rng(6)
    if dtype == np.bool_:
        a = np.zeros((40, 5, 33), dtype=np.bool_)
        a[37, 2, 31] = True
        return a
    return rng.random((40, 5, 33))


@pytest.mark.parametrize("language", ["c", "c++"])
@pytest.mark.parametrize(
    ("program", "clause", "dtype", "reference"),
    [
        (slab_max, r"omp parallel for.* reduction\(cpf_max_or_nan:", np.float64, lambda a: a[:, 2, :].max()),
        (slab_any, r"omp parallel for.* reduction\(\|\|:", np.bool_, lambda a: a[:, 2, :].any()),
    ],
    ids=["max", "any"],
)
def test_a_reduction_over_a_strided_slab_forks_once_over_its_rows(language, program, clause, dtype, reference):
    """The rows of ``a[:, 2, :]`` are not one contiguous run: the team shares the rows out, each row folds
    sequentially. A parallel entry per row forked once per row (ICON's levelmask, 27,000 regions per call)."""
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name = f"cpf_reduce_{program.name}_{'c' if language == 'c' else 'cpp'}"
    a = slab(dtype)
    out = np.zeros(1, dtype=dtype)

    rendering = cpf.render(sdfg, language=language)
    call_standalone(
        build_standalone(rendering.code, sdfg.name, language=language),
        rendering.sdfg,
        {"a": a, "out": out, "B": a.shape[0], "L": a.shape[1], "N": a.shape[2]},
    )

    assert rendering.code.count("omp parallel") == 1 and re.search(clause, rendering.code), rendering.code
    assert "reduce_seq_" in rendering.code, rendering.code
    assert out[0] == reference(a)


def test_a_c_form_using_bool_builds_before_c23():
    """gcc 14 defaults to ``gnu17``, where ``bool`` needs ``<stdbool.h>``."""
    sdfg = slab_any.to_sdfg(simplify=True)
    sdfg.name = "cpf_reduce_slab_any_gnu17"
    a = slab(np.bool_)
    out = np.zeros(1, dtype=np.bool_)

    rendering = cpf.render(sdfg, language="c")
    library = build_standalone(rendering.code, sdfg.name, language="c", extra_flags=("-std=gnu17",))
    call_standalone(library, rendering.sdfg, {"a": a, "out": out, "B": 40, "L": 5, "N": 33})

    assert out[0]


@pytest.mark.parametrize("language", ["c", "c++"])
def test_a_complex_sum_reduces_through_the_combiner_it_declares(language):
    sdfg = complex_sum.to_sdfg(simplify=True)
    sdfg.name = f"cpf_reduce_complex_sum_{'c' if language == 'c' else 'cpp'}"
    rng = np.random.default_rng(5)
    a = rng.random(500) + 1j * rng.random(500)
    out = np.zeros(1, dtype=np.complex128)

    rendering = cpf.render(sdfg, language=language)
    call_standalone(
        build_standalone(rendering.code, sdfg.name, language=language),
        rendering.sdfg,
        {"a": a, "out": out, "N": a.size},
    )

    assert "reduction(cpf_cadd:acc)" in rendering.code and "critical" not in rendering.code, rendering.code
    assert np.allclose(out, [a.sum()], rtol=1e-12)


def nested_total_sdfg(name: str) -> dace.SDFG:
    """``out[k] = 1.5 + sum(t[k, :, :])``: a nested SDFG folds row after row into the one value it hands back."""
    sizes = ("B", "L", "N")
    rows = dace.SDFG("rows")
    for symbol in (*sizes, "k"):
        rows.add_symbol(symbol, dace.int64)
    rows.add_array("t", [B, L, N], dace.float64)
    rows.add_array("total", [1], dace.float64)
    start = rows.add_state("start", is_start_block=True)
    fill = start.add_tasklet("fill", {}, {"value"}, "value = 1.5")
    start.add_edge(fill, "value", start.add_write("total"), None, dace.Memlet("total[0]"))
    loop = LoopRegion("rows", "r < L", "r", "r = 0", "r = r + 1")
    rows.add_edge(start, loop, dace.InterstateEdge())
    step = loop.add_state("step", is_start_block=True)
    reduce = step.add_reduce("lambda x, y: x + y", None)
    step.add_edge(step.add_read("t"), None, reduce, "_in", dace.Memlet("t[k, r, 0:N]"))
    step.add_edge(reduce, "_out", step.add_write("total"), None, dace.Memlet("total[0]"))

    sdfg = dace.SDFG(name)
    sdfg.add_array("t", [B, L, N], dace.float64)
    sdfg.add_array("out", [B], dace.float64)
    sdfg.add_transient("total", [1], dace.float64)
    state = sdfg.add_state()
    entry, leave = state.add_map("blocks", {"k": "0:B"}, schedule=dace.ScheduleType.CPU_Multicore)
    nested = state.add_nested_sdfg(rows, {"t": None}, {"total": None}, {symbol: symbol for symbol in (*sizes, "k")})
    total = state.add_access("total")
    state.add_memlet_path(state.add_read("t"), entry, nested, dst_conn="t", memlet=dace.Memlet("t[0:B, 0:L, 0:N]"))
    state.add_edge(nested, "total", total, None, dace.Memlet("total[0]"))
    state.add_memlet_path(total, leave, state.add_write("out"), memlet=dace.Memlet("total[0] -> [k]"))
    return sdfg


# Reproducer (never remove): C refused the initial value ``*zexplicit`` of a sum (cloudsc through dace-fortran)
@pytest.mark.parametrize("language", ["c", "c++"])
def test_a_sum_into_the_value_a_nested_sdfg_hands_back_renders_and_runs(language):
    sdfg = nested_total_sdfg(f"cpf_reduce_nested_total_{'c' if language == 'c' else 'cpp'}")
    t = np.random.default_rng(8).random((3, 4, 9))
    out = np.zeros(3)

    rendering = cpf.render(sdfg, language=language)
    call_standalone(
        build_standalone(rendering.code, sdfg.name, language=language),
        rendering.sdfg,
        {"t": t, "out": out, "B": 3, "L": 4, "N": 9},
    )

    if language == "c":
        assert re.search(r"cpf_reduce_seq_sum_float64_float64\(.*, \*\w+\);", rendering.code), rendering.code
    assert np.allclose(out, 1.5 + t.sum(axis=(1, 2)), rtol=1e-12)


def test_a_c_reduction_is_vectorizable_and_keeps_its_value():
    """CPF's C reduce helper carries ``simd`` and a unit-stride loop: without them a strict-FP compiler keeps the
    source's order and runs the sum scalar, 2.6x slower than a raw spelling with split accumulators (E5 sum at one
    thread). The reduction clause is what lets it reassociate."""
    sdfg = full_sum.to_sdfg(simplify=True)
    sdfg.name = "cpf_reduce_simd_sum_c"
    a = (np.random.default_rng(5).random(1000) * 1000).astype(np.int32)
    out = np.zeros(1, dtype=np.int32)
    rendering = cpf.render(sdfg, language="c")
    call_standalone(
        build_standalone(rendering.code, sdfg.name, language="c"), rendering.sdfg, {"a": a, "out": out, "N": a.size}
    )
    assert "#pragma omp parallel for simd reduction(+:acc)" in rendering.code, rendering.code
    assert "if (stride == 1) {" in rendering.code, rendering.code
    assert np.array_equal(out, np.array([a.sum()], dtype=np.int32))


if __name__ == "__main__":
    for lang in ("c", "c++"):
        test_a_full_reduction_is_one_openmp_reduction_loop(
            lang, full_max, "reduction(cpf_max_or_nan:acc)", np.float64, lambda a: np.array([a.max()])
        )
        test_a_full_reduction_is_one_openmp_reduction_loop(
            lang, full_sum, "reduction(+:acc)", np.int32, lambda a: np.array([a.sum()], dtype=np.int32)
        )
        test_a_reduction_under_its_parallel_output_loop_folds_each_row_sequentially(lang)
        test_a_reduction_over_a_strided_slab_forks_once_over_its_rows(
            lang, slab_max, r"omp parallel for.* reduction\(cpf_max_or_nan:", np.float64, lambda a: a[:, 2, :].max()
        )
        test_a_reduction_over_a_strided_slab_forks_once_over_its_rows(
            lang, slab_any, r"omp parallel for.* reduction\(\|\|:", np.bool_, lambda a: a[:, 2, :].any()
        )
        test_a_complex_sum_reduces_through_the_combiner_it_declares(lang)
        test_a_sum_into_the_value_a_nested_sdfg_hands_back_renders_and_runs(lang)
    test_a_c_form_using_bool_builds_before_c23()
    test_a_c_reduction_is_vectorizable_and_keeps_its_value()
