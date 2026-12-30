# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A reduction over the strided axis into a contiguous output (``max(scores, axis=0)``) lowers to the column form:
blocks of outputs, the reduced rows in order outside, the contiguous outputs vectorized inside."""

import re

import numpy as np
import pytest

import dace

R, C = (dace.symbol(name, dace.int64) for name in ("R", "C"))

WCRS = {"sum": "lambda x, y: x + y", "max": "lambda x, y: max(x, y)", "min": "lambda x, y: min(x, y)"}
IDENTITIES = {"sum": 0.0, "max": float(np.finfo(np.float64).min), "min": float(np.finfo(np.float64).max)}


def column_sdfg(op: str) -> dace.SDFG:
    """``out[c] = op(a[1:R + 1, 0:C], axis=0)`` over a wider ``a``: the input rows are ``C + 3`` apart."""
    sdfg = dace.SDFG(f"reduce_columns_{op}")
    sdfg.add_symbol("R", dace.int64)
    sdfg.add_array("a", [R + 1, C + 3], dace.float64)
    sdfg.add_array("out", [C], dace.float64)
    state = sdfg.add_state("main")
    red = state.add_reduce(WCRS[op], [0], IDENTITIES[op])
    red.implementation = "CPU"
    state.add_edge(state.add_read("a"), None, red, "_in", dace.Memlet("a[1:R + 1, 0:C]"))
    state.add_edge(red, "_out", state.add_write("out"), None, dace.Memlet("out[0:C]"))
    return sdfg


@pytest.mark.parametrize("op", ["sum", "max", "min"])
# Reproducer: column max of scores walked a column per output, 0.50x numba (viterbi, L sweep d13c)
def test_a_column_reduction_folds_rows_into_contiguous_outputs(op: str):
    sdfg = column_sdfg(op)
    code = sdfg.generate_code()[0].clean_code
    rows = re.search(r"for \(int\w* _r0 = 0;.*\n\s*#pragma omp simd\n\s*for \(int\w* _o = _b;", code)
    assert rows, "the reduced rows are not the loop around the vectorized outputs"
    assert "#pragma omp parallel for schedule(static)\n" in code, "the blocks of outputs are not shared out"
    assert "::dace::reduce::" not in code, "a column still folds through the per-element entry"

    rng = np.random.default_rng(5)
    a = rng.standard_normal((131, 203))
    a[7, 11] = np.nan
    out = np.zeros(200)
    sdfg(a=a, out=out, R=130, C=200)
    want = {"sum": np.sum, "max": np.max, "min": np.min}[op](a[1:131, :200], axis=0)
    if op != "sum":
        want[11] = {"max": np.max, "min": np.min}[op](np.delete(a[1:131, 11], 6))
    np.testing.assert_allclose(out, want, rtol=1e-12)


# Reproducer (never remove): GCC folded two rows per pass, 1.17x slower (column_sum, CPU gate of bd4ef7c29c)
def test_the_rows_of_a_column_form_are_not_jammed():
    code = column_sdfg("sum").generate_code()[0].clean_code
    (head,) = re.findall(r"^inline void reduce\w*\((.*)\) \{$", code, re.MULTILINE)
    assert "_in" in head and "__restrict__" not in head, head


@pytest.mark.parametrize("axes", [(0, 2), (2,), (0, 1, 2)], ids=["gap", "rows", "slab"])
def test_a_reduce_tasklet_is_a_runtime_call_without_a_loop(axes: tuple[int, ...]):
    """The axes around the contiguous run are maps and loops of the SDFG. A run of infinities stays one."""
    kept = [size for axis, size in enumerate(("R", "4", "C")) if axis not in axes] or ["1"]
    sdfg = dace.SDFG(f"reduce_calls_{len(axes)}_{axes[0]}")
    sdfg.add_array("a", [R, 5, C], dace.float64)
    sdfg.add_array("out", kept, dace.float64)
    state = sdfg.add_state("main")
    red = state.add_reduce(WCRS["max"], list(axes), -np.inf)
    red.implementation = "CPU"
    state.add_edge(state.add_read("a"), None, red, "_in", dace.Memlet("a[0:R, 0:4, 0:C]"))
    whole = ", ".join(f"0:{size}" for size in kept)
    state.add_edge(red, "_out", state.add_write("out"), None, dace.Memlet(f"out[{whole}]"))
    a = np.random.default_rng(6).standard_normal((3, 5, 8))
    a[:, 2] = -np.inf
    if len(axes) == 3:
        a[:] = -np.inf
    want = np.max(a[:, :4], axis=axes)
    out = np.zeros(np.shape(want) or 1)

    red.expand(state)
    calls = [n.code.as_string for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet)]
    sdfg(a=a, out=out, R=3, C=8)

    assert sum("::dace::reduce::seq::max(" in code for code in calls) == 1, calls
    assert not any("for (" in code for code in calls), calls
    np.testing.assert_array_equal(out, np.reshape(want, out.shape))


if __name__ == "__main__":
    test_the_rows_of_a_column_form_are_not_jammed()
    for reduced_axes in ((0, 2), (2,), (0, 1, 2)):
        test_a_reduce_tasklet_is_a_runtime_call_without_a_loop(reduced_axes)
    for name in WCRS:
        test_a_column_reduction_folds_rows_into_contiguous_outputs(name)
