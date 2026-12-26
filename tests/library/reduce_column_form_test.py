# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A reduction over the strided axis into a contiguous output (``max(scores, axis=0)``) lowers to the column form:
blocks of outputs, the reduced rows in order outside, the contiguous outputs vectorized inside."""

import numpy as np
import pytest

import dace

R, C = (dace.symbol(name, dace.int64) for name in ("R", "C"))

WCRS = {"sum": "lambda x, y: x + y", "max": "lambda x, y: max(x, y)", "min": "lambda x, y: min(x, y)"}
IDENTITIES = {"sum": 0.0, "max": float(np.finfo(np.float64).min), "min": float(np.finfo(np.float64).max)}


def column_sdfg(op: str) -> dace.SDFG:
    """``out[c] = op(a[1:R + 1, 0:C], axis=0)`` over a wider ``a``: the input rows are ``C + 3`` apart."""
    sdfg = dace.SDFG(f"reduce_columns_{op}")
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
    assert "for (long _r = 0; _r <" in code, "the reduced rows are not the outer loop"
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


if __name__ == "__main__":
    for name in WCRS:
        test_a_column_reduction_folds_rows_into_contiguous_outputs(name)
