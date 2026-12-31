# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A loop that writes the segment ``result[out_ptr[r] : out_ptr[r + 1]]`` per iteration is versioned on ``out_ptr``
being non-decreasing: a parallel copy and the sequential loop. The parallel copy's nested body assigns ``base`` from
``out_ptr[r]``, and propagation counted the volume of its writes in that symbol. The sequential copy declares a
``base`` of the same name, so the volume passed as meaningful outside, and the SDFG took ``base`` and ``out_ptr_index``
as free symbols: its call demanded them as arguments (bench ``spgemm_hash``)."""

import numpy as np
import pytest

import dace
from dace.transformation.passes.canonicalize.pipeline import canonicalize

R, N = dace.symbol("R"), dace.symbol("N")


@dace.program
def segment_fill(out_ptr: dace.int64[R + 1], vals: dace.int64[R, 64], result: dace.int64[N]):
    for r in range(R):
        base = out_ptr[r]
        for t in range(out_ptr[r + 1] - base):
            result[base + t] = vals[r, t]


@pytest.mark.parametrize("target", ["cpu", "gpu"])
def test_a_symbol_the_versioned_body_assigns_is_not_free(target: str):
    sdfg = segment_fill.to_sdfg(simplify=True)
    canonicalize(sdfg, target=target)
    assert {str(s) for s in sdfg.free_symbols} == {"N", "R"}


def test_a_versioned_segment_write_runs_as_numpy():
    sdfg = segment_fill.to_sdfg(simplify=True)
    canonicalize(sdfg)
    counts = np.array([3, 0, 7, 1, 64], np.int64)
    out_ptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    vals = np.random.default_rng(11).integers(0, 1000, (5, 64)).astype(np.int64)
    result = np.zeros(out_ptr[-1], np.int64)
    sdfg(out_ptr=out_ptr, vals=vals, result=result, R=5, N=int(out_ptr[-1]))
    assert np.array_equal(result, np.concatenate([vals[r, :c] for r, c in enumerate(counts)]))


if __name__ == "__main__":
    test_a_symbol_the_versioned_body_assigns_is_not_free("cpu")
    test_a_symbol_the_versioned_body_assigns_is_not_free("gpu")
    test_a_versioned_segment_write_runs_as_numpy()
