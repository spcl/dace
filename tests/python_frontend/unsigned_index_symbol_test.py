# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A ``uint32`` value read as a slice bound becomes an ``int64`` symbol (npbench spmv: a ``uint32`` symbol met a signed
loop bound in ``Min``, which refuses a mixed-sign pair, and the GPU build failed)."""

import numpy as np

import dace

M, NNZ, N = (dace.symbol(name) for name in ("M", "NNZ", "N"))


@dace.program
def spmv(A_row: dace.uint32[M + 1], A_col: dace.uint32[NNZ], A_val: dace.float64[NNZ], x: dace.float64[N]):
    y = np.empty(M, A_val.dtype)
    for i in range(M):
        cols = A_col[A_row[i] : A_row[i + 1]]
        vals = A_val[A_row[i] : A_row[i + 1]]
        y[i] = vals @ x[cols]
    return y


def test_unsigned_slice_bounds_are_signed_symbols():
    sdfg = spmv.to_sdfg()
    sdfg.simplify()
    for nested in sdfg.all_sdfgs_recursive():
        unsigned = {name: dtype for name, dtype in nested.symbols.items() if dtype in (dace.uint32, dace.uint16)}
        assert not unsigned, f"{nested.name}: {unsigned}"

    rng = np.random.default_rng(0)
    rows, cols = 6, 7
    dense = rng.random((rows, cols)) * (rng.random((rows, cols)) < 0.5)
    row = np.zeros(rows + 1, dtype=np.uint32)
    row[1:] = np.cumsum((dense != 0).sum(axis=1))
    col = np.nonzero(dense)[1].astype(np.uint32)
    val = dense[dense != 0]
    x = rng.random(cols)
    y = sdfg(A_row=row, A_col=col, A_val=val, x=x, M=rows, NNZ=val.size, N=cols)
    assert np.allclose(y, dense @ x)


if __name__ == "__main__":
    test_unsigned_slice_bounds_are_signed_symbols()
