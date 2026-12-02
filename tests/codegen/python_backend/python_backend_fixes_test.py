# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Reproducers for Python and Triton backend failures found by the SC A100 Triton tournament."""

import contextlib
from collections.abc import Iterator

import numpy as np

import dace

N = dace.symbol("N", dtype=dace.int64)


@contextlib.contextmanager
def python_backend() -> Iterator[None]:
    with dace.config.set_temporary("compiler", "backend", value="python"):
        yield


@dace.program
def shifted_sizes(out: dace.int64[4]):
    for lvl in range(4):
        s = N >> lvl
        out[lvl] = s


def test_a_symbolic_shift_of_a_loop_iterator_runs():
    out = np.zeros(4, np.int64)
    with python_backend():
        shifted_sizes.to_sdfg().compile()(out=out, N=64)

    assert out.tolist() == [64, 32, 16, 8]


if __name__ == "__main__":
    test_a_symbolic_shift_of_a_loop_iterator_runs()
