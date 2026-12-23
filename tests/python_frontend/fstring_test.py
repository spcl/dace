# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests f-strings in dace programs."""

import ctypes

import numpy as np

import dace


def test_static_fstring():
    N = 5

    @dace.program
    def fprog_static():
        with dace.tasklet:
            printf(f"hi {N}\n")

    fprog_static()


def test_partial_fstring():
    N = 5

    @dace.program
    def fprog_partial():
        with dace.tasklet:
            i = 2
            printf(f"hi {N} {i}\n")

    fprog_partial()


def test_values_in_fstring(capfd):
    """Prints the same text as Python."""

    @dace.program
    def values_in_fstring(a: dace.float64[6], k: dace.int64):
        for i in range(6):
            with dace.tasklet:
                value << a[i]
                index << k
                printf(f"{value} {index} {index > 2}\n")

    a = np.array([1.0, 0.1, -2.5e-7, 1e20, 123456.75, 0.0])
    with dace.config.set_temporary("optimizer", "automatic_simplification", value=False):
        sdfg = values_in_fstring.to_sdfg()
        sdfg(a=a, k=3)
    ctypes.CDLL(None).fflush(None)
    lines = [line for line in capfd.readouterr().out.splitlines() if line.endswith(" 3 True")]
    assert lines == [f"{value} 3 True" for value in a.tolist()]


if __name__ == "__main__":
    test_static_fstring()
    test_partial_fstring()
