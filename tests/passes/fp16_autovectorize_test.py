# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""fp16 autovectorization: the Vectorization pass at length 2 must compile and be exact."""

import numpy as np

import dace
from dace.transformation.dataflow import Vectorization


@dace.program
def fp16_square(A: dace.float16[16], S: dace.float16[16]):
    for i in dace.map[0:16]:
        with dace.tasklet:
            a << A[i]
            o >> S[i]
            o = a * a


def test_fp16_vectorizes_at_length_two():
    sdfg = fp16_square.to_sdfg(simplify=True)
    applied = sdfg.apply_transformations(Vectorization, dict(vector_len=2, postamble=False))
    assert applied == 1
    a = np.arange(16, dtype=np.float16)
    s = np.zeros(16, dtype=np.float16)
    sdfg(A=a, S=s)
    np.testing.assert_array_equal(s, a * a)


if __name__ == "__main__":
    test_fp16_vectorizes_at_length_two()
