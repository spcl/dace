# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np

import dace


def test_nested_selfcopy_slice():

    @dace.program
    def nested(q, i, j):
        q[3 + j, 4 + i, 0:3] = q[3 - i + 1, 4 + j, 0:3]

    @dace.program
    def selfcopy(q: dace.float64[128, 128, 80]):
        for i in range(1, 4):
            for j in range(1, 4):
                nested(q, i, j)

    q = np.random.rand(128, 128, 80)
    ref = np.copy(q)
    for i in range(1, 4):
        for j in range(1, 4):
            ref[3 + j, 4 + i, 0:3] = ref[3 - i + 1, 4 + j, 0:3]
    selfcopy(q)
    assert np.allclose(q, ref)


if __name__ == "__main__":
    test_nested_selfcopy_slice()
