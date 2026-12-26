# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests the runtime functions that change whether integers have a sign.
"""

import numpy as np

import dace


def test_make_signed_and_unsigned():
    sdfg = dace.SDFG("make_signed_and_unsigned")
    sdfg.add_array("values", [3], dace.int32)
    sdfg.add_array("unsigned_values", [3], dace.uint64)
    sdfg.add_array("shifted", [3], dace.int64)
    sdfg.add_state().add_mapped_tasklet(
        "convert",
        {"i": "0:3"},
        {"x": dace.Memlet("values[i]")},
        "y = make_unsigned(x)\nz = make_signed(make_unsigned(x) >> 1)",
        {"y": dace.Memlet("unsigned_values[i]"), "z": dace.Memlet("shifted[i]")},
        external_edges=True,
    )
    values = np.array([-1, 5, -(2**31)], np.int32)
    unsigned_values = np.zeros(3, np.uint64)
    shifted = np.zeros(3, np.int64)
    sdfg(values=values, unsigned_values=unsigned_values, shifted=shifted)
    assert np.array_equal(unsigned_values, values.astype(np.uint32))
    assert np.array_equal(shifted, values.astype(np.uint32) >> 1)


if __name__ == "__main__":
    test_make_signed_and_unsigned()
