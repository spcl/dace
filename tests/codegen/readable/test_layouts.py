# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``T_idx`` index helpers of the readable CPU generator on non-trivial layouts: column-major, padded, offset and
strided stencils. An offset array is only accessed where ``index + offset < shape`` (validation)."""

import numpy as np
import pytest

import dace
from tests.codegen.readable.common import assert_bit_exact, code_for, index_function_body, pipeline_sdfg


def stencil_1d_sdfg(name, strides, offset, total_size, write_range, stencil_range):
    """``T[i] = A[i]`` then ``B[i] = T[i - 1] + T[i + 1]`` on a strided ``T[32]``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [32], dace.float64)
    sdfg.add_array("B", [32], dace.float64)
    sdfg.add_transient("T", [32], dace.float64, strides=strides, offset=offset, total_size=total_size)
    write = sdfg.add_state("write")
    write.add_mapped_tasklet(
        "copy",
        dict(i=write_range),
        dict(a=dace.Memlet("A[i]")),
        "o = a",
        dict(o=dace.Memlet("T[i]")),
        external_edges=True,
    )
    read = sdfg.add_state_after(write, "stencil")
    read.add_mapped_tasklet(
        "stencil",
        dict(i=stencil_range),
        dict(left=dace.Memlet("T[i - 1]"), right=dace.Memlet("T[i + 1]")),
        "o = left + right",
        dict(o=dace.Memlet("B[i]")),
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize(
    "case, strides, offset, total_size, extent, expected",
    [
        ("fortran", [1, 6], None, 48, (6, 8), "6 * __d1"),
        ("padded", [16, 1], None, 96, (6, 8), "16 * __d0"),
        # offset * stride = 1 * 8 + 2 * 1
        ("offset", [8, 1], [1, 2], 58, (5, 6), "+ 10"),
    ],
)
def test_2d_layout(case, strides, offset, total_size, extent, expected):
    build = lambda name: pipeline_sdfg(
        name,
        [6, 8],
        dict(i=f"0:{extent[0]}", j=f"0:{extent[1]}"),
        "i, j",
        strides=strides,
        offset=offset,
        total_size=total_size,
    )
    body = index_function_body(code_for(build, f"layout_{case}_code"))
    assert body.startswith("static DACE_HDFI constexpr int64_t T_idx(") and expected in body, body
    base = dict(A=np.random.rand(6, 8), B=np.zeros((6, 8)))
    reference = base["B"].copy()
    reference[: extent[0], : extent[1]] = (base["A"][: extent[0], : extent[1]] + 1.0) * 2.0
    assert np.array_equal(assert_bit_exact(build, f"layout_{case}_run", base)[1]["B"], reference)


@pytest.mark.parametrize(
    "case, strides, offset, total_size, write_range, stencil_range, expected",
    [
        ("stride2", [2], None, 64, "0:32", "1:31", ["2 * __d0"]),
        ("stride3_offset1", [3], [1], 99, "0:31", "1:30", ["3 * __d0", "+ 3"]),
    ],
)
def test_strided_stencil(case, strides, offset, total_size, write_range, stencil_range, expected):
    build = lambda name: stencil_1d_sdfg(name, strides, offset, total_size, write_range, stencil_range)
    body = index_function_body(code_for(build, f"stencil_{case}_code"))
    assert all(term in body for term in expected), body
    base = dict(A=np.random.rand(32), B=np.zeros(32))
    lo, hi = (int(x) for x in stencil_range.split(":"))
    reference = base["B"].copy()
    reference[lo:hi] = base["A"][lo - 1 : hi - 1] + base["A"][lo + 1 : hi + 1]
    assert np.array_equal(assert_bit_exact(build, f"stencil_{case}_run", base)[1]["B"], reference)


if __name__ == "__main__":
    test_2d_layout("fortran", [1, 6], None, 48, (6, 8), "6 * __d1")
    test_2d_layout("padded", [16, 1], None, 96, (6, 8), "16 * __d0")
    test_2d_layout("offset", [8, 1], [1, 2], 58, (5, 6), "+ 10")
    test_strided_stencil("stride2", [2], None, 64, "0:32", "1:31", ["2 * __d0"])
    test_strided_stencil("stride3_offset1", [3], [1], 99, "0:31", "1:30", ["3 * __d0", "+ 3"])
