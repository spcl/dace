# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A logical reduction reads its target as a truth value: 2 is as true as 1."""

import numpy as np
import pytest

import dace

STARTS = np.array([0, 1, 2, 0, 1, 2])
SLOTS = STARTS.size
TERMS = SLOTS << 9
#: Per operator, the term that changes no truth value, and one that does
TERM = {"and": (4, 0), "or": (0, 4), "!=": (0, 1)}
NAME = {"and": "and", "or": "or", "!=": "xor"}


def reduced(op: str, dtype: dace.typeclass, gpu: bool) -> np.ndarray:
    """The target of each start value: the first three get only terms that change nothing, the others one that does."""
    sdfg = dace.SDFG(f"logical_{NAME[op]}_{dtype.to_string()}_{'gpu' if gpu else 'cpu'}")
    sdfg.add_array("a", [TERMS], dtype)
    sdfg.add_array("out", [SLOTS], dtype)
    sdfg.add_state().add_mapped_tasklet(
        "reduce",
        {"i": f"0:{TERMS}"},
        {"x": dace.Memlet("a[i]")},
        "y = x",
        {"y": dace.Memlet(f"out[i % {SLOTS}]", wcr=f"lambda p, q: p {op} q")},
        external_edges=True,
    )
    if gpu:
        sdfg.apply_gpu_transformations()
    assert "reduce_atomic" in "".join(code.clean_code for code in sdfg.generate_code())
    neutral, changing = TERM[op]
    a = np.full(TERMS, neutral, dtype.type)
    a[SLOTS * 100 + 3 : SLOTS * 101] = changing
    out = STARTS.astype(dtype.type)
    sdfg(a=a, out=out)
    return out.astype(bool)


EXPECTED = {
    "and": [False, True, True, False, False, False],
    "or": [False, True, True, True, True, True],
    "!=": [False, True, True, True, False, False],
}


# Reproducer: the atomic ``and`` was a bitwise one with 1, so a target of 2 ended at 0 though every term was true, and
# ``!=`` one with 1, which cannot make 2 false. A float64 target did not compile: C++ has no ``&=`` on it
@pytest.mark.parametrize("dtype", [dace.int32, dace.int64, dace.float64])
@pytest.mark.parametrize("op", ["and", "or", "!="])
def test_a_true_target_that_is_not_one_counts_as_true(op, dtype):
    assert reduced(op, dtype, gpu=False).tolist() == EXPECTED[op]


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [dace.int32, dace.int64, dace.float64])
@pytest.mark.parametrize("op", ["and", "or", "!="])
def test_a_true_target_that_is_not_one_counts_as_true_on_the_gpu(op, dtype):
    assert reduced(op, dtype, gpu=True).tolist() == EXPECTED[op]


if __name__ == "__main__":
    for dtype in (dace.int32, dace.int64, dace.float64):
        for op in ("and", "or", "!="):
            test_a_true_target_that_is_not_one_counts_as_true(op, dtype)
            test_a_true_target_that_is_not_one_counts_as_true_on_the_gpu(op, dtype)
