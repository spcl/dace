# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``fold_identity``: the one seed table NormalizeWCR, LoopToScan and LiftReductions' masked row share."""

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes.scan import ScanOp
from dace.transformation.passes.analysis.recurrence import fold_identity


@pytest.mark.parametrize(
    "op, dtype, seed",
    [
        ("+", dace.int32, 0),
        ("-", dace.float64, 0.0),
        ("*", dace.int64, 1),
        ("min", dace.int64, int(np.iinfo(np.int64).max)),
        ("max", dace.int32, int(np.iinfo(np.int32).min)),
        ("min", dace.float32, float("inf")),
        ("max", dace.float64, float("-inf")),
        ("and", dace.bool_, True),
        ("or", dace.bool_, False),
        ("and", dace.int32, 1),
        (ScanOp.SUM, dace.float64, 0.0),
        (ScanOp.MAX, dace.uint8, 0),
    ],
)
def test_seed_leaves_the_fold_unchanged(op, dtype, seed):
    got = fold_identity(op, dtype)
    assert got == seed and type(got) is type(seed)


@pytest.mark.parametrize("op, dtype", [("min", dace.complex128), ("^", dace.int32), (ScanOp.AFFINE, dace.float64)])
def test_no_seed_is_none(op, dtype):
    assert fold_identity(op, dtype) is None


if __name__ == "__main__":
    for op, dtype, seed in [
        ("+", dace.int32, 0),
        ("-", dace.float64, 0.0),
        ("*", dace.int64, 1),
        ("min", dace.int64, int(np.iinfo(np.int64).max)),
        ("max", dace.int32, int(np.iinfo(np.int32).min)),
        ("min", dace.float32, float("inf")),
        ("max", dace.float64, float("-inf")),
        ("and", dace.bool_, True),
        ("or", dace.bool_, False),
        ("and", dace.int32, 1),
        (ScanOp.SUM, dace.float64, 0.0),
        (ScanOp.MAX, dace.uint8, 0),
    ]:
        test_seed_leaves_the_fold_unchanged(op, dtype, seed)
    for op, dtype in [("min", dace.complex128), ("^", dace.int32), (ScanOp.AFFINE, dace.float64)]:
        test_no_seed_is_none(op, dtype)
