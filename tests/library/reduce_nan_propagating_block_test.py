# Copyright 2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A NaN-propagating max fold (arg-reduction phase's ``np.max`` row reduction) lowers to one block per row inside the kernel.

Reproducer: cross_entropy_loss's row max refused the block lowering as a ``Custom`` reduction, so the offload kept the
map over rows on the host and issued one device-wide reduction per row (GH200: 3038 ms against 15 ms).
"""

import numpy as np
import pytest

import dace
from dace.libraries.standard.block_reduce import gpu_block_implementation
from dace.libraries.standard.nodes.reduce import nan_propagating_type
from dace.transformation.passes.canonicalize.idiom_recognition.arg_max_lift import NAN_PROPAGATING_WCR
from dace.transformation.passes.offloading.taskloop import is_device_wide_libnode

ROWS, COLS = 6, 300
R = dace.symbol("R")


# A symbolic row count, as cross_entropy_loss has: a few literal rows would rightly stay a host loop
def row_max_sdfg(wcr: str, schedule: dace.ScheduleType) -> tuple[dace.SDFG, dace.SDFGState, dace.nodes.LibraryNode]:
    sdfg = dace.SDFG("nan_propagating_row_max")
    storage = dace.StorageType.GPU_Global if schedule == dace.ScheduleType.GPU_Device else dace.StorageType.Default
    sdfg.add_array("A", [R, COLS], dace.float64, storage=storage)
    sdfg.add_array("B", [R], dace.float64, storage=storage)
    state = sdfg.add_state()
    entry, leave = state.add_map("rows", {"i": "0:R"}, schedule=schedule)
    reduce = state.add_reduce(wcr, None)
    state.add_memlet_path(state.add_read("A"), entry, reduce, dst_conn="_in", memlet=dace.Memlet(f"A[i, 0:{COLS}]"))
    state.add_memlet_path(reduce, leave, state.add_write("B"), src_conn="_out", memlet=dace.Memlet("B[i]"))
    return sdfg, state, reduce


@pytest.mark.parametrize("redtype", [dace.dtypes.ReductionType.Max, dace.dtypes.ReductionType.Min])
def test_nan_propagating_fold_runs_on_a_block_inside_the_kernel(redtype: dace.dtypes.ReductionType):
    sdfg, state, reduce = row_max_sdfg(NAN_PROPAGATING_WCR[redtype], dace.ScheduleType.Default)
    assert nan_propagating_type(reduce.wcr) == redtype
    assert gpu_block_implementation(reduce, state, state.sdfg) == "CUDA (block strided)"
    assert not is_device_wide_libnode(reduce, state)


def test_other_custom_fold_stays_refused():
    sdfg, state, reduce = row_max_sdfg("lambda a, b: b if b > 2 * a else a", dace.ScheduleType.Default)
    assert nan_propagating_type(reduce.wcr) is None
    assert gpu_block_implementation(reduce, state, state.sdfg) is None


@pytest.mark.gpu
def test_block_lowering_propagates_nan_like_the_loop():
    import cupy

    sdfg, state, reduce = row_max_sdfg(NAN_PROPAGATING_WCR[dace.dtypes.ReductionType.Max], dace.ScheduleType.GPU_Device)
    reduce.implementation = "CUDA (block strided)"
    values = np.random.default_rng(0).standard_normal((ROWS, COLS))
    values[1, 7] = np.nan
    values[2, COLS - 1] = np.nan
    out = cupy.zeros(ROWS)
    sdfg(A=cupy.asarray(values), B=out, R=ROWS)
    want = np.where(np.isnan(values).any(axis=1), np.nan, values.max(axis=1))
    np.testing.assert_array_equal(out.get(), want)


if __name__ == "__main__":
    test_nan_propagating_fold_runs_on_a_block_inside_the_kernel(dace.dtypes.ReductionType.Max)
    test_nan_propagating_fold_runs_on_a_block_inside_the_kernel(dace.dtypes.ReductionType.Min)
    test_other_custom_fold_stays_refused()
    test_block_lowering_propagates_nan_like_the_loop()
