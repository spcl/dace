# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A conditional overwrite of one element shared by all lanes keeps the map scalar."""

import numpy as np
import pytest

import dace
from dace.libraries.tileops.dispatch import detect_host_isa
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim


def last_positive(masked: bool) -> dace.SDFG:
    """``if val[k] > 0: diag = val[k]`` for every ``k``, as the masked write or the select branch lowering leaves."""
    sdfg = dace.SDFG("last_positive")
    sdfg.add_array("val", [32], dace.float64)
    sdfg.add_array("diag", [1], dace.float64)
    sdfg.add_scalar("taken", dace.float64, transient=True)
    sdfg.add_scalar("cond", dace.bool_, transient=True)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("rows", {"k": "0:32"}, schedule=dace.ScheduleType.Sequential)
    copy = state.add_tasklet("copy", {"a"}, {"o"}, "o = a")
    test = state.add_tasklet("test", {"a"}, {"o"}, "o = a > 0.0")
    if masked:
        blend = state.add_tasklet("blend", {"_c", "_t"}, {"_o"}, "_o = IT(_c, _t)")
    else:
        blend = state.add_tasklet("blend", {"_c", "_t", "_e"}, {"_o"}, "_o = ITE(_c, _t, _e)")
    taken, cond = state.add_access("taken"), state.add_access("cond")
    state.add_memlet_path(state.add_read("val"), entry, copy, dst_conn="a", memlet=dace.Memlet("val[k]"))
    state.add_memlet_path(state.add_read("val"), entry, test, dst_conn="a", memlet=dace.Memlet("val[k]"))
    state.add_edge(copy, "o", taken, None, dace.Memlet("taken[0]"))
    state.add_edge(test, "o", cond, None, dace.Memlet("cond[0]"))
    state.add_edge(taken, None, blend, "_t", dace.Memlet("taken[0]"))
    state.add_edge(cond, None, blend, "_c", dace.Memlet("cond[0]"))
    if not masked:
        state.add_memlet_path(state.add_read("diag"), entry, blend, dst_conn="_e", memlet=dace.Memlet("diag[0]"))
    state.add_memlet_path(blend, exit_, state.add_write("diag"), src_conn="_o", memlet=dace.Memlet("diag[0]"))
    return sdfg


# Reproducer (never remove): the select (sptrsv_level) left an invalid tiled graph, the masked write (sgs_pcg) raised
@pytest.mark.parametrize("masked", [False, True])
def test_conditional_overwrite_of_a_shared_element_stays_scalar(masked):
    val = np.linspace(-1.0, 1.0, 32)[::-1].copy()
    diag = np.full(1, -7.0)

    sdfg = last_positive(masked)
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=detect_host_isa(), validate=True)).apply_pass(sdfg, {})
    sdfg(val=val, diag=diag)

    assert diag[0] == val[val > 0.0][-1]


if __name__ == "__main__":
    test_conditional_overwrite_of_a_shared_element_stays_scalar(False)
    test_conditional_overwrite_of_a_shared_element_stays_scalar(True)
