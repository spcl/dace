# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A scalar that copies device data and that only device code reads stays on the device."""

import re

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu


def staged_running_max() -> dace.SDFG:
    sdfg = dace.SDFG("staged_running_max")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", ["N"], dace.float64)
    sdfg.add_array("b", ["N"], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_scalar("old", dace.float64, transient=True)
    stage = sdfg.add_state("stage_copyin", is_start_block=True)
    stage.add_nedge(stage.add_access("out"), stage.add_access("old"), dace.Memlet("out[0]"))
    body = sdfg.add_state_after(stage, "body")
    body.add_mapped_tasklet(
        "double",
        {"i": "0:N"},
        {"x": dace.Memlet("a[i]")},
        "y = 2.0 * x",
        {"y": dace.Memlet("b[i]")},
        external_edges=True,
    )
    # ``out`` is overwritten before ``old`` is read, so ``old`` must hold the value it staged: nothing forwards it away
    body.add_mapped_tasklet("reset", {"j": "0:1"}, {}, "z = 0.0", {"z": dace.Memlet("out[j]")}, external_edges=True)
    final = sdfg.add_state_after(body, "final")
    tasklet = final.add_tasklet("set_max", {"s", "m"}, {"o"}, "o = max(s, m)")
    final.add_edge(final.add_access("old"), None, tasklet, "s", dace.Memlet("old[0]"))
    final.add_edge(final.add_access("b"), None, tasklet, "m", dace.Memlet("b[0]"))
    final.add_edge(tasklet, "o", final.add_access("out"), None, dace.Memlet("out[0]"))
    return sdfg


def offloaded() -> dace.SDFG:
    sdfg = staged_running_max()
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu")
    return sdfg


# Reproducer: ICON VT copied p_diag_max_vcfl_dyn to a host scalar asynchronously, then launched with it by value
def test_a_device_staged_scalar_is_not_copied_back_to_the_host():
    sdfg = offloaded()
    assert sdfg.arrays["old"].storage is dtypes.StorageType.GPU_Global
    code = "\n".join(obj.clean_code for obj in sdfg.generate_code())
    assert not re.findall(r"cudaMemcpy\w*\([^;]*DeviceToHost", code)


@pytest.mark.gpu
def test_a_device_staged_scalar_keeps_the_running_maximum():
    import cupy

    sdfg = offloaded()
    for first, start in ((0.1, 0.5), (0.4, 0.5)):
        a = cupy.full(64, first)
        b = cupy.zeros(64)
        out = cupy.asarray([start])
        sdfg(a=a, b=b, out=out, N=64)
        assert np.isclose(float(out[0]), max(start, 2.0 * first))


if __name__ == "__main__":
    test_a_device_staged_scalar_is_not_copied_back_to_the_host()
    test_a_device_staged_scalar_keeps_the_running_maximum()
