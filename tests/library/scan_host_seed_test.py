# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A CUDA ``Scan`` over device arrays that takes its seed from a host scalar."""

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes.scan import Scan, ScanOp


def host_seeded_max(name: str, exclusive: bool) -> dace.SDFG:
    sdfg = dace.SDFG(name)
    for data in ("x", "a"):
        sdfg.add_array(data, [1000], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("s", [1], dace.float64, storage=dace.StorageType.CPU_Heap)
    state = sdfg.add_state()
    node = Scan("scan", op=ScanOp.MAX, exclusive=exclusive)
    node.implementation = "CUDA"
    node.add_in_connector("_scan_init")
    state.add_node(node)
    state.add_edge(state.add_read("x"), None, node, "_scan_in", dace.Memlet("x[0:1000]"))
    state.add_edge(state.add_read("s"), None, node, "_scan_init", dace.Memlet("s[0]"))
    state.add_edge(node, "_scan_out", state.add_write("a"), None, dace.Memlet("a[0:1000]"))
    return sdfg


# Reproducer (never remove): a host seed with device operands stopped with "Cannot determine default schedule" (1.2.1)
@pytest.mark.parametrize("exclusive", (False, True))
def test_a_host_seed_with_device_operands_generates_a_device_scan(exclusive: bool):
    with dace.config.set_temporary("compiler", "cuda", "backend", value="cuda"):
        code = "".join(
            obj.clean_code for obj in host_seeded_max(f"host_seed_{int(exclusive)}", exclusive).generate_code()
        )
    assert "DeviceScan" in code


@pytest.mark.gpu
@pytest.mark.parametrize("exclusive", (False, True))
def test_a_host_seed_is_the_first_value_of_a_device_scan(exclusive: bool):
    import cupy  # optional dependency: GPU tests only

    values = np.random.default_rng(1).uniform(-1, 1, 1000)
    seed = 0.5
    out = cupy.zeros(1000)
    host_seeded_max(f"host_seed_run_{int(exclusive)}", exclusive)(x=cupy.asarray(values), a=out, s=np.array([seed]))
    running = np.maximum.accumulate(np.concatenate(([seed], values)))
    np.testing.assert_array_equal(cupy.asnumpy(out), running[:-1] if exclusive else running[1:])


if __name__ == "__main__":
    test_a_host_seed_with_device_operands_generates_a_device_scan(False)
    test_a_host_seed_with_device_operands_generates_a_device_scan(True)
    test_a_host_seed_is_the_first_value_of_a_device_scan(False)
    test_a_host_seed_is_the_first_value_of_a_device_scan(True)
