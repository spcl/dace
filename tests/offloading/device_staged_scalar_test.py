# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A scalar that copies device data and that only device code reads stays on the device."""

import re

import numpy as np
import pytest

import dace
from dace import dtypes, nodes
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.offloading.offload_to_accelerator import OffloadToAccelerator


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


def seeded_abs_maximum() -> dace.SDFG:
    """``m = abs(a[0]); for i: m = max(m, abs(a[i])); b[0] = m``, the seed computed by a tasklet outside every map."""
    sdfg = dace.SDFG("seeded_abs_maximum")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", ["N"], dace.float64)
    sdfg.add_array("b", [1], dace.float64)
    sdfg.add_scalar("first", dace.float64, transient=True)
    sdfg.add_scalar("m", dace.float64, transient=True)
    state = sdfg.add_state()
    read = state.add_access("a")
    first = state.add_access("first")
    seed = state.add_tasklet("abs", {"x"}, {"y"}, "y = abs(x)")
    state.add_edge(read, None, seed, "x", dace.Memlet("a[0]"))
    state.add_edge(seed, "y", first, None, dace.Memlet("first[0]"))
    seeded = state.add_access("m")
    state.add_nedge(first, seeded, dace.Memlet("m[0]"))
    total = state.add_access("m")
    fold = state.add_mapped_tasklet(
        "fold",
        {"i": "0:N"},
        {"x": dace.Memlet("a[i]")},
        "y = abs(x)",
        {"y": dace.Memlet("m[0]", wcr="lambda u, v: max(u, v)")},
        input_nodes={"a": read},
        output_nodes={"m": total},
        external_edges=True,
    )
    state.add_nedge(seeded, fold[1], dace.Memlet())
    state.add_mapped_tasklet(
        "store",
        {"j": "0:1"},
        {"x": dace.Memlet("m[0]")},
        "y = x",
        {"y": dace.Memlet("b[j]")},
        input_nodes={"m": total},
        external_edges=True,
    )
    return sdfg


# Reproducer (never remove): the seed ran on the host, so the whole of ``a`` was copied there and the value back
def test_the_seed_of_a_device_accumulation_is_computed_on_the_device():
    sdfg = seeded_abs_maximum()
    for name in "ab":
        sdfg.arrays[name].storage = dtypes.StorageType.GPU_Global
    OffloadToAccelerator().apply_pass(sdfg, {})
    state, seed = next(
        (state, node)
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.Tasklet) and node.label == "abs"
    )
    assert state.scope_dict()[seed] is not None
    # No host copy of ``a`` was made
    assert [name for name, desc in sdfg.arrays.items() if desc.shape == sdfg.arrays["a"].shape] == ["a"]


@pytest.mark.gpu
def test_a_seeded_accumulation_on_the_device_keeps_the_values():
    import cupy

    sdfg = seeded_abs_maximum()
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu")
    for values in ([-7.0, 3.0, 5.0], [2.0, -9.0, 4.0], [8.0, -1.0, 5.0]):
        b = cupy.zeros(1)
        sdfg(a=cupy.asarray(values), b=b, N=len(values))
        assert float(b[0]) == np.max(np.abs(values)), (values, b)


# Reproducer (never remove): an edge that only orders a scalar after a tasklet counted as a write of it, so the element went to
# the host and the program waited for it ahead of a launch (tsvc_2_s255, 01c3fc5fa9)
def test_an_element_that_only_a_size1_kernel_reads_stays_on_the_device():
    sdfg = dace.SDFG("element_for_a_size1_kernel")
    sdfg.add_symbol("N", dace.int64)
    for name in "ab":
        sdfg.add_array(name, ["N"], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_scalar("x", dace.float64, transient=True)
    state = sdfg.add_state()
    double = {"v": dace.Memlet("b[i]")}, "w = 2.0 * v", {"w": dace.Memlet("a[i]")}
    state.add_mapped_tasklet("double", {"i": "2:N"}, *double, external_edges=True)
    element, again = state.add_access("x"), state.add_access("x")
    state.add_nedge(state.add_read("b"), element, dace.Memlet("b[N - 1]"))
    readers = [state.add_tasklet(f"reader_{k}", {"v"}, {"w"}, "w = v + 1.0") for k in range(2)]
    state.add_nedge(readers[0], again, dace.Memlet())
    for k, access in enumerate((element, again)):
        state.add_edge(access, None, readers[k], "v", dace.Memlet("x[0]"))
        state.add_edge(readers[k], "w", state.add_write("a"), None, dace.Memlet(f"a[{k}]"))
    OffloadToAccelerator().apply_pass(sdfg, {})
    sdfg.validate()
    assert sdfg.arrays["x"].storage is dtypes.StorageType.GPU_Global


if __name__ == "__main__":
    test_an_element_that_only_a_size1_kernel_reads_stays_on_the_device()
    test_a_device_staged_scalar_is_not_copied_back_to_the_host()
    test_a_device_staged_scalar_keeps_the_running_maximum()
    test_the_seed_of_a_device_accumulation_is_computed_on_the_device()
    test_a_seeded_accumulation_on_the_device_keeps_the_values()
