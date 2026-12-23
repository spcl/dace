# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A register array of the host lives on the host's stack: no GPU kernel may read or write it."""

import pytest

import dace


def kernel_beside_a_register(reads_it: bool, scalar: bool = False) -> dace.SDFG:
    sdfg = dace.SDFG("kernel_beside_a_register")
    register = dace.StorageType.Register(force=True)
    if scalar:
        sdfg.add_scalar("t", dace.float64, storage=register, transient=True)
    else:
        sdfg.add_array("t", ["N"], dace.float64, storage=register, transient=True)
    sdfg.add_array("d", ["N"], dace.float64, storage=dace.StorageType.GPU_Global)
    source, target = ("t", "d") if reads_it else ("d", "t")
    index = {"t": "0" if scalar else "i", "d": "i"}
    sdfg.add_state().add_mapped_tasklet(
        "kernel",
        {"i": "0:N"},
        {"a": dace.Memlet(f"{source}[{index[source]}]")},
        "b = a",
        {"b": dace.Memlet(f"{target}[{index[target]}]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    return sdfg


@pytest.mark.parametrize("reads_it", [True, False])
def test_a_kernel_on_a_host_register_array_is_refused(reads_it):
    with pytest.raises(dace.sdfg.InvalidSDFGEdgeError, match="on the host but accessed by the GPU map"):
        kernel_beside_a_register(reads_it).validate()


def test_a_kernel_reads_a_host_register_scalar_by_value():
    kernel_beside_a_register(reads_it=True, scalar=True).validate()


def test_a_dynamic_map_input_from_a_host_register_array_is_read_by_the_host():
    """The launch takes its stream or bound out of the array, the kernel never sees the address."""
    sdfg = kernel_beside_a_register(reads_it=True, scalar=True)
    sdfg.add_array("bounds", [2], dace.int64, storage=dace.StorageType.Register, transient=True)
    state = sdfg.start_block
    entry = next(n for n in state.nodes() if isinstance(n, dace.nodes.MapEntry))
    entry.add_in_connector("count")
    state.add_edge(state.add_access("bounds"), None, entry, "count", dace.Memlet("bounds[1]"))
    sdfg.validate()
