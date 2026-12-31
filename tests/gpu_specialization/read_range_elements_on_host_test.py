# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A kernel whose range connectors read array elements: ``r = ends[2]`` was read through the array's pointer both by the
launch, on the host, and by the kernel, on the device, so one of the two read the wrong memory."""

import re

import numpy as np
import pytest

import dace

GLOBAL = dace.StorageType.GPU_Global
IMPLEMENTATIONS = ("legacy", "experimental")
#: Where ``ends`` lives. ``written``: on the device, and a kernel in the same state writes the elements first.
SOURCES = ("host", "device", "written")


def program(source: str, conn: str = "r") -> dace.SDFG:
    """``out[i, k] = 1`` for ``i`` in ``0:ends[2]`` and, in a thread-block map, ``k`` in ``0:ends[3]``. The connector of
    the first is ``conn``."""
    sdfg = dace.SDFG(f"range_elements_{source}_{conn}")
    storage = dace.StorageType.Default if source == "host" else GLOBAL
    sdfg.add_array("ends", [4], dace.int64, storage=storage)
    sdfg.add_array("out", [8, 40], dace.float64, storage=GLOBAL)
    state = sdfg.add_state()
    ends = state.add_access("ends")
    if source == "written":
        state.add_mapped_tasklet(
            "write",
            {"j": "0:4"},
            {},
            "y = 3 * j - 1",
            {"y": dace.Memlet("ends[j]")},
            schedule=dace.ScheduleType.GPU_Device,
            external_edges=True,
            output_nodes={"ends": ends},
        )
    kernel, kernel_exit = state.add_map("kernel", {"i": f"0:{conn}"}, schedule=dace.ScheduleType.GPU_Device)
    for name, element in ((conn, 2), ("c", 3)):
        kernel.add_in_connector(name)
        state.add_edge(ends, None, kernel, name, dace.Memlet(f"ends[{element}]"))
    entry, exit_node = state.add_map("block", {"k": "0:c"}, schedule=dace.ScheduleType.GPU_ThreadBlock)
    one = state.add_tasklet("one", {}, {"y"}, "y = 1")
    state.add_nedge(kernel, entry, dace.Memlet())
    state.add_nedge(entry, one, dace.Memlet())
    path = (one, exit_node, kernel_exit, state.add_write("out"))
    state.add_memlet_path(*path, src_conn="y", memlet=dace.Memlet("out[i, k]"))
    return sdfg


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("source", ["host", "device"])
def test_the_kernel_and_the_launch_take_the_value(source, implementation, backend):
    with (
        dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation),
        dace.config.set_temporary("compiler", "cuda", "backend", value=backend),
        dace.config.set_temporary("compiler", "cuda", "chiplet_number", value=1),
    ):
        objects = program(source).generate_code()
    device = next(obj.clean_code for obj in objects if obj.title == "CUDA")
    # The index helper of ``ends`` may stand in the file of every target
    assert "ends" not in re.sub(r"range_elements\w*|\bends_idx\b", "", device)
    signature = re.search(r"__global__ void[^\n]*?(\w*kernel\w*)\(([^)]*)\)", device)
    for name in "rc":
        assert re.search(rf"const int64_t {name}(_\d+)?\b", signature[2]), signature[0]
    host = next(obj.clean_code for obj in objects if obj.title == "Frame")
    if source == "device":
        assert not re.search(r"=\s*ends\[", host)


@pytest.mark.gpu
@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("source, conn", [*((source, "r") for source in SOURCES), ("host", "ends")])
def test_a_range_read_from_an_element_runs_the_iterations_it_names(source, conn, implementation):
    import cupy as cp

    ends, out = np.array([-1, 2, 5, 8]), cp.zeros((8, 40))
    given = {"host": ends, "device": cp.asarray(ends), "written": cp.zeros(4, dtype=np.int64)}[source]
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        program(source, conn)(ends=given, out=out)
    expected = np.zeros((8, 40))
    expected[:5, :8] = 1
    np.testing.assert_array_equal(out.get(), expected)


if __name__ == "__main__":
    for implementation in IMPLEMENTATIONS:
        for source in ("host", "device"):
            for backend in ("cuda", "hip"):
                test_the_kernel_and_the_launch_take_the_value(source, implementation, backend)
        for source, conn in (*((source, "r") for source in SOURCES), ("host", "ends")):
            test_a_range_read_from_an_element_runs_the_iterations_it_names(source, conn, implementation)
