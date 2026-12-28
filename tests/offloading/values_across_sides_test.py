# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Values that the offloading must carry between host and device, on emulated device memory (``device_emulation_test``)."""

import copy
import tempfile

import numpy as np
from device_emulation_test import offloaded_on_the_host

import dace
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion
from dace.transformation.auto.data_placement import ApplyGPUStorage

N = dace.symbol("N")
LENGTH = 8


def assert_same_values(sdfg: dace.SDFG, shapes: dict[str, tuple[int, ...]], device_arguments: bool, **sizes) -> None:
    """The offloaded ``sdfg`` leaves in its arguments what the original leaves there."""
    source = copy.deepcopy(sdfg)
    if device_arguments:
        ApplyGPUStorage().apply_pass(source, {})
    rng = np.random.default_rng(7)
    want = {name: rng.random(shape) for name, shape in shapes.items()}
    got = copy.deepcopy(want)
    with (
        tempfile.TemporaryDirectory() as folder,
        dace.config.set_temporary("default_build_folder", value=folder),
    ):
        sdfg.compile()(**want, **sizes)
        offloaded_on_the_host(source).compile()(**got, **sizes)
    for name in shapes:
        np.testing.assert_array_equal(got[name], want[name], err_msg=name)


@dace.program
def return_after_a_host_loop(A: dace.float64[N], B: dace.float64[N], c: dace.int64):
    s = 1.0
    for i in range(N):
        s = 0.5 * s + 1.0
        A[i] = s
    if c > 0:
        return
    for i in dace.map[0:N]:
        B[i] = B[i] * 2.0


# Reproducer (never remove): an early return lost what the host wrote into a device argument, stage_on_host (cf795bd247)
def test_an_early_return_hands_back_what_the_host_wrote():
    for c in (0, 1):
        sdfg = return_after_a_host_loop.to_sdfg(simplify=True)
        assert_same_values(sdfg, {"A": (LENGTH,), "B": (LENGTH,)}, device_arguments=True, c=c, N=LENGTH)


@dace.program
def host_loop_between_two_writes(A: dace.float64[N], B: dace.float64[N], out: dace.float64[N]):
    out[:] = A + 1.0
    for i in range(4):
        out[i] = 2.0 * B[i]
    out[5:N] = 3.0 * A[5:N]


# Reproducer (never remove): the first kernel overwrites ``out``, so the pass skipped every later copy of it to the
# device and lost the writes of the host loop, eval_IR (cf795bd247)
def test_a_host_write_between_two_kernels_reaches_the_device():
    shapes = dict.fromkeys(("A", "B", "out"), (LENGTH,))
    assert_same_values(host_loop_between_two_writes.to_sdfg(simplify=True), shapes, device_arguments=False, N=LENGTH)


def branch_on_an_overwritten_array() -> dace.SDFG:
    """A kernel writes ``out[0:3]``, a branch reads ``out[5]``, and a second kernel writes all of ``out``."""
    sdfg = dace.SDFG("branch_on_an_overwritten_array")
    for name in ("A", "B", "out"):
        sdfg.add_array(name, [LENGTH], dace.float64)

    def kernel(region, label: str, stop: int, target: str) -> dace.SDFGState:
        state = region.add_state(label, is_start_block=len(region.nodes()) == 0)
        state.add_mapped_tasklet(
            label,
            {"i": f"0:{stop}"},
            {"x": dace.Memlet("A[i]")},
            "y = x + 1.0",
            {"y": dace.Memlet(f"{target}[i]")},
            external_edges=True,
        )
        return state

    part = kernel(sdfg, "part", 3, "out")
    branch = ConditionalBlock("branch")
    arm = ControlFlowRegion("arm", sdfg=sdfg)
    branch.add_branch(CodeBlock("out[5] > 0.0"), arm)
    sdfg.add_node(branch)
    kernel(arm, "taken", LENGTH, "B")
    sdfg.add_edge(part, branch, dace.InterstateEdge())
    sdfg.add_edge(branch, kernel(sdfg, "all_of_it", LENGTH, "out"), dace.InterstateEdge())
    return sdfg


# Reproducer (never remove): a branch condition did not count as a read, so ``out`` was not copied to the device and the
# condition read garbage from it, read_anywhere (cf795bd247)
def test_a_branch_reads_an_array_that_the_device_overwrites_later():
    shapes = dict.fromkeys(("A", "B", "out"), (LENGTH,))
    assert_same_values(branch_on_an_overwritten_array(), shapes, device_arguments=False)


if __name__ == "__main__":
    test_an_early_return_hands_back_what_the_host_wrote()
    test_a_host_write_between_two_kernels_reaches_the_device()
    test_a_branch_reads_an_array_that_the_device_overwrites_later()
