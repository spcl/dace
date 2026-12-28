# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Values that the offloading must carry between host and device, on emulated device memory (``device_emulation_test``)."""

import copy
import tempfile

import numpy as np
from device_emulation_test import offloaded_on_the_host

import dace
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


if __name__ == "__main__":
    test_an_early_return_hands_back_what_the_host_wrote()
