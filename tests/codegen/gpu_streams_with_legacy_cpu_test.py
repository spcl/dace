# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The legacy CPU generator with the experimental CUDA generator, which names its streams in an array."""

import re

import numpy as np
import pytest

import dace


@dace.program
def add_four(A: dace.float64[64]):
    for _ in range(4):
        for i in dace.map[0:64]:
            A[i] += 1.0


def offloaded() -> dace.SDFG:
    sdfg = add_four.to_sdfg(simplify=True)
    sdfg.apply_gpu_transformations()
    return sdfg


def select_generators() -> None:
    dace.Config.set("compiler", "cpu", "implementation", value="legacy")
    dace.Config.set("compiler", "cuda", "implementation", value="experimental")


# Reproducer (never remove): the host code declared the streams and never set them, and the first launch crashed (blasst)
def test_the_legacy_cpu_generator_takes_the_streams_of_the_context() -> None:
    with dace.config.temporary_config():
        select_generators()
        code = "".join(obj.clean_code for obj in offloaded().generate_code() if obj.language == "cpp")
    declarations = re.findall(r"^\s*gpuStream_t\s*\*?\s*gpu_streams\b.*$", code, re.MULTILINE)
    assert declarations and all("gpu_context->streams;" in line for line in declarations), declarations


@pytest.mark.gpu
def test_a_kernel_launched_by_the_legacy_cpu_generator_computes() -> None:
    A = np.zeros(64)
    with dace.config.temporary_config():
        select_generators()
        offloaded()(A=A)
    np.testing.assert_array_equal(A, np.full(64, 4.0))


if __name__ == "__main__":
    test_the_legacy_cpu_generator_takes_the_streams_of_the_context()
    test_a_kernel_launched_by_the_legacy_cpu_generator_computes()
