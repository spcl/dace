# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Resident blocks: the residency arithmetic, and where the device limits come from."""

import os
import sys

import pytest

import dace
import dace.codegen.common
from dace.transformation.passes.gpu_specialization import resident_blocks as rb
from dace.transformation.passes.gpu_specialization.resident_blocks import DeviceLimits, device_limits
from tests.helpers.isolation import exit_code_of


@pytest.mark.parametrize("block, expected", [(256, 228 * 8), (128, 228 * 16), (1024, 228 * 2)])
def test_resident_blocks_divide_the_threads_of_a_multiprocessor(block: int, expected: int):
    assert DeviceLimits(228, 2048, 32).resident_blocks(block) == expected


def test_the_blocks_per_multiprocessor_limit_binds_narrow_blocks():
    assert DeviceLimits(132, 2048, 32).resident_blocks(32) == 132 * 32


def test_an_unreported_block_limit_does_not_bind():
    assert DeviceLimits(110, 2048, 0).resident_blocks(64) == 110 * 32


def test_a_block_wider_than_a_multiprocessor_holds_still_gets_one_per_multiprocessor():
    assert DeviceLimits(80, 1024, 16).resident_blocks(2048) == 80


def test_the_visible_device_wins_over_the_defaults(monkeypatch):
    monkeypatch.setattr(rb, "query_device", lambda: DeviceLimits(228, 2048, 0))
    with dace.config.set_temporary("compiler", "cuda", "device_multiprocessors", value=0):
        assert device_limits() == DeviceLimits(228, 2048, 0)


def test_a_configured_device_overrides_the_query(monkeypatch):
    monkeypatch.setattr(rb, "query_device", lambda: DeviceLimits(228, 2048, 0))
    with dace.config.set_temporary("compiler", "cuda", "device_multiprocessors", value=104):
        with dace.config.set_temporary("compiler", "cuda", "device_blocks_per_multiprocessor", value=4):
            assert rb.resident_blocks(256) == 104 * 4


def test_without_a_visible_device_or_a_configured_one_compiling_fails(monkeypatch):
    monkeypatch.setattr(rb, "query_device", lambda: None)
    with dace.config.set_temporary("compiler", "cuda", "device_multiprocessors", value=0):
        with pytest.raises(RuntimeError, match="device_multiprocessors"):
            device_limits()


class LoadedRuntime:
    """A GPU runtime the process loaded for ``backend``."""

    def __init__(self, backend: str) -> None:
        self.backend = backend
        self.library = object()  # no ``*DeviceGetAttribute``: reaching it raises AttributeError


def test_a_runtime_of_another_backend_reports_no_device(monkeypatch):
    """The runtime is cached per process: a HIP render on a CUDA machine found the cudart loaded earlier and asked it for
    ``hipDeviceGetAttribute`` (``AttributeError: libcudart.so.12: undefined symbol``)."""
    monkeypatch.setattr(dace.codegen.common, "get_gpu_backend", lambda: "hip")
    monkeypatch.setattr(dace.codegen.common, "get_gpu_runtime", lambda: LoadedRuntime("cuda"))
    assert rb.query_device() is None


@pytest.mark.gpu
def test_the_query_reads_the_visible_device():
    found = rb.query_device()
    assert found is not None and found.multiprocessors > 0 and found.threads_per_multiprocessor >= 1024
    print("device limits", found)


def fork_after_the_device_query() -> None:
    """Child body: asks for the device, forks, and exits 0 when the grandchild's first GPU call succeeds."""
    if rb.query_device() is None:
        sys.exit(2)
    runtime = dace.codegen.common.get_gpu_runtime()
    pid = os.fork()
    if pid == 0:
        os._exit(runtime.library[f"{runtime.backend}Free"](None))
    sys.exit(int(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) != 0))


# Reproducer: after another GPU test of the same pytest process the forked child's first GPU call returned 3
# (initialization error), as every forked child does once its parent holds a GPU context
@pytest.mark.gpu
def test_a_process_that_asked_the_device_forks_children_that_use_the_gpu():
    """A fresh interpreter asks for the device and forks a child that makes a GPU call, which succeeds."""
    assert exit_code_of(fork_after_the_device_query) == 0


if __name__ == "__main__":
    test_resident_blocks_divide_the_threads_of_a_multiprocessor(256, 228 * 8)
    test_resident_blocks_divide_the_threads_of_a_multiprocessor(128, 228 * 16)
    test_resident_blocks_divide_the_threads_of_a_multiprocessor(1024, 228 * 2)
    test_the_blocks_per_multiprocessor_limit_binds_narrow_blocks()
    test_an_unreported_block_limit_does_not_bind()
    test_a_block_wider_than_a_multiprocessor_holds_still_gets_one_per_multiprocessor()
    test_the_query_reads_the_visible_device()
    test_a_process_that_asked_the_device_forks_children_that_use_the_gpu()
