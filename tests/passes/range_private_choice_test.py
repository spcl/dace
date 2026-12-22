# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""At run time, each thread of a range-private CPU scatter takes its copy of the rows only if they are no more than its
iterations, and adds straight into the target with atomics otherwise."""

from unittest import mock

import numpy as np
import pytest

import dace
from dace.sdfg.state import ConditionalBlock
from dace.transformation.passes.analysis import scatter_privatization
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target
from dace.transformation.passes.gpu_specialization.scatter_reduce_passes import privatize_cpu_scatters

N = dace.symbol("N")
M = dace.symbol("M")

#: Where adding one rounds away, so atomics leave a bin unchanged, and a copy that sums first does not.
ABSORBING = 2.0**53


@dace.program
def indirect_sum(ip: dace.int64[N], src: dace.float64[N], bins: dace.float64[M]):
    for i in range(N):
        bins[ip[i]] += src[i]


@dace.program
def indirect_and_owned_sum(ip: dace.int64[N], src: dace.float64[N], bins: dace.float64[N]):
    for i in dace.map[0:N]:
        bins[ip[i]] += src[i]
        bins[i] += src[i]


def compiled(program, name: str):
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name = name
    canonicalize(sdfg, validate=True, target="cpu")
    with mock.patch.object(scatter_privatization, "THREAD_PRIVATE_BYTES", 0):
        finalize_for_target(sdfg, "cpu")
    sdfg.validate()
    return sdfg


@pytest.fixture(scope="module")
def scatter():
    sdfg = compiled(indirect_sum, "range_private_choice")
    assert any(isinstance(block, ConditionalBlock) for block in sdfg.all_control_flow_blocks(recursive=True))
    return sdfg.compile()


@pytest.mark.parametrize("length", [0, 1, 7, 4096])
@pytest.mark.parametrize("pattern", ["permutation", "repeats", "few_bins", "sorted"])
def test_the_values_are_those_of_the_sequential_loop(scatter, length: int, pattern: str):
    rng = np.random.default_rng(length)
    size = max(length, 64)
    ip = {
        "permutation": rng.permutation(length),
        "repeats": rng.integers(0, size, length),
        "few_bins": rng.integers(0, 4, length),
        "sorted": np.arange(length),
    }[pattern].astype(np.int64)
    src = rng.integers(1, 100, length).astype(np.float64)
    bins = np.ones(size)
    expected = bins.copy()
    np.add.at(expected, ip, src)
    scatter(ip=ip, src=src, bins=bins, N=length, M=size)
    np.testing.assert_array_equal(bins, expected)


def test_rows_within_the_iterations_of_a_thread_take_the_copy(scatter):
    length = 1 << 16
    ip = (np.arange(length) % 4).astype(np.int64)
    bins = np.full(4, ABSORBING)
    scatter(ip=ip, src=np.ones(length), bins=bins, N=length, M=4)
    assert np.all(bins > ABSORBING), bins - ABSORBING


def test_more_rows_than_the_iterations_of_a_thread_take_atomics(scatter):
    length, size = 1 << 12, 1 << 16
    ip = np.where(np.arange(length) % 2 == 0, 0, size - 1).astype(np.int64)
    bins = np.full(size, ABSORBING)
    scatter(ip=ip, src=np.ones(length), bins=bins, N=length, M=size)
    np.testing.assert_array_equal(bins, ABSORBING)


def test_a_write_emitted_without_an_atomic_keeps_the_copy():
    sdfg = indirect_and_owned_sum.to_sdfg(simplify=True)
    sdfg.name = "range_private_owned_write"
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry):
            node.map.schedule = dace.ScheduleType.CPU_Multicore
    with mock.patch.object(scatter_privatization, "THREAD_PRIVATE_BYTES", 0):
        assert privatize_cpu_scatters(sdfg)
    assert any("_range_private" in name for _, name, _ in sdfg.arrays_recursive())
    assert not any(isinstance(block, ConditionalBlock) for block in sdfg.all_control_flow_blocks(recursive=True))
    length = 1 << 16
    rng = np.random.default_rng(1)
    ip = rng.integers(0, length, length).astype(np.int64)
    src = rng.integers(1, 100, length).astype(np.float64)
    bins = np.zeros(length)
    expected = src.copy()
    np.add.at(expected, ip, src)
    sdfg(ip=ip, src=src, bins=bins, N=length)
    np.testing.assert_array_equal(bins, expected)
