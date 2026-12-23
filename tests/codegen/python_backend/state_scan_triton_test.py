# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A Triton kernel keeps a loop-carried symbol at its declared type: the GPU StateScan expansion seeds its int64
state from the int32 program id and a by-value scalar, and the step reassigns it from an int64 load."""

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes.state_scan import StateScan
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import offload_to_gpu
from tests.helpers.premises import nonnegative

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.tile,
    pytest.mark.triton,
    # Triton's own code generator builds an ast.AnnAssign Python 3.14 deprecates; not this backend's code
    pytest.mark.filterwarnings("ignore:AnnAssign.__init__ missing:DeprecationWarning"),
]

N, NS = dace.symbol("N", dace.int64), dace.symbol("NS", dace.int64)


@dace.program
def automaton_matches(delta: dace.int64[NS, 4], accept: dace.int64[NS], text: dace.int64[N], matches: dace.int64[1]):
    state = 0
    total = 0
    for i in range(N):
        state = delta[state, text[i]]
        total = total + accept[state]
    matches[0] = total


# Reproducer (aho_corasick, Triton): "Loop-carried variable state has initial type int32 but is re-assigned to
# int64 in loop" in the StateScan's block kernels
def test_a_state_scan_kernel_carries_its_state_at_the_declared_type():
    import cupy

    sdfg = automaton_matches.to_sdfg(simplify=True)
    canonicalize(nonnegative(sdfg, ["N", "NS"]), target="gpu")
    offload_to_gpu(sdfg, tile_programs=True)
    scans = [(node, parent) for node, parent in sdfg.all_nodes_recursive() if isinstance(node, StateScan)]
    assert len(scans) == 1, "the fixture is meant to lift its loop to one StateScan"
    scan, parent = scans[0]
    # The device expansion: its block maps become Triton kernels
    scan.implementation = "CUDA"
    scan.expand(parent)

    rng = np.random.default_rng(0)
    ns, n = 9, 3000
    delta = rng.integers(0, ns, (ns, 4))
    accept = rng.integers(0, 2, ns)
    text = rng.integers(0, 4, n)
    state, expected = 0, 0
    for symbol in text:
        state = delta[state, symbol]
        expected += accept[state]
    matches = cupy.zeros(1, np.int64)
    with (
        dace.config.set_temporary("compiler", "backend", value="python"),
        dace.config.set_temporary("compiler", "python", "tile_dialect", value="triton"),
    ):
        compiled = sdfg.compile()
        compiled(
            delta=cupy.asarray(delta), accept=cupy.asarray(accept), text=cupy.asarray(text), matches=matches, N=n, NS=ns
        )
    assert int(matches[0]) == expected


# Reproducer (aho_corasick, crc16, Triton): the backend expanded a host-level StateScan over GPU arrays with its
# pure, sequential host maps: "Trying to read an inaccessible data container ... in host code interstate edge"
def test_the_python_backend_expands_a_host_state_scan_over_gpu_arrays_on_the_device():
    import cupy

    sdfg = automaton_matches.to_sdfg(simplify=True)
    canonicalize(nonnegative(sdfg, ["N", "NS"]), target="gpu")
    offload_to_gpu(sdfg, tile_programs=True)
    assert sum(isinstance(node, StateScan) for node, parent in sdfg.all_nodes_recursive()) == 1

    rng = np.random.default_rng(1)
    ns, n = 7, 2000
    delta = rng.integers(0, ns, (ns, 4))
    accept = rng.integers(0, 2, ns)
    text = rng.integers(0, 4, n)
    state, expected = 0, 0
    for symbol in text:
        state = delta[state, symbol]
        expected += accept[state]
    matches = cupy.zeros(1, np.int64)
    with (
        dace.config.set_temporary("compiler", "backend", value="python"),
        dace.config.set_temporary("compiler", "python", "tile_dialect", value="triton"),
    ):
        compiled = sdfg.compile()
        compiled(
            delta=cupy.asarray(delta), accept=cupy.asarray(accept), text=cupy.asarray(text), matches=matches, N=n, NS=ns
        )
    assert int(matches[0]) == expected


if __name__ == "__main__":
    test_a_state_scan_kernel_carries_its_state_at_the_declared_type()
    test_the_python_backend_expands_a_host_state_scan_over_gpu_arrays_on_the_device()
