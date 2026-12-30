# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Splitting a kernel propagates the memlets of its state once: MapFission does it."""

from unittest import mock

import dace
from dace.sdfg import propagation
from dace.sdfg.nodes import MapEntry
from dace.transformation.dataflow import map_fission
from dace.transformation.passes.offloading import offload_to_accelerator
from dace.transformation.passes.offloading.offload_to_accelerator import OffloadToAccelerator
from dace.transformation.passes.offloading.split_kernels import fission_kernels_over_maps

N, M = dace.symbol("N"), dace.symbol("M")


@dace.program
def two_maps_in_one(A: dace.float64[N, M], B: dace.float64[N, M]):
    for i in dace.map[0:N]:
        for j in dace.map[0:M]:
            A[i, j] += 1.0
        for j in dace.map[0:M]:
            B[i, j] += 2.0


def test_a_split_kernel_state_is_propagated_once():
    sdfg = two_maps_in_one.to_sdfg(simplify=True)
    state = next(s for s in sdfg.states() if s.number_of_nodes())
    real = propagation.propagate_memlets_state
    propagated = []

    def counted(graph, propagated_state, *args):
        propagated.extend([propagated_state] if propagated_state is state else [])
        real(graph, propagated_state, *args)

    def counted_fission(kernels):
        with mock.patch.object(propagation, "propagate_memlets_state", counted):
            with mock.patch.object(map_fission, "propagate_memlets_state", counted):
                return fission_kernels_over_maps(kernels)

    with mock.patch.object(offload_to_accelerator, "fission_kernels_over_maps", counted_fission):
        OffloadToAccelerator().apply_pass(sdfg, {})

    assert len(propagated) == 1
    kernels = [n for n in state.nodes() if isinstance(n, MapEntry) and state.entry_node(n) is None]
    assert [len(k.map.params) for k in kernels] == [2, 2]
    sdfg.validate()


if __name__ == "__main__":
    test_a_split_kernel_state_is_propagated_once()
