# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A buffer private to each run of a nested SDFG stays private to each iteration once the nested SDFG is inlined."""

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.transformation.interstate import InlineSDFG

N, M = dace.symbol("N"), dace.symbol("M")


def scratch_in_a_map(lifetime: dtypes.AllocationLifetime) -> dace.SDFG:
    """``B[i, :] = A[i, :] * 2 + 1`` through a heap buffer of the map body with ``lifetime``."""
    body = dace.SDFG("body")
    body.add_symbol("i", dace.int64)
    body.add_array("a", [N, M], dace.float64)
    body.add_array("b", [N, M], dace.float64)
    body.add_transient("scratch", [M], dace.float64, storage=dtypes.StorageType.CPU_Heap, lifetime=lifetime)
    inner = body.add_state()
    scratch = inner.add_access("scratch")
    fill = {"x": dace.Memlet("a[i, j]")}, "y = x * 2", {"y": dace.Memlet("scratch[j]")}
    use = {"x": dace.Memlet("scratch[j]")}, "y = x + 1", {"y": dace.Memlet("b[i, j]")}
    inner.add_mapped_tasklet("fill", {"j": "0:M"}, *fill, external_edges=True, output_nodes={"scratch": scratch})
    inner.add_mapped_tasklet("use", {"j": "0:M"}, *use, external_edges=True, input_nodes={"scratch": scratch})

    sdfg = dace.SDFG(f"scratch_in_a_map_{lifetime.name.lower()}")
    sdfg.add_array("A", [N, M], dace.float64)
    sdfg.add_array("B", [N, M], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("rows", {"i": "0:N"}, schedule=dtypes.ScheduleType.CPU_Multicore)
    node = state.add_nested_sdfg(body, {"a"}, {"b"}, {"N": N, "M": M, "i": "i"})
    state.add_memlet_path(state.add_read("A"), entry, node, dst_conn="a", memlet=dace.Memlet("A[0:N, 0:M]"))
    state.add_memlet_path(node, exit_, state.add_write("B"), src_conn="b", memlet=dace.Memlet("B[0:N, 0:M]"))
    return sdfg


@pytest.mark.parametrize("lifetime", [dtypes.AllocationLifetime.State, dtypes.AllocationLifetime.SDFG])
def test_a_buffer_of_a_map_body_is_allocated_per_iteration_after_inlining(lifetime):
    sdfg = scratch_in_a_map(lifetime)
    assert sdfg.apply_transformations(InlineSDFG) == 1
    code = sdfg.generate_code()[0].clean_code
    assert code.index("#pragma omp parallel for") < code.index("aligned_new_array<double>"), code

    a = np.random.default_rng(0).random((64, 500))
    b = np.zeros_like(a)
    sdfg(A=a, B=b, N=64, M=500)
    assert np.array_equal(b, a * 2 + 1)


if __name__ == "__main__":
    test_a_buffer_of_a_map_body_is_allocated_per_iteration_after_inlining(dtypes.AllocationLifetime.State)
    test_a_buffer_of_a_map_body_is_allocated_per_iteration_after_inlining(dtypes.AllocationLifetime.SDFG)
