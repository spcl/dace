# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A short map-free loop in a loop with kernels, or one sweeping a slice of an array, runs as ONE size-1 kernel, so
its arrays never leave the device; any other long one, or one inside a host loop without device work, stays host code.

Sparse Cholesky's column loop launches kernels and then runs a scatter loop over the column. As host code that loop
costs a copy of every array it touches in each direction per column. One GPU thread runs a long loop far slower than
the host unless the copies would move a whole array per sweep of its slice, and amg_setup's row loops of a host aggregation loop launched one kernel per row. The tests read the graph
only and need no GPU.
"""

import dace
from dace import dtypes
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.offloading.offload_to_accelerator import OffloadToAccelerator
from dace.transformation.passes.simplification.control_flow_raising import ControlFlowRaising

N = dace.symbol("N")
M = dace.symbol("M")


@dace.program
def recurrence_after_kernel(A: dace.float64[N], B: dace.float64[N]):
    for t in range(4):
        A[:] = A * 2.0
        for i in range(1, N):
            B[i] = B[i - 1] + A[i]


@dace.program
def row_recurrence_after_kernel(A: dace.float64[N, N]):
    for t in range(4):
        A[:, :] = A * 2.0
        for i in range(1, N):
            A[0, i] = A[0, i] + A[0, i - 1]


@dace.program
def recurrence_alone(A: dace.float64[N], B: dace.float64[N]):
    for i in range(1, N):
        B[i] = B[i - 1] + A[i]


@dace.program
def row_scatter_after_kernel(
    indptr: dace.int64[N + 1], indices: dace.int64[M], vals: dace.float64[M], A: dace.float64[N], B: dace.float64[N]
):
    for j in range(N):
        A[:] = A * 2.0
        for i in range(indptr[j], indptr[j + 1]):
            B[indices[i]] = B[indices[i]] + vals[i] * A[j]


@dace.program
def row_scatter_in_host_loop(
    indptr: dace.int64[N + 1], indices: dace.int64[M], vals: dace.float64[M], A: dace.float64[N], B: dace.float64[N]
):
    for t in range(4):
        A[:] = A * 2.0
        for j in range(N):
            for i in range(indptr[j], indptr[j + 1]):
                B[indices[i]] = B[indices[i]] + vals[i] * A[j]


@dace.program
def gather_scatter_over_a_column_matrix_after_kernel(
    psic: dace.float64[M], psi1: dace.float64[N, 1], nl: dace.int32[N], igk: dace.int32[N]
):
    for t in range(4):
        psic[:] = psic * 2.0
        for i in range(N):
            psic[nl[igk[i]]] = psi1[i, 0]


def offload(program: dace.program) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    ppl.Pipeline([ControlFlowRaising(), OffloadToAccelerator()]).apply_pass(sdfg, {})
    sdfg.validate()
    return sdfg


def loops_in_kernels(sdfg: dace.SDFG) -> tuple[int, int]:
    """The ``i`` loops under a size-1 ``GPU_Device`` map, and those left as host code."""
    inside = outside = 0
    for state in sdfg.states():
        scopes = state.scope_dict()
        for node in state.nodes():
            if not isinstance(node, nodes.NestedSDFG):
                continue
            holds = any(
                isinstance(region, LoopRegion) and region.loop_variable == "i"
                for region in node.sdfg.all_control_flow_regions()
            )
            entry = scopes[node]
            under_kernel = entry is not None and entry.map.schedule == dtypes.ScheduleType.GPU_Device
            inside += holds and under_kernel
    for region in sdfg.all_control_flow_regions():
        if isinstance(region, LoopRegion) and region.sdfg is sdfg and region.loop_variable == "i":
            outside += 1
    return inside, outside


def test_a_row_loop_beside_a_kernel_becomes_a_kernel():
    inside, outside = loops_in_kernels(offload(row_scatter_after_kernel))
    assert inside == 1 and outside == 0


def test_a_long_recurrence_beside_a_kernel_stays_host_code():
    inside, outside = loops_in_kernels(offload(recurrence_after_kernel))
    assert inside == 0 and outside == 1


def test_a_recurrence_over_a_row_of_a_matrix_beside_a_kernel_becomes_a_kernel():
    inside, outside = loops_in_kernels(offload(row_recurrence_after_kernel))
    assert inside == 1 and outside == 0


def test_a_recurrence_loop_with_no_kernel_beside_it_stays_host_code():
    inside, outside = loops_in_kernels(offload(recurrence_alone))
    assert inside == 0 and outside == 1


def test_a_row_loop_inside_a_host_loop_stays_host_code():
    inside, outside = loops_in_kernels(offload(row_scatter_in_host_loop))
    assert inside == 0 and outside == 1


def test_a_long_gather_scatter_over_a_matrix_beside_a_kernel_stays_host_code():
    inside, outside = loops_in_kernels(offload(gather_scatter_over_a_column_matrix_after_kernel))
    assert inside == 0 and outside == 1


if __name__ == "__main__":
    test_a_row_loop_beside_a_kernel_becomes_a_kernel()
    test_a_long_recurrence_beside_a_kernel_stays_host_code()
    test_a_recurrence_over_a_row_of_a_matrix_beside_a_kernel_becomes_a_kernel()
    test_a_recurrence_loop_with_no_kernel_beside_it_stays_host_code()
    test_a_row_loop_inside_a_host_loop_stays_host_code()
    test_a_long_gather_scatter_over_a_matrix_beside_a_kernel_stays_host_code()
