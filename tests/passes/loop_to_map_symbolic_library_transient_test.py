# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""LoopToMap lifts loops whose library nodes carry symbolic-size transients, whichever library or device they lower to."""

import numpy as np
import pytest
import sympy as sp

import dace
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.interstate import LoopToMap
from dace.transformation.passes.analysis import smt_dependence
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu

assert smt_dependence.has_z3(), "z3-solver is a required dependency but the SMT oracle is unavailable"

M = dace.symbol("M")
N = dace.symbol("N")


@dace.program
def mirrored_columns(data: dace.float64[N, M], cov: dace.float64[M, M]):
    for i in range(M):
        cov[i, i:M] = data[:, i] @ data[:, i:M] / (np.float64(N) - 1.0)
        cov[i:M, i] = cov[i, i:M]


@dace.program
def early_exit(a: dace.float64[M], b: dace.float64[M]):
    for i in range(M):
        if a[i] > 0.0:
            break
        b[i] = a[i] + 1.0


def residual_labels(sdfg):
    return [c.label for c in sdfg.all_control_flow_regions(recursive=True) if isinstance(c, LoopRegion)]


def has_map(sdfg):
    return any(isinstance(n, nodes.MapEntry) for n, _ in sdfg.all_nodes_recursive())


def loop_of(sdfg):
    (loop,) = [c for c in sdfg.all_control_flow_regions(recursive=True) if isinstance(c, LoopRegion)]
    return loop


def probe_loop_to_map(sdfg, loop):
    xform = LoopToMap()
    xform.setup_match(sdfg, sdfg.cfg_id, -1, {LoopToMap.loop: loop}, 0, override=True)
    return xform


def library_node(sdfg):
    (node,) = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.LibraryNode)]
    return node


def expand_matmul(sdfg):
    """Specialize the one MatMul the way actual expansion would, returning its Gemm/Gemv form."""
    for node, state in sdfg.all_nodes_recursive():
        if type(node).__name__ == "MatMul":
            node.expand(state, "specialize")
            return next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.LibraryNode))
    raise AssertionError("no MatMul to specialize")


def mirrored_oracle(data):
    ref = np.zeros((data.shape[1], data.shape[1]))
    for i in range(data.shape[1]):
        ref[i, i:] = data[:, i] @ data[:, i:] / (data.shape[0] - 1.0)
        ref[i:, i] = ref[i, i:]
    return ref


def pin_symbolic_transients_to_stack(sdfg):
    """Mirror finalize's force-to-register so per-iteration sizes go on the stack."""
    for sd in sdfg.all_sdfgs_recursive():
        for desc in sd.arrays.values():
            if desc.transient and any(not isinstance(s, (int, sp.Integer)) for s in desc.shape):
                desc.storage = dace.dtypes.StorageType.Register(force=True)


def check_lift_keeps_the_values(sdfg):
    """Lift the loop of ``sdfg`` and run its map on 8 threads against the loop: iterations that shared the product's
    buffer would mix up their columns."""
    rng = np.random.default_rng(1)
    data = rng.random((400, 96))
    in_order, lifted = np.zeros((96, 96)), np.zeros((96, 96))
    sdfg(data=data, cov=in_order, M=96, N=400)
    assert np.allclose(in_order, mirrored_oracle(data))
    assert sdfg.apply_transformations_repeated([LoopToMap]) == 1
    assert residual_labels(sdfg) == []
    sdfg.name += "_lifted"
    pin_symbolic_transients_to_stack(sdfg)
    outer = [n for s in sdfg.states() for n in s.scope_children()[None] if isinstance(n, nodes.MapEntry)]
    assert len(outer) == 1
    outer[0].map.schedule = dace.ScheduleType.CPU_Multicore
    outer[0].map.schedule = outer[0].map.schedule.replace(num_threads=8)
    for _ in range(5):
        lifted[:] = 0
        sdfg(data=data, cov=lifted, M=96, N=400)
        assert np.allclose(lifted, in_order)


def test_mirrored_columns_parallelize_on_cpu():
    """The mirrored loop lifts to one map; the sequential loop is gone and the SDFG validates."""
    sdfg = mirrored_columns.to_sdfg(simplify=True)
    sdfg.simplify()
    assert sdfg.apply_transformations_repeated([LoopToMap]) > 0
    assert residual_labels(sdfg) == []
    assert has_map(sdfg)
    sdfg.validate()


def test_mirrored_columns_match_numpy():
    """The lifted map computes the mirrored covariance bit-exactly on multiple threads."""
    rng = np.random.default_rng(0)
    data = rng.random((24, 16))
    ref = mirrored_oracle(data)
    sdfg = mirrored_columns.to_sdfg(simplify=True)
    sdfg.simplify()
    assert sdfg.apply_transformations_repeated([LoopToMap]) > 0
    assert residual_labels(sdfg) == []
    sdfg.validate()
    pin_symbolic_transients_to_stack(sdfg)
    got = np.zeros((16, 16))
    sdfg(data=data, cov=got, M=16, N=24)
    assert np.allclose(got, ref)


def test_explicit_pure_library_transient_lifts():
    """An explicitly pure lowering lifts despite its symbolic-size transient."""
    sdfg = mirrored_columns.to_sdfg(simplify=True)
    sdfg.simplify()
    node = expand_matmul(sdfg)
    node.implementation = "pure"
    assert probe_loop_to_map(sdfg, loop_of(sdfg)).can_be_applied(sdfg, 0, sdfg)
    assert sdfg.apply_transformations_repeated([LoopToMap]) > 0
    assert residual_labels(sdfg) == []
    sdfg.validate()


def test_auto_library_transient_lifts_on_cpu():
    """An unresolved auto node on the host lifts like the proven pure path."""
    sdfg = mirrored_columns.to_sdfg(simplify=True)
    sdfg.simplify()
    node = expand_matmul(sdfg)
    assert node.implementation is None
    assert probe_loop_to_map(sdfg, loop_of(sdfg)).can_be_applied(sdfg, 0, sdfg)
    assert sdfg.apply_transformations_repeated([LoopToMap]) > 0
    assert residual_labels(sdfg) == []
    sdfg.validate()


def test_auto_library_transient_lifts_under_a_vendor_default():
    """The configured BLAS does not decide the canonical form: the auto node lifts and computes the loop's values."""
    sdfg = mirrored_columns.to_sdfg(simplify=True)
    sdfg.simplify()
    sdfg.name = "vendor_default"
    assert expand_matmul(sdfg).implementation is None
    with dace.config.set_temporary("library", "blas", "default_implementation", value="OpenBLAS"):
        check_lift_keeps_the_values(sdfg)


def test_explicit_vendor_library_transient_lifts():
    """A node pinned to a vendor library lifts and computes the loop's values."""
    sdfg = mirrored_columns.to_sdfg(simplify=True)
    sdfg.simplify()
    sdfg.name = "vendor_explicit"
    expand_matmul(sdfg).implementation = "OpenBLAS"
    check_lift_keeps_the_values(sdfg)


def test_gpu_scheduled_library_transient_lifts():
    sdfg = mirrored_columns.to_sdfg(simplify=True)
    sdfg.simplify()
    library_node(sdfg).schedule = dace.dtypes.ScheduleType.GPU_Device
    assert probe_loop_to_map(sdfg, loop_of(sdfg)).can_be_applied(sdfg, 0, sdfg)


@dace.program
def block_inverses(a: dace.float64[N, M, M], b: dace.float64[N, M, M], out: dace.float64[N, M, M]):
    for i in range(N):
        inverse = np.linalg.inv(a[i, :, :])
        out[i, :, :] = inverse @ b[i, :, :]


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["mirrored_columns", "block_inverses"])
def test_a_lifted_library_call_computes_the_values_on_the_device(name):
    """The offload, not LoopToMap, decides where the call runs: none that only the host can issue is left in a kernel."""
    import cupy

    sdfg = {"mirrored_columns": mirrored_columns, "block_inverses": block_inverses}[name].to_sdfg(simplify=True)
    sdfg.name = f"device_{name}"
    canonicalize(sdfg, target="gpu", validate=True)
    assert residual_labels(sdfg) == []
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu", validate=True)
    in_kernel = [
        n.implementation
        for n, st in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.LibraryNode) and in_a_kernel(st, n)
    ]
    assert not set(in_kernel) & {"OpenBLAS", "MKL", "cuBLAS", "cuSolverDn"}, in_kernel
    rng = np.random.default_rng(2)
    if name == "mirrored_columns":
        data, cov = rng.random((60, 40)), cupy.zeros((40, 40))
        sdfg(data=cupy.asarray(data), cov=cov, M=40, N=60)
        assert np.allclose(cupy.asnumpy(cov), mirrored_oracle(data))
        return
    a, b = rng.random((50, 12, 12)) + 12 * np.eye(12), rng.random((50, 12, 12))
    out = cupy.zeros((50, 12, 12))
    sdfg(a=cupy.asarray(a), b=cupy.asarray(b), out=out, M=12, N=50)
    assert np.allclose(cupy.asnumpy(out), np.linalg.inv(a) @ b)


def in_a_kernel(state, node):
    """Whether a GPU map encloses ``node``, across nested SDFGs."""
    while state is not None:
        entry = state.entry_node(node)
        while entry is not None:
            if entry.map.schedule in dace.dtypes.GPU_SCHEDULES:
                return True
            entry = state.entry_node(entry)
        node, state = state.sdfg.parent_nsdfg_node, state.sdfg.parent
    return False


def test_unrelated_unsupported_body_still_refuses():
    """A loop the guard never sees still refuses for its own structural reason."""
    sdfg = early_exit.to_sdfg(simplify=True)
    sdfg.simplify()
    xform = probe_loop_to_map(sdfg, loop_of(sdfg))
    assert not xform.can_be_applied(sdfg, 0, sdfg)
    assert "BreakBlock" in xform.last_refusal.message


if __name__ == "__main__":
    test_mirrored_columns_parallelize_on_cpu()
    test_mirrored_columns_match_numpy()
    test_explicit_pure_library_transient_lifts()
    test_auto_library_transient_lifts_on_cpu()
    test_auto_library_transient_lifts_under_a_vendor_default()
    test_explicit_vendor_library_transient_lifts()
    test_gpu_scheduled_library_transient_lifts()
    test_a_lifted_library_call_computes_the_values_on_the_device("mirrored_columns")
    test_a_lifted_library_call_computes_the_values_on_the_device("block_inverses")
    test_unrelated_unsupported_body_still_refuses()
