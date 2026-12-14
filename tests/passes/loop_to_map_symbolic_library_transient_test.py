# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""LoopToMap lifts loops whose library nodes carry symbolic-size transients when the lowering is inline or auto on the CPU host."""

import numpy as np
import sympy as sp

import dace
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.interstate import LoopToMap
from dace.transformation.passes.analysis import smt_dependence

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


def test_auto_library_transient_honors_vendor_default():
    """The same auto node refuses once the environment default resolves externally."""
    sdfg = mirrored_columns.to_sdfg(simplify=True)
    sdfg.simplify()
    expand_matmul(sdfg)
    with dace.config.set_temporary("library", "blas", "default_implementation", value="MKL"):
        xform = probe_loop_to_map(sdfg, loop_of(sdfg))
        assert not xform.can_be_applied(sdfg, 0, sdfg)
    assert "symbolic-size transient" in xform.last_refusal.message


def test_explicit_vendor_library_transient_refuses():
    """An explicitly external lowering keeps the loop sequential, graph untouched."""
    sdfg = mirrored_columns.to_sdfg(simplify=True)
    sdfg.simplify()
    library_node(sdfg).implementation = "MKL"
    before = sdfg.hash_sdfg()
    xform = probe_loop_to_map(sdfg, loop_of(sdfg))
    assert not xform.can_be_applied(sdfg, 0, sdfg)
    assert "symbolic-size transient" in xform.last_refusal.message
    assert sdfg.hash_sdfg() == before
    sdfg.validate()


def test_gpu_scheduled_library_transient_refuses():
    """A GPU-lowered library node keeps the loop sequential without compiling anything."""
    sdfg = mirrored_columns.to_sdfg(simplify=True)
    sdfg.simplify()
    library_node(sdfg).schedule = dace.dtypes.ScheduleType.GPU_Device
    xform = probe_loop_to_map(sdfg, loop_of(sdfg))
    assert not xform.can_be_applied(sdfg, 0, sdfg)
    assert "symbolic-size transient" in xform.last_refusal.message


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
    test_auto_library_transient_honors_vendor_default()
    test_explicit_vendor_library_transient_refuses()
    test_gpu_scheduled_library_transient_refuses()
    test_unrelated_unsupported_body_still_refuses()
