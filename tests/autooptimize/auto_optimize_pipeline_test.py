# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests the auto-optimization pass pipeline and its parameters."""

import json

import numpy as np
import pytest
import sympy

import dace
import dace.codegen.cpf
from dace.sdfg import nodes
from dace.transformation import pass_pipeline as ppl
from dace.transformation.auto.auto_optimize import auto_optimize
from dace.transformation.auto.fusion import GreedySubgraphFusion, StencilFusion
from dace.transformation.auto.library_nodes import SetFastImplementations
from dace.transformation.auto.pipeline import AutoOptimizePass, SpecializeSymbols
from dace.transformation.auto.wcr_tiling import TileWCRs

N = dace.symbol("N")


@dace.program
def smooth_and_sum(A: dace.float64[N], B: dace.float64[N], total: dace.float64[1]):
    tmp = A * 2
    for i in range(1, N - 1):
        B[i] = tmp[i - 1] + tmp[i + 1]
    for i in dace.map[0:N]:
        total += B[i]


def _expected(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, float]:
    B = B.copy()
    B[1:-1] = 2 * (A[:-2] + A[2:])
    return B, np.sum(B)


def _check(sdfg: dace.SDFG, n: int = 300, **symbols):
    A, B, total = np.random.rand(n), np.random.rand(n), np.zeros(1)
    expected_B, expected_total = _expected(A, B)
    sdfg(A=A, B=B, total=total, **symbols)
    assert np.allclose(B, expected_B)
    assert np.allclose(total, expected_total)


def _pass(pipeline: ppl.Pipeline, pass_type: type[ppl.Pass]) -> ppl.Pass:
    return next(p for p in pipeline.passes if type(p) is pass_type)


def _applied_passes(monkeypatch: pytest.MonkeyPatch, pipeline: AutoOptimizePass) -> list[str]:
    applied = []
    apply_subpass = AutoOptimizePass.apply_subpass

    def record(self, sdfg, p, state):
        applied.append(type(p).__name__)
        return apply_subpass(self, sdfg, p, state)

    monkeypatch.setattr(AutoOptimizePass, "apply_subpass", record)
    pipeline.apply_pass(smooth_and_sum.to_sdfg(simplify=True), {})
    return applied


def test_function_and_pass_are_equivalent():
    by_function = smooth_and_sum.to_sdfg(simplify=True)
    by_function.name = "auto_optimize_by_function"
    assert auto_optimize(by_function, dace.DeviceType.CPU) is by_function

    by_pass = smooth_and_sum.to_sdfg(simplify=True)
    by_pass.name = "auto_optimize_by_pass"
    results = AutoOptimizePass().apply_pass(by_pass, {})
    assert results["TileWCRs"] == 1

    def maps(sdfg):
        return sorted(str(n.map.range) for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))

    assert maps(by_function) == maps(by_pass)
    _check(by_function, N=300)
    _check(by_pass, N=300)


def test_pass_order(monkeypatch):
    """Passes are applied in the listed order, and dependencies only where they are needed."""
    applied = _applied_passes(monkeypatch, AutoOptimizePass())
    assert applied[:5] == [
        "EliminateTrivialMaps",
        "AutoParallelize",
        "CollapseMaps",
        "SimplifyAndFuseMaps",
        "GreedySubgraphFusion",
    ]
    # The maps are only simplified again if fusion modified the SDFG
    stages = [p for p in applied if p != "SimplifyAndFuseMaps"]
    assert stages[4:] == [
        "StencilFusion",
        "MoveLoopsIntoMaps",
        "TileWCRs",
        "CollapseOptimizedMaps",
        "SetFastImplementations",
        "ExpandLibraryNodes",
        "DisableOpenMPSections",
        "MoveSmallArraysToStack",
        "MakeTransientsPersistent",
        "SpecializeSymbols",
    ]


def test_gpu_passes():
    def names(**kwargs):
        return {type(p).__name__ for p in AutoOptimizePass(**kwargs).passes}

    gpu = dace.DeviceType.GPU
    assert not names() & {"OffloadToGPU", "ApplyGPUStorage"}
    assert names(device=gpu) - names() == {"OffloadToGPU"}
    assert names(device=gpu, use_gpu_storage=True) - names() == {"OffloadToGPU", "ApplyGPUStorage"}


def test_skip(monkeypatch):
    applied = _applied_passes(monkeypatch, AutoOptimizePass(skip={"TileWCRs", "AutoParallelize"}))
    assert not {"TileWCRs", "AutoParallelize"} & set(applied)


def test_invalid_pass_names():
    with pytest.raises(ValueError, match="not in the pipeline.*NoSuchPass"):
        AutoOptimizePass(skip={"NoSuchPass"})
    with pytest.raises(ValueError, match="depend on.*SimplifyAndFuseMaps"):
        AutoOptimizePass(skip={"SimplifyAndFuseMaps"})
    with pytest.raises(ValueError, match="not in the pipeline.*NoSuchPass"):
        AutoOptimizePass(pass_options={"NoSuchPass.tile_size": 1})
    # Without the passes that depend on it, a pass can be skipped
    AutoOptimizePass(skip={"SimplifyAndFuseMaps", "GreedySubgraphFusion", "StencilFusion"})


def test_parameters_reach_passes():
    pipeline = AutoOptimizePass(
        tile_size=32,
        prefer_partial_parallelism=False,
        stencil_tile_strides=(4, 8),
        library_priority=["pure"],
        library_blocklist=["MKL"],
        pass_options={"GreedySubgraphFusion.permutations_only": False, "FullMapFusion.only_toplevel_maps": True},
    )
    assert _pass(pipeline, TileWCRs).tile_size == 32
    assert _pass(pipeline, TileWCRs).prefer_partial_parallelism is False
    assert _pass(pipeline, StencilFusion).tile_strides == (4, 8)
    assert _pass(pipeline, SetFastImplementations).library_priority == ["pure"]
    assert _pass(pipeline, SetFastImplementations).library_blocklist == ["MKL"]
    assert _pass(pipeline, GreedySubgraphFusion).permutations_only is False
    simplify_and_fuse = next(p for p in pipeline.passes if type(p).__name__ == "SimplifyAndFuseMaps")
    assert next(p for p in simplify_and_fuse.passes if type(p).__name__ == "FullMapFusion").only_toplevel_maps


def test_tile_size():
    sdfg = smooth_and_sum.to_sdfg(simplify=True)
    sdfg.name = "auto_optimize_tile_size"
    AutoOptimizePass(tile_size=37).apply_pass(sdfg, {})
    steps = {step for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry) for *_, step in n.map.range}
    assert 37 in steps
    _check(sdfg, N=300)


def test_symbols():
    # The Python frontend gives all arguments of a program
    symbols = {"N": sympy.Integer(300), "A": np.zeros(300), "unrelated": 5}
    assert SpecializeSymbols(symbols).symbols == {"N": 300, "unrelated": 5}

    sdfg = smooth_and_sum.to_sdfg(simplify=True)
    sdfg.name = "auto_optimize_symbols"
    auto_optimize(sdfg, dace.DeviceType.CPU, symbols=symbols)
    assert sdfg.constants["N"] == 300
    assert "unrelated" not in sdfg.constants
    _check(sdfg)


def test_validation(monkeypatch):
    """The SDFG is validated once at the end, or after every pass."""
    calls = []
    validate = dace.SDFG.validate

    def record(self, *args, **kwargs):
        if self.parent_sdfg is None:  # Validation also visits nested SDFGs
            calls.append(self)
        return validate(self, *args, **kwargs)

    monkeypatch.setattr(dace.SDFG, "validate", record)
    for options, check in (
        (dict(validate=True), lambda n: n == 1),
        (dict(validate=False), lambda n: n == 0),
        (dict(validate_all=True), lambda n: n > 5),
    ):
        sdfg = smooth_and_sum.to_sdfg(simplify=True)
        calls.clear()
        AutoOptimizePass(**options).apply_pass(sdfg, {})
        assert check(len(calls)), (options, len(calls))


def test_pass_names_are_unique():
    """Passes are loaded by their class name, so no other pass may share the name of one in the pipeline."""
    names = [p.__name__ for p in ppl.Pass.subclasses_recursive()]
    pipeline = AutoOptimizePass(device=dace.DeviceType.GPU, use_gpu_storage=True)
    assert not [type(p).__name__ for p in pipeline.passes if names.count(type(p).__name__) != 1]


def test_library_nodes_stay_unexpanded():
    @dace.program
    def product(A: dace.float64[20, 20], B: dace.float64[20, 20], C: dace.float64[20, 20]):
        C[:] = A @ B

    for expand in (True, False):
        sdfg = product.to_sdfg(simplify=True)
        auto_optimize(sdfg, dace.DeviceType.CPU, expand=expand)
        library_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.LibraryNode)]
        assert library_nodes
        assert all((n.implementation is not None) == expand for n in library_nodes)


def test_serialization():
    pipeline = AutoOptimizePass(
        device=dace.DeviceType.GPU,
        symbols={"N": 20},
        tile_size=16,
        stencil_tile_strides=(2,),
        library_priority=["pure"],
        skip={"MoveLoopsIntoMaps"},
        pass_options={"GreedySubgraphFusion.recursive": False},
    )
    context = {"version": dace.__version__}  # SDFGs provide the version when they are loaded
    restored = ppl.Pass.from_json(json.loads(json.dumps(pipeline.to_json())), context)
    assert isinstance(restored, AutoOptimizePass)
    assert restored.to_json() == pipeline.to_json()
    assert [type(p) for p in restored.passes] == [type(p) for p in pipeline.passes]
    assert [type(p) for p in restored.pass_order()] == [type(p) for p in pipeline.pass_order()]
    assert _pass(restored, TileWCRs).tile_size == 16
    assert not _pass(restored, GreedySubgraphFusion).recursive


if __name__ == "__main__":
    test_function_and_pass_are_equivalent()
    for test in (test_pass_order, test_skip, test_validation):
        with pytest.MonkeyPatch.context() as mp:
            test(mp)
    test_gpu_passes()
    test_invalid_pass_names()
    test_parameters_reach_passes()
    test_tile_size()
    test_symbols()
    test_pass_names_are_unique()
    test_library_nodes_stay_unexpanded()
    test_serialization()
