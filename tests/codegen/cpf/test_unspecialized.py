# Copyright 2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The unspecialized form (``finalize_for_target(..., specialize=False)``): default schedules, the fast library
implementations and atomics for an array scatter, with no CPU or GPU specialization pass."""

import ctypes
import pathlib
import tempfile

import numpy as np
import pytest

import dace
from dace.codegen.cpf import render
from dace.transformation.passes.canonicalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from tests.codegen.cpf.conftest import assert_matches, build_standalone, call_standalone, entry_argtypes
from tests.codegen.cpf.test_emission_cuda import nvcc_library

N = dace.symbol("N")
M = dace.symbol("M")


@dace.program
def product_and_scatter(
    a: dace.float64[N, N],
    b: dace.float64[N, N],
    c: dace.float64[N, N],
    idx: dace.int64[M],
    v: dace.float64[M],
    h: dace.float64[N],
):
    c[:] = a @ b
    for i in dace.map[0:M]:
        h[idx[i]] += v[i] * 2.0


def finalized(name: str, target: str, specialize: bool) -> dace.SDFG:
    sdfg = product_and_scatter.to_sdfg(simplify=True)
    sdfg.name = name
    canonicalize(sdfg, validate=True, validate_all=False, target=target)
    if target == "gpu":
        offload_to_gpu(sdfg, specialize=specialize)
    return finalize_for_target(sdfg, target, validate=True, specialize=specialize)


def arguments(n: int, m: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """``(inputs and outputs, expected outputs)``, with repeated scatter indices."""
    rng = np.random.default_rng(11)
    data = {
        "a": rng.random((n, n)),
        "b": rng.random((n, n)),
        "c": np.zeros((n, n)),
        "idx": rng.integers(0, n, m).astype(np.int64),
        "v": rng.random(m),
        "h": rng.random(n),
    }
    h = data["h"].copy()
    np.add.at(h, data["idx"], data["v"] * 2.0)
    return data, {"c": data["a"] @ data["b"], "h": h}


def test_unspecialized_cpu_form_scatters_by_atomics_and_runs_correct():
    sdfg = finalized("cpf_unspecialized_cpu", "cpu", specialize=False)
    for node, owner in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry):
            assert not node.map.omp_range_privatize, node.map.label
    rendering = render(sdfg)
    code = rendering.code
    assert "#pragma omp atomic update" in code, code
    assert "range-private" not in code and "__rp" not in code, code
    assert "cblas_dgemm" in code, code
    library = build_standalone(code, rendering.sdfg.name, link=rendering.link)
    data, expected = arguments(48, 4000)
    call_standalone(library, rendering.sdfg, {**data, "N": 48, "M": 4000})
    assert_matches(expected, {name: data[name] for name in expected}, rendering.sdfg.name)


def test_specialized_cpu_form_still_range_privatizes_the_scatter():
    code = render(finalized("cpf_specialized_cpu", "cpu", specialize=True)).code
    assert "range-private scatter reduction into h" in code, code


@pytest.mark.gpu
def test_unspecialized_cuda_form_uses_the_default_block_and_atomics_and_runs_correct():
    import cupy  # Deferred: the optional GPU dependency, needed only where a GPU runs this test.

    sdfg = finalized("cpf_unspecialized_cuda", "gpu", specialize=False)
    for node, owner in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry):
            assert node.map.gpu_block_size is None, node.map.label
    rendering = render(sdfg, language="cuda")
    default_block = dace.Config.get("compiler", "cuda", "default_block_size").replace(",", ", ")
    assert f"dim3({default_block})" in rendering.device_code, rendering.device_code
    assert "cpf_gpu_atomic(h" in rendering.device_code, rendering.device_code
    assert "cublasDgemm" in rendering.code, rendering.code
    with tempfile.TemporaryDirectory() as directory:
        entry = ctypes.CDLL(str(nvcc_library(rendering, pathlib.Path(directory), rendering.sdfg.name)))[
            rendering.sdfg.name
        ]
        entry.argtypes = entry_argtypes(rendering.sdfg)
        data, expected = arguments(48, 4000)
        device = {name: cupy.asarray(values) for name, values in data.items()}
        scalars = {"N": 48, "M": 4000}
        entry(
            *[
                ctypes.c_void_p(device[arg].data.ptr) if arg in device else scalars[arg]
                for arg in rendering.sdfg.arglist()
            ]
        )
        assert_matches(expected, {name: cupy.asnumpy(device[name]) for name in expected}, rendering.sdfg.name)


if __name__ == "__main__":
    test_unspecialized_cpu_form_scatters_by_atomics_and_runs_correct()
    test_specialized_cpu_form_still_range_privatizes_the_scatter()
    test_unspecialized_cuda_form_uses_the_default_block_and_atomics_and_runs_correct()
