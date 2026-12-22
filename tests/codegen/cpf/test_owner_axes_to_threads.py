# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A GPU kernel whose accumulations its threads can own runs the owner axis as its threads and the reduced axis as a
loop in each, with no atomic (QE ``addusxx_g``'s ``rhoc[nl[ig]] += aux2(na, ig)``, ``nl`` declared ``INJECTIVE``);
an index that may repeat keeps the device atomic."""

import ctypes
import pathlib
import re
import subprocess

import numpy as np
import pytest

import dace
from dace import symbolic
from tests.codegen.cpf.conftest import render_gpu, require_gpu_backend

N = dace.symbol("N", dtype=dace.int64, positive=True)
M = dace.symbol("M", dtype=dace.int64, positive=True)
K = dace.symbol("K", dtype=dace.int64, positive=True)


def scatter_sum(out: dace.float64[N], a: dace.float64[M, K], perm: dace.int64[K]):
    for i in range(K):
        for j in range(M):
            out[perm[i]] = out[perm[i]] + a[j, i]


def program(injective: bool):
    facts = {"perm": [symbolic.Premise(symbolic.FactKind.DISTINCT)]} if injective else {}
    return dace.program(facts=facts)(scatter_sum)


def kernels(device_code: str) -> list[str]:
    return re.findall(r"__global__ void[^{]*\{.*?\n\}", device_code, re.DOTALL)


def test_an_injective_scatter_is_owned_by_its_threads():
    rendering = render_gpu(program(True), "cpf_owner_axes_injective")
    code = rendering.device_code
    assert "atomic" not in code, code
    (kernel,) = kernels(code)
    assert "threadIdx.y" not in kernel, "the reduced axis is no thread axis\n" + kernel
    assert re.search(r"for \(int64_t j = 0; j < M;", kernel), "each thread walks the reduced axis\n" + kernel
    assert re.search(r"out\[(\w+)\] = out\[\1\] \+", code), "one plain read-modify-write per update\n" + code


def test_a_scatter_through_an_unconstrained_index_keeps_the_atomic():
    rendering = render_gpu(program(False), "cpf_owner_axes_unconstrained")
    assert "cpf_gpu_atomic" in rendering.device_code, rendering.device_code


def hip_call(rendering, name: str, directory: pathlib.Path, arguments: dict) -> None:
    """Build the two units with hipcc, copy ``arguments``' arrays to the device, call the entry, copy them back."""
    objects = []
    for suffix, text in ((".cpp", rendering.code), (".hip", rendering.device_code)):
        source = directory / f"{name}{suffix}"
        source.write_text(text)
        objects.append(f"{source}.o")
        result = subprocess.run(
            ["hipcc", "-std=c++20", "-O2", "-fPIC", "-c", str(source), "-o", objects[-1]],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
    library = directory / f"lib{name}.so"
    result = subprocess.run(
        ["hipcc", "-shared", *objects, *rendering.link, "-o", str(library)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    hip = ctypes.CDLL("libamdhip64.so")
    pointers = {}
    for key, value in arguments.items():
        if isinstance(value, np.ndarray):
            pointers[key] = ctypes.c_void_p()
            assert hip.hipMalloc(ctypes.byref(pointers[key]), ctypes.c_size_t(value.nbytes)) == 0
            assert (
                hip.hipMemcpy(pointers[key], value.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(value.nbytes), 1)
                == 0
            )
    entry = ctypes.CDLL(str(library))[rendering.sdfg.name]
    entry(*[pointers[a] if a in pointers else ctypes.c_int64(arguments[a]) for a in rendering.sdfg.arglist()])
    assert hip.hipDeviceSynchronize() == 0
    for key, pointer in pointers.items():
        value = arguments[key]
        assert hip.hipMemcpy(value.ctypes.data_as(ctypes.c_void_p), pointer, ctypes.c_size_t(value.nbytes), 2) == 0
        hip.hipFree(pointer)


@pytest.mark.gpu
def test_an_owned_scatter_adds_what_numpy_adds(tmp_path: pathlib.Path):
    require_gpu_backend("hip")
    rendering = render_gpu(program(True), "cpf_owner_axes_numbers")
    n, m, k = 4099, 7, 3001
    rng = np.random.default_rng(0)
    perm = rng.permutation(n)[:k].astype(np.int64)
    a = rng.random((m, k))
    out = rng.random(n)
    expected = out.copy()
    np.add.at(expected, perm, a.sum(axis=0))
    hip_call(rendering, "cpf_owner_axes_numbers", tmp_path, {"out": out, "a": a, "perm": perm, "N": n, "M": m, "K": k})
    np.testing.assert_allclose(out, expected, rtol=1e-12)


if __name__ == "__main__":
    import tempfile

    test_an_injective_scatter_is_owned_by_its_threads()
    test_a_scatter_through_an_unconstrained_index_keeps_the_atomic()
    with tempfile.TemporaryDirectory() as scratch:
        test_an_owned_scatter_adds_what_numpy_adds(pathlib.Path(scratch))
