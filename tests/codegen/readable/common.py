# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Helpers shared by the readable CPU code generator tests."""

import copy
import ctypes
import os
import signal
import tempfile
import traceback
from collections.abc import Callable

# Runs kernels on one OpenMP thread
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pytest

import dace
from dace.config import set_temporary

LEGACY = "legacy"
EXPERIMENTAL = "experimental_readable"
#: Codegen targets of the equivalence tests; the GPU one needs ``-m gpu``.
TARGETS = ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)]


def use_implementation(implementation: str):
    return set_temporary("compiler", "cpu", "implementation", value=implementation)


def generated_code(sdfg: dace.SDFG) -> str:
    """Concatenated generated code of ``sdfg`` (codegen only, no compile)."""
    return "\n".join((obj.clean_code or obj.code) for obj in sdfg.generate_code())


def code_for(
    build: Callable[[str], dace.SDFG], name: str, implementation: str = EXPERIMENTAL, gpu: bool = False
) -> str:
    """Generated code of ``build(name)`` under ``implementation``."""
    with use_implementation(implementation):
        sdfg = build(name)
        if gpu:
            sdfg.apply_gpu_transformations()
        return generated_code(sdfg)


def to_host(value):
    if type(value).__module__.split(".")[0] == "cupy":
        import cupy

        return cupy.asnumpy(value)
    return np.asarray(value)


def waitpid_with_timeout(pid: int, timeout: float) -> None:
    """``os.waitpid`` with a SIGALRM deadline; SIGKILL the child on timeout."""

    def on_alarm(signum, frame):
        raise TimeoutError

    previous = signal.signal(signal.SIGALRM, on_alarm)
    signal.alarm(int(timeout))
    try:
        status = os.waitpid(pid, 0)[1]
    except TimeoutError:
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        raise RuntimeError(f"isolated kernel run timed out after {timeout}s")
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    if not (os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0):
        raise RuntimeError(f"isolated kernel run failed (wait status={status})")


def pause_openmp_pools() -> None:
    """Pauses every loaded OpenMP runtime."""
    for soname in ("libgomp.so.1", "libomp.so.5", "libomp.so", "libiomp5.so"):
        try:
            runtime = ctypes.CDLL(soname, mode=os.RTLD_NOLOAD)
        except OSError:
            continue
        runtime.omp_pause_resource_all(1)  # omp_pause_soft


def run_isolated(build_and_run: Callable[[], dict], timeout: float = 300) -> dict:
    """Runs ``build_and_run() -> {name: array}`` in a forked child and returns its result. Supports CPU only."""
    handle, path = tempfile.mkstemp(suffix=".npz")
    os.close(handle)
    pause_openmp_pools()
    pid = os.fork()
    if pid == 0:
        try:
            outputs = build_and_run()
            np.savez(path, **{name: to_host(value) for name, value in outputs.items()})
            os._exit(0)
        except BaseException:  # noqa: BLE001 - never raise past the fork
            traceback.print_exc()
            os._exit(17)
    try:
        waitpid_with_timeout(pid, timeout)
        with np.load(path) as data:
            return {name: data[name] for name in data.files}
    finally:
        if os.path.exists(path):
            os.remove(path)


def run_variant(
    build: Callable[[str], dace.SDFG], name: str, implementation: str, base: dict, target: str = "cpu"
) -> dict[str, np.ndarray]:
    """Compiles and runs ``build(name)`` on a deep copy of ``base``; returns its arrays. CPU runs fork."""

    def work() -> dict[str, np.ndarray]:
        sdfg = build(name)
        if target == "gpu":
            sdfg.apply_gpu_transformations()
        arrays = copy.deepcopy(base)
        sdfg.compile()(**arrays)
        return {key: value for key, value in arrays.items() if isinstance(value, np.ndarray)}

    with use_implementation(implementation):
        return work() if target == "gpu" else run_isolated(work)


def tolerance_for(dtype) -> tuple[float, float]:
    """``(rtol, atol)``: fp64 tight, fp32 relaxed, integers exact."""
    dt = np.dtype(dtype)
    if dt.kind in "iub":
        return 0.0, 0.0
    single = (dt.kind == "f" and dt.itemsize <= 4) or (dt.kind == "c" and dt.itemsize <= 8)
    return (1e-5, 1e-6) if single else (1e-9, 1e-11)


def max_abs_diff(legacy: np.ndarray, experimental: np.ndarray) -> float:
    try:
        return float(np.nanmax(np.abs(legacy.astype(np.complex128) - experimental.astype(np.complex128))))
    except Exception:  # noqa: BLE001
        return float("nan")


def assert_outputs_equivalent(legacy: dict, experimental: dict, target: str, label: str = "") -> None:
    """Asserts equal outputs: bit-exact on CPU, within a dtype-aware tolerance on GPU."""
    legacy = {name: to_host(value) for name, value in legacy.items()}
    experimental = {name: to_host(value) for name, value in experimental.items()}
    assert set(legacy) == set(experimental), f"{label}: output-key mismatch {sorted(legacy)} vs {sorted(experimental)}"
    for name, lv in legacy.items():
        ev = experimental[name]
        assert lv.shape == ev.shape, f"{label}/{name}: shape {lv.shape} vs {ev.shape}"
        if target == "cpu":
            equal = np.array_equal(lv, ev, equal_nan=True) if lv.dtype.kind == "f" else np.array_equal(lv, ev)
            assert equal, f"{label}/{name}: not bit-exact vs legacy, max|diff|={max_abs_diff(lv, ev):.3e}"
        else:
            rtol, atol = tolerance_for(lv.dtype)
            assert np.allclose(lv, ev, rtol=rtol, atol=atol, equal_nan=True), (
                f"{label}/{name}: diverges from legacy, max|diff|={max_abs_diff(lv, ev):.3e}"
            )


def assert_bit_exact(
    build: Callable[[str], dace.SDFG], name: str, base: dict, target: str = "cpu"
) -> tuple[dict, dict]:
    """Runs ``build`` under both generators and compares; returns the (legacy, readable) outputs."""
    legacy = run_variant(build, name + "_legacy", LEGACY, base, target)
    experimental = run_variant(build, name + "_experimental", EXPERIMENTAL, base, target)
    assert_outputs_equivalent(legacy, experimental, target, name)
    return legacy, experimental


def pipeline_sdfg(name: str, shape: list, ranges: dict[str, str], index: str, **transient) -> dace.SDFG:
    """``T[index] = A[index] + 1`` then ``B[index] = T[index] * 2`` over ``ranges``; ``transient`` shapes ``T``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", shape, dace.float64)
    sdfg.add_array("B", shape, dace.float64)
    sdfg.add_transient("T", shape, dace.float64, **transient)
    write = sdfg.add_state("write")
    write.add_mapped_tasklet(
        "add_one",
        ranges,
        dict(a=dace.Memlet(f"A[{index}]")),
        "o = a + 1.0",
        dict(o=dace.Memlet(f"T[{index}]")),
        external_edges=True,
    )
    read = sdfg.add_state_after(write, "read")
    read.add_mapped_tasklet(
        "mul_two",
        ranges,
        dict(t=dace.Memlet(f"T[{index}]")),
        "o = t * 2.0",
        dict(o=dace.Memlet(f"B[{index}]")),
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


def index_function_body(code: str, array: str = "T") -> str:
    """The ``return`` line of the ``<array>_idx`` helper."""
    lines = [line.strip() for line in code.splitlines() if f"{array}_idx(" in line and "return" in line]
    assert lines, f"no {array}_idx helper"
    return lines[0]
