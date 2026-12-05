# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A rendering without boilerplate (``render(..., no_boilerplate=True)``): one unit the agent edits. On a device, the
default stream, every device transient carved from the caller's workspace, and the passes that get the SDFG there; on
the host, no buffer that outlives a call."""

import ctypes
import pathlib
import re
import tempfile

import numpy as np
import pytest

import dace
from dace.codegen.cpf import EntrySignature, render
from dace.libraries.blas.environments.openblas import OpenBLAS
from dace.libraries.fft.environments.fftw3 import FFTW3
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.gpu_specialization.bind_default_stream import DEFAULT_STREAM, DropExitStreamSync
from dace.transformation.passes.gpu_specialization.gpu_stream_scheduling import stream_sync_code
from dace.transformation.passes.workspace_carving import CarveTransientsFromWorkspace, DemotePersistentTransients
from tests.codegen.cpf.conftest import build_standalone, call_standalone, require_gpu_backend
from tests.codegen.cpf.test_emission_cuda import nvcc_library
from tests.codegen.cpf.test_vendor_libraries import CASES as VENDOR_CASES
from tests.codegen.cpf.test_vendor_libraries import SIZE as VENDOR_SIZE

N, M, K = (dace.symbol(name) for name in "NMK")
PAD = 3
PADDED_SIGNATURE = EntrySignature(
    ("x", "y", "N", "M", "K", "workspace", "workspace_size"), workspace="workspace", workspace_size="workspace_size"
)


def padded_transient_sdfg(name: str) -> dace.SDFG:
    """``y[i, j, k] = 2 * x[i, j, K - 1 - k] + 1`` through a 3-D device transient whose rows are padded by
    :data:`PAD`, written by one kernel and read reversed by the next."""
    sdfg = dace.SDFG(name)
    device = dace.StorageType.GPU_Global
    sdfg.add_array("x", [N, M, K], dace.float64, storage=device)
    sdfg.add_array("y", [N, M, K], dace.float64, storage=device)
    sdfg.add_array("t", [N, M, K], dace.float64, storage=device, transient=True, strides=[M * (K + PAD), K + PAD, 1])
    ranges = {"i": "0:N", "j": "0:M", "k": "0:K"}
    fill = sdfg.add_state("fill")
    fill.add_mapped_tasklet(
        "fill",
        ranges,
        {"a": dace.Memlet("x[i, j, k]")},
        "b = 2 * a",
        {"b": dace.Memlet("t[i, j, k]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    use = sdfg.add_state_after(fill, "use")
    use.add_mapped_tasklet(
        "use",
        ranges,
        {"a": dace.Memlet("t[i, j, K - 1 - k]")},
        "b = a + 1",
        {"b": dace.Memlet("y[i, j, k]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    return sdfg


def test_the_carve_sizes_a_padded_transient_by_its_strides():
    sdfg = padded_transient_sdfg("cpf_nb_padded_layout")
    sdfg.add_symbol("workspace_size", dace.int64)
    sdfg.add_array("workspace", ["workspace_size"], dace.uint8, storage=dace.StorageType.GPU_Global)
    layout = CarveTransientsFromWorkspace("workspace", "workspace_size").apply_pass(sdfg, {})
    sizes = {N: 3, M: 5, K: 7}
    assert layout.offsets == {"t": 0}
    # The last row's padding is never addressed, so the slot ends at the last element.
    elements = (sizes[N] - 1) * sizes[M] * (sizes[K] + PAD) + (sizes[M] - 1) * (sizes[K] + PAD) + sizes[K]
    assert int(dace.symbolic.evaluate(layout.size_bytes, sizes)) == 8 * elements + 64
    assert sdfg.arrays["t"].lifetime is dace.AllocationLifetime.SDFG


# Reproducer: the carve put same-size arrays back to back, so at a power-of-two extent element i of every array shared
# one cache set and warpx_field_gather's per-particle index arrays evicted each other (warpx_field_gather, job 926934)
def test_the_carve_staggers_arrays_off_one_cache_set():
    sdfg = dace.SDFG("cpf_nb_staggered_layout")
    sdfg.add_symbol("workspace_size", dace.int64)
    sdfg.add_array("workspace", ["workspace_size"], dace.uint8)
    sdfg.add_array("x", [N], dace.float64)
    for name in ("a", "b", "c"):
        sdfg.add_array(name, [N], dace.float64, transient=True)
    layout = CarveTransientsFromWorkspace("workspace", "workspace_size").apply_pass(sdfg, {})
    n = 1 << 16
    offsets = [int(dace.symbolic.evaluate(layout.offsets[name], {N: n})) for name in ("a", "b", "c")]
    assert offsets == [0, 8 * n + 64, 16 * n + 128]
    assert int(dace.symbolic.evaluate(layout.size_bytes, {N: n})) >= offsets[-1] + 8 * n


@pytest.mark.parametrize("language", ["cuda", "hip"])
def test_the_entry_carves_the_padded_transient_and_waits_once(language: str):
    rendering = render(
        padded_transient_sdfg(f"cpf_nb_padded_{language}"),
        language=language,
        signature=PADDED_SIGNATURE,
        no_boilerplate=True,
        check_compiles=False,
    )
    entry = rendering.code[rendering.code.index('extern "C"') :]
    assert rendering.device_code == ""
    assert "AUTO-GENERATED" not in rendering.code, "the one unit is the agent's to edit"
    assert "double * t = reinterpret_cast<double *>(workspace + 0);" in entry, entry
    assert "Malloc" not in entry and "Free" not in entry, entry
    # The closing device synchronization is the one wait: no stream wait before it.
    assert "StreamSynchronize" not in rendering.code, entry
    assert entry.rstrip().splitlines()[-2].strip() == f"cpf_gpu_check({language}DeviceSynchronize());", entry
    # A kernel is its thread indices, one guard and the statement: no block that scopes nothing
    kernel = rendering.code[rendering.code.index("__global__") : rendering.code.index('extern "C"')]
    assert kernel.count("if (") == 2 and not re.search(r"^\s*\{$", kernel, re.MULTILINE), kernel


@pytest.mark.gpu
def test_the_padded_transient_runs_in_a_workspace_of_exactly_the_bound():
    require_gpu_backend("cuda")
    import cupy  # Deferred: the optional GPU dependency, needed only where a GPU runs this test.

    name = "cpf_nb_padded_run"
    rendering = render(padded_transient_sdfg(name), language="cuda", signature=PADDED_SIGNATURE, no_boilerplate=True)
    sizes = {"N": 3, "M": 33, "K": 129}
    x = np.random.default_rng(7).random((sizes["N"], sizes["M"], sizes["K"]))
    nbytes = int(dace.symbolic.evaluate(dace.symbolic.pystr_to_symbolic(rendering.workspace_bytes), sizes))
    workspace = cupy.full(nbytes, 0xA5, dtype=cupy.uint8)
    device = {"x": cupy.asarray(x), "y": cupy.zeros_like(cupy.asarray(x)), "workspace": workspace}
    scalars = {**sizes, "workspace_size": nbytes}
    with tempfile.TemporaryDirectory() as directory:
        entry = ctypes.CDLL(str(nvcc_library(rendering, pathlib.Path(directory), name)))[name]
        entry.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 3 + [ctypes.c_void_p, ctypes.c_int64]
        entry(*[ctypes.c_void_p(device[a].data.ptr) if a in device else scalars[a] for a in PADDED_SIGNATURE.order])
    np.testing.assert_array_equal(cupy.asnumpy(device["y"]), 2 * x[:, :, ::-1] + 1)


def gpu_then_sync_sdfg() -> tuple[dace.SDFG, dace.SDFGState, dace.SDFGState]:
    """A kernel state, a default-stream wait spliced after it, a host state, and the wait that ends the program."""
    sdfg = dace.SDFG("cpf_nb_exit_sync")
    sdfg.add_array("a", [N], dace.float64, storage=dace.StorageType.GPU_Global)
    kernel = sdfg.add_state("kernel")
    kernel.add_mapped_tasklet(
        "twice",
        {"i": "0:N"},
        {"x": dace.Memlet("a[i]")},
        "y = 2 * x",
        {"y": dace.Memlet("a[i]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    states = [kernel]
    for label in ("spliced", "host", "exit"):
        state = sdfg.add_state_after(states[-1], label)
        if label != "host":
            state.add_tasklet("wait", {}, {}, stream_sync_code([DEFAULT_STREAM]), dace.Language.CPP, side_effects=True)
        states.append(state)
    return sdfg, states[1], states[3]


def test_only_the_wait_that_ends_the_program_is_dropped():
    sdfg, spliced, exit_state = gpu_then_sync_sdfg()
    assert DropExitStreamSync().apply_pass(sdfg, {}) == 1
    assert exit_state not in sdfg.nodes()
    assert spliced in sdfg.nodes() and len(spliced.nodes()) == 1
    assert DropExitStreamSync().apply_pass(sdfg, {}) is None


def test_persistent_transients_of_the_top_level_sdfg_are_demoted():
    sdfg = dace.SDFG("cpf_nb_demote")
    persistent = dace.AllocationLifetime.Persistent
    sdfg.add_array("kept", [N], dace.float64, transient=True, lifetime=persistent)
    sdfg.add_array("argument", [N], dace.float64, lifetime=persistent)
    nested = dace.SDFG("cpf_nb_demote_inner")
    nested.add_array("inner", [N], dace.float64, transient=True, lifetime=persistent)
    sdfg.add_state().add_nested_sdfg(nested, {}, {})
    assert DemotePersistentTransients().apply_pass(sdfg, {}) == 1
    assert sdfg.arrays["kept"].lifetime is dace.AllocationLifetime.SDFG
    assert sdfg.arrays["argument"].lifetime is persistent
    assert nested.arrays["inner"].lifetime is persistent


def test_a_constant_the_kernel_and_the_entry_share_is_defined_once():
    """The device unit and the frame each wrote the SDFG's constants and size helpers; one unit holds them once
    (ext_break_capture, tsvc_2_s3112: hipcc refused the redefinition)."""
    sdfg = padded_transient_sdfg("cpf_nb_constant")
    sdfg.add_constant("SCALE", 2.0)
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, dace.sdfg.nodes.Tasklet) and node.label == "fill":
                node.code = dace.properties.CodeBlock("b = SCALE * a")
    rendering = render(sdfg, language="hip", signature=PADDED_SIGNATURE, no_boilerplate=True, check_compiles=False)
    definitions = [
        line for line in rendering.code.splitlines() if line.startswith(("constexpr ", "[[maybe_unused]] static"))
    ]
    assert definitions and len(definitions) == len(set(definitions)), rendering.code


def host_loop_around_a_kernel_sdfg() -> dace.SDFG:
    """A sequential host map whose body is a nested SDFG launching a kernel per trip of its own loop: the loop keeps
    the nest from being inlined, so it becomes a host function the entry calls."""
    inner = dace.SDFG("cpf_nb_nested_launch_inner")
    inner.add_array("a", [N, N, N], dace.float64, storage=dace.StorageType.GPU_Global)
    inner.add_symbol("i", dace.int64)
    loop = LoopRegion("levels", "k < N", "k", "k = 0", "k = k + 1")
    inner.add_node(loop, is_start_block=True)
    loop.add_state("launch", is_start_block=True).add_mapped_tasklet(
        "twice",
        {"j": "0:N"},
        {"x": dace.Memlet("a[i, k, j]")},
        "y = 2 * x",
        {"y": dace.Memlet("a[i, k, j]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    sdfg = dace.SDFG("cpf_nb_nested_launch")
    sdfg.add_array("a", [N, N, N], dace.float64, storage=dace.StorageType.GPU_Global)
    outer = sdfg.add_state("outer")
    entry, exit_node = outer.add_map("rows", {"i": "0:N"}, schedule=dace.ScheduleType.Sequential)
    nest = outer.add_nested_sdfg(inner, {"a"}, {"a"}, {"i": "i", "N": "N"})
    whole = dace.Memlet("a[0:N, 0:N, 0:N]")
    outer.add_memlet_path(outer.add_read("a"), entry, nest, dst_conn="a", memlet=whole)
    outer.add_memlet_path(nest, exit_node, outer.add_write("a"), src_conn="a", memlet=dace.Memlet.from_memlet(whole))
    return sdfg


@pytest.mark.parametrize("language", ["cuda", "hip"])
def test_a_host_function_launching_a_kernel_takes_no_state_the_unit_does_not_declare(language: str):
    """icon_velocity_tendencies: the nest took ``<name>_state_t *__state`` although the lean unit emits no struct."""
    rendering = render(host_loop_around_a_kernel_sdfg(), language=language, no_boilerplate=True, check_compiles=False)
    assert "__state" not in rendering.code, rendering.code


BANNER = "/* DaCe AUTO-GENERATED FILE. DO NOT MODIFY */\n"
HOST_LANGUAGES = ["c++", "c"]
HOST_SIGNATURE = EntrySignature(("x", "y", "N", "workspace", "workspace_size"), "workspace", "workspace_size")


def host_sdfg(name: str, lifetime: dace.AllocationLifetime = dace.AllocationLifetime.Persistent) -> dace.SDFG:
    """``y = 2 * x + 1`` through a transient ``t`` of ``lifetime``; a persistent one a v1 host unit keeps across
    calls."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("y", [N], dace.float64)
    sdfg.add_array("t", [N], dace.float64, transient=True, lifetime=lifetime)
    first = sdfg.add_state("twice")
    first.add_mapped_tasklet(
        "twice", {"i": "0:N"}, {"a": dace.Memlet("x[i]")}, "b = 2 * a", {"b": dace.Memlet("t[i]")}, external_edges=True
    )
    second = sdfg.add_state_after(first, "plus_one")
    second.add_mapped_tasklet(
        "plus_one",
        {"i": "0:N"},
        {"a": dace.Memlet("t[i]")},
        "b = a + 1",
        {"b": dace.Memlet("y[i]")},
        external_edges=True,
    )
    return sdfg


def unit_name(prefix: str, language: str) -> str:
    return f"{prefix}_{'c' if language == 'c' else 'cxx'}"


def assert_lean_host(code: str) -> None:
    """The host lean invariants: no banner, and no static buffer kept across calls."""
    assert "AUTO-GENERATED" not in code, "the one unit is the agent's to edit"
    assert "__cpf_persistent_" not in code, code


def aligned_workspace(nbytes: int) -> np.ndarray:
    backing = np.zeros(nbytes + 64, dtype=np.uint8)
    start = (-backing.ctypes.data) % 64
    return backing[start : start + nbytes]


@pytest.mark.parametrize("language", HOST_LANGUAGES)
def test_a_host_unit_without_boilerplate_keeps_no_buffer_across_calls(language: str):
    """Without a workspace the persistent buffer is the entry's per-call allocation, not a static one that grows."""
    name = unit_name("cpf_nb_host", language)
    sdfg = host_sdfg(name)
    assert "__cpf_persistent_t" in render(sdfg, language=language, hints="none", check_compiles=False).code
    lean = render(sdfg, language=language, hints="none", no_boilerplate=True)
    assert_lean_host(lean.code)
    library = build_standalone(lean.code, name, language=language)
    rng = np.random.default_rng(11)
    for n in (5, 17):  # a second, larger call: nothing sized by the first one survives it
        x = rng.random(n)
        y = np.zeros(n)
        call_standalone(library, lean.sdfg, {"x": x, "y": y, "N": n})
        np.testing.assert_allclose(y, 2 * x + 1)


@pytest.mark.parametrize("language", HOST_LANGUAGES)
def test_the_bench_cpu_form_carves_the_persistent_buffer_from_the_workspace(language: str):
    """The CPU form HPCAgent-Bench serves (short names, hints, the ABI signature with a workspace pair, no
    boilerplate) takes the persistent buffer from the workspace and runs in exactly ``workspace_bytes``."""
    name = unit_name("cpf_nb_bench", language)
    lean = render(
        host_sdfg(name),
        language=language,
        signature=HOST_SIGNATURE,
        hints="kinds",
        llm_friendly=True,
        no_boilerplate=True,
    )
    assert_lean_host(lean.code)
    library = build_standalone(lean.code, name, language=language)
    rng = np.random.default_rng(12)
    for n in (5, 17):
        nbytes = int(dace.symbolic.evaluate(dace.symbolic.pystr_to_symbolic(lean.workspace_bytes), {N: n}))
        assert nbytes >= 8 * n, lean.workspace_bytes
        x = rng.random(n)
        y = np.zeros(n)
        arguments = {"x": x, "y": y, "N": n, "workspace": aligned_workspace(nbytes), "workspace_size": nbytes}
        call_standalone(library, lean.sdfg, arguments, lean.arguments)
        np.testing.assert_allclose(y, 2 * x + 1)


@pytest.mark.parametrize("language", HOST_LANGUAGES)
def test_without_persistent_buffers_the_lean_unit_is_the_standard_one_without_its_banner(language: str):
    sdfg = host_sdfg(unit_name("cpf_nb_same", language), dace.AllocationLifetime.SDFG)
    standard = render(sdfg, language=language, check_compiles=False).code
    lean = render(sdfg, language=language, check_compiles=False, no_boilerplate=True).code
    assert BANNER in standard
    assert lean == standard.replace(BANNER, "", 1)


@pytest.mark.parametrize("language", HOST_LANGUAGES)
@pytest.mark.parametrize("label", ["gemm", "fft"])
def test_a_lean_host_unit_calling_a_vendor_library_computes_what_numpy_does(label: str, language: str):
    """A BLAS call and an FFTW plan (its plan cache is the one static a lean unit keeps) in the lean form."""
    program, call, family, make_inputs, expected = VENDOR_CASES[label]
    environment = FFTW3 if family == "fftw" else OpenBLAS
    if not environment.is_installed():
        pytest.skip(f"{environment.__name__} is not installed here")
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name = unit_name(f"cpf_nb_{label}", language)
    lean = render(sdfg, language=language, no_boilerplate=True)
    assert_lean_host(lean.code)
    assert f"{call}(" in lean.code
    library = build_standalone(lean.code, sdfg.name, language=language)
    inputs = make_inputs(np.random.default_rng(0))
    want = expected(inputs)
    arguments = {**inputs, **{name: np.zeros_like(value) for name, value in want.items()}, "N": VENDOR_SIZE}
    call_standalone(library, lean.sdfg, arguments, lean.arguments)
    for name, value in want.items():
        np.testing.assert_allclose(arguments[name], value, rtol=1e-10, atol=1e-10)


if __name__ == "__main__":
    test_the_carve_sizes_a_padded_transient_by_its_strides()
    test_the_carve_staggers_arrays_off_one_cache_set()
    test_the_entry_carves_the_padded_transient_and_waits_once("cuda")
    test_the_entry_carves_the_padded_transient_and_waits_once("hip")
    test_the_padded_transient_runs_in_a_workspace_of_exactly_the_bound()
    test_only_the_wait_that_ends_the_program_is_dropped()
    test_persistent_transients_of_the_top_level_sdfg_are_demoted()
    test_a_constant_the_kernel_and_the_entry_share_is_defined_once()
    for host_language in HOST_LANGUAGES:
        test_a_host_unit_without_boilerplate_keeps_no_buffer_across_calls(host_language)
        test_the_bench_cpu_form_carves_the_persistent_buffer_from_the_workspace(host_language)
        test_without_persistent_buffers_the_lean_unit_is_the_standard_one_without_its_banner(host_language)
        for vendor_label in ("gemm", "fft"):
            test_a_lean_host_unit_calling_a_vendor_library_computes_what_numpy_does(vendor_label, host_language)
