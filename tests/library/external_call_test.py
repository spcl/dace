# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import ctypes
import ctypes.util
import pathlib
import re
import shutil
import subprocess
import warnings

import numpy as np
import pytest

import dace
from dace import symbolic
from dace.codegen import cpf
from dace.libraries.standard.nodes import Reduce, external_call
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation import helpers, passes
from dace.transformation.interstate import LoopTiling
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.canonicalize.fresh_names import lowest_free_suffix
from dace.transformation.passes.canonicalize.untile_loops import UntileLoops
from dace.transformation.passes.outline_to_external_calls import replace_with_external_call

N = dace.symbol("N", dtype=dace.int64)
M = dace.symbol("M", dtype=dace.int64)
SIZE = 64


@dace.program
def two_nests(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    for i in dace.map[0:N]:
        b[i] = a[i] * 2.0
    for i in dace.map[0:N]:
        c[i] = b[i] + 1.0


@dace.program
def scale(a: dace.float64[N], b: dace.float64[N]):
    for i in dace.map[0:N]:
        b[i] = a[i] * 2.0


@dace.program
def scale_by(a: dace.float64[N], alpha: dace.float64, b: dace.float64[N]):
    for i in dace.map[0:N]:
        b[i] = a[i] * alpha


@dace.program
def increment(a: dace.float64[N]):
    for i in dace.map[0:N]:
        a[i] = a[i] + 1.0


@dace.program
def accumulate_steps(a: dace.float64[N], b: dace.float64[N], T: dace.int64):
    for t in range(T):
        for i in dace.map[0:N]:
            b[i] = b[i] + a[i] * t


@dace.program
def total(a: dace.float64[N], out: dace.float64[1]):
    out[0] = np.sum(a)


@dace.program
def first_doubled(a: dace.float64[N], out: dace.float64[1]):
    for i in dace.map[0:1]:
        out[i] = a[i] * 2.0


@dace.program
def strided_sum(a: dace.float64[N], out: dace.float64[1], inc: dace.int64):
    s = 0.0
    for i in range(N - 1):
        off = inc + i
        s = s + a[off]
    out[0] = s


@dace.program
def first_part(a: dace.float64[N]):
    for i in dace.map[0:M]:
        a[i] = a[i] + 1.0


def outlined(program, name: str):
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name = name
    calls = passes.outline_to_external_calls(sdfg)
    return sdfg, calls


def compiled_object(tmp_path: pathlib.Path, source: str) -> pathlib.Path:
    compiler = shutil.which("gcc")
    assert compiler is not None, "the ExternCall tests build their library with gcc"
    unit, obj = tmp_path / "kernel.c", tmp_path / "kernel.o"
    unit.write_text("#include <stdint.h>\n" + source)
    subprocess.run([compiler, "-O2", "-fPIC", "-c", str(unit), "-o", str(obj)], check=True)
    return obj


def shared_library(tmp_path: pathlib.Path, source: str) -> str:
    obj, lib = compiled_object(tmp_path, source), tmp_path / "libkernel.so"
    subprocess.run([shutil.which("gcc"), "-shared", str(obj), "-o", str(lib)], check=True)
    return str(lib)


def static_library(tmp_path: pathlib.Path, source: str) -> str:
    obj, lib = compiled_object(tmp_path, source), tmp_path / "libkernel.a"
    subprocess.run(["ar", "rcs", str(lib), str(obj)], check=True)
    return str(lib)


def generated_code(sdfg: dace.SDFG) -> str:
    return "\n".join(obj.clean_code for obj in sdfg.generate_code() if obj.language == "cpp")


def test_each_top_level_nest_becomes_an_external_call_and_the_program_is_unchanged():
    sdfg, calls = outlined(two_nests, "extcall_two_nests")
    a = np.random.default_rng(0).random(SIZE)
    b, c = np.zeros(SIZE), np.zeros(SIZE)

    sdfg(a=a, b=b, c=c, N=SIZE)

    top_nodes = [n for state in sdfg.nodes() for n in state.nodes()]
    assert len(calls) == 2
    assert not any(isinstance(n, nodes.NestedSDFG) for n in top_nodes)
    assert [list(call.abi_order) for call in calls] == [["a", "b", "N"], ["b", "c", "N"]]
    assert np.array_equal(c, a * 2.0 + 1.0)


def test_the_recorded_signature_follows_the_nested_sdfg_convention():
    sdfg, (call,) = outlined(scale_by, "extcall_signature")

    assert call.symbol == call.name
    assert list(call.abi_order) == ["a", "alpha", "b", "N"]
    assert call.signature == "const double* __restrict__ a, double alpha, double* __restrict__ b, int64_t N"


def test_a_static_library_with_the_recorded_signature_links_into_the_program(tmp_path):
    sdfg, (call,) = outlined(scale, "extcall_static")
    # triples, while the nest doubles: the result shows which body ran
    call.lib_path = static_library(
        tmp_path,
        f"void {call.symbol}(const double* restrict a, double* restrict b, int64_t N) {{"
        " for (int64_t i = 0; i < N; ++i) b[i] = 3.0 * a[i]; }",
    )
    call.implementation = "ExternCall"
    a = np.random.default_rng(1).random(SIZE)
    b = np.zeros(SIZE)

    sdfg(a=a, b=b, N=SIZE)

    assert (
        f'extern "C" void {call.symbol}(const double* __restrict__ a, double* __restrict__ b, int64_t N);'
        in generated_code(sdfg)
    )
    assert np.array_equal(b, a * 3.0)


def test_link_flags_bring_the_shared_library_a_static_kernel_needs(tmp_path):
    sdfg, (call,) = outlined(scale, "extcall_dependency")
    dep = tmp_path / "dep"
    dep.mkdir()
    (dep / "dep.c").write_text("double dep_factor(void) { return 3.0; }\n")
    subprocess.run(
        [shutil.which("gcc"), "-fPIC", "-shared", str(dep / "dep.c"), "-o", str(dep / "libdep.so")], check=True
    )
    call.lib_path = static_library(
        tmp_path,
        "double dep_factor(void);\n"
        f"void {call.symbol}(const double* a, double* b, int64_t N) {{"
        " for (int64_t i = 0; i < N; ++i) b[i] = dep_factor() * a[i]; }",
    )
    call.implementation, call.link_flags = "ExternCall", [f"-L{dep}", "-ldep", f"-Wl,-rpath,{dep}"]
    a = np.random.default_rng(5).random(SIZE)
    b = np.zeros(SIZE)

    sdfg(a=a, b=b, N=SIZE)

    assert np.array_equal(b, a * 3.0)


def test_a_custom_abi_order_derives_its_signature_and_call_in_that_order(tmp_path):
    sdfg, (call,) = outlined(scale, "extcall_order")
    call.lib_path = shared_library(
        tmp_path,
        "void triple(int64_t N, double* b, const double* a) { for (int64_t i = 0; i < N; ++i) b[i] = 3.0 * a[i]; }",
    )
    call.implementation, call.symbol, call.abi_order, call.signature = "ExternCall", "triple", ["N", "b", "a"], ""
    a = np.random.default_rng(2).random(SIZE)
    b = np.zeros(SIZE)

    sdfg(a=a, b=b, N=SIZE)

    assert 'extern "C" void triple(int64_t N, double* __restrict__ b, const double* __restrict__ a);' in (
        generated_code(sdfg)
    )
    assert np.array_equal(b, a * 3.0)


def test_a_signature_whose_arity_differs_from_the_abi_order_is_refused():
    sdfg, (call,) = outlined(scale, "extcall_arity")
    call.implementation, call.lib_path, call.signature = "ExternCall", "/opt/libkernel.a", "const double* a, double* b"

    with pytest.raises(ValueError, match="2 parameters, abi_order 3"):
        sdfg.expand_library_nodes()


def test_a_read_only_scalar_crosses_the_call_by_value(tmp_path):
    sdfg, (call,) = outlined(scale_by, "extcall_scale_by")
    call.lib_path = shared_library(
        tmp_path,
        f"void {call.symbol}(const double* a, double alpha, double* b, int64_t N) {{"
        " for (int64_t i = 0; i < N; ++i) b[i] = alpha * a[i] + 1.0; }",
    )
    call.implementation = "ExternCall"
    a = np.random.default_rng(3).random(SIZE)
    b = np.zeros(SIZE)

    sdfg(a=a, alpha=0.5, b=b, N=SIZE)

    assert np.array_equal(b, a * 0.5 + 1.0)


def test_a_by_value_parameter_whose_scalar_became_a_one_element_array_still_gets_the_value(tmp_path):
    # the library is built while alpha is a Scalar; a later pass turns it into a length-1 Array
    sdfg, (call,) = outlined(scale_by, "extcall_scalar_became_array")
    call.lib_path = shared_library(
        tmp_path,
        f"void {call.symbol}(const double* a, double alpha, double* b, int64_t N) {{"
        " for (int64_t i = 0; i < N; ++i) b[i] = alpha * a[i] + 1.0; }",
    )
    call.implementation = "ExternCall"
    sdfg.arrays["alpha"] = dace.data.Array(dace.float64, (1,))
    a = np.random.default_rng(4).random(SIZE)
    b = np.zeros(SIZE)

    sdfg(a=a, alpha=np.array([0.5]), b=b, N=SIZE)

    assert np.array_equal(b, a * 0.5 + 1.0)


def extern_call_tasklet(call: external_call.ExternalCall, sdfg: dace.SDFG) -> nodes.Tasklet:
    """``call`` expanded with ExternCall (a library path is only named, never linked here), as its tasklet."""
    call.lib_path, call.implementation = "libnot_linked.a", "ExternCall"
    state = next(state for state in sdfg.states() if call in state.nodes())
    call.expand(state)
    return next(node for node in state.nodes() if isinstance(node, nodes.Tasklet) and node.label == call.name)


@pytest.mark.parametrize("storage,by_pointer", [(dace.StorageType.Default, False), (dace.StorageType.GPU_Global, True)])
def test_device_memory_reaches_the_call_as_its_pointer_never_a_host_copy(storage, by_pointer):
    """A one-element host container crosses as the address of its element; on the device that element is not
    readable from the host, so the call takes the device pointer itself."""
    sdfg, (call,) = outlined(first_doubled, f"extcall_first_{storage.name}")
    sdfg.arrays["out"].storage = storage

    tasklet = extern_call_tasklet(call, sdfg)

    assert isinstance(tasklet.out_connectors["_out_out"], dace.pointer) is by_pointer
    assert ("&_out_out" in tasklet.code.as_string) is not by_pointer


def test_a_gpu_scheduled_call_is_ordered_after_the_sdfg_stream_and_before_its_successors():
    sdfg, (call,) = outlined(scale, "extcall_scale_gpu")
    call.schedule = dace.ScheduleType.GPU_Device

    with dace.config.set_temporary("compiler", "cuda", "backend", value="cuda"):
        code = extern_call_tasklet(call, sdfg).code.as_string

    lines = code.splitlines()
    assert lines[0] == "DACE_GPU_CHECK(cudaStreamSynchronize(__dace_current_stream));"
    assert lines[1].startswith(f"{call.symbol}(")
    assert lines[2] == "DACE_GPU_CHECK(cudaDeviceSynchronize());"


def test_data_read_and_written_is_one_pointer_parameter(tmp_path):
    sdfg, (call,) = outlined(increment, "extcall_increment")
    call.lib_path = static_library(
        tmp_path, f"void {call.symbol}(double* a, int64_t N) {{ for (int64_t i = 0; i < N; ++i) a[i] += 5.0; }}"
    )
    call.implementation = "ExternCall"
    a = np.random.default_rng(4).random(SIZE)
    expected = a + 5.0

    sdfg(a=a, N=SIZE)

    assert {"_in_a", "_out_a"} == {*call.in_connectors, *call.out_connectors}
    assert call.signature == "double* __restrict__ a, int64_t N"
    assert np.array_equal(a, expected)


def test_a_reloaded_node_keeps_its_call_but_not_its_reference_nest():
    sdfg, (call,) = outlined(scale, "extcall_reload")
    call.lib_path, call.link_flags, call.numpy_source = "/opt/libkernel.a", ["-lomp"], "b[:] = a * 2.0"

    reloaded = dace.SDFG.from_json(sdfg.to_json())

    (twin,) = external_call.external_calls(reloaded)
    assert (twin.symbol, twin.signature, twin.lib_path) == (call.symbol, call.signature, "/opt/libkernel.a")
    assert (list(twin.link_flags), twin.numpy_source) == (["-lomp"], "b[:] = a * 2.0")
    assert twin.standalone_sdfg is None
    with pytest.raises(ValueError, match="only use ExternCall"):
        reloaded.expand_library_nodes()


def kernel_in_loop(name: str) -> tuple[dace.SDFG, LoopRegion, external_call.ExternalCall]:
    sdfg = accumulate_steps.to_sdfg(simplify=True)
    sdfg.name = name
    loop = next(r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion))
    state = next(b for b in loop.nodes() if isinstance(b, dace.SDFGState))
    entry = next(n for n in state.nodes() if isinstance(n, nodes.MapEntry))
    nsdfg = helpers.nest_state_subgraph(sdfg, state, state.scope_subgraph(entry))
    return sdfg, loop, replace_with_external_call(state, nsdfg, "accumulate_kernel")


# Reproducer (never remove): an ExternalCall reported no side effects even with a callback in its reference nest, so a
# loop around it did not stay in order (camera-ready item 4, cpf-workspace notes/TODO.md sec. 3)
def test_an_external_call_reports_the_side_effects_of_what_it_calls():
    sdfg, loop, call = kernel_in_loop("extcall_side_effects")
    assert not call.has_side_effects(sdfg), "the reference nest is a pure map"
    assert loop_analysis.ordered_side_effects(loop) == []

    # A callback inside the reference nest
    body = call.standalone_sdfg
    state = next(iter(body.states()))
    state.add_tasklet("log", {}, {}, "pass", side_effects=True)
    assert call.has_side_effects(sdfg) and call.label in loop_analysis.ordered_side_effects(loop)


def test_an_external_call_has_side_effects_only_when_declared():
    """A linked kernel computes what its nest computes: no side effects by default, linked or reloaded without a nest,
    unless the call declares them."""
    sdfg, linked_loop, linked = kernel_in_loop("extcall_linked")
    linked.implementation = "ExternCall"
    assert loop_analysis.ordered_side_effects(linked_loop) == []
    reloaded = external_call.ExternalCall("reloaded")
    assert not reloaded.has_side_effects(sdfg)

    linked.side_effects = True
    assert linked.label in loop_analysis.ordered_side_effects(linked_loop)
    reloaded.side_effects = True
    assert reloaded.has_side_effects(sdfg)


# Reproducer: Tactics blocker 5, every data argument counted as a free symbol, so the expansion warned
# "maps to unused symbol(s)", an InvalidSDFGNodeError under warnings as errors
def test_data_arguments_are_no_free_symbols_of_the_call():
    sdfg, loop, call = kernel_in_loop("extcall_data_not_symbols")
    assert {"a", "b"} <= set(call.abi_order) and not {"a", "b"} & call.free_symbols
    assert loop.loop_variable in call.free_symbols
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sdfg.expand_library_nodes()
        sdfg.validate()


# Reproducer: Tactics placement fuzz (seeds 6 and 11) gave abi_order the connector names, and the expansion raised
# FileExistsError 'Cannot create symbol "_in_a"' instead of naming the mistake
def test_an_abi_order_spelled_as_connectors_is_refused_by_name():
    sdfg, loop, call = kernel_in_loop("extcall_connector_spelled_abi")
    call.abi_order = [external_call.in_conn(arg) if arg in {"a", "b"} else arg for arg in call.abi_order]
    with pytest.raises(ValueError, match="abi_order names connectors"):
        sdfg.expand_library_nodes()


def test_a_kernel_follows_the_rename_of_its_symbol_argument():
    sdfg, loop, call = kernel_in_loop("extcall_untiled_iterator")
    old = loop.loop_variable
    assert old in call.abi_order and old in call.standalone_sdfg.free_symbols

    LoopTiling.apply_to(sdfg, options={"tile_size": 2}, loop=loop)
    tiles = next(r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion))
    assert UntileLoops().untile_loop(tiles, sdfg)
    sdfg.reset_cfg_list()

    new = next(r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)).loop_variable
    assert new != old
    assert new in call.abi_order and old not in call.abi_order
    assert new in call.standalone_sdfg.symbols and old not in call.standalone_sdfg.symbols
    assert new in call.standalone_sdfg.free_symbols and old not in call.standalone_sdfg.free_symbols
    a = np.random.default_rng(7).random(SIZE)
    expected, b = np.zeros(SIZE), np.zeros(SIZE)
    accumulate_steps(a=a, b=expected, T=4)
    sdfg(a=a, b=b, T=4, N=SIZE)
    assert np.array_equal(b, expected) and np.any(b)


@dace.program
def scaled_by_tile_origin(a: dace.float64[N], b: dace.float64[N]):
    for i in range(0, N, 4):
        for ii in range(i, i + 4):
            for j in dace.map[0:N]:
                b[j] = a[j] * i + ii


def test_a_loop_pair_a_kernel_reads_the_tile_origin_of_stays_tiled():
    sdfg = scaled_by_tile_origin.to_sdfg(simplify=True)
    sdfg.name = "extcall_reads_tile_origin"
    outer = next(r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion))
    inner = next(r for r in outer.nodes() if isinstance(r, LoopRegion))
    state = next(b for b in inner.nodes() if isinstance(b, dace.SDFGState))
    entry = next(n for n in state.nodes() if isinstance(n, nodes.MapEntry))
    nsdfg = helpers.nest_state_subgraph(sdfg, state, state.scope_subgraph(entry))
    call = replace_with_external_call(state, nsdfg, "scale_kernel")
    assert outer.loop_variable in call.abi_order

    assert not UntileLoops().untile_loop(outer, sdfg)

    assert inner.parent_graph is outer and outer.loop_variable in call.abi_order


def test_a_fresh_name_avoids_the_names_inside_a_kernel():
    sdfg, loop, call = kernel_in_loop("extcall_fresh_name")
    assert loop.loop_variable in call.abi_order
    call.standalone_sdfg.add_symbol("_untile_k_0", dace.int64)

    assert lowest_free_suffix(sdfg, ("_untile_k_",)) == 1


def test_a_kernel_inside_a_loop_takes_the_loop_iterator_by_value(tmp_path):
    sdfg = accumulate_steps.to_sdfg(simplify=True)
    sdfg.name = "extcall_in_loop"
    loop = next(r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion))
    # canonical loops name their iterator only on the loop, never in sdfg.symbols
    assert loop.loop_variable not in sdfg.symbols
    state = next(b for b in loop.nodes() if isinstance(b, dace.SDFGState))
    entry = next(n for n in state.nodes() if isinstance(n, nodes.MapEntry))
    nsdfg = helpers.nest_state_subgraph(sdfg, state, state.scope_subgraph(entry))
    call = replace_with_external_call(state, nsdfg, "accumulate_kernel")
    call.lib_path = shared_library(
        tmp_path,
        f"void {call.symbol}(const double* a, double* b, int64_t N, int64_t t) {{"
        " for (int64_t i = 0; i < N; ++i) b[i] += 2.0 * a[i] * t; }",
    )
    call.implementation = "ExternCall"
    a = np.random.default_rng(6).random(SIZE)
    b = np.zeros(SIZE)

    sdfg(a=a, b=b, T=4, N=SIZE)

    assert loop.loop_variable not in sdfg.symbols
    assert (
        call.signature
        == f"const double* __restrict__ a, double* __restrict__ b, int64_t N, int64_t {loop.loop_variable}"
    )
    assert np.allclose(b, a * 2.0 * 6)


@pytest.mark.parametrize("language", ["c", "c++"])
def test_cpf_declares_the_external_kernel_and_hands_its_archive_to_the_caller(tmp_path, language):
    sdfg, (call,) = outlined(scale, f"extcall_cpf_{'c' if language == 'c' else 'cpp'}")
    # triples, while the nest doubles: the result shows which body ran
    call.lib_path = static_library(
        tmp_path,
        f"void {call.symbol}(const double* restrict a, double* restrict b, int64_t N) {{"
        " for (int64_t i = 0; i < N; ++i) b[i] = 3.0 * a[i]; }",
    )
    call.implementation = "ExternCall"

    result = cpf.render(sdfg, language=language, signature=cpf.EntrySignature(["N", "b", "a"]))

    linkage, restrict = ("", "restrict") if language == "c" else ('extern "C" ', "__restrict__")
    assert f"{linkage}void {call.symbol}(const double* {restrict} a, double* {restrict} b, int64_t N);" in result.code
    assert result.link == (call.lib_path,)
    source = tmp_path / ("unit.c" if language == "c" else "unit.cpp")
    source.write_text(result.code)
    library = tmp_path / "libunit.so"
    compiler = shutil.which("gcc" if language == "c" else "g++")
    subprocess.run([compiler, "-O2", "-fPIC", "-shared", str(source), "-o", str(library), *result.link], check=True)
    a = np.random.default_rng(7).random(SIZE)
    b = np.zeros(SIZE)
    entry = getattr(ctypes.CDLL(str(library)), sdfg.name)
    entry(ctypes.c_int64(SIZE), b.ctypes.data_as(ctypes.c_void_p), a.ctypes.data_as(ctypes.c_void_p))

    assert result.arguments == ("N", "b", "a")
    assert np.array_equal(b, a * 3.0)


# Reproducer (never remove): an ExternalCall with side effects rendered with no trace of them in the summary an
# agent or user reads (camera-ready item 4, cpf-workspace notes/TODO.md sec. 3)
def test_cpf_summary_lists_external_calls_with_side_effects():
    sdfg, (call,) = outlined(scale, "extcall_summary_declared")
    call.lib_path, call.implementation, call.side_effects = "/opt/libkernel.a", "ExternCall", True
    code = cpf.render(sdfg, language="c", check_compiles=False).code
    header = "// External calls with side effects (declared, or in the nest they call; their order is kept): "
    assert f"{header}{call.name}" in code

    plain, (plain_call,) = outlined(scale, "extcall_summary_plain")
    plain_call.lib_path, plain_call.implementation = "/opt/libkernel.a", "ExternCall"
    assert "External calls with side effects" not in cpf.render(plain, language="c", check_compiles=False).code

    nested, (nested_call,) = outlined(scale, "extcall_summary_nest")
    body_state = next(iter(nested_call.standalone_sdfg.states()))
    body_state.add_tasklet("log", {}, {}, "pass", side_effects=True)
    nested_code = cpf.render(nested, language="c", check_compiles=False).code
    assert f"their order is kept): {nested_call.name}" in nested_code


def test_the_thread_count_stays_out_of_the_abi_and_the_region_defines_it():
    sdfg = dace.SDFG("extcall_num_threads")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_symbol(symbolic.NUM_THREADS_SYMBOL, dace.int64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "per_thread",
        {"i": "0:N"},
        {"x": dace.Memlet("a[i]")},
        f"y = x * {symbolic.NUM_THREADS_SYMBOL}",
        {"y": dace.Memlet("b[i]")},
        external_edges=True,
    )
    a = np.random.default_rng(8).random(SIZE)
    b = np.zeros(SIZE)

    (call,) = passes.outline_to_external_calls(sdfg)
    sdfg(a=a, b=b, N=SIZE)

    assert list(call.abi_order) == ["a", "b", "N"]
    assert symbolic.NUM_THREADS_SYMBOL not in call.signature
    assert "omp_get_max_threads()" in generated_code(call.standalone_sdfg)
    # the GCC build runs on libgomp, so the count it read is the one this process's runtime reports
    threads = ctypes.CDLL(ctypes.util.find_library("gomp")).omp_get_max_threads()
    assert np.array_equal(b, a * threads)


def test_a_library_node_becomes_a_call_whose_region_keeps_its_implementation():
    sdfg = total.to_sdfg(simplify=True)
    sdfg.name = "extcall_library_node"
    next(n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, Reduce)).implementation = "CPU"
    a = np.random.default_rng(9).random(SIZE)
    out = np.zeros(1)

    (call,) = passes.outline_to_external_calls(sdfg, library_nodes=True)
    sdfg(a=a, out=out, N=SIZE)

    (reduce,) = [n for n, parent in call.standalone_sdfg.all_nodes_recursive() if isinstance(n, Reduce)]
    assert reduce.implementation == "CPU"
    assert np.isclose(out[0], a.sum())


def test_a_scalar_argument_the_nest_reads_as_a_symbol_crosses_by_value():
    sdfg, (call,) = outlined(strided_sum, "extcall_scalar_symbol")
    a, out = np.arange(float(SIZE)), np.zeros(1)

    sdfg(a=a, out=out, inc=1, N=SIZE)

    assert "inc" in call.abi_order and "int64_t inc" in call.signature
    assert out[0] == a[1:].sum()


def test_a_symbol_only_the_kernel_reads_stays_an_argument_of_the_program():
    sdfg, (call,) = outlined(first_part, "extcall_kernel_only_symbol")
    a = np.arange(float(SIZE))

    sdfg(a=a, N=SIZE, M=SIZE // 2)

    assert "M" in call.abi_order and "M" in sdfg.arglist()
    assert np.array_equal(a, np.arange(float(SIZE)) + (np.arange(SIZE) < SIZE // 2))


S = dace.symbol("S", dtype=dace.int64)


def strided_total() -> dace.SDFG:
    """``out[0] = sum(a[0:N:S])`` as one Reduce, its input memlet the only place the stride ``S`` appears."""
    sdfg = dace.SDFG("extcall_library_stride")
    sdfg.add_symbol("S", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    state = sdfg.add_state()
    reduce = Reduce("total", "lambda x, y: x + y", identity=0.0)
    state.add_node(reduce)
    state.add_edge(state.add_read("a"), None, reduce, "_in", dace.Memlet("a[0:N:S]"))
    state.add_edge(reduce, "_out", state.add_write("out"), None, dace.Memlet("out[0]"))
    return sdfg


def test_the_stride_a_library_node_reads_is_an_argument_of_its_call():
    """The memlet into a library node names its stride; the expansion reads it, so the call passes it."""
    sdfg = strided_total()
    assert "S" not in sdfg.used_symbols(all_symbols=False), "the case: only the library node's memlet names S"

    (call,) = passes.outline_to_external_calls(sdfg, library_nodes=True)

    assert "S" in call.abi_order


N2 = dace.symbol("N2", dtype=dace.int64)


@dace.program
def two_extents(a: dace.float64[N], b: dace.float64[N2]):
    for i in range(1, N):
        a[i] = a[i - 1] + 1.0
    b[:] = 2.0


def test_a_call_names_only_the_symbols_its_nest_uses():
    sdfg, calls = outlined(two_extents, "extcall_used_symbols")

    abi = [set(call.abi_order) for call in calls]

    assert any("N" in names and "N2" not in names for names in abi)


@dace.program
def fixed_prefix(a: dace.float64[N]):
    for i in range(3):
        a[i] = 1.0


@dace.program
def increment_first(a: dace.float64[1]):
    for step in range(3):
        a[0] += 5.0


# Reproducer (never remove): a one-element container read and written reached the kernel as an uninitialized local
# (ExternalCall call_site, B12 review)
def test_one_element_read_and_written_reaches_the_call_as_the_container(tmp_path):
    sdfg, (call,) = outlined(increment_first, "extcall_increment_first")
    call.lib_path = static_library(
        tmp_path, f"void {call.symbol}(double* a) {{ for (int i = 0; i < 3; ++i) *a += 5.0; }}"
    )
    call.implementation = "ExternCall"
    a = np.full(1, 2.0)

    sdfg(a=a)

    assert a[0] == 17.0


# Reproducer: ExternalCall: a call's ABI keeps the symbols its argument shapes name, which CPF's entry t... (126e3e0521)
def test_a_call_keeps_a_symbol_only_its_array_shapes_use():
    sdfg, (call,) = outlined(fixed_prefix, "extcall_shape_symbol")

    assert "N" in call.abi_order


@dace.program
def parallel_total(a: dace.float64[N], out: dace.float64[1]):
    for i in dace.map[0:N]:
        out[0] += a[i]


def test_a_kernel_cut_from_a_program_with_array_reductions_reduces_its_accumulator_argument():
    sdfg = parallel_total.to_sdfg(simplify=True)
    (call,) = passes.outline_to_external_calls(sdfg)

    code = cpf.render(call.standalone_sdfg, check_compiles=False).code

    # the one-element accumulator reduces in a local scalar stored back to the argument
    (local,) = set(re.findall(r"reduction\(\+:(__red_0_\w*_out_out)\)", code))
    assert f"_out_out[0] = {local};" in code
    assert "omp atomic" not in code


def test_a_container_named_like_a_connector_prefix_keeps_its_name():
    assert external_call.data_name(external_call.in_conn(external_call.out_conn("gemv"))) == external_call.out_conn(
        "gemv"
    )
    assert external_call.data_name(external_call.out_conn(external_call.in_conn("x"))) == external_call.in_conn("x")
    assert external_call.data_name(external_call.in_conn("x")) == "x"
