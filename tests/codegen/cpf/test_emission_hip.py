# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""CPF's DEVICE dialect: an SDFG with kernels in it, rendered as a host ``.cpp`` and a device ``.hip``.

The host dialects render a program the compiler that builds them can already express. The device
one renders two units that must link and reach two machines, and that is where its failures live --
so every test here is about one of the four:

* the two units' contract: the host unit holds the entry and only launches, the device unit holds
  the kernels and defines every launcher the host unit calls, and each unit carries what it needs,
* a write-conflict resolution reached on the DEVICE, where an ``omp atomic`` compiles and does
  nothing and the GPU thread-block tree reduction is spelled with runtime templates,
* a library node whose operands are device-resident, which must not be re-pointed at a HOST
  implementation just because that one renders,
* the runtime the DEVICE implementation then calls, which CPF has to spell for itself.

Rendering, not running: these assert on the emitted text. What a GPU actually computes is the
subject of the library nodes' own suites, and CPF changes neither the algorithm nor the schedule.
"""

import re
import subprocess

import numpy as np
import pytest

import dace
from dace import cpf_lowering
from dace.codegen import cpf
from dace.codegen.codeobject import CodeObject
from dace.codegen.cpf import Rendering
from dace.libraries.blas.nodes.gemm import Gemm
from dace.libraries.standard.nodes import FindFirst, Reduce, Scan
from dace.libraries.standard.nodes.copy.node import CopyLibraryNode
from dace.libraries.standard.nodes.scan import ScanOp
from dace.libraries.standard.nodes.state_scan import StateScan
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu
from tests.codegen.cpf.conftest import (
    assert_standalone_units,
    canonical_gpu_sdfg,
    device_scan_sdfg,
    render,
    render_gpu,
    require_gpu_backend,
)

N = dace.symbol("N")


def both(rendering: Rendering) -> str:
    """The two units' text together, for a construct whose unit the test is not about."""
    return rendering.code + "\n" + rendering.device_code


def test_the_host_unit_launches_and_the_device_unit_holds_the_kernels():
    """The split the GPU build contract states: ``<kernel>.cpp`` holds the ``extern "C"`` entry and
    only launches, ``<kernel>.hip`` holds the ``__global__`` kernels and the launchers the host unit
    calls. The device unit repeats the state struct the launchers take a pointer to, identically."""

    @dace.program
    def blend(x: dace.float64[N], y: dace.float64[N]):
        y[:] = x * 2.0 + 1.0

    rendering = render_gpu(blend, "cpf_hip_units")
    assert_standalone_units(rendering, "cpf_hip_units")
    state = cpf.state_struct(rendering.code, "cpf_hip_units")
    assert state and state in rendering.device_code, "the device unit must define the state its launchers take"


def test_the_hip_unit_calls_hip_runtime_functions_whichever_gpu_the_rendering_host_has():
    """The generator prefixes runtime calls with the configured GPU backend, which defaults to the
    machine's. Rendered on an NVIDIA host, the HIP unit called ``cudaStreamSynchronize`` and
    ``cudaLaunchKernel``, which nothing in it declares; the dialect has to pick the backend."""

    @dace.program
    def fused(a: dace.float64[N], out: dace.float64[N]):
        for i in dace.map[0:N]:
            out[i] = (a[i] * a[i] + 1.0) * (a[i] * a[i] - 1.0)

    rendering = render_gpu(fused, "cpf_hip_backend")
    assert_standalone_units(rendering, "cpf_hip_backend")

    for unit in (rendering.code, rendering.device_code):
        assert "#include <hip/hip_runtime.h>" in unit, "the header that declares the HIP runtime must be included"
        assert re.findall(r"\bcuda[A-Z]\w*", unit) == [], "a CUDA runtime name is undeclared in a HIP unit"
    assert re.search(r"\bhipStreamSynchronize\(gpu_streams\[", rendering.code), "the stream synchronize is the HIP call"
    assert re.search(r"\bhipLaunchKernel\(", rendering.device_code), "the kernel launch must be the HIP call"


def test_device_reduction_folds_without_a_runtime_functor():
    """A reduction under a GPU map is a ``gpucub::BlockReduce`` over per-thread register partials
    plus one atomic per block, and the runtime spells all three of its pieces ``dace::_wcr_fixed``.

    CPF spells them itself: the per-thread accumulation is a plain read-modify-write, because the
    partial is that thread's own register slot and cannot conflict; the fold's binary operator is a
    lambda; and the one atomic per block is CPF's own ``cpf_gpu_atomic``."""

    @dace.program
    def total(a: dace.float64[N], out: dace.float64[1]):
        out[0] = np.sum(a)

    rendering = render_gpu(total, "cpf_hip_reduce")
    assert_standalone_units(rendering, "cpf_hip_reduce")
    code = rendering.device_code

    assert "gpucub::BlockReduce" in code, "the block fold must survive -- CPF renders the tree reduction, not a loop"
    assert "_wcr_fixed" not in code, "the reduction functor must not be the runtime template"
    partial = re.search(r"^\s*(__bpart_\w+)\[0\] = \1\[0\] \+ (?:\(.*\)|[\w\[\]]+);$", code, re.MULTILINE)
    assert partial is not None, f"the per-thread partial must accumulate with a plain +\n{code}"
    assert re.search(r"cpf_gpu_atomic\(.*\[\] \(const double &__cpf_acc, const double &__cpf_val\)", code), (
        "the block result must commit through one device atomic taking the operator as a functor"
    )


def test_each_gpu_scope_says_what_it_is_ahead_of_it():
    """A kernel and its thread block read as two plain brace blocks over ``blockIdx`` and ``threadIdx``;
    the comment ahead of each states the loop's class and which level of the launch it is."""
    from dace import cpf_lowering
    from dace.codegen.targets.experimental_cuda_helpers import scope_strategies

    @dace.program
    def scale(a: dace.float64[N]):
        for i in range(N):
            a[i] = 2.0 * a[i]

    code = render_gpu(scale, "cpf_hip_scope_hints").device_code
    lines = [line.strip() for line in code.splitlines()]
    kernel = next(index for index, line in enumerate(lines) if line.startswith("__global__"))
    above = kernel
    while above > 0 and lines[above - 1].startswith("//"):
        above -= 1
    kernel_comment = lines[above:kernel]
    assert kernel_comment and kernel_comment[0].startswith("// " + cpf_lowering.LoopClass.PARALLEL.prefix), code
    assert cpf_lowering.KERNEL_MAPPING in kernel_comment[0], code
    assert any(line.startswith("//") and scope_strategies.THREAD_BLOCK_MAPPING in line for line in lines[kernel:]), code


def test_a_block_tiled_reduction_folds_without_a_runtime_functor():
    """A kernel whose rows reduce is block-tiled: its lanes fold through ``gpucub::BlockReduce`` with a lambda, so the
    unit needs no ``dace::_wcr_fixed``. The rows sum magnitudes: a product (a matrix-vector product) would lift to a contraction."""
    M = dace.symbol("M")

    @dace.program
    def row_norms(A: dace.float64[M, N], y: dace.float64[M]):
        for i in range(M):
            s = 0.0
            for j in range(N):
                s += abs(A[i, j])
            y[i] = s

    rendering = render_gpu(row_norms, "cpf_hip_block_tiled_reduce")
    assert_standalone_units(rendering, "cpf_hip_block_tiled_reduce")
    assert "gpucub::BlockReduce" in rendering.device_code, rendering.device_code


def test_conflicting_device_wcr_is_an_atomic_and_never_an_omp_pragma():
    """A scatter whose index array may repeat is the WCR that stays conflicting. On the host CPF
    writes ``#pragma omp atomic update`` for it; inside a ``__global__`` function that pragma is
    ignored by the device compiler, so the rendering would compile, run, and race. The device
    spelling has to be an actual device atomic."""

    @dace.program
    def scatter(idx: dace.int32[N], src: dace.float64[N], bins: dace.float64[N]):
        for i in dace.map[0:N]:
            bins[idx[i]] += src[i]

    rendering = render_gpu(scatter, "cpf_hip_scatter")
    assert_standalone_units(rendering, "cpf_hip_scatter")
    code = both(rendering)

    assert "omp atomic" not in code and "omp critical" not in code, (
        "an OpenMP atomic in device code is ignored by the device compiler, so the accumulation would race"
    )
    assert re.search(
        r"cpf_gpu_atomic\(.*\[\] \(const double &__cpf_acc, const double &__cpf_val\) "
        r"\{ return __cpf_acc \+ \(__cpf_val\); \}\)",
        code,
    ), "the conflicting accumulation must take a device atomic carrying the resolution as a functor"


def device_find_first_sdfg(name: str) -> dace.SDFG:
    """A ``FindFirst`` over DEVICE memory at host level -- the shape a lifted early-exit loop has
    on a GPU graph. Built by hand because what is under test is the IMPLEMENTATION CHOICE, and a
    frontend program would reach it through the whole lift."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("a", [N], dace.float64, storage=dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("out", [1], dace.int64)
    state = sdfg.add_state()
    node = FindFirst("ff", predicate="_a[__i] > 0.5", begin=0, end=N)
    node.implementation = "CPU"
    node.schedule = dace.dtypes.ScheduleType.GPU_Device
    node.add_in_connector("_a", dace.pointer(dace.float64))
    state.add_node(node)
    state.add_edge(state.add_read("a"), None, node, "_a", dace.Memlet.from_array("a", sdfg.arrays["a"]))
    state.add_edge(node, "_out_idx", state.add_write("out"), None, dace.Memlet("out[0]"))
    return sdfg


def test_a_library_node_over_device_memory_takes_its_device_implementation():
    """``FindFirst``'s host expansions refuse to lower over device memory -- correctly, a host
    search would dereference a device pointer -- so CPF must not re-point the node at one just
    because ``pure`` renders. The device implementation is renderable too: CPF spells the search
    (``find_first_index_device``) the same way it spells the host one."""
    sdfg = device_find_first_sdfg("cpf_hip_findfirst")
    rendering = cpf.render(sdfg, language="hip")
    code = both(rendering)
    assert "find_first_index_device" in code, "the device search must be rendered, not the host one"
    assert "__global__ void find_first_kernel" in code, "the search kernel is part of the rendering"


def test_the_host_implementation_still_wins_over_host_memory():
    """The other side of the same rule, so it is a CHOICE and not a device-dialect override: the
    same node over HOST memory keeps the host implementation, which is the parallel search."""
    sdfg = device_find_first_sdfg("cpf_hip_findfirst_host")
    sdfg.arrays["a"].storage = dace.dtypes.StorageType.CPU_Heap
    node, state = next((n, s) for n, s in sdfg.all_nodes_recursive() if isinstance(n, FindFirst))
    with cpf_lowering.dialect_scope(cpf_lowering.Dialect.STANDALONE_HIP):
        assert cpf.renderable_implementations(node, state)[0] != "CUDA"


def host_level_gemm_sdfg(name: str) -> dace.SDFG:
    """A ``Gemm`` at HOST level over device memory, in the shape ``finalize_for_target`` leaves it.

    That shape is the whole point: the node was pointed at a device LIBRARY CALL, which needs no
    schedule of its own, so ``Sequential`` is what a GPU-finalized graph carries here.
    """
    sdfg = dace.SDFG(name)
    storage = dace.dtypes.StorageType.GPU_Global
    sdfg.add_array("a", [N, N], dace.float64, storage=storage)
    sdfg.add_array("b", [N, N], dace.float64, storage=storage)
    sdfg.add_array("c", [N, N], dace.float64, storage=storage)
    state = sdfg.add_state()
    node = Gemm("gemm", alpha=1.0, beta=0.0)
    node.schedule = dace.dtypes.ScheduleType.Sequential
    state.add_node(node)
    state.add_edge(state.add_read("a"), None, node, "_a", dace.Memlet.from_array("a", sdfg.arrays["a"]))
    state.add_edge(state.add_read("b"), None, node, "_b", dace.Memlet.from_array("b", sdfg.arrays["b"]))
    state.add_edge(node, "_c", state.add_write("c"), None, dace.Memlet.from_array("c", sdfg.arrays["c"]))
    return sdfg


def test_a_host_level_node_over_device_memory_is_one_hipblas_call():
    """A ``Gemm`` at host level over ``GPU_Global`` operands is one ``hipblasDgemm`` on the unit's stream: CPF
    lowers BLAS nodes to the ROCm library, carrying DaCe's handle wrapper inline, and names it on the link line.
    No host map indexes the device operands (the failure the ``pure`` lowering had to correct the schedule for:
    lulesh, cholesky, minife, quatrex_rgf, channel_flow, ls3df_scf, warpx_esirkepov_deposition)."""
    sdfg = host_level_gemm_sdfg("cpf_hip_host_gemm")
    rendering = cpf.render(sdfg, language="hip")
    assert_standalone_units(rendering, "cpf_hip_host_gemm")
    assert "hipblasDgemm(" in rendering.code, rendering.code
    assert rendering.libraries == ("hipblas",) and rendering.link == ("-lhipblas",), rendering.libraries


def test_a_host_level_reduce_over_device_memory_expands_into_a_kernel():
    """``Reduce`` renders through the device table's ``pure`` rather than the host lowering, and that
    expansion is maps too: its init map and its reduction map inherit ``node.schedule``. Choosing it
    from the device table must not skip the schedule correction, or the init map stays a HOST map
    over the device output (pagerank, hmm_forward, viterbi: ``Data container "_out" is stored as
    StorageType.GPU_Global but accessed on host``)."""
    sdfg = dace.SDFG("cpf_hip_host_reduce")
    storage = dace.dtypes.StorageType.GPU_Global
    sdfg.add_array("a", [N], dace.float64, storage=storage)
    sdfg.add_array("s", [1], dace.float64, storage=storage)
    state = sdfg.add_state()
    node = Reduce("sum", wcr="lambda a, b: a + b", identity=0)
    node.implementation = "GPUAuto"
    node.schedule = dace.dtypes.ScheduleType.Sequential
    state.add_node(node)
    state.add_edge(state.add_read("a"), None, node, "_in", dace.Memlet.from_array("a", sdfg.arrays["a"]))
    state.add_edge(node, "_out", state.add_write("s"), None, dace.Memlet.from_array("s", sdfg.arrays["s"]))
    rendering = cpf.render(sdfg, language="hip")
    assert_standalone_units(rendering, "cpf_hip_host_reduce")


def test_the_schedule_correction_is_confined_to_host_level_device_memory():
    """The correction is a CHOICE, not a device-dialect override. A node over HOST memory keeps its
    schedule (its maps are host code, correctly), and so does one already inside a kernel, which has
    no launch to issue."""
    host = host_level_gemm_sdfg("cpf_hip_host_gemm_hostmem")
    for array in ("a", "b", "c"):
        host.arrays[array].storage = dace.dtypes.StorageType.CPU_Heap
    node, state = next((n, s) for n, s in host.all_nodes_recursive() if isinstance(n, Gemm))
    with cpf_lowering.dialect_scope(cpf_lowering.Dialect.STANDALONE_HIP):
        cpf.schedule_host_level_device_node(node, state)
    assert node.schedule == dace.dtypes.ScheduleType.Sequential, "host memory must not be rescheduled"

    device = host_level_gemm_sdfg("cpf_hip_host_gemm_device")
    node, state = next((n, s) for n, s in device.all_nodes_recursive() if isinstance(n, Gemm))
    with cpf_lowering.dialect_scope(cpf_lowering.Dialect.STANDALONE_C):
        cpf.schedule_host_level_device_node(node, state)
    assert node.schedule == dace.dtypes.ScheduleType.Sequential, "a host dialect must not be rescheduled"
    with cpf_lowering.dialect_scope(cpf_lowering.Dialect.STANDALONE_HIP):
        cpf.schedule_host_level_device_node(node, state)
    assert node.schedule == dace.dtypes.ScheduleType.GPU_Device


def test_a_device_library_node_inside_a_kernel_keeps_the_device_code_implementation():
    """A node ALREADY inside a kernel has no launch to issue, so the device library call -- which
    is host code -- is not available to it. Both halves of
    :func:`~dace.codegen.cpf.on_device_at_host_level` have to hold, not just the storage one."""
    sdfg = dace.SDFG("cpf_hip_inner_scan")
    sdfg.add_array("a", [N], dace.float64, storage=dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("b", [N], dace.float64, storage=dace.dtypes.StorageType.GPU_Global)
    state = sdfg.add_state()
    node = Scan("scan")
    entry, exit_node = state.add_map("outer", {"i": "0:N"}, schedule=dace.dtypes.ScheduleType.GPU_Device)
    read, write = state.add_read("a"), state.add_write("b")
    state.add_memlet_path(read, entry, node, dst_conn="_scan_in", memlet=dace.Memlet.from_array("a", sdfg.arrays["a"]))
    state.add_memlet_path(
        node, exit_node, write, src_conn="_scan_out", memlet=dace.Memlet.from_array("b", sdfg.arrays["b"])
    )
    with cpf_lowering.dialect_scope(cpf_lowering.Dialect.STANDALONE_HIP):
        assert not cpf.on_device_at_host_level(node, state)
        assert cpf.renderable_implementations(node, state)[0] != "CUDA"


def test_a_scan_inside_a_kernel_renders_as_device_code():
    """Inside a kernel the host lowerings :data:`~dace.codegen.cpf.RENDERABLE_BY_NODE` prefers are not
    available: ``Scan``'s ``CPU`` lowering calls ``scan_incl_product``, an OpenMP host helper, and the
    device unit failed to compile ("call to __host__ function from __global__ function",
    cp2k_grid_integrate's per-thread ``cumprod``). A loop expansion is device code."""
    sdfg = dace.SDFG("cpf_hip_scan_in_kernel")
    sdfg.add_array("a", [N, 16], dace.float64, storage=dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("b", [N, 16], dace.float64, storage=dace.dtypes.StorageType.GPU_Global)
    state = sdfg.add_state()
    node = Scan("scan", op=ScanOp.PRODUCT)
    entry, exit_node = state.add_map("rows", {"i": "0:N"}, schedule=dace.dtypes.ScheduleType.GPU_Device)
    state.add_memlet_path(state.add_read("a"), entry, node, dst_conn="_scan_in", memlet=dace.Memlet("a[i, 0:16]"))
    state.add_memlet_path(node, exit_node, state.add_write("b"), src_conn="_scan_out", memlet=dace.Memlet("b[i, 0:16]"))
    with cpf_lowering.dialect_scope(cpf_lowering.Dialect.STANDALONE_HIP):
        assert "CPU" not in cpf.renderable_implementations(node, state)
    rendering = cpf.render(sdfg, language="hip")
    assert "scan_incl_" not in rendering.device_code, "no host scan helper may reach the device unit"
    # The loops' accumulator is one thread's register, not host memory allocated outside the kernel.
    node.schedule = dace.dtypes.ScheduleType.Sequential
    with (
        cpf_lowering.dialect_scope(cpf_lowering.Dialect.STANDALONE_HIP),
        cpf.device_backend(cpf_lowering.Dialect.STANDALONE_HIP),
    ):
        cpf.force_renderable_expansions(sdfg, {})
    accumulators = [desc for sd in sdfg.all_sdfgs_recursive() for name, desc in sd.arrays.items() if name == "acc_0"]
    assert accumulators and all(desc.storage == dace.dtypes.StorageType.Register for desc in accumulators)


def test_a_copy_inside_a_kernel_converts_the_dtype():
    sdfg = dace.SDFG("cpf_hip_cast_in_kernel")
    sdfg.add_array("a", [N, 16], dace.float64, storage=dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("b", [N, 16], dace.int32, storage=dace.dtypes.StorageType.GPU_Global)
    state = sdfg.add_state()
    node = CopyLibraryNode("cast")
    entry, exit_node = state.add_map("rows", {"i": "0:N"}, schedule=dace.dtypes.ScheduleType.GPU_Device)
    source, target = CopyLibraryNode.INPUT_CONNECTOR_NAME, CopyLibraryNode.OUTPUT_CONNECTOR_NAME
    state.add_memlet_path(state.add_read("a"), entry, node, dst_conn=source, memlet=dace.Memlet("a[i, 0:16]"))
    state.add_memlet_path(node, exit_node, state.add_write("b"), src_conn=target, memlet=dace.Memlet("b[i, 0:16]"))
    assert "= int(cpy_in[j]);" in cpf.render(sdfg, language="hip").device_code


def test_a_device_scan_renders_the_device_scan_and_its_scratch():
    """The scan's device expansion issues ``gpucub::DeviceScan`` over a workspace it takes from the
    CUB scratch pool -- and the pool is normally an ENVIRONMENT, allocated by the init entry point
    and released by the exit one, neither of which a single self-contained call has. CPF defines
    the pool itself, over a buffer that allocates on first use and frees at static destruction, so
    the environment has nothing left to run and the rendering is admitted rather than refused."""
    rendering = cpf.render(device_scan_sdfg("cpf_hip_scan", ScanOp.SUM), language="hip")
    code = both(rendering)
    assert "::gpucub::DeviceScan::ExclusiveScan" in code, "the device scan must survive as the device scan"
    assert "get_scratch<ScanTag>" in code, "the workspace must come from CPF's own pool"
    for unit in (rendering.code, rendering.device_code):
        assert unit.count("static inline void *get_scratch(") <= 1, "the pool is defined once per unit"


def test_a_device_resident_scan_seed_is_read_where_it_lives():
    """The seed of an affine scan is an ARRAY of one element per residue class, and on a GPU graph
    it is device-resident like everything else. Re-pointing the node at a host expansion made host
    code dereference it, which validation rejects outright -- so the device expansion is the one to
    keep, and it reads the seed on the device where it lives."""
    sdfg = device_scan_sdfg("cpf_hip_affine", ScanOp.AFFINE, coefficients=True, seed=True)
    code = both(cpf.render(sdfg, language="hip"))
    assert "inclusive_affine" in code, "the affine recurrence must render as the device scan over its affine maps"
    assert "__global__ void cpf_affine_pack_kernel" in code, "the map-packing kernel is part of the unit"


def test_a_device_scan_seed_is_read_at_its_type_inside_the_kernel():
    """The scan's input iterator reads the device seed at the element type inside the kernel, the
    same on both backends: no host staging, no ``FutureValue``, and no ``InclusiveScanInit``, which
    hipCUB on ROCm 6.3 does not have."""
    code = both(cpf.render(device_scan_sdfg("cpf_hip_seeded_scan", ScanOp.SUM, seed=True), language="hip"))
    assert "const double* seed;" in code, code
    assert "static_cast<double>(*seed)" in code, code
    assert "InclusiveScanInit" not in code and "FutureValue" not in code, code


def test_a_device_product_scan_multiplies_through_a_typed_functor():
    code = both(cpf.render(device_scan_sdfg("cpf_hip_product_scan", ScanOp.PRODUCT), language="hip"))
    assert "DACE_CUB_MUL_OP" not in code and "#define" not in code, code
    assert "cpf_cub_multiplies()" in code, "the scan must pass the functor where the operator name was"
    assert "__host__ __device__ T operator()(const T& a, const T& b) const" in code, code


def build_units(rendering: Rendering, tmp_path, name: str) -> None:
    """Build the two units as the judge builds a GPU submission: each compiled with ``-c``, then one
    shared library."""
    require_gpu_backend("hip")
    objects = []
    for suffix, text in ((".cpp", rendering.code), (".hip", rendering.device_code)):
        source = tmp_path / f"{name}{suffix}"
        source.write_text(text)
        objects.append(str(source) + ".o")
        command = ["hipcc", "-std=c++20", "-fPIC", "-c", str(source), "-o", objects[-1]]
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
    result = subprocess.run(
        ["hipcc", "-shared", *objects, "-o", str(tmp_path / "unit.so")], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.gpu
def test_a_device_product_scan_unit_builds_with_hipcc(tmp_path):
    require_gpu_backend("hip")  # before rendering: the render sizes grids by the visible HIP device
    """The functor is what ``gpucub::DeviceScan`` instantiates, so the units have to build and link."""
    build_units(cpf.render(device_scan_sdfg("cpf_hip_product_build", ScanOp.PRODUCT), language="hip"), tmp_path, "unit")


NS, NA = dace.symbol("NS", dace.int64), dace.symbol("NA", dace.int64)


@dace.program
def dfa_counts(trans: dace.int64[NS, NA], symbols: dace.int64[N], counts: dace.int64[NS]):
    state = 0
    for i in range(N):
        state = trans[state, symbols[i]]
        counts[state] += 1


@dace.program
def crc16_register(data: dace.uint8[N], crc: dace.int64[1], polynomial: dace.int64):
    c = 0xFFFF
    for b in range(N):
        cur_byte = 0xFF & data[b]
        for bit in range(0, 8):
            if (c & 0x0001) ^ (cur_byte & 0x0001):
                c = (c >> 1) ^ polynomial
            else:
                c = c >> 1
            cur_byte = cur_byte >> 1
    crc[0] = (c ^ 0xFFFF) & 0xFFFF


@pytest.mark.parametrize(("program", "table"), ((dfa_counts, "symbols"), (crc16_register, "data")))
def test_a_device_state_scan_runs_its_steps_in_kernels(program, table):
    """A ``StateScan`` over device memory sits at host level, and its step reads the device table in
    its loop headers and interstate assignments. Its ``pure`` expansion pins every map ``Sequential``,
    so re-pointing the node at it made the step host code reading ``GPU_Global`` memory, which
    validation refused (HB dfa: ``__symbols``; crc16: ``data``). Its ``CUDA`` expansion is the same
    SDFG with the block maps on the device: no library call, nothing CPF cannot spell."""
    sdfg = canonical_gpu_sdfg(program, f"cpf_hip_state_scan_{table}")
    assert any(isinstance(node, StateScan) for node, _ in sdfg.all_nodes_recursive()), "the loop must lift"
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu", validate=True)
    rendering = cpf.render(sdfg, language="hip")
    assert "__global__" in rendering.device_code, "the scan's block maps must be kernels"


@dace.program
def bf16_axpy_and_sum(
    x: dace.bfloat16[N], y: dace.bfloat16[N], a: dace.bfloat16, out: dace.bfloat16[N], total: dace.bfloat16[1]
):
    for i in dace.map[0:N]:
        out[i] = x[i] * a + y[i] / (N * 2)
    total[0] = 0
    for i in dace.map[0:N]:
        total[0] += out[i]


@pytest.mark.parametrize(("language", "vendor_type"), [("hip", "__hip_bfloat16"), ("cuda", "__nv_bfloat16")])
def test_a_bfloat16_kernel_renders_with_the_toolkit_type(language, vendor_type):
    """HB grades its ML kernels in bf16. ``dace::bfloat16`` IS the toolkit's bfloat16 in a device build, two bytes
    in the bit layout of HB's ``uint16_t`` storage, so the device dialects spell it so -- the entry included -- and
    CPF refused the type outright before. An integer reaches it through ``cpf_narrow`` (``__hip_bfloat16(n)`` is
    ambiguous between its constructors), and the conflicting sum swaps the 32-bit word holding the 2-byte value."""
    rendering = render_gpu(bf16_axpy_and_sum, f"cpf_{language}_bf16", language=language)
    code = both(rendering)
    assert "dace::bfloat16" not in code
    assert re.search(rf"\b{vendor_type}\s*\*\s*__restrict__\s+x\b", rendering.code), "the entry takes the toolkit type"
    entry = re.search(r"void \w+\(([^)]*)\)\s*\{", rendering.code).group(1)
    assert re.search(r"(?:const )?float a\b", entry), "a 16-bit float scalar crosses the ABI as float"
    assert ("hip/hip_bf16.h" if language == "hip" else "cuda_bf16.h") in code
    assert "cpf_narrow<" in code, "an integer reaches bf16 through float"
    assert "sizeof(T) == 2" in rendering.device_code, "the 2-byte accumulation has its own CAS"


def test_a_vendor_library_is_not_offered_a_bfloat16_operand():
    """cuBLAS / hipBLAS / OpenBLAS calls come in single and double precision, so a bf16 GEMM takes the loops: the
    BLAS expansion raised ``Type bfloat16 not supported in BLAS operations`` (HB gemm_add_relu at bf16)."""
    sdfg = dace.SDFG("cpf_hip_bf16_gemm")
    for name in "ABC":
        sdfg.add_array(name, [N, N], dace.bfloat16, storage=dace.dtypes.StorageType.GPU_Global)
    state = sdfg.add_state()
    node = Gemm("gemm")
    state.add_node(node)
    state.add_edge(state.add_read("A"), None, node, "_a", dace.Memlet("A[0:N, 0:N]"))
    state.add_edge(state.add_read("B"), None, node, "_b", dace.Memlet("B[0:N, 0:N]"))
    state.add_edge(node, "_c", state.add_write("C"), None, dace.Memlet("C[0:N, 0:N]"))
    with cpf_lowering.dialect_scope(cpf_lowering.Dialect.STANDALONE_HIP):
        offered = cpf.renderable_implementations(node, state)
    assert not set(offered) & {"hipBLAS", "cuBLAS", "OpenBLAS"}, offered


@pytest.mark.gpu
def test_a_bfloat16_kernel_builds_with_hipcc(tmp_path):
    require_gpu_backend("hip")  # before rendering: the render sizes grids by the visible HIP device
    build_units(render_gpu(bf16_axpy_and_sum, "cpf_hip_bf16_build"), tmp_path, "unit")


@dace.program
def s255(a: dace.float64[N], b: dace.float64[N]):
    x = b[N - 1]
    y = b[N - 2]
    for i in range(N):
        a[i] = (b[i] + x + y) * 0.333
        y = x + 0.0
        x = b[i]


# Reproducer: CPF fixes from the llr40 and scicomp prerender (f91e1cfe51)
def test_a_read_only_operand_behind_an_ordering_edge_is_const_in_both_units():
    """tsvc s255: the frontend orders ``y = x`` before ``x = b[i]`` with an empty memlet into ``b``. That
    edge writes nothing, so ``b`` stays ``const`` in the launcher the host unit declares and the device
    unit defines -- one of them non-const and the host call no longer matched any declaration."""
    assert_standalone_units(render_gpu(s255, "cpf_hip_s255"), "cpf_hip_s255")


@dace.program
def gramschmidt(A: dace.float64[N, N], Q: dace.float64[N, N], R: dace.float64[N, N]):
    for k in range(N):
        nrm = np.dot(A[:, k], A[:, k])
        R[k, k] = np.sqrt(nrm)
        Q[:, k] = A[:, k] / R[k, k]
        R[k, k + 1 :] = Q[:, k] @ A[:, k + 1 :]
        A[:, k + 1 :] = A[:, k + 1 :] - Q[:, k][:, None] * R[k, k + 1 :][None, :]


def launching_nest(name: str) -> dace.SDFG:
    """A sequential host map around a nested SDFG whose two states each launch a kernel over device memory.
    The nest sits inside a host loop, so it renders as a function of its own that launches."""
    storage = dace.StorageType.GPU_Global
    inner = dace.SDFG(f"{name}_inner")
    for array in ("x", "y"):
        inner.add_array(array, [N], dace.float64, storage=storage)
    scale = inner.add_state("scale")
    scale.add_mapped_tasklet(
        "scale",
        {"i": "0:N"},
        {"a": dace.Memlet("x[i]")},
        "b = 2 * a",
        {"b": dace.Memlet("y[i]")},
        external_edges=True,
        schedule=dace.ScheduleType.GPU_Device,
    )
    shift = inner.add_state_after(scale, "shift")
    shift.add_mapped_tasklet(
        "shift",
        {"i": "0:N"},
        {"a": dace.Memlet("y[i]")},
        "b = a + 1",
        {"b": dace.Memlet("y[i]")},
        external_edges=True,
        schedule=dace.ScheduleType.GPU_Device,
    )
    sdfg = dace.SDFG(name)
    for array in ("x", "y"):
        sdfg.add_array(array, [N], dace.float64, storage=storage)
    sdfg.add_symbol("R", dace.int64)
    state = sdfg.add_state()
    node = state.add_nested_sdfg(inner, {"x"}, {"y"}, {"N": "N"})
    entry, exit_ = state.add_map("repeat", {"r": "0:R"}, schedule=dace.ScheduleType.Sequential)
    state.add_memlet_path(state.add_read("x"), entry, node, dst_conn="x", memlet=dace.Memlet("x[0:N]"))
    state.add_memlet_path(node, exit_, state.add_write("y"), src_conn="y", memlet=dace.Memlet("y[0:N]"))
    return sdfg


# Reproducer: CPF fixes from the llr40 and scicomp prerender (f91e1cfe51)
def test_a_nested_function_passes_the_state_to_its_launchers():
    """A nested SDFG that launches kernels renders as a function of its own, and its launches take
    ``__state``, so the function takes it too (gramschmidt's Dot once rendered this way:
    ``use of undeclared identifier '__state'``)."""
    rendering = render(launching_nest("cpf_hip_nested_state"), language="hip")
    assert_standalone_units(rendering, "cpf_hip_nested_state")
    assert re.search(
        r"^static inline void \w+\(cpf_hip_nested_state_state_t \*__state", rendering.code, re.MULTILINE
    ), rendering.code


@dace.program
def cholesky_plus_upper(A: dace.float64[N, N]):
    A[:] = np.linalg.cholesky(A) + np.triu(A, k=1)


def test_a_sequential_factorization_over_device_memory_touches_it_only_in_kernels():
    """cholesky2: the renderable Cholesky is a loop nest; at host level over device memory every statement
    of it has to be a kernel, or its scratch factor is device memory the host loop reads."""
    assert_standalone_units(render_gpu(cholesky_plus_upper, "cpf_hip_cholesky"), "cpf_hip_cholesky")


@dace.program
def fft_round_trip(x: dace.complex128[N], y: dace.complex128[N], z: dace.complex128[N]):
    y[:] = np.fft.fft(x)
    z[:] = np.fft.ifft(y)


NR, NQ, NP = (dace.symbol(name) for name in ("NR", "NQ", "NP"))


@dace.program
def doitgen(A: dace.float64[NR, NQ, NP], C4: dace.float64[NP, NP]):
    out = np.zeros((NR, NQ, NP), A.dtype)
    for r in range(NR):
        for q in range(NQ):
            for p in range(NP):
                for s in range(NP):
                    out[r, q, p] = out[r, q, p] + A[r, q, s] * C4[s, p]
    A[:] = out


def test_an_offloaded_contraction_is_one_hiptensor_call():
    """doitgen: the device contraction renders as hipTensor's contraction (CPF lowers device tensor nodes to the
    toolkit's tensor library), not as a kernel of loops."""
    rendering = render_gpu(doitgen, "cpf_hip_doitgen")
    assert_standalone_units(rendering, "cpf_hip_doitgen")
    assert "hiptensorContract(" in rendering.code, rendering.code
    assert rendering.libraries == ("hiptensor",), rendering.libraries


def test_a_contraction_reaches_hiptensor_on_a_host_with_hiptensor(monkeypatch):
    """Where hipTENSOR is installed canonicalize picks it for the contraction; the unit renders that call too."""
    from dace.libraries.linalg.environments import hiptensor

    monkeypatch.setattr(hiptensor.hipTensor, "is_installed", staticmethod(lambda: True))
    with dace.config.set_temporary("compiler", "cuda", "backend", value="hip"):
        rendering = render_gpu(doitgen, "cpf_hip_doitgen_hiptensor")
    assert_standalone_units(rendering, "cpf_hip_doitgen_hiptensor")
    assert "hiptensorContract(" in rendering.code, rendering.code
    assert rendering.libraries == ("hiptensor",), rendering.libraries


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("program", "name"),
    [
        (s255, "cpf_hip_s255_build"),
        (gramschmidt, "cpf_hip_nested_build"),
        (cholesky_plus_upper, "cpf_hip_chol_build"),
        (fft_round_trip, "cpf_hip_fft_build"),
    ],
)
# Reproducer: CPF fixes from the llr40 and scicomp prerender (f91e1cfe51)
def test_the_units_build_with_hipcc(program, name, tmp_path):
    require_gpu_backend("hip")  # before rendering: the render sizes grids by the visible HIP device
    build_units(render_gpu(program, name), tmp_path, name)


@pytest.mark.parametrize("language", ("c++", "c"))
def test_the_host_dialects_do_not_see_the_device_selection(language):
    """The device rule is gated on the dialect, so a host rendering of the same graph is unchanged
    -- which is what says this cannot regress the two dialects that were already complete."""
    sdfg = device_find_first_sdfg(f"cpf_hip_host_{language.replace('+', 'p')}")
    sdfg.arrays["a"].storage = dace.dtypes.StorageType.CPU_Heap
    node, state = next((n, s) for n, s in sdfg.all_nodes_recursive() if isinstance(n, FindFirst))
    with cpf_lowering.dialect_scope(cpf.LANGUAGES[language]):
        assert not cpf.on_device_at_host_level(node, state)
        assert cpf.renderable_implementations(node, state) == (
            cpf.dialect_vendor_implementations(node, state)
            + cpf.RENDERABLE_BY_NODE["FindFirst"]
            + cpf.RENDERABLE_IMPLEMENTATIONS
        )


def code_object(name: str, language: str, target_type: str, linkable: bool = True) -> CodeObject:
    """A CodeObject carrying only the labels :func:`~dace.codegen.cpf.split_units` reads."""
    return CodeObject(name, "", language, None, "title", target_type=target_type, linkable=linkable)


@pytest.mark.parametrize(
    "device_language,device_target_type",
    (
        ("cpp", "hip"),  # MEASURED on gfx942: hipcc compiles .cpp, so the device unit is not 'hip'
        ("cu", "cuda"),
        ("cu", ""),  # a target that labels only the language
        ("cpp", "cuda"),
    ),
)
def test_the_device_object_is_found_however_the_backend_labels_it(device_language, device_target_type):
    """A GPU rendering arrives as frame + device object, and the two are rendered as its two units.

    Selecting the device object by LANGUAGE alone refused every HIP rendering: hipcc compiles
    ``.cpp``, so both objects came back ``language='cpp'``, both looked like the frame, and no
    single frame was found. Selecting by ``target_type`` alone fails the mirrored way on a target
    that leaves it at the default. Either label has to be enough.
    """
    frame = code_object("kern", "cpp", "")
    device = code_object("kern_cuda", device_language, device_target_type)
    with cpf_lowering.dialect_scope(cpf.LANGUAGES["hip"]):
        assert cpf.split_units([frame, device], "kern") == (frame, device)


def test_a_split_that_is_not_a_device_object_is_still_refused():
    """The split is for the frame and its device object only. Two host units are the
    split-translation-unit case CPF cannot express, and a device object under a host dialect is a
    kernel no unit would hold; both must keep saying so."""
    units = [code_object("kern", "cpp", ""), code_object("kern_part2", "cpp", "")]
    with cpf_lowering.dialect_scope(cpf.LANGUAGES["hip"]):
        with pytest.raises(NotImplementedError, match="at most one device unit"):
            cpf.split_units(units, "kern")
    with cpf_lowering.dialect_scope(cpf.LANGUAGES["c++"]):
        with pytest.raises(NotImplementedError, match="at most one device unit"):
            cpf.split_units([code_object("kern", "cpp", ""), code_object("kern_cuda", "cpp", "hip")], "kern")


def test_non_linkable_objects_do_not_count_as_a_split():
    """The header and the sample ``main`` are generated for every SDFG and are not built, so a
    lone frame beside them is one translation unit, not three."""
    frame = code_object("kern", "cpp", "")
    extras = [
        code_object("kern", "h", "../../include", linkable=False),
        code_object("kern_main", "cpp", "../../sample", linkable=False),
    ]
    assert cpf.split_units([frame] + extras, "kern") == (frame, None)


if __name__ == "__main__":
    import pathlib
    import tempfile

    test_the_host_unit_launches_and_the_device_unit_holds_the_kernels()
    test_the_hip_unit_calls_hip_runtime_functions_whichever_gpu_the_rendering_host_has()
    test_device_reduction_folds_without_a_runtime_functor()
    test_each_gpu_scope_says_what_it_is_ahead_of_it()
    test_a_block_tiled_reduction_folds_without_a_runtime_functor()
    test_conflicting_device_wcr_is_an_atomic_and_never_an_omp_pragma()
    test_a_library_node_over_device_memory_takes_its_device_implementation()
    test_the_host_implementation_still_wins_over_host_memory()
    test_a_host_level_node_over_device_memory_is_one_hipblas_call()
    test_a_host_level_reduce_over_device_memory_expands_into_a_kernel()
    test_the_schedule_correction_is_confined_to_host_level_device_memory()
    test_a_device_library_node_inside_a_kernel_keeps_the_device_code_implementation()
    test_a_scan_inside_a_kernel_renders_as_device_code()
    test_a_copy_inside_a_kernel_converts_the_dtype()
    test_a_device_scan_renders_the_device_scan_and_its_scratch()
    test_a_device_resident_scan_seed_is_read_where_it_lives()
    test_a_device_scan_seed_is_read_at_its_type_inside_the_kernel()
    test_a_device_product_scan_multiplies_through_a_typed_functor()
    test_a_device_product_scan_unit_builds_with_hipcc(pathlib.Path(tempfile.mkdtemp()))
    test_a_device_state_scan_runs_its_steps_in_kernels(dfa_counts, "symbols")
    test_a_device_state_scan_runs_its_steps_in_kernels(crc16_register, "data")
    test_a_bfloat16_kernel_renders_with_the_toolkit_type("hip", "__hip_bfloat16")
    test_a_bfloat16_kernel_renders_with_the_toolkit_type("cuda", "__nv_bfloat16")
    test_a_vendor_library_is_not_offered_a_bfloat16_operand()
    test_a_bfloat16_kernel_builds_with_hipcc(pathlib.Path(tempfile.mkdtemp()))
    test_a_read_only_operand_behind_an_ordering_edge_is_const_in_both_units()
    with pytest.MonkeyPatch.context() as patch:
        test_a_nested_function_passes_the_state_to_its_launchers(patch)
    test_a_sequential_factorization_over_device_memory_touches_it_only_in_kernels()
    test_an_offloaded_contraction_is_one_hiptensor_call()
    with pytest.MonkeyPatch.context() as patch:
        test_a_contraction_reaches_hiptensor_on_a_host_with_hiptensor(patch)
    test_the_units_build_with_hipcc(s255, "cpf_hip_s255_build", pathlib.Path(tempfile.mkdtemp()))
    test_the_units_build_with_hipcc(gramschmidt, "cpf_hip_nested_build", pathlib.Path(tempfile.mkdtemp()))
    test_the_units_build_with_hipcc(cholesky_plus_upper, "cpf_hip_chol_build", pathlib.Path(tempfile.mkdtemp()))
    test_the_units_build_with_hipcc(fft_round_trip, "cpf_hip_fft_build", pathlib.Path(tempfile.mkdtemp()))
    test_the_host_dialects_do_not_see_the_device_selection("c++")
    test_the_host_dialects_do_not_see_the_device_selection("c")
    test_the_device_object_is_found_however_the_backend_labels_it("cpp", "hip")
    test_the_device_object_is_found_however_the_backend_labels_it("cu", "cuda")
    test_the_device_object_is_found_however_the_backend_labels_it("cu", "")
    test_the_device_object_is_found_however_the_backend_labels_it("cpp", "cuda")
    test_a_split_that_is_not_a_device_object_is_still_refused()
    test_non_linkable_objects_do_not_count_as_a_split()


@dace.program
def bf16_abs_scale_sign(x: dace.bfloat16[N], y: dace.bfloat16[N], negative: dace.bool_[N]):
    for i in dace.map[0:N]:
        y[i] = np.abs(x[i]) / N
        negative[i] = x[i] < 0


def test_a_bfloat16_unit_carries_the_overloads_its_abs_and_integer_arithmetic_need():
    """``__hip_bfloat16`` converts to every built-in arithmetic type, so ``std::abs`` of one and its division by or
    comparison with an integer are ambiguous; the unit that names the type carries exact overloads."""
    rendering = render_gpu(bf16_abs_scale_sign, "cpf_hip_bf16_overloads")
    assert "__hip_bfloat16" in rendering.device_code
    assert "inline __hip_bfloat16 abs(__hip_bfloat16 v)" in rendering.device_code
    assert "operator/(__hip_bfloat16 a, I b)" in rendering.device_code
    assert "operator<(__hip_bfloat16 a, I b)" in rendering.device_code


@pytest.mark.gpu
def test_a_bfloat16_unit_with_abs_and_integer_arithmetic_builds_with_hipcc(tmp_path):
    require_gpu_backend("hip")  # before rendering: the render sizes grids by the visible HIP device
    build_units(render_gpu(bf16_abs_scale_sign, "cpf_hip_bf16_build"), tmp_path, "cpf_hip_bf16_build")


# Reproducer (never remove): both sides of ``#if __has_include`` were copied into the render, and ROCm 7.2 has no
# <hipblas.h> (dace-extended 1.2.1)
def test_a_vendor_wrapper_includes_the_one_hipblas_header_rocm_has():
    headers, _ = cpf_lowering.vendor_wrapper("libraries/blas/include/dace_hipblas.h", set(), hip=True)
    assert [header for header in headers if "hipblas" in header] == ["<hipblas/hipblas.h>"]
