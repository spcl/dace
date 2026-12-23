# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Kernel code generation helpers of the experimental CUDA/HIP generator: launch geometry, thread and block
indices, shared memory, memory pool release and CMake options. The legacy ``cuda.py`` stays as on main."""

import functools
import re
import warnings
from typing import Any, NamedTuple

import sympy
from ordered_set import OrderedSet

import dace
from dace import data as dt
from dace import dtypes, subsets, symbolic
from dace import graphlib as nx
from dace.codegen import common, compiler_family, cppunparse, cuda_arch
from dace.codegen.prettycode import CodeIOStream
from dace.codegen.target import make_absolute
from dace.codegen.targets import cuda
from dace.codegen.targets.cpp import (
    codeblock_to_cpp,
    mangle_dace_state_struct_name,
    sym2cpp,
)
from dace.codegen.targets.cuda import (
    forwarded_host_args,
    index_starts_at,
    nvcc_host_flags,
    prod,
)
from dace.config import Config
from dace.sdfg import (
    SDFG,
    SDFGState,
    nodes,
)
from dace.transformation import gpu_helpers
from dace.transformation.passes import analysis as ap
from dace.transformation.passes import gpu_shared_memory


def c_topy(arr):
    """Converts an array of symbolic variables (or one) to C++ strings."""
    if not isinstance(arr, list):
        return cppunparse.pyexpr2cpp(symbolic.symstr(arr, cpp_mode=True), c_operators=True)
    return [cppunparse.pyexpr2cpp(symbolic.symstr(d, cpp_mode=True), c_operators=True) for d in arr]


#: Connectors through which memory engine copies and waits use an mbarrier in ``GPU_Shared`` memory
MBARRIER_CONNECTORS = ("_tma_bar", "_bar")


def only_feeds_mbarrier_operations(state: SDFGState, node: nodes.AccessNode) -> bool:
    """Whether every read of ``node`` is the mbarrier of a memory engine copy or wait, which synchronize through the
    barrier itself and need no ``__syncthreads()`` before them."""
    return all(state.memlet_path(e)[-1].dst_conn in MBARRIER_CONNECTORS for e in state.out_edges(node))


#: Alignment (bytes) of static shared memory arrays; the memory engine (TMA) needs 128 bytes.


def kernel_read_only_data(scope_entry: nodes.MapEntry, state: SDFGState) -> set[str]:
    """The containers a kernel only reads: an input of the map that no access node in its scope receives
    data into and no exit edge writes. A container written through a nested SDFG is caught too, since
    that write surfaces in the scope as an incoming memlet. An empty memlet only orders its access node
    after its source (``cpf.written_containers`` reads it the same way): counting it as a write made a
    read-only ``b`` a non-const launcher parameter beside the entry's ``const`` one (tsvc s255)."""
    scope_exit = state.exit_node(scope_entry)
    written = {
        node.data
        for node in state.all_nodes_between(scope_entry, scope_exit)
        if isinstance(node, nodes.AccessNode) and any(not e.data.is_empty() for e in state.in_edges(node))
    }
    written |= {e.data.data for e in state.out_edges(scope_exit) if not e.data.is_empty()}
    return {e.data.data for e in state.in_edges(scope_entry) if not e.data.is_empty()} - written


#: How a GPU runtime source creates and destroys its non-blocking streams, unless told otherwise.
DEFAULT_STREAM_CREATE = (
    "DACE_GPU_CHECK({backend}StreamCreateWithFlags(&__state->gpu_context->internal_streams[i], "
    "{backend}StreamNonBlocking))"
)


DEFAULT_STREAM_DESTROY = "DACE_GPU_CHECK({backend}StreamDestroy(__state->gpu_context->internal_streams[i]))"


#: A use of cub under the name the code generator writes (``gpucub::``) or its own.
GPUCUB_USE = re.compile(r"(?<![\w:])(?:gpucub|cub)::")


def gpu_runtime_code(
    frame,
    sdfg: SDFG,
    target: str,
    backend: str,
    has_pool: bool,
    own_initcode: CodeIOStream,
    own_exitcode: CodeIOStream,
    globalcode: str,
    localcode: str,
    nstreams: int,
    nevents: int,
    stream_create: str | None = None,
    stream_destroy: str | None = None,
) -> str:
    """The GPU runtime translation unit of a CUDA target: device selection, context, streams, events, error
    handling and the target's ``__dace_init_<target>``/``__dace_exit_<target>`` pair around its code."""
    fileheader = CodeIOStream()

    frame.generate_fileheader(sdfg, fileheader, "cuda")

    initcode = CodeIOStream()
    for sd in sdfg.all_sdfgs_recursive():
        if None in sd.init_code:
            initcode.write(codeblock_to_cpp(sd.init_code[None]), sd)
        if "cuda" in sd.init_code:
            initcode.write(codeblock_to_cpp(sd.init_code["cuda"]), sd)
    initcode.write(own_initcode.getvalue())

    exitcode = CodeIOStream()
    for sd in sdfg.all_sdfgs_recursive():
        if None in sd.exit_code:
            exitcode.write(codeblock_to_cpp(sd.exit_code[None]), sd)
        if "cuda" in sd.exit_code:
            exitcode.write(codeblock_to_cpp(sd.exit_code["cuda"]), sd)
    exitcode.write(own_exitcode.getvalue())

    if backend == "cuda":
        backend_header = "cuda_runtime.h"
    elif backend == "hip":
        backend_header = "hip/hip_runtime.h"
    else:
        raise NameError('GPU backend "%s" not recognized' % backend)

    params_comma = sdfg.init_signature(free_symbols=frame.free_symbols(sdfg))
    if params_comma:
        params_comma = ", " + params_comma

    pool_header = ""
    if has_pool:
        poolcfg = int(Config.get("compiler", "cuda", "mempool_release_threshold"))
        # Reserved names: the init function's parameters are the program's symbols (cp2k's ``threshold``)
        pool_header = """
    {backend}MemPool_t __dace_mempool;
    DACE_GPU_CHECK({backend}DeviceGetDefaultMemPool(&__dace_mempool, __dace_device));
    uint64_t __dace_mempool_release_threshold = {poolcfg_threshold};
    DACE_GPU_CHECK({backend}MemPoolSetAttribute(__dace_mempool, {backend}MemPoolAttrReleaseThreshold, &__dace_mempool_release_threshold));
""".format(backend=backend, poolcfg_threshold=("UINT64_MAX" if poolcfg == -1 else poolcfg))

    # dace.h leaves cub out (nvcc spends about half of a unit's time in it): a unit that names it includes it here.
    uses_cub = GPUCUB_USE.search(f"{fileheader.getvalue()}\n{globalcode}\n{localcode}")
    return """
#include <{backend_header}>
#include <dace/dace.h>
{gpucub_include}
{file_header}

DACE_EXPORTED int __dace_init_{target}({sdfg_state_name} *__state{params});
DACE_EXPORTED int __dace_exit_{target}({sdfg_state_name} *__state);
DACE_EXPORTED int __dace_gpu_last_error({sdfg_state_name} *__state);
DACE_EXPORTED void __dace_gpu_drain_error({sdfg_state_name} *__state);
DACE_EXPORTED bool __dace_gpu_set_stream({sdfg_state_name} *__state, int streamid, gpuStream_t stream);
DACE_EXPORTED void __dace_gpu_set_all_streams({sdfg_state_name} *__state, gpuStream_t stream);

{other_globalcode}

int __dace_init_{target}({sdfg_state_name} *__state{params}) {{
    int count;

    // Check that we are able to run {backend} code
    if ({backend}GetDeviceCount(&count) != {backend}Success)
    {{
        printf("ERROR: GPU drivers are not configured or {backend}-capable device "
               "not found\\n");
        return 1;
    }}
    if (count == 0)
    {{
        printf("ERROR: No {backend}-capable devices found\\n");
        return 2;
    }}

    // Selects device 0 once per process for the memory pool, every kernel and every library handle.
    // The visible-devices environment variable picks the physical GPU.
    const int __dace_device = 0;
    if ({backend}SetDevice(__dace_device) != {backend}Success)
    {{
        printf("ERROR: could not select {backend} device 0 out of %d visible\\n", count);
        return 4;
    }}

    __dace_gpu_drain_error(__state);

    // Initialize {backend} before we run the application
    float *dev_X;
    DACE_GPU_CHECK({backend}Malloc((void **) &dev_X, 1));
    DACE_GPU_CHECK({backend}Free(dev_X));

    __state->gpu_context = new dace::cuda::Context({nstreams}, {nevents});

    // After the context exists: DACE_GPU_CHECK records into it.
    {pool_header}

    // Create {backend} streams and events
    for(int i = 0; i < {nstreams}; ++i) {{
        {stream_create};
        __state->gpu_context->streams[i] = __state->gpu_context->internal_streams[i]; // Allow for externals to modify streams
    }}
    for(int i = 0; i < {nevents}; ++i) {{
        DACE_GPU_CHECK({backend}EventCreateWithFlags(&__state->gpu_context->events[i], {backend}EventDisableTiming));
    }}

    {initcode}

    return 0;
}}

int __dace_exit_{target}({sdfg_state_name} *__state) {{
    {exitcode}

    // Synchronize and check for CUDA errors
    int __err = static_cast<int>(__state->gpu_context->lasterror);
    if (__err == 0)
        __err = static_cast<int>({backend}DeviceSynchronize());

    // Destroy {backend} streams and events
    for(int i = 0; i < {nstreams}; ++i) {{
        {stream_destroy};
    }}
    for(int i = 0; i < {nevents}; ++i) {{
        DACE_GPU_CHECK({backend}EventDestroy(__state->gpu_context->events[i]));
    }}

    delete __state->gpu_context;
    return __err;
}}

// Discard a pending error left by another GPU user in this process, so the next checked call does
// not report it as its own. Sticky errors survive this and are reported normally.
// Must not touch __state->gpu_context: init calls this before the context exists.
void __dace_gpu_drain_error({sdfg_state_name} *__state) {{
    (void)__state;
    gpuError_t __pre_existing = {backend}GetLastError();
    if (__pre_existing != (gpuError_t)0) {{
        printf("WARNING: a GPU error was already pending on entry to a DaCe program and has been "
               "discarded: %s (%d). It was not caused by this SDFG.\\n",
               gpuGetErrorString(__pre_existing), __pre_existing);
    }}
}}

// Returns what the generated code recorded, not the runtime's shared slot, and clears it.
int __dace_gpu_last_error({sdfg_state_name} *__state) {{
    int __err = static_cast<int>(__state->gpu_context->lasterror);
    __state->gpu_context->lasterror = (gpuError_t)0;
    return __err;
}}

bool __dace_gpu_set_stream({sdfg_state_name} *__state, int streamid, gpuStream_t stream)
{{
    if (streamid < 0 || streamid >= {nstreams})
        return false;

    __state->gpu_context->streams[streamid] = stream;

    return true;
}}

void __dace_gpu_set_all_streams({sdfg_state_name} *__state, gpuStream_t stream)
{{
    for (int i = 0; i < {nstreams}; ++i)
        __state->gpu_context->streams[i] = stream;
}}

{localcode}
""".format(
        params=params_comma,
        sdfg_state_name=mangle_dace_state_struct_name(sdfg),
        initcode=initcode.getvalue(),
        exitcode=exitcode.getvalue(),
        other_globalcode=globalcode,
        localcode=localcode,
        file_header=fileheader.getvalue(),
        gpucub_include="#include <dace/cuda/gpucub.cuh>\n" if uses_cub else "",
        nstreams=nstreams,
        nevents=nevents,
        backend=backend,
        backend_header=backend_header,
        pool_header=pool_header,
        target=target,
        stream_create=stream_create or DEFAULT_STREAM_CREATE.format(backend=backend),
        stream_destroy=stream_destroy or DEFAULT_STREAM_DESTROY.format(backend=backend),
    )


def gpu_cmake_options() -> list[str]:
    """CMake options of a CUDA target: toolkit path, architectures, device and host compiler flags."""
    options = []

    # Override CUDA toolkit
    if Config.get("compiler", "cuda", "path"):
        options.append('-DCUDA_TOOLKIT_ROOT_DIR="{}"'.format(Config.get("compiler", "cuda", "path").replace("\\", "/")))

    # Get CUDA architectures from configuration
    backend = common.get_gpu_backend()
    if backend == "cuda":
        # Empty keeps CMake's ``native``, which resolves the local GPU. It is filled in from
        # compiler.cuda.cuda_arch, or, on a host with no GPU for native to find, from what the
        # toolkit can still build -- see cuda_arch.cuda_architectures.
        if architectures := cuda_arch.cuda_architectures():
            options.append(f'-DDACE_CUDA_ARCHITECTURES_DEFAULT="{architectures}"')

        # One ``-Xcompiler`` per flag, since nvcc splits the comma-separated form on commas.
        # CMake hands nvcc nothing from CMAKE_CXX_FLAGS, so this is the only route.
        flags = " ".join([Config.get("compiler", "cuda", "args")] + nvcc_host_flags(forwarded_host_args()))
        options.append(f'-DCMAKE_CUDA_FLAGS="{flags}"')

    if backend == "hip":
        if hip_arch := Config.get("compiler", "cuda", "hip_arch"):
            # HIP architecture was given.
            hip_arch = hip_arch.split(",")
            hip_arch = [ha for ha in map(str.strip, hip_arch) if len(ha) > 0]
            options.append(f'-DDACE_HIP_ARCHITECTURES_DEFAULT="{";".join(hip_arch)}"')

        # No wrapping: hipcc is one driver, with no separate host compiler to forward to.
        flags = " ".join([Config.get("compiler", "cuda", "hip_args")] + forwarded_host_args())
        options.append(f'-DCMAKE_HIP_FLAGS="{flags}"')

    # Unconditional, like the CPU target's CMAKE_CXX_COMPILER: nvcc otherwise falls back to its
    # own default host compiler, and host and device objects then disagree on the ABI.
    options.append(f'-DCUDA_HOST_COMPILER="{make_absolute(compiler_family.host_compiler())}"')
    return options


def compute_pool_release(top_sdfg: SDFG, pool_release: dict) -> bool:
    """Record in ``pool_release`` where each pooled array is last used and released, as
    ``(sdfg, name) -> (state, terminator nodes)``; an empty terminator set means the end of the state.

    :returns: whether any SDFG in the hierarchy has pooled arrays.
    """
    has_pool = False
    reachability = access_nodes = None
    for sdfg in top_sdfg.all_sdfgs_recursive():
        pooled = pooled_transients(sdfg)
        if not pooled:
            continue
        has_pool = True
        # Only a program-long array is released early: a persistent one lives on across calls, and an external
        # one is not ours to free
        pooled = OrderedSet(a for a in pooled if sdfg.arrays[a].lifetime == dtypes.AllocationLifetime.Global)
        if reachability is None:
            reachability = ap.StateReachability().apply_pass(top_sdfg, {})
            access_nodes = ap.FindAccessStates().apply_pass(top_sdfg, {})
        record_pool_releases(sdfg, pooled, reachability[sdfg.cfg_id], access_nodes[sdfg.cfg_id], pool_release)
    return has_pool


def record_pool_releases(
    sdfg: SDFG, pooled: OrderedSet, reachable: dict, access_sets: dict, pool_release: dict
) -> None:
    """Release every array of ``pooled`` after the last state that accesses it, or else at the end of ``sdfg``."""
    for state in sdfg.states():
        # Arrays no state reachable from this one accesses are released in this one. A state in a loop reaches
        # itself, so an array its body uses is not released inside the loop, where the next iteration needs it.
        last_state_arrays = OrderedSet(
            s for s in access_sets if s in pooled and state in access_sets[s] and not access_sets[s] & reachable[state]
        )
        for aname in last_state_arrays:
            pool_release[(sdfg, aname)] = release_point(state, aname)
    unfreed = OrderedSet(arr for arr in pooled if (sdfg, arr) not in pool_release)
    if unfreed:
        sink = single_sink_state(sdfg)
        for arr in unfreed:
            pool_release[(sdfg, arr)] = (sink, OrderedSet())


def pooled_transients(sdfg: SDFG) -> OrderedSet:
    return OrderedSet(
        aname
        for aname, arr in sdfg.arrays.items()
        if isinstance(arr, (dt.Array, dt.Scalar, dt.Structure)) and arr.pool is True and arr.transient
    )


def release_point(state: SDFGState, aname: str) -> tuple[SDFGState, OrderedSet]:
    """Where a pooled array last used in ``state`` is released: after the nodes reading the access node that
    every other access of it reaches, or, without one or inside a scope, at the end of the state."""
    ans = [an for an in state.data_nodes() if an.data == aname]
    terminator = next(
        (an1 for an1 in ans if all(nx.has_path(state.nx, an2, an1) for an2 in ans if an2 is not an1)), None
    )
    if terminator is None or state.entry_node(terminator) is not None:
        return state, OrderedSet()
    return state, OrderedSet(
        state.exit_node(e.dst) if isinstance(e.dst, nodes.EntryNode) else e.dst for e in state.out_edges(terminator)
    )


def single_sink_state(sdfg: SDFG) -> SDFGState:
    """The one sink state of ``sdfg``, joining several sinks into a new one."""
    sinks = sdfg.sink_nodes()
    if not sinks:
        raise ValueError("End state not found when trying to free pooled memory")
    if len(sinks) == 1:
        return sinks[0]
    sink = sdfg.add_state()
    for s in sinks:
        sdfg.add_edge(s, sink)
    return sink


def flat_thread_id(block_dims) -> str:
    result = "threadIdx.x"
    if block_dims[1] != 1:
        result += f" + ({sym2cpp(block_dims[0])}) * threadIdx.y"
    if block_dims[2] != 1:
        result += f" + ({sym2cpp(block_dims[0] * block_dims[1])}) * threadIdx.z"
    return result


def flat_block_id(block_dims) -> str:
    result = "blockIdx.x"
    if block_dims[1] != 1:
        result += " + gridDim.x * blockIdx.y"
    if block_dims[2] != 1:
        result += " + gridDim.x * gridDim.y * blockIdx.z"
    return result


def location_index_exprs(block_dims) -> list[tuple[str, str]]:
    """The ``Tasklet.location`` keys a GPU tasklet honors, with the flat index each one selects on."""
    return [
        ("gpu_thread", flat_thread_id(block_dims)),
        ("gpu_warp", f"(({flat_thread_id(block_dims)}) / warpSize)"),
        ("gpu_block", flat_block_id(block_dims)),
    ]


def location_condition(name: str, index_expr: str, location: int | str | subsets.Range) -> str:
    """Condition selecting the threads, warps or blocks a ``Tasklet.location`` entry names."""
    if isinstance(location, str) and ":" in location:
        location = subsets.Range.from_string(location)
    elif symbolic.issymbolic(location):
        location = sym2cpp(location)
    if not isinstance(location, subsets.Range):
        return f"({index_expr}) == {location}"
    if len(location) != 1:
        raise ValueError(f"Only one-dimensional ranges are allowed for {name} specialization, {location} given")
    begin, end, stride = location[0]
    rb, re, rs = sym2cpp(begin), sym2cpp(end), sym2cpp(stride)
    cond = f"(({index_expr}) >= {rb}) && (({index_expr}) <= {re})"
    if stride != 1:
        cond += f" && ((({index_expr}) - {rb}) % {rs} == 0)"
    return cond


def kernel_launch_qualifiers(node: nodes.MapEntry, block_dims) -> tuple[str, str]:
    """The ``__maxnreg__`` and ``__launch_bounds__`` qualifiers of a kernel; a register cap excludes bounds."""
    assert node.gpu_maxnreg is not None and node.gpu_maxnreg >= 0
    if node.gpu_maxnreg != 0:
        return f"__maxnreg__({node.gpu_maxnreg})", ""
    min_warps = ""
    if node.gpu_min_warps_per_eu is not None and node.gpu_min_warps_per_eu > 0:
        min_warps = f",{node.gpu_min_warps_per_eu}"
    if node.gpu_launch_bounds == "-1":
        return "", ""
    if node.gpu_launch_bounds != "0":
        return "", f"__launch_bounds__({node.gpu_launch_bounds}{min_warps})"
    if any(symbolic.issymbolic(b) for b in block_dims):
        return "", ""
    return "", f"__launch_bounds__({c_topy(prod(block_dims))}{min_warps})"


def dynamic_map_input_args(state: SDFGState, scope_entry: nodes.MapEntry) -> dict[str, dt.Data]:
    """Data a kernel reads through its map's dynamic-range connectors; a stream handle travels separately."""
    arrays = state.sdfg.arrays
    return {
        e.data.data: arrays[e.data.data]
        for e in dace.sdfg.dynamic_map_inputs(state, scope_entry)
        if arrays[e.data.data].dtype != dtypes.gpuStream_t
    }


def plan_shared_memory(sdfg: SDFG) -> str:
    """Places the shared memory of every kernel of ``sdfg`` and returns the declaration of the dynamic shared memory
    that the flat buffers of the plan refer to, or nothing if no kernel uses dynamic shared memory."""
    if not any(plan.levels for plan in gpu_shared_memory.plan_gpu_shared_memory(sdfg).values()):
        return ""
    return (
        f"extern __shared__ __align__({gpu_shared_memory.DYNAMIC_SHARED_MEMORY_ALIGNMENT}) "
        f"uint8_t {cuda._DYNAMIC_SHARED_MEMORY_SYMBOL}[];\n"
    )


def reset_shared_code(dataname: str, nodedesc: dt.Data, block_dims: list) -> str:
    """The zero-initialization of a shared memory container by the threads of a block."""
    arrsize = nodedesc.total_size
    if symbolic.issymbolic(arrsize):
        raise NotImplementedError(
            f'Zero-initializing shared memory container "{dataname}" requires a constant size (got {arrsize})'
        )
    return "dace::ResetShared<{type}, {block_size}, {elements}, 1, false>::Reset({ptr});\n".format(
        type=nodedesc.dtype.ctype, block_size=", ".join(c_topy(block_dims)), ptr=dataname, elements=sym2cpp(arrsize)
    )


def dynamic_shared_memory_request(kernel_name: str, kernel_entry: nodes.MapEntry) -> str:
    """
    Beyond the limit on static plus dynamic bytes, devices only grant dynamic shared memory to kernels that opt in;
    the opt-in of the kernel planned by ``gpu_shared_memory.PlanSharedMemory``, if any.
    """
    limit = common.gpu_max_static_shared_memory()
    dynsmem_size = getattr(kernel_entry, "_cuda_dynamic_shared_memory", 0)
    total_size = getattr(kernel_entry, "_cuda_static_shared_memory", 0) + dynsmem_size
    if (total_size > limit) == False:
        return ""
    request = f'DACE_KERNEL_REQUEST_DYNAMIC_SHARED_MEMORY({kernel_name}, "{kernel_name}", {c_topy(dynsmem_size)});'
    if symbolic.issymbolic(total_size):
        request = f"if (({c_topy(total_size)}) > {limit}) {{\n{request}\n}}"
    return request


def gpu_scope_maps_recursive(subgraph) -> list[tuple[nodes.Map, dict]]:
    """``GPU_Device`` and thread-block maps in ``subgraph`` and the nested SDFGs within it, each with the
    substitution that expresses its range in the outermost SDFG's symbols."""
    res = []
    for node in subgraph.nodes():
        if isinstance(node, nodes.NestedSDFG):
            for state in node.sdfg.states():
                for map, sym_map in gpu_scope_maps_recursive(state):
                    for k in sym_map.values():
                        for kk, vv in node.symbol_mapping.items():
                            sym_map[k] = sym_map[k].subs(dace.symbol(kk), vv)
                    res.append((map, sym_map))
        elif isinstance(node, nodes.MapEntry) and node.schedule in (
            dtypes.ScheduleType.GPU_Device,
            dtypes.ScheduleType.GPU_ThreadBlock,
            dtypes.ScheduleType.GPU_ThreadBlock_Dynamic,
        ):
            res.append((node.map, {dace.symbol(k): dace.symbol(k) for k in node.map.range.free_symbols}))
    return res


def thread_block_extent(tbmap: nodes.Map, sym_map: dict) -> list:
    """A thread-block map's size in three dimensions, overapproximated (``min(N,(i+1)*32)-i*32`` is 32), so a
    partial trailing block becomes a guard rather than a smaller block."""
    tbsize = [symbolic.overapproximate(s.subs(list(sym_map.items()))) for s in tbmap.range.size()[::-1]]
    # Linearize (flatten) rest of dimensions to third
    if len(tbsize) > 3:
        tbsize[2] = functools.reduce(sympy.Mul, tbsize[2:], 1)
        del tbsize[3:]
    return tbsize + [1] * (3 - len(tbsize))


def detected_chiplet_count(backend: str) -> int:
    """
    Returns the number of chiplets of the GPU of this machine.

    Called when the ``compiler.cuda.chiplet_number`` configuration entry is left at its default of 0,
    which means that the number of chiplets has not been configured by the user. A detected number is
    written back to that entry, so that the rest of the process sees the number the code is generated
    for. Only the HIP backend is queried, chiplets being a feature of AMD GPUs; a HIP build that cannot
    determine the number raises (:func:`common.get_gpu_chiplet_count`) instead of silently disabling the
    distribution.
    """
    if backend != "hip":
        return 1
    chiplets = common.get_gpu_chiplet_count()
    Config.set("compiler", "cuda", "chiplet_number", value=chiplets)
    return chiplets


def chiplet_count(
    kernelmap_entry: nodes.MapEntry,
    backend: str,
    is_persistent: bool,
    has_dtbmap: bool,
    extra_grid_dims: list[symbolic.SymbolicType],
) -> int:
    """
    Returns the number of chiplets (XCDs on AMD GPUs) the grid of the given kernel is distributed over,
    or 1 if the distribution does not apply to it.

    The distribution pads the first grid dimension to a multiple of the number of chiplets and permutes
    it within itself, leaving the second and third grid dimensions untouched. It therefore applies to
    kernels of any dimensionality, and only steps aside for kernels whose block indices are not
    generated by ``kernel_index_definitions`` alone. Kernels whose map has the
    ``allow_chiplet_threadblock_distribution`` property set to False are left alone as well.

    The number of chiplets comes from the ``compiler.cuda.chiplet_number`` configuration entry, whose
    default of 0 means that it is detected automatically (see ``detected_chiplet_count``).

    :param kernelmap_entry: Entry node of the kernel map.
    :param backend: The GPU backend the code is generated for.
    :param is_persistent: Whether the kernel uses a persistent grid.
    :param has_dtbmap: Whether the kernel contains a dynamic thread-block map.
    :param extra_grid_dims: Grid dimensions contributed by nested device maps, if any.
    """
    chiplets = int(Config.get("compiler", "cuda", "chiplet_number"))
    if chiplets < 0:
        raise ValueError(
            f"Invalid number of chiplets ({chiplets}) configured. Modify the "
            "`compiler.cuda.chiplet_number` configuration entry to a positive number, or to 0 "
            "to detect the number of chiplets of the GPU automatically."
        )

    # A kernel that opts out of the distribution gets no diagnostics and no chiplet query
    if not kernelmap_entry.map.allow_chiplet_threadblock_distribution:
        return 1
    if chiplets == 0:
        chiplets = detected_chiplet_count(backend)
    if chiplets == 1:
        return 1

    if backend != "hip":
        warnings.warn(
            f'`compiler.cuda.chiplet_number` is set to {chiplets}, but the "{backend}" backend '
            "targets GPUs without chiplets. Distributing the grid over chiplets relies on the "
            "round-robin thread-block scheduling of multi-chiplet AMD GPUs."
        )
    skip_reason = None
    if is_persistent:
        skip_reason = "it uses a persistent grid"
    elif has_dtbmap:
        skip_reason = "it contains a dynamic thread-block map"
    elif extra_grid_dims:
        skip_reason = "it contains nested device maps"
    if skip_reason is not None:
        warnings.warn(
            f'Not distributing the grid of kernel "{kernelmap_entry.map.label}" over {chiplets} '
            f"chiplets because {skip_reason}."
        )
        return 1
    return chiplets


def distribute_over_chiplets(kernelmap_entry: nodes.MapEntry, grid_size: list, chiplets: int) -> tuple[list, int]:
    """
    Pads the first grid dimension for ``chiplets`` chiplets, returning the new grid and the number of blocks of
    that dimension every chiplet owns (1 and the grid unchanged without a distribution).

    The hardware dispatches thread-block ``f`` to chiplet ``f % chiplets`` in a round-robin fashion, and the
    flattened block index is ``blockIdx.x + blockIdx.y * gridDim.x + blockIdx.z * gridDim.x * gridDim.y``.
    Padding ``gridDim.x`` to a multiple of the number of chiplets makes the two trailing terms vanish modulo that
    number, so the chiplet of a block is ``blockIdx.x % chiplets`` regardless of ``blockIdx.y`` and
    ``blockIdx.z``, which the distribution therefore leaves untouched. Each chiplet receives a contiguous chunk of
    ``ceil(grid_size[0] / chiplets)`` blocks of the first dimension (see ``kernel_index_definitions``), together
    with the whole of the other dimensions.
    """
    if chiplets <= 1:
        return grid_size, 1
    chunk = symbolic.int_ceil(grid_size[0], chiplets)
    padded = [chunk * chiplets] + grid_size[1:]
    if Config.get_bool("debugprint"):
        print(
            f'Distributing the grid of kernel "{kernelmap_entry.map.label}" over {chiplets} chiplets, adjusting '
            f"its size from {grid_size} to {padded}."
        )
    return padded, chunk


#: HIP bounds a grid dimension by its thread count, ``gridDim.x * blockDim.x``, which is a 32-bit unsigned value
HIP_GRID_THREADS_LIMIT = 2**32 - 1

#: CUDA and HIP bound ``gridDim.y`` and ``gridDim.z`` by this many blocks
GRID_YZ_LIMIT = 65535


class GridFold(NamedTuple):
    """How :func:`fold_grid` reshaped a kernel's grid so every dimension stays within hardware launch limits.

    :param folded_dim: Dimension ``d`` folded into ``(d, d + 1)`` as ``(min(g, cap), ceil(g / cap))``, or ``None``.
    :param packed_dim: Dimension ``1`` or ``2`` packed into ``blockIdx.x`` (``gridDim.x = gx * g_packed``), or ``None``.
    :param packed_stride: Original ``gridDim.x`` before packing (``1`` simplifies to no div/mod).
    """

    folded_dim: int | None = None
    packed_dim: int | None = None
    packed_stride: Any = None


def fold_grid(backend: str, grid_size: list, block_size: list, allowed: bool) -> tuple[list, GridFold | None]:
    """
    Reshapes grid dimensions that may exceed hardware launch limits, returning the launch grid and a :class:`GridFold`
    describing how :func:`kernel_block_index` recovers each original block index (or ``None`` if unchanged).

    - On a 3-D grid (``grid_size[2] != 1``) where ``z`` may exceed :data:`GRID_YZ_LIMIT`, ``z`` is packed into ``x``
      (``gridDim.x = gx * gz``, ``gridDim.z = 1``), since ``gridDim.x`` admits up to ``2**31 - 1`` blocks; if ``y`` may
      also exceed :data:`GRID_YZ_LIMIT`, ``y`` is then folded into ``(y, z)`` below.
    - On a 3-D grid where ``z`` fits within :data:`GRID_YZ_LIMIT` but ``y`` may exceed it, ``y`` is packed into ``x``
      (``gridDim.x = gx * gy``, ``gridDim.y = 1``).
    - ``x`` on HIP, for a 1-D grid whose threads may exceed :data:`HIP_GRID_THREADS_LIMIT`.
    - ``y`` on both, for a 2-D grid whose second dimension may exceed :data:`GRID_YZ_LIMIT`.
    """
    if not allowed:
        return grid_size, None
    grid = list(grid_size)
    packed_dim: int | None = None
    packed_stride: Any = None
    if grid[2] != 1:
        if (grid[2] > GRID_YZ_LIMIT) != False:
            packed_dim, packed_stride = 2, grid[0]
            grid = [grid[2] if grid[0] == 1 else grid[0] * grid[2], grid[1], 1]
        elif (grid[1] > GRID_YZ_LIMIT) != False:
            packed_dim, packed_stride = 1, grid[0]
            grid = [grid[1] if grid[0] == 1 else grid[0] * grid[1], 1, grid[2]]
    folded_dim: int | None = None
    if grid[2] == 1:
        if backend == "hip" and grid[1] == 1 and packed_dim is None and not symbolic.issymbolic(block_size[0]):
            # Below ``2**31``: the literal stays signed, like the grid size that ``Min`` and ``int_ceil`` meet it with.
            cap = min(HIP_GRID_THREADS_LIMIT // int(block_size[0]), 2**31 - 1)
            if (grid[0] > cap) != False:
                grid = [sympy.Min(grid[0], cap), symbolic.int_ceil(grid[0], cap), 1]
                folded_dim = 0
        elif (grid[1] > GRID_YZ_LIMIT) != False:
            grid = [grid[0], sympy.Min(grid[1], GRID_YZ_LIMIT), symbolic.int_ceil(grid[1], GRID_YZ_LIMIT)]
            folded_dim = 1
    if folded_dim is None and packed_dim is None:
        return grid_size, None
    return grid, GridFold(folded_dim=folded_dim, packed_dim=packed_dim, packed_stride=packed_stride)


def default_block_size(kernelmap_entry: nodes.MapEntry, grid_size: list, has_dtbmap: bool) -> list:
    """The block size of a kernel without thread-block maps and without ``gpu_block_size``: the configured
    dynamic or default block size, the latter linearized onto the dimensions the grid has."""
    if has_dtbmap:
        return list(gpu_helpers.dynamic_map_block_dims())

    def_bsize = Config.get("compiler", "cuda", "default_block_size")
    warnings.warn(
        f'No `gpu_block_size` property specified on map "{kernelmap_entry.map.label}". '
        f"Falling back to the configuration entry `compiler.cuda.default_block_size`: {def_bsize}. "
        "You can either specify the block size to use with the gpu_block_size property, "
        "or by adding nested `GPU_ThreadBlock` maps, which map work to individual threads. "
        "For more information, see https://spcldace.readthedocs.io/en/latest/optimization/gpu.html"
    )
    if def_bsize == "max":
        raise NotImplementedError("max dynamic block size unimplemented")
    block_size = [int(b) for b in def_bsize.split(",")]

    block_ndim = max(1, sum(1 if b != 1 else 0 for b in block_size))
    grid_ndim = max(1, sum(1 if g != 1 else 0 for g in grid_size))
    if block_ndim > grid_ndim:
        linearized_remainder = prod(block_size[grid_ndim:])
        block_size = block_size[:grid_ndim] + [1] * (3 - grid_ndim)
        block_size[grid_ndim - 1] *= linearized_remainder
        warnings.warn(
            f"Default block size has more dimensions ({block_ndim}) than kernel dimensions "
            f'({grid_ndim}) in map "{kernelmap_entry.map.label}". Linearizing block '
            f"size to {block_size}. Consider setting the ``gpu_block_size`` property."
        )
    return block_size


def kernel_block_index(
    i: int,
    block_dims: list,
    per_thread: bool,
    chiplets: int,
    chunk,
    index_type: dtypes.typeclass,
    folded: GridFold | None = None,
) -> str:
    """The block (and, ``per_thread``, thread) index a kernel map's dimension ``i < 3`` is computed from; ``folded``
    is the :class:`GridFold` from :func:`fold_grid`, if any."""
    folded_dim = folded.folded_dim if folded is not None else None
    packed_dim = folded.packed_dim if folded is not None else None
    if folded_dim == i:
        block_expr = "(%s + %s * %s)" % (
            cuda._widen_register("blockIdx.%s" % cuda._named_idx(i), index_type),
            cuda._widen_register("blockIdx.%s" % cuda._named_idx(i + 1), index_type),
            cuda._widen_register("gridDim.%s" % cuda._named_idx(i), index_type),
        )
    elif packed_dim is not None and i == 0:
        if folded.packed_stride == 1:
            block_expr = "0"
        else:
            bidx_x = cuda._widen_register("blockIdx.x", index_type)
            block_expr = "(%s %% (%s))" % (bidx_x, c_topy(folded.packed_stride))
    elif packed_dim == i:
        bidx_x = cuda._widen_register("blockIdx.x", index_type)
        if folded.packed_stride == 1:
            block_expr = bidx_x
        else:
            block_expr = "(%s / (%s))" % (bidx_x, c_topy(folded.packed_stride))
    elif chiplets > 1 and i == 0:
        # Contiguous partitioning: the chiplet of a block is ``blockIdx.x % chiplets`` and its slot within that
        # chiplet is ``blockIdx.x / chiplets``, so chiplet k owns the blocks [k * chunk .. (k + 1) * chunk - 1]
        bidx_x = cuda._widen_register("blockIdx.x", index_type)
        block_expr = "((%s %% %d) * %s + %s / %d)" % (bidx_x, chiplets, c_topy(chunk), bidx_x, chiplets)
    else:
        block_expr = cuda._widen_register("blockIdx.%s" % cuda._named_idx(min(i, 2)), index_type)
    # A fixed number of threads per block, without a thread-block map, offsets by the thread index
    if per_thread:
        block_expr = "(%s * %s + threadIdx.%s)" % (block_expr, c_topy(block_dims[i]), cuda._named_idx(i))
    return block_expr


def kernel_index_definitions(
    kernel_map: nodes.Map,
    block_dims: list,
    per_thread: bool,
    chiplets: int,
    chunk,
    index_types: dict[str, dtypes.typeclass],
    folded: GridFold | None = None,
) -> list[tuple[str, str]]:
    """``(parameter, expression)`` for every parameter of a kernel map, from the block and thread indices.

    :param per_thread: The kernel has no thread-block map, so every thread handles one iteration.
    """
    krange = subsets.Range(kernel_map.range[::-1])
    kdims = krange.size()
    dsym = [symbolic.symbol("__DAPB%d" % i) for i in range(len(krange))]
    bidx = krange.coord_at(dsym)
    result = []
    # First three dimensions are evaluated directly
    for i in range(min(len(krange), 3)):
        block_expr = kernel_block_index(
            i, block_dims, per_thread, chiplets, chunk, index_types[kernel_map.params[-i - 1]], folded
        )
        # Delinearize third dimension if necessary
        if i == 2 and len(krange) > 3:
            block_expr = f"({block_expr} / ({c_topy(functools.reduce(sympy.Mul, kdims[3:], 1))}))"
        result.append((kernel_map.params[-i - 1], c_topy(bidx[i]).replace("__DAPB%d" % i, block_expr)))
    # Delinearize beyond the third dimension: true dim i = z / ('*'.join(kdims[i+1:])) % kdims[i]
    for i in range(3, len(krange)):
        block_expr = kernel_block_index(
            2, block_dims, per_thread, chiplets, chunk, index_types[kernel_map.params[-i - 1]], folded
        )
        block_expr = "((%s / (%s)) %% (%s))" % (
            block_expr,
            c_topy(functools.reduce(sympy.Mul, kdims[i + 1 :], 1)),
            c_topy(kdims[i]),
        )
        result.append((kernel_map.params[-i - 1], c_topy(bidx[i]).replace("__DAPB%d" % i, block_expr)))
    return result


def kernel_grid_conditions(
    kernel_map: nodes.Map, block_dims: list, chiplets: int, folded: GridFold | None = None
) -> list[str]:
    """One condition per parameter (empty if always true) that masks the out-of-range threads of the trailing
    blocks of a kernel without a thread-block map, e.g. ``i >= 0 && i < N``."""
    folded_dim = folded.folded_dim if folded is not None else None
    krange = subsets.Range(kernel_map.range[::-1])
    dsym = [symbolic.symbol("__DAPB%d" % i) for i in range(len(krange))]
    dsym_end = [d + bs - 1 for d, bs in zip(dsym, block_dims)]
    conditions = []
    for i, (v, minel, maxel) in enumerate(zip(kernel_map.params[::-1], krange.min_element(), krange.max_element())):
        terms = []
        # Optimize conditions if they are always true
        if i >= 3 or not index_starts_at(dsym[i], minel):
            terms.append("%s >= %s" % (v, c_topy(minel)))
        # The grid of the distributed dimension is padded to a multiple of the number of chiplets, so its
        # trailing blocks always have to be masked out
        if (
            i >= 3
            or (chiplets > 1 and i == 0)
            or folded_dim == i
            or ((dsym_end[i] < maxel) != False and not symbolic.is_multiple(dsym_end[i], block_dims[i]))
            or (block_dims[i] > maxel) == True
        ):
            terms.append("%s < %s" % (v, c_topy(maxel + 1)))
        conditions.append(" && ".join(terms))
    return conditions


def chiplet_padding_condition(kernel_map: nodes.Map, dim: int = 0) -> str:
    """Masks the blocks a chiplet padding or a grid fold adds beyond grid dimension ``dim`` of a kernel with a
    thread-block map."""
    maximum = subsets.Range(kernel_map.range[::-1]).max_element()[dim]
    return "%s < %s" % (kernel_map.params[-dim - 1], c_topy(maximum + 1))
