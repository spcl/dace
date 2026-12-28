# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Kernel launch, index and runtime code of the new GPU code generator."""

import functools

import sympy
from ordered_set import OrderedSet

import dace
from dace import data as dt
from dace import dtypes, subsets, symbolic
from dace.codegen import common
from dace.codegen.prettycode import CodeIOStream
from dace.codegen.targets.cpp import codeblock_to_cpp, mangle_dace_state_struct_name, sym2cpp
from dace.codegen.targets.cuda import (
    _DYNAMIC_SHARED_MEMORY_SYMBOL,
    _named_idx,
    _topy,
    _widen_register,
    prod,
    runs_once_in_every_call,
)
from dace.config import Config
from dace.sdfg import SDFG, SDFGState, nodes
from dace.transformation.passes import analysis as ap
from dace.transformation.passes import gpu_shared_memory
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import BARRIER_CALLS, calls_in_kernel


def gpu_runtime_code(
    frame,
    sdfg: SDFG,
    backend: str,
    has_pool: bool,
    own_initcode: CodeIOStream,
    own_exitcode: CodeIOStream,
    globalcode: str,
    localcode: str,
    nstreams: int,
) -> str:
    """The GPU runtime translation unit: device selection, context, streams, error handling and the
    ``__dace_init_new_gpu``/``__dace_exit_new_gpu`` pair around the generated code."""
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
        pool_header = """
    {backend}MemPool_t mempool;
    DACE_GPU_CHECK({backend}DeviceGetDefaultMemPool(&mempool, __dace_device));
    uint64_t threshold = {poolcfg_threshold};
    DACE_GPU_CHECK({backend}MemPoolSetAttribute(mempool, {backend}MemPoolAttrReleaseThreshold, &threshold));
""".format(backend=backend, poolcfg_threshold=("UINT64_MAX" if poolcfg == -1 else poolcfg))

    return """
#include <{backend_header}>
#include <dace/dace.h>

{file_header}

DACE_EXPORTED int __dace_init_new_gpu({sdfg_state_name} *__state{params});
DACE_EXPORTED int __dace_exit_new_gpu({sdfg_state_name} *__state);
DACE_EXPORTED int __dace_gpu_last_error({sdfg_state_name} *__state);
DACE_EXPORTED void __dace_gpu_drain_error({sdfg_state_name} *__state);
DACE_EXPORTED bool __dace_gpu_set_stream({sdfg_state_name} *__state, int streamid, gpuStream_t stream);
DACE_EXPORTED void __dace_gpu_set_all_streams({sdfg_state_name} *__state, gpuStream_t stream);

{other_globalcode}

int __dace_init_new_gpu({sdfg_state_name} *__state{params}) {{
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

    __state->gpu_context = new dace::cuda::Context({nstreams}, 0);

    // After the context exists: DACE_GPU_CHECK records into it.
    {pool_header}

    // Create {backend} streams
    for(int i = 0; i < {nstreams}; ++i) {{
        DACE_GPU_CHECK({backend}StreamCreateWithFlags(&__state->gpu_context->internal_streams[i], {backend}StreamNonBlocking));
        __state->gpu_context->streams[i] = __state->gpu_context->internal_streams[i]; // Allow for externals to modify streams
    }}

    {initcode}

    return 0;
}}

int __dace_exit_new_gpu({sdfg_state_name} *__state) {{
    {exitcode}

    // Synchronize and check for CUDA errors
    int __err = static_cast<int>(__state->gpu_context->lasterror);
    if (__err == 0)
        __err = static_cast<int>({backend}DeviceSynchronize());

    // Destroy {backend} streams
    for(int i = 0; i < {nstreams}; ++i) {{
        DACE_GPU_CHECK({backend}StreamDestroy(__state->gpu_context->internal_streams[i]));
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
        nstreams=nstreams,
        backend=backend,
        backend_header=backend_header,
        pool_header=pool_header,
    )


def pool_release_states(top_sdfg: SDFG) -> dict[tuple[SDFG, str], SDFGState]:
    """The last state that uses each pooled array of lifetime ``Global``, after which the host releases it.

    An array without such a state, or with one that a call may skip or repeat, is not in the result. It is freed at the
    end of its lifetime. A persistent array lives on across calls, and an external one is not ours to free.
    """
    released: dict[tuple[SDFG, str], SDFGState] = {}
    reachability = access_states = None
    for sdfg in top_sdfg.all_sdfgs_recursive():
        pooled = [a for a in pooled_transients(sdfg) if sdfg.arrays[a].lifetime is dtypes.AllocationLifetime.Global]
        if not pooled:
            continue
        if reachability is None:
            reachability = ap.StateReachability().apply_pass(top_sdfg, {})
            access_states = ap.FindAccessStates().apply_pass(top_sdfg, {})
        for name in pooled:
            users = access_states[sdfg.cfg_id].get(name, ())
            # A state in a loop reaches itself
            last = [
                state
                for state in users
                if not users & reachability[sdfg.cfg_id][state] and runs_once_in_every_call(state)
            ]
            for state in last:
                released[(sdfg, name)] = state
    return released


def pooled_transients(sdfg: SDFG) -> OrderedSet:
    return OrderedSet(
        aname
        for aname, arr in sdfg.arrays.items()
        if isinstance(arr, (dt.Array, dt.Scalar, dt.Structure)) and arr.pool is True and arr.transient
    )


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
    return "", f"__launch_bounds__({_topy(prod(block_dims))}{min_warps})"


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
        f"uint8_t {_DYNAMIC_SHARED_MEMORY_SYMBOL}[];\n"
    )


def reset_shared_code(dataname: str, nodedesc: dt.Data, block_dims: list) -> str:
    """The zero-initialization of a shared memory container by the threads of a block."""
    arrsize = nodedesc.total_size
    if symbolic.issymbolic(arrsize):
        raise NotImplementedError(
            f'Zero-initializing shared memory container "{dataname}" requires a constant size (got {arrsize})'
        )
    return "dace::ResetShared<{type}, {block_size}, {elements}, 1, false>::Reset({ptr});\n".format(
        type=nodedesc.dtype.ctype, block_size=", ".join(_topy(block_dims)), ptr=dataname, elements=sym2cpp(arrsize)
    )


def dynamic_shared_memory_request(kernel_name: str, static_bytes: int, dynsmem_size) -> str:
    """The opt-in to dynamic shared memory beyond the limit of static and dynamic shared memory together, if any."""
    limit = common.gpu_max_static_shared_memory()
    if (static_bytes + dynsmem_size > limit) == False:
        return ""
    request = f'DACE_KERNEL_REQUEST_DYNAMIC_SHARED_MEMORY({kernel_name}, "{kernel_name}", {_topy(dynsmem_size)});'
    if symbolic.issymbolic(dynsmem_size):
        request = f"if (({_topy(dynsmem_size)}) > {limit - static_bytes}) {{\n{request}\n}}"
    return request


def distribute_over_chiplets(grid_size: list, chiplets: int) -> tuple[list, int]:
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
    if chiplets == 1:
        return grid_size, 1
    chunk = symbolic.int_ceil(grid_size[0], chiplets)
    return [chunk * chiplets] + grid_size[1:], chunk


def splits_blocks(backend: str, index_type: dtypes.typeclass, grid_size: list, block_size: list) -> bool:
    """Whether a kernel spreads its blocks over ``gridDim.y``: an AMD dispatch covers fewer than 2**32 threads and
    2**31 blocks per grid dimension, so a one-dimensional grid of 64-bit indices that may need more takes rows."""
    return (
        backend == "hip"
        and index_type.bytes > 4
        and grid_size[1] == 1
        and grid_size[2] == 1
        and (grid_size[0] * prod(block_size) >= 2**31) != False
    )


def split_grid(grid_dims: list, block_dims: list) -> tuple[str, str]:
    """The host code of a split grid (see :func:`splits_blocks`) and its launch dimensions: as many blocks per row as
    fit below 2**31 threads, and as many rows as needed."""
    code = f"""
        const int64_t __dace_blocks = {_topy(grid_dims[0])};
        const int64_t __dace_row = std::min<int64_t>(__dace_blocks, 2147483647 / ({_topy(prod(block_dims))}));"""
    return code, "__dace_row, int_ceil(__dace_blocks, __dace_row), 1"


def kernel_block_index(i: int, chiplets: int, chunk, split_blocks: bool, index_type: dtypes.typeclass) -> str:
    """The block index a kernel map's dimension ``i < 3`` is computed from."""
    if i == 0:
        bidx_x = _widen_register("blockIdx.x", index_type)
        if split_blocks:
            # The blocks are spread over ``gridDim.y`` (see ``get_kernel_dimensions``)
            bidx_x = "(%s * %s + %s)" % (
                _widen_register("blockIdx.y", index_type),
                _widen_register("gridDim.x", index_type),
                bidx_x,
            )
        block_expr = bidx_x
        if chiplets > 1:
            # Contiguous partitioning: the chiplet of a block is ``blockIdx.x % chiplets`` and its slot within that
            # chiplet is ``blockIdx.x / chiplets``, so chiplet k owns the blocks [k * chunk .. (k + 1) * chunk - 1]
            block_expr = "((%s %% %d) * %s + %s / %d)" % (bidx_x, chiplets, _topy(chunk), bidx_x, chiplets)
    else:
        block_expr = _widen_register("blockIdx.%s" % _named_idx(min(i, 2)), index_type)
    return block_expr


def kernel_index_definitions(
    kernel_map: nodes.Map,
    chiplets: int,
    chunk,
    split_blocks: bool,
    index_types: dict[str, dtypes.typeclass],
) -> list[tuple[str, str]]:
    """``(parameter, expression)`` for every parameter of a kernel map, from the block indices."""
    krange = subsets.Range(kernel_map.range[::-1])
    kdims = krange.size()
    dsym = [symbolic.symbol("__DAPB%d" % i, nonnegative=True, integer=True) for i in range(len(krange))]
    bidx = krange.coord_at(dsym)
    result = []
    # First three dimensions are evaluated directly
    for i in range(min(len(krange), 3)):
        block_expr = kernel_block_index(i, chiplets, chunk, split_blocks, index_types[kernel_map.params[-i - 1]])
        # Delinearize third dimension if necessary
        if i == 2 and len(krange) > 3:
            block_expr = f"({block_expr} / ({_topy(functools.reduce(sympy.Mul, kdims[3:], 1))}))"
        result.append((kernel_map.params[-i - 1], _topy(bidx[i]).replace("__DAPB%d" % i, block_expr)))
    # Delinearize beyond the third dimension: true dim i = z / ('*'.join(kdims[i+1:])) % kdims[i]
    for i in range(3, len(krange)):
        block_expr = _widen_register("blockIdx.z", index_types[kernel_map.params[-i - 1]])
        block_expr = "((%s / (%s)) %% (%s))" % (
            block_expr,
            _topy(functools.reduce(sympy.Mul, kdims[i + 1 :], 1)),
            _topy(kdims[i]),
        )
        result.append((kernel_map.params[-i - 1], _topy(bidx[i]).replace("__DAPB%d" % i, block_expr)))
    return result


def chiplet_padding_condition(kernel_map: nodes.Map) -> str:
    """Masks the blocks the chiplet padding adds beyond the first dimension of a kernel."""
    return "%s < %s" % (kernel_map.params[-1], _topy(subsets.Range(kernel_map.range[::-1]).max_element()[0] + 1))


def threads_communicate(state: SDFGState, kernel: nodes.MapEntry) -> bool:
    """Whether threads of ``kernel`` wait for each other, or pass elements through a stream."""
    return calls_in_kernel(state, kernel, BARRIER_CALLS) or any(
        isinstance(node, nodes.AccessNode) and isinstance(node.desc(parent.sdfg), dt.Stream)
        for node, parent in state.scope_subgraph(kernel).all_nodes_recursive()
    )
