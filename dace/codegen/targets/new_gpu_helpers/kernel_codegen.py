# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Kernel launch, index and runtime code of the new GPU code generator."""

from ordered_set import OrderedSet

import dace
from dace import data as dt
from dace import dtypes, subsets, symbolic
from dace.codegen import common
from dace.codegen.targets.cpp import sym2cpp
from dace.codegen.targets.cuda import (
    _DYNAMIC_SHARED_MEMORY_SYMBOL,
    _named_idx,
    _topy,
    _widen_register,
    prod,
    runs_once_in_every_call,
)
from dace.sdfg import SDFG, SDFGState, nodes
from dace.transformation.passes import analysis as ap
from dace.transformation.passes import gpu_shared_memory
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import BARRIER_CALLS, calls_in_kernel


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


def flat_block_id(grid_dims) -> str:
    result = "blockIdx.x"
    if grid_dims[1] != 1:
        result += " + gridDim.x * blockIdx.y"
    if grid_dims[2] != 1:
        result += " + gridDim.x * gridDim.y * blockIdx.z"
    return result


def location_index_exprs(grid_dims, block_dims) -> list[tuple[str, str]]:
    """The ``Tasklet.location`` keys a GPU tasklet honors, with the flat index each one selects on."""
    return [
        ("gpu_thread", flat_thread_id(block_dims)),
        ("gpu_warp", f"(({flat_thread_id(block_dims)}) / warpSize)"),
        ("gpu_block", flat_block_id(grid_dims)),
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


def index_definitions(gpu_map: nodes.Map, axis: str, index_types: dict[str, dtypes.typeclass]) -> list[tuple[str, str]]:
    """``(parameter, expression)`` for every parameter of a map over ``axis``, the registers ``blockIdx`` or ``threadIdx``.

    The last parameter runs over ``x``. Those past the third share ``z``.
    """
    ranges = gpu_map.range.ranges[::-1]
    sizes = gpu_map.range.size()[::-1]
    result = []
    for dim, (param, (begin, _, step)) in enumerate(zip(gpu_map.params[::-1], ranges)):
        index = f"{axis}.{_named_idx(min(dim, 2))}"
        if axis == "blockIdx":
            index = _widen_register(index, index_types[param])
        if dim >= 2 and len(ranges) > 3:
            index = f"({index} / ({_topy(prod(sizes[dim + 1 :]))}))"
        if dim > 2:
            index = f"({index} % ({_topy(sizes[dim])}))"
        if step != 1:
            index = f"({_topy(step)} * {index})"
        if begin != 0:
            index = f"({index} + {_topy(begin)})"
        result.append((param, index))
    return result


def threads_communicate(state: SDFGState, kernel: nodes.MapEntry) -> bool:
    """Whether threads of ``kernel`` wait for each other, or pass elements through a stream."""
    return calls_in_kernel(state, kernel, BARRIER_CALLS) or any(
        isinstance(node, nodes.AccessNode) and isinstance(node.desc(parent.sdfg), dt.Stream)
        for node, parent in state.scope_subgraph(kernel).all_nodes_recursive()
    )
