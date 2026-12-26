# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The lowerings ``Sort`` and ``IntegerSort`` share. Both sort every row along ``axis`` of ``_keys_in`` on its own,
ascending and stable, NaN last, and write the keys or (``argsort``) their ``int64`` positions along the axis.

On the host every row is one tasklet, under a map over the other axes. On the device all rows are packed into one
``[rows, n]`` buffer of keys a radix or merge sort orders as integers, sorted by one CUB call and written back."""

from collections.abc import Callable

import dace
from dace import dtypes, nodes, symbolic
from dace.codegen.common import global_code_id, sym2cpp
from dace.libraries.blas import blas_helpers
from dace.libraries.standard.helper import free_parameters
from dace.sdfg.scope import is_devicelevel_gpu

INPUT_CONNECTOR_NAME = "_keys_in"
#: The row tasklet's connectors (a connector may not share a name with the nested SDFG's arrays).
ROW_IN, ROW_OUT = "__keys", "__row_out"

#: Unsigned key type and the bit pattern of +infinity, per float dtype the device sort encodes.
FLOAT_KEYS = {
    dtypes.float16: (dtypes.uint16, "0x7C00u"),
    dtypes.bfloat16: (dtypes.uint16, "0x7F80u"),
    dtypes.float32: (dtypes.uint32, "0x7F800000u"),
    dtypes.float64: (dtypes.uint64, "0x7FF0000000000000ull"),
}
INTEGER_KEYS = (*dtypes.INTEGER_TYPES, dtypes.bool_)


def operands(node: nodes.LibraryNode, state: dace.SDFGState) -> tuple[dace.data.Array, dace.data.Array]:
    """The keys and the result as the boxes the node's memlets move, in the strides they walk them by, validated: same
    shape, the result typed as the keys (``int64`` for ``argsort``), and ``axis`` within the rank."""
    sdfg = state.sdfg
    in_edge = next(state.in_edges_by_connector(node, node.INPUT_CONNECTOR_NAME))
    out_edge = next(state.out_edges_by_connector(node, node.OUTPUT_CONNECTOR_NAME))
    moved = []
    for edge in (in_edge, out_edge):
        desc = sdfg.arrays[edge.data.data]
        strides = blas_helpers.stepped_strides(desc, edge.data.subset)
        moved.append(dace.data.Array(desc.dtype, edge.data.subset.size(), strides=strides, storage=desc.storage))
    keys, out = moved
    name = f"{type(node).__name__} {node.label}"
    if len(keys.shape) != len(out.shape) or not 0 <= node.axis < len(keys.shape):
        raise ValueError(f"{name}: axis {node.axis} of a rank-{len(keys.shape)} input into rank {len(out.shape)}")
    if any(symbolic.equal(length, other) is False for length, other in zip(keys.shape, out.shape)):
        raise ValueError(f"{name}: an input of shape {list(keys.shape)} into a result of shape {list(out.shape)}")
    want = dtypes.int64 if node.argsort else keys.dtype
    if out.dtype != want:
        raise ValueError(f"{name}: output dtype {out.dtype}, expected {want}")
    return keys, out


def kernel_refusal(node: nodes.LibraryNode, state: dace.SDFGState) -> str | None:
    """Why no lowering takes ``node`` where it is, or ``None``."""
    if is_devicelevel_gpu(state.sdfg, state, node):
        return "it is inside a GPU kernel, and a sort has no in-kernel lowering"
    return None


def device_refusal(node: nodes.LibraryNode, state: dace.SDFGState) -> str | None:
    """Why the device sort cannot take ``node``, or ``None``."""
    keys, out = operands(node, state)
    if keys.dtype not in INTEGER_KEYS and keys.dtype not in FLOAT_KEYS:
        return f"the device sort takes no {keys.dtype} keys"
    if any(desc.storage not in dtypes.GPU_KERNEL_ACCESSIBLE_STORAGES for desc in (keys, out)):
        return "the device sort takes operands in GPU memory only"
    return kernel_refusal(node, state)


def operand_sdfg(node: nodes.LibraryNode, keys: dace.data.Array, out: dace.data.Array) -> dace.SDFG:
    nsdfg = dace.SDFG(f"{node.label}_sdfg")
    for name, desc in ((node.INPUT_CONNECTOR_NAME, keys), (node.OUTPUT_CONNECTOR_NAME, out)):
        nsdfg.add_datadesc(name, desc.clone())
    return nsdfg


def row_sdfg(
    node: nodes.LibraryNode,
    state: dace.SDFGState,
    code: Callable[[dace.data.Array, dace.data.Array, str, str, str, bool], str],
    headers: str,
    parallel: bool,
) -> dace.SDFG:
    """A map over every axis but ``axis``, one tasklet per row, ``Sequential`` unless ``parallel``.

    ``code(keys, out, n, in_stride, out_stride, one_row)`` is the tasklet's C++; ``one_row`` says no map shares the
    threads, so the row may take them."""
    keys, out = operands(node, state)
    nsdfg = operand_sdfg(node, keys, out)
    body = nsdfg.add_state(f"{node.label}_rows")
    params = free_parameters([f"__s{d}" for d in range(len(keys.shape))], nsdfg.arrays.values())
    mapped = [d for d, extent in enumerate(keys.shape) if d != node.axis and extent != 1]
    rows = {params[d]: f"0:{sym2cpp(keys.shape[d])}" for d in mapped}
    n = keys.shape[node.axis]
    row = ", ".join(
        f"0:{sym2cpp(n)}" if d == node.axis else (params[d] if d in mapped else "0") for d in range(len(params))
    )
    text = code(keys, out, sym2cpp(n), sym2cpp(keys.strides[node.axis]), sym2cpp(out.strides[node.axis]), not rows)
    source, sink = body.add_read(node.INPUT_CONNECTOR_NAME), body.add_write(node.OUTPUT_CONNECTOR_NAME)
    # Pointer connectors: a row of one element would otherwise arrive by value
    tasklet = body.add_tasklet(
        f"{node.label}_row",
        {ROW_IN: dtypes.pointer(keys.dtype)},
        {ROW_OUT: dtypes.pointer(out.dtype)},
        text,
        language=dtypes.Language.CPP,
    )
    tasklet.code_global = dace.properties.CodeBlock(headers, dtypes.Language.CPP)
    memlet_in = dace.Memlet(f"{node.INPUT_CONNECTOR_NAME}[{row}]")
    memlet_out = dace.Memlet(f"{node.OUTPUT_CONNECTOR_NAME}[{row}]")
    if rows:
        schedule = dtypes.ScheduleType.Default if parallel else dtypes.ScheduleType.Sequential
        entry, exit_node = body.add_map(f"{node.label}_row", rows, schedule=schedule)
        body.add_memlet_path(source, entry, tasklet, dst_conn=ROW_IN, memlet=memlet_in)
        body.add_memlet_path(tasklet, exit_node, sink, src_conn=ROW_OUT, memlet=memlet_out)
    else:
        body.add_edge(source, None, tasklet, ROW_IN, memlet_in)
        body.add_edge(tasklet, ROW_OUT, sink, None, memlet_out)
    return nsdfg


def key_encoding(dtype: dtypes.typeclass) -> str:
    """C++ mapping the float ``__x`` to the unsigned ``__key`` of NumPy's order: every NaN above +inf whatever its sign,
    -0.0 equal to +0.0."""
    utype, inf = FLOAT_KEYS[dtype]
    u = utype.ctype
    sign = f"(({u})1 << {8 * utype.bytes - 1})"
    return (
        f"{u} __bits;\nmemcpy(&__bits, &__x, sizeof(__bits));\n"
        f"const {u} __magnitude = ({u})(__bits & ({u})~{sign});\n"
        f"__key = __magnitude > {inf} ? ({u})~({u})0 : __magnitude == 0 ? {sign} : "
        f"(__bits & {sign}) ? ({u})~__bits : ({u})(__bits | {sign});"
    )


def device_map(
    state: dace.SDFGState,
    name: str,
    ranges: dict[str, str],
    code: str,
    reads: dict[str, tuple[str, dtypes.typeclass]],
    writes: dict[str, tuple[str, dtypes.typeclass]],
) -> None:
    """A ``GPU_Device`` map of one C++ tasklet; ``reads`` and ``writes`` are ``connector -> (memlet, dtype)``."""
    tasklet = state.add_tasklet(
        name,
        {conn: access[1] for conn, access in reads.items()},
        {conn: access[1] for conn, access in writes.items()},
        code,
        language=dtypes.Language.CPP,
    )
    entry, exit_node = state.add_map(name, ranges, schedule=dtypes.ScheduleType.GPU_Device)
    for conn, access in reads.items():
        memlet = dace.Memlet(access[0])
        state.add_memlet_path(state.add_read(memlet.data), entry, tasklet, dst_conn=conn, memlet=memlet)
    if not reads:
        state.add_nedge(entry, tasklet, dace.Memlet())
    for conn, access in writes.items():
        memlet = dace.Memlet(access[0])
        state.add_memlet_path(tasklet, exit_node, state.add_write(memlet.data), src_conn=conn, memlet=memlet)


def cub_wrapper(
    name: str, key: dtypes.typeclass, value: dtypes.typeclass | None, segmented: bool
) -> tuple[str, str, list[str]]:
    """The prototype, the definition and the buffer parameters of the host function running the CUB sort: it lives in
    the device translation unit, as a host compiler parses neither CUB nor hipCUB.

    One row is ``DeviceRadixSort``, many are ``DeviceSegmentedSort::StableSort*``; CUB documents both as stable."""
    buffers = [("keys", key), ("sorted_keys", key)]
    if value is not None:
        buffers += [("values", value), ("sorted_values", value)]
    if segmented:
        buffers.append(("offsets", dtypes.int32))
    params = [f"{dtype.ctype}* __{buffer}" for buffer, dtype in buffers]
    params += ["long long __rows", "long long __n", "gpuStream_t __stream"]
    prototype = f"DACE_EXPORTED gpuError_t {name}({', '.join(params)})"
    data = "__keys, __sorted_keys" + (", __values, __sorted_values" if value is not None else "")
    kind = "Keys" if value is None else "Pairs"
    if segmented:
        call = (
            f"::gpucub::DeviceSegmentedSort::StableSort{kind}(__scratch, __bytes, {data}, (int)(__rows * __n), "
            f"(int)__rows, __offsets, __offsets + 1, __stream)"
        )
    else:
        call = (
            f"::gpucub::DeviceRadixSort::Sort{kind}(__scratch, __bytes, {data}, __n, 0, (int)sizeof({key.ctype}) * 8, "
            f"__stream)"
        )
    definition = f"""{prototype} {{
    if (__rows * __n == 0) return gpuSuccess;
    // CUB counts the keys of a segmented sort in an int; 1 is the invalid-value error of both backends
    if ({"__rows * __n > 2147483647LL" if segmented else "false"}) return static_cast<gpuError_t>(1);
    size_t __bytes = 0;
    void* __scratch = nullptr;
    gpuError_t __status = {call};
    if (__status != gpuSuccess) return __status;
    __scratch = ::dace::cub::get_scratch<::dace::cub::SortTag>(__bytes, __stream, &__status);
    // A null workspace makes CUB report the size and return, leaving the keys unsorted
    if (__scratch == nullptr) return __status != gpuSuccess ? __status : gpuErrorMemoryAllocation;
    return {call};
}}
"""
    return prototype + ";", definition, [buffer[0] for buffer in buffers]


def device_sdfg(node: nodes.LibraryNode, state: dace.SDFGState) -> dace.SDFG:
    """Pack the keys, sort them with one CUB call, write the rows back."""
    keys, out = operands(node, state)
    nsdfg = operand_sdfg(node, keys, out)
    rank, axis = len(keys.shape), node.axis
    params = free_parameters([f"__s{d}" for d in range(rank)], nsdfg.arrays.values())
    n = keys.shape[axis]
    rows = symbolic.pystr_to_symbolic(1)
    row = "0"
    for d, extent in enumerate(keys.shape):
        if d != axis:
            rows = rows * extent
            row = f"({row}) * ({sym2cpp(extent)}) + {params[d]}"
    flat = str(symbolic.pystr_to_symbolic(f"({row}) * ({sym2cpp(n)}) + {params[axis]}"))
    ranges = {params[d]: f"0:{sym2cpp(extent)}" for d, extent in enumerate(keys.shape)}
    element = ", ".join(params)

    encoded = keys.dtype in FLOAT_KEYS
    if encoded:
        key_type = FLOAT_KEYS[keys.dtype][0]
    else:
        key_type = dtypes.uint8 if keys.dtype == dtypes.bool_ else keys.dtype
    # The sort moves the positions for argsort, and the floats themselves beside their keys (-0.0 and NaN payloads)
    value_type = dtypes.int64 if node.argsort else (keys.dtype if encoded else None)
    segmented = rows != 1

    def buffer(name: str, dtype: dtypes.typeclass, size) -> str:
        return nsdfg.add_transient(name, [size], dtype, storage=dtypes.StorageType.GPU_Global, find_new_name=True)[0]

    names = {"keys": buffer("__packed", key_type, rows * n), "sorted_keys": buffer("__ordered", key_type, rows * n)}
    if value_type is not None:
        names["values"] = buffer("__payload", value_type, rows * n)
        names["sorted_values"] = buffer("__ordered_payload", value_type, rows * n)
    if segmented:
        names["offsets"] = buffer("__offsets", dtypes.int32, rows + 1)

    pack = nsdfg.add_state(f"{node.label}_pack", is_start_block=True)
    code = key_encoding(keys.dtype) if encoded else "__key = __x;"
    writes = {"__key": (f"{names['keys']}[{flat}]", key_type)}
    if value_type is not None:
        code += f"\n__value = {params[axis] if node.argsort else '__x'};"
        writes["__value"] = (f"{names['values']}[{flat}]", value_type)
    device_map(
        pack,
        f"{node.label}_pack",
        ranges,
        code,
        {"__x": (f"{node.INPUT_CONNECTOR_NAME}[{element}]", keys.dtype)},
        writes,
    )
    if segmented:
        [param] = free_parameters(["__r"], nsdfg.arrays.values())
        device_map(
            pack,
            f"{node.label}_offsets",
            {param: f"0:{sym2cpp(rows + 1)}"},
            f"__offset = {param} * ({sym2cpp(n)});",
            {},
            {"__offset": (f"{names['offsets']}[{param}]", dtypes.int32)},
        )

    wrapper = f"__dace_sort_{global_code_id(state.sdfg, state, node)}"
    prototype, definition, buffers = cub_wrapper(wrapper, key_type, value_type, segmented)
    nsdfg.append_global_code(prototype + "\n")
    nsdfg.append_global_code(definition, "cuda")
    sort = nsdfg.add_state_after(pack, f"{node.label}_sort")
    inputs = [b for b in buffers if b in ("keys", "values", "offsets")]
    outputs = [b for b in buffers if b not in inputs]
    pointer = {b: dtypes.pointer(nsdfg.arrays[names[b]].dtype) for b in buffers}
    arguments = ", ".join(f"__cub_{b}" for b in buffers)
    call = sort.add_tasklet(
        f"{node.label}_cub",
        {f"__cub_{b}": pointer[b] for b in inputs},
        {f"__cub_{b}": pointer[b] for b in outputs},
        f"DACE_GPU_CHECK({wrapper}({arguments}, {sym2cpp(rows)}, {sym2cpp(n)}, __dace_current_stream));",
        language=dtypes.Language.CPP,
        side_effects=True,
    )
    for b in inputs:
        sort.add_edge(
            sort.add_read(names[b]), None, call, f"__cub_{b}", dace.Memlet.from_array(names[b], nsdfg.arrays[names[b]])
        )
    for b in outputs:
        sort.add_edge(
            call, f"__cub_{b}", sort.add_write(names[b]), None, dace.Memlet.from_array(names[b], nsdfg.arrays[names[b]])
        )

    unpack = nsdfg.add_state_after(sort, f"{node.label}_unpack")
    result = "sorted_values" if value_type is not None else "sorted_keys"
    device_map(
        unpack,
        f"{node.label}_unpack",
        ranges,
        "__y = __x;",
        {"__x": (f"{names[result]}[{flat}]", nsdfg.arrays[names[result]].dtype)},
        {"__y": (f"{node.OUTPUT_CONNECTOR_NAME}[{element}]", out.dtype)},
    )
    return nsdfg
