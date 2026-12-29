# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Data streams (:class:`dace.data.Stream`) in GPU memory, for both GPU code generators."""

import sympy

from dace import data as dt
from dace import dtypes, symbolic
from dace.codegen.dispatcher import DefinedType
from dace.codegen.prettycode import CodeIOStream
from dace.codegen.target import TargetCodeGenerator
from dace.codegen.targets.cpp import cpp_array_expr, ptr, sym2cpp
from dace.sdfg import SDFG, is_array_stream_view, is_devicelevel_gpu, nodes
from dace.sdfg.state import ControlFlowRegion, StateSubgraphView


def stream_aliases(sdfg: SDFG, name: str) -> tuple[list[dt.Stream], bool]:
    """The descriptors stream ``name`` of ``sdfg`` is known by, through the connectors of nested SDFGs it
    is passed to, and whether device code pops it with a dynamic (non-blocking) copy."""
    worklist = [(sdfg, name)]
    seen = set()
    aliases = []
    popped = False
    while worklist:
        current, data_name = worklist.pop()
        if (id(current), data_name) in seen:
            continue
        seen.add((id(current), data_name))
        aliases.append(current.arrays[data_name])
        for state in current.states():
            for node in state.data_nodes():
                if node.data != data_name:
                    continue
                for edge in state.out_edges(node):
                    if (
                        edge.data.dynamic
                        and edge.src_conn is None
                        and isinstance(edge.dst, nodes.AccessNode)
                        and not isinstance(current.arrays[edge.dst.data], dt.Stream)
                        and is_devicelevel_gpu(current, state, node)
                    ):
                        popped = True
                for edge in state.all_edges(node):
                    for leaf in state.memlet_tree(edge).leaves():
                        for nsdfg_node, conn in ((leaf.dst, leaf.dst_conn), (leaf.src, leaf.src_conn)):
                            if isinstance(nsdfg_node, nodes.NestedSDFG) and conn in nsdfg_node.sdfg.arrays:
                                worklist.append((nsdfg_node.sdfg, conn))
    return aliases, popped


def mark_device_queues(sdfg: SDFG) -> None:
    """Marks the global-memory streams that device code pops while tasks may push to them.

    Such a stream needs a queue in which every push is visible on its own (``dace::GPUQueue``); every
    descriptor of the stream, in every nested SDFG, gets the same runtime representation.
    """
    for owner in sdfg.all_sdfgs_recursive():
        for name, desc in owner.arrays.items():
            if not (
                isinstance(desc, dt.Stream)
                and desc.transient
                and desc.storage in (dtypes.StorageType.GPU_Global, dtypes.StorageType.GPU_Shared)
            ):
                continue
            aliases, popped = stream_aliases(owner, name)
            if popped:
                for alias in aliases:
                    alias._use_gpu_queue = True


def allocate_data_stream(
    codegen: TargetCodeGenerator,
    globalcode: CodeIOStream,
    sdfg: SDFG,
    cfg: ControlFlowRegion,
    dfg: StateSubgraphView,
    state_id: int,
    node: nodes.AccessNode,
    nodedesc: dt.Data,
    function_stream: CodeIOStream,
    declaration_stream: CodeIOStream,
    allocation_stream: CodeIOStream,
) -> None:
    """Declare and allocate the data stream of ``node``: a queue in shared memory, or a stream or queue in global
    memory, whose allocation function goes to ``globalcode``."""
    dataname = node.data
    allocname = ptr(dataname, nodedesc, sdfg, codegen._frame)
    if nodedesc.storage == dtypes.StorageType.GPU_Shared and nodedesc._use_gpu_queue:
        # A work queue of the thread block, in shared memory, set up by the whole block
        capacity = nodedesc.buffer_size
        if symbolic.issymbolic(capacity, sdfg.constants):
            raise NotImplementedError(f'Shared-memory stream "{dataname}" needs a constant buffer size, not {capacity}')
        capacity = max(32, 1 << (int(capacity) - 1).bit_length())
        ctype = nodedesc.dtype.ctype
        ctypedef = f"dace::GPUQueue<{ctype}, true>"
        codegen._dispatcher.defined_vars.add(
            allocname, DefinedType.Stream, dtypes.opaque(ctypedef), allow_shadowing=True
        )
        declaration_stream.write(
            f"__shared__ {ctype} {allocname}_data[{capacity}];\n"
            f"__shared__ uint32_t {allocname}_seq[{capacity}];\n"
            f"__shared__ uint32_t {allocname}_counters[{ctypedef}::NUM_COUNTERS * {ctypedef}::COUNTER_STRIDE];\n"
            f"{ctypedef} {allocname};",
            cfg,
            state_id,
            node,
        )
        allocation_stream.write(
            f"{allocname}.init_block({allocname}_data, {allocname}_seq, {allocname}_counters, {capacity});",
            cfg,
            state_id,
            node,
        )
        return
    if nodedesc.storage == dtypes.StorageType.GPU_Global:
        fmtargs = {
            "name": allocname,  # TODO: Handle persistent streams
            "allocname": allocname,
            "type": nodedesc.dtype.ctype,
            "is_pow2": sym2cpp(sympy.log(nodedesc.buffer_size, 2).is_Integer),
            "location": f"{cfg.cfg_id}_{state_id}_{dfg.node_id(node)}",
        }

        ctypedef = "dace::GPUStream<{type}, {is_pow2}>".format(**fmtargs)
        codegen._dispatcher.defined_vars.add(allocname, DefinedType.Stream, dtypes.opaque(ctypedef))

        if is_array_stream_view(sdfg, dfg, node):
            edges = dfg.out_edges(node)
            if len(edges) > 1:
                raise NotImplementedError("Cannot handle streams writing to multiple arrays.")

            fmtargs["ptr"] = (
                nodedesc.sink + " + " + cpp_array_expr(sdfg, edges[0].data, with_brackets=False, codegen=codegen)
            )

            # Assuming 1D subset of sink/src
            # sym2cpp(edges[0].data.subset[-1])
            fmtargs["size"] = sym2cpp(nodedesc.buffer_size)

            # (important) Ensure GPU array is allocated before the stream
            datanode = dfg.out_edges(node)[0].dst
            sinkdesc = sdfg.arrays[datanode.data]
            codegen._dispatcher.dispatch_allocate(
                sdfg, cfg, dfg, state_id, datanode, sinkdesc, function_stream, allocation_stream
            )

            function_stream.write(
                "DACE_EXPORTED void __dace_alloc_{location}({type} *ptr, uint32_t size, dace::GPUStream<{type}, {is_pow2}>& result);".format(
                    **fmtargs
                ),
                cfg,
                state_id,
                node,
            )
            globalcode.write(
                """
DACE_EXPORTED void __dace_alloc_{location}({type} *ptr, uint32_t size, dace::GPUStream<{type}, {is_pow2}>& result);
void __dace_alloc_{location}({type} *ptr, uint32_t size, dace::GPUStream<{type}, {is_pow2}>& result) {{
    result = dace::AllocGPUArrayStreamView<{type}, {is_pow2}>(ptr, size);
}}""".format(**fmtargs),
                cfg,
                state_id,
                node,
            )
            declaration_stream.write(
                "dace::GPUStream<{type}, {is_pow2}> {name};".format(**fmtargs), cfg, state_id, node
            )
            allocation_stream.write(
                "__dace_alloc_{location}({ptr}, {size}, {allocname});".format(**fmtargs), cfg, state_id, node
            )
        elif nodedesc._use_gpu_queue:
            # Popped on the device while tasks push: a queue whose every push is visible on its own
            fmtargs["size"] = sym2cpp(nodedesc.buffer_size)
            ctypedef = "dace::GPUQueue<{type}>".format(**fmtargs)
            codegen._dispatcher.defined_vars.add(
                allocname, DefinedType.Stream, dtypes.opaque(ctypedef), allow_shadowing=True
            )
            function_stream.write(
                "DACE_EXPORTED void __dace_alloc_{location}(uint32_t size, dace::GPUQueue<{type}>& result);".format(
                    **fmtargs
                ),
                cfg,
                state_id,
                node,
            )
            globalcode.write(
                """
DACE_EXPORTED void __dace_alloc_{location}(uint32_t size, dace::GPUQueue<{type}>& result);
void __dace_alloc_{location}(uint32_t size, dace::GPUQueue<{type}>& result) {{
    result = dace::AllocGPUQueue<{type}>(size);
}}""".format(**fmtargs),
                cfg,
                state_id,
                node,
            )
            declaration_stream.write("dace::GPUQueue<{type}> {name};".format(**fmtargs), cfg, state_id, node)
            allocation_stream.write(
                "__dace_alloc_{location}({size}, {allocname});".format(**fmtargs), cfg, state_id, node
            )
        else:
            fmtargs["size"] = sym2cpp(nodedesc.buffer_size)

            function_stream.write(
                "DACE_EXPORTED void __dace_alloc_{location}(uint32_t size, dace::GPUStream<{type}, {is_pow2}>& result);".format(
                    **fmtargs
                ),
                cfg,
                state_id,
                node,
            )
            globalcode.write(
                """
DACE_EXPORTED void __dace_alloc_{location}(uint32_t {size}, dace::GPUStream<{type}, {is_pow2}>& result);
void __dace_alloc_{location}(uint32_t {size}, dace::GPUStream<{type}, {is_pow2}>& result) {{
    result = dace::AllocGPUStream<{type}, {is_pow2}>({size});
}}""".format(**fmtargs),
                cfg,
                state_id,
                node,
            )
            declaration_stream.write(
                "dace::GPUStream<{type}, {is_pow2}> {name};".format(**fmtargs), cfg, state_id, node
            )
            allocation_stream.write(
                "__dace_alloc_{location}({size}, {allocname});".format(**fmtargs), cfg, state_id, node
            )


def deallocate_data_stream(
    codegen: TargetCodeGenerator,
    sdfg: SDFG,
    cfg: ControlFlowRegion,
    dfg: StateSubgraphView,
    state_id: int,
    node: nodes.AccessNode,
    nodedesc: dt.Data,
    function_stream: CodeIOStream,
    callsite_stream: CodeIOStream,
) -> None:
    """Free the data stream of ``node``; shared memory ends with its thread block."""
    dataname = ptr(node.data, nodedesc, sdfg, codegen._frame)
    if nodedesc.storage == dtypes.StorageType.GPU_Global:
        if is_array_stream_view(sdfg, dfg, node):
            callsite_stream.write(f"dace::FreeGPUArrayStreamView({dataname});", cfg, state_id, node)
        else:
            callsite_stream.write(f"dace::FreeGPUStream({dataname});", cfg, state_id, node)
