# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""New GPU code generator: emits kernels and their launches for SDFGs whose copies, stream and waits are explicit."""

from dataclasses import replace

import dace
from dace import Memlet, dtypes, registry, symbolic
from dace import data as dt
from dace.codegen import common
from dace.codegen.dispatcher import DefinedType, VariableType
from dace.codegen.exceptions import CodegenError
from dace.codegen.prettycode import CodeIOStream
from dace.codegen.targets import cpp
from dace.codegen.targets.cpp import mangle_dace_state_struct_name, ptr, sym2cpp
from dace.codegen.targets.cuda import (
    CUDACodeGen,
    accumulate_call,
    index_definitions,
    kernel_launch_qualifiers,
    mark_device_queues,
    shared_to_global_1d,
)
from dace.libraries.standard.environments.cuda import CooperativeLaunch
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
from dace.sdfg import SDFG, ScopeSubgraphView, SDFGState, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.scope import is_in_scope
from dace.sdfg.state import ControlFlowRegion, StateSubgraphView
from dace.transformation import gpu_helpers
from dace.transformation.dataflow.add_threadblock_map import product
from dace.transformation.passes.gpu_specialization.gpu_specialization_pipeline import GPUCodegenPreprocessPipeline
from dace.transformation.passes.gpu_specialization.helpers.kernel_accesses import copy_site
from dace.transformation.passes.gpu_specialization.insert_kernel_barriers import InsertKernelBarriers

#: GPU schedules this code generator refuses
UNSUPPORTED_GPU_SCHEDULES = [
    schedule
    for schedule in dtypes.GPU_SCHEDULES
    if schedule not in (*dtypes.GPU_KERNEL_SCHEDULES, dtypes.ScheduleType.GPU_ThreadBlock, dtypes.ScheduleType.GPU_Warp)
]

#: The one stream that runs all GPU work of a program
GPU_STREAM_EXPR = common.gpu_stream_expr(0)


@registry.autoregister_params(name="new_gpu")
class NewGPUCodeGen(CUDACodeGen):
    """Emits what the passes before it made explicit. Arrays, nested SDFGs, tasklets, thread-block maps and the runtime
    code are those of :class:`CUDACodeGen`. Kernels, their launches, warp maps and copies are its own, and it places no
    copy, stream or wait itself."""

    def allocation_stream_expr(self, node: nodes.AccessNode) -> str:
        return GPU_STREAM_EXPR

    def _emits_grid_barrier(self, state: SDFGState, scope_entry: nodes.EntryNode) -> bool:
        return False  # The barriers are nodes

    def preprocess(self, sdfg: SDFG):
        self.create_code_object(sdfg)
        self._frame.statestruct.append("dace::cuda::Context *gpu_context;")
        self._dispatcher._used_targets.add(self)

        for node, _ in sdfg.all_nodes_recursive():
            if not isinstance(node, nodes.MapEntry):
                continue
            schedule = node.map.schedule
            if schedule in UNSUPPORTED_GPU_SCHEDULES:
                raise NotImplementedError(
                    f"The new GPU code generator does not implement {schedule.name} maps ({node.map.label}) yet"
                )
            if schedule == dtypes.ScheduleType.GPU_ThreadBlock:
                # InsertKernelBarriers knows where the threads must wait
                node.map.schedule = schedule.replace(force_syncthreads=False)
        # Streams popped on the device become work queues, which every use must agree on
        mark_device_queues(sdfg)
        GPUCodegenPreprocessPipeline().apply_pass(sdfg, {})
        self.plan_shared_memory(sdfg)

        # Library-node expansion adds new nested SDFGs with new cfg_ids; re-seed
        # the framecode's symbol/constant cache so lookups succeed for them.
        self._frame.resolve_symbols_and_constants(sdfg)

        InsertKernelBarriers().apply_pass(sdfg, {})
        # The barriers are the only library nodes left
        sdfg.expand_library_nodes(recursive=True)

        self._compute_pool_release(sdfg)
        self.pool_released_early = set(self.pool_release)

        self.collect_kernel_arguments(sdfg)
        for kernel_sdfg, state, kernel in gpu_helpers.gpu_kernels(sdfg):
            arguments = self._arglists[kernel]
            # A constant array is declared in the device code, so it is not an argument as well
            for name in arguments.keys() & kernel_sdfg.constants.keys():
                del arguments[name]
            # The stream travels separately
            for edge in dace.sdfg.dynamic_map_inputs(state, kernel):
                desc = kernel_sdfg.arrays[edge.data.data]
                if desc.dtype != dtypes.gpuStream_t:
                    arguments[edge.data.data] = desc

    def generate_scope(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg_scope: ScopeSubgraphView,
        state_id: int,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ):
        scope_entry = dfg_scope.source_nodes()[0]
        schedule = scope_entry.map.schedule
        if not self._in_device_code:
            if schedule not in dtypes.GPU_KERNEL_SCHEDULES:
                raise ValueError(f"The outermost GPU map {scope_entry.map.label} must be a kernel, not {schedule.name}")
            state = cfg.state(state_id)
            scope_exit = dfg_scope.sink_nodes()[0]
            scope_entry_stream = CodeIOStream()
            scope_exit_stream = CodeIOStream()

            instr = self._dispatcher.instrumentation[scope_entry.map.instrument]
            if instr is not None:
                instr.on_scope_entry(
                    sdfg, cfg, state, scope_entry, callsite_stream, scope_entry_stream, self._globalcode
                )
                outer_stream = CodeIOStream()
                instr.on_scope_exit(sdfg, cfg, state, scope_exit, outer_stream, scope_exit_stream, self._globalcode)

            self._dispatcher.defined_vars.enter_scope(scope_entry)

            kernel_spec = KernelSpec(codegen=self, sdfg=sdfg, cfg=cfg, dfg_scope=dfg_scope, state_id=state_id)
            self._grid_dims, self._block_dims = kernel_spec.grid_dims, kernel_spec.block_dims

            self.define_variables_in_kernel_scope(sdfg, kernel_spec)
            kernel_stream = CodeIOStream()
            self._in_device_code = True

            self.generate_kernel(sdfg, cfg, dfg_scope, state_id, kernel_spec, kernel_stream)

            self._localcode.write(scope_entry_stream.getvalue())
            self._localcode.write(kernel_stream.getvalue() + "\n")
            self._localcode.write(scope_exit_stream.getvalue())

            self._in_device_code = False

            self.generate_kernel_launcher(sdfg, cfg, state_id, kernel_spec, function_stream, callsite_stream)
            if schedule == dtypes.ScheduleType.GPU_Persistent:
                self.write_persistent_blocks_function(
                    kernel_spec.kernel_name, scope_entry, kernel_spec.block_dims, cfg, state_id, function_stream
                )

            self._dispatcher.defined_vars.exit_scope(scope_entry)

            if instr is not None:
                callsite_stream.write(outer_stream.getvalue())

            return

        if schedule == dtypes.ScheduleType.GPU_ThreadBlock:
            self.generate_devicelevel_scope(sdfg, cfg, dfg_scope, state_id, function_stream, callsite_stream)
        elif schedule == dtypes.ScheduleType.GPU_Warp:
            self.generate_warp_map(sdfg, cfg, dfg_scope, state_id, function_stream, callsite_stream)
        else:
            raise NotImplementedError(
                f"GPU code generation does not implement the {schedule.name} map {scope_entry.map.label} nested in a "
                "kernel. If lowering could not move it out, give the maps that depend on each other kernels of their own, "
                'or set compiler.cuda.implementation to "old", which synchronizes the grid between them'
            )

    def _reset_shared(self, dataname, nodedesc, cfg, state_id, node, stream) -> None:
        # In a loop, other threads may still read what the last iteration left
        stream.write("__syncthreads();\n")
        super()._reset_shared(dataname, nodedesc, cfg, state_id, node, stream)

    def generate_kernel(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg_scope: ScopeSubgraphView,
        state_id: int,
        kernel: "KernelSpec",
        callsite_stream: CodeIOStream,
    ) -> None:
        """Writes a kernel: its parameters from the block index, and its body."""
        function_stream = self._globalcode
        entry = kernel.kernel_map_entry
        maxnreg, launch_bounds = kernel_launch_qualifiers(entry, kernel.block_dims)
        signature = f"{kernel.kernel_name}({', '.join(kernel.kernel_parameters)})"
        callsite_stream.write(f"__global__ void {maxnreg} {launch_bounds} {signature} {{", cfg, state_id, entry)
        # Device code cannot read a host ``constexpr`` array at file scope
        self._frame.generate_constants(sdfg, callsite_stream)
        self.define_range_inputs(sdfg, cfg, state_id, entry, callsite_stream)

        chiplets, chunk = self._kernel_chiplet_count, self._kernel_chiplet_chunk
        for param, expression in index_definitions("blockIdx", entry.map, kernel.index_types, chiplets, chunk):
            dtype = kernel.index_types[param]
            callsite_stream.write(f"{dtype.ctype} {param} = {expression};", cfg, state_id, entry)
            self._dispatcher.defined_vars.add(param, DefinedType.Scalar, dtype)

        self._frame.allocate_arrays_in_scope(sdfg, cfg, entry, function_stream, callsite_stream)
        conditions = []
        if chiplets > 1:  # Leaves out the blocks that pad the grid
            conditions.append(f"{entry.map.params[-1]} < {sym2cpp(entry.map.range[-1][1] + 1)}")
        self.generate_scope_body(sdfg, cfg, dfg_scope, state_id, conditions, function_stream, callsite_stream)
        callsite_stream.write("}", cfg, state_id, entry)

    def generate_warp_map(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg_scope: ScopeSubgraphView,
        state_id: int,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        """Writes a warp map in a thread-block map: each warp runs one iteration."""
        state = cfg.state(state_id)
        entry = dfg_scope.source_nodes()[0]
        warp_size = common.gpu_warp_size()
        threads = product(self._block_dims)
        # The last parameter varies fastest. Sizes and bounds may be symbolic.
        dimensions = list(zip(entry.map.params, entry.map.range))[::-1]
        bounds = [end + 1 for _, (_, end, _) in dimensions]
        warps = product(bounds)
        check_warp_map(sdfg, state, entry, warps, threads, warp_size)

        id_type = common.gpu_thread_id_type()
        warp = f"ThreadId_{entry.map.label}_{cfg.cfg_id}_{state.block_id}_{state.node_id(entry)}"
        definitions = [(warp, f"({self._get_thread_id()}) / {warp_size}")]
        for i, (param, _) in enumerate(dimensions):
            definitions.append((param, f"(({warp} / ({sym2cpp(product(bounds[:i]))})) % ({sym2cpp(bounds[i])}))"))
        callsite_stream.write("{", cfg, state_id, entry)
        for name, expression in definitions:
            callsite_stream.write(f"{id_type.ctype} {name} = {expression};", cfg, state_id, entry)
            self._dispatcher.defined_vars.add(name, DefinedType.Scalar, id_type)
        self._frame.allocate_arrays_in_scope(sdfg, cfg, entry, function_stream, callsite_stream)

        conditions = [strided_range_guard(param, start, stride) for param, (start, _, stride) in dimensions]
        if warps * warp_size != threads:
            conditions.insert(0, f"{warp} < {sym2cpp(warps)}")
        self.generate_scope_body(sdfg, cfg, dfg_scope, state_id, conditions, function_stream, callsite_stream)
        callsite_stream.write("}", cfg, state_id, entry)

    def generate_scope_body(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg_scope: ScopeSubgraphView,
        state_id: int,
        conditions: list[str],
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        """Writes the content of a scope for the iterations that meet all ``conditions``, of which some may be empty."""
        entry = dfg_scope.source_nodes()[0]
        condition = " && ".join(filter(None, conditions))
        if condition:
            callsite_stream.write(f"if ({condition}) {{", cfg, state_id, entry)
        self._dispatcher.dispatch_subgraph(
            sdfg, cfg, dfg_scope, state_id, function_stream, callsite_stream, skip_entry_node=True
        )
        self._frame.deallocate_arrays_in_scope(sdfg, cfg, entry, function_stream, callsite_stream)
        if condition:
            callsite_stream.write("}", cfg, state_id, entry)

    def define_variables_in_kernel_scope(self, sdfg: SDFG, kernel: "KernelSpec") -> None:
        """Registers the kernel arguments under their device-side names, which the body uses."""
        for name, device_name in kernel.device_names.items():
            if name in sdfg.arrays:
                defined_type, dtype, read_only = self.host_definition(name, sdfg.arrays[name], sdfg)
                read_only = read_only or name in kernel.kernel_constants
                self._dispatcher.defined_vars.add(
                    device_name, defined_type, dtype, allow_shadowing=True, read_only=read_only
                )

    def define_range_inputs(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        state_id: int,
        scope_entry: nodes.MapEntry,
        stream: CodeIOStream,
    ) -> None:
        """Defines the range connectors of a kernel map from the scalars they read, which are parameters of the launcher
        and the kernel. One named like its scalar needs no definition."""
        self._dispatcher.defined_vars.enter_scope(scope_entry)
        for e in dace.sdfg.dynamic_map_inputs(cfg.state(state_id), scope_entry):
            if e.data.data != e.dst_conn and sdfg.arrays[e.data.data].dtype != dtypes.gpuStream_t:
                stream.write(
                    self._cpu_codegen.memlet_definition(
                        sdfg, e.data, False, e.dst_conn, e.dst.in_connectors[e.dst_conn]
                    ),
                    cfg,
                    state_id,
                    scope_entry,
                )
        self._dispatcher.defined_vars.exit_scope(scope_entry)

    def generate_kernel_launcher(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        state_id: int,
        kernel: "KernelSpec",
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        """Writes the host function that launches a kernel, its declaration, and its call."""
        entry, name = kernel.kernel_map_entry, kernel.kernel_name
        signature = f"void __dace_runkernel_{name}({', '.join(kernel.launcher_parameters)})"
        function_stream.write(f"DACE_EXPORTED {signature};\n", cfg, state_id, entry)
        self._localcode.write(f"DACE_EXPORTED {signature};\n{signature}\n{{", cfg, state_id, entry)
        self.define_range_inputs(sdfg, cfg, state_id, entry, self._localcode)
        self.write_kernel_launch(
            name,
            entry,
            kernel.grid_dims,
            kernel.block_dims,
            ["(void *)&" + argument for argument in kernel.kernel_arguments],
            GPU_STREAM_EXPR,
            kernel.synchronizes_grid,
            cfg,
            state_id,
        )
        self._localcode.write("}", cfg, state_id, entry)
        call = f"__dace_runkernel_{name}({', '.join(kernel.launcher_arguments)});\n"
        callsite_stream.write(call, cfg, state_id, entry)

    def copy_memory(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        src_node: nodes.Tasklet | nodes.AccessNode,
        dst_node: nodes.CodeNode | nodes.AccessNode,
        edge: tuple[nodes.Node, str, nodes.Node, str, Memlet],
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ):
        if isinstance(src_node, nodes.AccessNode) and isinstance(dst_node, nodes.AccessNode):
            src, dst, state = src_node.desc(sdfg), dst_node.desc(sdfg), cfg.state(state_id)
            if self._in_device_code:
                if (
                    edge.data.wcr is not None
                    and src.storage == dtypes.StorageType.GPU_Shared
                    and not is_in_scope(
                        sdfg, state, copy_site(state, src_node, dst_node), [dtypes.ScheduleType.GPU_ThreadBlock]
                    )
                ):
                    # Every thread of the block runs block-level code, so the reduction of a shared buffer is split
                    # across the block. A register is one thread's, so its copy is a write of that thread.
                    code = self.block_accumulate_code(sdfg, state, edge, src_node, dst_node)
                    callsite_stream.write(code, cfg, state_id, [src_node, dst_node])
                    return
            elif isinstance(src, dt.Stream) and isinstance(dst, dt.Array) and src.storage in GPU_RESIDENT_STORAGES:
                return  # The queue lies over the array, which already holds the elements
            elif GPU_RESIDENT_STORAGES & {src.storage, dst.storage} and not (
                isinstance(dst, dt.Reference) and edge.dst_conn == "set"  # Assigns a pointer
            ):
                raise CodegenError(
                    f"Copy {src_node} -> {dst_node} involves GPU memory but was not lowered to a "
                    "CopyLibraryNode by InsertExplicitCopies; the CPU fallback would access device "
                    "memory from the host."
                )
        self._cpu_codegen.copy_memory(
            sdfg, cfg, dfg, state_id, src_node, dst_node, edge, function_stream, callsite_stream
        )

    def block_accumulate_code(
        self,
        sdfg: SDFG,
        state: SDFGState,
        edge: MultiConnectorEdge[Memlet],
        src_node: nodes.AccessNode,
        dst_node: nodes.AccessNode,
    ) -> str:
        """A block-level reduction copy through ``dace::SharedToGlobal1D``, without its barrier:
        :class:`InsertKernelBarriers` places one if it is needed.

        :raises NotImplementedError: The copy is not a static 1-D shared-to-global one.
        """
        src, dst = src_node.desc(sdfg), dst_node.desc(sdfg)
        copy_shape, src_strides, dst_strides, src_expr, dst_expr = cpp.memlet_copy_to_absolute_strides(
            self._dispatcher, sdfg, state, edge, src_node, dst_node
        )
        if (
            dst.storage != dtypes.StorageType.GPU_Global
            or len(copy_shape) != 1
            or symbolic.issymbolic(copy_shape[0], sdfg.constants)
        ):
            raise NotImplementedError(
                f"Block-level reduction copy {src_node.data} -> {dst_node.data} ({src.storage} -> {dst.storage}, "
                f"shape {copy_shape}): only a static 1-D GPU_Shared -> GPU_Global one is implemented"
            )
        accumulate, custom = accumulate_call(sdfg, edge.data.wcr, dst.dtype)
        args = [src_expr, sym2cpp(src_strides[0]), dst_expr, sym2cpp(dst_strides[0]), *custom]
        return shared_to_global_1d(dst.dtype, self._block_dims, copy_shape[0], True, accumulate, args)

    def state_dispatch_predicate(self, sdfg, state):
        """Return True iff this codegen should drive code emission for ``state``.

        A state is claimed when it holds a pooled allocation that still needs to be released,
        or when code generation is already inside a device-side kernel.
        """
        return any(state is last for last, _ in self.pool_release.values()) or self._in_device_code

    def generate_state(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        state: SDFGState,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
        generate_state_footer: bool = False,
    ):
        self._frame.generate_state(sdfg, cfg, state, function_stream, callsite_stream, generate_state_footer=False)
        if not self._in_device_code:
            self.release_pooled_arrays(sdfg, state, callsite_stream)
        self.finish_state(sdfg, cfg, state, function_stream, callsite_stream)

    def pool_free_statement(self, ptrname: str) -> str:
        # The kernels of the state may still run, so the release goes to their stream
        return f"DACE_GPU_CHECK({self.backend}FreeAsync({ptrname}, {GPU_STREAM_EXPR}));\n"

    def generate_node(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.Node,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ):
        if type(node) is nodes.MapExit and node.schedule in (
            *dtypes.GPU_KERNEL_SCHEDULES,
            dtypes.ScheduleType.GPU_Warp,
        ):
            return  # Closed with the scope of the map
        super().generate_node(sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream)


class KernelSpec:
    """The name, dimensions and parameters of a kernel and of its host launcher."""

    def __init__(
        self,
        codegen: NewGPUCodeGen,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg_scope: ScopeSubgraphView,
        state_id: int,
    ):
        kernel_map_entry: nodes.MapEntry = dfg_scope.source_nodes()[0]
        kernel_parent_state: SDFGState = cfg.state(state_id)

        self.kernel_map_entry: nodes.MapEntry = kernel_map_entry
        self.kernel_name: str = f"{kernel_map_entry.map.label}_{cfg.cfg_id}_{kernel_parent_state.block_id}_{kernel_parent_state.node_id(kernel_map_entry)}"

        arglist: dict[str, dt.Data] = codegen._arglists[kernel_map_entry]

        kernel_const_data = sdutil.get_constant_data(kernel_map_entry, kernel_parent_state)
        kernel_const_symbols = sdutil.get_constant_symbols(kernel_map_entry, kernel_parent_state)
        # A pointer argument is const only when it is read-only (in kernel_const_data); get_constant_symbols also
        # returns the written data names used in subset expressions
        written_pointers = {
            name
            for name, data in arglist.items()
            if isinstance(data, (dt.Array, dt.View)) and name not in kernel_const_data
        }
        self.kernel_constants: set[str] = (kernel_const_data | kernel_const_symbols) - written_pointers

        # ptr() resolves persistent arrays into __state on the host, and into an argument in device code
        host_names = [ptr(name, data, sdfg, codegen._frame) for name, data in arglist.items()]
        codegen._in_device_code = True
        self.device_names: dict[str, str] = {
            name: ptr(name, data, sdfg, codegen._frame) for name, data in arglist.items()
        }
        codegen._in_device_code = False

        parameters = []
        for name, data in arglist.items():
            argument = VariableType.of_argument(data)
            if name in self.kernel_constants:
                argument = replace(argument, read_only=True)
            elif isinstance(data, dt.Array):
                # Another thread may write it. ``__restrict__`` would let the compiler read it before a barrier.
                argument = replace(argument, restrict=False)
            # The name the kernel body uses. Only a structure member's is an expression (``s->x``)
            parameters.append(argument.declare(name if "." in name else self.device_names[name]))

        codegen.collect_nested_arguments(dfg_scope)
        nested = codegen.extra_nsdfg_args
        self.kernel_parameters = parameters + [argument.declare(name) for argument, name, _ in nested]
        self.kernel_arguments = list(self.device_names.values()) + [name for _, name, _ in nested]
        state_parameter = f"{mangle_dace_state_struct_name(codegen._global_sdfg)} *__state"
        self.launcher_parameters = [state_parameter] + self.kernel_parameters
        self.launcher_arguments = ["__state"] + host_names + [name for _, _, name in nested]

        dimensions = gpu_helpers.kernel_dimensions(
            kernel_map_entry, kernel_parent_state.scope_subgraph(kernel_map_entry)
        )
        self.grid_dims, self.block_dims = dimensions.grid_size, dimensions.block_size
        if kernel_map_entry.map.schedule == dtypes.ScheduleType.GPU_Persistent:
            self.grid_dims = [kernel_map_entry.map.range.size()[0], 1, 1]  # Its map ranges over the blocks
        #: Whether the blocks of the grid wait for each other. Then the device must hold all of them.
        self.synchronizes_grid: bool = any(
            isinstance(node, nodes.Tasklet) and CooperativeLaunch.full_class_path() in node.environments
            for node, _ in kernel_parent_state.scope_subgraph(kernel_map_entry).all_nodes_recursive()
        )
        # Pads the grid if the blocks go to the chiplets in contiguous parts
        self.grid_dims = codegen.distribute_over_chiplets(
            kernel_map_entry,
            kernel_map_entry.map.schedule == dtypes.ScheduleType.GPU_Persistent,
            [],
            self.grid_dims,
            syncs_grid=self.synchronizes_grid,
        )
        self.index_types: dict[str, dtypes.typeclass] = common.gpu_map_index_types(
            sdfg, kernel_parent_state, kernel_map_entry
        )


def check_warp_map(sdfg: SDFG, state: SDFGState, node: nodes.MapEntry, num_warps, num_threads, warp_size: int) -> None:
    """Checks that the whole warps of the thread block run every iteration of a warp map.

    :raises ValueError: The map is outside a thread-block map, or this is not known to hold when the code is generated.
    """
    label = node.map.label
    if not is_in_scope(sdfg, state, node, [dtypes.ScheduleType.GPU_ThreadBlock]):
        raise ValueError(f"GPU_Warp map {label} must be nested within a GPU_ThreadBlock map")
    if len(node.map.params) > 3:
        raise NotImplementedError(f"GPU_Warp map {label} has more than 3 dimensions")
    if (num_threads % warp_size == 0) != True:
        raise ValueError(f"GPU_Warp map {label} needs a block of whole warps of {warp_size} threads, not {num_threads}")
    if (num_warps * warp_size <= num_threads) != True:
        raise ValueError(
            f"GPU_Warp map {label} needs {num_warps} warps of {warp_size} threads, more than {num_threads}"
        )
    for start in node.map.range.min_element():
        if (start >= 0) != True:
            raise ValueError(f"GPU_Warp map {label} starts at {start}, which must not be negative")


def strided_range_guard(var_name: str, start, stride) -> str:
    """Condition selecting the iterations of ``start::stride`` among ``start, start + 1, ...``; empty if all."""
    terms = []
    if start != 0:
        terms.append(f"{var_name} >= {sym2cpp(start)}")
    if stride != 1:
        expr = var_name if start == 0 else f"({var_name} - ({sym2cpp(start)}))"
        terms.append(f"{expr} % ({sym2cpp(stride)}) == 0")
    return " && ".join(terms)
