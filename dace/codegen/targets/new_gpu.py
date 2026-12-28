# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""New GPU code generator: emits kernels, streams, and host glue for GPU SDFGs."""

from typing import TYPE_CHECKING, Any

from ordered_set import OrderedSet

import dace
from dace import Memlet, dtypes, registry, symbolic
from dace import data as dt
from dace.codegen import common
from dace.codegen.codeobject import CodeObject
from dace.codegen.common import update_persistent_desc
from dace.codegen.dispatcher import DefinedType, TargetDispatcher
from dace.codegen.exceptions import CodegenError
from dace.codegen.prettycode import CodeIOStream
from dace.codegen.target import TargetCodeGenerator
from dace.codegen.targets import cpp
from dace.codegen.targets.cpp import mangle_dace_state_struct_name, ptr, sym2cpp
from dace.codegen.targets.cpu import hands_on_unchanged
from dace.codegen.targets.cuda import _DYNAMIC_SHARED_MEMORY_SYMBOL, CUDACodeGen
from dace.codegen.targets.gpu_data_streams import allocate_data_stream, deallocate_data_stream, mark_device_queues
from dace.codegen.targets.new_gpu_helpers.gpu_utils import (
    assigned_stream_expr,
    generate_sync_debug_call,
    host_read_device_copies,
    issues_on_gpu_stream,
    num_gpu_streams,
)
from dace.codegen.targets.new_gpu_helpers.kernel_codegen import (
    GRID_BARRIER_CALLS,
    calls_in_kernel,
    chiplet_count,
    compute_pool_release,
    distribute_over_chiplets,
    dynamic_map_input_args,
    dynamic_shared_memory_request,
    gpu_runtime_code,
    location_condition,
    location_index_exprs,
    plan_shared_memory,
    reset_shared_code,
    split_grid,
    splits_blocks,
    threads_communicate,
)
from dace.codegen.targets.new_gpu_helpers.scope_strategies import (
    KernelScopeGenerator,
    ScopeManager,
    ThreadBlockScopeGenerator,
    WarpScopeGenerator,
)
from dace.config import Config
from dace.frontend import operations
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
from dace.libraries.standard.nodes.sync import SyncScope, sync_code
from dace.sdfg import SDFG, ScopeSubgraphView, SDFGState, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.scope import is_in_scope, scope_contains_scope
from dace.sdfg.state import ControlFlowRegion, StateSubgraphView
from dace.transformation import gpu_helpers
from dace.transformation.passes import gpu_shared_memory
from dace.transformation.passes.gpu_specialization.gpu_specialization_pipeline import GPUCodegenPreprocessPipeline
from dace.transformation.passes.gpu_specialization.insert_block_barriers import InsertBlockBarriers

if TYPE_CHECKING:
    from dace.codegen.targets.cpu import CPUCodeGen
    from dace.codegen.targets.framecode import DaCeCodeGenerator

#: The schedules this code generator emits
NEW_GPU_SCHEDULES = [
    dtypes.ScheduleType.GPU_Device,
    dtypes.ScheduleType.GPU_ThreadBlock,
    dtypes.ScheduleType.GPU_Warp,
]

#: Schedules a pass of ``lower_and_generate_code`` must lower before this code generator runs, with that pass
LOWERED_BEFORE_CODEGEN = {dtypes.ScheduleType.GPU_ThreadBlock_Dynamic: "LowerDynamicThreadBlockMaps"}

#: GPU schedules this code generator refuses
UNSUPPORTED_GPU_SCHEDULES = [
    s for s in dtypes.GPU_SCHEDULES_WITHOUT_CODEGEN + [dtypes.ScheduleType.GPU_Persistent] if s not in NEW_GPU_SCHEDULES
]

#: The stream parameter of a kernel wrapper
KERNEL_STREAM_ARG = "gpu_stream"


def copy_site(state: SDFGState, src_node: nodes.Node, dst_node: nodes.Node) -> nodes.Node:
    """The node whose scope runs a copy: the source, or the destination if it lies inside the scope of the source."""
    return dst_node if scope_contains_scope(state.scope_dict(), src_node, dst_node) else src_node


@registry.autoregister_params(name="new_gpu")
class NewGPUCodeGen(TargetCodeGenerator):
    """New GPU code generator."""

    target_name = "new_gpu"
    title = "CUDA"

    def __init__(self, frame_codegen: "DaCeCodeGenerator", sdfg: SDFG):

        self._frame: DaCeCodeGenerator = frame_codegen
        self._dispatcher: TargetDispatcher = frame_codegen.dispatcher

        self._in_device_code = False
        self._cpu_codegen: CPUCodeGen | None = None

        self.backend: str = common.get_gpu_backend()
        self.language = "cu" if self.backend == "cuda" else "cpp"
        target_type = "" if self.backend == "cuda" else self.backend
        self._codeobject = CodeObject(
            sdfg.name + "_" + "cuda", "", self.language, NewGPUCodeGen, "CUDA", target_type=target_type
        )

        self._localcode = CodeIOStream()
        self._globalcode = CodeIOStream()
        self._initcode = CodeIOStream()
        self._exitcode = CodeIOStream()

        self._global_sdfg: SDFG = sdfg

        self.pool_release: dict[tuple[SDFG, str], tuple[SDFGState, set[nodes.Node]]] = {}
        # Every pooled array released early, which the end of its lifetime must not free again
        self.pool_released_early: set[tuple[SDFG, str]] = OrderedSet()
        self.has_pool = False
        # Read by the CPU codegen of a calling codegen; this one passes no extra nested-SDFG arguments
        self.extra_nsdfg_args: list[tuple[str, str, str]] = []

        self._cpu_codegen = self._dispatcher.get_generic_node_dispatcher()
        # Unsupported and must-be-lowered schedules are dispatched here too, so they are refused by name
        self._dispatcher.register_map_dispatcher(
            NEW_GPU_SCHEDULES + UNSUPPORTED_GPU_SCHEDULES + list(LOWERED_BEFORE_CODEGEN), self
        )
        self._dispatcher.register_node_dispatcher(self, self.node_dispatch_predicate)
        self._dispatcher.register_state_dispatcher(self, self.state_dispatch_predicate)

        gpu_storage = dtypes.GPU_KERNEL_ACCESSIBLE_STORAGES
        self._dispatcher.register_array_dispatcher(gpu_storage, self)
        self._dispatcher.register_array_dispatcher(dtypes.StorageType.CPU_Pinned, self)
        for storage in gpu_storage:
            for other_storage in dtypes.StorageType:
                self._dispatcher.register_copy_dispatcher(storage, other_storage, None, self)
                self._dispatcher.register_copy_dispatcher(other_storage, storage, None, self)

        self._current_kernel_spec: KernelSpec | None = None
        self._num_gpu_streams: int = 0
        self._kernel_dimensions_map: dict[nodes.MapEntry, tuple[list, list]] = {}
        self._kernel_arglists: dict[nodes.MapEntry, dict[str, dt.Data]] = {}

        # Device-to-host copies already synchronized, keyed by (cfg id, state id, destination node).
        self._synchronized_d2h: set[tuple[int, int, nodes.AccessNode]] = OrderedSet()

    def preprocess(self, sdfg: SDFG):
        """Prepare the SDFG for GPU code generation.

        All SDFG-level transformation lives in :class:`GPUCodegenPreprocessPipeline`;
        this method only does framecode-target bookkeeping (statestruct entry, cache
        rebuild, stream manager, pool-release, per-kernel arglists).
        """
        self._frame.statestruct.append("dace::cuda::Context *gpu_context;")
        self._dispatcher._used_targets.add(self)

        for node, _ in sdfg.all_nodes_recursive():
            if not isinstance(node, nodes.MapEntry):
                continue
            schedule = node.map.schedule
            if schedule in LOWERED_BEFORE_CODEGEN:
                raise NotImplementedError(
                    f"Map {node.map.label} still has schedule {schedule.name}: {LOWERED_BEFORE_CODEGEN[schedule]} must "
                    "lower it before GPU code generation"
                )
            if schedule in UNSUPPORTED_GPU_SCHEDULES:
                raise NotImplementedError(
                    f"The new GPU code generator does not implement {schedule.name} maps ({node.map.label}) yet"
                )
        # Streams popped on the device become work queues, which every use must agree on
        mark_device_queues(sdfg)
        pipeline_results: dict[str, Any] = {}
        GPUCodegenPreprocessPipeline().apply_pass(sdfg, pipeline_results)
        self._globalcode.write(plan_shared_memory(sdfg))

        self._kernel_dimensions_map = pipeline_results.get("AddThreadBlockMaps") or {}

        # Library-node expansion adds new nested SDFGs with new cfg_ids; re-seed
        # the framecode's symbol/constant cache so lookups succeed for them.
        self._frame.resolve_symbols_and_constants(sdfg)

        # Streams are read off ``Node.gpu_stream_id``, so a deserialized SDFG needs no re-scheduling.
        self._num_gpu_streams = num_gpu_streams(sdfg)

        InsertBlockBarriers().apply_pass(sdfg, {})
        # Its barriers come after the pipeline expanded the library nodes
        sdfg.expand_library_nodes(recursive=True)

        if compute_pool_release(sdfg, self.pool_release):
            self.has_pool = True
        self.pool_released_early = OrderedSet(self.pool_release)

        shared_transients = {}
        for state, node, defined_syms in sdutil.traverse_sdfg_with_defined_symbols(sdfg, recursive=True):
            if isinstance(node, nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.GPU_Device:
                if state.parent not in shared_transients:
                    shared_transients[state.parent] = state.parent.shared_transients()
                # A constant array is declared in the device code, so it is not an argument as well
                constants = state.sdfg.constants
                arglist = state.scope_subgraph(node).arglist(defined_syms, shared_transients[state.parent])
                self._kernel_arglists[node] = {name: desc for name, desc in arglist.items() if name not in constants}
                self._kernel_arglists[node].update(dynamic_map_input_args(state, node))

    @property
    def has_initializer(self) -> bool:
        return True

    @property
    def has_finalizer(self) -> bool:
        return True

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
            if schedule != dtypes.ScheduleType.GPU_Device:
                raise ValueError(f"The outermost GPU map {scope_entry.map.label} must be a GPU_Device map")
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

            kernel_spec = KernelSpec(cudaCodeGen=self, sdfg=sdfg, cfg=cfg, dfg_scope=dfg_scope, state_id=state_id)
            self._current_kernel_spec = kernel_spec

            self.define_variables_in_kernel_scope(sdfg, self._dispatcher)
            self.synchronize_host_reads(cfg, state_id, scope_entry, callsite_stream, launch_arguments=True)
            self.declare_and_invoke_kernel_wrapper(sdfg, cfg, dfg_scope, state_id, function_stream, callsite_stream)

            kernel_stream = CodeIOStream()
            kernel_function_stream = self._globalcode

            self._in_device_code = True

            KernelScopeGenerator(codegen=self).generate(
                sdfg, cfg, dfg_scope, state_id, kernel_function_stream, kernel_stream
            )

            self._localcode.write(scope_entry_stream.getvalue())
            self._localcode.write(kernel_stream.getvalue() + "\n")
            self._localcode.write(scope_exit_stream.getvalue())

            self._in_device_code = False

            self.generate_kernel_wrapper(sdfg, cfg, dfg_scope, state_id, function_stream, callsite_stream)

            self._dispatcher.defined_vars.exit_scope(scope_entry)

            if instr is not None:
                callsite_stream.write(outer_stream.getvalue())

            return

        for strategy in (ThreadBlockScopeGenerator, WarpScopeGenerator):
            if strategy.SCHEDULE == schedule:
                strategy(codegen=self).generate(sdfg, cfg, dfg_scope, state_id, function_stream, callsite_stream)
                return
        if schedule == dtypes.ScheduleType.GPU_Device:
            raise NotImplementedError(
                f"GPU_Device map {scope_entry.map.label} is nested in a kernel: LowerNestedGPUDeviceMaps must "
                "lower it before GPU code generation"
            )
        raise NotImplementedError(
            f"GPU code generation does not implement {schedule.name} maps nested in a kernel ({scope_entry.map.label})"
        )

    def define_variables_in_kernel_scope(self, sdfg: SDFG, dispatcher: TargetDispatcher):
        """Register every kernel argument in the dispatcher under its device-side pointer name.

        Persistent/external data that lives in ``__state`` cannot be referenced directly from
        device code -- it is passed as a kernel argument, and the dispatcher needs to resolve
        accesses through the device pointer.  Constants pick up a ``const`` ctype qualifier.
        """
        kernel_spec: KernelSpec = self._current_kernel_spec
        kernel_constants: set[str] = kernel_spec.kernel_constants
        kernel_arglist: dict[str, dt.Data] = kernel_spec.arglist

        restore_in_device_code = self._in_device_code
        for name, data_desc in kernel_arglist.items():
            if not name in sdfg.arrays:
                continue

            data_desc = sdfg.arrays[name]
            self._in_device_code = False
            host_ptrname = cpp.ptr(name, data_desc, sdfg, self._frame)

            is_global: bool = data_desc.lifetime.outlives_sdfg
            defined_type, ctype = dispatcher.defined_vars.get(host_ptrname, is_global=is_global)

            self._in_device_code = True
            device_ptrname = cpp.ptr(name, data_desc, sdfg, self._frame)

            if name in kernel_constants and "const " not in ctype:
                ctype = f"const {ctype}"

            dispatcher.defined_vars.add(device_ptrname, defined_type, ctype, allow_shadowing=True)

        self._in_device_code = restore_in_device_code

    def declare_and_invoke_kernel_wrapper(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg_scope: ScopeSubgraphView,
        state_id: int,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ):

        scope_entry = dfg_scope.source_nodes()[0]

        kernel_spec: KernelSpec = self._current_kernel_spec
        kernel_name = kernel_spec.kernel_name
        kernel_wrapper_args_as_input = kernel_spec.kernel_wrapper_args_as_input
        kernel_wrapper_args_typed = kernel_spec.kernel_wrapper_args_typed

        function_stream.write(
            "DACE_EXPORTED void __dace_runkernel_%s(%s);\n" % (kernel_name, ", ".join(kernel_wrapper_args_typed)),
            cfg,
            state_id,
            scope_entry,
        )

        # Wrap the invocation in a block so dynamic-input local declarations don't leak.
        state = cfg.state(state_id)
        has_dyn_inputs = dace.sdfg.has_dynamic_map_inputs(state, scope_entry)
        if has_dyn_inputs:
            callsite_stream.write("{", cfg, state_id, scope_entry)

        self.define_range_inputs(sdfg, cfg, state_id, scope_entry, callsite_stream, at_call_site=True)

        callsite_stream.write(
            "__dace_runkernel_%s(%s);\n" % (kernel_name, ", ".join(kernel_wrapper_args_as_input)),
            cfg,
            state_id,
            scope_entry,
        )

        if has_dyn_inputs:
            callsite_stream.write("}", cfg, state_id, scope_entry)

    def define_range_inputs(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        state_id: int,
        scope_entry: nodes.MapEntry,
        stream: CodeIOStream,
        at_call_site: bool = False,
    ) -> None:
        """Defines the range connectors of a kernel map from the scalars they read, which are parameters of the launcher
        and the kernel. One named like its scalar needs no definition, and the stream only one at the call site."""
        self._dispatcher.defined_vars.enter_scope(scope_entry)
        for e in dace.sdfg.dynamic_map_inputs(cfg.state(state_id), scope_entry):
            is_stream = sdfg.arrays[e.data.data].dtype == dtypes.gpuStream_t
            if e.data.data != e.dst_conn and (at_call_site or not is_stream):
                stream.write(
                    self._cpu_codegen.memlet_definition(
                        sdfg, e.data, False, e.dst_conn, e.dst.in_connectors[e.dst_conn]
                    ),
                    cfg,
                    state_id,
                    scope_entry,
                )
        self._dispatcher.defined_vars.exit_scope(scope_entry)

    def generate_kernel_wrapper(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg_scope: ScopeSubgraphView,
        state_id: int,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ):

        scope_entry = dfg_scope.source_nodes()[0]

        kernel_spec: KernelSpec = self._current_kernel_spec
        kernel_name = kernel_spec.kernel_name
        kernel_args_as_input = kernel_spec.args_as_input
        kernel_launch_args_typed = kernel_spec.kernel_wrapper_args_typed

        grid_dims = kernel_spec.grid_dims
        block_dims = kernel_spec.block_dims
        gdims = ", ".join(sym2cpp(grid_dims))
        bdims = ", ".join(sym2cpp(block_dims))

        self._localcode.write(
            f"""
            DACE_EXPORTED void __dace_runkernel_{kernel_name}({", ".join(kernel_launch_args_typed)});
            void __dace_runkernel_{kernel_name}({", ".join(kernel_launch_args_typed)})
            """,
            cfg,
            state_id,
            scope_entry,
        )

        self._localcode.write("{", cfg, state_id, scope_entry)

        self.define_range_inputs(sdfg, cfg, state_id, scope_entry, self._localcode)

        # Skips the launch of a grid not statically non-empty when it is empty at runtime
        single_dimchecks = [f"(({sym2cpp(gdim)}) <= 0)" for gdim in grid_dims if (gdim > 0) != True]

        dimcheck = " || ".join(single_dimchecks)

        if dimcheck:
            emptygrid_warning = ""
            if Config.get("debugprint") == "verbose" or Config.get_bool("compiler", "cuda", "syncdebug"):
                emptygrid_warning = (
                    f'printf("Warning: Skipping launching kernel \\"{kernel_name}\\" due to an empty grid.\\n");'
                )

            self._localcode.write(
                f"""
                    if ({dimcheck}) {{
                        {emptygrid_warning}
                        return;
                    }}""",
                cfg,
                state_id,
                scope_entry,
            )

        # The bytes of dynamic shared memory the kernel uses (see ``gpu_shared_memory.PlanSharedMemory``)
        dynsmem_size = scope_entry._cuda_dynamic_shared_memory
        if kernel_spec.split_blocks:
            code, gdims = split_grid(grid_dims, block_dims)
            self._localcode.write(code, cfg, state_id, scope_entry)
        self._localcode.write(
            dynamic_shared_memory_request(kernel_name, scope_entry._cuda_static_shared_memory, dynsmem_size),
            cfg,
            state_id,
            scope_entry,
        )
        # A grid barrier needs every block resident at once, which only a cooperative launch guarantees
        launch = "LaunchCooperativeKernel" if kernel_spec.synchronizes_grid else "LaunchKernel"
        kargs = ", ".join(["(void *)&" + arg for arg in kernel_args_as_input])
        self._localcode.write(
            f"""
            void  *{kernel_name}_args[] = {{ {kargs} }};
            gpuError_t __err = {self.backend}{launch}((void*){kernel_name}, dim3({gdims}), dim3({bdims}), {kernel_name}_args, {sym2cpp(dynsmem_size)}, {KERNEL_STREAM_ARG});
            """,
            cfg,
            state_id,
            scope_entry,
        )

        self._localcode.write(f'DACE_KERNEL_LAUNCH_CHECK(__err, "{kernel_name}", {gdims}, {bdims});\n')
        self._localcode.write(generate_sync_debug_call())

        self._localcode.write("}", cfg, state_id, scope_entry)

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
        if hands_on_unchanged(dfg, src_node, dst_node, edge):
            return
        # Setting a reference assigns a pointer
        sets_reference = (
            isinstance(dst_node, nodes.AccessNode)
            and isinstance(dst_node.desc(sdfg), dt.Reference)
            and edge.dst_conn == "set"
        )
        # Supports device-side copies only: InsertExplicitCopies turns host-side GPU copies into CopyLibraryNodes
        if (
            not self._in_device_code
            and not sets_reference
            and isinstance(src_node, nodes.AccessNode)
            and isinstance(dst_node, nodes.AccessNode)
            and GPU_RESIDENT_STORAGES & {sdfg.arrays[src_node.data].storage, sdfg.arrays[dst_node.data].storage}
        ):
            raise CodegenError(
                f"Copy {src_node} -> {dst_node} involves GPU memory but was not lowered to a "
                "CopyLibraryNode by InsertExplicitCopies; the CPU fallback would access device "
                "memory from the host."
            )
        if (
            self._in_device_code
            and edge.data.wcr is not None
            and isinstance(src_node, nodes.AccessNode)
            and isinstance(dst_node, nodes.AccessNode)
            and src_node.desc(sdfg).storage == dtypes.StorageType.GPU_Shared
            and not is_in_scope(
                sdfg,
                cfg.state(state_id),
                copy_site(cfg.state(state_id), src_node, dst_node),
                [dtypes.ScheduleType.GPU_ThreadBlock],
            )
        ):
            # Every thread of the block runs block-level code, so the reduction of a shared buffer is split across
            # the block. A per-thread (register) source is a thread-level write, as everywhere else.
            code = self.block_accumulate_code(sdfg, cfg.state(state_id), edge, src_node, dst_node)
            callsite_stream.write(code, cfg, state_id, [src_node, dst_node])
            return
        self._cpu_codegen.copy_memory(sdfg, cfg, dfg, state_id, src_node, dst_node, edge, None, callsite_stream)

    def block_accumulate_code(
        self,
        sdfg: SDFG,
        state: SDFGState,
        edge: MultiConnectorEdge[Memlet],
        src_node: nodes.AccessNode,
        dst_node: nodes.AccessNode,
    ) -> str:
        """A block-level reduction copy through ``dace::SharedToGlobal1D``.

        :raises NotImplementedError: The copy is not a static 1-D shared-to-global one.
        """
        src, dst = src_node.desc(sdfg), dst_node.desc(sdfg)
        copy_shape, src_strides, dst_strides, src_expr, dst_expr = cpp.memlet_copy_to_absolute_strides(
            self._dispatcher, sdfg, state, edge, src_node, dst_node
        )
        if (
            src.storage != dtypes.StorageType.GPU_Shared
            or dst.storage != dtypes.StorageType.GPU_Global
            or len(copy_shape) != 1
            or symbolic.issymbolic(copy_shape[0], sdfg.constants)
        ):
            raise NotImplementedError(
                f"Block-level reduction copy {src_node.data} -> {dst_node.data} ({src.storage} -> {dst.storage}, "
                f"shape {copy_shape}): only a static 1-D GPU_Shared -> GPU_Global one is implemented"
            )
        redtype = operations.detect_reduction_type(edge.data.wcr)
        if redtype == dtypes.ReductionType.Custom:
            accum, custom = "::template Accum", [cpp.unparse_cr(sdfg, edge.data.wcr, dst.dtype)]
        else:
            accum, custom = f"::template Accum<dace::ReductionType::{redtype.name}>", []
        bdims = ", ".join(sym2cpp(b) for b in self._current_kernel_spec.block_dims)
        args = ", ".join([src_expr, sym2cpp(src_strides[0]), dst_expr, sym2cpp(dst_strides[0])] + custom)
        return f"dace::SharedToGlobal1D<{dst.dtype.ctype}, {bdims}, {sym2cpp(copy_shape[0])}, false>{accum}({args});"

    def synchronize_host_reads(
        self,
        cfg: ControlFlowRegion,
        state_id: int,
        consumer: nodes.Node,
        callsite_stream: CodeIOStream,
        launch_arguments: bool = False,
    ) -> None:
        """Block the host on the copy stream before ``consumer`` reads a device-to-host copy.

        Emitted lazily at the first host consumer instead of at the copy, and only once per
        destination: the copy is asynchronous, so the first host read of its destination has to wait
        for it, and everything after that read is ordered by the host's own program order.
        ``launch_arguments`` marks a kernel launch, which reads scalars on the host to pack them into
        the argument list by value; its pointer arguments stay on the stream and need no sync.
        """
        state = cfg.state(state_id)
        for destination, producer in host_read_device_copies(state, consumer):
            if launch_arguments:
                if not isinstance(state.sdfg.arrays[destination.data], dt.Scalar):
                    continue
            elif issues_on_gpu_stream(consumer) and consumer.gpu_stream_id == producer.gpu_stream_id:
                continue  # Consumer issues on the copy's stream, which already orders the two.
            key = (cfg.cfg_id, state_id, destination)
            if key in self._synchronized_d2h:
                continue
            self._synchronized_d2h.add(key)
            gpu_stream = assigned_stream_expr(producer)
            callsite_stream.write(
                sync_code(SyncScope.STREAM, self.backend, stream=gpu_stream) + "\n", cfg, state_id, consumer
            )

    def reads_unsynchronized_device_copy(self, state: SDFGState, node: nodes.Node) -> bool:
        """Whether ``node`` is a host node whose first read of a device-to-host copy is still unsynced."""
        if not isinstance(node, (nodes.Tasklet, nodes.NestedSDFG)):
            return False
        cfg_id = state.parent_graph.cfg_id
        state_id = state.parent_graph.node_id(state)
        for destination, producer in host_read_device_copies(state, node):
            if issues_on_gpu_stream(node) and node.gpu_stream_id == producer.gpu_stream_id:
                continue
            if (cfg_id, state_id, destination) not in self._synchronized_d2h:
                return True
        return False

    def state_dispatch_predicate(self, sdfg, state):
        """Return True iff this codegen should drive code emission for ``state``.

        A state is claimed when it holds a pooled allocation that still needs to be released,
        or when code generation is already inside a device-side kernel.
        """
        return any(s is state for s, _ in self.pool_release.values()) or self._in_device_code

    def node_dispatch_predicate(self, sdfg, state, node):
        """Return True iff ``node`` should be emitted by this codegen.

        Claimed nodes are those carrying a GPU schedule served by this backend, plus every
        node encountered while already emitting device code.
        """
        schedule = node.schedule if isinstance(node, (nodes.EntryNode, nodes.ExitNode, nodes.LibraryNode)) else None
        if schedule in NEW_GPU_SCHEDULES:
            return True
        if self._in_device_code:
            return True
        # Host node reading a device-to-host copy: claimed to place the copy's synchronization
        # right before it, then generated by the CPU codegen as usual.
        return self.reads_unsynchronized_device_copy(state, node)

    def generate_state(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        state: SDFGState,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
        generate_state_footer: bool = False,
    ):

        self._frame.generate_state(sdfg, cfg, state, function_stream, callsite_stream)

        # Release the pooled arrays this state uses last. Its kernels may still run, so the release goes to the stream.
        if not self._in_device_code:
            handled_keys = OrderedSet()
            backend = self.backend
            for (pool_sdfg, name), (pool_state, _) in self.pool_release.items():
                if (pool_sdfg is not sdfg) or (pool_state is not state):
                    continue

                data_descriptor = pool_sdfg.arrays[name]
                ptrname = ptr(name, data_descriptor, pool_sdfg, self._frame)

                if isinstance(data_descriptor, dt.Array) and data_descriptor.start_offset != 0:
                    ptrname = f"({ptrname} - {sym2cpp(data_descriptor.start_offset)})"

                user = next(node for node in state.data_nodes() if node.data == name)
                callsite_stream.write(
                    f"DACE_GPU_CHECK({backend}FreeAsync({ptrname}, {assigned_stream_expr(user)}));\n", pool_sdfg
                )
                callsite_stream.write(generate_sync_debug_call())

                handled_keys.add((pool_sdfg, name))

            # Removed after the iteration over the dict
            for key in handled_keys:
                del self.pool_release[key]

        for instr in self._frame._dispatcher.instrumentation.values():
            if instr is not None:
                instr.on_state_end(sdfg, cfg, state, callsite_stream, function_stream)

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

        if not self._in_device_code:
            self.synchronize_host_reads(cfg, state_id, node, callsite_stream)

        # Exact type, not isinstance: subclasses (e.g. RTLTasklet) belong to the CPU codegen. Host
        # nodes reach this dispatch only for their synchronization and are generated by the CPU one.
        if type(node) is nodes.NestedSDFG and self._in_device_code:
            self._generate_NestedSDFG(sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream)
        elif type(node) is nodes.Tasklet and self._in_device_code:
            self._generate_Tasklet(sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream)
        elif type(node) is nodes.MapExit and node.schedule in NEW_GPU_SCHEDULES:
            # A GPU MapExit is closed by the kernel's scope manager; suppress the CPU fallback.
            return
        elif isinstance(node, nodes.LibraryNode) and self._in_device_code:
            raise NotImplementedError(
                f"Library node {node.label} ({type(node).__name__}) in a kernel is not expanded: "
                "GPUCodegenPreprocessPipeline's ExpandLibraryNodes must expand it before GPU code generation"
            )
        else:
            self._cpu_codegen.generate_node(sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream)

    def runs_on_whole_warps(self, scope_entry: nodes.EntryNode) -> bool:
        return scope_entry in self._current_kernel_spec.whole_warp_maps

    def generate_nsdfg_header(self, sdfg, cfg, state, state_id, node, memlet_references, sdfg_label):
        # As the kernel's own parameters: another thread may write global memory that this function reads
        may_alias = ()
        if self._in_device_code and self._current_kernel_spec.threads_communicate:
            may_alias = OrderedSet(
                name
                for name, desc in node.sdfg.arrays.items()
                if desc.storage not in (dtypes.StorageType.GPU_Shared, dtypes.StorageType.Register)
            )
        return "DACE_DFI " + self._cpu_codegen.generate_nsdfg_header(
            sdfg,
            cfg,
            state,
            state_id,
            node,
            memlet_references,
            sdfg_label,
            state_struct=False,
            may_alias=may_alias,
        )

    def generate_nsdfg_call(self, sdfg, cfg, state, node, memlet_references, sdfg_label):
        return self._cpu_codegen.generate_nsdfg_call(
            sdfg, cfg, state, node, memlet_references, sdfg_label, state_struct=False
        )

    def generate_nsdfg_arguments(self, sdfg, cfg, dfg, state, node):
        return self._cpu_codegen.generate_nsdfg_arguments(sdfg, cfg, dfg, state, node)

    def _generate_NestedSDFG(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.NestedSDFG,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ):
        old_codegen = self._cpu_codegen.calling_codegen
        self._cpu_codegen.calling_codegen = self

        dispatcher: TargetDispatcher = self._dispatcher
        dispatcher.defined_vars.enter_scope(node)

        self._cpu_codegen._generate_NestedSDFG(sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream)

        dispatcher.defined_vars.exit_scope(node)

        self._cpu_codegen.calling_codegen = old_codegen

    def _generate_Tasklet(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.Tasklet,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ):

        tasklet: nodes.Tasklet = node
        with ScopeManager(cfg, dfg, state_id, callsite_stream, brackets_on_enter=False) as scope_manager:
            # ``location`` guards run the tasklet on a specific slice of threads/warps/blocks.
            for name, index_expr in location_index_exprs(self._current_kernel_spec.block_dims):
                if name in tasklet.location:
                    scope_manager.open(condition=location_condition(name, index_expr, tasklet.location[name]))

            old_codegen = self._cpu_codegen.calling_codegen
            self._cpu_codegen.calling_codegen = self
            self._cpu_codegen._generate_Tasklet(sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream)
            self._cpu_codegen.calling_codegen = old_codegen

    def declare_array(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.AccessNode,
        nodedesc: dt.Data,
        function_stream: CodeIOStream,
        declaration_stream: CodeIOStream,
    ):

        ptrname = ptr(node.data, nodedesc, sdfg, self._frame)
        fsymbols = self._frame.symbols_and_constants(sdfg)

        # ``dfg`` is None iff ``nodedesc`` is non-free-symbol dependent (see
        # DaCeCodeGenerator.determine_allocation_lifetime); skip the
        # ``is_nonfree_sym_dependent`` check when dfg is None and ``nodedesc`` is a View.
        if dfg and not sdutil.is_nonfree_sym_dependent(node, nodedesc, dfg, fsymbols):
            raise NotImplementedError(
                "declare_array is only for variables that require separate declaration and allocation."
            )

        dynamic_shared = gpu_shared_memory.is_dynamic_shared_memory_buffer(nodedesc)
        if nodedesc.storage == dtypes.StorageType.GPU_Shared and not dynamic_shared:
            raise NotImplementedError(
                f'Shared memory container "{node.data}" is placed in static shared memory, '
                "which requires a size known before the kernel starts"
            )

        if nodedesc.storage == dtypes.StorageType.Register:
            raise ValueError("Dynamic allocation of registers is not allowed")

        if (
            nodedesc.storage not in {dtypes.StorageType.GPU_Global, dtypes.StorageType.CPU_Pinned}
            and not dynamic_shared
        ):
            raise NotImplementedError(f"CUDA: Unimplemented storage type {nodedesc.storage.name}.")

        if self._dispatcher.declared_arrays.has(ptrname):
            return

        dataname = node.data
        array_ctype = f"{nodedesc.dtype.ctype} *"
        declaration_stream.write(f"{array_ctype} {dataname};\n", cfg, state_id, node)
        self._dispatcher.declared_arrays.add(dataname, DefinedType.Pointer, array_ctype)

    def allocate_array(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.AccessNode,
        nodedesc: dt.Data,
        function_stream: CodeIOStream,
        declaration_stream: CodeIOStream,
        allocation_stream: CodeIOStream,
    ):
        """Declare and allocate a data container, dispatching on its storage type.

        Views and references fall through to the CPU codegen.  The actual allocation for
        GPU/CPU-pinned/shared arrays is delegated to ``_prepare_<storage>_array``.
        """
        dataname = ptr(node.data, nodedesc, sdfg, self._frame)

        if self._dispatcher.defined_vars.has(dataname):
            return

        if isinstance(nodedesc, dace.data.Stream):
            return allocate_data_stream(
                self,
                self._globalcode,
                sdfg,
                cfg,
                dfg,
                state_id,
                node,
                nodedesc,
                function_stream,
                declaration_stream,
                allocation_stream,
            )

        elif isinstance(nodedesc, dace.data.View):
            self._cpu_codegen.allocate_view(
                sdfg, cfg, dfg, state_id, node, function_stream, declaration_stream, allocation_stream
            )
            if node.setzero and nodedesc.storage == dtypes.StorageType.GPU_Shared:
                # A container placed in dynamic shared memory is a view, zeroed where it is allocated
                allocation_stream.write(
                    reset_shared_code(dataname, nodedesc, self._current_kernel_spec.block_dims), cfg, state_id, node
                )
            return
        elif isinstance(nodedesc, dace.data.Reference):
            return self._cpu_codegen.allocate_reference(
                sdfg, cfg, dfg, state_id, node, function_stream, declaration_stream, allocation_stream
            )

        if nodedesc.lifetime.outlives_call:
            nodedesc = update_persistent_desc(nodedesc, sdfg)

        # gpuStream_t handles are materialised by the GPU stream manager, not here.
        if nodedesc.dtype == dtypes.gpuStream_t:
            return

        if nodedesc.storage == dtypes.StorageType.GPU_Global:
            self.prepare_GPU_Global_array(
                sdfg, cfg, dfg, state_id, node, nodedesc, function_stream, declaration_stream, allocation_stream
            )
        elif nodedesc.storage == dtypes.StorageType.CPU_Pinned:
            self.prepare_CPU_Pinned_array(
                sdfg, cfg, dfg, state_id, node, nodedesc, function_stream, declaration_stream, allocation_stream
            )
        elif nodedesc.storage == dtypes.StorageType.GPU_Shared:
            self.prepare_GPU_Shared_array(
                sdfg, cfg, dfg, state_id, node, nodedesc, function_stream, declaration_stream, allocation_stream
            )
        else:
            raise NotImplementedError(f"CUDA: Unimplemented storage type {nodedesc.storage}")

    def declare_pointer_if_needed(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        state_id: int,
        node: nodes.AccessNode,
        nodedesc: dt.Data,
        declaration_stream: CodeIOStream,
    ) -> str:
        """Emit ``T* {name};`` once and register the host pointer in ``defined_vars``.

        Hoist the binding above ``SDFGState`` scopes (which are popped between
        states) so a Scope-lifetime transient declared at SDFG scope and
        allocated at first-state scope stays visible to the consuming state.
        Stay at the current scope when it is already an ``SDFG`` (nested SDFG
        codegen) -- its ``can_access_parent=False`` blocks the outer frame.
        """
        dataname = ptr(node.data, nodedesc, sdfg, self._frame)
        array_ctype = f"{nodedesc.dtype.ctype} *"
        if not self._dispatcher.declared_arrays.has(dataname):
            declaration_stream.write(f"{array_ctype} {dataname};\n", cfg, state_id, node)
        if not self._dispatcher.defined_vars.has(dataname):
            topmost_parent, _, _ = self._dispatcher.defined_vars._scopes[-1]
            ancestor = 1 if isinstance(topmost_parent, SDFGState) else 0
            self._dispatcher.defined_vars.add(dataname, DefinedType.Pointer, array_ctype, ancestor=ancestor)
        return dataname

    def prepare_GPU_Global_array(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.AccessNode,
        nodedesc: dt.Data,
        function_stream: CodeIOStream,
        declaration_stream: CodeIOStream,
        allocation_stream: CodeIOStream,
    ):
        dataname = self.declare_pointer_if_needed(sdfg, cfg, state_id, node, nodedesc, declaration_stream)
        arrsize_malloc = f"{sym2cpp(nodedesc.total_size)} * sizeof({nodedesc.dtype.ctype})"

        if nodedesc.pool:
            gpu_stream = assigned_stream_expr(node)
            allocation_stream.write(
                f"DACE_GPU_CHECK({self.backend}MallocAsync((void**)&{dataname}, {arrsize_malloc}, {gpu_stream}));\n",
                cfg,
                state_id,
                node,
            )
            allocation_stream.write(generate_sync_debug_call())
        else:
            allocation_stream.write(
                f"DACE_GPU_CHECK({self.backend}Malloc((void**)&{dataname}, {arrsize_malloc}));\n", cfg, state_id, node
            )

        if node.setzero:
            # On the stream of the kernels: the default stream does not order it before them
            allocation_stream.write(
                f"DACE_GPU_CHECK({self.backend}MemsetAsync({dataname}, 0, {arrsize_malloc}, "
                f"{assigned_stream_expr(node)}));\n",
                cfg,
                state_id,
                node,
            )
        if isinstance(nodedesc, dt.Array) and nodedesc.start_offset != 0:
            allocation_stream.write(f"{dataname} += {sym2cpp(nodedesc.start_offset)};\n", cfg, state_id, node)

    def prepare_CPU_Pinned_array(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.AccessNode,
        nodedesc: dt.Data,
        function_stream: CodeIOStream,
        declaration_stream: CodeIOStream,
        allocation_stream: CodeIOStream,
    ):
        dataname = self.declare_pointer_if_needed(sdfg, cfg, state_id, node, nodedesc, declaration_stream)
        arrsize_malloc = f"{sym2cpp(nodedesc.total_size)} * sizeof({nodedesc.dtype.ctype})"

        allocation_stream.write(
            f"DACE_GPU_CHECK({self.backend}MallocHost((void**)&{dataname}, {arrsize_malloc}));\n", cfg, state_id, node
        )
        if node.setzero:
            allocation_stream.write(f"memset({dataname}, 0, {arrsize_malloc});\n", cfg, state_id, node)
        if nodedesc.start_offset != 0:
            allocation_stream.write(f"{dataname} += {sym2cpp(nodedesc.start_offset)};\n", cfg, state_id, node)

    def prepare_GPU_Shared_array(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.AccessNode,
        nodedesc: dt.Data,
        function_stream: CodeIOStream,
        declaration_stream: CodeIOStream,
        allocation_stream: CodeIOStream,
    ):

        if gpu_shared_memory.is_dynamic_shared_memory_buffer(nodedesc):
            # The flat buffer of dynamic shared memory that the kernel's dynamic containers view
            dataname = self.declare_pointer_if_needed(sdfg, cfg, state_id, node, nodedesc, declaration_stream)
            allocation_stream.write(f"{dataname} = {_DYNAMIC_SHARED_MEMORY_SYMBOL};\n", cfg, state_id, node)
            return
        dataname = ptr(node.data, nodedesc, sdfg, self._frame)
        arrsize = nodedesc.total_size
        if nodedesc.start_offset != 0:
            raise NotImplementedError("Start offset unsupported for shared memory")

        array_ctype = f"{nodedesc.dtype.ctype} *"

        declaration_stream.write(
            f"__shared__ __align__({gpu_shared_memory.DYNAMIC_SHARED_MEMORY_ALIGNMENT}) {nodedesc.dtype.ctype} "
            f"{dataname}[{sym2cpp(arrsize)}];\n",
            cfg,
            state_id,
            node,
        )

        self._dispatcher.defined_vars.add(dataname, DefinedType.Pointer, array_ctype)

        if node.setzero:
            allocation_stream.write(
                reset_shared_code(dataname, nodedesc, self._current_kernel_spec.block_dims), cfg, state_id, node
            )

    def deallocate_array(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.AccessNode,
        nodedesc: dt.Data,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ):

        dataname = ptr(node.data, nodedesc, sdfg, self._frame)

        if isinstance(nodedesc, dt.Array) and nodedesc.start_offset != 0:
            dataname = f"({dataname} - {sym2cpp(nodedesc.start_offset)})"

        if self._dispatcher.declared_arrays.has(dataname):
            is_global = nodedesc.lifetime.outlives_sdfg
            self._dispatcher.declared_arrays.remove(dataname, is_global=is_global)

        if isinstance(nodedesc, dace.data.Stream):
            return deallocate_data_stream(
                self, sdfg, cfg, dfg, state_id, node, nodedesc, function_stream, callsite_stream
            )

        if isinstance(nodedesc, (dace.data.View, dace.data.Reference)):
            return

        if nodedesc.storage == dtypes.StorageType.GPU_Global:
            if nodedesc.pool:
                # Frees pooled arrays not in ``pool_released_early``; generate_state frees the others
                if (sdfg, node.data) not in self.pool_released_early:
                    gpu_stream = assigned_stream_expr(node)
                    callsite_stream.write(
                        f"DACE_GPU_CHECK({self.backend}FreeAsync({dataname}, {gpu_stream}));\n", cfg, state_id, node
                    )
            else:
                callsite_stream.write(f"DACE_GPU_CHECK({self.backend}Free({dataname}));\n", cfg, state_id, node)

        elif nodedesc.storage == dtypes.StorageType.CPU_Pinned:
            callsite_stream.write(f"DACE_GPU_CHECK({self.backend}FreeHost({dataname}));\n", cfg, state_id, node)

        elif nodedesc.storage in {dtypes.StorageType.GPU_Shared, dtypes.StorageType.Register}:
            return

        else:
            raise NotImplementedError(f"Deallocation not implemented for storage type: {nodedesc.storage.name}")

    def get_generated_codeobjects(self):
        self._codeobject.code = gpu_runtime_code(
            self._frame,
            self._global_sdfg,
            self.backend,
            self.has_pool,
            self._initcode,
            self._exitcode,
            self._globalcode.getvalue(),
            self._localcode.getvalue(),
            self._num_gpu_streams,
        )
        return [self._codeobject]

    @staticmethod
    def cmake_options():
        return CUDACodeGen.cmake_options()

    def define_out_memlet(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        state_dfg: StateSubgraphView,
        state_id: int,
        src_node: nodes.Node,
        dst_node: nodes.Node,
        edge: MultiConnectorEdge[Memlet],
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ):
        self._cpu_codegen.define_out_memlet(
            sdfg, cfg, state_dfg, state_id, src_node, dst_node, edge, function_stream, callsite_stream
        )

    def process_out_memlets(self, *args, **kwargs):
        self._cpu_codegen.process_out_memlets(*args, codegen=self, **kwargs)


class KernelSpec:
    """Kernel metadata (name, grid/block dims, argument forms, warp size) used by
    ``NewGPUCodeGen`` to emit the ``__global__`` and its host launch wrapper.
    """

    def __init__(
        self,
        cudaCodeGen: NewGPUCodeGen,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg_scope: ScopeSubgraphView,
        state_id: int,
    ):

        kernel_map_entry: nodes.MapEntry = dfg_scope.source_nodes()[0]
        kernel_parent_state: SDFGState = cfg.state(state_id)

        self.kernel_map_entry: nodes.MapEntry = kernel_map_entry
        self.kernel_map: nodes.Map = kernel_map_entry.map
        self.kernel_name: str = f"{kernel_map_entry.map.label}_{cfg.cfg_id}_{kernel_parent_state.block_id}_{kernel_parent_state.node_id(kernel_map_entry)}"

        self.arglist: dict[str, dt.Data] = cudaCodeGen._kernel_arglists[kernel_map_entry]

        kernel_const_data = sdutil.get_constant_data(kernel_map_entry, kernel_parent_state)
        kernel_const_symbols = sdutil.get_constant_symbols(kernel_map_entry, kernel_parent_state)
        # A pointer argument is const only when it is read-only (in kernel_const_data); get_constant_symbols also
        # returns the written data names used in subset expressions
        written_pointers = {
            name
            for name, data in self.arglist.items()
            if isinstance(data, (dt.Array, dt.View)) and name not in kernel_const_data
        }
        self.kernel_constants: set[str] = (kernel_const_data | kernel_const_symbols) - written_pointers

        #: Whether a thread of the kernel may read what another one wrote. ``__restrict__`` promises that nothing else
        #: modifies the data, which would let the compiler read it before the threads synchronize.
        self.threads_communicate: bool = threads_communicate(kernel_parent_state, kernel_map_entry)

        restore_in_device_code = cudaCodeGen._in_device_code

        # Device-side pointer names: ptr() resolves persistent arrays into __state in device code
        cudaCodeGen._in_device_code = True
        self.args_as_input: list[str] = [
            ptr(name, data, sdfg, cudaCodeGen._frame) for name, data in self.arglist.items()
        ]

        args_typed = []
        for (name, data), device_name in zip(self.arglist.items(), self.args_as_input):
            # The name the kernel body uses. Only a structure member's is an expression (``s->x``)
            arg_name = name if "." in name else device_name
            if name in self.kernel_constants:
                args_typed.append("const " + data.as_arg(name=arg_name))
            elif self.threads_communicate and isinstance(data, dt.Array):
                args_typed.append(f"{data.dtype.ctype} * {arg_name}")
            else:
                args_typed.append(data.as_arg(name=arg_name))
        self.args_typed: list[str] = args_typed

        cudaCodeGen._in_device_code = False

        # The kernel wrapper function runs on the host; its signature receives __state,
        # every kernel argument, and exactly one gpuStream_t handle.
        # Resolve the descriptor from the memlet, not from ``e.src``: when the kernel map sits
        # inside a host-scheduled map the stream edge is routed through the enclosing MapEntry,
        # so ``e.src`` is that MapEntry rather than the gpu_streams AccessNode.
        gpustream_input = [
            e
            for e in dace.sdfg.dynamic_map_inputs(kernel_parent_state, kernel_map_entry)
            if e.data.data is not None and sdfg.arrays[e.data.data].dtype == dtypes.gpuStream_t
        ]
        if len(gpustream_input) > 1:
            raise ValueError(
                f"There can not be more than one GPU stream assigned to a kernel, but {len(gpustream_input)} were assigned."
            )

        # A kernel without a wired stream edge launches on the default stream (``nullptr``)
        stream_arg = str(gpustream_input[0].dst_conn) if gpustream_input else "nullptr"

        self.kernel_wrapper_args_as_input: list[str] = (
            ["__state"]
            + [ptr(name, data, sdfg, cudaCodeGen._frame) for name, data in self.arglist.items()]
            + [stream_arg]
        )

        self.kernel_wrapper_args_typed: list[str] = (
            [f"{mangle_dace_state_struct_name(cudaCodeGen._global_sdfg)} *__state"]
            + args_typed
            + [f"gpuStream_t {KERNEL_STREAM_ARG}"]
        )

        cudaCodeGen._in_device_code = restore_in_device_code

        self.grid_dims, self.block_dims = cudaCodeGen._kernel_dimensions_map[kernel_map_entry]
        # Without a thread-block map, a kernel's own map spans the threads rather than the blocks
        self.per_thread: bool = not any(
            m.schedule == dtypes.ScheduleType.GPU_ThreadBlock
            for m, _ in gpu_helpers.gpu_scope_maps(kernel_parent_state.scope_subgraph(kernel_map_entry))
        )
        #: Whether the blocks of the grid wait for each other. Then the device must hold all of them, so none is added.
        self.synchronizes_grid: bool = calls_in_kernel(kernel_parent_state, kernel_map_entry, GRID_BARRIER_CALLS)
        self.chiplets: int = 1 if self.synchronizes_grid else chiplet_count(kernel_map_entry, cudaCodeGen.backend)
        self.grid_dims, self.chiplet_chunk = distribute_over_chiplets(
            kernel_map_entry, list(self.grid_dims), self.chiplets
        )
        self.index_types: dict[str, dtypes.typeclass] = common.gpu_map_index_types(
            sdfg, kernel_parent_state, kernel_map_entry
        )
        #: Thread-block maps every thread of the block takes part in
        self.whole_warp_maps: set[nodes.MapEntry] = OrderedSet()
        self.split_blocks: bool = splits_blocks(
            cudaCodeGen.backend, self.index_types[self.kernel_map.params[-1]], self.grid_dims, self.block_dims
        )

        if cudaCodeGen.backend not in ["cuda", "hip"]:
            raise ValueError(
                f"Unsupported backend '{cudaCodeGen.backend}' in NewGPUCodeGen. Only 'cuda' and 'hip' are supported."
            )
