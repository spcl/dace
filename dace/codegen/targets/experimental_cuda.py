# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Experimental CUDA code generator: emits kernels, streams, and host glue for GPU SDFGs."""

import functools
from typing import TYPE_CHECKING, Any

from ordered_set import OrderedSet

import dace
from dace import Memlet, cpf_lowering, dtypes, registry, symbolic
from dace import data as dt
from dace.codegen import common
from dace.codegen.codeobject import CodeObject
from dace.codegen.common import update_persistent_desc
from dace.codegen.dispatcher import DefinedType, TargetDispatcher, VariableType
from dace.codegen.exceptions import CodegenError
from dace.codegen.prettycode import CodeIOStream
from dace.codegen.target import TargetCodeGenerator
from dace.codegen.targets import cpp
from dace.codegen.targets.cpp import mangle_dace_state_struct_name, ptr, sym2cpp
from dace.codegen.targets.cpu import CPUCodeGen
from dace.codegen.targets.cuda import _DYNAMIC_SHARED_MEMORY_SYMBOL, compute_pool_release, is_grid_constant
from dace.codegen.targets.experimental_cpu import ExperimentalCPUCodeGen, format_index_access, hands_on_unchanged
from dace.codegen.targets.experimental_cuda_helpers.gpu_utils import (
    assigned_stream_expr,
    generate_sync_debug_call,
    host_read_device_copies,
    issues_on_gpu_stream,
    num_gpu_streams,
)
from dace.codegen.targets.experimental_cuda_helpers.kernel_codegen import (
    chiplet_count,
    distribute_over_chiplets,
    dynamic_map_input_args,
    dynamic_shared_memory_request,
    fold_grid,
    gpu_cmake_options,
    gpu_runtime_code,
    gpu_scope_maps_recursive,
    kernel_read_only_data,
    location_condition,
    location_index_exprs,
    plan_shared_memory,
    reset_shared_code,
)
from dace.codegen.targets.experimental_cuda_helpers.scope_strategies import (
    KernelScopeGenerator,
    ScopeManager,
    ThreadBlockScopeGenerator,
    TileKernelScopeGenerator,
    WarpScopeGenerator,
    tile_kernel_dimensions,
)
from dace.codegen.tile_kernels import expand_outside_tile_kernels
from dace.config import Config, config_int
from dace.frontend import operations
from dace.libraries.standard.helper import (
    CURRENT_STREAM_NAME,
    EXPERIMENTAL_GPU_SCHEDULES,
    GPU_RESIDENT_STORAGES,
)
from dace.libraries.standard.nodes.compute_persistent_kernel_range import persistent_blocks_name, sizing_code
from dace.libraries.standard.nodes.sync import SyncScope, has_grid_sync, sync_code
from dace.sdfg import SDFG, ScopeSubgraphView, SDFGState, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.scope import is_in_scope, scope_contains_scope
from dace.sdfg.state import ControlFlowRegion, StateSubgraphView, SymbolResolver
from dace.subsets import as_range
from dace.transformation.passes import gpu_shared_memory
from dace.transformation.passes.gpu_specialization.bind_default_stream import BindDefaultStream, DropExitStreamSync
from dace.transformation.passes.gpu_specialization.gpu_specialization_pipeline import GPUCodegenPreprocessPipeline
from dace.transformation.passes.gpu_strided_maps import LowerStridedGPUMaps
from dace.transformation.passes.shared_memory_synchronization import DefaultSharedMemorySync, is_barrier
from dace.transformation.passes.workspace_carving import CarveTransientsFromWorkspace, DemotePersistentTransients

if TYPE_CHECKING:
    from dace.codegen.targets.framecode import DaCeCodeGenerator

#: The stream parameter of a kernel wrapper
KERNEL_STREAM_ARG = "__dace_stream"

#: Lifetimes that allocate an array for the whole program rather than inside a state or scope.
GLOBAL_LIFETIMES = (
    dtypes.AllocationLifetime.Global,
    dtypes.AllocationLifetime.Persistent,
    dtypes.AllocationLifetime.External,
)


def scope_map_entry(dfg_scope: ScopeSubgraphView) -> nodes.MapEntry:
    """The map entry that opens a GPU scope subgraph."""
    entry = dfg_scope.source_nodes()[0]
    assert isinstance(entry, nodes.MapEntry)
    return entry


def copy_site(state: SDFGState, src_node: nodes.Node, dst_node: nodes.Node) -> nodes.Node:
    """The node whose scope runs a copy: the source, or the destination when it lies inside the source's scope.

    A copy leaving a kernel through its map exit runs where its source is, inside the kernel, while its destination
    is outside it.
    """
    sdict = state.scope_dict()
    return dst_node if scope_contains_scope(sdict, src_node, dst_node) else src_node


@registry.autoregister_params(name="experimental_cuda")
class ExperimentalCUDACodeGen(TargetCodeGenerator):
    """Experimental CUDA code generator."""

    target_name = "experimental_cuda"
    title = "CUDA"

    def __init__(self, frame_codegen: "DaCeCodeGenerator", sdfg: SDFG):

        self._frame: DaCeCodeGenerator = frame_codegen
        self._dispatcher: TargetDispatcher = frame_codegen.dispatcher

        self._in_device_code = False

        self.backend: str = common.get_gpu_backend()
        self.language = "cu" if self.backend == "cuda" else "cpp"
        target_type = "" if self.backend == "cuda" else self.backend
        self._codeobject = CodeObject(
            sdfg.name + "_" + "cuda", "", self.language, ExperimentalCUDACodeGen, "CUDA", target_type=target_type
        )

        self._localcode = CodeIOStream()
        self._globalcode = CodeIOStream()
        self._initcode = CodeIOStream()
        self._exitcode = CodeIOStream()

        self._global_sdfg: SDFG = sdfg

        self.pool_release: dict[tuple[SDFG, str], tuple[SDFGState, set[nodes.Node]]] = {}
        # Every pooled array released early, which the end of its lifetime must not free again
        self.pool_released_early: OrderedSet[tuple[SDFG, str]] = OrderedSet()
        self.has_pool = False
        # Nested-SDFG transients the kernel passes in itself; this generator passes none
        self.extra_nsdfg_args: list[tuple[str, str, str]] = []
        #: The file-scope ``static`` device pointers of a standalone unit's persistent buffers, by name.
        self.persistent_device_holders: dict[str, dt.Data] = {}

        cpu_codegen = self._dispatcher.get_generic_node_dispatcher()
        assert isinstance(cpu_codegen, CPUCodeGen)  # the generic node dispatcher is always the CPU target
        self._cpu_codegen: CPUCodeGen = cpu_codegen
        self._dispatcher.register_map_dispatcher(EXPERIMENTAL_GPU_SCHEDULES, self)
        # Claimed only so that preprocess refuses them by name
        self.unemitted_schedules = [
            s
            for s in (*dtypes.GPU_SCHEDULES_WITHOUT_CODEGEN, dtypes.ScheduleType.GPU_Persistent)
            if s not in EXPERIMENTAL_GPU_SCHEDULES
        ]
        self._dispatcher.register_map_dispatcher(self.unemitted_schedules, self)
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
        #: The kernels holding a grid barrier (``has_grid_sync``), found once the SDFG is final: each launches
        #: cooperatively, so its grid must fit the device as launched
        self.cooperative_kernels: OrderedSet[nodes.MapEntry] = OrderedSet()
        #: The kernels whose resident block count the host asks for: the cooperative ones and every kernel a
        #: ``ComputePersistentKernelRange`` names, which sizes a persistent grid with or without a grid barrier
        self.persistent_blocks_kernels: OrderedSet[nodes.MapEntry] = OrderedSet()

        # Device-to-host copies already synchronized, keyed by (cfg id, state id, destination node).
        self._synchronized_d2h: OrderedSet[tuple[int, int, nodes.AccessNode]] = OrderedSet()

    @property
    def current_kernel_spec(self) -> "KernelSpec":
        """The spec of the kernel being generated; only valid between the start and end of its scope."""
        assert self._current_kernel_spec is not None
        return self._current_kernel_spec

    def preprocess(self, sdfg: SDFG):
        """Prepare the SDFG for GPU code generation.

        All SDFG-level transformation lives in :class:`GPUCodegenPreprocessPipeline`;
        this method only does framecode-target bookkeeping (statestruct entry, cache
        rebuild, stream manager, pool-release, per-kernel arglists).
        """
        # CPF supplies its own context (cpf_gpu_context) with the same shape, because the field is what the generated
        # body reaches the stream through; the runtime type would drag in the header the rendering exists to do without.
        for node, _ in sdfg.all_nodes_recursive():
            if isinstance(node, nodes.MapEntry) and node.map.schedule in self.unemitted_schedules:
                raise NotImplementedError(f"GPU code generation does not implement {node.map.schedule} maps yet")
            if isinstance(node, nodes.MapEntry) and dtypes.is_dynamic_thread_block(node.map.schedule):
                raise NotImplementedError(
                    f'Thread-block map "{node.map.label}" is dynamic, which only the legacy GPU code generator emits: '
                    "set compiler.cuda.implementation to legacy"
                )
            if (
                isinstance(node, nodes.MapEntry)
                and node.map.schedule == dtypes.ScheduleType.GPU_Device
                and node.map.schedule.grid_strided
            ):
                raise NotImplementedError(
                    f'Device map "{node.map.label}" is strided over the grid, which lowers to a GPU_Persistent kernel that '
                    "only the legacy GPU code generator emits: set compiler.cuda.implementation to legacy"
                )
        # Without boilerplate every stream is the default one, ``nullptr``, so there is no context to reach it through.
        if not cpf_lowering.no_boilerplate():
            context_type = "cpf_gpu_context" if cpf_lowering.device() else "dace::cuda::Context"
            self._frame.statestruct.append(f"{context_type} *gpu_context;")
        self._dispatcher._used_targets.add(self)

        # Before the pipeline moves arrays out of kernels, so that they get a slice per thread, not one per iteration
        LowerStridedGPUMaps().apply_pass(sdfg, {})
        pipeline_results: dict[str, Any] = {}
        GPUCodegenPreprocessPipeline().apply_pass(sdfg, pipeline_results)
        if cpf_lowering.no_boilerplate():
            DemotePersistentTransients().apply_pass(sdfg, {})
            BindDefaultStream().apply_pass(sdfg, {})
            # The entry's closing device synchronization waits for the default stream.
            DropExitStreamSync().apply_pass(sdfg, {})
            place_device_transients(sdfg)
        self._globalcode.write(plan_shared_memory(sdfg))

        self._kernel_dimensions_map = pipeline_results.get("AddThreadBlockMaps") or {}

        # Library-node expansion adds new nested SDFGs with new cfg_ids; re-seed
        # the framecode's symbol/constant cache so lookups succeed for them.
        self._frame.resolve_symbols_and_constants(sdfg)

        # Streams are read off ``Node.gpu_stream_id``, so a deserialized SDFG needs no re-scheduling.
        self._num_gpu_streams = num_gpu_streams(sdfg)

        DefaultSharedMemorySync().apply_pass(sdfg, None)
        self.cooperative_kernels = OrderedSet(
            n
            for n, state in sdfg.all_nodes_recursive()
            if isinstance(n, nodes.MapEntry)
            and n.map.schedule == dtypes.ScheduleType.GPU_Device
            and has_grid_sync(state, n)
        )
        # The sizing nodes are expanded by now: their tasklets name the kernels they size
        host_code = OrderedSet(
            n.code.as_string.strip()
            for n, _ in sdfg.all_nodes_recursive()
            if isinstance(n, nodes.Tasklet) and n.language == dtypes.Language.CPP
        )
        self.persistent_blocks_kernels = OrderedSet(
            n
            for n, _ in sdfg.all_nodes_recursive()
            if isinstance(n, nodes.MapEntry)
            and n.map.schedule == dtypes.ScheduleType.GPU_Device
            and (n in self.cooperative_kernels or sizing_code(n.map.label) in host_code)
        )
        # Expands the library nodes outside tile kernels after the barriers are placed; tile kernels emit their own

        expand_outside_tile_kernels(sdfg)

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

    def state_param(self) -> str:
        """The parameter through which host functions of this program reach its state."""
        return f"{mangle_dace_state_struct_name(self._global_sdfg)} *__state"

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
        scope_entry = scope_map_entry(dfg_scope)
        schedule = scope_entry.map.schedule
        if schedule not in EXPERIMENTAL_GPU_SCHEDULES:
            raise NotImplementedError(f"GPU code generation does not implement {schedule} maps yet")
        if not self._in_device_code:
            if schedule != dtypes.ScheduleType.GPU_Device:
                raise ValueError(f"The outermost GPU map {scope_entry.map.label} must be a GPU_Device map")
            state = cfg.state(state_id)
            # The entry names its exit: a write that ends inside the scope is a sink of the scope view too
            scope_exit = state.exit_node(scope_entry)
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
            if TileKernelScopeGenerator(codegen=self).applicable(
                sdfg, cfg, dfg_scope, state_id, function_stream, callsite_stream
            ):
                kernel_spec.grid_dims, kernel_spec.block_dims = tile_kernel_dimensions(scope_entry)

            self.define_variables_in_kernel_scope(sdfg, self._dispatcher)
            self.synchronize_host_reads(cfg, state_id, scope_entry, callsite_stream, launch_arguments=True)
            self.declare_and_invoke_kernel_wrapper(sdfg, cfg, dfg_scope, state_id, function_stream, callsite_stream)

            kernel_stream = CodeIOStream()
            kernel_function_stream = self._globalcode

            self._in_device_code = True
            # Everything the CPU codegen emits for this kernel (allocations included, which it is
            # dispatched for directly) goes into the device file, so it keys its per-file helpers here.
            host_calling_codegen = self._cpu_codegen.calling_codegen
            self._cpu_codegen.calling_codegen = self

            kernel_scope_generator = KernelScopeGenerator(codegen=self)
            tile_generator = TileKernelScopeGenerator(codegen=self)
            if tile_generator.applicable(sdfg, cfg, dfg_scope, state_id, kernel_function_stream, kernel_stream):
                kernel_scope_generator = tile_generator
            try:
                if not kernel_scope_generator.applicable(
                    sdfg, cfg, dfg_scope, state_id, kernel_function_stream, kernel_stream
                ):
                    raise ValueError(
                        "Invalid kernel configuration: This strategy is only applicable if the "
                        "outermost GPU schedule is of type GPU_Device (most likely cause)."
                    )
                kernel_scope_generator.generate(sdfg, cfg, dfg_scope, state_id, kernel_function_stream, kernel_stream)
            finally:
                self._cpu_codegen.calling_codegen = host_calling_codegen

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
        raise NotImplementedError(f"GPU code generation does not implement {schedule} maps nested in a kernel")

    def define_variables_in_kernel_scope(self, sdfg: SDFG, dispatcher: TargetDispatcher):
        """Register every kernel argument in the dispatcher under its device-side pointer name.

        Persistent/external data that lives in ``__state`` cannot be referenced directly from
        device code -- it is passed as a kernel argument, and the dispatcher needs to resolve
        accesses through the device pointer.  Constants become read-only.
        """
        kernel_spec = self.current_kernel_spec
        kernel_constants: set[str] = kernel_spec.kernel_constants
        kernel_arglist: dict[str, dt.Data] = kernel_spec.arglist

        restore_in_device_code = self._in_device_code
        for name, data_desc in kernel_arglist.items():
            if not name in sdfg.arrays:
                continue

            data_desc = sdfg.arrays[name]
            self._in_device_code = False
            host_ptrname = cpp.ptr(name, data_desc, sdfg, self._frame)

            is_global: bool = data_desc.lifetime in GLOBAL_LIFETIMES
            defined_type, dtype = dispatcher.defined_vars.get(host_ptrname, is_global=is_global)
            read_only = dispatcher.defined_vars.is_read_only(host_ptrname, is_global=is_global)
            restrict = dispatcher.defined_vars.is_restrict(host_ptrname, is_global=is_global)

            self._in_device_code = True
            device_ptrname = cpp.ptr(name, data_desc, sdfg, self._frame)

            dispatcher.defined_vars.add(
                device_ptrname,
                defined_type,
                dtype,
                allow_shadowing=True,
                read_only=read_only or name in kernel_constants,
                restrict=restrict,
            )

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

        scope_entry = scope_map_entry(dfg_scope)
        # Without boilerplate the kernel launches at its call site, after its code is generated
        # (:meth:`generate_kernel_wrapper`); there is no launcher to declare or call.
        if cpf_lowering.no_boilerplate():
            return

        kernel_spec = self.current_kernel_spec
        kernel_name = kernel_spec.kernel_name
        kernel_wrapper_args_as_input = kernel_spec.kernel_wrapper_args_as_input
        kernel_wrapper_args_typed = kernel_spec.kernel_wrapper_args_typed

        function_stream.write(
            "DACE_EXPORTED void __dace_runkernel_%s(%s);\n" % (kernel_name, ", ".join(kernel_wrapper_args_typed)),
            cfg,
            state_id,
            scope_entry,
        )
        if scope_entry in self.persistent_blocks_kernels:
            function_stream.write(
                f"DACE_EXPORTED int {persistent_blocks_name(scope_entry.map.label)}({self.state_param()});\n",
                cfg,
                state_id,
                scope_entry,
            )

        self.invoke_at_call_site(
            sdfg,
            cfg,
            state_id,
            scope_entry,
            callsite_stream,
            "__dace_runkernel_%s(%s);\n" % (kernel_name, ", ".join(kernel_wrapper_args_as_input)),
        )

    def invoke_at_call_site(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        state_id: int,
        scope_entry: nodes.MapEntry,
        callsite_stream: CodeIOStream,
        invocation: str,
    ) -> None:
        """Write ``invocation`` (the launcher call, or the launch itself) at the kernel's call site, after the
        definitions of the kernel's dynamic map inputs, in a block of its own so those definitions do not leak."""
        state = cfg.state(state_id)
        dyn_inputs = list(dace.sdfg.dynamic_map_inputs(state, scope_entry))
        has_dyn_inputs = len(dyn_inputs) > 0
        if has_dyn_inputs:
            callsite_stream.write("{", cfg, state_id, scope_entry)

        for e in dyn_inputs:
            if e.data.data == e.dst_conn:
                continue  # Already in scope under that name; redefining it would self-initialize.
            callsite_stream.write(
                self._cpu_codegen.memlet_definition(sdfg, e.data, False, e.dst_conn, e.dst.in_connectors[e.dst_conn]),
                cfg,
                state_id,
                scope_entry,
            )

        callsite_stream.write(invocation, cfg, state_id, scope_entry)

        if has_dyn_inputs:
            callsite_stream.write("}", cfg, state_id, scope_entry)

    def define_dynamic_range_inputs(
        self, sdfg: SDFG, cfg: ControlFlowRegion, state_id: int, scope_entry: nodes.MapEntry, stream: CodeIOStream
    ) -> None:
        """Define the kernel map's dynamic range connectors in ``stream``: the launcher reads them for its grid and
        guard, and the kernel for its bounds. A connector named as its data is in scope already, and a stream is a
        launcher parameter."""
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

    def generate_kernel_wrapper(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg_scope: ScopeSubgraphView,
        state_id: int,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ):

        scope_entry = scope_map_entry(dfg_scope)

        kernel_spec = self.current_kernel_spec
        kernel_name = kernel_spec.kernel_name
        kernel_args_as_input = kernel_spec.args_as_input
        kernel_launch_args_typed = kernel_spec.kernel_wrapper_args_typed

        grid_dims = kernel_spec.grid_dims
        block_dims = kernel_spec.block_dims
        gdims = ", ".join(sym2cpp(grid_dims))
        bdims = ", ".join(sym2cpp(block_dims))

        if cpf_lowering.no_boilerplate():
            self.launch_at_call_site(sdfg, cfg, state_id, scope_entry, callsite_stream)
            return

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

        self.define_dynamic_range_inputs(sdfg, cfg, state_id, scope_entry, self._localcode)

        # Skips the launch of a grid not provably non-empty when it is empty at runtime
        facts = SymbolResolver().facts_at(cfg.state(state_id), scope_entry)
        single_dimchecks = [
            f"(({sym2cpp(gdim)}) <= 0)" for gdim in grid_dims if not symbolic.provably_positive(gdim, facts)
        ]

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
        dynsmem_size = vars(scope_entry)["_cuda_dynamic_shared_memory"]  # set on the entry by gpu_shared_memory
        self._localcode.write(dynamic_shared_memory_request(kernel_name, scope_entry), cfg, state_id, scope_entry)
        kargs = ", ".join(["(void *)&" + arg for arg in kernel_args_as_input])
        # A grid barrier needs every block resident at once, which only a cooperative launch guarantees
        launch = "LaunchCooperativeKernel" if scope_entry in self.cooperative_kernels else "LaunchKernel"
        self._localcode.write(
            f"""
            void  *{kernel_name}_args[] = {{ {kargs} }};
            gpuError_t __err = {self.backend}{launch}((void*){kernel_name}, gpu_launch_dim3({gdims}), gpu_launch_dim3({bdims}), {kernel_name}_args, {sym2cpp(dynsmem_size)}, {KERNEL_STREAM_ARG});
            """,
            cfg,
            state_id,
            scope_entry,
        )

        self._localcode.write(f'DACE_KERNEL_LAUNCH_CHECK(__err, "{kernel_name}", {gdims}, {bdims});\n')
        self._localcode.write(generate_sync_debug_call())

        self._localcode.write("}", cfg, state_id, scope_entry)
        if scope_entry in self.persistent_blocks_kernels:
            self._localcode.write(
                persistent_blocks_function(
                    kernel_name, scope_entry, block_dims, dynsmem_size, self.backend, self.state_param()
                ),
                cfg,
                state_id,
                scope_entry,
            )

    def launch_at_call_site(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        state_id: int,
        scope_entry: nodes.MapEntry,
        callsite_stream: CodeIOStream,
    ) -> None:
        """Launch the current kernel where the host code calls it, on the default stream, without a launcher.

        The rendering without boilerplate (:func:`~dace.cpf_lowering.no_boilerplate`) keeps the kernels and the entry
        in one unit, so the entry can name the kernel: ``kernel<<<grid, block, shared>>>(args)``, then the launch
        check. A grid that may be empty is skipped by a guard around the launch, as the launcher returned early.
        """
        kernel_spec = self.current_kernel_spec
        kernel_name = kernel_spec.kernel_name
        if scope_entry in self.cooperative_kernels:
            raise NotImplementedError(
                f"{kernel_name}: a cooperative kernel launches through its launcher; render it with boilerplate"
            )
        grid_dims = kernel_spec.grid_dims
        facts = SymbolResolver().facts_at(cfg.state(state_id), scope_entry)
        maybe_empty = [f"({sym2cpp(gdim)}) > 0" for gdim in grid_dims if not symbolic.provably_positive(gdim, facts)]
        gdims = ", ".join(sym2cpp(grid_dims))
        bdims = ", ".join(sym2cpp(kernel_spec.block_dims))
        dynsmem_size = vars(scope_entry)["_cuda_dynamic_shared_memory"]  # set on the entry by gpu_shared_memory
        arguments = ", ".join(kernel_spec.kernel_args_as_input)
        request = dynamic_shared_memory_request(kernel_name, scope_entry)
        launch = (
            (f"{request}\n" if request else "")
            + f"{kernel_name}<<<gpu_launch_dim3({gdims}), gpu_launch_dim3({bdims}), {sym2cpp(dynsmem_size)}>>>({arguments});\n"
            + f"DACE_GPU_CHECK({self.backend}GetLastError());\n"
            + generate_sync_debug_call()
        )
        if maybe_empty:
            launch = f"if ({' && '.join(maybe_empty)}) {{\n{launch}}}\n"
        self.invoke_at_call_site(sdfg, cfg, state_id, scope_entry, callsite_stream, launch)

    def copy_memory(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        src_node: nodes.Node,
        dst_node: nodes.Node,
        edge: MultiConnectorEdge[Memlet],
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        if hands_on_unchanged(dfg, src_node, dst_node, edge):
            return
        # Setting a reference only assigns a pointer: the CPU code generator emits it, as for any storage.
        sets_reference = (
            edge.dst_conn == "set"
            and isinstance(dst_node, nodes.AccessNode)
            and isinstance(dst_node.desc(sdfg), dt.Reference)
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
        if not isinstance(src_node, (nodes.Tasklet, nodes.AccessNode)) or not isinstance(
            dst_node, (nodes.Tasklet, nodes.AccessNode)
        ):
            raise CodegenError(f"Copy {src_node} -> {dst_node} is neither between tasklets nor access nodes")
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
            gpu_stream = self.issued_stream_expression(state, producer)
            callsite_stream.write(
                sync_code(SyncScope.STREAM, self.backend, stream=gpu_stream) + "\n", cfg, state_id, consumer
            )

    def issued_stream_expression(self, state: SDFGState, producer: nodes.Node) -> str:
        """The stream ``producer`` issued its work on, spelled exactly as at the issue site.

        A lifted copy names its stream through its ``__dace_current_stream`` connector, so the wait
        renders that connector's memlet: the stream manager's context-array expression is a different
        stream object than the ``gpu_streams`` element the copy read, and waiting on it orders nothing.
        A producer without a wired stream connector falls back to the assigned stream.
        """
        for edge in state.in_edges(producer):
            if edge.dst_conn != CURRENT_STREAM_NAME or edge.data is None or edge.data.data is None:
                continue
            parts = None
            if isinstance(self._cpu_codegen, ExperimentalCPUCodeGen):
                parts = self._cpu_codegen.array_index_access(
                    state.sdfg, state.sdfg.arrays[edge.data.data], edge.data.data
                )
            if parts is None:
                return cpp.cpp_array_expr(state.sdfg, edge.data, framecode=self._frame)
            return format_index_access(parts, [str(index) for index in as_range(edge.data.subset).min_element()])
        return assigned_stream_expr(producer)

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
        schedule = None
        if isinstance(node, (nodes.MapEntry, nodes.MapExit)):
            schedule = node.map.schedule
        elif isinstance(node, (nodes.ConsumeEntry, nodes.ConsumeExit)):
            schedule = node.consume.schedule
        elif isinstance(node, nodes.LibraryNode):
            schedule = node.schedule
        if schedule in EXPERIMENTAL_GPU_SCHEDULES:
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

        # Release the pooled transients whose lifetime ends in this state. Their kernels may still be running, which a
        # plain free does not wait for in pool memory, so the release is queued on the stream of the array's user.
        if not self._in_device_code:
            handled_keys: OrderedSet[tuple[SDFG, str]] = OrderedSet()
            backend = self.backend
            for (pool_sdfg, name), (pool_state, _) in self.pool_release.items():
                if (pool_sdfg is not sdfg) or (pool_state is not state):
                    continue

                data_descriptor = pool_sdfg.arrays[name]
                ptrname = ptr(name, data_descriptor, pool_sdfg, self._frame)

                if isinstance(data_descriptor, dt.Array) and data_descriptor.start_offset != 0:
                    ptrname = f"({ptrname} - {sym2cpp(data_descriptor.start_offset)})"

                # The release state has no access node when the array lives until the end of its SDFG (a loop uses
                # it); an array without any is never allocated
                users = [n for n in state.data_nodes() if n.data == name] or [
                    n for s in pool_sdfg.states() for n in s.data_nodes() if n.data == name
                ]
                if users:
                    gpu_stream = assigned_stream_expr(users[-1])
                    callsite_stream.write(f"DACE_GPU_CHECK({backend}FreeAsync({ptrname}, {gpu_stream}));\n", pool_sdfg)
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
        elif type(node) is nodes.MapExit and node.schedule in EXPERIMENTAL_GPU_SCHEDULES:
            # A GPU MapExit is closed by the kernel's scope manager; suppress the CPU fallback.
            return
        else:
            self._cpu_codegen.generate_node(sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream)

    def generate_nsdfg_header(self, sdfg, cfg, state, state_id, node, memlet_references, sdfg_label):
        # A function of a kernel whose threads wait for each other may read global memory another thread wrote before
        # the barrier, which ``__restrict__`` rules out (see ``KernelSpec.threads_communicate``)
        may_alias = ()
        if self._in_device_code and self._current_kernel_spec.threads_communicate:
            may_alias = {
                name
                for name, desc in node.sdfg.arrays.items()
                if desc.storage not in (dtypes.StorageType.GPU_Shared, dtypes.StorageType.Register)
            }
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
        with ScopeManager(
            sdfg, cfg, dfg, state_id, function_stream, callsite_stream, brackets_on_enter=False
        ) as scope_manager:
            # ``location`` guards run the tasklet on a specific slice of threads/warps/blocks.
            spec = self.current_kernel_spec
            for name, index_expr in location_index_exprs(spec.grid_dims, spec.block_dims):
                if name in tasklet.location:
                    scope_manager.open(condition=location_condition(name, index_expr, tasklet.location[name]))

            # Tag this as device (.cu) generation so the delegate's generated-function dedup keys on
            # the .cu owner, not the host TU -- otherwise a ``<name>_idx`` helper flushed here lands in
            # the .cu under the host key and is re-emitted under the device key = a C++ redefinition.
            old_codegen = self._cpu_codegen.calling_codegen
            self._cpu_codegen.calling_codegen = self
            try:
                self._cpu_codegen._generate_Tasklet(sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream)
            finally:
                self._cpu_codegen.calling_codegen = old_codegen

    def declare_array(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.Node,
        nodedesc: dt.Data,
        function_stream: CodeIOStream,
        declaration_stream: CodeIOStream,
    ) -> None:
        assert isinstance(node, nodes.AccessNode)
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
        array_dtype = dtypes.pointer(nodedesc.dtype)
        declaration_stream.write(f"{VariableType(array_dtype).declare(dataname)};\n", cfg, state_id, node)
        self._dispatcher.declared_arrays.add(dataname, DefinedType.Pointer, array_dtype)

    def allocate_array(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.Node,
        nodedesc: dt.Data,
        function_stream: CodeIOStream,
        declaration_stream: CodeIOStream,
        allocation_stream: CodeIOStream,
    ) -> None:
        """Declare and allocate a data container, dispatching on its storage type.

        Views and references fall through to the CPU codegen.  The actual allocation for
        GPU/CPU-pinned/shared arrays is delegated to ``_prepare_<storage>_array``.
        """
        assert isinstance(node, nodes.AccessNode)
        dataname = ptr(node.data, nodedesc, sdfg, self._frame)

        if self._dispatcher.defined_vars.has(dataname):
            return

        if isinstance(nodedesc, dace.data.Stream):
            raise NotImplementedError("allocate_stream not implemented in ExperimentalCUDACodeGen")

        elif isinstance(nodedesc, dace.data.View):
            self._cpu_codegen.allocate_view(
                sdfg, cfg, dfg, state_id, node, function_stream, declaration_stream, allocation_stream
            )
            if node.setzero and nodedesc.storage == dtypes.StorageType.GPU_Shared:
                # A container placed in dynamic shared memory is a view, zeroed where it is allocated
                allocation_stream.write(
                    reset_shared_code(dataname, nodedesc, self.current_kernel_spec.block_dims), cfg, state_id, node
                )
            return
        elif isinstance(nodedesc, dace.data.Reference):
            return self._cpu_codegen.allocate_reference(
                sdfg, cfg, dfg, state_id, node, function_stream, declaration_stream, allocation_stream
            )

        if nodedesc.lifetime in (dtypes.AllocationLifetime.Persistent, dtypes.AllocationLifetime.External):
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
        array_dtype = dtypes.pointer(nodedesc.dtype)
        if not self._dispatcher.declared_arrays.has(dataname):
            declaration_stream.write(f"{VariableType(array_dtype).declare(dataname)};\n", cfg, state_id, node)
        if not self._dispatcher.defined_vars.has(dataname):
            topmost_parent, _, _ = self._dispatcher.defined_vars._scopes[-1]
            ancestor = 1 if isinstance(topmost_parent, SDFGState) else 0
            self._dispatcher.defined_vars.add(dataname, DefinedType.Pointer, array_dtype, ancestor=ancestor)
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
        name = ptr(node.data, nodedesc, sdfg, self._frame)
        slot = cpf_lowering.workspace_slot(name, node.data, nodedesc, nodedesc.dtype.ctype)
        if (
            slot is not None
            and declaration_stream is allocation_stream
            and not self._dispatcher.declared_arrays.has(name)
        ):
            # One statement where the declaration and the slot share a scope: ``T * t = (T *)(workspace + 0);``
            declaration_stream = CodeIOStream()
            slot = f"{nodedesc.dtype.ctype} * {slot}"
        dataname = self.declare_pointer_if_needed(sdfg, cfg, state_id, node, nodedesc, declaration_stream)
        arrsize_malloc = f"{sym2cpp(nodedesc.total_size)} * sizeof({nodedesc.dtype.ctype})"
        assert isinstance(nodedesc, (dt.Array, dt.Scalar))  # the only GPU_Global descriptors with ``pool``

        # A persistent buffer of a standalone unit lives in a file-scope ``static`` device pointer, as the host
        # generator keeps one (``cpf_lowering.persistent_static``): allocated by the first call, reallocated only by a
        # call that needs more, freed at exit. The entry drains the device before it returns, so the next call never
        # races the last one's kernels.
        holder = self.persistent_device_holder(node.data, nodedesc)
        if slot is not None:
            # A slot of the caller's workspace (``CarveTransientsFromWorkspace``): no allocation, nothing to free.
            allocation_stream.write(slot, cfg, state_id, node)
        elif holder is not None:
            holder = self.register_persistent_device_holder(holder, nodedesc, function_stream, cfg, state_id, node)
            count = sym2cpp(nodedesc.total_size)
            allocation_stream.write(
                f"if ({holder}_count < (size_t)({count})) {{\n"
                f"if ({holder}) DACE_GPU_CHECK({self.backend}Free({holder}));\n"
                f"DACE_GPU_CHECK({self.backend}Malloc((void**)&{holder}, {arrsize_malloc}));\n"
                f"{holder}_count = (size_t)({count});\n"
                f"}}\n"
                f"{dataname} = {holder};\n",
                cfg,
                state_id,
                node,
            )
        elif nodedesc.storage.pool:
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
            # On the stream of the kernels: one queued on the default stream is not ordered before theirs
            allocation_stream.write(
                f"DACE_GPU_CHECK({self.backend}MemsetAsync({dataname}, 0, {arrsize_malloc}, "
                f"{assigned_stream_expr(node)}));\n",
                cfg,
                state_id,
                node,
            )
        if isinstance(nodedesc, dt.Array) and nodedesc.start_offset != 0:
            allocation_stream.write(f"{dataname} += {sym2cpp(nodedesc.start_offset)};\n", cfg, state_id, node)

    @staticmethod
    def persistent_device_holder(name: str, nodedesc: dt.Data) -> str | None:
        """The file-scope pointer a standalone unit keeps device buffer ``name`` in across calls, else ``None``: a
        buffer CPF holds (``cpf_lowering.persistent_static``), or one the GPU pipeline made ``Persistent`` while
        generating code (``MakeTransientsPersistent`` after ``MoveArrayOutOfKernel``), after CPF demoted the lifetimes
        and named the held set."""
        holder = cpf_lowering.persistent_static(name, nodedesc)
        if holder is not None:
            return holder
        persistent = nodedesc.lifetime in (dtypes.AllocationLifetime.Persistent, dtypes.AllocationLifetime.Global)
        # A no-boilerplate unit keeps no buffer across calls: what the workspace cannot hold is allocated per call.
        if cpf_lowering.standalone() and not cpf_lowering.no_boilerplate() and nodedesc.transient and persistent:
            return f"__cpf_persistent_{name}"
        return None

    def register_persistent_device_holder(
        self,
        holder: str,
        nodedesc: dt.Data,
        function_stream: CodeIOStream,
        cfg: ControlFlowRegion,
        state_id: int,
        node: nodes.AccessNode,
    ) -> str:
        """Define the file-scope device pointer ``holder`` (and its ``_count``) of a persistent buffer once, with its
        release at exit. The release ignores the error: at exit the runtime may already be unloading. A name another
        buffer already holds gets a suffix."""
        name, suffix = holder, 0
        while name in self.persistent_device_holders and self.persistent_device_holders[name] is not nodedesc:
            suffix += 1
            name = f"{holder}_{suffix}"
        if name in self.persistent_device_holders:
            return name
        self.persistent_device_holders[name] = nodedesc
        ctype = nodedesc.dtype.ctype
        function_stream.write(
            f"// {name}: one device buffer every call of this unit shares, reallocated without a lock when a call "
            "needs more. Calls running at once corrupt it: serialize them.\n"
            f"static {ctype} *{name} = nullptr;\n"
            f"static size_t {name}_count = 0;\n"
            f"namespace {{\n"
            f"struct {name}_release_t {{\n"
            f"~{name}_release_t() {{ if ({name}) (void){self.backend}Free({name}); }}\n"
            f"}} {name}_release;\n"
            f"}}\n",
            cfg,
            state_id,
            node,
        )
        return name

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
        assert isinstance(nodedesc, (dt.Array, dt.Scalar, dt.Stream))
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
        assert isinstance(nodedesc, (dt.Array, dt.Scalar, dt.Stream))
        if nodedesc.start_offset != 0:
            raise NotImplementedError("Start offset unsupported for shared memory")

        declaration_stream.write(
            f"__shared__ __align__({gpu_shared_memory.STATIC_SHARED_MEMORY_ALIGNMENT}) {nodedesc.dtype.ctype} "
            f"{dataname}[{sym2cpp(arrsize)}];\n",
            cfg,
            state_id,
            node,
        )

        self._dispatcher.defined_vars.add(dataname, DefinedType.Pointer, dtypes.pointer(nodedesc.dtype))

        if node.setzero:
            allocation_stream.write(
                reset_shared_code(dataname, nodedesc, self.current_kernel_spec.block_dims), cfg, state_id, node
            )

    def deallocate_array(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.Node,
        nodedesc: dt.Data,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        assert isinstance(node, nodes.AccessNode)
        dataname = ptr(node.data, nodedesc, sdfg, self._frame)

        if isinstance(nodedesc, dt.Array) and nodedesc.start_offset != 0:
            dataname = f"({dataname} - {sym2cpp(nodedesc.start_offset)})"

        if self._dispatcher.declared_arrays.has(dataname):
            is_global = nodedesc.lifetime in GLOBAL_LIFETIMES
            self._dispatcher.declared_arrays.remove(dataname, is_global=is_global)

        if isinstance(nodedesc, dace.data.Stream):
            raise NotImplementedError("stream code is not implemented in ExperimentalCUDACodeGen (yet)")

        # A view or a reference points into memory it does not own
        if isinstance(nodedesc, (dace.data.View, dace.data.Reference)):
            return

        if nodedesc.storage == dtypes.StorageType.GPU_Global:
            assert isinstance(nodedesc, (dt.Array, dt.Scalar))
            if cpf_lowering.carved_from_workspace(nodedesc):
                pass  # a slot of the caller's workspace (prepare_GPU_Global_array)
            elif self.persistent_device_holder(node.data, nodedesc) is not None:
                pass  # a file-scope ``static`` pointer, freed at exit (prepare_GPU_Global_array)
            elif nodedesc.storage.pool:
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
        if cpf_lowering.device():
            # CPF renders one unit: only globals, kernels and launch wrappers; CPF supplies the rest
            # (see :func:`~dace.cpf_lowering.device_entry_prologue`).
            fileheader = CodeIOStream()
            self._frame.generate_fileheader(self._global_sdfg, fileheader, "cuda")
            self._codeobject.code = (
                f"{fileheader.getvalue()}\n{self._globalcode.getvalue()}\n{self._localcode.getvalue()}"
            )
            return [self._codeobject]
        stream_create = stream_destroy = None
        if config_int("compiler", "cuda", "max_concurrent_streams") == -1:
            # Every stream is the default (null) stream.
            stream_create = "__state->gpu_context->internal_streams[i] = nullptr"
            stream_destroy = "{ /* no action needed */ }"
        self._codeobject.code = gpu_runtime_code(
            self._frame,
            self._global_sdfg,
            "experimental_cuda",
            self.backend,
            self.has_pool,
            self._initcode,
            self._exitcode,
            self._globalcode.getvalue(),
            self._localcode.getvalue(),
            self._num_gpu_streams,
            0,
            stream_create,
            stream_destroy,
        )
        return [self._codeobject]

    @staticmethod
    def cmake_options():
        return gpu_cmake_options()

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


def place_device_transients(sdfg: SDFG) -> None:
    """Lay out the device workspace of a unit without boilerplate (:func:`~dace.cpf_lowering.no_boilerplate`).

    Here rather than with the rendering's host layout: the GPU pipeline that just ran still adds device buffers
    (``MoveArrayOutOfKernel``) and promotes them, so only now are the ones the entry allocates known.
    """
    request = cpf_lowering.workspace_request()
    if request is None or sdfg.arrays[request.workspace].storage != dtypes.StorageType.GPU_Global:
        return
    request.layout = CarveTransientsFromWorkspace(request.workspace, request.size).apply_pass(sdfg, {})


class KernelSpec:
    """Kernel metadata (name, grid/block dims, argument forms, warp size) used by
    ``ExperimentalCUDACodeGen`` to emit the ``__global__`` and its host launch wrapper.
    """

    def __init__(
        self,
        cudaCodeGen: ExperimentalCUDACodeGen,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg_scope: ScopeSubgraphView,
        state_id: int,
    ):

        kernel_map_entry = scope_map_entry(dfg_scope)
        kernel_parent_state: SDFGState = cfg.state(state_id)

        self.kernel_map_entry: nodes.MapEntry = kernel_map_entry
        self.kernel_map: nodes.Map = kernel_map_entry.map
        # Label and ids are unique only within one SDFG; the top-level SDFG name keeps two programs
        # linked into one process (e.g. torch forward + backward) from binding each other's kernels.
        self.kernel_name: str = (
            f"{cudaCodeGen._global_sdfg.name}_{kernel_map_entry.map.label}_{cfg.cfg_id}"
            f"_{kernel_parent_state.block_id}_{kernel_parent_state.node_id(kernel_map_entry)}"
        )

        # A constant array is declared inside the kernel (``generate_constants``), so it is no argument
        self.arglist: dict[str, dt.Data] = {
            name: desc
            for name, desc in cudaCodeGen._kernel_arglists[kernel_map_entry].items()
            if name not in sdfg.constants
        }

        kernel_const_data = kernel_read_only_data(kernel_map_entry, kernel_parent_state)
        kernel_const_symbols = sdutil.get_constant_symbols(kernel_map_entry, kernel_parent_state)
        # A pointer argument is const only when it is read-only (in kernel_const_data); get_constant_symbols also
        # returns the written data names used in subset expressions
        written_pointers = {
            name
            for name, data in self.arglist.items()
            if isinstance(data, (dt.Array, dt.View)) and name not in kernel_const_data
        }
        self.kernel_constants: set[str] = (kernel_const_data | kernel_const_symbols) - written_pointers

        #: Whether threads of the kernel wait for each other, and so may read data another thread wrote. ``__restrict__``
        #: promises that nothing else modifies the data, which would let the compiler read it before the barrier.
        self.threads_communicate: bool = kernel_map_entry in cudaCodeGen.cooperative_kernels or any(
            is_barrier(node)
            for node, _ in kernel_parent_state.scope_subgraph(kernel_map_entry).all_nodes_recursive()
            if isinstance(node, nodes.CodeNode)
        )

        def typed_argument(name: str, data: dt.Data, arg_name: str) -> str:
            if name not in self.kernel_constants and self.threads_communicate and isinstance(data, dt.Array):
                return f"{data.dtype.ctype} * {arg_name}"
            return data.as_arg(name=arg_name)

        restore_in_device_code = cudaCodeGen._in_device_code

        # Device-side pointer names: ptr() resolves persistent arrays into __state in device code
        cudaCodeGen._in_device_code = True
        self.args_as_input: list[str] = [
            ptr(name, data, sdfg, cudaCodeGen._frame) for name, data in self.arglist.items()
        ]

        args_typed = []
        kernel_args_typed = []
        for (name, data), device_name in zip(self.arglist.items(), self.args_as_input):
            # The parameter takes the name the kernel body uses, which carries the SDFG prefix for an array another
            # SDFG allocates. A structure member's is an expression (``s->x``), which no parameter can be called.
            arg_name = name if "." in name else device_name
            const = "const " if name in self.kernel_constants else ""
            args_typed.append(const + typed_argument(name, data, arg_name))
            # Only the ``__global__`` prototype may carry ``__grid_constant__``, not the host launcher
            grid_constant = "const __grid_constant__ " if is_grid_constant(data) else const
            kernel_args_typed.append(grid_constant + typed_argument(name, data, arg_name))
        self.args_typed: list[str] = args_typed
        self.kernel_args_typed: list[str] = kernel_args_typed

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

        #: The host-side names of the kernel's arguments, as the launcher and a launch at the call site pass them.
        self.kernel_args_as_input: list[str] = [
            ptr(name, data, sdfg, cudaCodeGen._frame) for name, data in self.arglist.items()
        ]
        self.kernel_wrapper_args_as_input: list[str] = ["__state", *self.kernel_args_as_input, stream_arg]

        self.kernel_wrapper_args_typed: list[str] = (
            [f"{mangle_dace_state_struct_name(cudaCodeGen._global_sdfg)} *__state"]
            + args_typed
            + [f"gpuStream_t {KERNEL_STREAM_ARG}"]
        )

        cudaCodeGen._in_device_code = restore_in_device_code

        # A kernel created after AddThreadBlockMaps (GridStrideKernels' device-sized map) is inferred here; entries
        # computed in preprocess, which know the inserted thread-block maps, take precedence.
        if kernel_map_entry not in cudaCodeGen._kernel_dimensions_map:
            from dace.transformation.passes.analysis.infer_gpu_grid_and_block_size import InferGPUGridAndBlockSize

            inferred = InferGPUGridAndBlockSize().infer(kernel_parent_state.sdfg, set()) or {}
            if kernel_map_entry in inferred:
                cudaCodeGen._kernel_dimensions_map[kernel_map_entry] = inferred[kernel_map_entry]
        self.grid_dims, self.block_dims = cudaCodeGen._kernel_dimensions_map[kernel_map_entry]
        # Without a thread-block map, a kernel's own map spans the threads rather than the blocks
        self.per_thread: bool = not any(
            dtypes.is_static_thread_block(m.schedule)
            for m, _ in gpu_scope_maps_recursive(kernel_parent_state.scope_subgraph(kernel_map_entry))
        )
        # A cooperative grid must fit the device as launched, so it is never padded over chiplets nor folded
        self.chiplets: int = (
            1
            if kernel_map_entry in cudaCodeGen.cooperative_kernels
            else chiplet_count(kernel_map_entry, cudaCodeGen.backend, False, False, [])
        )
        self.grid_dims, self.chiplet_chunk = distribute_over_chiplets(
            kernel_map_entry, list(self.grid_dims), self.chiplets
        )
        self.grid_dims, self.grid_folded = fold_grid(
            cudaCodeGen.backend,
            list(self.grid_dims),
            list(self.block_dims),
            self.chiplets == 1 and kernel_map_entry not in cudaCodeGen.cooperative_kernels,
        )
        self.index_types: dict[str, dtypes.typeclass] = common.gpu_map_index_types(
            sdfg,
            kernel_parent_state,
            kernel_map_entry,
            cudaCodeGen._frame.symbols_defined_at(kernel_parent_state, kernel_map_entry),
        )

        if cudaCodeGen.backend not in ["cuda", "hip"]:
            raise ValueError(
                f"Unsupported backend '{cudaCodeGen.backend}' in ExperimentalCUDACodeGen. "
                "Only 'cuda' and 'hip' are supported."
            )


def persistent_blocks_function(
    kernel_name: str, kernel_entry: nodes.MapEntry, block_dims: list, dynsmem_size, backend: str, state_param: str
) -> str:
    """The definition of :func:`persistent_blocks_name` for a persistent kernel: the share of the device that its
    schedule asks for (``sm_fraction`` and ``blocks_per_sm`` of ``GPU_Persistent``), clamped to the blocks that are resident at
    once, which a grid barrier needs. A kernel that does not fit even once is an error, never a one-block launch; a
    failed occupancy query (e.g., an earlier kernel's fault) reports its own error instead."""
    threads = functools.reduce(lambda a, b: a * b, block_dims, 1)
    if symbolic.issymbolic(threads):
        raise ValueError(f"Persistent kernel {kernel_name}: the block size {block_dims} must be a constant")
    sm_attribute = "hipDeviceAttributeMultiprocessorCount" if backend == "hip" else "cudaDevAttrMultiProcessorCount"
    schedule = kernel_entry.map.schedule
    if schedule != dtypes.ScheduleType.GPU_Persistent:  # a cooperative device map takes the defaults
        schedule = dtypes.ScheduleType.GPU_Persistent()
    blocks = "per_sm" if schedule.blocks_per_sm is None else schedule.blocks_per_sm
    name = persistent_blocks_name(kernel_entry.map.label)
    return f"""
DACE_EXPORTED int {name}({state_param});
int {name}({state_param})
{{
    int device;
    DACE_GPU_CHECK({backend}GetDevice(&device));
    int sms;
    DACE_GPU_CHECK({backend}DeviceGetAttribute(&sms, {sm_attribute}, device));
    int per_sm = 0;
    gpuError_t query = {backend}OccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, {kernel_name}, {sym2cpp(threads)}, {sym2cpp(dynsmem_size)});
    if (query != (gpuError_t)0) {{
        throw std::runtime_error(std::string("Persistent kernel {kernel_name}: occupancy query failed: ") + gpuGetErrorString(query));
    }}
    if (per_sm <= 0) {{
        throw std::runtime_error("Persistent kernel {kernel_name} does not fit a multiprocessor even once");
    }}
    int requested = ((int) ceil({schedule.sm_fraction} * sms)) * {blocks};
    return std::min(std::max(1, requested), per_sm * sms);
}}
"""
