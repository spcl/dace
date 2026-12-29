# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import ctypes
import functools
import warnings
from io import StringIO
from typing import TYPE_CHECKING

import networkx as nx
import sympy
from ordered_set import OrderedSet

import dace
from dace import Memlet, dtypes, registry, subsets, symbolic
from dace import data as dt
from dace.codegen import common, compiler_family, cppunparse
from dace.codegen.codeobject import CodeObject
from dace.codegen.common import update_persistent_desc
from dace.codegen.dispatcher import DefinedType
from dace.codegen.prettycode import CodeIOStream
from dace.codegen.target import IllegalCopy, TargetCodeGenerator, make_absolute
from dace.codegen.targets import cpp
from dace.codegen.targets.cpp import (
    codeblock_to_cpp,
    cpp_array_expr,
    mangle_dace_state_struct_name,
    memlet_copy_to_absolute_strides,
    sym2cpp,
    synchronize_streams,
    unparse_cr,
)
from dace.codegen.targets.experimental_cpu import hands_on_unchanged
from dace.config import Config
from dace.frontend import operations
from dace.libraries.standard.nodes.sync import SyncScope, has_grid_sync, sync_code
from dace.sdfg import (
    SDFG,
    ScopeSubgraphView,
    SDFGState,
    has_dynamic_map_inputs,
    infer_types,
    is_array_stream_view,
    is_devicelevel_gpu,
    memlet_utils,
    nodes,
    scope_contains_scope,
)
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.scope import get_node_schedule
from dace.sdfg.state import ControlFlowRegion, ReturnBlock, StateSubgraphView, SymbolResolver, is_written
from dace.transformation import gpu_helpers
from dace.transformation import helpers as xfh
from dace.transformation.dataflow.add_threadblock_map import AddThreadBlockMap
from dace.transformation.passes import analysis as ap
from dace.transformation.passes import gpu_shared_memory, move_array_out_of_kernel
from dace.transformation.passes.gpu_specialization.read_range_elements_on_host import ReadRangeElementsOnHost
from dace.transformation.passes.gpu_specialization.tile_unsized_thread_block_maps import TileUnsizedThreadBlockMaps
from dace.transformation.passes.gpu_strided_maps import LowerStridedGPUMaps
from dace.transformation.passes.shared_memory_synchronization import (
    DefaultSharedMemorySync,
    publishes_to_later_work,
)

if TYPE_CHECKING:
    from dace.codegen.targets.cpu import CPUCodeGen
    from dace.codegen.targets.framecode import DaCeCodeGenerator

#: Host flags a device compiler must not be handed: warnings that only fire inside the CUDA headers,
#: position-independent code, which CMake already adds itself for a shared library, and GCC's switch for loops that
#: several threads share, which hipcc refuses and no device unit holds.
HOST_FLAGS_NOT_FORWARDED = frozenset({"-Wall", "-Wextra", "-fPIC", compiler_family.GNU_NO_STORE_RACES})


def forwarded_host_args() -> list[str]:
    """The host flags a ``.cu`` or ``.hip`` translation unit has to be built with as well.

    Most of what DaCe emits into one is host code -- the state struct, the kernel launchers, the
    stream setup -- and both it and the ``.cpp`` include the same header-only runtime. Compiling the
    two halves under different flags leaves two versions of the same inline function to pick from.
    """
    return [flag for flag in compiler_family.cpu_args().split() if flag not in HOST_FLAGS_NOT_FORWARDED]


def nvcc_host_flags(host_args: list[str]) -> list[str]:
    """``host_args`` as nvcc flags: each one wrapped in ``-Xcompiler``, except a forced include (``-include
    FILE``), which becomes nvcc's own ``--pre-include=FILE``.

    nvcc runs the host compiler twice, first to preprocess the ``.cu`` and then on the preprocessed
    ``.cudafe1.cpp``, and hands both runs every ``-Xcompiler`` flag. A wrapped ``-include`` therefore
    lands a second time in a file whose include guards are gone (``conflicting declaration 'typedef
    struct __fsid_t __fsid_t'`` from glibc), while ``--pre-include`` reaches the preprocessing run only.
    """
    flags: list[str] = []
    include_next = False
    for flag in host_args:
        if include_next:
            flags.append(f"--pre-include={flag}")
            include_next = False
        elif flag == "-include":
            include_next = True
        else:
            flags.append(f"-Xcompiler={flag}")
    return flags


def prod(iterable):
    return functools.reduce(sympy.Mul, iterable, 1)


def _expr(val):
    if isinstance(val, symbolic.SymExpr):
        return val.expr
    return val


#: Connectors through which memory engine copies and waits use an mbarrier in ``GPU_Shared`` memory
MBARRIER_CONNECTORS = ("_tma_bar", "_tma_bar_out", "_bar")


def synchronized_by_mbarrier(state: SDFGState, node: nodes.AccessNode) -> bool:
    """Whether memory engine operations (copies, waits, and what initializes or invalidates their mbarriers) order the
    first access of ``node`` in ``state``: they synchronize through the mbarrier and need no ``__syncthreads()`` before
    them. The first access is what writes the node or runs before it, or else its reads."""
    before = state.in_edges(node)
    if before:
        return all(
            isinstance(e.src, nodes.Tasklet)
            and any(c in MBARRIER_CONNECTORS for c in (*e.src.in_connectors, *e.src.out_connectors))
            for e in before
        )
    reads = state.out_edges(node)
    return bool(reads) and all(state.memlet_path(e)[-1].dst_conn in MBARRIER_CONNECTORS for e in reads)


def _stream_aliases(sdfg: SDFG, name: str) -> tuple[list[dt.Stream], bool]:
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
            aliases, popped = _stream_aliases(owner, name)
            if popped:
                for alias in aliases:
                    alias._use_gpu_queue = True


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
        # one is not ours to free. Only device memory comes from the pool
        pooled = OrderedSet(
            a
            for a in pooled
            if sdfg.arrays[a].lifetime == dtypes.AllocationLifetime.Global
            and sdfg.arrays[a].storage == dtypes.StorageType.GPU_Global
        )
        if reachability is None:
            reachability = ap.StateReachability().apply_pass(top_sdfg, {})
            access_nodes = ap.FindAccessStates().apply_pass(top_sdfg, {})
        record_pool_releases(sdfg, pooled, reachability[sdfg.cfg_id], access_nodes[sdfg.cfg_id], pool_release)
    return has_pool


def record_pool_releases(
    sdfg: SDFG, pooled: OrderedSet, reachable: dict, access_sets: dict, pool_release: dict
) -> None:
    """Release every array of ``pooled`` after the last state that accesses it. An array without such a state, or with
    one that a call may skip or repeat, is freed at the end of its lifetime."""
    for state in sdfg.states():
        # Arrays no state reachable from this one accesses are released in this one. A state in a loop reaches
        # itself, so an array its body uses is not released inside the loop, where the next iteration needs it.
        last_state_arrays = OrderedSet(
            s for s in access_sets if s in pooled and state in access_sets[s] and not access_sets[s] & reachable[state]
        )
        if last_state_arrays and not runs_once_in_every_call(state):
            continue
        for aname in last_state_arrays:
            pool_release[(sdfg, aname)] = release_point(state, aname)


def runs_once_in_every_call(state: SDFGState) -> bool:
    """Whether every call of the program runs ``state`` exactly once if ``state`` cannot reach itself: a state of the
    outermost SDFG that lies on each path through it."""
    sdfg = state.sdfg
    if state.parent_graph is not sdfg or sdfg.parent_sdfg is not None:
        return False
    if any(isinstance(block, ReturnBlock) for block in sdfg.all_control_flow_blocks()):
        return False
    if state is sdfg.start_block:
        return True
    others = sdfg.nx.copy()
    others.remove_node(state)
    skipping = nx.descendants(others, sdfg.start_block) | {sdfg.start_block}
    return not any(sink in skipping for sink in sdfg.sink_nodes())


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


def cpu_to_gpu_cpred(sdfg, state, src_node, dst_node):
    """Copy predicate from CPU to GPU that determines when a copy is illegal.
    Returns True if copy is illegal, False otherwise.
    """
    if isinstance(sdfg.arrays[src_node.data], dt.Scalar):
        return False
    return True


@registry.autoregister_params(name="cuda")
class CUDACodeGen(TargetCodeGenerator):
    """GPU (CUDA/HIP) code generator."""

    target_name = "cuda"
    title = "CUDA"

    def __init__(self, frame_codegen: "DaCeCodeGenerator", sdfg: SDFG):
        self._frame = frame_codegen
        self._dispatcher = frame_codegen.dispatcher
        dispatcher = self._dispatcher

        self.create_grid_barrier = False
        self.extra_nsdfg_args = []
        self._extra_nsdfg_arg_owner = {}
        self._in_device_code = False
        self._cpu_codegen: CPUCodeGen | None = None
        self._block_dims = None
        self._grid_dims = None
        # Number of chiplets the grid of the kernel being generated is distributed over
        # (1 when the distribution does not apply, see ``chiplet_count``)
        self._kernel_chiplet_count = 1
        # Number of thread-blocks of the first grid dimension every chiplet owns (see ``chiplet_count``)
        self._kernel_chiplet_chunk = 1
        self._kernel_map = None
        self._kernel_state = None
        self._kernel_grid_conditions: list[str] = []
        self._scope_has_collaborative_copy = False
        # Thread-block maps whose body every thread of the block runs (no guard)
        self._whole_warp_scopes: set[nodes.EntryNode] = set()
        # Whether the current kernel synchronizes its grid: only then is it launched cooperatively
        self._kernel_syncs_grid = False
        self._localcode = CodeIOStream()
        self._globalcode = CodeIOStream()
        self._initcode = CodeIOStream()
        self._exitcode = CodeIOStream()
        self._global_sdfg: SDFG = sdfg
        self._toplevel_schedule = None
        # True while generating an SDFG nested below the one whose schedule established the current
        # device-level scope, i.e. no longer the kernel's own state machine.
        self._below_toplevel_sdfg = False
        self._arglists: dict[nodes.MapEntry, dict[str, dt.Data]] = {}
        """
        # Keep track of which kernels got a threadBlock map inserted
        self._kernels_with_inserted_tb_maps: Set[nodes.MapEntry] = set()
        """

        # Keep track of current "scope entry/exit" code streams for extra
        # code generation
        self.scope_entry_stream = self._initcode
        self.scope_exit_stream = self._exitcode

        self._cuda_streams, self._cuda_events = 0, 0

        # Positions at which to deallocate memory pool arrays
        self.pool_release: dict[tuple[SDFG, str], tuple[SDFGState, set[nodes.Node]]] = {}
        # Every pooled array released early, which the end of its lifetime must not free again
        self.pool_released_early: OrderedSet[tuple[SDFG, str]] = OrderedSet()
        self.has_pool = False

        # Register dispatchers
        self._cpu_codegen = dispatcher.get_generic_node_dispatcher()

        # Register additional CUDA dispatchers
        dispatcher.register_map_dispatcher(dtypes.GPU_SCHEDULES, self)

        dispatcher.register_node_dispatcher(self, self.node_dispatch_predicate)

        dispatcher.register_state_dispatcher(self, self.state_dispatch_predicate)

        gpu_storage = [dtypes.StorageType.GPU_Global, dtypes.StorageType.GPU_Shared, dtypes.StorageType.CPU_Pinned]
        dispatcher.register_array_dispatcher(gpu_storage, self)
        dispatcher.register_array_dispatcher(dtypes.StorageType.CPU_Pinned, self)

        for storage in gpu_storage:
            for other_storage in dtypes.StorageType:
                dispatcher.register_copy_dispatcher(storage, other_storage, None, self)
                dispatcher.register_copy_dispatcher(other_storage, storage, None, self)

        # Register illegal copies
        cpu_unpinned_storage = [dtypes.StorageType.CPU_Heap, dtypes.StorageType.CPU_ThreadLocal]
        gpu_private_storage = [dtypes.StorageType.GPU_Shared]
        illegal_copy = IllegalCopy()
        for st in cpu_unpinned_storage:
            for gst in gpu_private_storage:
                dispatcher.register_copy_dispatcher(st, gst, None, illegal_copy)
                dispatcher.register_copy_dispatcher(gst, st, None, illegal_copy)
        for st in cpu_unpinned_storage:
            for sched_type in [dtypes.ScheduleType.GPU_Device, dtypes.ScheduleType.GPU_ThreadBlock]:
                # NOTE: Only reading to GPU has an exception (for Scalar inputs)
                dispatcher.register_copy_dispatcher(
                    st, dtypes.StorageType.Register, sched_type, illegal_copy, predicate=cpu_to_gpu_cpred
                )
                dispatcher.register_copy_dispatcher(dtypes.StorageType.Register, st, sched_type, illegal_copy)
        # End of illegal copies
        # End of dispatcher registration
        ######################################

    def _emit_sync(self, codestream: CodeIOStream):
        if Config.get_bool("compiler", "cuda", "syncdebug"):
            codestream.write(
                f"""DACE_GPU_CHECK({self.backend}GetLastError());
            DACE_GPU_CHECK({self.backend}DeviceSynchronize());"""
            )

    def preprocess(self, sdfg: SDFG) -> None:
        # Determine GPU backend
        self.backend = common.get_gpu_backend()
        self.language = "cu" if self.backend == "cuda" else "cpp"

        # Streams popped on the device become work queues, which every use must agree on
        mark_device_queues(sdfg)
        target_type = "" if self.backend == "cuda" else self.backend
        self._codeobject = CodeObject(
            sdfg.name + "_" + "cuda", "", self.language, CUDACodeGen, "CUDA", target_type=target_type
        )

        # Before the streams and events are assigned, which order the copy of an element from the device
        ReadRangeElementsOnHost().apply_pass(sdfg, {})

        # Maps that run in strides of the thread block or the grid become loops in maps of the block or grid. Before
        # arrays move out of the kernel, so that they get a slice per thread rather than one per iteration, whose number
        # may be unknown at launch.
        LowerStridedGPUMaps().apply_pass(sdfg, {})

        # A kernel allocates neither GPU_Global memory nor dynamically sized registers. Before thread-block maps are
        # added, so that a lifted size names no tile symbol.
        move_arrays = move_array_out_of_kernel.MoveArrayOutOfKernel()
        move_arrays.raise_on_unsupported = False
        if move_arrays.apply_pass(sdfg, {}) is not None:
            # The moved arrays bring new connectors and access nodes, which code generation already typed for the rest.
            infer_types.infer_connector_types(sdfg)
            infer_types.set_default_schedule_and_storage_types(sdfg, None)

        # A launch evaluates the size of every thread-block map
        TileUnsizedThreadBlockMaps().apply_pass(sdfg, {})

        # TODO: Below implementation is a bit wasteful to iterate over all nodes.
        # Better: Do this in a dedicated pass and do not e.g. recurse further into
        # a GPU_Device-scheduled map.
        # Identify kernels with inserted GPU_ThreadBlock-scheduled maps
        old_nodes = {node for node, _ in sdfg.all_nodes_recursive()}

        sdfg.apply_transformations_once_everywhere(
            AddThreadBlockMap,
        )

        new_nodes = {node for node, _ in sdfg.all_nodes_recursive()} - old_nodes

        self._kernels_with_inserted_tb_maps = {
            n for n in new_nodes if isinstance(n, nodes.MapEntry) and n.schedule == dtypes.ScheduleType.GPU_Device
        }

        # Place the shared memory of every kernel in static or dynamic shared memory. Dynamic shared memory is a flat
        # buffer per kernel, which every function of the file refers to through one declaration.
        shared_memory_plans = gpu_shared_memory.plan_gpu_shared_memory(sdfg)
        if any(plan.levels for plan in shared_memory_plans.values()):
            self._globalcode.write(
                f"extern __shared__ __align__({gpu_shared_memory.DYNAMIC_SHARED_MEMORY_ALIGNMENT}) "
                f"uint8_t {_DYNAMIC_SHARED_MEMORY_SYMBOL}[];\n"
            )

        # Find GPU<->GPU strided copies that cannot be represented by a single copy command
        for e, state in list(sdfg.all_edges_recursive()):
            if isinstance(e.src, nodes.AccessNode) and isinstance(e.dst, nodes.AccessNode) and (not e.data.is_empty()):
                nsdfg = state.parent
                # Setting a reference (``set`` connector) only assigns a pointer, it is not a copy.
                if e.dst_conn == "set" and isinstance(e.dst.desc(nsdfg), dt.Reference):
                    continue
                if (
                    e.src.desc(nsdfg).storage == dtypes.StorageType.GPU_Global
                    and e.dst.desc(nsdfg).storage == dtypes.StorageType.GPU_Global
                ):
                    # NOTE: If possible `memlet_copy_to_absolute_strides()` will collapse a
                    #   ND copy into a 1D copy if the memory is contiguous. In that case
                    #   `copy_shape` will only have one element.
                    copy_shape, src_strides, dst_strides, _, _ = memlet_copy_to_absolute_strides(
                        None, nsdfg, state, e, e.src, e.dst
                    )
                    dims = len(copy_shape)

                    # Skip supported copy types
                    if dims == 1:
                        # NOTE: We do not check if the stride is `1`. See `_emit_copy()` for more.
                        continue
                    elif dims == 2:
                        # Because `memlet_copy_to_absolute_strides()` handles contiguous copies
                        #  transparently, we only have to check if we have FORTRAN or C order.
                        #  If we do not have them, then we have to turn this into a Map.
                        is_fortran_order = src_strides[0] == 1 and dst_strides[0] == 1
                        is_c_order = src_strides[-1] == 1 and dst_strides[-1] == 1
                        if is_c_order or is_fortran_order:
                            continue

                        # NOTE: Special case of continuous copy
                        # Example: dcol[0:I, 0:J, k] -> datacol[0:I, 0:J]
                        # with copy shape [I, J] and strides [J*K, K], [J, 1]
                        if src_strides[-1] != 1 or dst_strides[-1] != 1:
                            try:
                                is_src_cont = src_strides[0] / src_strides[1] == copy_shape[1]
                                is_dst_cont = dst_strides[0] / dst_strides[1] == copy_shape[1]
                            except (TypeError, ValueError):
                                is_src_cont = False
                                is_dst_cont = False
                            if is_src_cont and is_dst_cont:
                                continue

                    elif dims > 2:
                        # Any higher dimensional copies must be C order. If not turn it
                        #  into a copy map.
                        if src_strides[-1] == 1 and dst_strides[-1] == 1:
                            continue

                    if not Config.get("compiler", "cuda", "allow_implicit_memlet_to_map"):
                        raise RuntimeError(
                            f'Tried to implicitly convert edge "{e}" into a Map, but this is not allowed.'
                        )

                    try:
                        memlet_utils.memlet_to_map(
                            edge=e,
                            state=state,
                            sdfg=nsdfg,
                            ignore_strides=True,
                        )
                    except ValueError:  # If transformation doesn't match, continue normally
                        continue

        # Annotate CUDA streams and events
        self._cuda_streams, self._cuda_events = self._compute_cudastreams(sdfg)

        # Stream-unaware GPU callbacks -> default stream (see method).
        self._default_stream_unaware_gpu_callbacks(sdfg)

        # Find points where memory should be released to the memory pool
        self._compute_pool_release(sdfg)

        # Write GPU context to state structure
        # Deliberately declared WITHOUT an initializer: CompiledSDFG.get_state_struct() recovers
        # the layout by parsing these declarations, and its field regex is anchored at the end of
        # the declaration, so a `= nullptr` suffix stops the parse dead and silently drops every
        # field after this one. The pointer is zeroed by value-initializing the whole state
        # (`new T()` in framecode) instead, which DACE_GPU_CHECK relies on.
        self._frame.statestruct.append("dace::cuda::Context *gpu_context;")

        # Collect all defined symbols and argument lists with one traversal
        shared_transients = {}
        for state, node, defined_syms in sdutil.traverse_sdfg_with_defined_symbols(sdfg, recursive=True):
            if isinstance(node, nodes.MapEntry) and node.map.schedule in dtypes.GPU_KERNEL_SCHEDULES:
                if state.parent not in shared_transients:
                    shared_transients[state.parent] = state.parent.shared_transients()
                self._arglists[node] = state.scope_subgraph(node).arglist(defined_syms, shared_transients[state.parent])

    def _compute_pool_release(self, top_sdfg: SDFG):
        """
        Computes positions in the code generator where a memory pool array is no longer used and
        ``backendFreeAsync`` should be called to release it.

        :param top_sdfg: The top-level SDFG to traverse.
        """
        if compute_pool_release(top_sdfg, self.pool_release):
            self.has_pool = True
        self.pool_released_early = OrderedSet(self.pool_release)

    # Generate final code
    def get_generated_codeobjects(self):
        fileheader = CodeIOStream()

        self._frame.generate_fileheader(self._global_sdfg, fileheader, "cuda")

        initcode = CodeIOStream()
        for sd in self._global_sdfg.all_sdfgs_recursive():
            if None in sd.init_code:
                initcode.write(codeblock_to_cpp(sd.init_code[None]), sd)
            if "cuda" in sd.init_code:
                initcode.write(codeblock_to_cpp(sd.init_code["cuda"]), sd)
        initcode.write(self._initcode.getvalue())

        exitcode = CodeIOStream()
        for sd in self._global_sdfg.all_sdfgs_recursive():
            if None in sd.exit_code:
                exitcode.write(codeblock_to_cpp(sd.exit_code[None]), sd)
            if "cuda" in sd.exit_code:
                exitcode.write(codeblock_to_cpp(sd.exit_code["cuda"]), sd)
        exitcode.write(self._exitcode.getvalue())

        if self.backend == "cuda":
            backend_header = "cuda_runtime.h"
        elif self.backend == "hip":
            backend_header = "hip/hip_runtime.h"
        else:
            raise NameError(f'GPU backend "{self.backend}" not recognized')

        params_comma = self._global_sdfg.init_signature(free_symbols=self._frame.free_symbols(self._global_sdfg))
        if params_comma:
            params_comma = ", " + params_comma

        pool_header = ""
        if self.has_pool:
            poolcfg = int(Config.get("compiler", "cuda", "mempool_release_threshold"))
            pool_header = """
    {backend}MemPool_t __dace_mempool;
    DACE_GPU_CHECK({backend}DeviceGetDefaultMemPool(&__dace_mempool, __dace_device));
    uint64_t __dace_mempool_release_threshold = {poolcfg_threshold};
    DACE_GPU_CHECK({backend}MemPoolSetAttribute(__dace_mempool, {backend}MemPoolAttrReleaseThreshold, &__dace_mempool_release_threshold));
""".format(backend=self.backend, poolcfg_threshold=("UINT64_MAX" if poolcfg == -1 else poolcfg))

        self._codeobject.code = """
#include <{backend_header}>
#include <dace/dace.h>

{file_header}

DACE_EXPORTED int __dace_init_cuda({sdfg_state_name} *__state{params});
DACE_EXPORTED int __dace_exit_cuda({sdfg_state_name} *__state);
DACE_EXPORTED int __dace_gpu_last_error({sdfg_state_name} *__state);
DACE_EXPORTED void __dace_gpu_drain_error({sdfg_state_name} *__state);
DACE_EXPORTED bool __dace_gpu_set_stream({sdfg_state_name} *__state, int streamid, gpuStream_t stream);
DACE_EXPORTED void __dace_gpu_set_all_streams({sdfg_state_name} *__state, gpuStream_t stream);

{other_globalcode}

int __dace_init_cuda({sdfg_state_name} *__state{params}) {{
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

    // One GPU per process, selected here and never changed, so the memory pool, every kernel and
    // every library handle share it. Which physical GPU is the process's business: the visible-
    // devices variable renumbers what it exposes, so a rank's own GPU is device 0. An ordinal
    // fixed at codegen time cannot do that -- every rank shares one build.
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
        DACE_GPU_CHECK({backend}StreamCreateWithFlags(&__state->gpu_context->internal_streams[i], {backend}StreamNonBlocking));
        __state->gpu_context->streams[i] = __state->gpu_context->internal_streams[i]; // Allow for externals to modify streams
    }}
    for(int i = 0; i < {nevents}; ++i) {{
        DACE_GPU_CHECK({backend}EventCreateWithFlags(&__state->gpu_context->events[i], {backend}EventDisableTiming));
    }}

    {initcode}

    return 0;
}}

int __dace_exit_cuda({sdfg_state_name} *__state) {{
    {exitcode}

    // Synchronize and check for CUDA errors
    int __err = static_cast<int>(__state->gpu_context->lasterror);
    if (__err == 0)
        __err = static_cast<int>({backend}DeviceSynchronize());

    // Destroy {backend} streams and events
    for(int i = 0; i < {nstreams}; ++i) {{
        DACE_GPU_CHECK({backend}StreamDestroy(__state->gpu_context->internal_streams[i]));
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
            sdfg_state_name=mangle_dace_state_struct_name(self._global_sdfg),
            initcode=initcode.getvalue(),
            exitcode=exitcode.getvalue(),
            other_globalcode=self._globalcode.getvalue(),
            localcode=self._localcode.getvalue(),
            file_header=fileheader.getvalue(),
            nstreams=max(1, self._cuda_streams),
            nevents=max(1, self._cuda_events),
            backend=self.backend,
            backend_header=backend_header,
            pool_header=pool_header,
        )

        return [self._codeobject]

    def node_dispatch_predicate(self, sdfg, state, node):
        # NOTE: Works on nodes and scopes
        if isinstance(node, (nodes.EntryNode, nodes.ExitNode, nodes.LibraryNode)):
            if node.schedule in dtypes.GPU_SCHEDULES:
                return True
        if self._in_device_code:
            return True
        return False

    def state_dispatch_predicate(self, sdfg, state):
        if self._toplevel_schedule in dtypes.GPU_SCHEDULES:
            return True
        for node in state.sink_nodes():
            if hasattr(node, "_cuda_stream"):
                return True
            else:
                for e in state.in_edges(node):
                    if hasattr(e.src, "_cuda_stream"):
                        return True
        for s, _ in self.pool_release.values():
            if s is state:
                return True
        return False

    @property
    def has_initializer(self):
        return True

    @property
    def has_finalizer(self):
        return True

    @staticmethod
    def cmake_options():
        options = []

        # Override CUDA toolkit
        if Config.get("compiler", "cuda", "path"):
            options.append(
                '-DCUDA_TOOLKIT_ROOT_DIR="{}"'.format(Config.get("compiler", "cuda", "path").replace("\\", "/"))
            )

        # Get CUDA architectures from configuration
        backend = common.get_gpu_backend()
        timeout = Config.get("compiler", "cuda", "gpu_queue_timeout_ns")
        if not 0 <= timeout < 2**64:
            raise ValueError("compiler.cuda.gpu_queue_timeout_ns must be a nonnegative 64-bit unsigned integer")
        timeout_flags = []
        if timeout != Config.get_default("compiler", "cuda", "gpu_queue_timeout_ns"):
            timeout_flags.append(f"-DDACE_GPUQUEUE_TIMEOUT_NS={timeout}ull")
        if backend == "cuda":
            if cuda_arch := Config.get("compiler", "cuda", "cuda_arch"):
                # A CUDA architecture was provided so use it.
                cuda_arch = cuda_arch.split(",")
                cuda_arch = [ca for ca in map(str.strip, cuda_arch) if len(ca) > 0]
                options.append(f'-DDACE_CUDA_ARCHITECTURES_DEFAULT="{";".join(cuda_arch)}"')

            # One ``-Xcompiler`` per flag, since nvcc splits the comma-separated form on commas.
            # CMake hands nvcc nothing from CMAKE_CXX_FLAGS, so this is the only route.
            flags = " ".join(
                timeout_flags + [Config.get("compiler", "cuda", "args")] + nvcc_host_flags(forwarded_host_args())
            )
            options.append(f'-DCMAKE_CUDA_FLAGS="{flags}"')

        if backend == "hip":
            if hip_arch := Config.get("compiler", "cuda", "hip_arch"):
                # HIP architecture was given.
                hip_arch = hip_arch.split(",")
                hip_arch = [ha for ha in map(str.strip, hip_arch) if len(ha) > 0]
                options.append(f'-DDACE_HIP_ARCHITECTURES_DEFAULT="{";".join(hip_arch)}"')

            # No wrapping: hipcc is one driver, with no separate host compiler to forward to.
            flags = " ".join(timeout_flags + [Config.get("compiler", "cuda", "hip_args")] + forwarded_host_args())
            options.append(f'-DCMAKE_HIP_FLAGS="{flags}"')

        if Config.get("compiler", "cpu", "executable"):
            host_compiler = make_absolute(Config.get("compiler", "cpu", "executable"))
            options.append(f'-DCUDA_HOST_COMPILER="{host_compiler}"')

        return options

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
    ) -> None:
        fsymbols = self._frame.symbols_and_constants(sdfg)
        # NOTE: `dfg` (state) will be None iff `nodedesc` is non-free symbol dependent
        # (see `DaCeCodeGenerator.determine_allocation_lifetime` in `dace.codegen.targets.framecode`).
        # We add the `dfg is not None` check because the `sdutils.is_nonfree_sym_dependent` check will fail if
        # `nodedesc` is a View and `dfg` is None.
        if dfg and not sdutil.is_nonfree_sym_dependent(node, nodedesc, dfg, fsymbols):
            raise NotImplementedError(
                "The declare_array method should only be used for variables "
                "that must have their declaration and allocation separate."
            )

        ptrname = self.ptr(node.data, nodedesc, sdfg)

        # Check if array is already declared
        if self._dispatcher.declared_arrays.has(ptrname):
            return

        result_decl = StringIO()
        ctypedef = f"{nodedesc.dtype.ctype} *"
        dataname = node.data

        # Different types of GPU arrays
        if nodedesc.storage == dtypes.StorageType.GPU_Global or nodedesc.storage == dtypes.StorageType.CPU_Pinned:
            result_decl.write(f"{ctypedef} {dataname};\n")
            self._dispatcher.declared_arrays.add(dataname, DefinedType.Pointer, ctypedef)
        elif gpu_shared_memory.is_dynamic_shared_memory_buffer(nodedesc):
            result_decl.write(f"{ctypedef} {dataname};\n")
            self._dispatcher.declared_arrays.add(dataname, DefinedType.Pointer, ctypedef)
        elif nodedesc.storage == dtypes.StorageType.GPU_Shared:
            raise NotImplementedError(
                f'Shared memory container "{dataname}" is placed in static shared memory, which '
                "requires a size known before the kernel starts"
            )
        elif nodedesc.storage == dtypes.StorageType.Register:
            raise ValueError("Dynamic allocation of registers not allowed")
        else:
            raise NotImplementedError("CUDA: Unimplemented storage type " + str(nodedesc.storage))

        declaration_stream.write(result_decl.getvalue(), cfg, state_id, node)

    def _reset_shared(
        self,
        dataname: str,
        nodedesc: dt.Data,
        cfg: ControlFlowRegion,
        state_id: int,
        node: nodes.AccessNode,
        stream: CodeIOStream | StringIO,
    ) -> None:
        """Emits the zero-initialization of a shared memory container by the threads of a block."""
        arrsize = nodedesc.total_size
        if symbolic.issymbolic(arrsize):
            raise NotImplementedError(
                f'Zero-initializing shared memory container "{dataname}" requires a constant size (got {arrsize})'
            )
        code = "dace::ResetShared<{type}, {block_size}, {elements}, 1, false>::Reset({ptr});\n".format(
            type=nodedesc.dtype.ctype,
            block_size=", ".join(_topy(self._block_dims)),
            ptr=dataname,
            elements=sym2cpp(arrsize),
        )
        if isinstance(stream, CodeIOStream):
            stream.write(code, cfg, state_id, node)
        else:
            stream.write(code)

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
    ) -> None:
        dataname = self.ptr(node.data, nodedesc, sdfg)

        try:
            self._dispatcher.defined_vars.get(dataname)
            return
        except KeyError:
            pass  # The variable was not defined, we can continue

        # Check if array is already declared
        declared = False
        try:
            self._dispatcher.declared_arrays.get(dataname)
            declared = True  # Array was already declared in this or upper scopes
        except KeyError:  # Array not declared yet
            pass

        if isinstance(nodedesc, dace.data.Stream):
            return self.allocate_stream(
                sdfg, cfg, dfg, state_id, node, nodedesc, function_stream, declaration_stream, allocation_stream
            )
        elif isinstance(nodedesc, dace.data.View):
            self._cpu_codegen.allocate_view(
                sdfg, cfg, dfg, state_id, node, function_stream, declaration_stream, allocation_stream
            )
            if node.setzero and nodedesc.storage == dtypes.StorageType.GPU_Shared:
                # A shared memory container placed in dynamic shared memory is a view, zeroed where it is allocated
                self._reset_shared(dataname, nodedesc, cfg, state_id, node, allocation_stream)
            return
        elif isinstance(nodedesc, dace.data.Reference):
            return self._cpu_codegen.allocate_reference(
                sdfg, cfg, dfg, state_id, node, function_stream, declaration_stream, allocation_stream
            )

        if nodedesc.lifetime.outlives_call:
            nodedesc = update_persistent_desc(nodedesc, sdfg)

        result_decl = StringIO()
        result_alloc = StringIO()
        arrsize = nodedesc.total_size
        is_dynamically_sized = symbolic.issymbolic(arrsize, sdfg.constants)
        arrsize_malloc = f"{sym2cpp(arrsize)} * sizeof({nodedesc.dtype.ctype})"
        ctypedef = f"{nodedesc.dtype.ctype} *"

        # Different types of GPU arrays
        if nodedesc.storage == dtypes.StorageType.GPU_Global:
            if not declared:
                result_decl.write(f"{ctypedef} {dataname};\n")
            self._dispatcher.defined_vars.add(dataname, DefinedType.Pointer, ctypedef)

            if nodedesc.pool:
                cudastream = common.gpu_stream_expr(getattr(node, "_cuda_stream", "nullptr"))
                result_alloc.write(
                    f"DACE_GPU_CHECK({self.backend}MallocAsync((void**)&{dataname}, {arrsize_malloc}, {cudastream}));\n"
                )
                self._emit_sync(result_alloc)
            else:
                # Strides are left to the user's discretion
                result_alloc.write(f"DACE_GPU_CHECK({self.backend}Malloc((void**)&{dataname}, {arrsize_malloc}));\n")

            if node.setzero:
                # On the stream of the kernels: one queued on the default stream is not ordered before theirs
                cudastream = common.gpu_stream_expr(getattr(node, "_cuda_stream", "nullptr"))
                result_alloc.write(
                    f"DACE_GPU_CHECK({self.backend}MemsetAsync({dataname}, 0, {arrsize_malloc}, {cudastream}));\n"
                )
            if isinstance(nodedesc, dt.Array) and nodedesc.start_offset != 0:
                result_alloc.write(f"{dataname} += {cpp.sym2cpp(nodedesc.start_offset)};\n")
        elif nodedesc.storage == dtypes.StorageType.CPU_Pinned:
            if not declared:
                result_decl.write(f"{ctypedef} {dataname};\n")
            self._dispatcher.defined_vars.add(dataname, DefinedType.Pointer, ctypedef)

            # Strides are left to the user's discretion
            result_alloc.write(f"DACE_GPU_CHECK({self.backend}MallocHost((void**)&{dataname}, {arrsize_malloc}));\n")
            if node.setzero:
                result_alloc.write(f"memset({dataname}, 0, {arrsize_malloc});\n")
            if nodedesc.start_offset != 0:
                result_alloc.write(f"{dataname} += {cpp.sym2cpp(nodedesc.start_offset)};\n")
        elif gpu_shared_memory.is_dynamic_shared_memory_buffer(nodedesc):
            # The flat buffer of dynamic shared memory that the kernel's dynamic containers view
            if not declared:
                result_decl.write(f"{ctypedef} {dataname};\n")
            result_alloc.write(f"{dataname} = {_DYNAMIC_SHARED_MEMORY_SYMBOL};\n")
            self._dispatcher.defined_vars.add(dataname, DefinedType.Pointer, ctypedef)
        elif nodedesc.storage == dtypes.StorageType.GPU_Shared:
            if is_dynamically_sized:
                raise NotImplementedError(
                    f'Shared memory container "{dataname}" of size {arrsize} is placed in static '
                    "shared memory, which requires a constant size. Place it in dynamic shared "
                    "memory with `StorageType.GPU_Shared(dynamic=True)`."
                )
            if nodedesc.start_offset != 0:
                raise NotImplementedError("Start offset unsupported for shared memory")
            result_decl.write(
                f"__shared__ __align__({gpu_shared_memory.STATIC_SHARED_MEMORY_ALIGNMENT}) {nodedesc.dtype.ctype} "
                f"{dataname}[{sym2cpp(arrsize)}];\n"
            )
            self._dispatcher.defined_vars.add(dataname, DefinedType.Pointer, ctypedef)
            if node.setzero:
                self._reset_shared(dataname, nodedesc, cfg, state_id, node, result_alloc)
        elif nodedesc.storage == dtypes.StorageType.Register:
            if is_dynamically_sized:
                raise ValueError("Dynamic allocation of registers not allowed")
            if nodedesc.start_offset != 0:
                raise NotImplementedError("Start offset unsupported for registers")
            szstr = " = {0}" if node.setzero else ""
            result_decl.write(f"{nodedesc.dtype.ctype} {dataname}[{sym2cpp(arrsize)}]{szstr};\n")
            self._dispatcher.defined_vars.add(dataname, DefinedType.Pointer, ctypedef)
        else:
            raise NotImplementedError("CUDA: Unimplemented storage type " + str(nodedesc.storage))

        declaration_stream.write(result_decl.getvalue(), cfg, state_id, node)
        allocation_stream.write(result_alloc.getvalue(), cfg, state_id, node)

    def allocate_stream(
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
    ) -> None:
        dataname = node.data
        allocname = self.ptr(dataname, nodedesc, sdfg)
        if nodedesc.storage == dtypes.StorageType.GPU_Shared and nodedesc._use_gpu_queue:
            # A work queue of the thread block, in shared memory, set up by the whole block
            capacity = nodedesc.buffer_size
            if symbolic.issymbolic(capacity, sdfg.constants):
                raise NotImplementedError(
                    f'Shared-memory stream "{dataname}" needs a constant buffer size, not {capacity}'
                )
            capacity = max(32, 1 << (int(capacity) - 1).bit_length())
            ctype = nodedesc.dtype.ctype
            ctypedef = f"dace::GPUQueue<{ctype}, true>"
            self._dispatcher.defined_vars.add(allocname, DefinedType.Stream, ctypedef, allow_shadowing=True)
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
            self._dispatcher.defined_vars.add(allocname, DefinedType.Stream, ctypedef)

            if is_array_stream_view(sdfg, dfg, node):
                edges = dfg.out_edges(node)
                if len(edges) > 1:
                    raise NotImplementedError("Cannot handle streams writing to multiple arrays.")

                fmtargs["ptr"] = (
                    nodedesc.sink + " + " + cpp_array_expr(sdfg, edges[0].data, with_brackets=False, codegen=self)
                )

                # Assuming 1D subset of sink/src
                # sym2cpp(edges[0].data.subset[-1])
                fmtargs["size"] = sym2cpp(nodedesc.buffer_size)

                # (important) Ensure GPU array is allocated before the stream
                datanode = dfg.out_edges(node)[0].dst
                sinkdesc = sdfg.arrays[datanode.data]
                self._dispatcher.dispatch_allocate(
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
                self._globalcode.write(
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
                self._dispatcher.defined_vars.add(allocname, DefinedType.Stream, ctypedef, allow_shadowing=True)
                function_stream.write(
                    "DACE_EXPORTED void __dace_alloc_{location}(uint32_t size, dace::GPUQueue<{type}>& result);".format(
                        **fmtargs
                    ),
                    cfg,
                    state_id,
                    node,
                )
                self._globalcode.write(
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
                self._globalcode.write(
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

    def deallocate_stream(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.AccessNode,
        nodedesc: dt.Data,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        dataname = self.ptr(node.data, nodedesc, sdfg)
        if nodedesc.storage == dtypes.StorageType.GPU_Global:
            if is_array_stream_view(sdfg, dfg, node):
                callsite_stream.write(f"DACE_GPU_CHECK(dace::FreeGPUArrayStreamView({dataname}));", cfg, state_id, node)
            else:
                callsite_stream.write(f"DACE_GPU_CHECK(dace::FreeGPUStream({dataname}));", cfg, state_id, node)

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
    ) -> None:
        dataname = self.ptr(node.data, nodedesc, sdfg)
        if isinstance(nodedesc, dt.Array) and nodedesc.start_offset != 0:
            dataname = f"({dataname} - {cpp.sym2cpp(nodedesc.start_offset)})"

        if self._dispatcher.declared_arrays.has(dataname):
            is_global = nodedesc.lifetime.outlives_sdfg
            self._dispatcher.declared_arrays.remove(dataname, is_global=is_global)

        if isinstance(nodedesc, dace.data.Stream):
            return self.deallocate_stream(sdfg, cfg, dfg, state_id, node, nodedesc, function_stream, callsite_stream)
        elif isinstance(nodedesc, (dace.data.View, dace.data.Reference)):
            # Views and references do not own their memory.
            return

        if nodedesc.storage == dtypes.StorageType.GPU_Global:
            if nodedesc.pool:
                if (sdfg, node.data) not in self.pool_released_early:  # If pooled, freed somewhere else
                    cudastream = common.gpu_stream_expr(getattr(node, "_cuda_stream", "nullptr"))
                    callsite_stream.write(
                        "DACE_GPU_CHECK(%sFreeAsync(%s, %s));\n" % (self.backend, dataname, cudastream),
                        cfg,
                        state_id,
                        node,
                    )
            else:
                callsite_stream.write(f"DACE_GPU_CHECK({self.backend}Free({dataname}));\n", cfg, state_id, node)
            callsite_stream.write(f"{self.ptr(node.data, nodedesc, sdfg)} = nullptr;\n", cfg, state_id, node)
        elif nodedesc.storage == dtypes.StorageType.CPU_Pinned:
            callsite_stream.write(f"DACE_GPU_CHECK({self.backend}FreeHost({dataname}));\n", cfg, state_id, node)
            callsite_stream.write(f"{self.ptr(node.data, nodedesc, sdfg)} = nullptr;\n", cfg, state_id, node)
        elif nodedesc.storage == dtypes.StorageType.GPU_Shared or nodedesc.storage == dtypes.StorageType.Register:
            pass  # Do nothing
        else:
            raise NotImplementedError

    def _compute_cudastreams(self, sdfg: SDFG, default_stream=0, default_event=0):
        """Annotates an SDFG (and all nested ones) to include a `_cuda_stream`
        field. This field is applied to all GPU maps, tasklets, and copies
        that can be executed in parallel.

        :param sdfg: The sdfg to modify.
        :param default_stream: The stream ID to start counting from (used
                               in recursion to nested SDFGs).
        :param default_event: The event ID to start counting from (used
                              in recursion to nested SDFGs).
        :return: 2-tuple of the number of streams, events to create.
        """
        concurrent_streams = int(Config.get("compiler", "cuda", "max_concurrent_streams"))
        if concurrent_streams < 0:
            return 0, 0

        def increment(streams):
            if concurrent_streams > 0:
                return (streams + 1) % concurrent_streams
            return streams + 1

        state_streams = []
        state_subsdfg_events = []

        for state in sdfg.states():
            # Start by annotating source nodes
            source_nodes = state.source_nodes()

            # Concurrency can only be found in each state
            max_streams = default_stream
            max_events = default_event

            for i, node in enumerate(source_nodes):
                if isinstance(node, nodes.AccessNode):
                    continue
                if isinstance(node, nodes.NestedSDFG):
                    if is_devicelevel_gpu(sdfg, state, node):
                        continue
                    max_streams, max_events = self._compute_cudastreams(node.sdfg, max_streams, max_events + 1)
                node._cuda_stream = max_streams
                node._cs_childpath = False
                max_streams = increment(max_streams)

            # Maintain the same CUDA stream in DFS order, add more when
            # possible.
            for e in state.dfs_edges(source_nodes):
                if hasattr(e.dst, "_cuda_stream"):
                    continue
                if hasattr(e.src, "_cuda_stream"):
                    c = e.src._cuda_stream

                    if isinstance(e.dst, nodes.AccessNode) and isinstance(sdfg.arrays[e.dst.data], dt.View):
                        # Skip views
                        e.dst._cuda_stream = c
                        e.dst._cs_childpath = False
                        continue

                    if e.src._cs_childpath == True:
                        c = max_streams
                        max_streams = increment(max_streams)
                    e.src._cs_childpath = True

                    # Do not create multiple streams within GPU scopes
                    if isinstance(e.src, nodes.EntryNode) and e.src.schedule in dtypes.GPU_SCHEDULES:
                        e.src._cs_childpath = False
                    elif state.entry_node(e.src) is not None:
                        parent = state.entry_node(e.src)
                        if parent.schedule in dtypes.GPU_SCHEDULES:
                            e.src._cs_childpath = False
                else:
                    c = max_streams
                    if isinstance(e.dst, nodes.AccessNode) and isinstance(sdfg.arrays[e.dst.data], dt.View):
                        # Skip views
                        pass
                    else:
                        max_streams = increment(max_streams)
                e.dst._cuda_stream = c
                if not hasattr(e.dst, "_cs_childpath"):
                    e.dst._cs_childpath = False
                if isinstance(e.dst, nodes.NestedSDFG):
                    if not is_devicelevel_gpu(sdfg, state, e.dst):
                        max_streams, max_events = self._compute_cudastreams(
                            e.dst.sdfg, e.dst._cuda_stream, max_events + 1
                        )

            state_streams.append(max_streams if concurrent_streams == 0 else concurrent_streams)
            state_subsdfg_events.append(max_events)

        # Remove CUDA streams from paths of non-gpu copies and CPU tasklets
        for node, graph in sdfg.all_nodes_recursive():
            if isinstance(graph, SDFGState):
                cur_sdfg = graph.parent

                if (isinstance(node, (nodes.EntryNode, nodes.ExitNode)) and node.schedule in dtypes.GPU_SCHEDULES) or (
                    isinstance(node, nodes.AccessNode) and node.desc(cur_sdfg).storage == dtypes.StorageType.GPU_Shared
                ):
                    # Node must have GPU stream (shared memory only exists in kernels), remove childpath and continue
                    if hasattr(node, "_cs_childpath"):
                        delattr(node, "_cs_childpath")
                    continue

                for e in graph.all_edges(node):
                    path = graph.memlet_path(e)
                    # If leading from/to a GPU memory node, keep stream
                    if (
                        isinstance(path[0].src, nodes.AccessNode)
                        and path[0].src.desc(cur_sdfg).storage == dtypes.StorageType.GPU_Global
                    ) or (
                        isinstance(path[-1].dst, nodes.AccessNode)
                        and path[-1].dst.desc(cur_sdfg).storage == dtypes.StorageType.GPU_Global
                    ):
                        break
                    # If leading from/to a GPU tasklet, keep stream
                    if (
                        isinstance(path[0].src, nodes.CodeNode) and is_devicelevel_gpu(cur_sdfg, graph, path[0].src)
                    ) or (
                        isinstance(path[-1].dst, nodes.CodeNode) and is_devicelevel_gpu(cur_sdfg, graph, path[-1].dst)
                    ):
                        break
                else:  # If we did not break, we do not need a CUDA stream
                    if hasattr(node, "_cuda_stream"):
                        delattr(node, "_cuda_stream")
                # In any case, remove childpath
                if hasattr(node, "_cs_childpath"):
                    delattr(node, "_cs_childpath")

        # Compute maximal number of events by counting edges (within the same
        # state) that point from one stream to another
        state_events = []
        for i, state in enumerate(sdfg.states()):
            events = state_subsdfg_events[i]

            for e in state.edges():
                if hasattr(e.src, "_cuda_stream"):
                    # If there are two or more CUDA streams involved in this
                    # edge, or the destination is unrelated to CUDA
                    if not hasattr(e.dst, "_cuda_stream") or e.src._cuda_stream != e.dst._cuda_stream:
                        for mpe in state.memlet_path(e):
                            mpe._cuda_event = events
                        events += 1

            state_events.append(events)

        # Maximum over all states
        max_streams = max(state_streams)
        max_events = max(state_events)

        return max_streams, max_events

    def _default_stream_unaware_gpu_callbacks(self, top_sdfg: SDFG):
        """A GPU-touching callback not using ``__dace_current_stream`` is forced onto the null stream."""
        for sd in top_sdfg.all_sdfgs_recursive():
            for state in sd.states():
                for node in list(state.nodes()):
                    if not (isinstance(node, nodes.Tasklet) and node.side_effects):
                        continue
                    if is_devicelevel_gpu(sd, state, node):
                        continue
                    if not any(
                        e.data.data in sd.arrays and sd.arrays[e.data.data].storage == dtypes.StorageType.GPU_Global
                        for e in state.all_edges(node)
                    ):
                        continue
                    if "__dace_current_stream" in node.code.as_string:  # stream-aware: leave as is
                        continue
                    warnings.warn(
                        f'Callback "{node.label}" accesses GPU memory but is not stream-aware, so its data '
                        "movement is forced onto the default stream. This is only correct if the callback uses "
                        'the default stream; for any other stream, add a "dace.current_stream" argument to the '
                        "callback and use it (e.g. cupy ExternalStream).",
                        UserWarning,
                    )
                    for n in nx.node_connected_component(state.nx.to_undirected(as_view=True), node):
                        n._cuda_stream = "nullptr"

    def _emit_copy(
        self,
        state_id: int,
        src_node: nodes.Node,
        src_storage: dtypes.StorageType,
        dst_node: nodes.Node,
        dst_storage: dtypes.StorageType,
        dst_schedule: dtypes.ScheduleType,
        edge: tuple[nodes.Node, str, nodes.Node, str, Memlet],
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        callsite_stream: CodeIOStream,
    ) -> None:
        u, uconn, v, vconn, memlet = edge
        state_dfg = cfg.state(state_id)

        # A non-blocking pop (and its count) is a queue operation, not a memory copy
        if (
            isinstance(src_node, nodes.AccessNode)
            and isinstance(sdfg.arrays[src_node.data], dt.Stream)
            and isinstance(dst_node, nodes.AccessNode)
            and not isinstance(sdfg.arrays[dst_node.data], dt.Stream)
            and (memlet.dynamic or uconn == dt.Stream.NUM_POPPED_CONNECTOR)
        ):
            self._cpu_codegen.copy_memory(sdfg, cfg, dfg, state_id, src_node, dst_node, edge, None, callsite_stream)
            return

        cpu_storage_types = [
            dtypes.StorageType.CPU_Heap,
            dtypes.StorageType.CPU_ThreadLocal,
            dtypes.StorageType.CPU_Pinned,
        ]
        gpu_storage_types = [dtypes.StorageType.GPU_Global, dtypes.StorageType.GPU_Shared]

        copy_shape = memlet.subset.bounding_box_size()
        copy_shape = [symbolic.overapproximate(s) for s in copy_shape]
        # Determine directionality
        if isinstance(src_node, nodes.AccessNode) and memlet.data == src_node.data:
            outgoing_memlet = True
        elif isinstance(dst_node, nodes.AccessNode) and memlet.data == dst_node.data:
            outgoing_memlet = False
        else:
            raise LookupError("Memlet does not point to any of the nodes")

        if (
            isinstance(src_node, nodes.AccessNode)
            and isinstance(dst_node, nodes.AccessNode)
            and not self._in_device_code
            and (
                src_storage in [dtypes.StorageType.GPU_Global, dtypes.StorageType.CPU_Pinned]
                or dst_storage in [dtypes.StorageType.GPU_Global, dtypes.StorageType.CPU_Pinned]
            )
            and not (src_storage in cpu_storage_types and dst_storage in cpu_storage_types)
        ):
            src_location = "Device" if src_storage == dtypes.StorageType.GPU_Global else "Host"
            dst_location = "Device" if dst_storage == dtypes.StorageType.GPU_Global else "Host"

            # Corner case: A stream is writing to an array
            if isinstance(sdfg.arrays[src_node.data], dt.Stream) and isinstance(
                sdfg.arrays[dst_node.data], (dt.Scalar, dt.Array)
            ):
                return  # Do nothing (handled by ArrayStreamView)

            syncwith = {}  # Dictionary of {stream: event}
            is_sync = False
            max_streams = int(Config.get("compiler", "cuda", "max_concurrent_streams"))

            if hasattr(src_node, "_cuda_stream"):
                cudastream = src_node._cuda_stream
                if not hasattr(dst_node, "_cuda_stream"):
                    # Copy after which data is needed by the host
                    is_sync = True
                elif dst_node._cuda_stream != src_node._cuda_stream:
                    syncwith[dst_node._cuda_stream] = getattr(edge, "_cuda_event", None)
                else:
                    pass  # Otherwise, no need to synchronize
            elif hasattr(dst_node, "_cuda_stream"):
                cudastream = dst_node._cuda_stream
            else:
                if max_streams >= 0:
                    print("WARNING: Undefined stream, reverting to default")
                cudastream = "nullptr"

            # The host can read a host-located destination as soon as the copy is done, so the copy
            # has to be waited for. Stream assignment stamps host containers that sit inside a GPU
            # dataflow chain, so the stamp says nothing about who reads them.
            if dst_location == "Host":
                is_sync = True

            # Handle case of impending kernel/tasklet on another stream
            if max_streams >= 0:
                for e in state_dfg.out_edges(dst_node):
                    if isinstance(e.dst, nodes.AccessNode):
                        continue
                    if not hasattr(e.dst, "_cuda_stream"):
                        is_sync = True
                    elif e.dst._cuda_stream != cudastream:
                        # A consumer on another stream is ordered by an event, or by the host when
                        # stream assignment did not leave one.
                        if hasattr(e, "_cuda_event"):
                            syncwith[e.dst._cuda_stream] = e._cuda_event
                        else:
                            is_sync = True

                cudastream = common.gpu_stream_expr(cudastream)

            if memlet.wcr is not None:
                raise NotImplementedError(f"Accumulate {src_location} to {dst_location} not implemented")
            #############################

            # Obtain copy information
            copy_shape, src_strides, dst_strides, src_expr, dst_expr = memlet_copy_to_absolute_strides(
                self._dispatcher, sdfg, state_dfg, edge, src_node, dst_node
            )
            dims = len(copy_shape)
            dtype = dst_node.desc(sdfg).dtype

            # In 1D there is no difference between FORTRAN or C order, thus we will set them
            #  to the same value. The value indicates if the stride is `1`
            is_fortran_order = src_strides[0] == 1 and dst_strides[0] == 1
            is_c_order = src_strides[-1] == 1 and dst_strides[-1] == 1

            if dims == 2 and (not (is_fortran_order or is_c_order)):
                # See `preprocess()` for more information.
                try:
                    is_src_cont = src_strides[0] / src_strides[1] == copy_shape[1]
                    is_dst_cont = dst_strides[0] / dst_strides[1] == copy_shape[1]
                except (TypeError, ValueError):
                    is_src_cont = False
                    is_dst_cont = False
                if is_src_cont and is_dst_cont:
                    dims = 1
                    copy_shape = [copy_shape[0] * copy_shape[1]]
                    src_strides = [src_strides[1]]
                    dst_strides = [dst_strides[1]]
                    assert (src_strides[0] == 1) == True or (dst_strides[0] == 1) == True
                    # We have to set them to `False` to force the generation of a 2D
                    # copy instruction.
                    is_c_order = False
                    is_fortran_order = False

                else:
                    # This indicates that `preprocess()` has an error.
                    raise RuntimeError("Found a not natively supported Memlet that was not turned into a Map")

            # Test if it is possible to transform a 2D copy into a 1D copy, this is possible if
            #  the allocation happens to be contiguous.
            # NOTE: It seems that the `memlet_copy_to_absolute_strides()` function already does
            #   this, the code below is kept if it is still needed, but somebody, who knows the
            #   code generator should look at it. There are even tests for that, see
            #   `cuda_memcopy_test.py::test_gpu_pseudo_1d_copy_f_order`, but they most likely
            #   do not test the code below but the `memlet_copy_to_absolute_strides()` function.
            if dims == 2 and (is_fortran_order or is_c_order):
                try:
                    if is_c_order:
                        is_src_cont = src_strides[0] / src_strides[1] == copy_shape[1]
                        is_dst_cont = dst_strides[0] / dst_strides[1] == copy_shape[1]
                    elif is_fortran_order:
                        is_src_cont = src_strides[1] / src_strides[0] == copy_shape[0]
                        is_dst_cont = dst_strides[1] / dst_strides[0] == copy_shape[0]
                    else:
                        is_src_cont = False
                        is_dst_cont = False
                except (TypeError, ValueError):
                    is_src_cont = False
                    is_dst_cont = False
                if is_src_cont and is_dst_cont:
                    copy_shape = [copy_shape[0] * copy_shape[1]]
                    src_strides = [src_strides[1 if is_c_order else 0]]
                    dst_strides = [dst_strides[1 if is_c_order else 0]]
                    is_fortran_order = src_strides[0] == 1 and dst_strides[0] == 1
                    is_c_order = is_fortran_order
                    dims = 1

            for instr in self._dispatcher.instrumentation.values():
                if instr is not None:
                    instr.on_copy_begin(
                        sdfg,
                        cfg,
                        state_dfg,
                        src_node,
                        dst_node,
                        edge,
                        callsite_stream,
                        None,
                        copy_shape,
                        src_strides,
                        dst_strides,
                    )

            if dims > 2:
                # Currently we only support ND copies when they can be represented
                #  as a 1D copy or as a 2D strided copy
                # NOTE: Not sure if this test is enough, it should also be tested that
                #   they are ordered, i.e. largest stride on the left.
                if not is_c_order:
                    # TODO: Implement the FORTRAN case.
                    raise NotImplementedError(
                        "GPU copies are not supported for N-dimensions if they cannot be represented by a strided copy\n"
                        f"  Nodes: src {src_node} ({src_storage}), dst {dst_node}({dst_storage})\n"
                        f"  Strides: src {src_strides}, dst {dst_strides}"
                    )
                else:
                    # Write for-loop headers
                    for d in range(dims - 2):
                        callsite_stream.write(
                            f"for (int __copyidx{d} = 0; __copyidx{d} < {copy_shape[d]};++__copyidx{d}) {{"
                        )
                    # Write Memcopy2DAsync
                    current_src_expr = (
                        src_expr
                        + " + "
                        + " + ".join([f"(__copyidx{d} * ({sym2cpp(s)}))" for d, s in enumerate(src_strides[:-2])])
                    )
                    current_dst_expr = (
                        dst_expr
                        + " + "
                        + "+ ".join([f"(__copyidx{d} * ({sym2cpp(s)}))" for d, s in enumerate(dst_strides[:-2])])
                    )
                    callsite_stream.write(
                        "DACE_GPU_CHECK({}Memcpy2DAsync({}, {}, {}, {}, {}, {}, {}Memcpy{}To{}, {}));\n".format(
                            self.backend,
                            current_dst_expr,
                            _topy(dst_strides[-2]) + f" * sizeof({dst_node.desc(sdfg).dtype.ctype})",
                            current_src_expr,
                            sym2cpp(src_strides[-2]) + f" * sizeof({src_node.desc(sdfg).dtype.ctype})",
                            sym2cpp(copy_shape[-1]) + f" * sizeof({dst_node.desc(sdfg).dtype.ctype})",
                            sym2cpp(copy_shape[-2]),
                            self.backend,
                            src_location,
                            dst_location,
                            cudastream,
                        ),
                        cfg,
                        state_id,
                        [src_node, dst_node],
                    )
                    # Write for-loop footers
                    for d in range(dims - 2):
                        callsite_stream.write("}")

            elif dims == 1 and is_c_order:
                # A 1D copy, in which the stride is 1, known at code generation time.
                copysize = " * ".join(_topy(copy_shape))
                array_length = copysize
                copysize += f" * sizeof({dtype.ctype})"

                callsite_stream.write(
                    f"DACE_GPU_CHECK({self.backend}MemcpyAsync({dst_expr}, {src_expr}, {copysize}, {self.backend}Memcpy{src_location}To{dst_location}, {cudastream}));\n",
                    cfg,
                    state_id,
                    [src_node, dst_node],
                )
                node_dtype = dst_node.desc(sdfg).dtype
                if issubclass(node_dtype.type, ctypes.Structure):
                    callsite_stream.write(f"for (size_t __idx = 0; __idx < {array_length}; ++__idx) {{")
                    # TODO: Study further when tackling Structures on GPU.
                    for field_name, field_type in node_dtype._typeclass.fields.items():
                        if isinstance(field_type, dtypes.pointer):
                            tclass = field_type.type

                            length = node_dtype._typeclass._length[field_name]
                            size = f"sizeof({dtypes._CTYPES[tclass]})*{str(src_node)}[__idx].{length}"
                            callsite_stream.write(
                                f"DACE_GPU_CHECK({self.backend}Malloc(&{str(dst_node)}[__idx].{field_name}, {size}));"
                            )
                            callsite_stream.write(
                                f"DACE_GPU_CHECK({self.backend}MemcpyAsync({str(dst_node)}[__idx].{field_name}, "
                                f"{str(src_node)}[__idx].{field_name}, {size}, "
                                f"{self.backend}Memcpy{src_location}To{dst_location}, {cudastream}));",
                                cfg,
                                state_id,
                                [src_node, dst_node],
                            )
                    callsite_stream.write("}")

            elif dims == 1 and not is_c_order:
                # This is the case that generated for expressions such as `A[::3]`, we reduce it
                # to a 2D copy.
                callsite_stream.write(
                    "DACE_GPU_CHECK({backend}Memcpy2DAsync({dst}, {dst_stride}, {src}, {src_stride}, {width}, {height}, {kind}, {stream}));\n".format(
                        backend=self.backend,
                        dst=dst_expr,
                        dst_stride=f"({_topy(dst_strides[0])}) * sizeof({dst_node.desc(sdfg).dtype.ctype})",
                        src=src_expr,
                        src_stride=f"({sym2cpp(src_strides[0])}) * sizeof({src_node.desc(sdfg).dtype.ctype})",
                        width=f"sizeof({dst_node.desc(sdfg).dtype.ctype})",
                        height=sym2cpp(copy_shape[0]),
                        kind=f"{self.backend}Memcpy{src_location}To{dst_location}",
                        stream=cudastream,
                    ),
                    cfg,
                    state_id,
                    [src_node, dst_node],
                )

            elif dims == 2 and is_c_order:
                # Copying a 2D array that are in C order, i.e. last stride is 1.
                callsite_stream.write(
                    "DACE_GPU_CHECK({backend}Memcpy2DAsync({dst}, {dst_stride}, {src}, {src_stride}, {width}, {height}, {kind}, {stream}));\n".format(
                        backend=self.backend,
                        dst=dst_expr,
                        dst_stride=f"({_topy(dst_strides[0])}) * sizeof({dst_node.desc(sdfg).dtype.ctype})",
                        src=src_expr,
                        src_stride=f"({sym2cpp(src_strides[0])}) * sizeof({src_node.desc(sdfg).dtype.ctype})",
                        width=f"({sym2cpp(copy_shape[1])}) * sizeof({dst_node.desc(sdfg).dtype.ctype})",
                        height=sym2cpp(copy_shape[0]),
                        kind=f"{self.backend}Memcpy{src_location}To{dst_location}",
                        stream=cudastream,
                    ),
                    cfg,
                    state_id,
                    [src_node, dst_node],
                )
            elif dims == 2 and is_fortran_order:
                # Copying a 2D array into a 2D array that is in FORTRAN order, i.e. first stride
                # is one. The CUDA API can not handle such cases directly, however, by "transposing"
                # it is possible to use `Memcpy2DAsync`.
                callsite_stream.write(
                    "DACE_GPU_CHECK({backend}Memcpy2DAsync({dst}, {dst_stride}, {src}, {src_stride}, {width}, {height}, {kind}, {stream}));\n".format(
                        backend=self.backend,
                        dst=dst_expr,
                        dst_stride=f"({_topy(dst_strides[1])}) * sizeof({dst_node.desc(sdfg).dtype.ctype})",
                        src=src_expr,
                        src_stride=f"({sym2cpp(src_strides[1])}) * sizeof({src_node.desc(sdfg).dtype.ctype})",
                        width=f"({sym2cpp(copy_shape[0])}) * sizeof({dst_node.desc(sdfg).dtype.ctype})",
                        height=sym2cpp(copy_shape[1]),
                        kind=f"{self.backend}Memcpy{src_location}To{dst_location}",
                        stream=cudastream,
                    ),
                    cfg,
                    state_id,
                    [src_node, dst_node],
                )
            else:
                raise NotImplementedError("The requested copy operation is not implemented.")

            # Post-copy synchronization
            if is_sync:
                # Every copy emitted above is asynchronous, so the host has to wait for the stream
                # before it may read the destination.
                callsite_stream.write(
                    f"DACE_GPU_CHECK({self.backend}StreamSynchronize({cudastream}));\n",
                    cfg,
                    state_id,
                    [src_node, dst_node],
                )
            else:
                # Synchronize with other streams as necessary
                for streamid, event in syncwith.items():
                    syncstream = common.gpu_stream_expr(streamid)
                    callsite_stream.write(
                        f"""
    DACE_GPU_CHECK({self.backend}EventRecord(__state->gpu_context->events[{event}], {cudastream}));
    DACE_GPU_CHECK({self.backend}StreamWaitEvent({syncstream}, __state->gpu_context->events[{event}], 0));
                    """,
                        cfg,
                        state_id,
                        [src_node, dst_node],
                    )

            self._emit_sync(callsite_stream)

            for instr in self._dispatcher.instrumentation.values():
                if instr is not None:
                    instr.on_copy_end(sdfg, cfg, state_dfg, src_node, dst_node, edge, callsite_stream, None)

        # Copy within the GPU
        elif src_storage in gpu_storage_types and dst_storage in gpu_storage_types:
            state_dfg = cfg.state(state_id)
            sdict = state_dfg.scope_dict()
            schedule_node = src_node
            if scope_contains_scope(sdict, src_node, dst_node):
                schedule_node = dst_node

            state = state_dfg
            while (
                schedule_node is None
                or not isinstance(schedule_node, nodes.MapEntry)
                or schedule_node.map.schedule == dtypes.ScheduleType.Sequential
            ):
                ret = xfh.get_parent_map(state, schedule_node)
                if ret is None:
                    schedule_node = None
                    break
                schedule_node, state = ret

            if schedule_node is None:
                inner_schedule = dtypes.SCOPEDEFAULT_SCHEDULE[None]
            else:
                inner_schedule = schedule_node.map.schedule

            # Collaborative load
            if inner_schedule == dtypes.ScheduleType.GPU_Device:
                # Obtain copy information
                copy_shape, src_strides, dst_strides, src_expr, dst_expr = memlet_copy_to_absolute_strides(
                    self._dispatcher, sdfg, state, edge, src_node, dst_node
                )
                dims = len(copy_shape)

                funcname = "dace::%sTo%s%dD" % (_get_storagename(src_storage), _get_storagename(dst_storage), dims)
                self._scope_has_collaborative_copy = True
                accum = ""
                custom_reduction = []
                if memlet.wcr is not None:
                    redtype = operations.detect_reduction_type(memlet.wcr)
                    reduction_tmpl = ""
                    # Special call for detected reduction types
                    if redtype != dtypes.ReductionType.Custom:
                        credtype = "dace::ReductionType::" + str(redtype)[str(redtype).find(".") + 1 :]
                        reduction_tmpl = f"<{credtype}>"
                    else:
                        dtype = dst_node.desc(sdfg).dtype
                        custom_reduction = [unparse_cr(sdfg, memlet.wcr, dtype)]
                    accum = f"::template Accum{reduction_tmpl}"

                if any(symbolic.issymbolic(s, sdfg.constants) for s in copy_shape):
                    callsite_stream.write(
                        ("    {func}Dynamic<{type}, {bdims}, {is_async}>{accum}({args});").format(
                            func=funcname,
                            type=dst_node.desc(sdfg).dtype.ctype,
                            bdims=", ".join(_topy(self._block_dims)),
                            is_async="true" if state_dfg.out_degree(dst_node) == 0 else "false",
                            accum=accum,
                            args=", ".join(
                                [src_expr]
                                + _topy(src_strides)
                                + [dst_expr]
                                + custom_reduction
                                + _topy(dst_strides)
                                + _topy(copy_shape)
                            ),
                        ),
                        cfg,
                        state_id,
                        [src_node, dst_node],
                    )
                elif funcname == "dace::SharedToGlobal1D":
                    # special case: use a new template struct that provides functions for copy and reduction
                    callsite_stream.write(
                        ("    {func}<{type}, {bdims}, {copysize}, {is_async}>{accum}({args});").format(
                            func=funcname,
                            type=dst_node.desc(sdfg).dtype.ctype,
                            bdims=", ".join(_topy(self._block_dims)),
                            copysize=", ".join(_topy(copy_shape)),
                            is_async="true" if state_dfg.out_degree(dst_node) == 0 else "false",
                            accum=accum or "::Copy",
                            args=", ".join(
                                [src_expr] + _topy(src_strides) + [dst_expr] + _topy(dst_strides) + custom_reduction
                            ),
                        ),
                        cfg,
                        state_id,
                        [src_node, dst_node],
                    )
                else:
                    callsite_stream.write(
                        (
                            "    {func}<{type}, {bdims}, {copysize}, " + "{dststrides}, {is_async}>{accum}({args});"
                        ).format(
                            func=funcname,
                            type=dst_node.desc(sdfg).dtype.ctype,
                            bdims=", ".join(_topy(self._block_dims)),
                            copysize=", ".join(_topy(copy_shape)),
                            dststrides=", ".join(_topy(dst_strides)),
                            is_async="true" if state_dfg.out_degree(dst_node) == 0 else "false",
                            accum=accum,
                            args=", ".join([src_expr] + _topy(src_strides) + [dst_expr] + custom_reduction),
                        ),
                        cfg,
                        state_id,
                        [src_node, dst_node],
                    )
            # Per-thread load (same as CPU copies)
            else:
                self._cpu_codegen.copy_memory(sdfg, cfg, dfg, state_id, src_node, dst_node, edge, None, callsite_stream)
        else:
            self._cpu_codegen.copy_memory(sdfg, cfg, dfg, state_id, src_node, dst_node, edge, None, callsite_stream)

    def copy_memory(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        src_node: nodes.Tasklet | nodes.AccessNode,
        dst_node: nodes.CodeNode | nodes.AccessNode,
        memlet: Memlet,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        if hands_on_unchanged(dfg, src_node, dst_node, memlet):
            return
        # Setting a reference only assigns a pointer, never a copy: the CPU code generator handles it.
        if (
            isinstance(dst_node, nodes.AccessNode)
            and isinstance(dst_node.desc(sdfg), dt.Reference)
            and tuple(memlet)[3] == "set"
        ):
            self._cpu_codegen.copy_memory(
                sdfg, cfg, dfg, state_id, src_node, dst_node, memlet, function_stream, callsite_stream
            )
            return
        state = cfg.state(state_id)
        if isinstance(src_node, nodes.Tasklet):
            src_storage = dtypes.StorageType.Register
            src_parent = state.entry_node(src_node)
            dst_schedule = None if src_parent is None else src_parent.map.schedule
        else:
            src_storage = src_node.desc(sdfg).storage

        if isinstance(dst_node, nodes.Tasklet):
            dst_storage = dtypes.StorageType.Register
        else:
            dst_storage = dst_node.desc(sdfg).storage

        dst_parent = state.entry_node(dst_node)
        dst_schedule = None if dst_parent is None else dst_parent.map.schedule

        # Emit actual copy
        self._emit_copy(
            state_id,
            src_node,
            src_storage,
            dst_node,
            dst_storage,
            dst_schedule,
            memlet,
            sdfg,
            cfg,
            dfg,
            callsite_stream,
        )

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
    ) -> None:
        self._cpu_codegen.define_out_memlet(
            sdfg, cfg, state_dfg, state_id, src_node, dst_node, edge, function_stream, callsite_stream
        )

    def process_out_memlets(self, *args, **kwargs):
        # Call CPU implementation with this code generator as callback
        self._cpu_codegen.process_out_memlets(*args, codegen=self, **kwargs)

    def _begin_streams(self, sdfg, state):
        result = set()
        for node in state.source_nodes():
            if hasattr(node, "_cuda_stream"):
                if isinstance(node, nodes.AccessNode) and isinstance(sdfg.arrays[node.data], dt.View):
                    continue
                result.add(node._cuda_stream)
            else:
                # Collect other streams in state start
                for e in state.out_edges(node):
                    if hasattr(e.dst, "_cuda_stream"):
                        if isinstance(node, nodes.AccessNode) and isinstance(sdfg.arrays[node.data], dt.View):
                            continue
                        result.add(e.dst._cuda_stream)
        return result

    def generate_state(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        state: SDFGState,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
        generate_state_footer: bool = False,
    ) -> None:
        # Two modes: device-level state and if this state has active streams
        if self._in_device_code:
            self.generate_devicelevel_state(sdfg, cfg, state, function_stream, callsite_stream)
        else:
            # Active streams found. Generate state normally and sync with the
            # streams in the end
            self._frame.generate_state(sdfg, cfg, state, function_stream, callsite_stream, generate_state_footer=False)

            # Reset thread-block-level information
            self._scope_has_collaborative_copy = False

            # Free pooled memory that needs to be released here
            to_remove = set()
            backend = self.backend
            for (sd, name), (pstate, terminators) in self.pool_release.items():
                if sd is not sdfg or state is not pstate:
                    continue

                desc = sd.arrays[name]
                ptrname = self.ptr(name, desc, sd)
                if isinstance(desc, dt.Array) and desc.start_offset != 0:
                    ptrname = f"({ptrname} - {cpp.sym2cpp(desc.start_offset)})"

                # The kernels of this state may still run, which only a release on their stream waits for
                users = [n for n in state.data_nodes() if n.data == name]
                stream = common.gpu_stream_expr(getattr(users[-1], "_cuda_stream", "nullptr") if users else "nullptr")
                callsite_stream.write(f"DACE_GPU_CHECK({backend}FreeAsync({ptrname}, {stream}));\n", sd)
                self._emit_sync(callsite_stream)
                to_remove.add((sd, name))
            for sd, name in to_remove:
                del self.pool_release[sd, name]

            if state.nosync == False:
                # Ordered set: the default stream is named by a string, so a plain set would order the
                # synchronizations below by hash and make the emitted code depend on PYTHONHASHSEED.
                streams_to_sync = {}
                for node in state.sink_nodes():
                    if hasattr(node, "_cuda_stream"):
                        streams_to_sync[node._cuda_stream] = None
                    else:
                        # Synchronize sink-node copies at the end of the state
                        for e in state.in_edges(node):
                            if hasattr(e.src, "_cuda_stream"):
                                streams_to_sync[e.src._cuda_stream] = None

                # Relaxed condition for skipping synchronization:
                # if ALL the immediately reachable non-empty states (i.e.,
                # ignoring guard states) use ONLY the same streams as the
                # current state does, and there is only one such stream,
                # then we can skip synchronization.
                next_states = sdutil.get_next_nonempty_states(sdfg, state)
                if next_states and len(streams_to_sync) == 1:
                    # A non-state successor (e.g. a return) starts no stream: keep synchronization.
                    if all(
                        isinstance(ns, SDFGState) and self._begin_streams(sdfg, ns) == streams_to_sync.keys()
                        for ns in next_states
                    ):
                        # Relax synchronization
                        streams_to_sync = {}

                for stream in streams_to_sync:
                    callsite_stream.write(
                        f"DACE_GPU_CHECK({self.backend}StreamSynchronize({common.gpu_stream_expr(stream)}));",
                        cfg,
                        state.block_id,
                    )

            # After synchronizing streams, generate state footer normally
            callsite_stream.write("\n")

            # Emit internal transient array deallocation
            self._frame.deallocate_arrays_in_scope(sdfg, cfg, state, function_stream, callsite_stream)

            # Invoke all instrumentation providers
            for instr in self._frame._dispatcher.instrumentation.values():
                if instr is not None:
                    instr.on_state_end(sdfg, cfg, state, callsite_stream, function_stream)

    def generate_devicelevel_state(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        state: SDFGState,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        # A state of a thread block's code follows the previous one for the whole block: sync first if it accesses
        # shared memory, which the threads of the block may have accessed in a previous state (e.g., read the result
        # of a collaborative write, or update a value one thread initialized). A state that runs thread-block maps
        # also syncs at its end (see below).
        if self._toplevel_schedule == dtypes.ScheduleType.GPU_Device:
            for node in state.nodes():
                if (
                    isinstance(node, nodes.AccessNode)
                    and node.desc(sdfg).storage == dtypes.StorageType.GPU_Shared
                    and not synchronized_by_mbarrier(state, node)
                ):
                    if not self._scope_has_collaborative_copy:
                        callsite_stream.write("__syncthreads();", cfg, state.block_id)
                    break

        # In GPU_Persistent scopes, states need global barriers between them,
        # the DFGs inside of a state are independent, so they don't need
        # synchronization. DFGs in a GPU_Persistent scope are per se executed
        # by a single thread only. (Device) Maps however can be distributed
        # across multiple threads
        elif self._toplevel_schedule == dtypes.ScheduleType.GPU_Persistent:
            # reset streams in GPU persistent maps if the lifetime is scope,
            # otherwise streams do not behave as expected becasue they are
            # allocated on host side
            streams_to_reset = [
                node
                for node in state.data_nodes()
                if isinstance(node.desc(sdfg), dace.data.Stream) and node.desc(sdfg).lifetime.is_automatic
            ]

            # A state machine needs a barrier between its states wherever it runs: a nested SDFG
            # with several states (or control flow) below the kernel still synchronizes between
            # them. An SDFG that is one lone state has no state transition to order, so below the
            # kernel's own SDFG it emits no barrier -- it may run inside a single-thread-guarded
            # component, where a barrier is reached by one thread and never releases. Its writes
            # are ordered by the enclosing state's own barrier instead.
            lone_state = sdfg.number_of_nodes() == 1 and isinstance(sdfg.nodes()[0], SDFGState)
            can_sync = not (self._below_toplevel_sdfg and lone_state)

            for stream in streams_to_reset:
                ptrname = self.ptr(stream.data, stream.desc(sdfg), sdfg)
                callsite_stream.write(f"{ptrname}.reset();", cfg, state.block_id)

            # The reset rewinds the queue head for the whole grid, and every block runs it. The
            # barrier ending the previous state releases the blocks, it does not hold them in step,
            # so a block entering late rewinds the head under a block that already pushed -- those
            # slots are handed out twice, while the consumer's count keeps counting every push.
            if streams_to_reset and can_sync:
                callsite_stream.write(sync_code(SyncScope.GRID, self.backend), cfg, state.block_id)
                self._kernel_syncs_grid = True

            components = dace.sdfg.concurrent_subgraphs(state)
            for c in components:
                has_map = any(isinstance(node, dace.nodes.MapEntry) for node in c.nodes())
                # If a global is modified, execute once per global state,
                # if a shared memory element is modified, execute once per block,
                # if a local scalar is modified, execute in every thread.
                if not has_map:
                    written_nodes = [n for n in c if state.in_degree(n) > 0 and isinstance(n, dace.nodes.AccessNode)]

                    # The order of the branching below matters - it reduces the scope with every detected write
                    write_scope = "thread"  # General case acts in every thread
                    if any(
                        sdfg.arrays[n.data].storage in (dtypes.StorageType.GPU_Global, dtypes.StorageType.CPU_Pinned)
                        for n in written_nodes
                    ):
                        write_scope = "grid"
                    if any(sdfg.arrays[n.data].storage == dtypes.StorageType.GPU_Shared for n in written_nodes):
                        write_scope = "block"
                    if any(sdfg.arrays[n.data].storage == dtypes.StorageType.Register for n in written_nodes):
                        write_scope = "thread"

                    if write_scope == "grid":
                        callsite_stream.write(
                            "if (blockIdx.x == 0 && threadIdx.x == 0) {  // sub-graph begin", cfg, state.block_id
                        )
                    elif write_scope == "block":
                        callsite_stream.write("if (threadIdx.x == 0) {  // sub-graph begin", cfg, state.block_id)
                    else:
                        callsite_stream.write("{  // subgraph begin", cfg, state.block_id)
                else:
                    callsite_stream.write("{  // subgraph begin", cfg, state.block_id)

                # Need to skip certain entry nodes to make sure that they are
                # not processed twice
                # TODO this is not robust, replace by better solution
                #  (or wait for new codegen)
                entry_nodes = [v for v in c.nodes() if len(list(c.predecessors(v))) == 0]
                comp_same_entry = [comp for comp in components if comp != c and entry_nodes[0] in comp.nodes()]
                skip_entry = len(comp_same_entry) > 0 and has_map

                self._dispatcher.dispatch_subgraph(
                    sdfg, cfg, c, state.block_id, function_stream, callsite_stream, skip_entry_node=skip_entry
                )

                callsite_stream.write("}  // subgraph end", cfg, state.block_id)

            # A lowered kernel (NestedGPUDeviceMapLowering) synchronizes through its own Sync nodes: a second barrier here
            # would sit inside the guard of a single-thread state, where the other threads never reach it
            if can_sync and not has_grid_sync(self._kernel_state, self._kernel_map):
                callsite_stream.write(sync_code(SyncScope.GRID, self.backend), cfg, state.block_id)
                self._kernel_syncs_grid = True

            # done here, code is generated
            return

        self._frame.generate_state(sdfg, cfg, state, function_stream, callsite_stream)

        # The threads of thread-block maps finish them before the block goes on: what follows, the next state or the
        # condition or assignments of a transition, may read what other threads wrote, also in global memory (e.g., one
        # thread updates a counter after all threads wrote their part, or all threads read a flag one thread set)
        if self._toplevel_schedule == dtypes.ScheduleType.GPU_Device and any(
            isinstance(node, nodes.MapEntry)
            and node.map.schedule == dtypes.ScheduleType.GPU_ThreadBlock
            and (
                DefaultSharedMemorySync().map_writes_to_smem(node, state)
                or publishes_to_later_work(state, node, state.exit_node(node))
            )
            for node in state.nodes()
        ):
            callsite_stream.write("__syncthreads();", cfg, state.block_id)

    # NOTE: This function is ONLY called from the CPU side. Therefore, any
    # schedule that is out of the ordinary will raise an exception
    def generate_scope(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg_scope: StateSubgraphView,
        state_id: int,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        scope_entry = dfg_scope.source_nodes()[0]
        if scope_entry.map.schedule in dtypes.GPU_SCHEDULES_WITHOUT_CODEGEN:
            raise NotImplementedError(f"GPU code generation does not implement {scope_entry.map.schedule} maps yet")

        state = cfg.state(state_id)
        scope_exit = state.exit_node(scope_entry)

        # If in device-level code, call appropriate function
        if self._kernel_map is not None and self._kernel_map.map.schedule in dtypes.GPU_SCHEDULES:
            self.generate_devicelevel_scope(sdfg, cfg, dfg_scope, state_id, function_stream, callsite_stream)
            return

        # If not device-level code, ensure the schedule is correct
        if scope_entry.map.schedule not in dtypes.GPU_KERNEL_SCHEDULES:
            raise TypeError(f"Cannot schedule {str(scope_entry.map.schedule)} directly from non-GPU code")

        # Modify thread-blocks if dynamic ranges are detected
        for node, graph in dfg_scope.all_nodes_recursive():
            if isinstance(node, nodes.MapEntry):
                smap = node.map
                if smap.schedule == dtypes.ScheduleType.GPU_ThreadBlock and has_dynamic_map_inputs(graph, node):
                    warnings.warn(
                        "Thread-block map cannot be used with "
                        f'dynamic ranges, switching map "{smap.label}" to '
                        "sequential schedule"
                    )
                    smap.schedule = dtypes.ScheduleType.Sequential

        # Determine whether to create a global (grid) barrier object
        create_grid_barrier = False
        if scope_entry.map.schedule == dtypes.ScheduleType.GPU_Persistent:
            create_grid_barrier = True
        for node in dfg_scope.nodes():
            if scope_entry == node:
                continue
            if isinstance(node, nodes.EntryNode) and node.map.schedule == dtypes.ScheduleType.GPU_Device:
                # Create grid barrier only if there is a synchronization requirement on nested GPU_Device maps
                if any(p is not scope_entry for p in dfg_scope.predecessors(node)):
                    create_grid_barrier = True
            elif isinstance(node, nodes.NestedSDFG) and node.sdfg is not None:
                # Device maps in nested SDFGs within the kernel may also synchronize the grid
                if self._nested_grid_barrier_required(node.sdfg):
                    create_grid_barrier = True

        self.create_grid_barrier = create_grid_barrier
        kernel_name = "%s_%d_%d_%d" % (scope_entry.map.label, cfg.cfg_id, state.block_id, state.node_id(scope_entry))

        # Comprehend grid/block dimensions from scopes
        grid_dims, block_dims, tbmap, dtbmap, _ = self.get_kernel_dimensions(dfg_scope)
        is_persistent = dfg_scope.source_nodes()[0].map.schedule == dtypes.ScheduleType.GPU_Persistent

        # Get parameters of subgraph; constants are declared inside the kernel
        kernel_args = {name: desc for name, desc in self._arglists[scope_entry].items() if name not in sdfg.constants}

        # Handle dynamic map inputs
        for e in dace.sdfg.dynamic_map_inputs(state, scope_entry):
            if e.data is None:
                raise Exception("Dynamic map input's memlet can't be None")
            data_name = e.data.data
            data_desc = state.sdfg.arrays[data_name]
            kernel_args[data_name] = data_desc

        # Add data from nested SDFGs to kernel arguments
        extra_call_args = []
        extra_call_args_typed = []
        extra_kernel_args = []
        extra_kernel_args_typed = []
        self.extra_nsdfg_args = []
        self._extra_nsdfg_arg_owner = {}
        visited = set()
        for node, parent in dfg_scope.all_nodes_recursive():
            if isinstance(node, nodes.AccessNode):
                nsdfg: SDFG = parent.parent
                desc = node.desc(nsdfg)
                if (nsdfg, node.data) in visited:
                    continue
                visited.add((nsdfg, node.data))
                # A container the frame did not place (a scalar the readable CPU codegen declares at its first use)
                # lives where it is used, so it is no extra kernel argument
                if desc.transient and self._frame.where_allocated.get((nsdfg, node.data), nsdfg) is not nsdfg:
                    outer_name = self.ptr(node.data, desc, nsdfg)

                    # Create name from within kernel
                    oldval = self._in_device_code
                    self._in_device_code = True
                    inner_name = self.ptr(node.data, desc, nsdfg)
                    self._in_device_code = oldval

                    self.extra_nsdfg_args.append((desc.as_arg(name=""), inner_name, outer_name))
                    self._extra_nsdfg_arg_owner[inner_name] = nsdfg
                    # A DefinedType.Pointer registers the POINTER ctype, as every other allocation
                    # site does; the element type here makes consumers that adopt the defined ctype
                    # (``emit_memlet_reference``) declare the parameter one indirection short.
                    self._dispatcher.defined_vars.add(
                        inner_name, DefinedType.Pointer, dtypes.pointer(desc.dtype).ctype, allow_shadowing=True
                    )
                    extra_call_args.append(outer_name)
                    extra_call_args_typed.append(desc.as_arg(name=inner_name))
                    extra_kernel_args.append(f"(void *)&{inner_name}")
                    extra_kernel_args_typed.append(desc.as_arg(name=inner_name))

        const_params = _get_const_params(dfg_scope)
        # make dynamic map inputs constant
        # TODO move this into _get_const_params(dfg_scope)
        const_params |= {(str(e.src)) for e in dace.sdfg.dynamic_map_inputs(state, scope_entry)}

        # Store init/exit code streams
        old_entry_stream = self.scope_entry_stream
        old_exit_stream = self.scope_exit_stream
        self.scope_entry_stream = CodeIOStream()
        self.scope_exit_stream = CodeIOStream()

        # Instrumentation for kernel scope
        instr = self._dispatcher.instrumentation[scope_entry.map.instrument]
        if instr is not None:
            instr.on_scope_entry(
                sdfg, cfg, state, scope_entry, callsite_stream, self.scope_entry_stream, self._globalcode
            )
            outer_stream = CodeIOStream()
            instr.on_scope_exit(sdfg, cfg, state, scope_exit, outer_stream, self.scope_exit_stream, self._globalcode)

        # Redefine constant arguments and rename arguments to device counterparts
        # TODO: This (const behavior and code below) is all a hack.
        #       Refactor and fix when nested SDFGs are separate functions.
        self._dispatcher.defined_vars.enter_scope(scope_entry)
        prototype_kernel_args = {}
        for aname, arg in kernel_args.items():  # `list` wrapper is used to modify kernel_args within the loop
            if aname in const_params:
                defined_type, ctype = None, None
                if aname in sdfg.arrays:
                    data_desc = sdfg.arrays[aname]
                    is_global = data_desc.lifetime.outlives_sdfg
                    # Non-free symbol dependent Arrays due to their shape
                    dependent_shape = (
                        isinstance(data_desc, dt.Array)
                        and not isinstance(data_desc, dt.View)
                        and any(
                            str(s) not in self._frame.symbols_and_constants(sdfg)
                            for s in self._frame.free_symbols(data_desc)
                        )
                    )
                    try:
                        # NOTE: It is hard to get access to the view-edge here,
                        # so always check the declared-arrays dictionary for
                        # Views.
                        if dependent_shape or isinstance(data_desc, dt.View):
                            defined_type, ctype = self._dispatcher.declared_arrays.get(aname, is_global=is_global)
                    except KeyError:
                        pass
                    ptrname = self.ptr(aname, data_desc, sdfg)
                    if not defined_type:
                        defined_type, ctype = self._dispatcher.defined_vars.get(ptrname, is_global=is_global)

                    self._in_device_code = True
                    inner_ptrname = self.ptr(aname, data_desc, sdfg)
                    self._in_device_code = False

                    self._dispatcher.defined_vars.add(
                        inner_ptrname, defined_type, f"const {ctype}", allow_shadowing=True
                    )

                    # Rename argument in kernel prototype as necessary
                    aname = inner_ptrname
            elif aname in sdfg.arrays:
                data_desc = sdfg.arrays[aname]
                ptrname = self.ptr(aname, data_desc, sdfg)
                is_global = data_desc.lifetime.outlives_sdfg
                defined_type, ctype = self._dispatcher.defined_vars.get(ptrname, is_global=is_global)
                self._in_device_code = True
                inner_ptrname = self.ptr(aname, data_desc, sdfg)
                self._in_device_code = False
                self._dispatcher.defined_vars.add(inner_ptrname, defined_type, ctype, allow_shadowing=True)

                # Rename argument in kernel prototype as necessary
                aname = inner_ptrname

            prototype_kernel_args[aname] = arg

        # In a kernel whose threads synchronize (thread-block maps, grid barriers, persistent kernels such as consume
        # scopes), data that the kernel writes may be read by other threads after the synchronization. "__restrict__"
        # would let the compiler read it before the synchronization (it promises that nothing else modifies the data
        # while the kernel runs), so only the arguments that the kernel only reads keep it.
        synchronizes = tbmap or dtbmap or is_persistent or create_grid_barrier

        def typed_argument(name: str, desc: dt.Data) -> str:
            if name in const_params:
                return "const " + desc.as_arg(name=name)
            if synchronizes and isinstance(desc, dt.Array):
                return f"{desc.dtype.ctype} * {name}"
            return desc.as_arg(name=name)

        kernel_args_typed = [typed_argument(k, v) for k, v in prototype_kernel_args.items()]
        # Only the ``__global__`` prototype may carry ``__grid_constant__``, not the host launcher
        kernel_proto_args_typed = [
            f"const __grid_constant__ {v.as_arg(name=k)}" if is_grid_constant(v) else typed_argument(k, v)
            for k, v in prototype_kernel_args.items()
        ]

        kernel_stream = CodeIOStream()
        self.generate_kernel_scope(
            sdfg,
            cfg,
            dfg_scope,
            state_id,
            scope_entry.map,
            kernel_name,
            grid_dims,
            block_dims,
            tbmap,
            dtbmap,
            kernel_args_typed,
            self._globalcode,
            kernel_stream,
        )

        self._dispatcher.defined_vars.exit_scope(scope_entry)

        node = dfg_scope.source_nodes()[0]

        # Set maxnreg and launch bounds
        assert node.gpu_maxnreg is not None and node.gpu_maxnreg >= 0
        if node.gpu_maxnreg == 0:
            maxnreg_str = ""
            gpu_min_warps_per_eu = ""
            if node.gpu_min_warps_per_eu is not None and node.gpu_min_warps_per_eu > 0:
                gpu_min_warps_per_eu = f",{node.gpu_min_warps_per_eu}"
            # Set kernel launch bounds
            if node.gpu_launch_bounds == "-1":
                launch_bounds = ""
            elif node.gpu_launch_bounds == "0":
                if any(symbolic.issymbolic(b) for b in block_dims):
                    launch_bounds = ""
                else:
                    launch_bounds = f"__launch_bounds__({_topy(prod(block_dims))}{gpu_min_warps_per_eu})"
            else:
                launch_bounds = f"__launch_bounds__({node.gpu_launch_bounds}{gpu_min_warps_per_eu})"
        else:
            maxnreg_str = f"__maxnreg__({node.gpu_maxnreg})"
            launch_bounds = ""

        # Write kernel prototype
        self._localcode.write(
            "__global__ void {} {} {}({}) {{\n".format(
                maxnreg_str, launch_bounds, kernel_name, ", ".join(kernel_proto_args_typed + extra_kernel_args_typed)
            ),
            cfg,
            state_id,
            node,
        )

        # Write constant expressions in GPU code
        self._frame.generate_constants(sdfg, self._localcode)

        self._localcode.write(self.scope_entry_stream.getvalue())

        # Assuming kernel can write to global scope (function_stream), we
        # output the kernel last
        self._localcode.write(kernel_stream.getvalue() + "\n")

        self._localcode.write(self.scope_exit_stream.getvalue())

        # Restore init/exit code streams
        self.scope_entry_stream = old_entry_stream
        self.scope_exit_stream = old_exit_stream

        state_param = [f"{mangle_dace_state_struct_name(self._global_sdfg)} *__state"]

        # Write callback function definition
        self._localcode.write(
            """
DACE_EXPORTED void __dace_runkernel_{fname}({fargs});
void __dace_runkernel_{fname}({fargs})
{{
""".format(fname=kernel_name, fargs=", ".join(state_param + kernel_args_typed + extra_call_args_typed)),
            cfg,
            state_id,
            node,
        )

        # The bytes of dynamic shared memory the kernel uses (see ``gpu_shared_memory.PlanSharedMemory``)
        dynsmem_size = getattr(scope_entry, "_cuda_dynamic_shared_memory", 0)
        static_smem_size = getattr(scope_entry, "_cuda_static_shared_memory", 0)

        if is_persistent and scope_entry.map.gpu_grid_strided:
            # A grid-strided map (see ``LowerStridedGPUMaps``): as many blocks as fit on the device at once
            self._localcode.write(
                f"""
int dace_number_SMs, dace_blocks_per_SM;
DACE_GPU_CHECK({self.backend}DeviceGetAttribute(&dace_number_SMs, {
                    "hipDeviceAttributeMultiprocessorCount"
                    if self.backend == "hip"
                    else "cudaDevAttrMultiProcessorCount"
                }, 0));
DACE_GPU_CHECK({self.backend}OccupancyMaxActiveBlocksPerMultiprocessor(&dace_blocks_per_SM, {kernel_name}, {
                    _topy(functools.reduce(sympy.Mul, block_dims, 1))
                }, {_topy(dynsmem_size)}));
int dace_number_blocks = ((int) ceil({
                    Config.get("compiler", "cuda", "persistent_map_SM_fraction")
                } * dace_number_SMs)) *
                         (dace_blocks_per_SM > 0 ? dace_blocks_per_SM : 1);
"""
            )
        elif is_persistent:
            # NOTE: The number of blocks assumes they are all resident at once, which a grid barrier requires. Static
            #       or dynamic shared memory can lower how many blocks fit on a multiprocessor below the configured
            #       occupancy, and the cooperative launch of a kernel with a grid barrier then fails.
            self._localcode.write(
                """
int dace_number_SMs;
DACE_GPU_CHECK({backend}DeviceGetAttribute(&dace_number_SMs, {sm_count}, 0));
int dace_number_blocks = ((int) ceil({fraction} * dace_number_SMs)) * {occupancy};
                """.format(
                    fraction=Config.get("compiler", "cuda", "persistent_map_SM_fraction"),
                    occupancy=Config.get("compiler", "cuda", "persistent_map_occupancy"),
                    backend=self.backend,
                    sm_count=(
                        "hipDeviceAttributeMultiprocessorCount"
                        if self.backend == "hip"
                        else "cudaDevAttrMultiProcessorCount"
                    ),
                )
            )

        max_streams = int(Config.get("compiler", "cuda", "max_concurrent_streams"))
        if max_streams >= 0:
            cudastream = common.gpu_stream_expr(scope_entry._cuda_stream)
        else:
            cudastream = "nullptr"

        # make sure dynamic map inputs are properly handled
        for e in dace.sdfg.dynamic_map_inputs(state, scope_entry):
            if e.data is not None and e.data.data == e.dst_conn:
                warnings.warn(
                    f"Dynamic map input name {e.data.data} is same as the dst connector. Will result in a name clash, omitting of code for this assignment is skipped."
                )
                comment_out_str = "// Omitted name clash on dynamic map input\n//"
            else:
                comment_out_str = ""
            self._localcode.write(
                comment_out_str
                + self._cpu_codegen.memlet_definition(sdfg, e.data, False, e.dst_conn, e.dst.in_connectors[e.dst_conn]),
                cfg,
                state_id,
                scope_entry,
            )

        gdims = "dace_number_blocks, 1, 1" if is_persistent else ", ".join(_topy(grid_dims))
        bdims = ", ".join(_topy(block_dims))

        # Ensure that an empty or negative sized iteration space does not causes an
        #  error. It is important that we check for `== 0` and `< 0`, this is for
        #  compatibility with the CPU backend, which considers these as a no-ops.
        if is_persistent:
            dimcheck = "dace_number_blocks <= 0"
        else:
            # We only issue a check if we can known at code generation time, that
            #  the size is positive we omit the test.
            # The check is omitted only for a size the facts at the kernel prove positive.
            facts = SymbolResolver().facts_at(cfg.state(state_id), scope_entry)
            single_dimchecks = [
                f"(({_topy(gdim)}) <= 0)" for gdim in grid_dims if not symbolic.provably_positive(gdim, facts)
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

        # Beyond the limit (of static and dynamic shared memory together), devices only grant dynamic shared memory
        # to kernels that opt in
        limit = common.gpu_max_static_shared_memory()
        if (static_smem_size + dynsmem_size > limit) != False:
            request = (
                f'DACE_KERNEL_REQUEST_DYNAMIC_SHARED_MEMORY({kernel_name}, "{kernel_name}", {_topy(dynsmem_size)});'
            )
            if symbolic.issymbolic(dynsmem_size):
                request = f"if (({_topy(dynsmem_size)}) > {limit - static_smem_size}) {{\n{request}\n}}"
            self._localcode.write(request, cfg, state_id, scope_entry)

        self._localcode.write(
            """
void  *{kname}_args[] = {{ {kargs} }};
gpuError_t __err = {backend}{launch}((void*){kname}, gpu_launch_dim3({gdims}), gpu_launch_dim3({bdims}), {kname}_args, {dynsmem}, {stream});""".format(
                kname=kernel_name,
                # A grid barrier needs every block resident at once, which only a cooperative launch guarantees (a
                # kernel that does not synchronize its grid, e.g., a grid-strided map, is launched as any other)
                launch="LaunchCooperativeKernel" if self._kernel_syncs_grid else "LaunchKernel",
                kargs=", ".join(["(void *)&" + arg for arg in prototype_kernel_args] + extra_kernel_args),
                gdims=gdims,
                bdims=bdims,
                dynsmem=_topy(dynsmem_size),
                stream=cudastream,
                backend=self.backend,
            ),
            cfg,
            state_id,
            scope_entry,
        )

        # Check kernel launch for errors
        self._localcode.write(f'DACE_KERNEL_LAUNCH_CHECK(__err, "{kernel_name}", {gdims}, {bdims});')

        self._emit_sync(self._localcode)

        # Close the runkernel function
        self._localcode.write("}")
        #######################
        # Add invocation to calling code (in another file)
        function_stream.write(
            "DACE_EXPORTED void __dace_runkernel_{}({});\n".format(
                kernel_name, ", ".join(state_param + kernel_args_typed + extra_call_args_typed)
            ),
            cfg,
            state_id,
            scope_entry,
        )

        # If there are dynamic Map inputs, put the kernel invocation in its own scope to avoid redefinitions.
        if dace.sdfg.has_dynamic_map_inputs(state, scope_entry):
            callsite_stream.write("{", cfg, state_id, scope_entry)

        # Synchronize all events leading to dynamic map range connectors
        for e in dace.sdfg.dynamic_map_inputs(state, scope_entry):
            if hasattr(e, "_cuda_event"):
                ev = e._cuda_event
                callsite_stream.write(
                    f"DACE_GPU_CHECK({self.backend}EventSynchronize(__state->gpu_context->events[{ev}]));",
                    cfg,
                    state_id,
                    [e.src, e.dst],
                )
            if e.data is not None and e.data.data == e.dst_conn:
                warnings.warn(
                    f"Dynamic map input name {e.data.data} is same as the dst connector. Will result in a name clash, omitting of code for this assignment is skipped."
                )
                comment_out_str = "// Omitted name clash on dynamic map input\n//"
            else:
                comment_out_str = ""
            callsite_stream.write(
                comment_out_str
                + self._cpu_codegen.memlet_definition(sdfg, e.data, False, e.dst_conn, e.dst.in_connectors[e.dst_conn]),
                cfg,
                state_id,
                node,
            )

        # Invoke kernel call
        callsite_stream.write(
            "__dace_runkernel_{}({});\n".format(
                kernel_name,
                ", ".join(
                    ["__state"] + [self.ptr(aname, arg, sdfg) for aname, arg in kernel_args.items()] + extra_call_args
                ),
            ),
            cfg,
            state_id,
            scope_entry,
        )

        # If there are dynamic Map inputs, put the kernel invocation in its own scope to avoid redefinitions.
        if dace.sdfg.has_dynamic_map_inputs(state, scope_entry):
            callsite_stream.write("}", cfg, state_id, scope_entry)

        synchronize_streams(sdfg, cfg, state, state_id, scope_entry, scope_exit, callsite_stream, self)

        # Instrumentation (post-kernel)
        if instr is not None:
            callsite_stream.write(outer_stream.getvalue())

    def detected_chiplet_count(self) -> int:
        """
        Returns the number of chiplets of the GPU of this machine, or 1 if it cannot be determined.

        Called when the ``compiler.cuda.chiplet_number`` configuration entry is left at its default of 0,
        which means that the number of chiplets has not been configured by the user. A detected number is
        written back to that entry, so that the rest of the process sees the number the code is generated
        for. Only the HIP backend is queried, chiplets being a feature of AMD GPUs, and a failure to
        determine the number leaves the entry alone and disables the distribution.
        """
        if self.backend != "hip":
            return 1

        chiplets = common.get_gpu_chiplet_count()
        if chiplets is None:
            return 1

        Config.set("compiler", "cuda", "chiplet_number", value=chiplets)
        return chiplets

    def chiplet_count(
        self,
        kernelmap_entry: nodes.MapEntry,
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
        generated by ``generate_kernel_scope`` alone. Kernels whose map has the
        ``allow_chiplet_threadblock_distribution`` property set to False are left alone as well.

        The number of chiplets comes from the ``compiler.cuda.chiplet_number`` configuration entry, whose
        default of 0 means that it is detected automatically (see ``detected_chiplet_count``).

        :param kernelmap_entry: Entry node of the kernel map.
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

        # A kernel that opts out of the distribution is left alone without any diagnostics, and without
        # querying the GPU for the number of its chiplets
        if not kernelmap_entry.map.allow_chiplet_threadblock_distribution:
            return 1

        if chiplets == 0:
            chiplets = self.detected_chiplet_count()

        if chiplets == 1:
            return 1

        if self.backend != "hip":
            warnings.warn(
                f'`compiler.cuda.chiplet_number` is set to {chiplets}, but the "{self.backend}" backend '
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

    def get_kernel_dimensions(self, dfg_scope):
        """
        Determines a GPU kernel's grid/block dimensions from map scopes.

        Ruleset for kernel dimensions:

            1. If only one map (device-level) exists, of an integer set ``S``,
                the block size is ``32x1x1`` and grid size is ``ceil(|S|/32)`` in
                1st dimension.
            2. If nested thread-block maps exist ``(T_1,...,T_n)``, grid
                size is ``|S|`` and block size is ``max(|T_1|,...,|T_n|)`` with
                block specialization.
            3. If block size can be overapproximated, it is (for
                dynamically-sized blocks that are bounded by a
                predefined size).
            4. If nested device maps exist, they generate extra grid dimensions (block size 1)
                as the sum of all their sizes ``(|T_1| + ... + |T_n|)``

        :note: Kernel dimensions are separate from the map
                variables, and they should be treated as such.
        :note: To make use of the grid/block 3D registers, we use multi-
                dimensional kernels up to 3 dimensions, and flatten the
                rest into the third dimension.
        """

        kernelmap_entry: nodes.MapEntry = dfg_scope.source_nodes()[0]
        is_persistent = kernelmap_entry.map.schedule == dtypes.ScheduleType.GPU_Persistent
        int_ceil = symbolic.int_ceil

        dims = gpu_helpers.kernel_dimensions(kernelmap_entry, dfg_scope.scope_subgraph(kernelmap_entry))
        grid_size, block_size, has_dtbmap = dims.grid_size, dims.block_size, dims.has_dtbmap
        extra_grid_dims, extra_dim_offsets = dims.extra_grid_dims, dims.extra_dim_offsets

        if dims.default_block_size:
            def_bsize = Config.get("compiler", "cuda", "default_block_size")
            warnings.warn(
                f'No `gpu_block_size` property specified on map "{kernelmap_entry.map.label}". '
                f"Falling back to the configuration entry `compiler.cuda.default_block_size`: {def_bsize}. "
                "You can either specify the block size to use with the gpu_block_size property, "
                "or by adding nested `GPU_ThreadBlock` maps, which map work to individual threads. "
                "For more information, see https://spcldace.readthedocs.io/en/latest/optimization/gpu.html"
            )
        if dims.linearized_default_ndims is not None:
            block_ndim, grid_ndim = dims.linearized_default_ndims
            warnings.warn(
                f"Default block size has more dimensions ({block_ndim}) than kernel dimensions "
                f'({grid_ndim}) in map "{kernelmap_entry.map.label}". Linearizing block '
                f"size to {block_size}. Consider setting the ``gpu_block_size`` property."
            )

        if len(dims.detected_block_sizes) > 1:
            # Raise an error if user has manually explicitly  defined both, the gpu_block_size and explicitly
            # threadBlock maps with conflicting block sizes.
            # NOTE: Conflicting block sizes from the 'AddThreadBlockMap' transformation are allowed.
            # For example, if the user sets `gpu_block_size = [13, 5, 12]` on a 2D GPU_Device map
            # without an inner thread-block map, the transformation inserts one with inferred
            # size [13, 5, 1] (missing dimension padded with 1). Since the maximum matches the
            # user-defined size, this is valid.
            preset_block_size = kernelmap_entry.map.gpu_block_size
            conflicting_block_sizes = (
                preset_block_size is not None and not kernelmap_entry in self._kernels_with_inserted_tb_maps
            )

            if conflicting_block_sizes:
                raise ValueError(
                    "Both the `gpu_block_size` property and internal thread-block "
                    "maps were defined with conflicting sizes for kernel "
                    f'"{kernelmap_entry.map.label}" (sizes detected: {dims.detected_block_sizes}). '
                    "Use `gpu_block_size` only if you do not need access to individual "
                    "thread-block threads, or explicit block-level synchronization (e.g., "
                    "`__syncthreads`). Otherwise, use internal maps with the `GPU_Threadblock` or "
                    "`GPU_ThreadBlock_Dynamic` schedules. For more information, see "
                    "https://spcldace.readthedocs.io/en/latest/optimization/gpu.html"
                )

            warnings.warn(
                "Multiple thread-block maps with different sizes detected for "
                f'kernel "{kernelmap_entry.map.label}": {dims.detected_block_sizes}. '
                f"Over-approximating to block size {block_size}.\n"
                "If this was not the intent, try tiling one of the thread-block maps to match."
            )

        # both thread-block map and dynamic thread-block map exist at the same time
        if dims.has_tbmap and has_dtbmap:
            raise NotImplementedError(
                "GPU_ThreadBlock and GPU_ThreadBlock_Dynamic are currently not supported in the same scope"
            )

        if is_persistent:
            grid_size = ["gridDim.x", "1", "1"]

        # Check block size against configured maximum values, if those can be determined
        total_bsize = prod(block_size)
        total_limit = int(Config.get("compiler", "cuda", "block_size_limit"))
        lastdim_limit = int(Config.get("compiler", "cuda", "block_size_lastdim_limit"))
        if (total_bsize > total_limit) == True:
            raise ValueError(
                f'Block size for kernel "{kernelmap_entry.map.label}" ({block_size}) '
                f"is larger than the possible number of threads per block ({total_limit}). "
                "The kernel will potentially not run, please reduce the thread-block size. "
                "To increase this limit, modify the `compiler.cuda.block_size_limit` "
                "configuration entry."
            )
        if (block_size[-1] > lastdim_limit) == True:
            raise ValueError(
                f'Last block size dimension for kernel "{kernelmap_entry.map.label}" ({block_size}) '
                "is larger than the possible number of threads in the last block dimension "
                f"({lastdim_limit}). The kernel will potentially not run, please reduce the "
                "thread-block size. To increase this limit, modify the "
                "`compiler.cuda.block_size_lastdim_limit` configuration entry."
            )

        # Distribute the thread-blocks of the first grid dimension over the chiplets of the GPU
        self._kernel_chiplet_count = self.chiplet_count(kernelmap_entry, is_persistent, has_dtbmap, extra_grid_dims)
        if self._kernel_chiplet_count > 1:
            # The hardware dispatches thread-block ``f`` to chiplet ``f % chiplets`` in a round-robin
            # fashion, and the flattened block index is ``blockIdx.x + blockIdx.y * gridDim.x +
            # blockIdx.z * gridDim.x * gridDim.y``. Padding ``gridDim.x`` to a multiple of the number of
            # chiplets makes the two trailing terms vanish modulo that number, so the chiplet of a block
            # is ``blockIdx.x % chiplets`` regardless of ``blockIdx.y`` and ``blockIdx.z``, which the
            # distribution therefore leaves untouched. Each chiplet receives a contiguous chunk of
            # ``ceil(grid_size[0] / chiplets)`` blocks of the first dimension (see the block index
            # computed in ``generate_kernel_scope``), together with the whole of the other dimensions.
            self._kernel_chiplet_chunk = int_ceil(grid_size[0], self._kernel_chiplet_count)
            original_grid_size = grid_size
            grid_size = [self._kernel_chiplet_chunk * self._kernel_chiplet_count] + grid_size[1:]
            if Config.get_bool("debugprint"):
                print(
                    f'Distributing the grid of kernel "{kernelmap_entry.map.label}" over '
                    f"{self._kernel_chiplet_count} chiplets, adjusting its size from {original_grid_size} to "
                    f"{grid_size}."
                )

        return grid_size, block_size, dims.has_tbmap, has_dtbmap, extra_dim_offsets

    def generate_kernel_scope(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg_scope: ScopeSubgraphView,
        state_id: int,
        kernel_map: nodes.Map,
        kernel_name: str,
        grid_dims: list,
        block_dims: list,
        has_tbmap: bool,
        has_dtbmap: bool,
        kernel_params: list,
        function_stream: CodeIOStream,
        kernel_stream: CodeIOStream,
    ) -> None:
        node = dfg_scope.source_nodes()[0]

        # Thread-block-level information of another kernel does not apply to this one
        self._scope_has_collaborative_copy = False
        # A lowered kernel brings its grid barriers as Sync nodes; the ones emitted for its states set this as well
        self._kernel_syncs_grid = has_grid_sync(cfg.node(state_id), node)

        # Get the thread/block index types
        index_types = common.gpu_map_index_types(sdfg, cfg.node(state_id), node)

        # Add extra opening brace (dynamic map ranges, closed in MapExit
        # generator)
        kernel_stream.write("{", cfg, state_id, node)

        # Add more opening braces for scope exit to close
        for dim in range(len(node.map.range) - 1):
            kernel_stream.write("{", cfg, state_id, node)

        # Generate all index arguments for kernel grid
        krange = subsets.Range(kernel_map.range[::-1])
        kdims = krange.size()
        dsym = [symbolic.symbol("__DAPB%d" % i) for i in range(len(krange))]
        bidx = krange.coord_at(dsym)

        # handle dynamic map inputs
        for e in dace.sdfg.dynamic_map_inputs(cfg.node(state_id), dfg_scope.source_nodes()[0]):
            if e.data is not None and e.data.data == e.dst_conn:
                warnings.warn(
                    f"Dynamic map input name {e.data.data} is same as the dst connector. Will result in a name clash, omitting of code for this assignment is skipped."
                )
                comment_out_str = "// Omitted name clash on dynamic map input\n//"
            else:
                comment_out_str = ""
            kernel_stream.write(
                comment_out_str
                + self._cpu_codegen.memlet_definition(sdfg, e.data, False, e.dst_conn, e.dst.in_connectors[e.dst_conn]),
                cfg,
                state_id,
                dfg_scope.source_nodes()[0],
            )

        # do not generate an index if the kernel map is persistent
        chiplet_count = self._kernel_chiplet_count
        chiplet_chunk = self._kernel_chiplet_chunk
        if node.map.schedule != dtypes.ScheduleType.GPU_Persistent:
            # First three dimensions are evaluated directly
            for i in range(min(len(krange), 3)):
                varname = kernel_map.params[-i - 1]
                index_type = index_types[varname]

                if chiplet_count > 1 and i == 0:
                    # Contiguous partitioning: the chiplet of a block is ``blockIdx.x % chiplets`` and its
                    # slot within that chiplet is ``blockIdx.x / chiplets``, so chiplet k owns the blocks
                    # [k * chunk .. (k + 1) * chunk - 1] of this dimension (see ``get_kernel_dimensions``)
                    bidx_x = _widen_register("blockIdx.x", index_type)
                    block_expr = "((%s %% %d) * %s + %s / %d)" % (
                        bidx_x,
                        chiplet_count,
                        _topy(chiplet_chunk),
                        bidx_x,
                        chiplet_count,
                    )
                else:
                    # If we defaulted to a fixed number of threads per block, offset by thread ID
                    block_expr = _widen_register(f"blockIdx.{_named_idx(min(i, 2))}", index_type)
                if not has_tbmap or has_dtbmap:
                    block_expr = f"({block_expr} * {_topy(block_dims[i])} + threadIdx.{_named_idx(i)})"

                # Delinearize third dimension if necessary
                if i == 2 and len(krange) > 3:
                    block_expr = f"({block_expr} / ({_topy(functools.reduce(sympy.Mul, kdims[3:], 1))}))"

                expr = _topy(bidx[i]).replace("__DAPB%d" % i, block_expr)

                kernel_stream.write(f"{index_type.ctype} {varname} = {expr};", cfg, state_id, node)
                self._dispatcher.defined_vars.add(varname, DefinedType.Scalar, index_type.ctype)

            # Delinearize beyond the third dimension
            if len(krange) > 3:
                for i in range(3, len(krange)):
                    varname = kernel_map.params[-i - 1]
                    index_type = index_types[varname]

                    block_expr = _widen_register("blockIdx.z", index_type)
                    if not has_tbmap or has_dtbmap:
                        block_expr = f"({block_expr} * {_topy(block_dims[2])} + threadIdx.z)"

                    # true dim i = z / ('*'.join(kdims[i+1:])) % kdims[i]
                    block_expr = f"(({block_expr} / ({_topy(functools.reduce(sympy.Mul, kdims[i + 1 :], 1))})) % ({_topy(kdims[i])}))"

                    expr = _topy(bidx[i]).replace("__DAPB%d" % i, block_expr)
                    kernel_stream.write(f"{index_type.ctype} {varname} = {expr};", cfg, state_id, node)
                    self._dispatcher.defined_vars.add(varname, DefinedType.Scalar, index_type.ctype)

        # Dispatch internal code
        assert not self._in_device_code
        self._in_device_code = True
        self._kernel_map = node
        self._kernel_state = cfg.node(state_id)
        self._block_dims = block_dims
        self._grid_dims = grid_dims

        # Emit internal array allocation (deallocation handled at MapExit)
        self._frame.allocate_arrays_in_scope(sdfg, cfg, node, function_stream, kernel_stream)

        scope_entry = dfg_scope.source_nodes()[0]

        # Generate conditions for this block's execution using min and max
        # element, e.g., skipping out-of-bounds threads in trailing block
        # unless this is handled by another map down the line
        if (not has_tbmap or has_dtbmap) and node.map.schedule != dtypes.ScheduleType.GPU_Persistent:
            dsym_end = [d + bs - 1 for d, bs in zip(dsym, self._block_dims)]
            minels = krange.min_element()
            maxels = krange.max_element()
            for i, (v, minel, maxel) in enumerate(zip(kernel_map.params[::-1], minels, maxels)):
                condition = ""

                # Optimize conditions if they are always true
                if i >= 3 or not index_starts_at(dsym[i], minel):
                    condition += f"{v} >= {_topy(minel)}"
                # The grid of the distributed dimension is padded to a multiple of the number of
                # chiplets, so its trailing blocks always have to be masked out
                if (
                    i >= 3
                    or (chiplet_count > 1 and i == 0)
                    or grid_overruns(krange, i)
                    or ((dsym_end[i] < maxel) != False and not symbolic.is_multiple(dsym_end[i], self._block_dims[i]))
                    or (self._block_dims[i] > maxel) == True
                ):
                    if len(condition) > 0:
                        condition += " && "
                    condition += f"{v} < {_topy(maxel + 1)}"
                if len(condition) > 0:
                    self._kernel_grid_conditions.append(f"if ({condition}) {{")
                    if not has_dtbmap:
                        kernel_stream.write(f"if ({condition}) {{", cfg, state_id, scope_entry)
                else:
                    self._kernel_grid_conditions.append("{")
                    if not has_dtbmap:
                        kernel_stream.write("{", cfg, state_id, scope_entry)

        # The conditions above are only generated when no inner thread-block map handles them. The blocks a chiplet
        # padding or an over-approximated dimension adds to the grid are masked at grid level, so their conditions are
        # needed either way. They are not added to ``_kernel_grid_conditions`` because those are only re-emitted around
        # grid synchronization, which requires nested device maps.
        end_conditions = []
        if has_tbmap and not has_dtbmap and node.map.schedule != dtypes.ScheduleType.GPU_Persistent:
            end_conditions = [
                f"{v} < {_topy(maxel + 1)}"
                for i, (v, maxel) in enumerate(zip(kernel_map.params[::-1], krange.max_element()))
                if (chiplet_count > 1 and i == 0) or grid_overruns(krange, i)
            ]
        if end_conditions:
            kernel_stream.write(f"if ({' && '.join(end_conditions)}) {{", cfg, state_id, scope_entry)

        self._dispatcher.dispatch_subgraph(
            sdfg, cfg, dfg_scope, state_id, function_stream, kernel_stream, skip_entry_node=True
        )

        if end_conditions:
            kernel_stream.write("}", cfg, state_id, node)

        if not has_tbmap and not has_dtbmap and node.map.schedule != dtypes.ScheduleType.GPU_Persistent:
            for _ in kernel_map.params:
                kernel_stream.write("}", cfg, state_id, node)

        self._block_dims = None
        self._kernel_map = None
        self._kernel_state = None
        self._in_device_code = False
        self._grid_dims = None
        self._kernel_chiplet_count = 1
        self._kernel_chiplet_chunk = 1

    def get_next_scope_entries(self, dfg, scope_entry):
        parent_scope_entry = dfg.entry_node(scope_entry)
        # We're in a nested SDFG, use full graph
        if parent_scope_entry is None:
            parent_scope = dfg
        else:
            parent_scope = dfg.scope_subgraph(parent_scope_entry)

        # Get all non-sequential scopes from the same level
        all_scopes = [
            node
            for node in parent_scope.bfs_nodes(scope_entry)
            if isinstance(node, nodes.EntryNode) and node.map.schedule != dtypes.ScheduleType.Sequential
        ]

        # TODO: Fix to include *next* scopes, without concurrent scopes

        return all_scopes[all_scopes.index(scope_entry) + 1 :]

    def _emits_grid_barrier(self, state: SDFGState, scope_entry: nodes.EntryNode) -> bool:
        """
        Returns whether the scope generator synchronizes the thread block or grid at the end of the given map.

        :param state: The state containing the map.
        :param scope_entry: Entry node of a map within a kernel.
        :return: True if a synchronization point follows the map.
        """
        if self.get_next_scope_entries(state, scope_entry):
            return True
        parent = xfh.get_parent_map(state, scope_entry)
        return parent is not None and parent[0].schedule == dtypes.ScheduleType.Sequential

    def _nested_grid_barrier_required(self, nsdfg: SDFG) -> bool:
        """
        Returns whether any device map within the given nested SDFG synchronizes the grid.

        :param nsdfg: A nested SDFG generated within a kernel.
        :return: True if the kernel needs to declare a grid barrier.
        """
        return any(
            isinstance(node, nodes.MapEntry)
            and node.map.schedule == dtypes.ScheduleType.GPU_Device
            and self._emits_grid_barrier(parent, node)
            for node, parent in nsdfg.all_nodes_recursive()
        )

    def generate_devicelevel_scope(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg_scope: StateSubgraphView,
        state_id: int,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        # Sanity check
        assert self._in_device_code

        dfg = cfg.state(state_id)
        scope_entry = dfg_scope.source_nodes()[0]
        scope_exit = dfg.exit_node(scope_entry)
        scope_map = scope_entry.map
        index_types = common.gpu_map_index_types(sdfg, dfg, scope_entry)

        # Add extra opening brace (dynamic map ranges, closed in MapExit
        # generator)
        callsite_stream.write("{", cfg, state_id, scope_entry)

        if scope_map.schedule == dtypes.ScheduleType.GPU_ThreadBlock_Dynamic:
            if self.backend == "hip":
                raise NotImplementedError("Dynamic thread-block maps on HIP are currently unsupported")
            if len(scope_map.params) > 1:
                raise ValueError(
                    "Only one-dimensional maps are supported for dynamic block map schedule (got %d)"
                    % len(scope_map.params)
                )
            total_block_size = 1
            for bdim in self._block_dims:
                if symbolic.issymbolic(bdim, sdfg.constants):
                    raise ValueError(
                        f"Block size has to be constant for block-wide dynamic map schedule (got {str(bdim)})"
                    )
                total_block_size *= bdim

            ##### TODO (later): Generalize
            # Find thread-block param map and its name
            if self._block_dims[1] != 1 or self._block_dims[2] != 1:
                raise NotImplementedError("Dynamic block map schedule only implemented for 1D blocks currently")

            # The shared scheduling state, placed with the rest of shared memory (see ``LowerDynamicMapState``). Its
            # data type is the index type of the scheduler.
            dynmap_state = scope_entry._cuda_dynmap_state
            dynmap_state_desc = sdfg.arrays[dynmap_state]
            index_type = dynmap_state_desc.dtype
            is_wide = index_type.bytes > 4
            template_args = f"{'true' if Config.get_bool('compiler', 'cuda', 'dynamic_map_fine_grained') else 'false'}"
            template_args += f", {total_block_size}"
            # The warp size and the index type default to 32 and 32 bits (see ``dynmap.cuh``)
            warp_size = common.gpu_warp_size()
            if is_wide or warp_size != 32:
                template_args += f", {warp_size}"
            if is_wide:
                template_args += f", {index_type.ctype}"
            dynmap_class = f"dace::DynamicMap<{template_args}>"
            dynmap_state_bytes = sym2cpp(dynmap_state_desc.total_size_in_bytes)
            callsite_stream.write(
                f"static_assert(sizeof({dynmap_class}::shared_type) <= {dynmap_state_bytes}, "
                f'"The scheduling state of dynamic map {scope_map.label} exceeds its shared memory");',
                cfg,
                state_id,
                scope_entry,
            )

            # Define all input connectors of this map entry
            # Note: no need for a C scope around these, as there will not be
            #       more than one dynamic thread-block map in a GPU device map
            dynmap_ctype = index_type.ctype if is_wide else "unsigned int"
            callsite_stream.write(
                f"{dynmap_ctype} __dace_dynmap_begin = 0, __dace_dynmap_end = 0;", cfg, state_id, scope_entry
            )

            outer_scope = dfg.entry_node(scope_entry)
            current_sdfg = sdfg
            while not outer_scope and current_sdfg:
                current_state = current_sdfg.parent
                nsdfg_node = current_sdfg.parent_nsdfg_node
                outer_scope = current_state.entry_node(nsdfg_node)
                current_sdfg = current_state.parent
            if not outer_scope:
                raise ValueError(f"Failed to find the outer scope of {scope_entry}")
            for cond in self._kernel_grid_conditions:
                callsite_stream.write(cond, cfg, state_id, scope_entry)

            # NOTE: Dynamic map inputs must be defined both outside and inside the dynamic Map schedule.
            # They define inside the schedule the bounds of the any nested Maps.
            # They define outside the schedule the bounds of the dynamic Map's for-loop invocation.
            # NOTE: The value of the dynamic Map's variable may differ inside and outside the schedule.
            for e in dace.sdfg.dynamic_map_inputs(dfg, scope_entry):
                if e.data is not None and e.data.data == e.dst_conn:
                    warnings.warn(
                        f"Dynamic map input name {e.data.data} is same as the dst connector. Will result in a name clash, omitting of code for this assignment is skipped."
                    )
                    comment_out_str = "// Omitted name clash on dynamic map input\n//"
                else:
                    comment_out_str = ""
                callsite_stream.write(
                    comment_out_str
                    + self._cpu_codegen.memlet_definition(
                        sdfg, e.data, False, e.dst_conn, e.dst.in_connectors[e.dst_conn]
                    ),
                    cfg,
                    state_id,
                    scope_entry,
                )

            dynmap_var = scope_map.params[0]
            dynmap_begin = scope_map.range[0][0]
            dynmap_end = scope_map.range[0][1] + 1
            dynmap_step = scope_map.range[0][2]
            if dynmap_step != 1:
                dynmap_var = f"{dynmap_var}_idx"
                dynmap_begin = 0
                dynmap_end = f"int_ceil({dynmap_end - dynmap_begin}, {dynmap_step})"
            callsite_stream.write(
                f"__dace_dynmap_begin = {dynmap_begin};\n__dace_dynmap_end = {dynmap_end};",
                cfg,
                state_id,
                scope_entry,
            )

            # Close kernel grid conditions
            for _ in self._kernel_grid_conditions:
                callsite_stream.write("}", cfg, state_id, scope_entry)

            dynmap_state_ptr = self.ptr(dynmap_state, dynmap_state_desc, sdfg)
            callsite_stream.write(
                f"{dynmap_class}::"
                f"schedule(*reinterpret_cast<{dynmap_class}::shared_type *>({dynmap_state_ptr}), __dace_dynmap_begin, "
                f"__dace_dynmap_end, {outer_scope.map.params[-1]}, [&](auto {outer_scope.map.params[-1]}, "
                f"auto {dynmap_var}) {{",
                cfg,
                state_id,
                scope_entry,
            )

            for e in dace.sdfg.dynamic_map_inputs(dfg, scope_entry):
                if e.data is not None and e.data.data == e.dst_conn:
                    warnings.warn(
                        f"Dynamic map input name {e.data.data} is same as the dst connector. Will result in a name clash, omitting of code for this assignment is skipped."
                    )
                    comment_out_str = "// Omitted name clash on dynamic map input\n//"
                else:
                    comment_out_str = ""
                callsite_stream.write(
                    comment_out_str
                    + self._cpu_codegen.memlet_definition(
                        sdfg, e.data, False, e.dst_conn, e.dst.in_connectors[e.dst_conn]
                    ),
                    cfg,
                    state_id,
                    scope_entry,
                )

            if dynmap_step != 1:
                # Up to 32 bits, the parameter takes the type of its range, as the lambda's parameters do
                dynmap_param_ctype = index_type.ctype if is_wide else "auto"
                callsite_stream.write(
                    f"{dynmap_param_ctype} {scope_map.params[0]} = "
                    f"{scope_map.range[0][0]} + {dynmap_step} * {dynmap_var};",
                    cfg,
                    state_id,
                    scope_entry,
                )

            # Emit internal array allocation (deallocation handled at MapExit)
            self._frame.allocate_arrays_in_scope(sdfg, cfg, scope_entry, function_stream, callsite_stream)

        elif scope_map.schedule == dtypes.ScheduleType.GPU_Device:
            dfg_kernel = self._kernel_state.scope_subgraph(self._kernel_map)
            grid_dims, block_dims, has_tbmap, has_dtbmap, extra_gdim_offsets = self.get_kernel_dimensions(dfg_kernel)

            if self._kernel_map.map == dtypes.ScheduleType.GPU_Persistent and len(scope_map.params) > 1:
                raise ValueError(
                    "Only one-dimensional device maps are currently supported for persistent kernel maps (got %d)"
                )

            if self._kernel_map.schedule == dtypes.ScheduleType.GPU_Persistent:
                is_persistent = True
                block_dims = self._block_dims
                node = dfg_scope.source_nodes()[0]

                device_map_range = subsets.Range(scope_map.range[::-1])
                device_map_dims = device_map_range.size()
                dsym = [symbolic.symbol("__DAPB%d" % i) for i in range(len(device_map_range))]
                bidx = device_map_range.coord_at(dsym)

                # handle dynamic map inputs
                for e in dace.sdfg.dynamic_map_inputs(dfg, scope_entry):
                    if e.data is not None and e.data.data == e.dst_conn:
                        warnings.warn(
                            f"Dynamic map input name {e.data.data} is same as the dst connector. Will result in a name clash, omitting of code for this assignment is skipped."
                        )
                        comment_out_str = "// Omitted name clash on dynamic map input\n//"
                    else:
                        comment_out_str = ""
                    callsite_stream.write(
                        comment_out_str
                        + self._cpu_codegen.memlet_definition(
                            sdfg, e.data, False, e.dst_conn, e.dst.in_connectors[e.dst_conn]
                        ),
                        cfg,
                        state_id,
                        scope_entry,
                    )

                # variables that need to be declared + the value they need to be initialized with
                declarations = []

                for i in range(min(len(device_map_range), 3)):
                    varname = scope_map.params[-i - 1]

                    # Delinearize third dimension if necessary
                    if i == 2 and len(device_map_range) > 3:
                        block_expr = "({} / ({}))".format(
                            _widen_register("blockIdx.z", index_types[varname]),
                            _topy(functools.reduce(sympy.Mul, device_map_dims[3:], 1)),
                        )
                    else:
                        block_expr = _widen_register(f"blockIdx.{_named_idx(i)}", index_types[varname])
                        # If we defaulted to 32 threads per block, offset by thread ID
                        if not has_tbmap or has_dtbmap:
                            block_expr = f"({block_expr} * {_topy(block_dims[i])} + threadIdx.{_named_idx(i)})"

                    expr = _topy(bidx[i]).replace("__DAPB%d" % i, block_expr)

                    declarations.append((varname, expr))

                    self._dispatcher.defined_vars.add(varname, DefinedType.Scalar, index_types[varname].ctype)

                # Delinearize beyond the third dimension
                if len(device_map_range) > 3:
                    for i in range(3, len(device_map_range)):
                        varname = scope_map.params[-i - 1]
                        # true dim i = z / ('*'.join(kdims[i+1:])) % kdims[i]
                        block_expr = "({} / ({})) % ({})".format(
                            _widen_register("blockIdx.z", index_types[varname]),
                            _topy(functools.reduce(sympy.Mul, device_map_dims[i + 1 :], 1)),
                            _topy(device_map_dims[i]),
                        )

                        expr = _topy(bidx[i]).replace("__DAPB%d" % i, block_expr)

                        declarations.append((varname, expr))

                        self._dispatcher.defined_vars.add(varname, DefinedType.Scalar, index_types[varname].ctype)

                kmap_min = subsets.Range(self._kernel_map.range[::-1]).min_element()
                kmap_max = subsets.Range(self._kernel_map.range[::-1]).max_element()

                # if has_tbmap == False and has_dtbmap == False:
                dsym_end = [d + bs - 1 for d, bs in zip(dsym, self._block_dims)]
                minels = device_map_range.min_element()
                maxels = device_map_range.max_element()
                for i, (v, minel, maxel) in enumerate(zip(scope_map.params[::-1], minels, maxels)):
                    condition = ""

                    # Optimize conditions if they are always true
                    if i >= 3 or not index_starts_at(dsym[i], minel):
                        condition += f"{v} >= {_topy(minel)}"
                    if (
                        i >= 3
                        or grid_overruns(device_map_range, i)
                        or (
                            (dsym_end[i] < maxel) != False
                            and not symbolic.is_multiple(dsym_end[i], self._block_dims[i])
                        )
                        or (self._block_dims[i] > maxel) == True
                    ):
                        if len(condition) > 0:
                            condition += " && "
                        if has_dtbmap:
                            condition += "{mapIdx} < int_ceil({max}, {bs}) * {bs}".format(
                                mapIdx=v,
                                max=_topy(maxel + 1),
                                bs=_topy(block_dims[i]),
                            )
                        else:
                            condition += f"{v} < {_topy(maxel + 1)}"

                    if is_persistent and not has_tbmap:
                        stride = "{} * {}".format(_widen_register("gridDim.x", index_types[v]), _topy(block_dims[i]))
                    elif is_persistent and has_tbmap:
                        stride = _widen_register("gridDim.x", index_types[v])
                    else:
                        stride = self._grid_dims[i] if has_tbmap else (kmap_max[i] + 1 - kmap_min[i])

                    if len(condition) > 0:
                        varname, expr = declarations.pop(0)
                        callsite_stream.write(
                            f"for ({index_types[varname].ctype} {varname} = {expr}; {condition}; {varname} += {stride}) {{",
                            cfg,
                            state_id,
                            node,
                        )
                    else:
                        # will only be entered once
                        varname, expr = declarations.pop(0)
                        callsite_stream.write(
                            f"{index_types[varname].ctype} {varname} = {expr};\n{{",
                            cfg,
                            state_id,
                            node,
                        )

                # Emit internal array allocation here for GPU_ThreadBlock (deallocation handled at MapExit)
                self._frame.allocate_arrays_in_scope(sdfg, cfg, scope_entry, function_stream, callsite_stream)

            else:  # Device map in Device map
                brange = subsets.Range(scope_map.range[::-1])
                kdims = brange.size()
                dsym = [
                    symbolic.symbol("__DAPT%d" % i) - off
                    for i, off in zip(range(len(brange)), extra_gdim_offsets[scope_map])
                ]
                gdims = len(self._kernel_map.params)
                relevant_block_dims = self._block_dims[gdims:] + [1] * len(scope_map.params)
                dsym_end = [d + (bs * rng[2]) - 1 for d, bs, rng in zip(dsym, relevant_block_dims, brange)]
                tidx = brange.coord_at(dsym)
                if len(brange) + gdims > 3:
                    raise NotImplementedError("Delinearization with nested scope maps not yet implemented")

                # First three dimensions are evaluated directly
                for i in range(len(brange)):
                    varname = scope_map.params[-i - 1]
                    idx = _named_idx(i + gdims)
                    block_expr = _widen_register(f"blockIdx.{idx}", index_types[varname])
                    if relevant_block_dims[i] != 1:
                        block_expr = f"({block_expr} * {_topy(relevant_block_dims[i])} + threadIdx.{idx})"

                    expr = _topy(tidx[i]).replace("__DAPT%d" % i, block_expr)
                    ctype = index_types[varname].ctype
                    callsite_stream.write(f"{ctype} {varname} = {expr};", cfg, state_id, scope_entry)
                    self._dispatcher.defined_vars.add(varname, DefinedType.Scalar, ctype)

                # Emit internal array allocation (deallocation handled at MapExit)
                self._frame.allocate_arrays_in_scope(sdfg, cfg, scope_entry, function_stream, callsite_stream)

                # Generate conditions for this subgrid's execution using min and max
                # element, e.g. skipping out-of-bounds threads
                minels = brange.min_element()
                maxels = brange.max_element()
                for i, (v, minel, maxel) in enumerate(zip(scope_map.params[::-1], minels, maxels)):
                    condition = ""

                    # Optimize conditions if they are always true
                    #############################################

                    # Block range start
                    if i >= 3 or not index_starts_at(dsym[i], minel):
                        condition += f"{v} >= {_topy(minel)}"

                    # Special case: block size is exactly the range of the map (0:b)
                    if i >= 3:
                        skipcond = False
                    else:
                        skipcond = dsym_end[i].subs({dsym[i]: minel}) == maxel

                    # Block range end
                    if i >= 3 or (not skipcond and (dsym_end[i] < maxel) != True):
                        if len(condition) > 0:
                            condition += " && "
                        condition += f"{v} < {_topy(maxel + 1)}"

                    # Emit condition in code
                    if len(condition) > 0:
                        self._kernel_grid_conditions.append(f"if ({condition}) {{")
                        callsite_stream.write(f"if ({condition}) {{", cfg, state_id, scope_entry)
                    else:
                        self._kernel_grid_conditions.append("{")
                        callsite_stream.write("{", cfg, state_id, scope_entry)

        else:
            for dim in range(len(scope_map.range)):
                callsite_stream.write("{", cfg, state_id, scope_entry)

        # Generate all index arguments for block
        if scope_map.schedule == dtypes.ScheduleType.GPU_ThreadBlock:
            if self._scope_has_collaborative_copy:
                # Emit post-copy synchronization
                callsite_stream.write("__syncthreads();", cfg, state_id, scope_entry)
                # Reset thread-block-level information
                self._scope_has_collaborative_copy = False

            brange = subsets.Range(scope_map.range[::-1])
            kdims = brange.size()
            dsym = [symbolic.symbol("__DAPT%d" % i) for i in range(len(brange))]
            dsym_end = [d + (bs * rng[2]) - 1 for d, bs, rng in zip(dsym, self._block_dims, brange)]
            tidx = brange.coord_at(dsym)

            # First three dimensions are evaluated directly
            for i in range(min(len(brange), 3)):
                varname = scope_map.params[-i - 1]

                # Delinearize third dimension if necessary
                if i == 2 and len(brange) > 3:
                    block_expr = f"(threadIdx.z / ({_topy(functools.reduce(sympy.Mul, kdims[3:], 1))}))"
                else:
                    block_expr = f"threadIdx.{_named_idx(i)}"

                expr = _topy(tidx[i]).replace("__DAPT%d" % i, block_expr)
                ctype = index_types[varname].ctype
                callsite_stream.write(f"{ctype} {varname} = {expr};", cfg, state_id, scope_entry)
                self._dispatcher.defined_vars.add(varname, DefinedType.Scalar, ctype)

            # Delinearize beyond the third dimension
            if len(brange) > 3:
                for i in range(3, len(brange)):
                    varname = scope_map.params[-i - 1]
                    # true dim i = z / ('*'.join(kdims[i+1:])) % kdims[i]
                    block_expr = f"(threadIdx.z / ({_topy(functools.reduce(sympy.Mul, kdims[i + 1 :], 1))})) % ({_topy(kdims[i])})"

                    expr = _topy(tidx[i]).replace("__DAPT%d" % i, block_expr)
                    ctype = index_types[varname].ctype
                    callsite_stream.write(f"{ctype} {varname} = {expr};", cfg, state_id, scope_entry)
                    self._dispatcher.defined_vars.add(varname, DefinedType.Scalar, ctype)

            # Emit internal array allocation here (deallocation handled at MapExit)
            self._frame.allocate_arrays_in_scope(sdfg, cfg, scope_entry, function_stream, callsite_stream)

            # Generate conditions for this block's execution using min and max
            # element, e.g. skipping out-of-bounds threads in trailing block
            minels = brange.min_element()
            maxels = brange.max_element()
            guarded = False
            for i, (v, minel, maxel) in enumerate(zip(scope_map.params[::-1], minels, maxels)):
                condition = ""

                # Optimize conditions if they are always true
                #############################################

                # Block range start
                if i >= 3 or not index_starts_at(dsym[i], minel):
                    condition += f"{v} >= {_topy(minel)}"

                # Special case: block size is exactly the range of the map (0:b)
                if i >= 3:
                    skipcond = False
                else:
                    skipcond = dsym_end[i].subs({dsym[i]: minel}) == maxel

                # Block range end
                if i >= 3 or (not skipcond and (dsym_end[i] < maxel) != True):
                    if len(condition) > 0:
                        condition += " && "
                    condition += f"{v} < {_topy(maxel + 1)}"

                # Emit condition in code
                if len(condition) > 0:
                    callsite_stream.write(f"if ({condition}) {{", cfg, state_id, scope_entry)
                    guarded = True
                else:
                    callsite_stream.write("{", cfg, state_id, scope_entry)

            # A map with fewer dimensions than the thread block runs on its first threads in the others
            for i in self._unmapped_block_dims(scope_map):
                callsite_stream.write(f"if (threadIdx.{_named_idx(i)} == 0) {{", cfg, state_id, scope_entry)
                guarded = True
            if not guarded:
                self._whole_warp_scopes.add(scope_entry)

        ##########################################################

        # need to handle subgraphs appropriately if they contain
        # dynamic thread block maps
        if any(
            (
                isinstance(node, dace.nodes.MapEntry)
                and node != scope_entry
                and node.map.schedule == dtypes.ScheduleType.GPU_ThreadBlock_Dynamic
            )
            for node in dfg_scope.nodes()
        ):
            subgraphs = dace.sdfg.concurrent_subgraphs(dfg_scope)
            for subdfg in subgraphs:
                components = dace.sdfg.utils.separate_maps(
                    cfg.state(state_id),
                    subdfg,
                    dtypes.ScheduleType.GPU_ThreadBlock_Dynamic,
                )

                for c in components:
                    if not isinstance(c, dace.sdfg.scope.ScopeSubgraphView):
                        callsite_stream.write(
                            f"if ({scope_map.params[0]} < {_topy(subsets.Range(scope_map.range[::-1]).max_element()[0] + 1)}) {{",
                            cfg,
                            state_id,
                            scope_entry,
                        )

                    self._dispatcher.dispatch_subgraph(
                        sdfg, cfg, c, state_id, function_stream, callsite_stream, skip_entry_node=False
                    )

                    if not isinstance(c, dace.sdfg.scope.ScopeSubgraphView):
                        callsite_stream.write("}")

            # exit node gets lost in the process, thus needs to be
            # dispatched manually
            self._dispatcher.dispatch_node(sdfg, cfg, dfg_scope, state_id, scope_exit, function_stream, callsite_stream)

        else:
            # Generate contents normally
            self._dispatcher.dispatch_subgraph(
                sdfg, cfg, dfg_scope, state_id, function_stream, callsite_stream, skip_entry_node=True
            )

        # If there are any other threadblock maps down the road,
        # synchronize the thread-block / grid
        if self._emits_grid_barrier(dfg, scope_entry):
            # Thread-block synchronization
            if scope_entry.map.schedule == dtypes.ScheduleType.GPU_ThreadBlock:
                callsite_stream.write("__syncthreads();", cfg, state_id, scope_entry)
            # Grid synchronization (kernel fusion)
            elif (
                scope_entry.map.schedule == dtypes.ScheduleType.GPU_Device
                and self._kernel_map.schedule == dtypes.ScheduleType.GPU_Device
            ):
                # Escape grid conditions
                for _ in self._kernel_grid_conditions:
                    callsite_stream.write("}", cfg, state_id, scope_entry)

                # Synchronize entire grid
                callsite_stream.write(sync_code(SyncScope.GRID, self.backend), cfg, state_id, scope_entry)
                self._kernel_syncs_grid = True

                # Rewrite grid conditions
                for cond in self._kernel_grid_conditions:
                    callsite_stream.write(cond, cfg, state_id, scope_entry)

    def generate_node(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.Node,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        if self.node_dispatch_predicate(sdfg, dfg, node):
            # Dynamically obtain node generator according to class name
            gen = getattr(self, "_generate_" + type(node).__name__, False)
            if gen is not False:  # Not every node type has a code generator here
                gen(sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream)
                return

        if not self._in_device_code:
            self._cpu_codegen.generate_node(sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream)
            return

        if isinstance(node, nodes.ExitNode):
            self._locals.clear_scope(self._code_state.indentation + 1)

        if self._in_device_code and isinstance(node, nodes.MapExit):
            return  # skip

        self._cpu_codegen.generate_node(sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream)

    def runs_on_whole_warps(self, scope_entry: nodes.EntryNode) -> bool:
        return scope_entry in self._whole_warp_scopes

    def generate_nsdfg_header(self, sdfg, cfg, state, state_id, node, memlet_references, sdfg_label):
        # Other threads of the kernel may write global memory that this function only reads (e.g., before a
        # __syncthreads, or in another task of a persistent kernel): "const __restrict__" would let the compiler read
        # it through the non-coherent read-only cache, or move the reads across the synchronization. Data that the
        # whole kernel only reads keeps the qualifiers of the kernel's arguments.
        in_global_memory = {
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
            may_alias=in_global_memory,
        )

    def generate_nsdfg_call(self, sdfg, cfg, state, node, memlet_references, sdfg_label):
        return self._cpu_codegen.generate_nsdfg_call(
            sdfg, cfg, state, node, memlet_references, sdfg_label, state_struct=False
        )

    def generate_nsdfg_arguments(self, sdfg, cfg, dfg, state, node):
        result = self._cpu_codegen.generate_nsdfg_arguments(sdfg, cfg, dfg, state, node)

        # Pass down only the kernel's extra arguments that belong to this nested SDFG or its descendants.
        # Passing all of them would make the signature depend on the enclosing kernel, so nested SDFGs
        # deduplicated by ``unique_functions`` would be called with arguments their definition lacks.
        owners = set(node.sdfg.all_sdfgs_recursive())
        extra_args = [arg for arg in self.extra_nsdfg_args if self._extra_nsdfg_arg_owner.get(arg[1]) in owners]
        result.extend([(atype, aname, aname) for atype, aname, _ in extra_args])
        for arg in extra_args:
            defined_type, ctype = self._dispatcher.defined_vars.get(arg[1], 1)
            self._dispatcher.defined_vars.add(arg[1], defined_type, ctype)

        return result

    def _generate_NestedSDFG(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.NestedSDFG,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        old_schedule = self._toplevel_schedule
        old_below_toplevel = self._below_toplevel_sdfg
        nested_schedule = get_node_schedule(sdfg, dfg, node)
        if nested_schedule != dtypes.ScheduleType.Default:
            self._toplevel_schedule = nested_schedule
        # A device-level scope is already open, so this SDFG sits inside one of its components
        # rather than being the state machine that scope is made of.
        self._below_toplevel_sdfg = old_schedule in dtypes.GPU_SCHEDULES
        old_codegen = self._cpu_codegen.calling_codegen
        self._cpu_codegen.calling_codegen = self

        self._cpu_codegen._generate_NestedSDFG(sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream)

        self._cpu_codegen.calling_codegen = old_codegen
        self._toplevel_schedule = old_schedule
        self._below_toplevel_sdfg = old_below_toplevel

    def _generate_MapExit(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.MapExit,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        if isinstance(node, nodes.MapExit) and node.map.gpu_force_syncthreads:
            callsite_stream.write("__syncthreads();", cfg, state_id)

        if node.map.schedule == dtypes.ScheduleType.GPU_Device:
            # Remove grid invocation conditions
            for i in range(len(node.map.params)):
                if self._kernel_grid_conditions:
                    self._kernel_grid_conditions.pop()

        elif node.map.schedule == dtypes.ScheduleType.GPU_ThreadBlock:
            # Close block invocation conditions
            for i in range(len(node.map.params) + len(self._unmapped_block_dims(node.map))):
                callsite_stream.write("}", cfg, state_id, node)

        elif node.map.schedule == dtypes.ScheduleType.GPU_ThreadBlock_Dynamic:
            # Close lambda function
            callsite_stream.write("});", cfg, state_id, node)
            # Close block invocation
            callsite_stream.write("}", cfg, state_id, node)
            return

        self._cpu_codegen._generate_MapExit(sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream)

    def _unmapped_block_dims(self, block_map: nodes.Map) -> list[int]:
        """The dimensions of the thread block (up to three) that a thread-block map does not span."""
        return [i for i in range(len(block_map.params), 3) if self._block_dims[i] != 1]

    def _get_thread_id(self) -> str:
        result = "threadIdx.x"
        if self._block_dims[1] != 1:
            result += f" + ({sym2cpp(self._block_dims[0])}) * threadIdx.y"
        if self._block_dims[2] != 1:
            result += f" + ({sym2cpp(self._block_dims[0] * self._block_dims[1])}) * threadIdx.z"
        return result

    def _get_warp_id(self) -> str:
        return f"(({self._get_thread_id()}) / warpSize)"

    def _get_block_id(self) -> str:
        result = "blockIdx.x"
        if self._block_dims[1] != 1:
            result += " + gridDim.x * blockIdx.y"
        if self._block_dims[2] != 1:
            result += " + gridDim.x * gridDim.y * blockIdx.z"
        return result

    def _generate_condition_from_location(
        self, name: str, index_expr: str, node: nodes.Tasklet, callsite_stream: CodeIOStream
    ) -> str:
        if name not in node.location:
            return 0

        location: int | str | subsets.Range = node.location[name]
        if isinstance(location, str) and ":" in location:
            location = subsets.Range.from_string(location)
        elif symbolic.issymbolic(location):
            location = sym2cpp(location)

        if isinstance(location, subsets.Range):
            # Range of indices
            if len(location) != 1:
                raise ValueError(f"Only one-dimensional ranges are allowed for {name} specialization, {location} given")
            begin, end, stride = location[0]
            rb, re, rs = sym2cpp(begin), sym2cpp(end), sym2cpp(stride)
            cond = ""
            cond += f"(({index_expr}) >= {rb}) && (({index_expr}) <= {re})"
            if stride != 1:
                cond += f" && ((({index_expr}) - {rb}) % {rs} == 0)"

            callsite_stream.write(f"if ({cond}) {{")
        else:
            # Single-element
            callsite_stream.write(f"if (({index_expr}) == {location}) {{")

        return 1

    def _generate_Tasklet(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.Tasklet,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        generated_preamble_scopes = 0
        if self._in_device_code:
            # If location dictionary prescribes that the code should run on a certain group of threads/blocks,
            # add condition
            generated_preamble_scopes += self._generate_condition_from_location(
                "gpu_thread", self._get_thread_id(), node, callsite_stream
            )
            generated_preamble_scopes += self._generate_condition_from_location(
                "gpu_warp", self._get_warp_id(), node, callsite_stream
            )
            generated_preamble_scopes += self._generate_condition_from_location(
                "gpu_block", self._get_block_id(), node, callsite_stream
            )

        # Call standard tasklet generation
        old_codegen = self._cpu_codegen.calling_codegen
        self._cpu_codegen.calling_codegen = self
        self._cpu_codegen._generate_Tasklet(sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream)
        self._cpu_codegen.calling_codegen = old_codegen

        if generated_preamble_scopes > 0:
            # Generate appropriate postamble
            for i in range(generated_preamble_scopes):
                callsite_stream.write("}", cfg, state_id, node)

    def make_ptr_vector_cast(self, *args, **kwargs):
        return cpp.make_ptr_vector_cast(*args, **kwargs)

    def ptr(
        self,
        name: str,
        desc: dt.Data,
        sdfg: SDFG = None,
        subset: subsets.Subset | None = None,
        is_write: bool | None = None,
        ancestor: int = 0,
    ) -> str:
        """
        Returns a string that points to the data based on its name and descriptor.

        :param name: Data name.
        :param desc: Data descriptor.
        :param sdfg: SDFG in which the data resides.
        :param subset: Optional subset associated with the data.
        :param is_write: Whether the access is a write access.
        :param ancestor: Scope ancestor level.
        :return: C-compatible name that can be used to access the data.
        """
        return cpp.ptr(name, desc, sdfg, self._frame)

    def emit_interstate_variable_declaration(
        self, name: str, dtype: dtypes.typeclass, callsite_stream: CodeIOStream, sdfg: SDFG
    ):
        isvar = dt.Scalar(dtype)
        callsite_stream.write(f"{isvar.as_arg(with_types=True, name=name)};\n", sdfg)
        self._frame.dispatcher.defined_vars.add(name, DefinedType.Scalar, dtype.ctype)


########################################################################
########################################################################
########################################################################
########################################################################
# Helper functions and classes


def is_grid_constant(desc: dt.Data) -> bool:
    """True if ``desc`` must be a ``__grid_constant__`` kernel parameter.

    For now this only includes the TMA descriptor."""
    return isinstance(desc, dt.Scalar) and desc.dtype.ctype == "CUtensorMap"


def index_starts_at(index: sympy.Expr, begin: sympy.Expr) -> bool:
    """Whether a grid index never falls below ``begin``. Assumes ``__DAPB*`` and ``__DAPT*`` symbols are nonnegative."""
    names = frozenset(s.name for s in index.free_symbols if s.name.startswith(("__DAPB", "__DAPT")))
    from_zero = [symbolic.Relation(symbolic.RelationKind.LE, sympy.Integer(0), symbolic.symbol(name)) for name in names]
    return symbolic.provably_le(begin, index, symbolic.Facts(from_zero, names))


def grid_overruns(rng: subsets.Range, dim: int) -> bool:
    """
    Whether a grid counts dimension ``dim`` of ``rng`` by an over-approximation, so it has threads past the exact end
    that the kernel must mask: a bound is a ``SymExpr``, such as the end ``Min(N, 32) - 1`` of a clipped tile.
    """
    return any(isinstance(bound, symbolic.SymExpr) for bound in rng.ranges[dim])


def _topy(arr):
    """Converts an array of symbolic variables (or one) to C++ strings."""
    if not isinstance(arr, list):
        return cppunparse.pyexpr2cpp(symbolic.symstr(arr, cpp_mode=True), c_operators=True)
    return [cppunparse.pyexpr2cpp(symbolic.symstr(d, cpp_mode=True), c_operators=True) for d in arr]


# The dynamic shared memory of a kernel, which the flat buffers of ``gpu_shared_memory`` refer to
_DYNAMIC_SHARED_MEMORY_SYMBOL = "__dace_dynsmem_extern"


def _widen_register(register: str, dtype: dtypes.typeclass) -> str:
    """
    Casts a hardware index or dimension register (e.g., ``blockIdx.x``, ``gridDim.x``) to an index type wider than
    32 bits. The registers are 32-bit unsigned, so an index computed from them, such as ``blockIdx.x * 64``, would
    otherwise wrap around before it is widened.

    :param register: The register expression.
    :param dtype: The type of the index computed from the register.
    :return: The register expression, cast to ``dtype`` if it is wider than 32 bits.
    """
    if dtype.bytes > 4:
        return f"static_cast<{dtype.ctype}>({register})"
    return register


def _named_idx(idx):
    """Converts 0 to x, 1 to y, 2 to z, or raises an exception."""
    if idx < 0 or idx > 2:
        raise ValueError("idx must be between 0 and 2, got %d" % idx)
    return ("x", "y", "z")[idx]


def _get_storagename(storage):
    """Returns a string containing the name of the storage location.
    Example: dtypes.StorageType.GPU_Shared will return "Shared"."""
    sname = str(storage)
    return sname[sname.rindex("_") + 1 :]


def _get_const_params(dfg_scope):
    state = dfg_scope.graph
    sdfg = dfg_scope.parent
    scope_entry = dfg_scope.source_nodes()[0]
    scope_exit = state.exit_node(scope_entry)
    input_params = {e.data.data for e in state.in_edges(scope_entry)}
    output_params = {e.data.data for e in state.out_edges(scope_exit)}
    # A size-1 kernel can write a container inside its scope and hand nothing out
    output_params |= {n.data for n in dfg_scope.data_nodes() if is_written(state, n)}
    toplevel_params = {
        node.data
        for node in dfg_scope.nodes()
        if isinstance(node, nodes.AccessNode) and sdfg.arrays[node.data].toplevel
    }
    dynamic_inputs = {e.data.data for e in dace.sdfg.dynamic_map_inputs(state, scope_entry)}
    return input_params - (output_params | toplevel_params | dynamic_inputs)
