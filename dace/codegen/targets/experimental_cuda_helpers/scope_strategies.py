# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Scope-emission strategies (RAII bracket managers) for the experimental CUDA codegen."""

from abc import ABC, abstractmethod

from dace import cpf_lowering, dtypes, subsets, symbolic
from dace.codegen import common
from dace.codegen.cpf_summary import PRIVATE_NOTE
from dace.codegen.dispatcher import DefinedType, TargetDispatcher
from dace.codegen.prettycode import CodeIOStream
from dace.codegen.targets.cpp import sym2cpp
from dace.codegen.targets.cpu import (
    collect_gpu_block_reductions,
    drain_gpu_block_reduction,
    register_gpu_block_reduction,
)
from dace.codegen.targets.cuda import (
    _named_idx,
    chiplet_padding_condition,
    kernel_grid_conditions,
    kernel_index_definitions,
    kernel_launch_qualifiers,
)
from dace.codegen.targets.experimental_cuda import ExperimentalCUDACodeGen, KernelSpec
from dace.config import Config
from dace.cpf_lowering import LoopClass, Reason
from dace.sdfg import SDFG, ScopeSubgraphView, SDFGState, nodes
from dace.sdfg.narrowing import as_map_entry
from dace.sdfg.state import ControlFlowRegion, StateSubgraphView
from dace.transformation import helpers
from dace.transformation.dataflow.add_threadblock_map import product
from dace.transformation.passes.canonicalize.annotate_loop_kinds import parallel_hint


def emit_dim_index_definitions(
    scope_map,
    axis: str,
    index_types,
    callsite_stream: CodeIOStream,
    cfg: ControlFlowRegion,
    state_id: int,
    anchor_node,
    dispatcher: TargetDispatcher,
):
    """Emit ``{type} {var_name} = {expr};`` per map dim from the symbolic map coordinates.

    ``axis`` is ``'blockIdx'`` (kernel scope) or ``'threadIdx'`` (thread-block scope). The first
    three dims map directly to ``axis.{x|y|z}``; further dims delinearize off ``axis.z``.

    :returns: ``(map_range, sym_indices, sym_coords)`` for callers building downstream guards.
    """
    map_range = subsets.Range(scope_map.range[::-1])  # reversed for memory coalescing
    dimensions = len(map_range)
    dim_sizes = map_range.size()
    sym_indices = [symbolic.symbol(f"__SYM_IDX{i}") for i in range(dimensions)]
    sym_coords = map_range.coord_at(sym_indices)

    for dim in range(dimensions):
        var_name = scope_map.params[-dim - 1]  # reversed
        if dim < 3:
            expr = f"{axis}.{_named_idx(dim)}"
            if dim == 2 and dimensions > 3:
                tail = product(dim_sizes[3:])
                expr = f"({expr} / ({sym2cpp(tail)}))"
        else:
            tail = product(dim_sizes[dim + 1 :])
            expr = f"(({axis}.z / ({sym2cpp(tail)})) % ({sym2cpp(dim_sizes[dim])}))"
        var_def = sym2cpp(sym_coords[dim]).replace(f"__SYM_IDX{dim}", expr)
        ctype = index_types[var_name].ctype
        callsite_stream.write(f"{ctype} {var_name} = {var_def};", cfg, state_id, anchor_node)
        dispatcher.defined_vars.add(var_name, DefinedType.Scalar, ctype)

    return map_range, sym_indices, sym_coords


class ScopeGenerationStrategy(ABC):
    """Base strategy for generating GPU scope code.

    Subclasses set ``SCHEDULE`` (matched by ``applicable()`` against the source MapEntry's
    schedule), ``SCOPE_COMMENT`` and ``SCOPE_HINT``, implement ``generate()``, and reuse the
    ``dispatch_and_deallocate`` tail.
    """

    SCHEDULE: dtypes.ScheduleType = None
    SCOPE_COMMENT: str = ""
    #: What the scope is, for whoever reads a CPF rendering; a pass that made the scope says more in
    #: the map's ``specialization_hint``, which follows it.
    SCOPE_HINT: str = ""

    def __init__(self, codegen: ExperimentalCUDACodeGen):
        self.codegen: ExperimentalCUDACodeGen = codegen
        self._dispatcher: TargetDispatcher = codegen._dispatcher
        self._current_kernel_spec: KernelSpec = codegen._current_kernel_spec

    def applicable(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg_scope: ScopeSubgraphView,
        state_id: int,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> bool:
        return as_map_entry(dfg_scope.source_nodes()[0]).map.schedule == self.SCHEDULE

    @abstractmethod
    def generate(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg_scope: ScopeSubgraphView,
        state_id: int,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ):
        raise NotImplementedError("Abstract class")

    def write_scope_hint(
        self, node: nodes.MapEntry, cfg: ControlFlowRegion, state_id: int, callsite_stream: CodeIOStream
    ):
        """Explain the scope ahead of it in a CPF rendering; a no-op in an ordinary build."""
        hint = cpf_lowering.hint_comment("\n".join(filter(None, (self.SCOPE_HINT, node.specialization_hint))))
        if hint:
            callsite_stream.write(hint.rstrip("\n"), cfg, state_id, node)

    def dispatch_and_deallocate(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg_scope: ScopeSubgraphView,
        state_id: int,
        entry_node: nodes.MapEntry,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ):
        """Common tail of every ``generate``: dispatch the inner subgraph,
        then deallocate scope-local arrays."""
        self._dispatcher.dispatch_subgraph(
            sdfg, cfg, dfg_scope, state_id, function_stream, callsite_stream, skip_entry_node=True
        )
        self.codegen._frame.deallocate_arrays_in_scope(sdfg, cfg, entry_node, function_stream, callsite_stream)


def open_block_reductions(
    strategy: "ScopeGenerationStrategy",
    sdfg: SDFG,
    cfg: ControlFlowRegion,
    state_id: int,
    scope_entry: nodes.MapEntry,
    block_dims,
    stream: CodeIOStream,
) -> list:
    """Declare and identity-initialize the register partial of every map-exit WCR accumulator under
    ``scope_entry`` that folds by ``gpucub::BlockReduce`` plus one atomic per block. Emit before the
    bounds guard, so out-of-range threads still join the barrier-using fold."""
    reductions = collect_gpu_block_reductions(
        sdfg, cfg.state(state_id), scope_entry, block_dims, strategy.codegen._frame
    )
    covered = strategy.codegen._cpu_codegen._gpu_block_reduction_covered
    for red in reductions:
        stream.write(register_gpu_block_reduction(red, covered), cfg, state_id, scope_entry)
    return reductions


def drain_block_reductions(
    strategy: "ScopeGenerationStrategy",
    reductions: list,
    label: str,
    cfg: ControlFlowRegion,
    state_id: int,
    scope_entry: nodes.MapEntry,
    stream: CodeIOStream,
):
    """Fold the partials :func:`open_block_reductions` declared; emit after the bounds guard closes."""
    covered = strategy.codegen._cpu_codegen._gpu_block_reduction_covered
    for i, red in enumerate(reductions):
        stream.write(drain_gpu_block_reduction(red, f"{label}_{i}", covered), cfg, state_id, scope_entry)


def class_line_and_notes(hint: str | None, sdfg: SDFG) -> tuple[str, str]:
    """``hint`` split into its ``parallel`` class line ("" when it has none) and the lines that follow; its ``private
    per iteration`` list keeps the data ``sdfg``, the map's own SDFG, holds (a pass that moved the map out of a nested
    SDFG left the nested names, which the kernel does not have)."""
    lines = (hint or "").split("\n")
    if not lines[0].startswith(LoopClass.PARALLEL.prefix):
        return "", "\n".join(filter(None, lines))
    first = lines[0]
    private = PRIVATE_NOTE.search(first)
    if private is not None:
        held = [name for name in map(str.strip, private.group(1).split(",")) if name in sdfg.arrays]
        kept = f"; private per iteration: {', '.join(held)}" if held else ""
        first = first[: private.start()] + kept + first[private.end() :]
    return first, "\n".join(lines[1:])


def block_fold_note(
    sdfg: SDFG, state: SDFGState, entry: nodes.MapEntry, block_dims: list, per_thread: bool, frame
) -> str:
    """How the kernel ``entry`` folds the map-exit WCR accumulators of its thread blocks ("" when it folds none),
    decided by :func:`collect_gpu_block_reductions`, the collector the fold is emitted from: a rendering claims a
    ``gpucub::BlockReduce`` and its atomic only where the code has them."""
    scopes = [entry] if per_thread else []
    scopes += [
        node
        for node in state.scope_subgraph(entry, include_entry=False, include_exit=False).nodes()
        if isinstance(node, nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.GPU_ThreadBlock
    ]
    folds = []
    for scope in scopes:
        for red in collect_gpu_block_reductions(sdfg, state, scope, block_dims, frame):
            if red["shared"]:
                folds.append(
                    f"each block accumulates {red['data']} in a block-private copy and commits each element with one "
                    "atomic"
                )
            else:
                folds.append(
                    f"each block folds its threads' partials of {red['data']} (gpucub::BlockReduce) and adds them with "
                    "one atomic"
                )
    return "; ".join(dict.fromkeys(folds))


def kernel_hint(state: SDFGState, entry: nodes.MapEntry, block_dims: list, fold: str = "", masked: bool = True) -> str:
    """The comment of a kernel: ONE class line, the class and reason of the loop the kernel runs (the program loop's
    own line when the kernel map carries it, else the line its accesses give it, a reduction where it accumulates),
    then how the launch grid maps that loop's iterations to threads, then ``fold`` (:func:`block_fold_note`). A pass
    that shaped the kernel (grid-stride) wrote the mapping itself. ``masked``: whether a per-thread kernel guards the
    threads past its range."""
    first, notes = class_line_and_notes(entry.specialization_hint, state.sdfg)
    tail = f"; {fold}" if fold else ""
    if cpf_lowering.KERNEL_MAPPING in first:
        return "\n".join(filter(None, (f"{first}{tail}", notes)))
    if not first:
        first = parallel_hint(state, entry, [])
    threads = sym2cpp(product(block_dims))
    inner = [child for child in state.scope_children()[entry] if isinstance(child, nodes.MapEntry)]
    # A thread-block map the kernel map strip-mines: the two split one loop, a thread per iteration
    block = next(
        (
            child
            for child in inner
            if child.map.schedule == dtypes.ScheduleType.GPU_ThreadBlock
            and str(child.map.range[0][0]) == entry.map.params[-1]
        ),
        None,
    )
    if block is None and threads_inside(state, entry):
        mapping = (
            f"one thread block per iteration of {', '.join(entry.map.params)} (the launch grid), its {threads} "
            "threads split the work of that iteration"
        )
    elif block is not None:
        mapping = (
            f"one GPU thread per iteration of {', '.join(block.map.params)} (the launch grid), {threads} per "
            f"thread block{TRAILING_MASKED if masks_trailing_threads(block.map, block_dims) else ''}"
        )
    else:
        mapping = (
            f"one GPU thread per iteration of {', '.join(entry.map.params)} (the launch grid), blocks of {threads} "
            f"threads{TRAILING_MASKED if masked else ''}"
        )
    return "\n".join(filter(None, (f"{first}{cpf_lowering.KERNEL_MAPPING}{mapping}{tail}", notes)))


def threads_inside(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether a map under the kernel ``entry`` (through nested SDFGs too) spreads over the threads of a block."""
    for node in state.scope_subgraph(entry, include_entry=False, include_exit=False).nodes():
        if isinstance(node, nodes.MapEntry) and node.map.schedule in dtypes.GPU_THREAD_SCHEDULES:
            return True
        if isinstance(node, nodes.NestedSDFG) and any(
            isinstance(inner, nodes.MapEntry) and inner.map.schedule in dtypes.GPU_THREAD_SCHEDULES
            for inner, unused_parent in node.sdfg.all_nodes_recursive()
        ):
            return True
    return False


#: How a thread-block map spreads its iterations, appended to the class line of the program loop it runs.
THREAD_BLOCK_MAPPING = "one iteration per thread"
#: What a mapping adds when an ``if`` skips the threads past the loop's range.
TRAILING_MASKED = ", trailing threads masked"


def exact_block_dim(start, end, step, block_dim) -> bool:
    """Whether a thread-block map dimension ``start:end+1:step`` takes exactly the ``block_dim`` threads of its block
    dimension, so no thread falls past its end and no guard masks one."""
    return start + block_dim * step - 1 == end


def masks_trailing_threads(scope_map: nodes.Map, block_dims: list) -> bool:
    """Whether the thread-block map ``scope_map`` guards the threads past its range, as
    :meth:`ThreadBlockScopeGenerator.generate` emits the guard."""
    map_range = subsets.Range(scope_map.range[::-1])
    bounds = zip(map_range.min_element(), map_range.max_element(), map_range, block_dims)
    return len(map_range) > 3 or not all(exact_block_dim(lo, hi, rng[2], dim) for lo, hi, rng, dim in bounds)


def thread_block_hint(sdfg: SDFG, entry: nodes.MapEntry, block_dims: list) -> str:
    """The comment of a thread-block map: ONE class line, the class and reason of the program loop it runs when it
    carries one, then how its threads share that loop out."""
    first, notes = class_line_and_notes(entry.specialization_hint, sdfg)
    mapping = THREAD_BLOCK_MAPPING + (TRAILING_MASKED if masks_trailing_threads(entry.map, block_dims) else "")
    if first:
        first = f"{first}{cpf_lowering.THREAD_BLOCK_MAPPING}{mapping}"
    else:
        first = f"{LoopClass.PARALLEL.prefix}{Reason.THREAD_BLOCK.value}: {mapping}"
    return "\n".join(filter(None, (first, notes)))


class KernelScopeGenerator(ScopeGenerationStrategy):
    SCHEDULE = dtypes.ScheduleType.GPU_Device
    SCOPE_COMMENT = "Kernel scope"

    def write_scope_hint(
        self, node: nodes.MapEntry, cfg: ControlFlowRegion, state_id: int, callsite_stream: CodeIOStream
    ):
        """Explain the kernel ahead of it in a CPF rendering (:func:`kernel_hint`); a no-op in an ordinary build."""
        if not cpf_lowering.standalone():
            return
        state, spec = cfg.state(state_id), self._current_kernel_spec
        fold = block_fold_note(cfg.sdfg, state, node, spec.block_dims, spec.per_thread, self.codegen._frame)
        masked = any(
            " < " in condition
            for condition in kernel_grid_conditions(node.map, spec.block_dims, spec.chiplets, spec.grid_folded)
        )
        hint = cpf_lowering.hint_comment(kernel_hint(state, node, spec.block_dims, fold, masked))
        if hint:
            callsite_stream.write(hint.rstrip("\n"), cfg, state_id, node)

    def generate(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg_scope: ScopeSubgraphView,
        state_id: int,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ):

        with ScopeManager(
            sdfg=sdfg,
            cfg=cfg,
            dfg_scope=dfg_scope,
            state_id=state_id,
            function_stream=function_stream,
            callsite_stream=callsite_stream,
            comment=self.SCOPE_COMMENT,
            brackets_on_enter=False,
        ) as scope_manager:
            self.write_scope_hint(self._current_kernel_spec.kernel_map_entry, cfg, state_id, callsite_stream)
            scope_manager.open(prefix=self.kernel_signature(dfg_scope))
            self.codegen._frame.generate_constants(sdfg, callsite_stream)

            kernel_spec = self._current_kernel_spec
            kernel_entry_node = kernel_spec.kernel_map_entry  # == dfg_scope.source_nodes()[0]
            self.codegen.define_dynamic_range_inputs(sdfg, cfg, state_id, kernel_entry_node, callsite_stream)

            for var_name, expr in kernel_index_definitions(
                kernel_spec.kernel_map,
                kernel_spec.block_dims,
                kernel_spec.per_thread,
                kernel_spec.chiplets,
                kernel_spec.chiplet_chunk,
                kernel_spec.index_types,
                kernel_spec.grid_folded,
            ):
                ctype = kernel_spec.index_types[var_name].ctype
                callsite_stream.write(f"{ctype} {var_name} = {expr};", cfg, state_id, kernel_entry_node)
                self._dispatcher.defined_vars.add(var_name, DefinedType.Scalar, ctype)
            # Without a thread-block map every thread handles one iteration and masks the trailing blocks,
            # and the kernel map's own WCR accumulators fold across the block (``emit_tree_reductions``
            # gates the legacy codegen only).
            reductions = []
            if kernel_spec.per_thread:
                reductions = open_block_reductions(
                    self, sdfg, cfg, state_id, kernel_entry_node, kernel_spec.block_dims, callsite_stream
                )
            unguarded = scope_manager.opened
            if kernel_spec.per_thread:
                conditions = kernel_grid_conditions(
                    kernel_spec.kernel_map, kernel_spec.block_dims, kernel_spec.chiplets, kernel_spec.grid_folded
                )
            else:
                padded = kernel_spec.chiplets > 1 or kernel_spec.grid_folded
                conditions = [chiplet_padding_condition(kernel_spec.kernel_map)] if padded else []
            for condition in filter(None, conditions):
                scope_manager.open(condition=condition)

            self.codegen._frame.allocate_arrays_in_scope(sdfg, cfg, kernel_entry_node, function_stream, callsite_stream)

            self.dispatch_and_deallocate(
                sdfg, cfg, dfg_scope, state_id, kernel_entry_node, function_stream, callsite_stream
            )
            scope_manager.close_to(unguarded)
            drain_block_reductions(
                self, reductions, kernel_spec.kernel_name, cfg, state_id, kernel_entry_node, callsite_stream
            )

    def kernel_signature(self, dfg_scope: ScopeSubgraphView) -> str:
        kernel_name = self._current_kernel_spec.kernel_name
        kernel_args = self._current_kernel_spec.kernel_args_typed
        block_dims = self._current_kernel_spec.block_dims
        node = dfg_scope.source_nodes()[0]

        maxnreg, launch_bounds = kernel_launch_qualifiers(node, block_dims)

        qualifiers = " ".join(q for q in ("__global__ void", maxnreg, launch_bounds, kernel_name) if q)
        return f"{qualifiers}({', '.join(kernel_args)}) "


class TileKernelScopeGenerator(KernelScopeGenerator):
    """A kernel over BLOCK tile nodes as a CUDA Tile C++ ``__tile_global__`` function, one tile block per map
    iteration (``compiler.cuda.tile_backend: cuda_tile``). The tile kernel walker of the Python backend writes the
    body, so the nodes of the kernel are not dispatched."""

    SCOPE_COMMENT = "Tile kernel scope"

    def applicable(self, sdfg, cfg, dfg_scope, state_id, function_stream, callsite_stream) -> bool:
        # Avoid import loop
        from dace.codegen.python.kernel import holds_tile_ops

        entry = as_map_entry(dfg_scope.source_nodes()[0])
        return (
            super().applicable(sdfg, cfg, dfg_scope, state_id, function_stream, callsite_stream)
            and Config.get("compiler", "cuda", "tile_backend") == "cuda_tile"
            and holds_tile_ops(sdfg, cfg.state(state_id), entry)
        )

    def generate(self, sdfg, cfg, dfg_scope, state_id, function_stream, callsite_stream):
        # Avoid import loop
        from dace.codegen.python.dialects.cuda_tile_cpp import PRELUDE, CppKernelEmitter, CudaTileCpp, CudaTileCppFlags
        from dace.sdfg.utils import dfs_topological_sort

        spec = self._current_kernel_spec
        state = cfg.state(state_id)
        emitter = CppKernelEmitter(sdfg, CudaTileCpp())
        order = [n for n in dfs_topological_sort(state) if not isinstance(n, nodes.ExitNode)]
        emitter.kernel(sdfg, state, state.scope_dict(), order, spec.kernel_map_entry)
        # The build takes the tile flags only now that it holds tile code
        self._dispatcher.used_environments.add(CudaTileCppFlags.full_class_path())
        if PRELUDE not in function_stream.getvalue():
            function_stream.write(PRELUDE, cfg, state_id, spec.kernel_map_entry)
        callsite_stream.write(f"__tile_global__ void {spec.kernel_name}({', '.join(spec.args_typed)}) {{")
        callsite_stream.write("    namespace ct = cuda::tiles;")
        for line in emitter.lines:
            callsite_stream.write(line)
        callsite_stream.write("}")


def tile_kernel_dimensions(entry: nodes.MapEntry) -> tuple[list, list]:
    """The grid of a tile kernel, one block per map iteration with the last parameter along x, and its blocks of one
    tile thread each."""
    grid = [symbolic.int_ceil(end - begin + 1, step) for begin, end, step in reversed(entry.map.range)]
    return grid + [1] * (3 - len(grid)), [1, 1, 1]


class ThreadBlockScopeGenerator(ScopeGenerationStrategy):
    SCHEDULE = dtypes.ScheduleType.GPU_ThreadBlock
    SCOPE_COMMENT = "ThreadBlock Scope"

    def write_scope_hint(
        self, node: nodes.MapEntry, cfg: ControlFlowRegion, state_id: int, callsite_stream: CodeIOStream
    ):
        """Explain the thread block ahead of it in a CPF rendering (:func:`thread_block_hint`)."""
        hint = cpf_lowering.hint_comment(thread_block_hint(cfg.sdfg, node, self._current_kernel_spec.block_dims))
        if hint:
            callsite_stream.write(hint.rstrip("\n"), cfg, state_id, node)

    def generate(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg_scope: ScopeSubgraphView,
        state_id: int,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ):

        self.write_scope_hint(dfg_scope.source_nodes()[0], cfg, state_id, callsite_stream)
        with ScopeManager(
            sdfg=sdfg,
            cfg=cfg,
            dfg_scope=dfg_scope,
            state_id=state_id,
            function_stream=function_stream,
            callsite_stream=callsite_stream,
            comment=self.SCOPE_COMMENT,
        ) as scope_manager:
            node = dfg_scope.source_nodes()[0]
            scope_map = as_map_entry(node).map
            kernel_block_dims = self._current_kernel_spec.block_dims

            state = cfg.state(state_id)
            index_types = common.gpu_map_index_types(
                sdfg, state, node, self.codegen._frame.symbols_defined_at(state, node)
            )
            map_range, symbolic_indices, _sym_coords = emit_dim_index_definitions(
                scope_map, "threadIdx", index_types, callsite_stream, cfg, state_id, node, self._dispatcher
            )

            symbolic_index_bounds = [
                idx + (block_dim * rng[2]) - 1
                for idx, block_dim, rng in zip(symbolic_indices, kernel_block_dims, map_range)
            ]

            self.codegen._frame.allocate_arrays_in_scope(sdfg, cfg, node, function_stream, callsite_stream)

            # Map-exit WCR accumulators fold by gpucub::BlockReduce and one atomic per block, always
            # (``emit_tree_reductions`` gates the legacy codegen only).
            reductions = open_block_reductions(self, sdfg, cfg, state_id, node, kernel_block_dims, callsite_stream)
            unguarded = scope_manager.opened

            # Guard each dim so out-of-bounds threads in a trailing block are skipped.
            minels = map_range.min_element()
            maxels = map_range.max_element()
            for dim, (var_name, start, end) in enumerate(zip(scope_map.params[::-1], minels, maxels)):
                # Emit only the bounds that are not provably always-true.
                condition = ""

                if dim >= 3 or (symbolic_indices[dim] >= start) != True:
                    condition += f"{var_name} >= {sym2cpp(start)}"

                # Special case: block size is exactly the range of the map (0:b)
                skipcond = dim < 3 and exact_block_dim(start, end, map_range[dim][2], kernel_block_dims[dim])

                if dim >= 3 or (not skipcond and (symbolic_index_bounds[dim] < end) != True):
                    if len(condition) > 0:
                        condition += " && "
                    condition += f"{var_name} < {sym2cpp(end + 1)}"

                if len(condition) > 0:
                    scope_manager.open(condition=condition)

            self.dispatch_and_deallocate(sdfg, cfg, dfg_scope, state_id, node, function_stream, callsite_stream)
            scope_manager.close_to(unguarded)
            drain_block_reductions(self, reductions, scope_map.label, cfg, state_id, node, callsite_stream)


class WarpScopeGenerator(ScopeGenerationStrategy):
    SCHEDULE = dtypes.ScheduleType.GPU_Warp
    SCOPE_COMMENT = "WarpLevel Scope"
    SCOPE_HINT = "parallel -- warp: independent iterations, one per warp of the block"

    def generate(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg_scope: ScopeSubgraphView,
        state_id: int,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ):

        self.write_scope_hint(dfg_scope.source_nodes()[0], cfg, state_id, callsite_stream)
        with ScopeManager(
            sdfg=sdfg,
            cfg=cfg,
            dfg_scope=dfg_scope,
            state_id=state_id,
            function_stream=function_stream,
            callsite_stream=callsite_stream,
            comment=self.SCOPE_COMMENT,
        ) as scope_manager:
            kernel_spec = self._current_kernel_spec
            block_dims = kernel_spec.block_dims
            warpSize = common.gpu_warp_size()

            state_dfg = cfg.state(state_id)
            node = dfg_scope.source_nodes()[0]
            scope_map = as_map_entry(node).map

            map_range = subsets.Range(scope_map.range[::-1])  # Reversed for potential better performance
            warp_dim = len(map_range)

            # These sizes and bounds may be symbolic.
            num_threads_in_block = product(block_dims)
            warp_dim_bounds = [max_elem + 1 for max_elem in map_range.max_element()]
            num_warps = product(warp_dim_bounds)

            ids_ctype = common.gpu_thread_id_type().ctype

            self.handle_GPU_Warp_scope_guards(
                state_dfg, node, map_range, warp_dim, num_threads_in_block, num_warps, callsite_stream, scope_manager
            )

            flat_thread_idx_expr = flat_thread_index_expr(block_dims)
            threadID_name = "ThreadId_%s_%d_%d_%d" % (
                scope_map.label,
                cfg.cfg_id,
                state_dfg.block_id,
                state_dfg.node_id(node),
            )

            callsite_stream.write(
                f"{ids_ctype} {threadID_name} = ({flat_thread_idx_expr}) / {warpSize};", cfg, state_id, node
            )
            self._dispatcher.defined_vars.add(threadID_name, DefinedType.Scalar, ids_ctype)

            # Compute the map indices (the warp indices), in reverse parameter order.
            for i in range(warp_dim):
                var_name = scope_map.params[-i - 1]
                expr = warp_index_expr(threadID_name, warp_dim_bounds, i)
                callsite_stream.write(f"{ids_ctype} {var_name} = {expr};", cfg, state_id, node)
                self._dispatcher.defined_vars.add(var_name, DefinedType.Scalar, ids_ctype)

            self.codegen._frame.allocate_arrays_in_scope(sdfg, cfg, node, function_stream, callsite_stream)

            # Guard conditions for warp execution.
            if num_warps * warpSize != num_threads_in_block:
                condition = f"{threadID_name} < {num_warps}"
                scope_manager.open(condition)

            warp_range = [(start, end + 1, stride) for start, end, stride in map_range.ranges]

            for var_name, (start, _, stride) in zip(scope_map.params[::-1], warp_range):
                condition = strided_range_guard(var_name, start, stride)
                if condition:
                    scope_manager.open(condition)

            self.dispatch_and_deallocate(sdfg, cfg, dfg_scope, state_id, node, function_stream, callsite_stream)

    def handle_GPU_Warp_scope_guards(
        self,
        state_dfg: SDFGState,
        node: nodes.MapEntry,
        map_range: subsets.Range,
        warp_dim: int,
        num_threads_in_block,
        num_warps,
        kernel_stream: CodeIOStream,
        scope_manager: "ScopeManager",
    ):

        warpSize = common.gpu_warp_size()

        parent_map, _ = helpers.get_parent_map(state_dfg, node)
        if parent_map.schedule != dtypes.ScheduleType.GPU_ThreadBlock:
            raise ValueError("GPU_Warp map must be nested within a GPU_ThreadBlock map.")

        if warp_dim > 3:
            raise NotImplementedError("GPU_Warp maps are limited to 3 dimensions.")

        # Guard against invalid thread/block configurations.
        # - For concrete (compile-time) values, raise Python errors early.
        # - For symbolic values, insert runtime CUDA checks (guards) into the generated kernel.
        #   These will emit meaningful error messages and abort execution if violated.
        if isinstance(num_threads_in_block, symbolic.symbol):
            condition = (
                f"{num_threads_in_block} % {warpSize} != 0 || "
                f"{num_threads_in_block} > 1024 || "
                f"{num_warps} * {warpSize} > {num_threads_in_block}"
            )
            kernel_stream.write(f"""\
            if ({condition}) {{
                printf("CUDA error:\\n"
                    "1. Block must be a multiple of {warpSize} threads (DaCe requirement for GPU_Warp scheduling).\\n"
                    "2. Block size must not exceed 1024 threads (CUDA hardware limit).\\n"
                    "3. Number of warps x {warpSize} must fit in the block (otherwise logic is unclear).\\n");
                asm("trap;");
            }}
            """)

        else:
            if isinstance(num_warps, symbolic.symbol):
                condition = f"{num_warps} * {warpSize} > {num_threads_in_block}"
                scope_manager.open(condition=condition)

            elif num_warps * warpSize > num_threads_in_block:
                raise ValueError(
                    f"Invalid configuration: {num_warps} warps x {warpSize} threads exceed "
                    f"{num_threads_in_block} threads in the block."
                )

            if num_threads_in_block % warpSize != 0:
                raise ValueError(
                    f"Block must be a multiple of {warpSize} threads for GPU_Warp scheduling "
                    f"(got {num_threads_in_block})."
                )

            if num_threads_in_block > 1024:
                raise ValueError("CUDA does not support more than 1024 threads per block (hardware limit).")

        for min_element in map_range.min_element():
            if isinstance(min_element, symbolic.symbol):
                kernel_stream.write(
                    f"if ({min_element} < 0) {{\n"
                    f'    printf("Runtime error: Warp ID symbol {min_element} must be non-negative.\\n");\n'
                    f'    asm("trap;");\n'
                    f"}}\n"
                )
            elif min_element < 0:
                raise ValueError(f"Warp ID value {min_element} must be non-negative.")


class ScopeManager:
    """RAII context manager that balances ``{`` / ``}`` for a generated scope.

    Optional ``debug`` mode annotates each bracket with ``comment`` for readability.
    """

    def __init__(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg_scope: StateSubgraphView,
        state_id: int,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
        comment: str = None,
        brackets_on_enter: bool = True,
        debug: bool = False,
    ):
        """Initialize the scope manager.

        :param comment: block label surfaced in ``debug`` mode.
        :param brackets_on_enter: open a bracket on ``__enter__`` (default).
        """
        self.sdfg = sdfg
        self.cfg = cfg
        self.dfg_scope = dfg_scope
        self.state_id = state_id
        self.function_stream = function_stream
        self.callsite_stream = callsite_stream
        self.comment = comment
        self.brackets_on_enter = brackets_on_enter
        self.debug = debug
        self._opened = 0

        self.entry_node = self.dfg_scope.source_nodes()[0]
        self.exit_node = self.dfg_scope.sink_nodes()[0]

    def __enter__(self):
        """Open a bracket when ``brackets_on_enter`` is set (the default)."""
        if self.brackets_on_enter:
            self.open()
        return self

    @property
    def opened(self) -> int:
        """Brackets currently open."""
        return self._opened

    def close_to(self, depth: int):
        """Close brackets until ``depth`` remain open."""
        while self._opened > depth:
            self._opened -= 1
            line = "}"
            if self.debug:
                line += f" // {self.comment} (close to {depth})"
            self.callsite_stream.write(line, self.cfg, self.state_id, self.exit_node)

    def __exit__(self, exc_type, exc_value, traceback):
        """Write the closing bracket for every bracket opened by this manager."""
        for i in range(self._opened):
            line = "}"
            if self.debug:
                line += f" // {self.comment} (close {i + 1})"
            self.callsite_stream.write(line, self.cfg, self.state_id, self.exit_node)

    def open(self, condition: str = None, prefix: str = ""):
        """Open a bracket, emitting ``if (condition) {`` when ``condition`` is given else ``{prefix}{``."""
        line = f"if ({condition}) {{" if condition else f"{prefix}{{"
        if self.debug:
            line += f" // {self.comment} (open {self._opened + 1})"
        self.callsite_stream.write(line, self.cfg, self.state_id, self.entry_node)
        self._opened += 1


def flat_thread_index_expr(block_dims) -> str:
    """The thread's flat index within its block, skipping unit block dimensions."""
    terms = []
    for i, dim_size in enumerate(block_dims):
        if dim_size == 1:
            continue
        stride = [f"{block_dims[j]}" for j in range(i) if block_dims[j] > 1]
        terms.append(" * ".join(stride + [f"threadIdx.{_named_idx(i)}"]))
    joined = " + ".join(terms)
    return f"({joined})" if len(terms) > 1 else joined


def warp_index_expr(warp_id: str, warp_dim_bounds, i: int) -> str:
    """Index of warp dimension ``i`` within the flat warp id."""
    if i == 0:
        return f"({warp_id} % ({warp_dim_bounds[0]}))"
    return f"(({warp_id} / {product(warp_dim_bounds[:i])}) % ({warp_dim_bounds[i]}))"


def strided_range_guard(var_name: str, start, stride) -> str:
    """Condition selecting the iterations of ``start::stride`` among ``start, start + 1, ...``; empty if all."""
    terms = []
    if start != 0:
        terms.append(f"{var_name} >= {start}")
    if stride != 1:
        expr = var_name if start == 0 else f"({var_name} - {start})"
        terms.append(f"{expr} % {stride} == 0")
    return " && ".join(terms)
