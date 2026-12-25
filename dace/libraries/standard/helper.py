# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared helpers for the standard library node expansions."""

import functools
import operator
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import dace
from dace import dtypes, library
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.scope import is_devicelevel_gpu, is_in_scope
from dace.sdfg.state import LoopRegion, SDFGState, SymbolResolver
from dace.symbolic import equal_valued
from dace.transformation.helpers import get_parent_map_and_loop_scopes
from dace.transformation.transformation import ExpandTransformation
from dace.utils import find_new_name

# Both legacy and experimental codegens consume this exact name for stream wiring.
CURRENT_STREAM_NAME = "__dace_current_stream"

# Schedules the experimental CUDA code generator emits.
EXPERIMENTAL_GPU_SCHEDULES = [
    dtypes.ScheduleType.GPU_Device,
    dtypes.ScheduleType.GPU_ThreadBlock,
    dtypes.ScheduleType.GPU_Warp,
]

# Every GPU schedule either CUDA code generator emits.
ALL_GPU_SCHEDULES = list(dict.fromkeys(dtypes.GPU_SCHEDULES + EXPERIMENTAL_GPU_SCHEDULES))


# Register is intentionally in neither set: resolves by scope (GPU register vs. host stack slot).
GPU_RESIDENT_STORAGES = frozenset(
    {
        dtypes.StorageType.GPU_Global,
        dtypes.StorageType.GPU_Shared,
    }
)
CPU_RESIDENT_STORAGES = frozenset(
    {
        dtypes.StorageType.CPU_Heap,
        dtypes.StorageType.CPU_Pinned,
        dtypes.StorageType.CPU_ThreadLocal,
    }
)


def free_connectors(names: Sequence[str], sdfgs: Iterable["dace.SDFG"]) -> list[str]:
    """Fresh tasklet connector names that do not collide with any array, symbol, or constant in ``sdfgs``."""
    taken: set[str] = set()
    for sdfg in sdfgs:
        taken.update(sdfg.arrays)
        taken.update(sdfg.symbols)
        taken.update(sdfg.constants_prop)
    chosen: list[str] = []
    for base in names:
        name = find_new_name(base, taken)
        taken.add(name)
        chosen.append(name)
    return chosen


def exact_element_count(subset: "dace.subsets.Range") -> "dace.symbolic.SymbolicType":
    """The number of elements ``subset`` names, from its exact bounds: ``num_elements_exact()`` multiplies the
    over-approximated bounding box, which is too many for a partial tile (``tile_i:Min(N, tile_i + 5)``)."""
    return functools.reduce(operator.mul, subset.size_exact(), 1)


def host_storages(node: nodes.Node, state: "dace.SDFGState") -> frozenset[dtypes.StorageType]:
    """The storages host code at ``node`` reads and writes directly: the CPU-resident ones, plus ``Default`` and
    ``Register`` outside device code. Both resolve by the enclosing scope, so inside a GPU kernel they are device
    memory and outside it host memory (a register array is then a stack array, e.g. a loop's VLA scratch)."""
    if is_devicelevel_gpu(state.sdfg, state, node):
        return CPU_RESIDENT_STORAGES
    return CPU_RESIDENT_STORAGES | {dtypes.StorageType.Default, dtypes.StorageType.Register}


def single_core_expansion(pure: type) -> type:
    """The single-core lowering of a library node: ``pure``'s expansion with every map it emits ``Sequential``. Selected,
    by name, for a node a parallel region encloses or one with too little work for a region of its own."""

    class ExpandSingleCore(ExpandTransformation):
        environments = pure.environments

        @staticmethod
        def expansion(node, parent_state, parent_sdfg, *args, **kwargs):
            result = pure.expansion(node, parent_state, parent_sdfg, *args, **kwargs)
            if isinstance(result, dace.SDFG):
                for entry, _ in result.all_nodes_recursive():
                    if isinstance(entry, nodes.MapEntry):
                        entry.map.schedule = dtypes.ScheduleType.Sequential
            return result

    ExpandSingleCore.__name__ = ExpandSingleCore.__qualname__ = f"{pure.__name__}SingleCore"
    return library.expansion(ExpandSingleCore)


def host_accessible_info_storage(storage: dtypes.StorageType) -> dtypes.StorageType:
    """
    Return the storage a cuSOLVER/LAPACK status scalar (``devInfo``) should use so that it stays
    host-checkable. When the matrix operand lives in GPU-resident memory, the status is placed in
    pinned host memory (DMA-reachable from the device, so cuSOLVER can write it via the unified
    address space while the host can still read the result). CPU-resident inputs keep their storage.

    Lives here rather than in ``dace.dtypes`` because it keys off ``GPU_RESIDENT_STORAGES``
    (``{GPU_Global, GPU_Shared}``), which is defined above -- note ``dtypes.GPU_STORAGES`` is a
    *different*, narrower set (``{GPU_Shared}``) and is not a substitute.
    """
    if storage in GPU_RESIDENT_STORAGES:
        return dtypes.StorageType.CPU_Pinned
    return storage


def call_scratch_lifetime(
    node: nodes.LibraryNode, parent_state: "dace.SDFGState", parent_sdfg: "dace.SDFG", *sizes
) -> dtypes.AllocationLifetime:
    """The lifetime of the scratch an expansion of ``node`` allocates, sized by ``sizes``: ``Persistent``, allocated
    once at init, when every map enclosing the call is ``Sequential`` and every size holds one value for the whole run
    (a loop of calls otherwise allocates and frees per trip, and on a GPU that pair costs more than a small
    factorization); ``State`` when calls may run at once, each with its own; ``Scope`` otherwise."""
    # Avoid import loops
    from dace.transformation.passes.persistent_transients import persistent_size_symbols, size_symbols_at_root

    if any(
        entry.schedule != dtypes.ScheduleType.Sequential for entry, entry_state in get_parent_maps(parent_state, node)
    ):
        return dtypes.AllocationLifetime.State
    names = {str(free) for size in sizes for free in dace.symbolic.pystr_to_symbolic(size).free_symbols}
    root = parent_sdfg
    while root.parent_sdfg is not None:
        root = root.parent_sdfg
    resolved = size_symbols_at_root(parent_sdfg, names)
    if resolved is None or not resolved <= persistent_size_symbols(root):
        return dtypes.AllocationLifetime.Automatic
    return dtypes.AllocationLifetime.Persistent


#: The host LAPACK implementations: they return the ``info`` status by value (``_res = LAPACKE_...``).
HOST_LAPACK = ("OpenBLAS", "MKL")


def add_info_status(
    sdfg: "dace.SDFG", storage: dtypes.StorageType, lifetime: dtypes.AllocationLifetime, implementation: str
) -> tuple[str, "dace.data.Data"]:
    """Add the solver status ``_info`` to ``sdfg``: a scalar for a host LAPACK, which returns it by value; a one-element
    array for a GPU solver, which writes it through a pointer."""
    stored = scratch_storage(storage, lifetime)
    if implementation not in HOST_LAPACK:
        return sdfg.add_array("_info", [1], dace.int32, transient=True, storage=stored, lifetime=lifetime)
    return sdfg.add_scalar("_info", dace.int32, transient=True, storage=stored, lifetime=lifetime)


def scratch_storage(storage: dtypes.StorageType, lifetime: dtypes.AllocationLifetime) -> dtypes.StorageType:
    """``storage`` for scratch of ``lifetime``: a ``Persistent`` one left to storage inference (``Default``, or a
    ``Register`` operand's) is placed on the heap, the only host storage a persistent allocation may take; a ``State``
    one on the calling thread's stack, whatever its size, not a heap allocation per map iteration."""
    if lifetime == dtypes.AllocationLifetime.Persistent and storage in (
        dtypes.StorageType.Default,
        dtypes.StorageType.Register,
    ):
        return dtypes.StorageType.CPU_Heap
    if lifetime == dtypes.AllocationLifetime.State and storage in (
        dtypes.StorageType.Default,
        dtypes.StorageType.Register,
        dtypes.StorageType.CPU_Heap,
    ):
        return dtypes.StorageType.Register(force=True)
    return storage


def collapse_shape_and_strides(
    subset: dace.subsets.Range, strides: list[dace.symbolic.SymExpr]
) -> tuple[list[dace.symbolic.SymExpr], list[dace.symbolic.SymExpr]]:
    """Drop length-1 dims from a (subset, strides) pair; surviving strides scale by the subset step.

    A tiled dimension (``b:e:step:tile``) addresses ``tile`` contiguous elements per step, which no
    single (length, stride) pair expresses -- it expands into two dims: the step count at
    ``stride * step``, then the tile at ``stride``.

    :param subset: The access range, one ``(begin, end, step)`` per dimension.
    :param strides: The parent array strides, aligned with ``subset``.
    :returns: ``(collapsed_shape, collapsed_strides)`` with singletons removed.
    """
    collapsed_shape = []
    collapsed_strides = []
    # ``Range.size_exact()`` already folds the tile in (``tile * ceiling((e + 1 - b) / step)``); dividing
    # it back out is exact and avoids re-deriving a per-dim count formula that could drift from it.
    # Not ``Range.size()``: it uses the over-approximation of bounds such as the end of a partial tile, and the
    # copy would then overrun the subset.
    for (_, _, s), stride, tile, dim_size in zip(subset, strides, subset.tile_sizes, subset.size_exact()):
        length = dim_size / tile
        if length != 1:
            collapsed_shape.append(length)
            collapsed_strides.append(stride * s)
        if tile != 1:
            collapsed_shape.append(tile)
            collapsed_strides.append(stride)
    return collapsed_shape, collapsed_strides


def collapse_to_elements(
    subset: dace.subsets.Range, strides: list[dace.symbolic.SymExpr]
) -> tuple[list[dace.symbolic.SymExpr], list[dace.symbolic.SymExpr]]:
    """:func:`collapse_shape_and_strides` for an expansion that writes element by element. A single-element
    subset collapses to zero dimensions; this helper returns one length-1 dimension for it, so the expansion
    has an index to write through."""
    shape, strides = collapse_shape_and_strides(subset, strides)
    return (shape, strides) if shape else ([1], [1])


def free_parameters(
    names: Iterable[str],
    used: Iterable[dace.data.Data | dace.subsets.Subset | nodes.LibraryNode | dace.symbolic.SymbolicType],
) -> list[str]:
    """``names`` as the map parameters of an expansion, each changed if a descriptor, a subset, an expression or a
    property of the node in ``used`` names it. Those are read outside of the expansion's map, and a map around the node may define a
    parameter of the same name: ``dst[__i0:__i0 + 8]`` in a map over ``__i0``."""
    taken = {str(symbol) for scope in used for symbol in scope.free_symbols}
    return [find_new_name(name, taken) for name in names]


def adopt_descriptors(program: dace.SDFG, descriptors: dict[str, dace.data.Data]) -> None:
    """Give the arguments of ``program``, the parsed ``dace.program`` of an expansion, the ``descriptors`` of the
    operands. The maps, loops and symbols of the program are renamed first where a descriptor names one: the frontend
    keeps them apart from the extents it reads, but it has not seen these strides."""
    from dace.sdfg.sdfg import interstate_bound_names
    from dace.transformation.passes.unique_names import rename_scope_params  # Avoid import loop

    outside = {str(symbol) for desc in descriptors.values() for symbol in desc.free_symbols}
    for graph in program.all_sdfgs_recursive():
        loops = {r.loop_variable for r in graph.all_control_flow_regions() if isinstance(r, LoopRegion)}
        taken = outside | graph.symbols.keys() | graph.arrays.keys() | loops
        # A name the nested SDFG is handed is the parent's, renamed there
        handed = graph.parent_nsdfg_node.symbol_mapping.keys() if graph.parent_nsdfg_node is not None else set()
        own = sorted((outside & (loops | interstate_bound_names(graph))) - handed)
        graph.replace_dict({name: find_new_name(name, taken) for name in own})
        for state in graph.states():
            rename_scope_params(state, set(outside))
    moved = {name for name, desc in descriptors.items() if program.arrays[name].strides != desc.strides}
    for name, desc in descriptors.items():
        program.remove_data(name, validate=False)
        program.add_datadesc(name, desc)
    push_strides(program, moved)


def push_strides(program: dace.SDFG, moved: set[str]) -> None:
    """Restride what reads the arrays ``moved`` of ``program`` through a descriptor of its own: the views of them, and
    the connectors of nested SDFGs they or these views are passed to."""
    for state in program.states():
        reached = set(moved)
        views = [node for node in state.data_nodes() if isinstance(node.desc(program), dace.data.View)]
        pending = True
        while pending:
            pending = False
            for node in views:
                edge = sdutil.get_view_edge(state, node)
                if node.data in reached or edge is None:
                    continue
                viewed = (edge.src if edge.dst is node else edge.dst).data
                if viewed in reached:
                    subset = edge.data.subset if edge.data.data == viewed else edge.data.other_subset
                    view = node.desc(program)
                    view.set_shape(view.shape, strides=box_strides(program.arrays[viewed], subset, view.shape))
                    reached.add(node.data)
                    pending = True
        for node in state.nodes():
            if not isinstance(node, dace.nodes.NestedSDFG):
                continue
            passed = {}
            for edge in state.all_edges(node):
                connector = edge.dst_conn if edge.dst is node else edge.src_conn
                if edge.data.data in reached and isinstance(node.sdfg.arrays[connector], dace.data.Array):
                    passed[connector] = edge.data
            for connector, memlet in passed.items():
                inner = node.sdfg.arrays[connector]
                strides = box_strides(program.arrays[memlet.data], memlet.subset, inner.shape)
                inner.set_shape(inner.shape, strides=[hand_in(program, node, stride) for stride in strides])
            push_strides(node.sdfg, set(passed))


def box_strides(desc: dace.data.Array, subset: dace.subsets.Subset | None, shape: Sequence[Any]) -> list[Any]:
    """The strides of the box ``subset`` of ``desc`` (all of it for ``None``) seen as an array of ``shape``.

    :raises NotImplementedError: If ``shape`` is no selection of the box's dimensions.
    """
    whole = dace.subsets.Range.from_array(desc) if subset is None else subset
    strides = [stride * step for stride, (_, _, step) in zip(desc.strides, whole.ranges)]
    if len(strides) != len(shape):
        strides = [stride for stride, extent in zip(strides, whole.size()) if not equal_valued(1, extent)]
    if len(strides) != len(shape):
        raise NotImplementedError(f"an operand of strides {desc.strides} is reshaped to {tuple(shape)}")
    return strides


def hand_in(program: dace.SDFG, node: dace.nodes.NestedSDFG, value: Any) -> Any:
    """``value`` of ``program`` in the symbols of the nested ``node``, which is passed those it does not have yet."""
    names = {}
    for name in sorted(str(symbol) for symbol in dace.symbolic.pystr_to_symbolic(value).free_symbols):
        if str(node.symbol_mapping.get(name)) == name:
            continue
        inner = name
        if name in node.sdfg.symbols or name in node.symbol_mapping or name in node.sdfg.arrays:
            inner = node.sdfg.find_new_symbol(name)
        node.sdfg.add_symbol(inner, program.symbols.get(name, dace.symbolic.DEFAULT_SYMBOL_TYPE))
        node.symbol_mapping[inner] = dace.symbolic.pystr_to_symbolic(name)
        names[name] = inner
    return dace.symbolic.pystr_to_symbolic(value).subs(names) if names else value


def element_map(
    subset: dace.subsets.Range,
    lengths: list[dace.symbolic.SymExpr],
    used: Iterable[dace.data.Data | dace.subsets.Subset],
) -> tuple[dict[str, tuple], dace.subsets.Range]:
    """The ranges and the index of an element-wise expansion's map over ``subset`` collapsed by
    :func:`collapse_to_elements` to ``lengths``, one parameter per collapsed dimension. A unit-step dimension ranges
    over the subset's own bounds and indexes the 0-based connector at ``param - begin``: inlined, the map then runs
    where the maps around it over the same elements run, and fuses with them. A strided or tiled
    dimension counts from zero.

    :param used: The descriptors and subsets of both sides, whose symbols no parameter may capture.
    :returns: ``(ranges, index)``: ``param -> (begin, end, 1)`` and the connector's element index.
    """
    origins = []
    for (begin, _, step), tile, size in zip(subset, subset.tile_sizes, subset.size_exact()):
        if size / tile != 1:
            origins.append(begin if step == 1 and tile == 1 else 0)
        if tile != 1:
            origins.append(0)
    origins = origins or [0]
    params = free_parameters([f"__i{d}" for d in range(len(origins))], used)
    ranges = {p: (b, b + n - 1, 1) for p, b, n in zip(params, origins, lengths, strict=True)}
    index = dace.subsets.Range([(dace.symbolic.symbol(p) - b,) * 2 + (1,) for p, b in zip(params, origins)])
    return ranges, index


def is_parallel_cpu_transfer_size(num_elements: dace.symbolic.SymbolicType, facts: dace.symbolic.Facts) -> bool:
    """False only when ``num_elements`` is a compile-time constant below
    ``compiler.cpu.parallel_transfer_min_elements``; a symbolic (unknown-at-compile-time) size
    is assumed large and takes the parallel path too.

    :param num_elements: total contiguous element count (constant or symbolic).
    :param facts: What is known about the symbols of ``num_elements``.
    :returns: ``True`` to route to the mapped expansion, ``False`` to keep the single libc call.
    """
    threshold = int(dace.Config.get("compiler", "cpu", "parallel_transfer_min_elements"))
    try:
        return int(dace.symbolic.simplify(num_elements, facts)) >= threshold
    except (TypeError, ValueError):
        return True


def is_in_parallel_scope(node: nodes.LibraryNode, parent_state: dace.SDFGState) -> bool:
    """True when a multi-threaded map encloses this transfer, so the mapped form would open one
    OpenMP region per entry instead of one for the whole transfer.

    ``Default`` counts: an unresolved enclosing map becomes ``CPU_Multicore`` at the top level.

    :param node: the transfer library node.
    :param parent_state: state containing ``node``.
    :returns: ``True`` if a parallel map scope encloses the node, at any nesting depth.
    """
    return is_in_scope(
        parent_state.sdfg, parent_state, node, [dtypes.ScheduleType.CPU_Multicore, dtypes.ScheduleType.Default]
    )


def transfer_runs_on_one_core(node: nodes.LibraryNode, parent_state: dace.SDFGState) -> bool:
    """True when a host transfer runs on one core: its schedule says so, or an enclosing parallel map or a long loop
    that varies its size re-enters it (:func:`is_reentered_cpu_transfer`), so a parallel element map would open one
    OpenMP region per entry. Such a transfer is one libc call when contiguous, else a sequential element map.

    :param node: the transfer library node.
    :param parent_state: state containing ``node``.
    """
    return node.schedule == dtypes.ScheduleType.Sequential or is_reentered_cpu_transfer(node, parent_state)


def auto_dispatch(
    node: nodes.LibraryNode,
    parent_state: dace.SDFGState,
    select_fn: Callable[[nodes.LibraryNode, dace.SDFGState], str],
    library_cls: type,
):
    """Dispatch a library node's ``'Auto'`` implementation to the one ``select_fn`` picks, setting
    ``node.implementation`` so introspection reflects what was chosen.

    :param node: the library node being expanded.
    :param parent_state: state containing ``node`` (owning SDFG is ``parent_state.sdfg``).
    :param select_fn: callable returning a concrete implementation name (not ``'Auto'``).
    :param library_cls: the library node class with the ``implementations`` dict.
    :returns: whatever the resolved expansion returns.
    """
    impl_name = select_fn(node, parent_state)
    assert impl_name != "Auto", f"{select_fn.__name__} must not return 'Auto'."
    node.implementation = impl_name
    return library_cls.implementations[impl_name].delegate(node, parent_state, parent_state.sdfg)


def implementation_by_schedule(node: nodes.LibraryNode) -> str:
    """The lowering of ``node`` outside a GPU kernel: ``CUDA`` on a GPU schedule, ``pure`` when ``Sequential`` or
    not yet inferred (``Default``: a caller expanding a graph it still transforms), ``CPU`` otherwise. A node
    without the picked lowering takes ``pure``, else ``CPU``.

    :param node: the library node being expanded.
    :returns: a key of the node's ``implementations``.
    """
    if node.schedule in ALL_GPU_SCHEDULES:
        name = "CUDA"
    elif node.schedule in (dtypes.ScheduleType.Sequential, dtypes.ScheduleType.Default):
        name = "pure"
    else:
        name = "CPU"
    implementations = type(node).implementations
    if name in implementations:
        return name
    return "pure" if "pure" in implementations else "CPU"


#: An enclosing loop of provably fewer than this many trips pays the fork/join of a library node
#: inside it few enough times to ignore, so it does not count as re-entry.
REENTRY_SHORT_LOOP_TRIPS = 8


def is_short_loop(loop, cache: dict[int, bool] | None = None) -> bool:
    """Whether ``loop`` provably runs fewer than :data:`REENTRY_SHORT_LOOP_TRIPS` ascending trips.

    :param loop: the :class:`~dace.sdfg.state.LoopRegion` to measure.
    :param cache: an optional ``id(loop) -> verdict`` map a caller reuses across many nodes sharing
                 the same enclosing loops (a CPU-specialization pass visits one transfer at a time,
                 but the loop nest above it repeats). Valid only for as long as the pass that owns
                 it runs without mutating any ``LoopRegion``'s bounds --
                 :class:`~dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes.DecideCpuParallelAxes`
                 does not; it only sets ``schedule`` on library and map nodes.
    :returns: ``True`` only when the trip count is provably short; an unanalyzable, descending or
              symbolic-length loop answers ``False``.
    """
    if cache is not None:
        cached = cache.get(id(loop))
        if cached is not None:
            return cached
    from dace.transformation.passes.analysis import loop_analysis

    start = loop_analysis.get_init_assignment(loop)
    end = loop_analysis.get_loop_end(loop)
    stride = loop_analysis.get_loop_stride(loop)
    symbolic = dace.symbolic
    if start is None or end is None or stride is None:
        verdict = False
    else:
        facts = SymbolResolver().facts_at(loop)
        stride = symbolic.simplify(stride, facts)
        if (
            symbolic.ask(symbolic.predicate_relation(symbolic.Predicate.POSITIVE, stride), facts)
            is not symbolic.Truth.TRUE
        ):
            verdict = False
        else:
            trips = symbolic.simplify(symbolic.py_floor(end - start, stride) + 1 - REENTRY_SHORT_LOOP_TRIPS, facts)
            verdict = (
                symbolic.ask(symbolic.predicate_relation(symbolic.Predicate.NEGATIVE, trips), facts)
                is symbolic.Truth.TRUE
            )
    if cache is not None:
        cache[id(loop)] = verdict
    return verdict


def is_reentered_cpu_transfer(
    node: nodes.LibraryNode,
    state: dace.SDFGState,
    loop_cache: dict[int, bool] | None = None,
    varying_cache: dict[int, set[str]] | None = None,
) -> bool:
    """Whether an enclosing parallel map or long loop re-enters ``node``, so its own OpenMP region
    would be re-opened on every entry.

    Same scope walk (:func:`~dace.transformation.helpers.get_parent_map_and_loop_scopes`) as
    :func:`~dace.transformation.passes.canonicalize.libnode_parallelism.libnode_is_sequential`, but TRIP-COUNT aware: a
    parallel enclosing map is always a hazard (nested parallelism), while an enclosing loop counts
    only when it is not provably short -- pinning every loop-nested transfer sequential throws
    away real parallelism around a handful of trips.

    :param node: the library node to classify.
    :param state: the state containing ``node``.
    :param loop_cache: forwarded to :func:`is_short_loop`; see its docstring for the invalidation
                       contract.
    :param varying_cache: forwarded to :func:`symbols_varying_in`.
    :returns: ``True`` if an enclosing parallel map or a not-provably-short loop re-enters ``node``.
    """
    size_symbols = transfer_size_symbols(node, state)
    for scope in get_parent_map_and_loop_scopes(state.sdfg, node, state):
        if isinstance(scope, nodes.MapEntry):
            if scope.map.schedule != dtypes.ScheduleType.Sequential:
                return True
        elif isinstance(scope, LoopRegion) and not is_short_loop(scope, cache=loop_cache):
            # A loop of an enclosing SDFG sees the size through a symbol mapping: counted as before.
            if (
                size_symbols is None
                or scope.sdfg is not state.sdfg
                or size_symbols & symbols_varying_in(scope, varying_cache)
            ):
                return True
    return False


def transfer_size_symbols(node: nodes.LibraryNode, state: dace.SDFGState) -> set[str] | None:
    """The free symbols of a copy's or memset's element count; ``None`` for any other library node.

    A loop that re-enters a transfer of a size it does not change is the map case of
    :mod:`~dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes`:
    ``E`` entries cost ``E * (fork + work / P)`` against ``E * work``, so the entry count cancels and
    only the size decides (bicgstab's per-iteration ``N``-element memsets). A size the loop varies
    is not one size: npbench ``stockham_fft``'s ``R**i``-element copy is tiny on most of its 349,525
    entries, a measured 44x when each forked.
    """
    from dace.libraries.standard.nodes.copy import CopyLibraryNode
    from dace.libraries.standard.nodes.fill import FillLibraryNode

    if not isinstance(node, (CopyLibraryNode, FillLibraryNode)):
        return None
    out_edges = [e for e in state.out_edges(node) if e.data.subset is not None]
    if len(out_edges) != 1:
        return None
    return {str(s) for s in dace.symbolic.free_symbols_and_functions(out_edges[0].data.subset.num_elements())}


def symbols_varying_in(loop, cache: dict[int, set[str]] | None = None) -> set[str]:
    """The symbols that take more than one value across ``loop``'s trips: its iteration variable, the
    variables of the loops inside it, and every symbol an interstate edge inside it assigns.

    :param cache: an optional ``id(loop) -> symbols`` map, under the contract of :func:`is_short_loop`'s: the walk
                  covers the whole loop body, and every transfer in that body asks.
    """
    if cache is not None and id(loop) in cache:
        return cache[id(loop)]
    varying = {loop.loop_variable} if loop.loop_variable else set()
    for region in loop.all_control_flow_regions():
        if isinstance(region, LoopRegion) and region.loop_variable:
            varying.add(region.loop_variable)
    for edge in loop.all_interstate_edges(recursive=True):
        varying |= set(edge.data.assignments)
    if cache is not None:
        cache[id(loop)] = varying
    return varying


def cpu_transfer_parallelizes(
    node: nodes.LibraryNode,
    state: dace.SDFGState,
    num_elements: dace.symbolic.SymbolicType,
    loop_cache: dict[int, bool] | None = None,
) -> bool:
    """Whether a CPU transfer of ``num_elements`` at ``node`` keeps its own OpenMP region.

    Both reasons to take it away: provably too small to amortize a fork/join, or re-entered by an
    enclosing parallel map / long loop that pays that fork/join again on every entry. Cheap size
    check first, so the scope walk is skipped for a transfer that is small either way.

    :param node: the library node to classify.
    :param state: the state containing ``node``.
    :param num_elements: total element count of the transfer (constant or symbolic).
    :param loop_cache: forwarded to :func:`is_reentered_cpu_transfer`.
    :returns: ``True`` to keep the parallel element map, ``False`` to sequentialize it.
    """
    facts = SymbolResolver().facts_at(state, node)
    return is_parallel_cpu_transfer_size(num_elements, facts) and not is_reentered_cpu_transfer(
        node, state, loop_cache=loop_cache
    )


def broadcast_indices(shape: Sequence, result: Sequence, axis: int | None = None) -> list[str]:
    """The subscripts, one per axis of an operand of ``shape``, that read it for the result iterators
    ``__i0, __i1, ...`` by the NumPy broadcasting rule: an axis of extent 1 is read at ``0``.

    :param axis: The result axis the operand lacks (Fortran ``SPREAD``), or ``None`` to right-align the
                 operand's axes against the result's (NumPy). An operand of one element is a Fortran scalar
                 whatever its rank, and broadcasts to every shape.
    :raises ValueError: if the operand cannot broadcast to ``result``. Extents that are not provably unequal
                        are taken to match.
    """
    from dace.frontend.python.replacements.utils import broadcast_together  # Avoid import loop

    shape = list(shape)
    if all(extent == 1 for extent in shape):
        return ["0"] * len(shape)
    if axis is not None:
        shape.insert(axis, 1)
        if len(shape) != len(result):
            raise ValueError(f"a spread adds one axis, so rank {len(shape) - 1} cannot become rank {len(result)}")
    try:
        indices = broadcast_together(result, shape, unidirectional=True)[4]
    except IndexError as ex:
        raise ValueError(f"cannot broadcast shape {tuple(shape)} to {tuple(result)}") from ex
    indices = indices.split(", ") if indices else []
    return indices if axis is None else indices[:axis] + indices[axis + 1 :]


def broadcast_map_expansion(
    label: str,
    parent_sdfg: dace.SDFG,
    inputs: dict[str, tuple[dace.Memlet, int | None]],
    output: tuple[str, dace.Memlet],
    code: str,
) -> dace.SDFG:
    """Expand an element-wise library node into one map over its output.

    Every operand keeps its own layout and is read by :func:`broadcast_indices`. The tasklet connector of a
    node connector ``c`` is ``c_v``.

    :param inputs: Node input connector -> (its memlet, the ``axis`` of :func:`broadcast_indices`).
    :param output: The node output connector and its memlet.
    :param code: The tasklet code.
    :returns: The nested SDFG.
    """
    out_conn, out_memlet = output
    result = out_memlet.subset.size()
    sdfg = dace.SDFG(f"{label}_sdfg")
    memlets = [out_memlet, *(operand[0] for operand in inputs.values())]
    names = [f"__i{d}" for d in range(len(result))]
    params = free_parameters(names, [s for m in memlets for s in (parent_sdfg.arrays[m.data], m.subset)])
    renamed = dict(zip(names, params))

    def operand(conn: str, memlet: dace.Memlet, indices: list[str]) -> dace.Memlet:
        desc = parent_sdfg.arrays[memlet.data]
        strides = [stride * step for stride, (_, _, step) in zip(desc.strides, memlet.subset)]
        sdfg.add_array(conn, memlet.subset.size(), desc.dtype, desc.storage, strides=strides)
        return dace.Memlet(f"{conn}[{', '.join(renamed.get(index, index) for index in indices)}]")

    tasklet_inputs = {
        f"{conn}_v": operand(conn, memlet, broadcast_indices(memlet.subset.size(), result, axis))
        for conn, (memlet, axis) in inputs.items()
    }
    sdfg.add_state().add_mapped_tasklet(
        f"{label}_tasklet",
        {p: f"0:{n}" for p, n in zip(params, result)},
        tasklet_inputs,
        code,
        {f"{out_conn}_v": operand(out_conn, out_memlet, params)},
        external_edges=True,
    )
    return sdfg


def fortran_axis(node: nodes.LibraryNode, dim: int | None, rank: int) -> int | None:
    """The 0-based axis of Fortran's 1-based ``dim``; ``None`` (or ``-1``) selects the whole array."""
    if dim is None or dim == -1:
        return None
    if not 1 <= dim <= rank:
        raise ValueError(f"{node.label}: dim={dim} is out of range for a rank-{rank} input")
    return dim - 1


def reduced_coordinates(
    shape: Sequence, axis: int | None, params: Sequence[str]
) -> tuple[dict[str, str | dace.subsets.Subset], str]:
    """Map ranges over the result of reducing ``shape`` along ``axis`` (every axis for ``None``) and the result's
    subscript, both in the iterators ``params`` of a map over ``shape``; a whole-array result is one element."""
    kept = [d for d in range(len(shape)) if axis is not None and d != axis]
    if not kept:
        return {"__i": "0:1"}, "0"
    return {params[d]: f"0:{shape[d]}" for d in kept}, ", ".join(params[d] for d in kept)


def map_ranges(shape: Sequence, params: Sequence[str]) -> dict[str, str | dace.subsets.Subset]:
    """Each of ``params`` iterating over its dimension of ``shape``."""
    return {param: f"0:{size}" for param, size in zip(params, shape, strict=True)}


def element_parameters(sdfg: dace.SDFG, shape: Sequence) -> list[str]:
    """The parameters ``__i<d>`` of the maps over ``shape`` in the expansion ``sdfg`` (:func:`free_parameters`)."""
    return free_parameters([f"__i{d}" for d in range(len(shape))], sdfg.arrays.values())


def connector_array(
    sdfg: dace.SDFG, name: str, memlet: dace.Memlet, outer: dace.SDFG, *, dtype: dtypes.typeclass | None = None
) -> list:
    """Adds to ``sdfg`` the array ``name`` that a nested SDFG reads or writes through ``memlet`` of ``outer``: its shape
    is the subset's and its strides the container's, scaled by the subset's steps. Returns the shape."""
    desc = outer.arrays[memlet.data]
    shape = memlet.subset.size()
    strides = [stride * step for stride, (_, _, step) in zip(desc.strides, memlet.subset)]
    sdfg.add_array(name, shape, dtype or desc.dtype, desc.storage, strides=strides)
    return shape


def get_parent_maps(state: SDFGState, node: nodes.Node) -> list[tuple[nodes.EntryNode, SDFGState]]:
    """
    Returns every scope enclosing the node, innermost first, continuing through enclosing nested SDFGs.

    :param state: The state of the node.
    :param node: The node to test.
    :return: A list of (entry node, state) tuples, as get_parent_map returns them one at a time.
    """
    scopes = []
    while state is not None:
        entry = state.entry_node(node)
        while entry is not None:
            scopes.append((entry, state))
            entry = state.entry_node(entry)
        node = state.sdfg.parent_nsdfg_node
        state = state.sdfg.parent
    return scopes
