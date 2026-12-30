# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The block-strided reduction every in-kernel reduce-shaped library node lowers to.

``gpucub::BlockReduce`` reduces ONE value per thread. The shape a kernel actually presents is ``M``
elements and ``B`` threads with no relation between them -- ``cross_entropy_loss`` reduces 46,341
classes with a 256-wide block -- and CUB has no single primitive for that. The documented
composition is a block-strided loop into a register accumulator, then one ``BlockReduce`` over the
``B`` partials, which is what :func:`add_block_fold` builds: the loop as a map with a Python tasklet, the
collective as a C++ tasklet that calls CUB.

One builder rather than one per node: ``Reduce`` and ``Dot`` differ only in the expression that
produces an element (``_in[i]`` against ``_x[i] * _y[i]``).
"""

import copy
from collections.abc import Callable

import sympy

from dace import SDFG, data, dtypes, library, nodes, subsets, symbolic
from dace.codegen.common import sym2cpp
from dace.frontend.operations import detect_reduction_type
from dace.libraries.standard.helper import auto_dispatch, connector_array, free_parameters, implementation_by_schedule
from dace.libraries.standard.nodes.sync import in_grid_synchronized_kernel
from dace.memlet import Memlet
from dace.sdfg.propagation import propagate_memlets_state
from dace.sdfg.replace import replace_dict
from dace.sdfg.sdfg import interstate_bound_names
from dace.sdfg.state import SDFGState, SymbolResolver
from dace.sdfg.utils import get_last_view_node
from dace.symbolic import as_basic
from dace.transformation.helpers import get_internal_scopes, get_parent_map_and_loop_scopes, scope_tree_recursive
from dace.transformation.transformation import ExpandTransformation

#: Threads per block for the in-kernel collectives. Four wavefronts on CDNA (64 wide), eight warps
#: on NVIDIA (32 wide). Matches ``scan.BLOCK_COLLECTIVE_THREADS``; a kernel holding both takes the
#: max of its thread-block maps, so keeping them equal avoids specializing the block for one.
BLOCK_COLLECTIVE_THREADS = 256

#: The fold a block collective spells itself, over ``{a}`` and ``{b}``. Min and max keep ``std::min`` /
#: ``std::max``'s operand order, so ties and NaNs resolve as the runtime functor resolves them.
FOLDS = {
    dtypes.ReductionType.Sum: "{a} + {b}",
    dtypes.ReductionType.Product: "{a} * {b}",
    dtypes.ReductionType.Min: "({b} < {a} ? {b} : {a})",
    dtypes.ReductionType.Max: "({a} < {b} ? {b} : {a})",
    dtypes.ReductionType.Logical_And: "{a} && {b}",
    dtypes.ReductionType.Logical_Or: "{a} || {b}",
    dtypes.ReductionType.Bitwise_And: "{a} & {b}",
    dtypes.ReductionType.Bitwise_Or: "{a} | {b}",
    dtypes.ReductionType.Bitwise_Xor: "{a} ^ {b}",
}


#: The NaN-propagating max / min folds (``b if (b != b or b > a) else a``): a NaN anywhere in the run is the result.
NAN_PROPAGATING_FOLDS = {
    dtypes.ReductionType.Min: "(({b} != {b}) || ({b} < {a}) ? {b} : {a})",
    dtypes.ReductionType.Max: "(({b} != {b}) || ({a} < {b}) ? {b} : {a})",
}


def block_redop(redtype: dtypes.ReductionType, ctype: str, folds: dict[dtypes.ReductionType, str] = FOLDS) -> str:
    """A CUB-compatible binary functor EXPRESSION folding ``redtype`` at ``ctype``.

    A lambda rather than ``dace::_wcr_fixed``: it needs no runtime header, so the same text builds against the
    DaCe runtime and in a standalone CPF unit. A reduction without a fold here keeps the runtime functor.
    """
    fold = folds.get(redtype)
    if fold is None:
        return f"dace::_wcr_fixed<dace::ReductionType::{redtype.name}, {ctype}>()"
    return (
        f"[] (const {ctype} &__fold_l, const {ctype} &__fold_r) {{ return {fold.format(a='__fold_l', b='__fold_r')}; }}"
    )


def block_allreduce_code(idstr: str, ctype: str, lanes: int, value_expr: str, redop: str, out_expr: str) -> str:
    """C++ that folds every thread's ``value_expr`` across the block and hands EVERY thread the total.

    ``gpucub::BlockReduce`` leaves the total on thread 0 only, so it is broadcast through shared
    memory: the barrier after the store makes it visible, and the one after the read keeps a second
    collective from reusing the temporary storage unfenced. Every thread must reach this code.

    The broadcast slot is CUB's ``Uninitialized`` storage, as for its own temporary storage: a ``__shared__``
    variable of a type with a constructor (``std::complex``) is refused by nvcc and hipcc alike (qe_vexx_k).

    :param idstr: Unique suffix for the emitted type and shared-storage names.
    :param ctype: The value's C type.
    :param lanes: Threads in the block; must match the enclosing thread-block map.
    :param value_expr: This thread's partial.
    :param redop: A CUB-compatible binary functor EXPRESSION, called unparenthesised.
    :param out_expr: The C++ lvalue every thread receives the total in.
    """
    return f"""{{
    typedef gpucub::BlockReduce<{ctype}, {lanes}> BlockReduceT_{idstr};
    __shared__ typename BlockReduceT_{idstr}::TempStorage tmp_{idstr};
    __shared__ gpucub::Uninitialized<{ctype}> bcast_slot_{idstr};
    {ctype} &bcast_{idstr} = bcast_slot_{idstr}.Alias();
    {ctype} __brtot_{idstr} = BlockReduceT_{idstr}(tmp_{idstr}).Reduce(({value_expr}), {redop});
    if (threadIdx.x == 0) bcast_{idstr} = __brtot_{idstr};
    __syncthreads();
    {out_expr} = bcast_{idstr};
    __syncthreads();
}}"""


def fold_over_warp(state: SDFGState, partial: nodes.AccessNode, wcr: str, lanes: int) -> nodes.AccessNode:
    """Fold the value each lane of a warp holds in the register ``partial`` with ``wcr``, in as many steps as the warp
    has doublings: a lane adds the value of the lane ``distance`` away, which already holds the fold of ``distance``
    lanes. Every lane ends with the total, and every lane of the warp must run this.

    :param lanes: The lanes of the warp, a power of two.
    :return: The access node of the total, in the same register.
    """
    register = partial.data
    distance = 1
    while distance < lanes:
        # The vendor's shuffle instruction, on both parts of a complex value
        shuffle = state.add_tasklet(
            "warp_shuffle",
            {"__mine"},
            {"__other"},
            f"__other = dace::warp_shfl_xor(__mine, {distance});",
            language=dtypes.Language.CPP,
        )
        state.add_edge(partial, None, shuffle, "__mine", Memlet(f"{register}[0]"))
        partial = state.add_access(register)
        state.add_edge(shuffle, "__other", partial, None, Memlet(f"{register}[0]", wcr=wcr))
        distance *= 2
    return partial


def add_block_lane_map(state, label: str, lanes: int = BLOCK_COLLECTIVE_THREADS, used=()):
    """The ``GPU_ThreadBlock`` map that supplies a collective's threads.

    Its parameter is deliberately unused by the emitted code: the collective indexes threads through
    ``threadIdx`` the way CUB itself does. The map is here to tell the code generator two things it
    can learn no other way -- that the enclosing device map runs one iteration per BLOCK rather than
    per thread, and how wide the block is (``get_kernel_dimensions`` reads the block size off the
    thread-block maps a kernel contains).
    """
    # What runs on the lanes may name a ``__lane`` of its surroundings: in an array, or in ``used``
    (lane,) = free_parameters(["__lane"], [*state.sdfg.arrays.values(), *used])
    return state.add_map(label, {lane: f"0:{lanes}"}, schedule=dtypes.ScheduleType.GPU_ThreadBlock)


def add_block_fold(
    state: SDFGState,
    label: str,
    idstr: str,
    lanes: int,
    count: symbolic.SymbolicType,
    reads: Callable[[str], dict[str, Memlet]],
    element: str,
    wcr: str,
    dtype: dtypes.typeclass,
    identity: object,
    output: str | None = None,
    *,
    start: object = None,
    from_output: bool = False,
    redop: str | None = None,
) -> tuple[nodes.MapEntry, nodes.MapExit, nodes.AccessNode]:
    """Add the fold of ``element(i) for i in range(count)`` by one thread block to ``state``: each lane folds every
    ``lanes``-th element into a register, and ``gpucub::BlockReduce`` folds the lanes. Every lane receives the total.

    :param idstr: Unique suffix of the emitted type and shared-storage names. Two collectives in one kernel must not
                  share ``__shared__`` storage.
    :param lanes: Threads in the block.
    :param reads: The element's connectors and their memlets, given the name of the element's index.
    :param element: The element as Python over these connectors.
    :param identity: The neutral value of ``wcr``. A lane past the end holds it, and still reaches the collective,
                     which carries a barrier.
    :param output: The one-element array that receives the total. By default, it stays in a register of the lane map.
    :param start: An initial value of its own, which lane zero alone folds.
    :param from_output: Whether the initial value is the one ``output`` holds.
    :param redop: The functor of the collective, by default :func:`block_redop` of ``wcr``.
    :return: The entry and the exit of the lane map, and the access node of the total.
    """
    # Avoid import loop
    from dace.transformation.passes.gpu_specialization.block_tile_kernels import lane_strided, lane_strided_hint

    sdfg = state.sdfg
    count = symbolic.pystr_to_symbolic(count)
    entry, exit_node = add_block_lane_map(state, f"{label}_block_lanes", lanes, used=[count])
    (lane,) = entry.map.params
    (index,) = free_parameters(["__element"], [*sdfg.arrays.values(), count])
    partial, _ = sdfg.add_scalar(
        "_lane_partial", dtype, dtypes.StorageType.Register, transient=True, find_new_name=True
    )

    # Lane zero starts from the initial value, the others from the neutral one
    first = "__lane_start" if from_output else start
    seed = str(identity) if first is None or first == identity else f"{first} if {lane} == 0 else {identity}"
    init = state.add_tasklet(
        "lane_init", {"__lane_start"} if from_output else {}, {"__lane_out"}, f"__lane_out = {seed}"
    )
    if from_output:
        state.add_memlet_path(
            state.add_read(output), entry, init, dst_conn="__lane_start", memlet=Memlet(f"{output}[0]")
        )
    else:
        state.add_nedge(entry, init, Memlet())
    seeded = state.add_access(partial)
    state.add_edge(init, "__lane_out", seeded, None, Memlet(f"{partial}[0]"))

    share = subsets.Range([(symbolic.pystr_to_symbolic(lane), count - 1, lanes)])
    run, run_exit = state.add_map(f"{label}_lane_share", {index: share}, schedule=dtypes.ScheduleType.Sequential)
    state.add_nedge(seeded, run, Memlet())
    memlets = reads(index)
    # Typed as the partial: a narrower element widens before the fold
    value = state.add_tasklet("element", dict.fromkeys(memlets), {"__lane_out": dtype}, f"__lane_out = {element}")
    for conn, memlet in memlets.items():
        state.add_memlet_path(state.add_read(memlet.data), entry, run, value, dst_conn=conn, memlet=memlet)
    folded = state.add_access(partial)
    state.add_memlet_path(value, run_exit, folded, src_conn="__lane_out", memlet=Memlet(f"{partial}[0]", wcr=wcr))

    run.specialization_hint = lane_strided_hint(state, run, lane_strided(lanes))

    ctype = dtype.ctype
    redop = redop or block_redop(detect_reduction_type(wcr), ctype)
    # An array takes the total between the two barriers of the collective, through a pointer
    target, conntype = ("__block_total", dtype) if output is None else ("__block_total[0]", dtypes.pointer(dtype))
    collective = state.add_tasklet(
        f"{label}_block_reduce",
        {"__lane_value"},
        {"__block_total": conntype},
        block_allreduce_code(idstr, ctype, lanes, "__lane_value", redop, target),
        language=dtypes.Language.CPP,
    )
    state.add_edge(folded, None, collective, "__lane_value", Memlet(f"{partial}[0]"))
    if output is not None:
        total = state.add_write(output)
        state.add_memlet_path(collective, exit_node, total, src_conn="__block_total", memlet=Memlet(f"{output}[0]"))
        return entry, exit_node, total
    name, _ = sdfg.add_scalar("_block_total", dtype, dtypes.StorageType.Register, transient=True, find_new_name=True)
    total = state.add_access(name)
    state.add_edge(collective, "__block_total", total, None, Memlet(f"{name}[0]"))
    return entry, exit_node, total


#: The in-kernel lowering key a library node registers when it can run as a BLOCK collective, most
#: specific first. Having one is the whole heuristic for what belongs inside a GPU kernel: a
#: reduce-shaped node (``Reduce``, ``Scan``, ``Dot``) reduces along one axis whose extent is bounded
#: by the problem's feature width, so a thread block is the right amount of machine to point at it.
#: Every BLAS node has one too (:mod:`dace.libraries.blas.block`), so a map around one product per iteration
#: is a kernel rather than a host loop; the price is a device-scale product left in a map, which one
#: block runs slowly (measured ~5e9 FLOP for one in-kernel BatchedMatMul), so a product wider than its map (doitgen) stays a
#: host call (:func:`~dace.transformation.passes.offloading.taskloop.result_wider_than_its_maps`). A node with none
#: belongs in a device-wide call issued from the host.
#:
#: Deliberately capability-based rather than a list of class names: giving a node a block expansion
#: is what opts it in, in ONE place, and no size is read. Extents here are symbolic
#: (``num_classes``, ``out_channels``, ``dim``) and unreadable at compile time anyway.
GPU_BLOCK_IMPLEMENTATIONS = ("CUDA (block strided)", "CUDA (block)")

#: Why a class's block lowering refuses a node's shape, ``None`` when it takes it.
BlockRefusal = Callable[[nodes.LibraryNode, SDFGState, SDFG], "str | None"]
#: Per library node class, its :data:`BlockRefusal`; each node module registers its own.
BLOCK_REFUSALS: dict[type, BlockRefusal] = {}
#: Block expansion classes with a ``refusal(node, state, sdfg)`` of their own (the LAPACK block lowerings).
REFUSING_BLOCK_EXPANSIONS: list[type] = []
#: The library nodes whose block lowering adds its own ``BLOCK_COLLECTIVE_THREADS``-lane map; each registers itself.
LANE_MAP_NODES: list[type] = []
#: The library nodes that carry the group of threads they run on (the tile nodes): one in a kernel is never one thread's
#: work whatever its operands, and its group, not the heuristics of the kernel around it, says how it is lowered.
GROUP_NODES: list[type] = []
#: The reductions whose block lowering folds the whole array: one along ``dim`` stays per-thread.
WHOLE_ARRAY_NODES: list[type] = []

#: The lowerings a thread runs whole, inside a kernel.
IN_KERNEL_IMPLEMENTATIONS = frozenset({"pure", "sequential"})


def along_small_axes(subset: subsets.Subset, desc: data.Data, facts: symbolic.Facts) -> bool:
    """Whether every axis ``subset`` spans more than one element of is a ``SMALL`` axis of ``desc``, and some axis is:
    an access is in bounds, so a run read from data (ICON's ``start_blk:end_blk``) is no longer than ``nblks``."""
    lengths = subset.size()
    if len(lengths) != len(desc.shape):
        return False
    spans = [extent for length, extent in zip(lengths, desc.shape) if symbolic.pystr_to_symbolic(length) != 1]
    return bool(spans) and all(symbolic.is_small(extent, facts) for extent in spans)


def per_iteration_names(state: SDFGState) -> set[str]:
    """The symbols that nests of ``state``'s SDFG assign inside a map: values the body computes per iteration, each
    bounded by the data of one iteration (a per-task extent), never by the problem."""
    names: set[str] = set()
    sdfg = state.sdfg
    while sdfg.parent_nsdfg_node is not None:
        if sdfg.parent.entry_node(sdfg.parent_nsdfg_node) is not None:
            names |= interstate_bound_names(sdfg)
        sdfg = sdfg.parent_sdfg
    return names


def small_operands(node: nodes.LibraryNode, state: SDFGState) -> bool:
    """Whether ``node`` has an in-kernel lowering and every memlet of it moves a subset, or one of a container, whose
    size names ``SMALL`` symbols only, is a literal, or names only symbols the body assigns per iteration
    (:func:`per_iteration_names`), or a subset along ``SMALL`` axes only, and some size names one."""
    arrays = state.sdfg.arrays
    facts = SymbolResolver().facts_at(state)
    per_iteration = per_iteration_names(state)
    owned = any(not e.data.is_empty() and has_literal_capacity(arrays[e.data.data]) for e in state.all_edges(node))
    named = False
    for edge in state.all_edges(node):
        if edge.data.is_empty():
            continue
        desc = arrays[edge.data.data]
        if has_literal_capacity(desc):
            named = True
            continue
        sizes = [edge.data.subset.num_elements(), desc.total_size]
        small = [symbolic.is_small(size, facts) for size in sizes] + [along_small_axes(edge.data.subset, desc, facts)]
        names = {str(free) for free in as_basic(sizes[0]).free_symbols}
        local = bool(names) and names <= per_iteration
        owned = owned or local
        if not any(small) and not local and not symbolic.pystr_to_symbolic(sizes[0]).is_number:
            return False
        named = named or local or any(small)
    # ``specialize`` becomes a node that has such a lowering
    if not (IN_KERNEL_IMPLEMENTATIONS | ({"specialize"} if owned else set())) & type(node).implementations.keys():
        return False
    return named


def gpu_block_implementation(node: nodes.Node, state: SDFGState | None = None, sdfg: SDFG | None = None) -> str | None:
    """The block lowering ``node`` registers and can take, or ``None`` when it has none.

    ``Reduce`` registers both keys and they are NOT interchangeable: ``'CUDA (block)'`` is the
    one-element-per-thread form (register in, register out, ``M == B``), which the in-kernel shape
    does not satisfy. Most specific first is what picks the general one. Given the node's ``state``
    and ``sdfg``, a lowering that would refuse the node's shape is not offered.
    """
    impls = type(node).implementations
    block = next((impl for impl in GPU_BLOCK_IMPLEMENTATIONS if impl in impls), None)
    if block is None or state is None:
        return block
    sdfg = sdfg if sdfg is not None else state.sdfg
    if any(isinstance(node, cls) and refusal(node, state, sdfg) is not None for cls, refusal in BLOCK_REFUSALS.items()):
        return None
    if isinstance(node, whole_array_nodes()) and node.dim not in (None, -1):
        return None
    expansion = impls[block]
    if issubclass(expansion, tuple(REFUSING_BLOCK_EXPANSIONS)) and expansion.refusal(node, state, sdfg) is not None:
        return None
    # A tile node shares the thread-block maps of its kernel, a masked copy too, which is a copy by class
    if isinstance(node, lane_map_nodes()) and not is_grouped(node) and holds_thread_block_maps(node, state):
        return None
    return block


def lane_map_nodes() -> tuple[type, ...]:
    """The library nodes whose block lowering adds its own ``BLOCK_COLLECTIVE_THREADS``-lane map."""
    return tuple(LANE_MAP_NODES)


def is_grouped(node: nodes.Node) -> bool:
    """Whether ``node`` runs on the threads of the group it names (a tile node)."""
    return isinstance(node, tuple(GROUP_NODES))


def whole_array_nodes() -> tuple[type, ...]:
    """The reductions whose block lowering folds the whole array: one along ``dim`` stays per-thread."""
    return tuple(WHOLE_ARRAY_NODES)


def thread_private_outputs(node: nodes.Node, state: SDFGState) -> list[str]:
    """The transients ``node`` writes that each thread holds a copy of, not in shared or global memory: lanes
    splitting a thread's own copy would each fill only their share of it. A view is judged by the array it views."""
    arrays = state.sdfg.arrays
    names = []
    for edge in state.out_edges(node):
        if edge.data.is_empty():
            continue
        name = edge.data.data
        if isinstance(arrays[name], data.View) and isinstance(edge.dst, nodes.AccessNode):
            viewed = get_last_view_node(state, edge.dst)
            name = viewed.data if viewed is not None else name
        desc = arrays[name]
        if desc.transient and desc.storage not in (dtypes.StorageType.GPU_Shared, dtypes.StorageType.GPU_Global):
            names.append(name)
    return list(dict.fromkeys(names))


def share_with_block(names: list[str], kernel: nodes.MapEntry, state: SDFGState) -> bool:
    """Put each thread-private transient of ``names`` in global memory, where the lanes of a block share it;
    :class:`~dace.transformation.passes.move_array_out_of_kernel.MoveArrayOutOfKernel` then gives each iteration of
    ``kernel`` (one block) its own slice. ``False``, and nothing changed, when one is used outside the kernel or
    through a view."""
    sdfg = state.sdfg
    inside = set(state.scope_subgraph(kernel).nodes())
    for name in names:
        if isinstance(sdfg.arrays[name], data.View):
            return False
        for other in sdfg.states():
            if any(n.data == name and (other is not state or n not in inside) for n in other.data_nodes()):
                return False
    for name in names:
        sdfg.arrays[name].storage = dtypes.StorageType.GPU_Global
    return True


def is_lane_map(scope: nodes.Map) -> bool:
    """Whether ``scope`` is a collective's lane map (:func:`add_block_lane_map`): one thread-block dimension of
    :data:`BLOCK_COLLECTIVE_THREADS` lanes from zero."""
    return (
        scope.schedule == dtypes.ScheduleType.GPU_ThreadBlock
        and len(scope.range) == 1
        and symbolic.equal_valued(0, scope.range[0][0])
        and symbolic.equal_valued(BLOCK_COLLECTIVE_THREADS, scope.range.num_elements())
    )


def kernel_lanes(node: nodes.Node, state: SDFGState) -> int:
    """The threads of the block the kernel around ``node`` runs, read off its thread-block maps: a collective's lane
    map must take the same width. A kernel without one takes :data:`BLOCK_COLLECTIVE_THREADS`, which the
    collective's own lane map then establishes.

    :raises ValueError: When the kernel's thread-block maps disagree on the width.
    """
    kernel = state.entry_node(node)
    while kernel is not None and kernel.map.schedule != dtypes.ScheduleType.GPU_Device:
        kernel = state.entry_node(kernel)
    if kernel is None:
        return BLOCK_COLLECTIVE_THREADS
    widths = {
        int(scope.range.num_elements())
        for _, scope in get_internal_scopes(state, kernel)
        if scope.schedule == dtypes.ScheduleType.GPU_ThreadBlock
    }
    if len(widths) > 1:
        raise ValueError(f"Kernel {kernel.map.label} holds thread-block maps of widths {sorted(widths)}.")
    return widths.pop() if widths else BLOCK_COLLECTIVE_THREADS


def holds_thread_block_maps(node: nodes.Node, state: SDFGState, count_lane_maps: bool = False) -> bool:
    """Whether the kernel around ``node`` already has thread-block maps of its own, other than collectives' lane
    maps unless ``count_lane_maps``: a lane map beside them would give the kernel a second block shape. Another lane map has the same one (a
    block fill in one branch, a block copy in the other)."""
    block_schedules = (dtypes.ScheduleType.GPU_ThreadBlock, dtypes.ScheduleType.GPU_ThreadBlock_Dynamic)
    graph, inner = state, node
    while graph is not None:
        scope = graph.entry_node(inner)
        while scope is not None:
            if isinstance(scope, nodes.MapEntry) and scope.map.schedule == dtypes.ScheduleType.GPU_Device:
                tree = scope_tree_recursive(graph, scope)
                internal = get_internal_scopes(graph, scope, recursive_scope_tree=tree)
                immediate = get_internal_scopes(graph, scope, immediate=True, recursive_scope_tree=tree)
                return any(
                    m.schedule in block_schedules and (count_lane_maps or not is_lane_map(m)) for _, m in internal
                ) or any(m.schedule == dtypes.ScheduleType.Default for _, m in immediate)
            scope = graph.entry_node(scope)
        inner, graph = graph.sdfg.parent_nsdfg_node, graph.sdfg.parent
    return False


#: Schedules whose code already runs per thread: a collective there would be entered once per lane.
THREAD_LEVEL_SCHEDULES = (
    dtypes.ScheduleType.GPU_ThreadBlock,
    dtypes.ScheduleType.GPU_ThreadBlock_Dynamic,
    dtypes.ScheduleType.GPU_Warp,
)


def enclosing_maps(node: nodes.Node, state: SDFGState) -> list[nodes.MapEntry]:
    """The maps around ``node``, across nested SDFGs, innermost first."""
    return [s for s in get_parent_map_and_loop_scopes(state.sdfg, node, state) if isinstance(s, nodes.MapEntry)]


def refuse_fold_on_every_thread(node: nodes.LibraryNode, state: SDFGState) -> None:
    """Refuse the one-thread lowering of ``node`` where all threads of a block would run it and update one shared output:
    beside a thread-block map of its kernel, outside thread-level code.

    :raises ValueError: When the threads would race on the output.
    """
    shared = (dtypes.StorageType.GPU_Shared, dtypes.StorageType.GPU_Global)
    outputs = [e.data.data for e in state.out_edges(node) if not e.data.is_empty()]
    if not any(state.sdfg.arrays[name].storage in shared for name in outputs) or thread_private_outputs(node, state):
        return
    if any(m.map.schedule in THREAD_LEVEL_SCHEDULES for m in enclosing_maps(node, state)):
        return
    if holds_thread_block_maps(node, state, count_lane_maps=True):
        raise ValueError(
            f'"{node.label}" writes {outputs} beside a thread-block map of its GPU kernel and has no thread-block '
            "lowering for its shape or operator, so every thread of the block would update the same element. Move it "
            "to a kernel of its own, or reduce one axis at a time with a built-in operator."
        )


def in_kernel_block_implementation(
    node: nodes.LibraryNode, state: SDFGState, share_private_outputs: bool = False
) -> str | None:
    """The block collective ``node`` lowers to by default: inside a GPU kernel, outside thread-level code.

    A caller that takes it calls :func:`release_kernel_block_size`. With ``share_private_outputs``, a thread-private
    transient the node writes first moves to global memory, one slice per block (:func:`share_with_block`).

    :returns: The implementation key, or ``None`` on the host, in thread-level code, or for a shape the
              node's block lowering refuses.
    """
    maps = enclosing_maps(node, state)
    if not any(m.map.schedule == dtypes.ScheduleType.GPU_Device for m in maps):
        return None
    # A kernel with a grid barrier (a megakernel) spans threads, each running its own grid-stride iterations. A block
    # collective there adds a thread-block map, after which the launch takes the thread range for the grid
    # (qe_vexx_k's ``copy_psi_to_tg``: 256 times more blocks than a cooperative launch holds).
    if any(m.map.schedule in THREAD_LEVEL_SCHEDULES for m in maps) or in_grid_synchronized_kernel(
        state.sdfg, state, node
    ):
        return None
    grouped = is_grouped(node)
    # One thread's work: a block of lanes would idle over a handful of elements
    if not grouped and (small_operands(node, state) or accumulates_beside(node, state)):
        return None
    block = gpu_block_implementation(node, state, state.sdfg)
    # A grouped node moves the register tiles it writes to shared memory itself
    private = thread_private_outputs(node, state) if isinstance(node, lane_map_nodes()) and not grouped else []
    if block is None or not private:
        return block
    if not share_private_outputs:
        return None
    # the kernel in this state: one across a nested SDFG passes the outputs in, which this cannot move
    kernel = state.entry_node(node)
    while isinstance(kernel, nodes.MapEntry) and kernel.map.schedule != dtypes.ScheduleType.GPU_Device:
        kernel = state.entry_node(kernel)
    return block if isinstance(kernel, nodes.MapEntry) and share_with_block(private, kernel, state) else None


#: Implementation keys that pick a lowering at expansion, the in-kernel block collective included.
DISPATCHING_IMPLEMENTATIONS = ("Auto", "specialize")


def runs_whole_per_lane(node: nodes.LibraryNode, state: SDFGState) -> bool:
    """Whether ``node`` inside a block-collective kernel runs whole on every lane: it has no block lowering it can take
    there, its operands are small enough for one thread, or its implementation is pinned to another lowering."""
    block = gpu_block_implementation(node, state, state.sdfg)
    pinned = node.implementation if not node.auto_select_implementation else None
    return (
        block is None
        or small_operands(node, state)
        or (pinned is not None and pinned != block and pinned not in DISPATCHING_IMPLEMENTATIONS)
    )


def accumulates_beside(node: nodes.LibraryNode, state: SDFGState) -> bool:
    """Whether the kernel around ``node`` accumulates anywhere but at ``node``: a block collective runs the kernel
    body on every lane of the block, so each lane would add, and each lane would rerun a library node beside it. A
    map exit only relays an accumulation made inside it.
    A plain update of what the body reads (``o[b] = o[b] + 1``) accumulates as surely as a WCR does; a write
    the body's reads provably miss only repeats the same values on every lane.
    """

    def widest(graph: SDFGState, edge, inside: set[nodes.Node], reading: bool):
        """The subset ``edge`` moves at the outermost scope inside ``inside``."""
        path = [e for e in graph.memlet_path(edge) if e.src in inside and e.dst in inside]
        return (path[0] if reading else path[-1]).data.subset

    def per_lane(graph: SDFGState, node: nodes.Node, scopes) -> bool:
        """Whether ``node`` sits in a thread-block map: its lanes split the iterations, none repeats another's."""
        entry = scopes[node]
        while entry is not None and entry.map.schedule != dtypes.ScheduleType.GPU_Device:
            if entry.map.schedule in THREAD_LEVEL_SCHEDULES:
                return True
            entry = scopes[entry]
        return False

    def accumulates(graph: SDFGState, scope: list[nodes.Node]) -> bool:
        inside, facts = set(scope), graph.sdfg.facts()
        scopes = graph.scope_dict()
        read: dict[str, list] = {}
        for inner in scope:
            if inner is not node and isinstance(inner, nodes.CodeNode):
                for edge in graph.in_edges(inner):
                    if not edge.data.is_empty():
                        read.setdefault(edge.data.data, []).append(widest(graph, edge, inside, True))
        for inner in scope:
            if inner is node or isinstance(inner, nodes.MapExit) or per_lane(graph, inner, scopes):
                continue
            if isinstance(inner, nodes.NestedSDFG) and any(
                accumulates(nested, nested.nodes()) for nested in inner.sdfg.states()
            ):
                return True
            if any(edge.data.wcr is not None for edge in graph.out_edges(inner)):
                return True
            # A library node with no block lowering runs whole on every lane, and its lowering may build its output
            # in steps (a GEMM zeroes its output, then adds into it): lanes repeating the steps race.
            # So does one over small operands, which takes its one-thread lowering (``in_kernel_block_implementation``),
            # and one pinned to another lowering (a MatMul's 8x8 Gemm set to ``pure``).
            if (
                isinstance(inner, nodes.LibraryNode)
                and runs_whole_per_lane(inner, graph)
                and any(not edge.data.is_empty() for edge in graph.out_edges(inner))
            ):
                return True
            if isinstance(inner, nodes.Tasklet) and any(
                subsets.intersects(widest(graph, edge, inside, False), other, facts) is not symbolic.Truth.FALSE
                for edge in graph.out_edges(inner)
                if not edge.data.is_empty()
                for other in read.get(edge.data.data, ())
            ):
                return True
        return False

    graph, anchor = state, node
    while True:
        scopes = graph.scope_dict()
        entry = scopes[anchor]
        while entry is not None and not (
            isinstance(entry, nodes.MapEntry) and entry.map.schedule == dtypes.ScheduleType.GPU_Device
        ):
            entry = scopes[entry]
        if entry is not None:
            return accumulates(graph, graph.scope_subgraph(entry).nodes())
        # No kernel in this SDFG: all of it runs inside the kernel around its nested SDFG node
        sdfg = graph.sdfg
        if any(accumulates(other, other.nodes()) for other in sdfg.states()):
            return True
        if sdfg.parent_nsdfg_node is None:
            return False
        graph, anchor = sdfg.parent, sdfg.parent_nsdfg_node


def release_kernel_block_size(node: nodes.Node, state: SDFGState) -> None:
    """Clear the declared block size of the kernels around ``node``, which a block collective's lane map now sets."""
    for entry in enclosing_maps(node, state):
        if entry.map.schedule == dtypes.ScheduleType.GPU_Device:
            entry.map.gpu_block_size = None


def spread_over_lanes(sdfg: SDFG, label: str) -> SDFG:
    """Run each outermost map of ``sdfg`` on the block's lanes, its iteration space strided across them
    (:func:`stride_over_lanes`); a barrier after the lane map publishes the writes to every lane."""
    for state in sdfg.states():
        for entry in [n for n in state.scope_children()[None] if isinstance(n, nodes.MapEntry)]:
            lanes, lanes_exit = add_block_lane_map(state, f"{label}_lanes", used=[state.scope_subgraph(entry)])
            lanes.map.gpu_force_syncthreads = True
            stride_over_lanes(state, entry, lanes.map.params[0])
            entry.map.schedule = dtypes.ScheduleType.Sequential
            reroute_through(state, entry, lanes, inward=True)
            reroute_through(state, state.exit_node(entry), lanes_exit, inward=False)
        propagate_memlets_state(sdfg, state)
    return sdfg


def stride_over_lanes(state: SDFGState, entry: nodes.MapEntry, lane_param: str) -> None:
    """Stride the whole iteration space of ``entry``, linearized row-major, across the lanes, which ``lane_param`` counts: lane ``t`` takes flat
    iterations ``t, t + B, ...``, so adjacent lanes touch adjacent innermost elements and a map of several narrow
    axes (3 x 5) still fills the block instead of its innermost axis alone."""
    lane = symbolic.pystr_to_symbolic(lane_param)
    if len(entry.map.params) == 1:
        begin, end, step = entry.map.range[0]
        entry.map.range[0] = (begin + lane * step, end, step * BLOCK_COLLECTIVE_THREADS)
        return
    names = [state.sdfg.find_new_symbol("__lane_iter")]
    (flat_name,) = free_parameters(names, [*state.sdfg.arrays.values(), state.scope_subgraph(entry)])
    flat = symbolic.pystr_to_symbolic(flat_name)
    repl, inner = {}, 1
    axes = list(zip(entry.map.params, entry.map.range, entry.map.range.size_exact()))
    for axis, (param, (begin, _, step), size) in reversed(list(enumerate(axes))):
        index = symbolic.py_floor(flat, inner)
        repl[param] = symbolic.symstr(begin + step * (index if axis == 0 else index % size))
        inner = inner * size
    replace_dict(state.scope_subgraph(entry), repl)
    entry.map.params = [str(flat)]
    entry.map.range = subsets.Range([(lane, inner - 1, BLOCK_COLLECTIVE_THREADS)])


def reroute_through(state: SDFGState, scope_node: nodes.Node, outer: nodes.Node, inward: bool) -> None:
    """Pass every edge entering (``inward``) or leaving ``scope_node`` through the scope node ``outer``."""
    edges = list(state.in_edges(scope_node) if inward else state.out_edges(scope_node))
    for edge in edges:
        state.remove_edge(edge)
        conn = edge.dst_conn if inward else edge.src_conn
        name = None if conn is None else conn.removeprefix("IN_" if inward else "OUT_")
        if name is not None:
            outer.add_in_connector(f"IN_{name}")
            outer.add_out_connector(f"OUT_{name}")
        into, out_of = (None, None) if name is None else (f"IN_{name}", f"OUT_{name}")
        if inward:
            state.add_edge(edge.src, edge.src_conn, outer, into, edge.data)
            state.add_edge(outer, out_of, scope_node, conn, copy.deepcopy(edge.data))
        else:
            state.add_edge(scope_node, conn, outer, into, copy.deepcopy(edge.data))
            state.add_edge(outer, out_of, edge.dst, edge.dst_conn, edge.data)
    if not edges:
        if inward:
            state.add_nedge(outer, scope_node, Memlet())
        else:
            state.add_nedge(scope_node, outer, Memlet())


def linear_element(pointer: str, desc: data.Array, index: str) -> str:
    """C++ reading element ``index`` of ``desc``, counted in row-major order, through ``pointer``."""
    terms, inner = [], 1
    for extent, stride in reversed(list(zip(desc.shape, desc.strides))):
        terms.append(f"((({index}) / ({sym2cpp(inner)})) % ({sym2cpp(extent)})) * ({sym2cpp(stride)})")
        inner = inner * extent
    return f"{pointer}[{' + '.join(reversed(terms))}]"


def add_lane_tasklet(sdfg: SDFG, label: str, code: str, reads: dict[str, str], writes: dict[str, str]) -> nodes.Tasklet:
    """A state of ``sdfg`` holding one C++ tasklet under a lane map; each connector of ``reads`` / ``writes`` names
    the array of ``sdfg`` it accesses whole through a pointer. The map supplies threads, it does not partition data."""
    state = sdfg.add_state(f"{label}_block_state")

    def pointers(conns: dict[str, str]) -> dict[str, dtypes.typeclass]:
        return {conn: dtypes.pointer(sdfg.arrays[name].dtype.base_type) for conn, name in conns.items()}

    tasklet = state.add_tasklet(f"{label}_block", pointers(reads), pointers(writes), code, language=dtypes.Language.CPP)
    entry, exit_node = add_block_lane_map(state, f"{label}_block_lanes")
    for conn, name in reads.items():
        whole = Memlet.from_array(name, sdfg.arrays[name])
        state.add_memlet_path(state.add_read(name), entry, tasklet, dst_conn=conn, memlet=whole)
    for conn, name in writes.items():
        whole = Memlet.from_array(name, sdfg.arrays[name])
        state.add_memlet_path(tasklet, exit_node, state.add_write(name), src_conn=conn, memlet=whole)
    if not reads:
        state.add_nedge(entry, tasklet, Memlet())
    return tasklet


def operand_sdfg(node: nodes.LibraryNode, state: SDFGState, sdfg: SDFG) -> SDFG:
    """An SDFG with the container each connector of ``node`` sees (:func:`~dace.libraries.standard.helper.connector_array`)."""
    nsdfg = SDFG(f"{node.label}_block")
    for edge in state.all_edges(node):
        conn = edge.dst_conn if edge.dst is node else edge.src_conn
        if conn is not None:
            connector_array(nsdfg, conn, edge.data, sdfg)
    return nsdfg


def block_tasklet_sdfg(
    node: nodes.LibraryNode, state: SDFGState, sdfg: SDFG, code: Callable[[dict[str, data.Data]], str]
) -> SDFG:
    """:func:`add_lane_tasklet` over each connector ``c`` of ``node``, read or written whole through the pointer
    ``__b<c>``; ``code`` spells its body given the connectors' containers. Every lane writes the same answer."""
    nsdfg = operand_sdfg(node, state, sdfg)
    ins = [e.dst_conn for e in state.in_edges(node) if e.dst_conn is not None]
    outs = [e.src_conn for e in state.out_edges(node) if e.src_conn is not None]
    add_lane_tasklet(nsdfg, node.label, code(nsdfg.arrays), {f"__b{c}": c for c in ins}, {f"__b{c}": c for c in outs})
    return nsdfg


def schedule_dispatch(node: nodes.LibraryNode, parent_state: SDFGState):
    """Expand ``node`` through the thread-block collective inside a GPU kernel, else the lowering of its schedule.
    The pick is a delegation, so the expanded node carries the picked lowering's environments.

    :param node: the library node being expanded.
    :param parent_state: state containing ``node``.
    :returns: whatever the picked expansion returns.
    """
    block = in_kernel_block_implementation(node, parent_state)
    if block is not None:
        # The block collective's lane map now sets the block size of the kernels around it
        release_kernel_block_size(node, parent_state)
    name = block or implementation_by_schedule(node)
    return auto_dispatch(node, parent_state, lambda *args: name, type(node))


def in_kernel_block_or(fallback: type) -> type:
    """The ``'Auto'`` lowering of a node whose only other choice is ``fallback``: the thread-block collective inside a
    GPU kernel (:func:`~dace.libraries.standard.block_reduce.in_kernel_block_implementation`), ``fallback`` anywhere
    else."""

    class ExpandBlockOr(ExpandTransformation):
        environments: list[type] = []

        @staticmethod
        def expansion(node, parent_state, parent_sdfg, *args, **kwargs):
            block = in_kernel_block_implementation(node, parent_state)
            if block is None:
                return fallback.delegate(node, parent_state, parent_sdfg, *args, **kwargs)
            release_kernel_block_size(node, parent_state)
            node.implementation = block
            return type(node).implementations[block].delegate(node, parent_state, parent_sdfg)

    ExpandBlockOr.__name__ = ExpandBlockOr.__qualname__ = f"{fallback.__name__}BlockOr"
    return library.expansion(ExpandBlockOr)


def has_literal_capacity(desc: data.Data) -> bool:
    """A symbolic shape in a literal ``total_size``: every iteration fits what is allocated once."""
    return bool(desc.free_symbols) and not sympy.sympify(desc.total_size).free_symbols
