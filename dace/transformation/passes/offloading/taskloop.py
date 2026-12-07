# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Maps that only LAUNCH work stay on the host; their bodies become the kernels.
ICON's shape: an ``nblks`` map over one nested SDFG of ``nproma``/``nlev`` maps."""

from collections.abc import Callable

from dace import data, dtypes, subsets, symbolic
from dace.ordered import OrderedSet
from dace.sdfg import SDFG, nodes
from dace.sdfg.narrowing import as_basic
from dace.sdfg.sdfg import interstate_bound_names
from dace.sdfg.state import SDFGState, SymbolResolver
from dace.sdfg.utils import has_literal_capacity
from dace.subsets import Range


def is_computation(node: nodes.Node) -> bool:
    """Only these compute: access nodes stage, map scopes and nested SDFGs launch, and interstate
    edges and control-flow blocks prepare symbols, which is why neither is ever looked at."""
    return isinstance(node, (nodes.Tasklet, nodes.LibraryNode))


def is_copy_or_fill_libnode(node: nodes.Node) -> bool:
    """Moves or initializes only; a type test, since nothing carries GPU storage yet."""
    from dace.libraries.standard.nodes.copy import CopyLibraryNode
    from dace.libraries.standard.nodes.fill import FillLibraryNode

    return isinstance(node, (CopyLibraryNode, FillLibraryNode))


#: The lowerings a thread runs whole, inside a kernel.
IN_KERNEL_IMPLEMENTATIONS = frozenset({"pure", "sequential"})


def is_device_wide_libnode(node: nodes.Node, state: SDFGState | None = None) -> bool:
    """A library node whose expansion is a call only host code can issue.

    Copies and fills move data rather than compute it. The rest are host-issued -- a cuBLAS gemm is
    a call -- EXCEPT the expansions that say otherwise: a cub block reduce emits device code and
    refuses to expand outside a kernel, so a map around one is that kernel, not a host loop. A node left
    to selection with a thread-block lowering that takes its shape is the same: in the kernel it runs on
    the block, unless few iterations each carry large work (:func:`few_iterations_of_large_work`).
    Given its ``state``, a node whose operands are all ``SMALL`` (:func:`small_operands`) is
    per-iteration work too: a thread runs it whole, as the in-kernel lowering selection gives it.
    """
    from dace.libraries.standard.block_reduce import gpu_block_implementation

    if not isinstance(node, nodes.LibraryNode) or is_copy_or_fill_libnode(node):
        return False
    expansion = type(node).implementations.get(node.implementation or type(node).default_implementation)
    if expansion is not None and expansion.runs_inside_kernel:
        return False
    chosen = node.implementation not in (None, "Auto")
    if (
        not chosen
        and state is not None
        and gpu_block_implementation(node, state, state.sdfg) is not None
        and not few_iterations_of_large_work(node, state)
        and not result_wider_than_its_maps(node, state)
    ):
        return False
    return state is None or not small_operands(node, state)


def few_iterations_of_large_work(node: nodes.LibraryNode, state: SDFGState) -> bool:
    """Whether the maps around ``node`` run too few iterations to share out (``SMALL``, or a literal below
    ``SMALL_CONSTANT_EXTENT``) while one of its operands is not that small: one block per iteration would leave the
    device idle, so the host issues the device-wide call per iteration instead. A map already on the device decides."""
    entry, extent = state.entry_node(node), 1
    if entry is None:
        return False
    while entry is not None:
        # A map the caller already put on the device is the kernel: the node runs on its block
        if entry.map.schedule in dtypes.GPU_SCHEDULES:
            return False
        extent *= entry.map.range.num_elements()
        entry = state.entry_node(entry)
    facts = SymbolResolver().facts_at(state, node)
    if not symbolic.is_small_extent(extent, facts):
        return False
    return any(
        not symbolic.is_small_extent(edge.data.subset.num_elements(), facts)
        for edge in state.all_edges(node)
        if not edge.data.is_empty()
    )


def axis_volume(subset: subsets.Subset) -> int:
    """Elements in ``subset`` with every axis whose length is not a literal (a size symbol, a data-dependent run)
    counted as :data:`NOMINAL_EXTENT`: the shapes decide."""
    volume = 1
    for length in subset.size():
        length = symbolic.pystr_to_symbolic(length)
        volume *= int(length) if length.is_number else NOMINAL_EXTENT
    return volume


def result_wider_than_its_maps(node: nodes.LibraryNode, state: SDFGState) -> bool:
    """Whether one call of ``node`` writes more elements than the maps around it, across nested SDFGs, run
    iterations (:func:`axis_volume`): a matrix product per group under a map over groups. One block per iteration
    would run a device-scale product, so the host issues the device-wide call per iteration instead. A map already
    on the device decides."""
    from dace.transformation.helpers import get_parent_map_and_loop_scopes  # Avoid import loop

    maps = [
        scope for scope in get_parent_map_and_loop_scopes(state.sdfg, node, state) if isinstance(scope, nodes.MapEntry)
    ]
    if not maps or any(entry.map.schedule in dtypes.GPU_SCHEDULES for entry in maps):
        return False
    iterations = 1
    for entry in maps:
        iterations *= axis_volume(entry.map.range)
    return any(axis_volume(edge.data.subset) > iterations for edge in state.out_edges(node) if not edge.data.is_empty())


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


LibnodeTest = Callable[[nodes.Node, SDFGState], bool]


def is_kernel_refused_libnode(node: nodes.Node, state: SDFGState) -> bool:
    """A device-wide library node left to selection with no in-kernel block lowering for its shape, so no kernel can
    run it. A lowering the caller chose places the node itself."""
    from dace.libraries.blas.nodes.matmul import MatMul, specialized_type  # Avoid import loop
    from dace.libraries.standard.block_reduce import GPU_BLOCK_IMPLEMENTATIONS, gpu_block_implementation

    if not (is_device_wide_libnode(node, state) and node.implementation in (None, "Auto")):
        return False
    if isinstance(node, MatMul):
        # A product is judged by the node it specializes to: a Gemm or a Dot has a block lowering
        target = specialized_type(node, state, state.sdfg)
        return target is None or not any(impl in target.implementations for impl in GPU_BLOCK_IMPLEMENTATIONS)
    return gpu_block_implementation(node, state, state.sdfg) is None


def is_fixed_size_host_call(node: nodes.Node, state: SDFGState) -> bool:
    """A call no kernel can run (:func:`is_kernel_refused_libnode`) on operands of constant size. A map around such
    calls runs as host code with the CPU library; one whose calls grow with the problem (QE's FFT of ``nnr`` points)
    issues the device-wide call per iteration instead, as the host would otherwise run the whole body serially."""
    return is_kernel_refused_libnode(node, state) and all(
        symbolic.pystr_to_symbolic(edge.data.subset.num_elements()).is_number
        for edge in state.all_edges(node)
        if not edge.data.is_empty()
    )


def encloses_device_wide_libnode(
    state: SDFGState, entry: nodes.MapEntry, scope_children: dict, test: LibnodeTest = is_device_wide_libnode
) -> bool:
    """Its scope holds a library node expanding to a call only host code can issue (``test`` decides)."""
    for node in scope_children.get(entry, ()):
        if test(node, state):
            return True
        if isinstance(node, nodes.MapEntry) and encloses_device_wide_libnode(state, node, scope_children, test):
            return True
        if isinstance(node, nodes.NestedSDFG) and sdfg_holds_device_wide_libnode(node.sdfg, test):
            return True
    return False


def sdfg_holds_device_wide_libnode(sdfg: SDFG, test: LibnodeTest = is_device_wide_libnode) -> bool:
    return any(test(node, state) for node, state in sdfg.all_nodes_recursive())


def sdfg_only_launches(sdfg: SDFG) -> bool:
    """Every state computes only inside maps, and there is at least one; ``states()`` recurses
    through regions and never yields an interstate edge."""
    found_map = False
    for state in sdfg.states():
        for node in state.scope_children()[None]:
            if is_computation(node):
                return False
            if isinstance(node, nodes.MapEntry):
                found_map = True
            elif isinstance(node, nodes.NestedSDFG):
                if not sdfg_only_launches(node.sdfg):
                    return False
                found_map = True
    return found_map


def body_extents_depend_on_entry(entry: nodes.MapEntry, scope_children: dict) -> bool:
    """An inner map whose extent mentions one of ``entry``'s own parameters.

    Keeping such a map on the host is a loss twice over. Every host iteration then launches a
    DIFFERENT, mostly smaller kernel, so the nest pays a launch per iteration for work that shrinks
    as it goes -- measured at 1.12x on polybench cholesky and 1.14x on npbench cholesky2, against a
    5% floor read off the kernels whose two arms compile the same graph. And the extent has to reach
    the launch configuration, where an outer parameter is not in scope: correlation's
    ``symmetrize_col(j: _[i + 1:M])`` emits ``dim3(((M - __i) - 1), 1, 1)`` and nvcc rejects the
    program outright.

    The ICON shape this rule exists for is unaffected: an ``nblks`` map over ``nproma``/``nlev``
    bodies has extents that do not mention the block index.
    """
    params = OrderedSet(entry.map.params)
    for node in scope_children.get(entry, ()):
        if isinstance(node, nodes.MapEntry):
            if params & OrderedSet(str(s) for s in node.map.range.free_symbols):
                return True
            if body_extents_depend_on_entry(node, scope_children):
                return True
    return False


#: What an extent nobody has pinned is worth when two of them are compared. The comparison below only
#: needs to know which side has MORE iterations, and at compile time ``nproma`` and ``nblks`` are both
#: just names -- so every unpinned symbol is given the same value and the shapes decide. A concrete
#: extent keeps its own value, which is the case that matters: a literal ``[0:4]`` inner map really is
#: four iterations, and must not be mistaken for a full-sized axis.
NOMINAL_EXTENT = 1024


def nominal_volume(subset: Range) -> int | None:
    """Iterations in ``subset`` with every unpinned symbol set to :data:`NOMINAL_EXTENT`.

    ``None`` when the count does not survive substitution -- a data-dependent bound, say. The caller
    treats that as "no opinion" rather than guessing at a number.
    """
    count = subset.num_elements()
    try:
        resolved = symbolic.evaluate(count, dict.fromkeys(as_basic(count).free_symbols, NOMINAL_EXTENT))
    except (TypeError, ValueError, KeyError, AttributeError):
        return None
    return int(resolved) if float(resolved).is_integer() and resolved > 0 else None


def nest_volume(entry: nodes.MapEntry, scope_children: dict) -> int | None:
    """Threads a kernel rooted at ``entry`` would have: its own iterations times its deepest nest.

    Nested maps under one kernel are collapsed into the launch, so their extents multiply. Sibling
    nests are launched one after another, so the widest of them is what the kernel has to fill.
    """
    own = nominal_volume(entry.map.range)
    if own is None:
        return None
    inner = [
        nest_volume(node, scope_children) for node in scope_children.get(entry, ()) if isinstance(node, nodes.MapEntry)
    ]
    if any(volume is None for volume in inner):
        return None
    return own * max(inner, default=1)


def body_has_more_threads(entry: nodes.MapEntry, scope_children: dict) -> bool:
    """Does moving the kernel INSIDE ``entry`` launch more threads than leaving it outside?

    The two lowerings differ in exactly one way. Left alone, ``entry`` IS the kernel and everything
    under it is sequential, so the launch is as wide as ``entry``'s own iteration space. Made a
    taskloop, ``entry`` runs on the host and each of its bodies becomes a kernel of its own, so the
    launch is as wide as the widest body nest. More iterations in the kernel is more threads, which
    is what a GPU wants, so the taskloop is worth it when the body is the wider of the two.

    Unresolvable either side means no opinion, and the caller keeps the structural answer: the
    extent-dependence gate has already removed the shapes that were actively harmful.
    """
    outside = nominal_volume(entry.map.range)
    if outside is None:
        return True
    inside = [
        nest_volume(node, scope_children) for node in scope_children.get(entry, ()) if isinstance(node, nodes.MapEntry)
    ]
    if not inside or any(volume is None for volume in inside):
        return True
    return max(inside) >= outside


def is_taskloop_map(
    state: SDFGState,
    entry: nodes.MapEntry,
    scope_children: dict,
    launch_only: bool = True,
    overrides: dict[str, bool] | None = None,
) -> bool:
    """``entry`` launches work rather than doing it, so it belongs on the host.

    ``overrides`` is the caller's answer for a map, by label, and it is final in BOTH directions: a
    name mapped to ``True`` is a taskloop whatever the rules below say, and one mapped to ``False``
    never is. Nothing else consults the heuristics, because a caller who names a map has looked at
    the kernel and the rules have not.

    Enclosing a device-wide library node is a requirement, not a heuristic: a cuBLAS call is issued by
    host code. ``launch_only`` adds the optional reason -- an uncollapsed nest counts, and collapsing
    it into one kernel is canonicalization's job -- for a body whose extents do not depend on this map
    (:func:`body_extents_depend_on_entry`) and which is the wider of the two lowerings
    (:func:`body_has_more_threads`).
    """
    if overrides and entry.map.label in overrides:
        return bool(overrides[entry.map.label])
    if encloses_device_wide_libnode(state, entry, scope_children):
        return True
    if not launch_only:
        return False
    if body_extents_depend_on_entry(entry, scope_children):
        return False

    launches = False
    for node in scope_children.get(entry, ()):
        if is_computation(node):
            return False
        if isinstance(node, nodes.MapEntry):
            launches = True
        elif isinstance(node, nodes.NestedSDFG):
            if not sdfg_only_launches(node.sdfg):
                return False
            launches = True
    return launches and body_has_more_threads(entry, scope_children)


def taskloop_maps(sdfg: SDFG, launch_only: bool = True, overrides: dict[str, bool] | None = None) -> OrderedSet:
    found = OrderedSet()
    for nested in sdfg.all_sdfgs_recursive():
        for state in nested.states():
            scope_children = state.scope_children()
            for node in state.nodes():
                if isinstance(node, nodes.MapEntry) and is_taskloop_map(
                    state, node, scope_children, launch_only, overrides
                ):
                    found.add(node)
    return found
