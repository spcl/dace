# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Give a kernel's inner parallel maps the threads of one block.

After the device offload a kernel runs one THREAD per outer iteration, and every map nested inside it
is a serial loop in that thread (``SequentializeNestedDeviceScopes``)::

    GPU_Device map i:                 # one thread per row
        y_i = 0
        map j (Sequential):           # the whole row, serially
            y_i += A[i, j] * x[j]

This pass makes the outer map run one BLOCK per iteration instead: :class:`~dace.transformation.
dataflow.warp_tiling.WarpTiling` wraps the kernel body in a ``GPU_ThreadBlock`` lane map of
:data:`~dace.libraries.standard.block_reduce.BLOCK_COLLECTIVE_THREADS` lanes, strides the inner
parallel maps across the lanes (lane ``t`` takes ``j = t, t + B, ...``, so adjacent lanes read
adjacent elements), and folds each lane's partial of a scalar reduction with ``gpucub::BlockReduce``.

Everything outside the strided maps runs once per LANE, not once per iteration. That is sound when
running it several times changes nothing. A tasklet that updates a shared container it also reads
(``b[i] -= s``, lu's ``A[i, j] -= s``) would apply once per lane, so it runs on lane 0 alone, between
two ``__syncthreads()`` every lane reaches: the first keeps lane 0 from writing what other lanes still
read, the second publishes the write. An inner map that only sums takes the lanes only where a block per sum pays
(:mod:`~dace.transformation.passes.gpu_specialization.block_per_sum`), else each thread walks its own. A kernel is left
alone when its body outside the strided maps
accumulates (a write-conflict-resolved memlet other than an idempotent max, min, and, or), holds a library
node (its own lowering may need the block), when a strided map leaves a lane-private container other code reads afterwards (each lane
would hold only its own share of it), or when code outside the strided maps fills a per-thread buffer of
runtime size (each lane would allocate and fill all of it).
"""

import copy
from typing import Any

import sympy
from ordered_set import OrderedSet

from dace import SDFG, Memlet, SDFGState, cpf_lowering, data, dtypes, properties, subsets, symbolic
from dace import graphlib as nx
from dace.codegen.common import gpu_warp_size
from dace.config import Config
from dace.cpf_lowering import LoopClass, Reason, reason_of
from dace.frontend import operations
from dace.libraries.standard.block_reduce import BLOCK_COLLECTIVE_THREADS
from dace.optionals import required
from dace.sdfg import dealias, nodes, propagation
from dace.sdfg.graph import SubgraphView
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, SymbolResolver, is_read
from dace.transformation import helpers as xfh
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow.warp_tiling import WarpTiling, writes_and_reduces
from dace.transformation.passes.canonicalize.annotate_loop_kinds import parallel_hint
from dace.transformation.passes.gpu_specialization.block_per_sum import block_per_sum, version_by_owners
from dace.transformation.passes.gpu_specialization.gpu_stream_scheduling import block_states
from dace.transformation.passes.gpu_specialization.resident_blocks import DeviceLimits
from dace.transformation.passes.length_one_array_scalar_conversion import control_flow_reads
from dace.transformation.passes.loop_specialization import proven_by_a_branch
from dace.transformation.passes.lower_dynamic_thread_block_maps import scope_has_dynamic_map
from dace.transformation.passes.minimize_access_strides import (
    UndecidableStride,
    score_indexed_strides,
    stride_score_sign,
)
from dace.transformation.passes.move_array_out_of_kernel import (
    MoveArrayOutOfKernel,
    assigns_symbol,
    is_move_candidate,
    move_array,
    plan_lift,
)

#: What a block-tiled kernel's lane map is, for a CPF reader.
BLOCK_TILE_HINT = (
    f"{LoopClass.PARALLEL.prefix}{Reason.BLOCK_TILE.value}: the lanes of the one thread block that runs each iteration of the kernel loop; "
    "the lane-strided loops below split that iteration's work across them"
)


def lane_strided(lanes: int) -> str:
    """How the ``lanes`` lanes of a block-tiled kernel share out a map strided across them, for a CPF reader."""
    return f"lane-strided, lane t of the block's {lanes} takes iterations t, t + {lanes}, t + {2 * lanes}, ..."


#: How the lanes of a full block share out a map strided across them.
LANE_STRIDED = lane_strided(BLOCK_COLLECTIVE_THREADS)
#: Added to :data:`LANE_STRIDED` for a reduction.
LANE_PARTIALS = ", each lane into its own partial; a block reduction then combines the lanes' partials"


def lane_strided_hint(state: SDFGState, entry: nodes.MapEntry, spread: str = LANE_STRIDED) -> str:
    """``entry``'s class line (its hint's, else the one its accesses give it) and notes, with how the lanes share the
    map out (``spread``). The loop is run in parallel, so it keeps no ``not parallelized`` note."""
    first, newline, notes = (entry.specialization_hint or "").partition("\n")
    if not first.startswith(LoopClass.PARALLEL.prefix):
        first, newline, notes = parallel_hint(state, entry, []), "\n", "\n".join(filter(None, (first, notes)))
    first = first.split(cpf_lowering.NOT_PARALLELIZED)[0]
    spread += LANE_PARTIALS if reason_of(first[len(LoopClass.PARALLEL.prefix) :]) is Reason.REDUCTION else ""
    return f"{first}{cpf_lowering.SPREAD_OVER_THREADS}{spread}{newline}{notes}"


#: Reductions that applying again with the same operand leaves unchanged.
IDEMPOTENT_REDUCTIONS = (
    dtypes.ReductionType.Min,
    dtypes.ReductionType.Max,
    dtypes.ReductionType.Min_Or_NaN,
    dtypes.ReductionType.Max_Or_NaN,
    dtypes.ReductionType.Logical_And,
    dtypes.ReductionType.Logical_Or,
    dtypes.ReductionType.Bitwise_And,
    dtypes.ReductionType.Bitwise_Or,
)

#: Storage whose containers each lane holds its own copy of.
LANE_PRIVATE_STORAGE = (dtypes.StorageType.Register, dtypes.StorageType.Default)


def is_kernel(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """A ``GPU_Device`` map no other ``GPU_Device`` map encloses."""
    if entry.map.schedule != dtypes.ScheduleType.GPU_Device:
        return False
    return not any(
        isinstance(scope, nodes.MapEntry) and scope.map.schedule == dtypes.ScheduleType.GPU_Device
        for scope in xfh.get_parent_map_and_loop_scopes(state.sdfg, entry, state)
    )


def too_small(state: SDFGState, inner: nodes.MapEntry, resolver: SymbolResolver) -> bool:
    """Whether ``inner`` runs sequentially in each thread: its extent is a constant below
    ``compiler.cuda.min_block_map_extent``, or it spans ``SMALL`` axes only (``nblks``: the offload put them in
    the kernel to run sequentially)."""
    extent = inner.map.range.num_elements()
    if symbolic.issymbolic(extent):
        return all(xfh.small_map_axes(state, inner, resolver))
    return extent < Config.get("compiler", "cuda", "min_block_map_extent")


def lane_width(strided: list[tuple[SDFGState, nodes.MapEntry]]) -> int:
    """The lanes of a block: the widest constant extent among ``strided``, in whole warps and at most a block,
    else a full block."""
    extents = [inner.map.range.num_elements() for _, inner in strided]
    if any(symbolic.issymbolic(extent) for extent in extents):
        return BLOCK_COLLECTIVE_THREADS
    warp = gpu_warp_size()
    return min(BLOCK_COLLECTIVE_THREADS, -(-int(max(extents)) // warp) * warp)


def tiles_kernel_axis(kernel: nodes.MapEntry, inner: nodes.MapEntry) -> bool:
    """Whether ``inner`` is a thread's tile of an axis of ``kernel`` (thread coarsening): it starts at a kernel
    parameter whose step is the tile's width, so the kernel's threads already share that axis."""
    steps = {param: step for param, (_, _, step) in zip(kernel.map.params, kernel.map.range)}
    for begin, end, _ in inner.map.range:
        step = steps.get(str(begin), 1)
        if step == 1:
            continue
        # The last tile is clamped to the axis: ``Min(N - 1, c + F - 1)``
        end = end.expr if isinstance(end, symbolic.SymExpr) else end
        ends = end.args if isinstance(end, sympy.Min) else (end,)
        if any(symbolic.equal(bound, begin + step - 1) is True for bound in ends):
            return True
    return False


def strided_maps(state: SDFGState, kernel: nodes.MapEntry) -> list[tuple[SDFGState, nodes.MapEntry]]:
    """The inner maps to stride across the lanes (CTA first): every immediate one that is not
    :func:`too_small`, nor a map whose accesses the kernel's own threads already coalesce
    (:func:`coalesced_by_the_kernel`), nor a thread's coarsened tile (:func:`tiles_kernel_axis`). A map is parallel by definition; the ``Sequential`` schedule inference gives
    a map nested in a kernel only says one thread would walk it."""
    resolver = SymbolResolver()
    return [
        (inner_state, inner)
        for inner_state, inner in xfh.get_internal_scopes(state, kernel, immediate=True)
        if isinstance(inner, nodes.MapEntry)
        and not too_small(inner_state, inner, resolver)
        and not coalesced_by_the_kernel(inner_state, kernel, inner)
        and not reduces_in_loop(inner_state, kernel, inner)
        and not tiles_kernel_axis(kernel, inner)
    ]


def flatten_collapsed_map(state: SDFGState, entry: nodes.MapEntry) -> nodes.MapEntry:
    """Wrap the collapsed (rectangular, several-parameter) map at ``entry`` in a one-parameter map over its row-major
    flattened space, and return it, so the lanes stride all of its iterations, not its last axis alone (a ragged row
    ``i`` over a few heads ``h`` would leave all but ``h`` lanes idle). ``entry`` keeps the iteration of one flat
    index, ``i = py_floor(f, H)`` and ``h = f % H``. Returns ``entry`` itself when it has one parameter or a range
    that reads another of its parameters."""
    params = entry.map.params
    if len(params) < 2 or {str(s) for s in entry.map.range.free_symbols} & set(params):
        return entry
    sizes = [symbolic.symstr(size) for size in entry.map.range.size_exact()]
    flat = f"flat_{'_'.join(params)}"
    points = []
    for axis, (begin, end, step) in enumerate(entry.map.range):
        del end  # the extent is ``sizes[axis]``
        inner = symbolic.pystr_to_symbolic(" * ".join(f"({n})" for n in sizes[axis + 1 :]) or "1")
        index = f"py_floor({flat}, {inner})" if inner != 1 else flat
        index = index if axis == 0 else f"({index}) % ({sizes[axis]})"
        point = symbolic.pystr_to_symbolic(f"({symbolic.symstr(begin)}) + ({step}) * ({index})")
        points.append((point, point, 1))
    total = " * ".join(f"({n})" for n in sizes)
    flat_entry, flat_exit = state.add_map(f"{entry.map.label}_flat", {flat: f"0:{total}"})
    in_edges = list(state.in_edges(entry))
    if in_edges:
        for edge in in_edges:
            xfh.reconnect_edge_through_map(state, edge, flat_entry, True)
    else:
        state.add_nedge(flat_entry, entry, Memlet())
    out_edges = list(state.out_edges(state.exit_node(entry)))
    if out_edges:
        for edge in out_edges:
            xfh.reconnect_edge_through_map(state, edge, flat_exit, False)
    else:
        state.add_nedge(state.exit_node(entry), flat_exit, Memlet())
    flat_entry.specialization_hint, entry.specialization_hint = entry.specialization_hint, None
    entry.map.range = subsets.Range(points)
    entry.map.schedule = dtypes.ScheduleType.Sequential
    return flat_entry


def reduces_in_loop(state: SDFGState, kernel: nodes.MapEntry, inner: nodes.MapEntry) -> bool:
    """Whether ``inner`` reduces (a write-conflict-resolved output) inside a loop of the kernel: striding it would run
    one block reduction, with its barriers, per iteration of that loop, and a short extent (conv_2d's ``2 * R + 1``
    taps) leaves most lanes idle; each thread walking the loop and the reduction itself is faster."""
    if not any(edge.data.wcr is not None for edge in state.out_edges(state.exit_node(inner))):
        return False
    scopes = xfh.get_parent_map_and_loop_scopes(state.sdfg, inner, state)
    below = scopes[: scopes.index(kernel)] if kernel in scopes else scopes
    return any(isinstance(scope, LoopRegion) for scope in below)


def loaded_symbols(sdfg: SDFG) -> set[str]:
    """The symbols an interstate edge of ``sdfg`` assigns from a container (``lo = row_ptr[j]``)."""
    names = set(sdfg.arrays)
    loaded: set[str] = set()
    for edge in sdfg.all_interstate_edges():
        for symbol, value in edge.data.assignments.items():
            if names & set(symbolic.symbols_in_code(value)):
                loaded.add(symbol)
    return loaded


def loaded_bound_lanes() -> int:
    """The lanes of a block whose collapsed inner map's range is read from memory, a warp at least."""
    return max(128, gpu_warp_size())


def bounded_by_memory(state: SDFGState, inner: nodes.MapEntry) -> bool:
    """Whether ``inner`` is one-dimensional and a bound of it is read from memory (a CSR row ``row_ptr[i] :
    row_ptr[i + 1]``), by an interstate edge of its SDFG or the one around it, or through a dynamic map input. A
    further axis (ragged attention's heads) multiplies the extent past one warp."""
    if len(inner.map.params) != 1:
        return False
    sdfg = state.sdfg
    loaded = loaded_symbols(sdfg) | (loaded_symbols(sdfg.parent_sdfg) if sdfg.parent_sdfg is not None else set())
    return bool({str(s) for s in inner.map.range.free_symbols} & (loaded | set(inner.in_connectors)))


def row_outputs(state: SDFGState, inner: nodes.MapEntry) -> list[tuple[Memlet, data.Data]]:
    """Each output memlet of ``inner`` and the container it lands in."""
    sdfg = state.sdfg
    return [
        (edge.data, sdfg.arrays[edge.data.data])
        for edge in state.out_edges(state.exit_node(inner))
        if not edge.data.is_empty() and isinstance(state.memlet_path(edge)[-1].dst, nodes.AccessNode)
    ]


def folds_rows(state: SDFGState, strided: list[tuple[SDFGState, nodes.MapEntry]]) -> bool:
    """Whether the strided maps are rows read from memory (:func:`bounded_by_memory`), one of them folding the row
    into one element (a CSR row's dot product), none accumulating into global memory: a row that scatters (Gustavson
    spmm walks a row of B per lane, adding into C) has enough work per lane to keep the full block."""
    outputs = [(memlet, desc) for owner, inner in strided for memlet, desc in row_outputs(owner, inner)]
    return (
        bool(strided)
        and all(bounded_by_memory(owner, inner) for owner, inner in strided)
        and not any(
            memlet.wcr is not None and desc.storage == dtypes.StorageType.GPU_Global for memlet, desc in outputs
        )
        and any(memlet.wcr is not None and memlet.subset.num_elements() == 1 for memlet, desc in outputs)
    )


def coalesced_by_the_kernel(state: SDFGState, kernel: nodes.MapEntry, inner: nodes.MapEntry) -> bool:
    """Whether the kernel's thread axis (its last parameter) would sit inside every parameter of ``inner``, or tie
    with it, by the stride order of :func:`stride_score_sign` (GEMM's ``j`` and ``k`` both read a unit stride; ``k``
    also reads ``B[k, j]`` a row apart): adjacent threads already read adjacent elements, and striding ``inner`` across
    the lanes would give every lane a strided row instead (a column sum ``ys[i, col]`` over ``i``, cegterg; vexx_k's
    ``sfac[a, g]`` over the atoms ``a``). Each thread then walks ``inner`` itself."""
    params = [kernel.map.params[-1], *inner.map.params]
    body = state.scope_subgraph(inner, include_entry=True, include_exit=True)
    scores = score_indexed_strides(body.edges(), state.sdfg, params)
    try:
        return all(stride_score_sign(scores[params[0]], scores[p]) <= 0 for p in params[1:])
    except UndecidableStride:
        return False


#: A container each lane of a block-tiled kernel holds its own copy of, as ``(owning SDFG, name)``.
LanePrivate = OrderedSet[tuple[SDFG, str]]


def per_thread_allocation(sdfg: SDFG, name: str) -> bool:
    """A kernel holding every access to such a transient gives each thread a copy, ``GPU_Global`` included."""
    desc = sdfg.arrays[name]
    return desc.transient and desc.lifetime.is_automatic and desc.storage != dtypes.StorageType.GPU_Shared


def lane_private_containers(state: SDFGState, kernel: nodes.MapEntry) -> LanePrivate:
    """Register and default-storage transients, and the kernel's per-thread allocations."""
    inside = set(state.scope_subgraph(kernel).nodes())
    accessed_outside = OrderedSet(
        node.data for st in state.sdfg.states() for node in st.data_nodes() if node not in inside
    )
    owners = [(state.sdfg, accessed_outside)] + [
        (nested, OrderedSet())
        for node in inside
        if isinstance(node, nodes.NestedSDFG)
        for nested in node.sdfg.all_sdfgs_recursive()
    ]
    return OrderedSet(
        (sdfg, name)
        for sdfg, outside in owners
        for name, desc in sdfg.arrays.items()
        if desc.transient
        and (desc.storage in LANE_PRIVATE_STORAGE or (name not in outside and per_thread_allocation(sdfg, name)))
    )


def fills_per_lane_buffer(state: SDFGState, kernel: nodes.MapEntry, strided) -> bool:
    """Whether code outside the strided maps writes a per-thread buffer of runtime size.

    That code runs on every lane, so each lane would allocate and fill the whole buffer: icon_scatter's staging
    copies, which the device codegen then hoisted out of the kernel sized for every thread (~54 GB at preset M). A
    buffer only the strided maps write holds one lane's share and is decided by :func:`strided_map_is_safe`.
    """
    striding: set[nodes.Node] = set()
    for inner_state, entry in strided:
        for node in inner_state.scope_subgraph(entry).nodes():
            striding.add(node)
            if isinstance(node, nodes.NestedSDFG):
                striding.update(pair[0] for pair in node.sdfg.all_nodes_recursive())
    for owner, name in lane_private_containers(state, kernel):
        desc = owner.arrays[name]
        if not isinstance(desc, data.Array) or not desc.free_symbols:
            continue
        for owner_state in owner.states():
            for node in owner_state.data_nodes():
                # The writer counts, not the node: a strided map's exit writes into an access node outside it
                if node.data == name and any(edge.src not in striding for edge in owner_state.in_edges(node)):
                    return True
    return False


def reads_outside(sdfg: SDFG, name: str, inner: set[nodes.Node]) -> bool:
    """Whether any node of ``sdfg`` outside ``inner``, or its control flow (spgemm_hash's ``held = table[slot]``),
    reads ``name``."""
    if name in control_flow_reads(sdfg):
        return True
    return any(
        isinstance(node, nodes.AccessNode) and node.data == name and node not in inner and is_read(state, node)
        for state in sdfg.states()
        for node in state.nodes()
    )


def give_blocks_their_containers(state: SDFGState, kernel: nodes.MapEntry, strided) -> list[SDFGState]:
    """Make a lane-private array a strided map fills and later code reads one per block: lifted out of the kernel,
    one slice per kernel iteration (:class:`MoveArrayOutOfKernel`), so the lanes fill the block's copy together and
    the code after them reads it whole. Only a fill in a state of a nested SDFG that nothing else in the state
    touches is lifted; the returned states are the fills, which :func:`fence_with_barriers` fences once the kernel
    is tiled. An array the lift refuses stays lane-private, and the kernel untiled."""
    mover = MoveArrayOutOfKernel()
    private = lane_private_containers(state, kernel)
    fills: list[SDFGState] = []
    for inner_state, entry in strided:
        if inner_state.sdfg is state.sdfg:
            continue
        inner = set(inner_state.scope_subgraph(entry).nodes())
        owner = inner_state.sdfg
        for edge in inner_state.out_edges(inner_state.exit_node(entry)):
            name = edge.data.data
            if edge.data.is_empty() or edge.data.wcr is not None or (owner, name) not in private:
                continue
            desc = owner.arrays[name]
            if not is_move_candidate(desc, mover.register_limit):
                continue
            if not reads_outside(owner, name, inner):
                continue
            touched = [node for node in inner_state.data_nodes() if node.data == name and node not in inner]
            # A reader in the same state waits at the barrier :func:`fence_after` puts behind the strided map
            if any(inner_state.in_degree(node) > 1 for node in touched):
                continue
            try:
                plan = plan_lift(name, owner, (kernel, state), mover.layout == "coalesced")
            except NotImplementedError:
                continue
            if plan is None:
                continue
            desc.storage = dtypes.StorageType.GPU_Global
            move_array(plan)
            dealias.convert_legacy_nested_sdfgs(state.sdfg)
            private.discard((owner, name))
            if inner_state not in fills:
                fills.append(inner_state)
    return fills


def fence_with_barriers(fill: SDFGState) -> None:
    """Barrier states before and after ``fill``: every lane's share is written before any lane reads the block's
    copy, and the reads of a previous trip finish before it is overwritten."""
    parent = fill.parent_graph
    start = parent.start_block is fill
    barrier(parent.add_state_before(fill, f"{fill.label}_lanes_enter", is_start_block=start))
    barrier(parent.add_state_after(fill, f"{fill.label}_lanes_leave"))


def strided_map_is_safe(state: SDFGState, entry: nodes.MapEntry, private: LanePrivate) -> bool:
    """A strided map's outputs survive lane splitting: a lane-private output is one element reduced
    with a known identity (folded across the lanes), or nothing outside the map reads it, and no container
    is both written and reduced."""
    if writes_and_reduces(state, entry):
        return False
    inner = set(state.scope_subgraph(entry).nodes())
    params = set(entry.map.params)
    exit_node = state.exit_node(entry)
    for edge in (*state.out_edges(exit_node), *state.in_edges(exit_node)):
        if edge.data.is_empty():
            continue
        # A shared element one thread folds into over the whole map (OwnerAxesToThreads): lanes would update it at once.
        # OwnerAxesToThreads marks the edges entering the reduced map's exit (and outer exit) non-atomic, leaving the
        # edge leaving the reduced exit marked atomic so it still reads as a reduction.
        if (
            edge.data.wcr_nonatomic
            and edge.data.wcr is not None
            and (state.sdfg, edge.data.data) not in private
            and (edge.data.dynamic or not {str(s) for s in edge.data.subset.free_symbols} & params)
        ):
            return False
    for edge in state.out_edges(exit_node):
        if edge.data.is_empty():
            continue
        if (state.sdfg, edge.data.data) not in private:
            continue
        if edge.data.wcr is not None:
            if required(edge.data.subset).num_elements() != 1:
                return False
            continue
        if reads_outside(state.sdfg, edge.data.data, inner):
            return False
    return True


def updates_shared(node: nodes.Tasklet, state: SDFGState, private: LanePrivate) -> bool:
    """Whether ``node`` writes a shared (not lane-private) container that it, or a node leading to it, reads:
    once per lane is wrong. The read may sit in an earlier tasklet (``s = acc[k] + t; acc[k] = s``)."""
    upstream = nx.ancestors(state._nx, node) | {node}
    # Only an access node or a scope entry hands data on; any other edge carries a write, a sibling kernel's included
    read = {
        edge.data.data
        for edge in state.edges()
        if edge.dst in upstream
        and not edge.data.is_empty()
        and isinstance(edge.src, (nodes.AccessNode, nodes.EntryNode))
    }
    return any(
        edge.data.data in read and (state.sdfg, edge.data.data) not in private
        for edge in state.out_edges(node)
        if not edge.data.is_empty()
    )


def accumulates_outside(state: SDFGState, edges, skipped: set[nodes.Node], private: LanePrivate) -> bool:
    """Whether a write-conflict-resolved edge leaves a node outside the strided maps: every lane would add.
    In canonical form a WCR is ``tasklet -wcr-> MapExit* -wcr-> access node``, so a map exit or a nested SDFG
    only relays the tasklet's write (checked where the tasklet is); any other source accumulates here. An idempotent
    reduction (``max``, ``min``, logical or bitwise ``and``/``or``) is not one: once per lane is once. Nor is a
    lane-private container: each lane folds into its own copy."""
    return any(
        edge.data.wcr is not None
        and edge.src not in skipped
        and not isinstance(edge.src, (nodes.MapExit, nodes.NestedSDFG))
        and (state.sdfg, edge.data.data) not in private
        and operations.detect_reduction_type(edge.data.wcr) not in IDEMPOTENT_REDUCTIONS
        for edge in edges
    )


def lane_zero_blocks(sdfg: SDFG, skipped: set[nodes.Node], private: LanePrivate) -> list | None:
    """The largest control-flow blocks of ``sdfg`` that hold no strided-map node and write shared data: each runs
    whole on lane 0, so a sequential loop over a block's container is one guarded region, not a guard per tasklet.
    ``None`` if code every lane runs reads a symbol or a lane-private container such a block assigns."""
    found = []

    def updates(block) -> bool:
        # A read in one state and the write in a later one is a read-modify-write too: any shared write counts.
        return any(
            isinstance(edge.dst, nodes.AccessNode) and (st.sdfg, edge.dst.data) not in private
            for st in block_states(block)
            for edge in st.edges()
            if not edge.data.is_empty()
        )

    def walk(region) -> None:
        for block in region.nodes():
            if not any(node in skipped for st in block_states(block) for node in st.nodes()):
                if updates(block):
                    found.append(block)
            elif isinstance(block, ConditionalBlock):
                for _, branch in block.branches:
                    walk(branch)
            elif not isinstance(block, SDFGState):
                walk(block)

    walk(sdfg)
    if not found:
        return found
    inside = {st for block in found for st in block_states(block)}
    regions = [block for block in found if not isinstance(block, SDFGState)]
    assigned = {lhs for block in regions for edge in block.all_interstate_edges() for lhs in edge.data.assignments}
    assigned |= {
        region.loop_variable
        for block in regions
        for region in block.all_control_flow_regions()
        if isinstance(region, LoopRegion) and region.loop_variable
    }
    written = {
        edge.data.data
        for st in inside
        for edge in st.edges()
        if not edge.data.is_empty() and isinstance(edge.dst, nodes.AccessNode)
    }
    written = {name for name in written if (sdfg, name) in private}
    for st in sdfg.states():
        if st in inside:
            continue
        if st.free_symbols & assigned:
            return None
        if any(isinstance(node, nodes.AccessNode) and node.data in written for node in st.nodes()):
            return None
    found_edges = {edge for block in regions for edge in block.all_interstate_edges()}
    if any(edge.data.free_symbols & assigned for edge in sdfg.all_interstate_edges() if edge not in found_edges):
        return None
    return found


def run_block_on_lane_zero(block) -> None:
    """Nest ``block`` under ``if (__tid == 0)`` in its region, fenced by barriers every lane reaches."""
    parent = block.parent_graph
    sdfg = block.sdfg
    start = parent.start_block is block
    ins, outs = list(parent.in_edges(block)), list(parent.out_edges(block))
    parent.remove_node(block)
    guard = ConditionalBlock(f"{block.label}_lane_zero", sdfg=sdfg, parent=parent)
    branch = ControlFlowRegion(f"{block.label}_lane_zero_body", sdfg=sdfg)
    branch.add_node(block, is_start_block=True)
    guard.add_branch("__tid == 0", branch)
    parent.add_node(guard, is_start_block=start)
    for edge in ins:
        parent.add_edge(edge.src, guard, edge.data)
    for edge in outs:
        parent.add_edge(guard, edge.dst, edge.data)
    barrier(parent.add_state_before(guard, f"{block.label}_lane_zero_enter", is_start_block=start))
    barrier(parent.add_state_after(guard, f"{block.label}_lane_zero_leave"))
    nested = sdfg
    while nested.parent_nsdfg_node is not None and "__tid" not in nested.symbols:
        nested.add_symbol("__tid", dtypes.int32)
        nested.parent_nsdfg_node.symbol_mapping["__tid"] = "__tid"
        nested = nested.parent_sdfg
    sdfg.reset_cfg_list()


def single_lane_nodes(
    state: SDFGState, kernel: nodes.MapEntry, strided: list[tuple[SDFGState, nodes.MapEntry]]
) -> tuple[list[nodes.Tasklet], list[nodes.Tasklet], list[nodes.Tasklet], list] | None:
    """The tasklets that must run on lane 0 alone for the kernel body to run once per lane, with ``strided``
    split across the lanes, the other tasklets that read what the strided maps wrote, which must wait at a
    barrier for every lane's share, the tasklets that store into what the strided maps write, which every lane must
    have left behind a barrier, and the control-flow blocks that run whole on lane 0
    (:func:`lane_zero_blocks`); ``None`` if no such split is sound."""
    private = lane_private_containers(state, kernel)
    if not strided or not all(strided_map_is_safe(s, entry, private) for s, entry in strided):
        return None
    # Nesting the lane body follows every edge into it back to its source; an ordering edge off the
    # kernel entry has no connector to follow. One that only binds an input-less node to the scope does not order.
    if any(edge.data.is_empty() and state.in_degree(edge.dst) > 1 for edge in state.out_edges(kernel)):
        return None
    skipped: set[nodes.Node] = set()
    for s, entry in strided:
        skipped |= set(s.scope_subgraph(entry).nodes())
    scope = state.scope_subgraph(kernel)
    if accumulates_outside(state, scope.edges(), skipped, private):
        return None
    shared_by_lanes = {
        (st.sdfg, edge.data.data)
        for st, entry in strided
        for edge in st.out_edges(st.exit_node(entry))
        if not edge.data.is_empty() and (st.sdfg, edge.data.data) not in private
    }
    single: list[nodes.Tasklet] = []
    waiting: list[nodes.Tasklet] = []
    storing: list[nodes.Tasklet] = []
    blocks: list = []
    pending = [(state, scope.nodes())]
    while pending:
        current, nodes_in_scope = pending.pop()
        for node in nodes_in_scope:
            if node in skipped:
                continue
            if isinstance(node, nodes.NestedSDFG):
                found = lane_zero_blocks(node.sdfg, skipped, private)
                if found is None:
                    return None
                blocks += found
                on_lane_zero = {st for block in found for st in block_states(block)}
                for inner in node.sdfg.states():
                    if inner in on_lane_zero:
                        continue
                    if accumulates_outside(inner, inner.edges(), skipped, private):
                        return None
                    pending.append((inner, inner.nodes()))
            elif isinstance(node, nodes.LibraryNode):
                return None
            elif isinstance(node, nodes.Tasklet) and updates_shared(node, current, private):
                if any(edge.data.is_empty() for edge in current.all_edges(node)):
                    return None
                single.append(node)
            elif isinstance(node, nodes.Tasklet) and any(
                (current.sdfg, edge.data.data) in shared_by_lanes
                for edge in current.in_edges(node)
                if not edge.data.is_empty()
            ):
                waiting.append(node)
            # A store of every lane into a container the lanes then share (a zero fill ahead of a reduction)
            if (
                isinstance(node, nodes.Tasklet)
                and node not in single
                and any(
                    (current.sdfg, edge.data.data) in shared_by_lanes
                    for edge in current.out_edges(node)
                    if not edge.data.is_empty()
                )
            ):
                storing.append(node)
    return single, waiting, storing, blocks


def barrier(state: SDFGState) -> nodes.Tasklet:
    """A ``__syncthreads()`` tasklet (CUDA and HIP spell it alike)."""
    return state.add_tasklet("lane_barrier", {}, {}, "__syncthreads();", dtypes.Language.CPP, side_effects=True)


def run_on_lane_zero(tasklet: nodes.Tasklet, state: SDFGState) -> None:
    """Nest ``tasklet`` under ``if (__tid == 0)``, fenced by barriers every lane reaches."""
    wrapper = xfh.nest_state_subgraph(state.sdfg, state, SubgraphView(state, [tasklet]), name="lane_zero")
    inner = wrapper.sdfg
    body = inner.start_state
    inner.remove_node(body)
    branch = ControlFlowRegion("lane_zero_body", sdfg=inner)
    branch.add_node(body, is_start_block=True)
    guard = ConditionalBlock("lane_zero_guard", sdfg=inner)
    guard.add_branch("__tid == 0", branch)
    inner.add_node(guard, is_start_block=True)
    inner.add_symbol("__tid", dtypes.int32)
    wrapper.symbol_mapping["__tid"] = "__tid"
    inner.reset_cfg_list()
    before, after = barrier(state), barrier(state)
    for pred in state.predecessors(wrapper):
        state.add_order(pred, before)
    for succ in state.successors(wrapper):
        state.add_order(after, succ)
    state.add_order(before, wrapper)
    state.add_order(wrapper, after)


def fence_after(source: nodes.MapExit | nodes.Tasklet, state: SDFGState, shared: set[str]) -> None:
    """Hold every lane at a barrier once ``source`` stored into ``shared``, a lane-strided map each lane its share
    and a tasklet outside one every lane all of it: what runs next, the same map in the next trip of a loop around it
    included, reads or adds to elements other lanes store."""
    written = [edge.dst for edge in state.out_edges(source) if not edge.data.is_empty() and edge.data.data in shared]
    if not written:
        return
    fence = barrier(state)
    # An ordering edge straight from ``source`` goes around the written nodes: it waits at the fence as well
    later = OrderedSet(succ for node in [source, *written] for succ in state.successors(node))
    for succ in later - OrderedSet(written):
        state.add_order(fence, succ)
    for node in OrderedSet(written):
        state.add_order(node, fence)


def lane_combines(state: SDFGState, exit_node: nodes.MapExit) -> list[nodes.Tasklet]:
    """The tasklets behind the lane-strided map of ``exit_node`` that add each lane's partial to an element the lanes
    share: the writes of the map itself, one step later."""
    partials = [edge.dst for edge in state.out_edges(exit_node) if isinstance(edge.dst, nodes.AccessNode)]
    readers = OrderedSet(edge.dst for partial in partials for edge in state.out_edges(partial))
    return [
        node
        for node in readers
        if isinstance(node, nodes.Tasklet) and any(edge.data.wcr is not None for edge in state.out_edges(node))
    ]


def run_after_barrier(node: nodes.Tasklet, state: SDFGState) -> None:
    """Hold every lane at a barrier before ``node`` reads what the other lanes wrote."""
    fence = barrier(state)
    for pred in state.predecessors(node):
        state.add_order(pred, fence)
    state.add_order(fence, node)


def unroll_small_maps(state: SDFGState, kernel: nodes.MapEntry, resolver: SymbolResolver) -> None:
    """A constant map too small for the lanes runs in each thread, unrolled."""
    for inner_state, inner in xfh.get_internal_scopes(state, kernel, immediate=True):
        if (
            isinstance(inner, nodes.MapEntry)
            and inner.map.schedule == dtypes.ScheduleType.Sequential
            and not symbolic.issymbolic(inner.map.range.num_elements())
            and too_small(inner_state, inner, resolver)
        ):
            inner.map.unroll = True


def folds_one_element(state: SDFGState, inner: nodes.MapEntry) -> bool:
    """Whether every output of ``inner`` is one element it accumulates into."""
    outputs = [edge.data for edge in state.out_edges(state.exit_node(inner)) if not edge.data.is_empty()]
    return bool(outputs) and all(memlet.wcr is not None and memlet.subset.num_elements() == 1 for memlet in outputs)


def terms_before_launch(state: SDFGState, kernel: nodes.MapEntry, owner: SDFGState, inner: nodes.MapEntry) -> Any:
    """The iterations of ``inner``, a map of ``owner`` inside ``kernel``, in symbols ``state`` defines before the
    launch; ``None`` if it varies with the kernel's iterations or the kernel computes it."""
    terms, sdfg = inner.map.range.num_elements(), owner.sdfg
    if owner is not state and any(str(sym) in inner.in_connectors for sym in inner.map.range.free_symbols):
        return None
    while sdfg is not state.sdfg and symbolic.issymbolic(terms):
        if any(assigns_symbol(sdfg, str(sym)) for sym in terms.free_symbols):
            return None
        mapping = {
            str(name): symbolic.pystr_to_symbolic(value)
            for name, value in required(sdfg.parent_nsdfg_node).symbol_mapping.items()
        }
        terms = terms.subs(
            {sym: mapping[str(sym)] for sym in terms.free_symbols if str(sym) in mapping}, simultaneous=True
        )
        sdfg = required(sdfg.parent_sdfg)
    if not symbolic.issymbolic(terms):
        return terms
    known = state.symbols_defined_at(kernel).keys() - set(kernel.map.params)
    return terms if {str(sym) for sym in terms.free_symbols} <= known else None


def block_test(state: SDFGState, kernel: nodes.MapEntry, limits: list[DeviceLimits]) -> bool | str:
    """Whether the lanes of a block may take the inner maps of ``kernel``, or a condition for the run. Inner maps that
    only sum follow :func:`~dace.transformation.passes.gpu_specialization.block_per_sum.block_per_sum`; a sum whose
    length the kernel itself reads (a sparse row) or varies has its own width and stays."""
    strided = strided_maps(state, kernel)
    if not strided or not all(folds_one_element(owner, inner) for owner, inner in strided):
        return True
    if any(bounded_by_memory(owner, inner) for owner, inner in strided):
        return True
    terms = [terms_before_launch(state, kernel, owner, inner) for owner, inner in strided]
    # A kernel the lanes cannot take needs no second version
    if any(extent is None for extent in terms) or single_lane_nodes(state, kernel, strided) is None:
        return True
    facts = SymbolResolver().facts_at(state, kernel)
    # The longest sum decides: the others share its lanes
    tests = [block_per_sum(kernel.map.range.num_elements(), extent, facts, limits) for extent in dict.fromkeys(terms)]
    if True in tests or not any(tests):
        return True in tests
    return " or ".join(f"({test})" for test in tests if test) if len(tests) > 1 else tests[0]


@properties.make_properties
class BlockTileKernels(ppl.Pass):
    """Run each eligible kernel one block per outer iteration, its inner parallel maps across the lanes."""

    CATEGORY: str = "Device Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.States | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Tile every kernel :func:`single_lane_nodes` accepts and :func:`block_test` does not leave to one thread per
        iteration.

        :param sdfg: the offloaded SDFG, in place.
        :param pipeline_results: unused.
        :returns: how many kernels were tiled, or ``None`` if none were.
        """
        limits: list[DeviceLimits] = []  # asked for at the first kernel whose counts need them, once
        kernels: dict[SDFGState, list[nodes.MapEntry]] = {}
        for node, state in sdfg.all_nodes_recursive():
            if isinstance(node, nodes.MapEntry) and is_kernel(state, node):
                kernels.setdefault(state, []).append(node)
        resolver = SymbolResolver()
        for state, found in kernels.items():
            for kernel in found:
                unroll_small_maps(state, kernel, resolver)
        return sum(self.tile_state(sdfg, state, found, limits) for state, found in kernels.items()) or None

    def tile_state(
        self, sdfg: SDFG, state: SDFGState, kernels: list[nodes.MapEntry], limits: list[DeviceLimits]
    ) -> int:
        """Tile ``kernels`` of ``state``, versioned on the counts that choose between a thread and a block per
        iteration where only the run knows them.

        :returns: how many kernels were tiled, both versions counted."""
        tests = {kernel: block_test(state, kernel, limits) for kernel in kernels}
        condition = " and ".join(dict.fromkeys(test for test in tests.values() if isinstance(test, str)))
        versions = [(state, tests)]
        if condition and not proven_by_a_branch(state, condition):
            threads = copy.deepcopy(state)
            # A decided kernel is the same in both versions
            decided = {threads.node(state.node_id(kernel)): test is True for kernel, test in tests.items()}
            version_by_owners(state, threads, condition)
            versions.append((threads, decided))
        return sum(
            self.tile_kernel(sdfg, version, kernel)
            for version, kernel_tests in versions
            for kernel, test in kernel_tests.items()
            if test
        )

    def tile_kernel(self, sdfg: SDFG, state: SDFGState, kernel: nodes.MapEntry) -> bool:
        """Run ``kernel`` one block per iteration, if that is sound (:func:`single_lane_nodes`)."""
        if xfh.gpu_map_has_explicit_threadblocks(state, kernel) or scope_has_dynamic_map(state, kernel):
            return False
        strided = strided_maps(state, kernel)
        # Every inner map the kernel's own threads coalesce: one thread per iteration walks them, untiled
        if not strided and any(
            isinstance(inner, nodes.MapEntry) and coalesced_by_the_kernel(inner_state, kernel, inner)
            for inner_state, inner in xfh.get_internal_scopes(state, kernel, immediate=True)
        ):
            return False
        fills = give_blocks_their_containers(state, kernel, strided)
        if fills_per_lane_buffer(state, kernel, strided):
            return False
        lanes = single_lane_nodes(state, kernel, strided)
        if lanes is None:
            return False
        single, waiting, storing, blocks = lanes
        # The lane counterpart of OpenMP collapse(n): lanes stride the flattened space of a collapsed map.
        collapsed = [(owner, flatten_collapsed_map(owner, inner)) for owner, inner in strided]
        flattened = any(after[1] is not before[1] for after, before in zip(collapsed, strided))
        strided = collapsed
        private = lane_private_containers(state, kernel)
        shared = {
            entry: {
                edge.data.data
                for edge in owner.out_edges(owner.exit_node(entry))
                if not edge.data.is_empty() and (owner.sdfg, edge.data.data) not in private
            }
            for owner, entry in strided
        }
        # A range read from memory is a sparse row, tens of iterations long: a full block would idle most of its
        # lanes, so a row folded into one element takes a warp (Bell and Garland's CSR-vector kernel) and a
        # collapsed ragged map, several axes long, loaded_bound_lanes().
        width = lane_width(strided)
        if flattened and all(bounded_by_memory(owner, inner) for owner, inner in strided):
            width = loaded_bound_lanes()
        elif folds_rows(state, strided):
            width = gpu_warp_size()
        # WarpTiling strides the non-serial maps; the serial pinning re-applies to each lane's loop.
        for owner, inner in strided:
            inner.map.schedule = dtypes.ScheduleType.Default
            inner.specialization_hint = lane_strided_hint(owner, inner, lane_strided(width))
        WarpTiling.apply_to(
            state.sdfg,
            # The block collective at any width: a CPF unit has no dace:: runtime to call warpReduce from.
            options={"warp_size": width, "replicate_maps": False, "block_collective": True},
            verify=False,
            annotate=False,
            mapentry=kernel,
        )
        # Only this kernel changed, and nesting its lane-zero code below takes the memlets around it
        propagation.propagate_memlets_map_scope(state.sdfg, state, kernel)
        # WarpTiling nests the body, so each tasklet is found again by identity.
        fenced = {*single, *waiting, *storing}
        owners = {node: owner for node, owner in sdfg.all_nodes_recursive() if node in fenced}
        for node in single:
            run_on_lane_zero(node, owners[node])
        for node in waiting:
            run_after_barrier(node, owners[node])
        for block in blocks:
            run_block_on_lane_zero(block)
        for fill in fills:
            fence_with_barriers(fill)
        exits = [
            (node, owner)
            for node, owner in sdfg.all_nodes_recursive()
            if isinstance(node, nodes.MapExit) and owner.entry_node(node) in shared
        ]
        updates = [(node, owner, owner.entry_node(node)) for node, owner in exits]
        updates += [(node, owner, owner.entry_node(end)) for end, owner in exits for node in lane_combines(owner, end)]
        for node, owner, entry in updates:
            fence_after(node, owner, shared[entry])
        # What the lanes still write into shared memory: a reduction the block folds is gone
        lanes_write = {
            (owner.sdfg, edge.data.data)
            for node, owner, _ in updates
            for edge in owner.out_edges(node)
            if not edge.data.is_empty()
        }
        for node in storing:
            state_of = owners[node]
            names = {e.data.data for e in state_of.out_edges(node) if (state_of.sdfg, e.data.data) in lanes_write}
            if names:
                # An earlier strided map may still read the element; a store that opens the block has none before it
                if state_of.in_degree(node):
                    run_after_barrier(node, state_of)
                fence_after(node, state_of, names)
        for lane_map in state.scope_children()[kernel]:
            if isinstance(lane_map, nodes.MapEntry) and lane_map.map.schedule == dtypes.ScheduleType.GPU_ThreadBlock:
                lane_map.specialization_hint = BLOCK_TILE_HINT
        # The lane map sizes the block now; a declared block size beside it is a conflict.
        kernel.map.gpu_block_size = None
        return True
