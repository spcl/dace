# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``MegaKernelOptimization``: run each maximal hierarchical linear chain of GPU kernels as one persistent,
cooperative kernel.

Preparation (``GatherKernelStates``) first gathers the kernels of consecutive states into one state. A chain moves into
the body of one ``GPU_Device`` map that launches as many thread blocks as the device holds at once
(``ComputePersistentKernelRange``). In the body, every kernel becomes a grid-stride loop (``grid_stride``) and grid
barriers separate the dependent ones (``InsertGridSyncs``). Where scheduling stages by thread ownership saves barriers,
a stage runs each iteration in the thread that owns the elements it writes instead (``ownership``).
"""

import copy

import sympy
from ordered_set import OrderedSet

from dace import SDFG, SDFGState, dtypes, properties, symbolic
from dace.libraries.standard.nodes import ComputePersistentKernelRange
from dace.libraries.standard.nodes.compute_persistent_kernel_range import NBLK_CONNECTOR
from dace.libraries.standard.nodes.sync import Sync, SyncScope, is_team_barrier, nowait_violations
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.graph import SubgraphView
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, ControlFlowRegion, LoopRegion
from dace.transformation import helpers as xfh
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.interstate import InlineSDFG
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.insert_explicit_copies import InsertExplicitCopies
from dace.transformation.passes.megakernel.discovery import (
    TARGETS,
    MegakernelChain,
    Target,
    bound_symbols,
    find_chains,
    is_kernel,
    is_team_copy,
    kernels_in,
    linear_chain,
    states_in,
)
from dace.transformation.passes.megakernel.gather_kernels import GatherKernelStates
from dace.transformation.passes.megakernel.grid_stride import grid_stride
from dace.transformation.passes.megakernel.grid_sync import InsertGridSyncs
from dace.transformation.passes.megakernel.ownership import own_stride
from dace.transformation.passes.remove_views import RemoveViews

#: The thread index of the megakernel map, and the number of its threads, inside the body
THREAD_INDEX = "__mk_tid"
THREAD_COUNT = "__mk_nthreads"


def nested_blocks(blocks: list[ControlFlowBlock]) -> list[ControlFlowBlock]:
    """``blocks`` and every block inside them, conditional branches included."""
    inner = [
        b
        for block in blocks
        if isinstance(block, (ControlFlowRegion, ConditionalBlock))
        for b in block.all_control_flow_blocks()
    ]
    return blocks + inner


def assigned_symbols(chain: MegakernelChain) -> set[str]:
    """The symbols ``chain`` assigns: on the edges between its blocks, and the loop variables and assignments inside
    them (conditional branches included)."""
    between = [e for b in chain.blocks[:-1] for e in chain.region.out_edges(b)]
    names = set().union(*(e.data.assignments.keys() for e in between))
    for block in chain.blocks:
        if isinstance(block, ControlFlowRegion):
            names |= bound_symbols(block)
        elif isinstance(block, ConditionalBlock):
            names = names.union(*(bound_symbols(branch) for cond, branch in block.branches))
    return names


def used_outside_chain(chain: MegakernelChain) -> set[str]:
    """The names that blocks and interstate edges outside ``chain`` use; a region outside counts only its own
    conditions."""
    inside = set(nested_blocks(chain.blocks))
    names = set()
    for block in chain.region.sdfg.all_control_flow_blocks():
        if block not in inside:
            names |= block.used_symbols(all_symbols=True, with_contents=isinstance(block, SDFGState))
    for edge in chain.region.sdfg.all_interstate_edges():
        if edge.src not in inside or edge.dst not in inside:
            names |= edge.data.read_symbols()
    return names


def keep_shared_memory_outside(host: SDFGState, node: nodes.NestedSDFG, target: Target) -> None:
    """Allocates in the parent of ``node`` the transients its stages share: a GPU kernel cannot allocate global
    memory, and every thread of a CPU team would allocate its own copy. Containers only one kernel's scope uses
    stay inside."""
    sdfg, body = host.sdfg, node.sdfg
    between_stages = {n.data for state in body.states() for n in state.data_nodes() if state.entry_node(n) is None}
    for name, desc in list(body.arrays.items()):
        if desc.transient and desc.storage == dtypes.StorageType.GPU_Global and name not in between_stages:
            # Only map scopes touch it: data of one iteration, which hoisted would be one buffer all threads race on
            desc.storage = dtypes.StorageType.Register
            continue
        stage_shared = name in between_stages and target.shares(desc, scoped=False)
        if desc.transient and (stage_shared or desc.storage == dtypes.StorageType.GPU_Global):
            sdfg.add_datadesc(name, copy.deepcopy(desc))
            desc.transient = False
            node.add_out_connector(name)
            host.add_edge(node, name, host.add_write(name), None, Memlet.from_array(name, desc))


def nest_chain(chain: MegakernelChain, target: Target) -> tuple[SDFGState, nodes.NestedSDFG] | None:
    """Moves the blocks of ``chain`` into a nested SDFG, which global memory and the symbols the code after it reads
    stay outside of.

    :return: The state calling the nested SDFG and its node, or ``None`` (nothing changed) when code outside the chain
             reads a symbol the chain assigns: a kernel cannot hand it out.
    """
    # Leading blocks without kernels that assign what code outside reads (bounds computed in a conditional) stay on
    # the host, which passes the values in
    while assigned_symbols(chain) & used_outside_chain(chain) and not kernels_in(chain.blocks[0], target):
        chain.blocks.pop(0)
    region, blocks = chain.region, chain.blocks
    sdfg = region.sdfg
    if assigned_symbols(chain) & used_outside_chain(chain):
        return None
    if len(blocks) == 1 and isinstance(blocks[0], SDFGState):
        host = blocks[0]
        node = xfh.nest_state_subgraph(sdfg, host, SubgraphView(host, host.nodes()))
    else:
        host = xfh.nest_sdfg_subgraph(sdfg, SubgraphView(region, blocks))
        node = next(n for n in host.nodes() if isinstance(n, nodes.NestedSDFG))
    keep_shared_memory_outside(host, node, target)
    return host, node


def launch_cooperatively(host: SDFGState, node: nodes.NestedSDFG, handle: str, block_size: int) -> str:
    """Wraps ``node`` into a ``GPU_Device`` map of ``block_size``-thread blocks, sized by a
    ``ComputePersistentKernelRange`` in a state before ``host``.

    :return: The symbol holding the block count.
    """
    region, sdfg = host.parent_graph, host.sdfg
    nblk = f"__{handle}_nblk"
    nblk_data, _ = sdfg.add_scalar(f"{nblk}_value", dtypes.int32, transient=True, find_new_name=True)
    sdfg.add_symbol(nblk, dtypes.int32)
    size = region.add_state_before(host, f"{handle}_size", is_start_block=region.start_block is host)
    sizing = ComputePersistentKernelRange(f"{handle}_size", kernel_handle=handle)
    size.add_node(sizing)
    size.add_edge(sizing, NBLK_CONNECTOR, size.add_write(nblk_data), None, Memlet(f"{nblk_data}[0]"))
    region.out_edges(size)[0].data.assignments[nblk] = nblk_data

    # The kernel map's label is the handle the sizing names
    entry, exit_ = host.add_map(
        handle, {THREAD_INDEX: f"0:{nblk}*{block_size}"}, schedule=dtypes.ScheduleType.GPU_Device
    )
    entry.map.gpu_block_size = [block_size, 1, 1]
    for sym in (THREAD_INDEX, THREAD_COUNT):
        node.sdfg.add_symbol(sym, dtypes.int64)
    node.symbol_mapping[THREAD_INDEX] = THREAD_INDEX
    node.symbol_mapping[THREAD_COUNT] = f"{nblk} * {block_size}"
    wrap(host, node, entry, exit_)
    return nblk


def launch_team(host: SDFGState, node: nodes.NestedSDFG, handle: str, num_threads: int) -> None:
    """Wraps ``node`` into a ``CPU_Persistent`` map: one OpenMP team (``omp parallel``) runs every stage. The map's
    parameter is the thread index; its range is not read. The team has ``num_threads`` threads, or OpenMP's default
    for 0; every thread reads the team size into ``THREAD_COUNT`` when the body starts."""
    entry, exit_ = host.add_map(handle, {THREAD_INDEX: "0:1"}, schedule=dtypes.ScheduleType.CPU_Persistent)
    entry.map.omp_num_threads = num_threads
    body = node.sdfg
    body.add_symbol(THREAD_INDEX, dtypes.int64)
    node.symbol_mapping[THREAD_INDEX] = THREAD_INDEX
    # Every thread reads its own copy: no barrier orders it
    size = body.add_scalar(
        "__mk_team_size", dtypes.int64, transient=True, storage=dtypes.StorageType.CPU_ThreadLocal, find_new_name=True
    )[0]
    state = body.add_state_before(body.start_block, f"{handle}_team_size", is_start_block=True)
    tasklet = state.add_tasklet(
        "team_size",
        {},
        {"size"},
        "size = omp_get_num_threads();",
        language=dtypes.Language.CPP,
        code_global="#include <omp.h>",
    )
    state.add_edge(tasklet, "size", state.add_write(size), None, Memlet(f"{size}[0]"))
    body.out_edges(state)[0].data.assignments[THREAD_COUNT] = size
    wrap(host, node, entry, exit_)


def map_only_used_symbols(node: nodes.NestedSDFG) -> None:
    """Drops the symbols ``node`` and the nests inside it map but do not read, innermost first. Lowering decides which
    symbols a body reads: a work-shared team never reads its thread index."""
    for state in node.sdfg.states():
        for inner in state.nodes():
            if isinstance(inner, nodes.NestedSDFG):
                map_only_used_symbols(inner)
    # What ``NestedSDFG.validate`` counts as used: what the body reads, and the shapes of its connector descriptors
    used = node.sdfg.used_symbols(all_symbols=False)
    for conn in (*node.in_connectors, *node.out_connectors):
        used |= {str(s) for s in node.sdfg.arrays[conn].free_symbols}
    for name in [name for name in node.symbol_mapping if name not in used]:
        del node.symbol_mapping[name]
        if name in node.sdfg.symbols:
            node.sdfg.remove_symbol(name)


def wrap(host: SDFGState, node: nodes.NestedSDFG, entry: nodes.MapEntry, exit_: nodes.MapExit) -> None:
    """Routes the connectors of ``node`` through the map ``entry`` / ``exit_``."""
    for edge in host.in_edges(node):
        host.remove_edge(edge)
        host.add_memlet_path(edge.src, entry, node, dst_conn=edge.dst_conn, memlet=edge.data)
    for edge in host.out_edges(node):
        host.remove_edge(edge)
        host.add_memlet_path(node, exit_, edge.dst, src_conn=edge.src_conn, memlet=edge.data)
    if host.in_degree(node) == 0:
        host.add_nedge(entry, node, Memlet())
    if host.out_degree(node) == 0:
        host.add_nedge(node, exit_, Memlet())


def copies_to_maps(body: SDFG, target: Target) -> None:
    """Lifts every top-level copy edge of the team ``body`` to a copy node and expands each to an inlined kernel map,
    which ``lower_body`` work-shares like any other. Any other top-level library node would run in full in every
    thread: it is refused."""
    InsertExplicitCopies(only=lambda state, edge: state.sdfg is body and state.entry_node(edge.src) is None).apply_pass(
        body, {}
    )
    expanded = False
    for state in body.states():
        for node in [n for n in state.nodes() if isinstance(n, nodes.LibraryNode) and state.entry_node(n) is None]:
            if not is_team_copy(node, state, target):
                raise NotImplementedError(
                    f"Library node '{node.label}' ({type(node).__name__}) in state '{state.label}' would run in every "
                    "thread of the team: expand it to a map before MegaKernelOptimization"
                )
            if any(e.data.subset.num_elements_exact() == 1 for e in state.in_edges(node)):
                raise NotImplementedError(
                    f"Copy '{node.label}' in state '{state.label}' moves one element, which no map work-shares: "
                    "lower it to a tasklet before MegaKernelOptimization"
                )
            before = OrderedSet(state.nodes())
            node.expand(state, "MappedTasklet")
            (inner,) = [n for n in state.nodes() if n not in before and isinstance(n, nodes.NestedSDFG)]
            for inner_state in inner.sdfg.states():
                for entry in [n for n in inner_state.nodes() if isinstance(n, nodes.MapEntry)]:
                    # The team encloses the copy, which the expansion reads as a re-entered (sequential) transfer
                    if entry.map.schedule not in (dtypes.ScheduleType.Default, dtypes.ScheduleType.Sequential):
                        raise NotImplementedError(
                            f"Copy '{node.label}' expands to a {entry.map.schedule.name} map, which the team does not "
                            "work-share"
                        )
                    entry.map.schedule = target.kernel_schedule
            InlineSDFG.apply_to(body, verify=False, save=False, nested_sdfg=inner)
            expanded = True
    if expanded:
        RemoveViews().apply_pass(body, {})  # The expansions leave views of the copied subsets


def order_in_state_work(body: SDFG) -> None:
    """In a team ``body`` with explicit barriers, where no worksharing loop keeps its own barrier, puts a barrier
    between a loop and the later work of its stage that races with it (a copy after the loop,
    :func:`~dace.libraries.standard.nodes.sync.nowait_violations`)."""
    if not any(is_team_barrier(n) for state in body.states() for n in state.nodes()):
        return
    for state in body.states():
        barriers: dict[nodes.MapEntry, Sync] = {}
        ordered: OrderedSet[tuple[nodes.MapEntry, nodes.Node]] = OrderedSet()
        for entry, later, *reason in nowait_violations(state):
            if entry not in barriers:
                barriers[entry] = Sync(f"{entry.map.label}_done", scope=SyncScope.GRID)
                state.add_nedge(state.exit_node(entry), barriers[entry], Memlet())
            if (entry, later) not in ordered:
                ordered.add((entry, later))
                state.add_nedge(barriers[entry], later, Memlet())


@properties.make_properties
@transformation.explicit_cf_compatible
class MegaKernelOptimization(ppl.Pass):
    """Fuses the kernels of every maximal hierarchical linear chain in ``region`` (default: the whole SDFG) into one
    persistent kernel: on the GPU, a cooperative grid-stride kernel; on the CPU, one OpenMP team whose stages are
    ``omp for nowait`` loops. Both separate dependent stages with grid barriers.

    ``small_symbols`` names the symbols whose extents are too short to spread over the GPU grid: a map dimension
    whose extent names only them stays a loop in every thread. The pass reads no symbol facts of the SDFG.
    """

    CATEGORY: str = "Optimization Preparation"

    small_symbols = properties.SetProperty(
        element_type=str, default=set(), desc="Symbols whose extents stay a loop in every thread"
    )
    block_size = properties.Property(dtype=int, default=256, desc="Threads per block of a GPU megakernel")
    device = properties.EnumProperty(
        dtype=dtypes.DeviceType, default=dtypes.DeviceType.GPU, desc="The device whose kernels are fused"
    )
    num_threads = properties.Property(dtype=int, default=0, desc="Threads of a CPU team; 0 is OpenMP's default")
    sync_all = properties.Property(dtype=bool, default=True, desc="Grid barrier between every two stages")

    def __init__(
        self,
        region: ControlFlowRegion | None = None,
        small_symbols: set[str] | None = None,
        device: dtypes.DeviceType = dtypes.DeviceType.GPU,
    ) -> None:
        super().__init__()
        self._region = region
        self.small_symbols = set(small_symbols or ())
        self.device = device

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict) -> list[MegakernelChain] | None:
        """:return: The chains fused into a megakernel each."""
        target = TARGETS[self.device]
        GatherKernelStates(self.device).apply_pass(sdfg, {})
        fused = []
        for chain in find_chains(self._region if self._region is not None else sdfg, sdfg, target):
            if self.fuse_chain(sdfg, chain, target, f"{chain.region.sdfg.name}_megakernel_{len(fused)}") is not None:
                fused.append(chain)
        return fused or None

    def fuse_chain(
        self, sdfg: SDFG, chain: MegakernelChain, target: Target, handle: str
    ) -> tuple[SDFGState, str | None] | None:
        """Runs ``chain`` as one megakernel named ``handle``.

        :return: The state launching it and, on the GPU, the symbol holding its block count; ``None`` when the chain
                 cannot be nested (nothing changed).
        """
        nested = nest_chain(chain, target)
        if nested is None:
            return None
        host, node = nested
        node.sdfg.name = f"{handle}_body"
        nblk = None
        if self.device == dtypes.DeviceType.GPU:
            nblk = launch_cooperatively(host, node, handle, self.block_size)
        else:
            launch_team(host, node, handle, self.num_threads)
        self.lower_body(node.sdfg, target)
        map_only_used_symbols(node)
        return host, nblk

    def lower_body(self, body: SDFG, target: Target) -> None:
        if target.copies_become_maps:
            copies_to_maps(body, target)
        syncs = InsertGridSyncs(self.device, self.sync_all, small_symbols=self.small_symbols)
        syncs.apply_pass(body, {})
        plan = syncs.plan
        gpu = self.device == dtypes.DeviceType.GPU
        if plan is not None and plan.owners:
            # GPU: neighboring threads take neighboring iterations (coalesced). CPU: every thread one contiguous block
            # of the fastest key dimension (no false sharing)
            block = 1 if gpu else symbolic.int_ceil(plan.extent(), symbolic.pystr_to_symbolic(THREAD_COUNT))
        for state in body.states():
            for entry in [n for n in state.nodes() if is_kernel(n, state, target)]:
                if plan is not None and state in plan.owners:
                    own_stride(body, state, entry, plan.owners[state], plan, THREAD_INDEX, THREAD_COUNT, block)
                elif gpu:
                    grid_stride(body, state, entry, THREAD_INDEX, THREAD_COUNT, self.small_symbols)
                else:  # Work-shared by the team, which the stage's barrier (if any) waits for
                    entry.map.omp_schedule = dtypes.OMPScheduleType.Static
        if not gpu:
            order_in_state_work(body)


def loop_chains(chains: list[MegakernelChain]) -> list[MegakernelChain]:
    """The sequential loops among the blocks of ``chains`` that hold kernels, each as a chain of its own."""
    return [
        MegakernelChain(chain.region, [block], list(chain.kernels))
        for chain in chains
        for block in chain.blocks
        if isinstance(block, LoopRegion) and block.loop_variable
    ]


def iteration_space(entry: nodes.MapEntry) -> sympy.Expr:
    return sympy.Mul(*[symbolic.pystr_to_symbolic(n) for n in entry.map.range.size()])


def loop_free_bound(work: sympy.Expr, loop: LoopRegion) -> sympy.Expr | None:
    """An upper bound of ``work`` over every iteration of ``loop`` that does not name the loop variable, or ``None``.
    Work affine in the variable takes its largest value at an end of the range."""
    var = symbolic.pystr_to_symbolic(loop.loop_variable)
    if var not in work.free_symbols:
        return work
    if not work.is_polynomial(var) or sympy.degree(work, var) > 1:
        return None
    begin, end = loop_range(loop)
    if begin is None:
        return None
    return sympy.Max(work.subs(var, begin), work.subs(var, end))


def loop_range(loop: LoopRegion) -> tuple:
    begin, end = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop)
    if begin is None or end is None:
        return None, None
    return begin, end


def launch_bound(blocks: list[ControlFlowBlock], target) -> sympy.Expr | None:
    """The largest iteration space any kernel of ``blocks`` runs at once, free of the variables of the loops among
    them, or ``None`` when no such bound is known."""
    bounds = []
    for block in blocks:
        inner = [] if isinstance(block, SDFGState) else block.all_control_flow_regions(recursive=True)
        loops = [r for r in [block, *inner] if is_loop(r)]
        for kernel in kernels_in(block, target):
            work: sympy.Expr | None = iteration_space(kernel)
            for loop in loops:
                work = None if work is None else loop_free_bound(work, loop)
            bounds.append(work)
    if not bounds or any(b is None for b in bounds):
        return None
    return sympy.Max(*bounds)


def is_loop(block: ControlFlowBlock) -> bool:
    return isinstance(block, LoopRegion) and bool(block.loop_variable)


def per_launch_copy(chain: MegakernelChain) -> tuple[ControlFlowBlock, dict]:
    """The blocks of ``chain`` as they launch their kernels today (one block, or a region running them in order), with
    the descriptors of the containers they access: fusing moves their transients into the megakernel, and the copy
    still needs its own."""
    copies = [copy.deepcopy(block) for block in chain.blocks]
    if len(copies) == 1:
        fallback: ControlFlowBlock = copies[0]
    else:
        fallback = ControlFlowRegion(f"{chain.blocks[0].label}_run", sdfg=chain.region.sdfg)
        fallback.add_node(copies[0], is_start_block=True)
        for i, (before, after) in enumerate(zip(chain.blocks, chain.blocks[1:])):
            (edge,) = chain.region.edges_between(before, after)
            fallback.add_edge(copies[i], copies[i + 1], copy.deepcopy(edge.data))
    accessed = {node.data for block in copies for state in states_in(block) for node in state.data_nodes()}
    arrays = chain.region.sdfg.arrays
    return fallback, {name: copy.deepcopy(desc) for name, desc in arrays.items() if name in accessed}


def guard_with_fallback(host: SDFGState, fallback: ControlFlowBlock, fits: str) -> None:
    """Replaces ``host`` (the state launching the megakernel) by a conditional: ``host`` when ``fits`` holds, the
    original per-launch ``fallback`` otherwise."""
    region: ControlFlowRegion = host.parent_graph
    guard = ConditionalBlock(f"{host.label}_fits")
    region.add_node(guard, is_start_block=region.start_block is host)
    for edge in region.in_edges(host):
        region.add_edge(edge.src, guard, edge.data)
    for edge in region.out_edges(host):
        region.add_edge(guard, edge.dst, edge.data)
    region.remove_node(host)
    persistent = ControlFlowRegion(f"{host.label}_persistent", sdfg=region.sdfg)
    persistent.add_node(host, is_start_block=True)
    per_launch = ControlFlowRegion(f"{host.label}_per_launch", sdfg=region.sdfg)
    per_launch.add_node(fallback, is_start_block=True)
    guard.add_branch(CodeBlock(fits), persistent)
    guard.add_branch(None, per_launch)


@properties.make_properties
@transformation.explicit_cf_compatible
class MegakernelLoops(ppl.Pass):
    """Runs every sequential loop of kernels as one persistent kernel (module docstring); or, given ``blocks``, the one
    run of consecutive blocks they name."""

    CATEGORY: str = "Optimization Preparation"

    block_size = properties.Property(dtype=int, default=256, desc="Threads per block of a GPU megakernel")
    device = properties.EnumProperty(
        dtype=dtypes.DeviceType, default=dtypes.DeviceType.GPU, desc="The device whose kernel loops are fused"
    )
    blocks = properties.SetProperty(
        element_type=str,
        default=set(),
        desc="Labels of consecutive blocks (states of kernels, loops) to run as one persistent kernel; empty runs every "
        "loop of kernels as one each",
    )

    def __init__(self, device: dtypes.DeviceType = dtypes.DeviceType.GPU, blocks: set[str] | None = None) -> None:
        super().__init__()
        self.device = device
        self.blocks = set(blocks or ())

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict) -> int | None:
        target = TARGETS[self.device]
        if self.blocks:
            return self.fuse_named(sdfg, target)
        # Cheapest structural check first: no sequential loop holds a kernel, nothing to do
        if not any(is_loop(r) and kernels_in(r, target) for r in sdfg.all_control_flow_regions(recursive=True)):
            return None
        GatherKernelStates(self.device).apply_pass(sdfg, {})
        fused = 0
        for chain in loop_chains(find_chains(sdfg, sdfg, target)):
            fused += self.fuse(sdfg, chain, target, f"{chain.region.sdfg.name}_loop_megakernel_{fused}")
        return fused or None

    def fuse_named(self, sdfg: SDFG, target) -> int | None:
        """Fuses the run of blocks :attr:`blocks` names, or nothing. Blocks of one region must follow one another
        there; that is decided before gathering, which changes the SDFG, and their run moves into a region of its own,
        so gathering fuses its states only with each other. Blocks of different regions (a schedule may nest each
        loop on its own) are decided after gathering: they must lie in one chain whose run from the first to the last holds
        every named kernel and no other. Gathering inlines, wraps and renames blocks, so they are found by guid."""
        named = [b for b in sdfg.all_control_flow_blocks(recursive=True) if b.label in self.blocks]
        if {b.label for b in named} != self.blocks:
            return None
        kernels = {n.guid for b in named for n, holder in b.all_nodes_recursive() if isinstance(n, nodes.MapEntry)}
        marks = {b.guid for b in named} | kernels
        region = named[0].parent_graph
        if all(b.parent_graph is region for b in named):
            if not consecutive(named):
                return None
            marks |= guids_in(wrapped(named))
        GatherKernelStates(self.device).apply_pass(sdfg, {})
        for chain in find_chains(sdfg, sdfg, target):
            held = [i for i, block in enumerate(chain.blocks) if marks & guids_in(block)]
            if not held:
                continue
            run = chain.blocks[held[0] : held[-1] + 1]
            found = {k.guid for block in run for k in kernels_in(block, target)}
            # blocks between the named ones may only be host glue (inlining leaves empty states): no kernel
            if not kernels <= marks_of(run) or found - kernels:
                return None
            fused = self.fuse(
                sdfg,
                MegakernelChain(chain.region, run, [k for b in run for k in kernels_in(b, target)]),
                target,
                f"{chain.region.sdfg.name}_run_megakernel",
            )
            return fused or None
        return None

    def fuse(self, sdfg: SDFG, chain: MegakernelChain, target, handle: str) -> int:
        """Runs ``chain`` as one persistent kernel, on the GPU behind a test that its largest kernel fits the resident
        threads, with the per-launch blocks as the fallback. 1 when fused, else 0 (nothing changed)."""
        gpu = self.device == dtypes.DeviceType.GPU
        bound = launch_bound(chain.blocks, target) if gpu else None
        if gpu and bound is None:
            return 0
        fallback, descriptors = per_launch_copy(chain) if gpu else (None, {})
        region_sdfg = chain.region.sdfg
        mk = MegaKernelOptimization(device=self.device)
        mk.block_size = self.block_size
        fused_chain = mk.fuse_chain(sdfg, chain, target, handle)
        if fused_chain is None:
            return 0
        host, nblk = fused_chain
        if gpu:
            for name, desc in descriptors.items():
                if name not in region_sdfg.arrays:
                    region_sdfg.add_datadesc(name, desc)
            guard_with_fallback(host, fallback, f"({symbolic.symstr(bound)}) <= {nblk} * {self.block_size}")
        return 1


def wrapped(blocks: list[ControlFlowBlock]) -> ControlFlowRegion:
    """The consecutive ``blocks`` moved, in their order, into a new region that takes their place."""
    region = blocks[0].parent_graph
    order = linear_chain(region) or blocks
    run = sorted(blocks, key=order.index)
    inner = ControlFlowRegion(f"{run[0].label}_run", sdfg=region.sdfg)
    region.add_node(inner, is_start_block=region.start_block is run[0])
    for edge in region.in_edges(run[0]):
        region.add_edge(edge.src, inner, edge.data)
    for edge in region.out_edges(run[-1]):
        region.add_edge(inner, edge.dst, edge.data)
    between = [region.edges_between(a, b)[0].data for a, b in zip(run, run[1:])]
    for block in run:
        region.remove_node(block)
    inner.add_node(run[0], is_start_block=True)
    for (before, after), data in zip(zip(run, run[1:]), between):
        inner.add_node(after)
        inner.add_edge(before, after, data)
    return inner


def consecutive(blocks: list[ControlFlowBlock]) -> bool:
    """Whether ``blocks`` follow one another, unconditionally, in one region."""
    region = blocks[0].parent_graph
    if any(b.parent_graph is not region for b in blocks):
        return False
    order = linear_chain(region)
    if order is None or any(b not in order for b in blocks):
        return len(blocks) == 1
    held = sorted(order.index(b) for b in blocks)
    return held == list(range(held[0], held[0] + len(blocks)))


def marks_of(run: list[ControlFlowBlock]) -> set[str]:
    """The guids of every block and kernel map entry in ``run``."""
    return set().union(*(guids_in(block) for block in run))


def guids_in(block: ControlFlowBlock) -> set[str]:
    """The guids of ``block``, of the blocks inside it and of its kernels' map entries."""
    regions = [] if isinstance(block, SDFGState) else block.all_control_flow_blocks(recursive=True)
    return (
        {block.guid}
        | {b.guid for b in regions}
        | {n.guid for n, holder in block.all_nodes_recursive() if isinstance(n, nodes.MapEntry)}
    )
