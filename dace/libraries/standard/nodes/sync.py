# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``Sync``: a barrier among the threads of a warp, a thread block or a whole grid of a GPU kernel, or of an OpenMP
team, or a host wait for a GPU stream or the whole device."""

import copy
import enum
from collections.abc import Callable, Iterable

from ordered_set import OrderedSet

import dace
from dace import dtypes, library, nodes, properties, subsets, symbolic
from dace.codegen.common import get_gpu_backend
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.validation import InvalidSDFGError
from dace.transformation.transformation import ExpandTransformation


class SyncScope(enum.Enum):
    """Which threads a :class:`Sync` waits for."""

    #: The (``mask`` selected) threads of a warp, ``__syncwarp``
    WARP = "warp"
    #: The threads of a thread block (CTA), ``__syncthreads``
    BLOCK = "block"
    #: Every thread of the grid, which a cooperative launch keeps resident
    GRID = "grid"
    #: The host waits for the work of each stream connected to a connector that starts with :data:`STREAM_CONNECTOR`,
    #: or of the default stream (``nullptr``) when none is, as a kernel without a stream launches on it
    STREAM = "stream"
    #: The host waits for all work of the device
    DEVICE = "device"


#: The in-connector of a stream barrier on one stream, and the prefix of each in-connector of one on several streams
STREAM_CONNECTOR = "__stream"
#: The type of :data:`STREAM_CONNECTOR`
GPU_STREAM = dtypes.gpuStream_t


def sync_code(scope: SyncScope, backend: str, mask: str | None = None, stream: str = "nullptr") -> str:
    """The code of a barrier of ``scope`` for the ``cuda`` or ``hip`` backend.

    :param scope: The threads that wait for each other.
    :param backend: The GPU backend.
    :param mask: The lanes of a warp barrier, or ``None`` for the whole warp.
    :param stream: The stream a stream barrier waits for.
    """
    if scope == SyncScope.STREAM:
        return f"DACE_GPU_CHECK({backend}StreamSynchronize({stream}));"
    if scope == SyncScope.DEVICE:
        return f"DACE_GPU_CHECK({backend}DeviceSynchronize());"
    if scope == SyncScope.BLOCK:
        return "__syncthreads();"
    if scope == SyncScope.GRID:
        return "cooperative_groups::this_grid().sync();"
    if scope == SyncScope.WARP:
        if backend == "hip":
            # A wavefront runs in lockstep, so a barrier of any lanes orders the memory accesses of the wavefront
            return (
                '__builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");\n'
                "__builtin_amdgcn_wave_barrier();\n"
                '__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");'
            )
        else:
            return f"__syncwarp({mask});" if mask is not None else "__syncwarp();"
    raise ValueError(f"Sync {scope.value}: unknown scope for backend {backend}")


@library.node
class Sync(nodes.LibraryNode):
    """A barrier among the threads of a warp, a thread block or the grid of a GPU kernel, or a host wait for a GPU
    stream or the whole device.

    The node orders what runs before and after it through the edges of its state or, as the only node of its state,
    through the control flow. Only a stream barrier takes connectors: one per stream, named :data:`STREAM_CONNECTOR`
    or starting with it, typed :data:`GPU_STREAM`, which the pass wiring the streams adds; without them, the barrier
    waits for the default stream.
    """

    implementations = {}
    default_implementation = "Auto"

    scope = properties.EnumProperty(dtype=SyncScope, default=SyncScope.BLOCK, desc="Which threads wait for each other.")
    mask = properties.Property(
        dtype=str, allow_none=True, default=None, desc="The lanes of a warp barrier (CUDA), or None for the whole warp."
    )

    def __init__(self, name: str, *, scope: SyncScope = SyncScope.BLOCK, mask: str | None = None, **kwargs):
        super().__init__(name, **kwargs)
        self.scope = scope
        self.mask = mask

    def has_side_effects(self, sdfg) -> bool:
        return True

    def validate(self, sdfg: dace.SDFG, state: dace.SDFGState) -> None:
        if self.mask is not None and self.scope != SyncScope.WARP:
            raise ValueError(f"Sync {self.name}: only a warp barrier takes a mask")
        takes_streams = self.scope == SyncScope.STREAM
        if self.out_connectors or not all(takes_streams and c.startswith(STREAM_CONNECTOR) for c in self.in_connectors):
            expected = f"{STREAM_CONNECTOR}*" if takes_streams else "{}"
            raise ValueError(f"Sync {self.name}: a {self.scope.value} barrier takes the in-connectors {expected}")


def _expand(node: Sync, state: dace.SDFGState, backend: str) -> nodes.Tasklet:
    streams = sorted({e.dst_conn for e in state.in_edges(node) if e.dst_conn is not None}) or ["nullptr"]
    tasklet = nodes.Tasklet(
        node.name,
        code="\n".join(sync_code(node.scope, backend, node.mask, stream) for stream in streams),
        language=dace.Language.CPP,
        side_effects=True,
    )
    # Without edges to take over, the expansion would not add the tasklet to the state
    state.add_node(tasklet)
    return tasklet


@library.register_expansion(Sync, "CUDA")
class ExpandCUDA(ExpandTransformation):
    environments = []

    @staticmethod
    def expansion(node: Sync, parent_state: dace.SDFGState, parent_sdfg: dace.SDFG) -> nodes.Tasklet:
        return _expand(node, parent_state, "cuda")


@library.register_expansion(Sync, "HIP")
class ExpandHIP(ExpandTransformation):
    environments = []

    @staticmethod
    def expansion(node: Sync, parent_state: dace.SDFGState, parent_sdfg: dace.SDFG) -> nodes.Tasklet:
        return _expand(node, parent_state, "hip")


@library.register_expansion(Sync, "Auto")
class ExpandAuto(ExpandTransformation):
    """The OpenMP expansion for a barrier in a CPU team (``CPU_Persistent``), else that of the configured GPU
    backend."""

    environments = []

    @staticmethod
    def expansion(node: Sync, parent_state: dace.SDFGState, parent_sdfg: dace.SDFG) -> nodes.Tasklet:
        in_team = enclosing_cpu_parallel_schedule(parent_sdfg, parent_state, node) == dtypes.ScheduleType.CPU_Persistent
        if in_team and not is_devicelevel_gpu(parent_sdfg, parent_state, node):
            return ExpandOpenMP.delegate(node, parent_state, parent_sdfg)
        return _expand(node, parent_state, get_gpu_backend())


def is_grid_barrier(node: nodes.Node) -> bool:
    """Whether ``node`` is a grid :class:`Sync` or its GPU expansion, which code generation sees."""
    if isinstance(node, Sync):
        return node.scope == SyncScope.GRID
    return (
        isinstance(node, nodes.Tasklet)
        and node.language == dtypes.Language.CPP
        and node.code.as_string.strip() == sync_code(SyncScope.GRID, "cuda")
    )


def has_grid_sync(state: dace.SDFGState, kernel: nodes.MapEntry) -> bool:
    """Whether the GPU kernel ``kernel`` of ``state`` holds a grid barrier (:func:`is_grid_barrier`), across nested
    SDFGs. Such a kernel launches cooperatively, its producer placed every barrier, and its grid is final."""
    for node in state.scope_subgraph(kernel, include_entry=False, include_exit=False).nodes():
        if is_grid_barrier(node):
            return True
        if isinstance(node, nodes.NestedSDFG) and any(
            is_grid_barrier(n) for n, parent in node.sdfg.all_nodes_recursive()
        ):
            return True
    return False


def enclosing_kernel(
    sdfg: dace.SDFG, state: dace.SDFGState, node: nodes.Node
) -> tuple[dace.SDFGState, nodes.MapEntry] | None:
    """The innermost ``GPU_Device`` map around ``node`` across nested SDFGs, with its state; ``None`` on the host."""
    while True:
        scope = state.entry_node(node)
        while scope is not None:
            if scope.map.schedule == dtypes.ScheduleType.GPU_Device:
                return state, scope
            scope = state.entry_node(scope)
        if sdfg.parent_nsdfg_node is None:
            return None
        sdfg, state, node = sdfg.parent_sdfg, sdfg.parent, sdfg.parent_nsdfg_node


def in_grid_synchronized_kernel(sdfg: dace.SDFG, state: dace.SDFGState, node: nodes.Node) -> bool:
    """Whether the kernel around ``node`` (:func:`enclosing_kernel`) holds a grid :class:`Sync`."""
    kernel = enclosing_kernel(sdfg, state, node)
    return kernel is not None and has_grid_sync(*kernel)


def enclosing_cpu_parallel_schedule(
    sdfg: dace.SDFG, state: dace.SDFGState, node: nodes.Node
) -> dtypes.ScheduleType | None:
    """The schedule of the innermost ``CPU_Multicore`` or ``CPU_Persistent`` map around ``node``, across nested
    SDFGs; ``None`` when one thread runs it."""
    parallel = (dtypes.ScheduleType.CPU_Multicore, dtypes.ScheduleType.CPU_Persistent)
    while True:
        scopes = state.scope_dict()
        scope = scopes[node]
        while scope is not None:
            if scope.schedule in parallel:
                return scope.schedule
            scope = scopes[scope]
        if sdfg.parent_nsdfg_node is None:
            return None
        sdfg, state, node = sdfg.parent_sdfg, sdfg.parent, sdfg.parent_nsdfg_node


#: The code of the OpenMP expansion of a team barrier
OMP_BARRIER = "#pragma omp barrier"


def is_team_barrier(node: nodes.Node) -> bool:
    """Whether ``node`` is a block or grid :class:`Sync`, or the OpenMP barrier it expands to in a CPU team."""
    if isinstance(node, Sync):
        return node.scope in (SyncScope.BLOCK, SyncScope.GRID)
    return (
        isinstance(node, nodes.Tasklet)
        and node.language == dtypes.Language.CPP
        and node.code.as_string.strip() == OMP_BARRIER
    )


def enclosing_team(
    sdfg: dace.SDFG, state: dace.SDFGState, node: nodes.Node
) -> tuple[dace.SDFGState, nodes.MapEntry] | None:
    """The innermost ``CPU_Persistent`` map around ``node`` across nested SDFGs, with its state; ``None`` outside one."""
    while True:
        scope = state.entry_node(node)
        while scope is not None:
            if scope.map.schedule == dtypes.ScheduleType.CPU_Persistent:
                return state, scope
            scope = state.entry_node(scope)
        if sdfg.parent_nsdfg_node is None:
            return None
        sdfg, state, node = sdfg.parent_sdfg, sdfg.parent, sdfg.parent_nsdfg_node


def team_bodies(state: dace.SDFGState, team: nodes.MapEntry) -> list[dace.SDFG]:
    """The nested SDFGs the ``CPU_Persistent`` region ``team`` runs, and every SDFG nested in them."""
    return [
        sd
        for node in state.scope_subgraph(team, include_entry=False, include_exit=False).nodes()
        if isinstance(node, nodes.NestedSDFG)
        for sd in node.sdfg.all_sdfgs_recursive()
    ]


def has_explicit_barriers(state: dace.SDFGState, team: nodes.MapEntry) -> bool:
    """Whether the ``CPU_Persistent`` region ``team`` holds a team barrier (:func:`is_team_barrier`): its producer then
    placed every barrier, and each worksharing loop in it ends without its implicit one (``nowait``)."""
    scope = state.scope_subgraph(team, include_entry=False, include_exit=False)
    return any(is_team_barrier(n) for n in scope.nodes()) or any(
        is_team_barrier(n) for sd in team_bodies(state, team) for st in sd.states() for n in st.nodes()
    )


def omp_nowait(sdfg: dace.SDFG, state: dace.SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether the worksharing loop ``entry`` (a ``CPU_Multicore`` map) ends without its implicit barrier: it runs in a
    ``CPU_Persistent`` region with explicit barriers (:func:`has_explicit_barriers`)."""
    team = enclosing_team(sdfg, state, entry)
    return team is not None and has_explicit_barriers(*team)


def is_worksharing(state: dace.SDFGState, node: nodes.Node) -> bool:
    """Whether ``node`` is a top-level ``CPU_Multicore`` map of a state in a ``CPU_Persistent`` region's body."""
    return (
        isinstance(node, nodes.MapEntry)
        and node.map.schedule == dtypes.ScheduleType.CPU_Multicore
        and state.entry_node(node) is None
    )


def reached(start: nodes.Node, step: Callable[[nodes.Node], Iterable[nodes.Node]]) -> OrderedSet:
    """Every node ``step`` leads to from ``start``, transitively."""
    seen = OrderedSet()
    pending = [start]
    while pending:
        for neighbour in step(pending.pop()):
            if neighbour not in seen:
                seen.add(neighbour)
                pending.append(neighbour)
    return seen


def top_level_access(state: dace.SDFGState, node: nodes.Node) -> tuple[OrderedSet[str], OrderedSet[str]]:
    """The containers top-level work ``node`` (a map by its entry) reads and writes."""
    last = state.exit_node(node) if isinstance(node, nodes.EntryNode) else node
    reads = OrderedSet(e.data.data for e in state.in_edges(node) if not e.data.is_empty())
    writes = OrderedSet(e.data.data for e in state.out_edges(last) if not e.data.is_empty())
    return reads, writes


#: Operators whose atomic updates of one element give the same value in every order.
COMMUTATIVE_FOLDS = (
    dtypes.ReductionType.Sum,
    dtypes.ReductionType.Product,
    dtypes.ReductionType.Min,
    dtypes.ReductionType.Max,
    dtypes.ReductionType.Logical_And,
    dtypes.ReductionType.Logical_Or,
    dtypes.ReductionType.Logical_Xor,
    dtypes.ReductionType.Bitwise_And,
    dtypes.ReductionType.Bitwise_Or,
    dtypes.ReductionType.Bitwise_Xor,
)


def atomic_fold(state: dace.SDFGState, node: nodes.Node, name: str) -> dtypes.ReductionType | None:
    """The one commutative operator (:data:`COMMUTATIVE_FOLDS`) top-level work ``node`` (a map by its entry) folds
    into ``name``, every update an atomic in the generated code, or ``None`` where it reads ``name`` or writes it in any
    other way."""
    reads, _ = top_level_access(state, node)
    if name in reads:
        return None
    last = state.exit_node(node) if isinstance(node, nodes.EntryNode) else node
    operators = OrderedSet()
    if not atomic_updates(state, [e for e in state.out_edges(last) if e.data.data == name], operators):
        return None
    return operators[0] if len(operators) == 1 and operators[0] in COMMUTATIVE_FOLDS else None


def atomic_updates(state: dace.SDFGState, edges: list, operators: OrderedSet) -> bool:
    """Whether every write at the leaves of the memlet trees of ``edges``, through nested SDFGs, is one the code
    generator emits as an atomic; their operators are added to ``operators``."""
    # Imported here: the code generator imports the libraries
    from dace.codegen.targets.cpp import is_write_conflicted
    from dace.frontend.operations import detect_reduction_type

    for edge in edges:
        for leaf in state.memlet_tree(edge).leaves():
            if isinstance(leaf.src, nodes.NestedSDFG):
                for inner in leaf.src.sdfg.states():
                    writes = [e for n in inner.data_nodes() if n.data == leaf.src_conn for e in inner.in_edges(n)]
                    if not atomic_updates(inner, writes, operators):
                        return False
            elif leaf.data.wcr is None or not is_write_conflicted(state, leaf):
                return False
            else:
                operators.add(detect_reduction_type(leaf.data.wcr))
    return True


def distance_zero_refusal(
    state: dace.SDFGState,
    entry: nodes.MapEntry,
    later: nodes.Node,
    name: str,
    later_state: dace.SDFGState | None = None,
) -> str | None:
    """Why ``later`` may touch ``name`` before every thread finished the worksharing loop ``entry``, or ``None``: both
    are static worksharing loops over the same range, each touching ``name`` at one element, the same one at the same
    iteration. OpenMP then gives a thread the same iterations of both. ``later`` is in ``later_state``, ``state`` by
    default."""
    later_state = later_state or state
    if not is_worksharing(later_state, later):
        return f"{later.label} is no worksharing loop over the same iterations"
    first, then = entry.map, later.map
    static = dtypes.OMPScheduleType.Static
    if any(m.schedule != dtypes.ScheduleType.CPU_Multicore or m.schedule.schedule != static for m in (first, then)):
        return "a thread takes the same iterations of both only under static schedules"
    if len(first.params) != len(then.params) or str(first.range) != str(then.range):
        return f"{then.label} runs other iterations than {first.label}"
    renamed = {
        symbolic.pystr_to_symbolic(theirs): symbolic.pystr_to_symbolic(ours)
        for theirs, ours in zip(then.params, first.params, strict=True)
    }
    edges = [*state.out_edges(entry), *state.in_edges(state.exit_node(entry))]
    ours = OrderedSet(str(e.data.subset) for e in edges if e.data.data == name)
    theirs = OrderedSet()
    for edge in [*later_state.out_edges(later), *later_state.in_edges(later_state.exit_node(later))]:
        if edge.data.data == name:
            subset = copy.deepcopy(edge.data.subset)
            subset.replace(renamed)
            theirs.add(str(subset))
    if len(ours) != 1 or theirs != ours:
        return f"{then.label} touches {name}{list(theirs)}, {first.label} touches {name}{list(ours)}: not distance zero"
    subset = next(e.data.subset for e in edges if e.data.data == name)
    shared = [p for p, size in zip(first.params, first.range.size()) if size != 1 and not pins(subset, p, first.params)]
    if shared:
        return f"{name}{list(ours)} is the same element for other iterations of {shared} of {first.label}"
    return None


def pins(subset: subsets.Subset, param: str, params: list[str]) -> bool:
    """Whether ``subset`` differs from one iteration of ``param`` to the next: an index of it is one element,
    ``param`` plus a term free of ``params``."""
    for begin, end, _ in subset.ndrange():
        index = symbolic.pystr_to_symbolic(begin)
        own = [s for s in index.free_symbols if str(s) == param]
        if begin == end and own and not {str(s) for s in symbolic.simplify(index - own[0]).free_symbols} & set(params):
            return True
    return False


#: Lifetimes of a buffer every thread of a team shares; any other transient of a team body is each thread's own.
SHARED_LIFETIMES = (
    dtypes.AllocationLifetime.Persistent,
    dtypes.AllocationLifetime.Global,
    dtypes.AllocationLifetime.External,
)


def thread_local(sdfg: dace.SDFG, name: str) -> bool:
    """Whether ``name``, a container of ``sdfg``, which a team runs, is allocated by each thread of the team: a
    transient of no shared lifetime (a copy per thread, its row bounds)."""
    desc = sdfg.arrays[name]
    return desc.transient and desc.lifetime not in SHARED_LIFETIMES


def nowait_violations(state: dace.SDFGState) -> list[tuple[nodes.MapEntry, nodes.Node, str, str]]:
    """``(loop, later, container, why)`` for each worksharing loop of ``state`` (a state of a ``CPU_Persistent``
    region with explicit barriers, so the loop ends without its implicit one) and top-level work ``later`` that can
    run after it with no team barrier between them, sharing ``container`` (``later`` reads what the loop writes, or
    writes what it reads or writes) at another element than the same iteration touched, unless both only fold into it
    with atomics of one operator. A container each thread
    allocates for itself (:func:`thread_local`) races with nothing."""
    found = []
    for entry in [n for n in state.nodes() if is_worksharing(state, n)]:
        reads, writes = top_level_access(state, entry)
        exit_ = state.exit_node(entry)
        before = reached(entry, state.predecessors)
        ordered = OrderedSet(
            n for b in reached(exit_, state.successors) if is_team_barrier(b) for n in reached(b, state.successors)
        )
        for later in state.nodes():
            if (
                later is entry
                or later in before
                or later in ordered
                or state.entry_node(later) is not None
                or isinstance(later, (nodes.AccessNode, nodes.ExitNode))
                or is_team_barrier(later)
            ):
                continue
            their_reads, their_writes = top_level_access(state, later)
            shared = (writes & (their_reads | their_writes)) | (reads & their_writes)
            for name in sorted(n for n in shared if not thread_local(state.sdfg, n)):
                # Atomic updates of one operator commute, so they need no order between them
                operator = atomic_fold(state, entry, name)
                if operator is not None and operator == atomic_fold(state, later, name):
                    continue
                why = distance_zero_refusal(state, entry, later, name)
                if why is not None:
                    found.append((entry, later, name, why))
    return found


def cross_state_violations(sdfg: dace.SDFG) -> list[tuple[str, str, str, str]]:
    """``(loop, later, container, why)`` where a worksharing loop of ``sdfg``, run by a team with explicit barriers, ends
    its state with no barrier behind it and a later state or an inter-state edge, reached with no barrier in between,
    shares ``container`` with it, by the rule of :func:`nowait_violations`.

    A loop left open at the end of a nested SDFG of the team body is not followed into the outer state.
    """
    from dace.sdfg.utils import inline_control_flow_regions  # Avoid import loop

    # The copy below is for a loop with no barrier behind it in its state; without one there is nothing to follow
    if all(
        any(is_team_barrier(n) for n in reached(state.exit_node(entry), state.successors))
        for state in sdfg.states()
        for entry in state.nodes()
        if is_worksharing(state, entry)
    ):
        return []
    flat = copy.deepcopy(sdfg)
    inline_control_flow_regions(flat)
    found = OrderedSet()
    for state in flat.states():
        for entry in [n for n in state.nodes() if is_worksharing(state, n)]:
            if any(is_team_barrier(n) for n in reached(state.exit_node(entry), state.successors)):
                continue
            reads, writes = top_level_access(state, entry)
            iterates = {str(s) for s in entry.map.range.free_symbols}
            for edge in [*state.out_edges(entry), *state.in_edges(state.exit_node(entry))]:
                if not edge.data.is_empty():
                    iterates |= {str(s) for s in edge.data.subset.free_symbols}
            # Each entry: an inter-state edge to follow, and whether a symbol the loop names changed on the way
            pending = [(edge, False) for edge in flat.out_edges(state)]
            seen = set()
            while pending:
                edge, moved = pending.pop()
                if (edge, moved) in seen:
                    continue
                seen.add((edge, moved))
                for name in sorted(writes & OrderedSet(str(s) for s in edge.data.free_symbols)):
                    if name in flat.arrays and not thread_local(flat, name):
                        found.add((entry.map.label, f"{edge.src.label} -> {edge.dst.label}", name, "read on an edge"))
                moved = moved or bool(iterates & set(edge.data.assignments))
                after = edge.dst
                barriers = [n for n in after.nodes() if is_team_barrier(n)]
                ordered = OrderedSet(n for b in barriers for n in reached(b, after.successors))
                for later in after.nodes():
                    if (
                        later in ordered
                        or after.entry_node(later) is not None
                        or isinstance(later, (nodes.AccessNode, nodes.ExitNode))
                        or is_team_barrier(later)
                    ):
                        continue
                    their_reads, their_writes = top_level_access(after, later)
                    shared = (writes & (their_reads | their_writes)) | (reads & their_writes)
                    for name in sorted(n for n in shared if not thread_local(flat, n)):
                        operator = atomic_fold(state, entry, name)
                        if operator is not None and operator == atomic_fold(after, later, name):
                            continue
                        why = distance_zero_refusal(state, entry, later, name, after)
                        if why is None and moved:
                            why = f"a symbol of {entry.map.label} changes in between"
                        if why is not None:
                            found.add((entry.map.label, later.label, name, why))
                if not barriers:
                    pending.extend((next_edge, moved) for next_edge in flat.out_edges(after))
    return list(found)


def validate_explicit_barriers(state: dace.SDFGState, team: nodes.MapEntry) -> None:
    """Refuses a ``CPU_Persistent`` region with explicit barriers in which a worksharing loop, which then ends without
    its implicit barrier, races with later work of its state (:func:`nowait_violations`).

    :raises InvalidSDFGError: naming the loop and the later work.
    """
    if not has_explicit_barriers(state, team):
        return
    for sd in team_bodies(state, team):
        for st in sd.states():
            for entry, later, name, why in nowait_violations(st):
                raise InvalidSDFGError(
                    f"Worksharing loop {entry.map.label} ends without its barrier in the CPU_Persistent region "
                    f"{team.map.label}, whose producer placed every barrier, but {later.label} after it in state "
                    f"{st.label} shares {name} with no barrier between them: {why}",
                    st.parent_graph,
                    st.block_id,
                )
        for loop, later, name, why in cross_state_violations(sd):
            raise InvalidSDFGError(
                f"Worksharing loop {loop} ends without its barrier in the CPU_Persistent region {team.map.label}, "
                f"whose producer placed every barrier, but {later} after it shares {name} with no barrier between "
                f"them: {why}",
                sd,
                None,
            )


@library.register_expansion(Sync, "OpenMP")
class ExpandOpenMP(ExpandTransformation):
    """``#pragma omp barrier`` for the team of the enclosing ``CPU_Persistent`` region (an ``omp parallel``), whether
    the barrier names the block or the grid. A warp is one thread on a CPU and one thread waits for nobody, so both
    need no statement; a worksharing ``omp for`` (``CPU_Multicore``) cannot hold a barrier."""

    environments = []

    @staticmethod
    def expansion(node: Sync, parent_state: dace.SDFGState, parent_sdfg: dace.SDFG) -> nodes.Tasklet:
        if node.scope in (SyncScope.STREAM, SyncScope.DEVICE):
            raise ValueError(f"{node.label}: a {node.scope.value} wait has no OpenMP lowering")
        if is_devicelevel_gpu(parent_sdfg, parent_state, node):
            raise ValueError(f"{node.label}: the OpenMP barrier cannot run in a GPU kernel")
        schedule = enclosing_cpu_parallel_schedule(parent_sdfg, parent_state, node)
        if schedule == dtypes.ScheduleType.CPU_Multicore:
            raise ValueError(f"{node.label}: an OpenMP barrier cannot be inside a worksharing (CPU_Multicore) map")
        code = ""
        if schedule == dtypes.ScheduleType.CPU_Persistent and node.scope != SyncScope.WARP:
            code = OMP_BARRIER
        return nodes.Tasklet(node.label, {}, {}, code, language=dace.Language.CPP, side_effects=True)
