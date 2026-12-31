# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Trade an anti-dependence snapshot for a per-chunk seam buffer, on CPU only.

:class:`~dace.transformation.passes.break_anti_dependence.BreakAntiDependence` leaves
the device-neutral canonical form of a read-ahead WAR loop::

    snap[W] = arr[W]                       # one copy of the window the loop reads
    parallel map i in [lo, hi]: arr[i] = f(snap[i + 1], ...)

Every iteration is independent, so it offloads to a GPU unchanged. On a CPU it costs
two extra streams: the snapshot is read and written once more than the sweep needs.
For ``arr[i] = arr[i+1] + b[i]`` that is 5N of traffic where the sequential loop moves
3N, and it measures 0.52x of the plain sequential loop at N = 589824 on 8 threads.

The CPU rewrite keeps the loop parallel but restores the 3N traffic: run contiguous
CHUNKS in parallel and each chunk's own iterations in order. Sequential order inside a
chunk already satisfies a read-AHEAD dependence -- iteration ``i`` reads ``arr[i+1]``,
which only iteration ``i+1`` overwrites, and that runs later -- so only the read that
crosses into the next chunk needs the original value. That is ONE element per chunk, so
the buffer is indexed by CHUNK rather than by array index and holds ``nchunks + 1``
elements instead of the whole window::

    seam[0 : nchunks] = arr[lo+1 : hi : C]   # chunk k's first element, gathered
    seam[nchunks]     = arr[hi+1]            # the final read, on no chunk boundary
    parallel map i in [lo, lo]:                        arr[i] = f(seam[0], ...)
    parallel map t:  sequential map i in [t, e(t)-1]:  arr[i] = f(arr[i+1], ...)
    parallel map t:  map i in [e(t), e(t)]:            arr[i] = f(seam[k(t) + 1], ...)

with ``e(t) = min(t + C - 1, hi)`` the last index of chunk ``t`` and ``k(t)`` its index.
Chunk ``k`` reads across into chunk ``k+1``'s first element, uniformly slot ``k + 1`` --
the last chunk included, whose read lands on ``arr[hi+1]`` in the final slot. Both the
copy and the buffer drop from ``hi - lo`` elements to ``(hi - lo) / C + 1``. A chunk's seam
iterations run right behind its sweep, in one map: they touch the chunk's own cells and the seam
only, so no barrier separates the two.

This is a DEVICE SPECIALIZATION, not a canonical form: sequential-within-chunk is a CPU
scheduling decision (one thread per chunk, per-chunk ordering), and it does not offload.
It runs in the CPU lowering band and never matches a GPU-scheduled map, which keeps the
snapshot form.

A read-ahead offset ``D >= 1`` generalizes this: the last ``D`` iterations of a chunk read
the first ``D`` cells of the next one, so the seam holds a ROW of ``D`` cells per chunk,
gathered by one parallel map, and the chunk size is at least ``D`` so a full chunk's row
never reaches past its neighbour. ``D`` may be a symbol: ``BreakAntiDependence`` snapshots a
symbolic read-ahead only behind its ``D >= 0`` entry trap, and ``D = 0`` leaves every seam row
empty. A negative read displacement runs the in-chunk sweep backwards and buffers lower-boundary cells instead
(``s112`` and the symbolic item weight in SciComp ``subset_sum``). A stepped map whose read displacement equals its
step needs only one boundary iteration per chunk (``s116``). A map stepping by one free symbol ``s`` (``s175``) is
versioned ``if (s == 1)`` chunked ``else`` snapshot (:meth:`ChunkAntiDependence.unit_stride_version`). Pure data
movement either way -- no arithmetic is reassociated, so the result is bit-identical.
"""

import copy
from typing import Any

import sympy
from ordered_set import OrderedSet

from dace import Memlet, data, dtypes, properties, subsets, symbolic
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.optionals import required
from dace.sdfg import SDFG, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import SubgraphView
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.state import ConditionalBlock, SDFGState, SymbolResolver
from dace.sdfg.symbol_scopes import widen_mapped_symbols
from dace.symbolic import as_basic, as_expr
from dace.transformation import helpers
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow.map_for_loop import MapToForLoop
from dace.transformation.dataflow.tiling import MapTiling
from dace.transformation.passes import contract_facts
from dace.transformation.passes.analysis.loop_analysis import enclosing_loops
from dace.transformation.passes.cpu_specialization.supply_num_threads import DTYPE as NUM_THREADS_DTYPE
from dace.transformation.passes.loop_specialization import label_arms, version_block
from dace.transformation.passes.scope_write_through import copy_map_input

#: The label suffix of the conditional that versions a symbolic-stride map on unit stride.
UNIT_STRIDE_SUFFIX = "_unit_stride"

#: Schedules that lower through the CPU path. A GPU-scheduled map never matches.
_CPU_SCHEDULES = (
    dtypes.ScheduleType.Default,
    dtypes.ScheduleType.CPU_Multicore,
    dtypes.ScheduleType.CPU_Persistent,
    dtypes.ScheduleType.Sequential,
)


#: The class line of the in-chunk sweep, which reads the live array ahead of its own writes: the counter ``{i}``, the
#: array, the read-ahead distance and the seam buffer, in the names the rendering gives them.
CHUNK_SWEEP_HINT = (
    "sequential -- in order within a chunk: iteration {i} reads {arr}[{i} + {offset}] before iteration {i} + {offset} "
    "overwrites it (write after read); the chunks run in parallel, and the last {offset} iteration(s) of each chunk "
    "run after its others, reading the next chunk's first cells from {seam}, copied before any chunk starts"
)

CHUNK_REVERSE_SWEEP_HINT = (
    "sequential -- in reverse order within a chunk: iteration {i} reads {arr}[{i} - {offset}] before iteration "
    "{i} - {offset} overwrites it (write after read); the chunks run in parallel, and the first {offset} "
    "iteration(s) of each chunk run after its others, reading the previous chunk's last cells from {seam}, copied before "
    "any chunk starts"
)


def _min(a, b):
    """``min(a, b)`` built through DaCe's parser, not raw sympy."""
    return symbolic.pystr_to_symbolic(f"Min({symbolic.symstr(a)}, {symbolic.symstr(b)})")


def _diff(a, b):
    """``a - b`` with both sides reparsed, so equally-named symbols cancel."""
    return symbolic.simplify(symbolic.pystr_to_symbolic(f"({a}) - ({b})"))


def _exact(bound):
    """The exact expression of a tiled range bound.

    ``StripMining`` (under ``MapTiling``) writes range bounds as :class:`~dace.symbolic.SymExpr`
    pairs (exact, over-approximated). Reusing one verbatim in a fresh range leaves a ``SymExpr``
    where downstream symbol replacement (``TrivialMapElimination`` on the single-iteration seam
    map) sympifies the substitution value and fails. The seam index must be the exact chunk end,
    so take ``.expr``.
    """
    return bound.expr if isinstance(bound, symbolic.SymExpr) else bound


def declare_num_threads(sdfg: SDFG) -> None:
    """Declare ``__dace_num_threads`` on the SDFG that allocates a seam sized on it."""
    name = symbolic.NUM_THREADS_SYMBOL
    if sdfg.symbols.get(name) == NUM_THREADS_DTYPE:
        return
    if name in sdfg.symbols:
        sdfg.symbol_repo.set_type(name, NUM_THREADS_DTYPE)
    else:
        sdfg.add_symbol(name, NUM_THREADS_DTYPE)


def copy_source(state: SDFGState, edge) -> tuple[nodes.Node, Any] | None:
    """``(source access node, its edge into the copy)`` when ``edge`` leaves a copy library node, as the canonical form
    keeps a copy, or a one-dimensional copy map (:func:`~dace.transformation.passes.scope_write_through.copy_map_input`),
    as specialization expands it; else ``None``. The chunked rewrite reads the snapshot window off the outer memlets."""
    if edge.data.wcr is not None:
        return None
    if isinstance(edge.src, CopyLibraryNode):
        feeds = [e for e in state.in_edges(edge.src) if e.dst_conn == CopyLibraryNode.INPUT_CONNECTOR_NAME]
        return (feeds[0].src, feeds[0]) if len(feeds) == 1 else None
    if not isinstance(edge.src, nodes.MapExit) or len(state.entry_node(edge.src).map.params) != 1:
        return None
    feed = copy_map_input(state, edge.src)
    return None if feed is None else (feed.src, feed)


def copy_scope(state: SDFGState, edge) -> list[nodes.Node]:
    """The nodes that carry out the copy ``edge`` leaves: a library node, a whole map, or none for a plain edge."""
    if isinstance(edge.src, nodes.MapExit):
        return list(state.scope_subgraph(state.entry_node(edge.src)).nodes())
    return [edge.src] if isinstance(edge.src, CopyLibraryNode) else []


def clone_contents(src: SDFGState, dst: SDFGState, sdfg: SDFG) -> dict[nodes.Node, nodes.Node]:
    """Copy every node and edge of ``src`` into the empty state ``dst``, privatizing the temporaries.

    The node list is deepcopied as ONE object so a MapEntry and its MapExit keep sharing
    the single ``Map`` they describe; deepcopying node by node would hand them two.

    A transient every access to which sits INSIDE the map scope is one instance per iteration --
    the privatized WCR accumulators, the split-statement temporaries. Sharing its name across the
    clones would leave one descriptor serving three different map scopes, and codegen declares such
    a transient in the scope it meets first: the prologue's loop body then declares it and the chunk
    body and the seam iterations reference a name that is not in scope there (``s212``, ``'...' was
    not declared in this scope``). So each clone gets its own descriptor. The seam buffer and the
    arrays the map reads are entered from the state's top level, not from inside the scope, and stay
    shared -- being read by all three states is what they are for.
    """
    src_nodes = src.nodes()
    scope_local = {}
    for node in src_nodes:
        if isinstance(node, nodes.AccessNode):
            scope_local[node.data] = scope_local.get(node.data, True) and src.entry_node(node) is not None
    private = {
        name: sdfg.add_datadesc(name, copy.deepcopy(sdfg.arrays[name]), find_new_name=True)
        for name, only_inside in scope_local.items()
        if only_inside and sdfg.arrays[name].transient
    }

    clones = copy.deepcopy(src_nodes)
    mapping = dict(zip(src_nodes, clones))
    for n in clones:
        if isinstance(n, nodes.AccessNode) and n.data in private:
            n.data = private[n.data]
        dst.add_node(n)
    for e in src.edges():
        memlet = copy.deepcopy(e.data)
        if memlet is not None and memlet.data in private:
            memlet.data = private[memlet.data]
        dst.add_edge(mapping[e.src], e.src_conn, mapping[e.dst], e.dst_conn, memlet)
    return mapping


def run_behind_sweep(
    state: SDFGState, sweep: nodes.MapEntry, later: SDFGState, boundary: nodes.MapEntry, label: str
) -> None:
    """Move the body of the chunk map ``boundary``, all ``later`` holds, behind the body of the chunk map ``sweep`` in
    ``state``: one map over the chunks whose body is a nested SDFG of two states. Bodies that reduce, whose map exit
    carries the reduction, or that hold a container other code shares keep a map each."""
    assert sweep.map.params == boundary.map.params and sweep.map.range == boundary.map.range
    sdfg = state.sdfg
    scopes = ((state, sweep), (later, boundary))
    crossing = [e for s, entry in scopes for e in [*s.out_edges(entry), *s.in_edges(s.exit_node(entry))]]
    if any(e.data.wcr is not None for e in crossing):
        return
    bodies = [s.scope_subgraph(entry, include_entry=False, include_exit=False) for s, entry in scopes]
    own = OrderedSet(n.data for body in bodies for n in body.nodes() if isinstance(n, nodes.AccessNode))
    if any(
        node.data in own and (not sdfg.arrays[node.data].transient or block.entry_node(node) is None)
        for block in sdfg.states()
        for node in block.data_nodes()
    ):
        return
    inner = SDFG(label)
    first = inner.add_state("sweep", is_start_block=True)
    blocks = (first, inner.add_state_after(first, "boundary"))
    symbols = SymbolResolver().defined_at(state, state.out_edges(sweep)[0].dst)
    # Before the descriptors, which would declare them with the default type
    for size in sorted({str(s) for name in own for s in sdfg.arrays[name].free_symbols}):
        inner.add_symbol(size, symbols[size])
    for name in own:
        inner.add_datadesc(name, copy.deepcopy(sdfg.arrays[name]))
    reads: dict[str, list[Memlet]] = {}
    writes: dict[str, list[Memlet]] = {}
    for (source, entry), body, target in zip(scopes, bodies, blocks):
        body_nodes, body_edges = list(body.nodes()), list(body.edges())
        incoming = [(e, source.memlet_path(e)[0]) for e in source.out_edges(entry) if not e.data.is_empty()]
        outgoing = [
            (e, source.memlet_path(e)[-1]) for e in source.in_edges(source.exit_node(entry)) if not e.data.is_empty()
        ]
        source.remove_nodes_from(body_nodes)
        for node in body_nodes:
            target.add_node(node)
        for e in body_edges:
            target.add_edge(e.src, e.src_conn, e.dst, e.dst_conn, e.data)
        for e, outside in incoming:
            target.add_edge(target.add_read(outside.src.data), None, e.dst, e.dst_conn, e.data)
            reads.setdefault(outside.src.data, []).append(outside.data)
        for e, outside in outgoing:
            target.add_edge(e.src, e.src_conn, target.add_write(outside.dst.data), None, e.data)
            writes.setdefault(outside.dst.data, []).append(outside.data)
    for name in dict.fromkeys([*reads, *writes]):
        desc = copy.deepcopy(sdfg.arrays[name])
        desc.transient = False
        for size in sorted(str(s) for s in desc.free_symbols):
            if size not in inner.symbols:
                inner.add_symbol(size, symbols[size])
        inner.add_datadesc(name, desc)
    for name in inner.free_symbols:
        if name not in inner.symbols:
            inner.add_symbol(name, symbols[name])

    leave = state.exit_node(sweep)
    for connected in (sweep, leave):
        for e in state.all_edges(connected):
            state.remove_edge(e)
        for conn in [*connected.in_connectors]:
            connected.remove_in_connector(conn)
        for conn in [*connected.out_connectors]:
            connected.remove_out_connector(conn)
    for node in state.data_nodes():
        if state.degree(node) == 0:
            state.remove_node(node)
    call = state.add_nested_sdfg(
        inner, OrderedSet(reads), OrderedSet(writes), symbol_mapping={name: name for name in inner.free_symbols}
    )
    for name, memlets in reads.items():
        sweep.add_in_connector(f"IN_{name}")
        sweep.add_out_connector(f"OUT_{name}")
        state.add_edge(state.add_read(name), None, sweep, f"IN_{name}", united(memlets, sdfg))
        state.add_edge(sweep, f"OUT_{name}", call, name, Memlet.from_array(name, sdfg.arrays[name]))
    if not reads:
        state.add_nedge(sweep, call, Memlet())
    for name, memlets in writes.items():
        leave.add_in_connector(f"IN_{name}")
        leave.add_out_connector(f"OUT_{name}")
        state.add_edge(call, name, leave, f"IN_{name}", Memlet.from_array(name, sdfg.arrays[name]))
        state.add_edge(leave, f"OUT_{name}", state.add_write(name), None, united(memlets, sdfg))

    region = state.parent_graph
    for e in region.out_edges(later):
        region.add_edge(state, e.dst, e.data)
    region.remove_node(later)
    accessed = {node.data for block in sdfg.states() for node in block.data_nodes()}
    for name in own:
        if name not in accessed:
            sdfg.remove_data(name)
    sdfg.reset_cfg_list()


def united(memlets: list[Memlet], sdfg: SDFG) -> Memlet:
    """One memlet for what ``memlets``, all of one container, name."""
    name = memlets[0].data
    subset = memlets[0].subset
    for other in memlets[1:]:
        subset = subset if subset is None else subsets.union(subset, other.subset, sdfg.facts())
    return Memlet.from_array(name, sdfg.arrays[name]) if subset is None else Memlet(data=name, subset=subset)


@properties.make_properties
class ChunkAntiDependence(ppl.Pass):
    """Rewrite a CPU snapshot-broken read-ahead map into parallel chunks with seam buffers."""

    CATEGORY: str = "Device Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self):
        return set()

    def _copy_before(self, state: SDFGState, snap: str) -> tuple | None:
        """``(state, edge)`` of the snapshot copy in the one state before ``state``, else None.

        A symbolic read-ahead snapshot shares its state with the ``D >= 0`` trap of ``BreakAntiDependence``, which
        keeps state fusion from moving the copy next to the map.
        """
        parent = state.parent_graph
        preds = parent.in_edges(state)
        if len(preds) != 1 or not preds[0].data.is_unconditional() or preds[0].data.assignments:
            return None
        pred = preds[0].src
        if not isinstance(pred, SDFGState):
            return None
        writes = [n for n in pred.data_nodes() if n.data == snap]
        if len(writes) != 1 or pred.out_degree(writes[0]) != 0 or pred.in_degree(writes[0]) != 1:
            return None
        return pred, pred.in_edges(writes[0])[0]

    def _snapshot_copy(self, state: SDFGState, snap_node: nodes.AccessNode) -> tuple | None:
        """``(state, edge)`` of the copy that fills ``snap_node``: in its own state, else in the one before."""
        in_edges = state.in_edges(snap_node)
        if not in_edges:
            return self._copy_before(state, snap_node.data)
        return (state, in_edges[0]) if len(in_edges) == 1 else None

    def _match(self, state: SDFGState, sdfg: SDFG, allow_crowded: bool = False) -> tuple | None:
        """The canonical snapshot pattern, including its write shift, read displacement, and copy location."""
        for snap_node in state.data_nodes():
            desc = sdfg.arrays[snap_node.data]
            if not (desc.transient and isinstance(desc, data.Array) and len(desc.shape) == 1):
                continue
            copy_at = self._snapshot_copy(state, snap_node)
            # An EMPTY out-edge is an ORDERING edge, not a reader: it names no data at all, so it
            # cannot be the one thing this guard is looking for -- a consumer that would still need
            # the whole window the rewrite stops copying. Counting one as a reader is what left
            # s1244 (whose snapshot carries two, a_split_snap -> b and -> c) on the full-length copy.
            out_edges = [e for e in state.out_edges(snap_node) if e.data is not None and not e.data.is_empty()]
            if copy_at is None or not out_edges:
                continue
            copy_state, copy_edge = copy_at
            src, src_conn = copy_edge.src, copy_edge.src_conn
            if (mapped := copy_source(copy_state, copy_edge)) is not None:
                src, src_conn = mapped[0], mapped[1].src_conn
            if not isinstance(src, nodes.AccessNode) or src_conn is not None:
                continue
            arr = src.data
            if len(sdfg.arrays[arr].shape) != 1:
                continue
            me = out_edges[0].dst
            if any(e.dst is not me for e in out_edges):
                continue
            if not isinstance(me, nodes.MapEntry) or state.entry_node(me) is not None:
                continue
            nested = {
                n: None
                for n in state.scope_subgraph(me).nodes()
                if isinstance(n, nodes.NestedSDFG) and snap_node.data in n.in_connectors
            }
            # A snapshot connector inside the matched map is redirected together with its outer
            # container. Any other reader would still need the whole window this rewrite removes.
            others = [
                (n, parent)
                for n, parent in sdfg.all_nodes_recursive()
                if isinstance(n, nodes.AccessNode) and n.data == snap_node.data and n not in (snap_node, copy_edge.dst)
            ]
            if any(parent.sdfg.parent_nsdfg_node not in nested for _, parent in others):
                continue
            if any(len(n.sdfg.nodes()) != 1 for n in nested):
                continue
            copy_map = tuple(copy_scope(state, copy_edge)) if copy_state is state else ()
            if not allow_crowded and not self.only_computation(state, me, snap_node, copy_map):
                continue
            if me.map.schedule not in _CPU_SCHEDULES or is_devicelevel_gpu(sdfg, state, me):
                continue
            if len(me.map.params) != 1 or len(me.map.range) != 1:
                continue
            lo, hi, step = me.map.range[0]
            shift_offset = self.find_read_ahead(state, me, snap_node.data, arr)
            if shift_offset is None:
                continue
            shift, read_ahead = shift_offset
            if step != 1 and (not as_basic(step).is_Integer or read_ahead != int(step)):
                continue
            # With one read per iteration (``s116`` steps and reads four), the coordinate
            # distance and the seam width differ: one boundary iteration needs one old cell.
            behind = not symbolic.provably_nonnegative(read_ahead, contract_facts.contract_facts(read_ahead))
            offset = 1 if step != 1 else (-read_ahead if behind else read_ahead)
            return snap_node, arr, me, lo, hi, step, offset, read_ahead, shift, copy_state, copy_edge
        return None

    def isolate_crowded_map(self, state: SDFGState, sdfg: SDFG) -> tuple[SDFGState, tuple] | None:
        """Split a matched map and its snapshot copy away from independent computation.

        The rewrite clones its input state, so fission is safe only when every upstream computation belongs to the
        matched map or its copy, and every cut crosses a non-view access node. In particular, an extra producer would
        otherwise run three times. Independent downstream maps, such as ``s211``'s distributed ``a`` computation,
        remain in the successor state and run only after all three seam stages.
        """
        match = self._match(state, sdfg, allow_crowded=True)
        if match is None:
            return None
        me, copy_state, copy_edge = match[2], match[-2], match[-1]
        scope = set(state.scope_subgraph(me).nodes())
        allowed = set(scope)
        if copy_state is state:
            allowed.update(copy_scope(state, copy_edge))

        upstream: OrderedSet[nodes.Node] = OrderedSet()
        for node in scope:
            sdutil.find_upstream_nodes(node_to_start=node, state=state, seen=upstream)
        if any(not isinstance(n, nodes.AccessNode) and n not in allowed for n in upstream):
            return None
        for node in upstream:
            for edge in state.out_edges(node):
                if edge.dst in upstream or edge.data.is_empty():
                    continue
                if isinstance(node, nodes.AccessNode):
                    if isinstance(node.desc(sdfg), data.View):
                        return None
                elif not isinstance(edge.dst, nodes.AccessNode) or isinstance(edge.dst.desc(sdfg), data.View):
                    # Fission first pulls a map/tasklet's output access into the producer state. A direct code-to-code
                    # edge, or a view, instead pulls the consumer computation itself into the states being cloned.
                    return None

        isolated = helpers.state_fission(SubgraphView(state, [me]), allow_isolated_nodes=False)
        isolated_match = self._match(isolated, sdfg)
        assert isolated_match is not None, "the crowded-state guards must preserve the matched snapshot pattern"
        return isolated, isolated_match

    @staticmethod
    def only_computation(
        state: SDFGState, me: nodes.MapEntry, snap_node: nodes.AccessNode, copy_map: tuple[nodes.Node, ...] = ()
    ) -> bool:
        """Whether ``me``'s map is all ``state`` computes: the rewrite runs the state three times, prologue, chunks
        and seam iterations, so any other statement there would run three times over its whole range. The snapshot's
        ``copy_map`` (the nodes of :func:`copy_scope`) counts with it: the rewrite drops it first."""
        core = OrderedSet([me, state.exit_node(me), snap_node, *copy_map])
        return all(
            node in core
            or isinstance(node, nodes.AccessNode)
            and all((e.dst if e.src is node else e.src) in core for e in state.all_edges(node))
            for node in state.scope_children()[None]
        )

    def find_read_ahead(self, state: SDFGState, me: nodes.MapEntry, snap: str, arr: str):
        """``(shift, D)``: every live ``arr`` point access is ``[i + shift]``, every snapshot read ``[i + shift + D]``.

        ``D`` is a constant ``>= 1`` or an iterator-free expression nonnegative under the canonical symbol
        assumption. The shift is the constant the write index is displaced by (``s422`` writes
        ``flat[i + 4]`` reading ``flat[i + 8]``; ``s423`` writes ``flat[i + 1]`` reading ``flat[i + 64]``):
        the seam arithmetic runs on element indices, so it needs the displacement once, here. A live
        access at any other offset in the matched map would cross a chunk boundary without a seam
        behind it. Reads in other maps do not participate (``s211`` is fissioned before the rewrite).
        A negative ``D`` is a read behind the write (``s112``): the chunk sweep runs backwards and
        the seam holds pre-loop cells at each chunk's lower boundary.
        """
        param = me.map.params[0]
        live_offsets: set = set()
        snap_offsets: set = set()
        for e in state.scope_subgraph(me).edges():
            if e.data is None or e.data.is_empty() or e.data.data not in (snap, arr):
                continue
            sub = e.data.subset
            if sub is None or len(sub) != 1:
                continue
            beg, end, _ = sub[0]
            # Print-and-reparse both sides: a symbol carries its dtype in its identity, so the
            # iterator read off a memlet and one built here do not cancel until DaCe's own
            # parser has given both the same identity.
            if _diff(beg, end) != 0:
                continue  # a scope-level range, not a point access
            off = _diff(beg, param)
            if param in {str(s) for s in as_basic(off).free_symbols}:
                continue  # not an affine point access in the iterator: a scope range
            (snap_offsets if e.data.data == snap else live_offsets).add(off)
        if len(live_offsets) > 1:
            return None
        shift = live_offsets.pop() if live_offsets else 0
        deltas = {_diff(off, shift) for off in snap_offsets}
        if len(deltas) != 1:
            return None
        offset = self._seam_offset(deltas.pop())
        if offset is None:
            return None
        return shift, offset

    @staticmethod
    def _seam_offset(off):
        """A nonzero integer offset, or an expression with a provable sign, else None."""
        if as_basic(off).is_Integer:
            return int(off) if int(off) != 0 else None
        facts = contract_facts.contract_facts(off)
        if symbolic.provably_nonnegative(off, facts) or symbolic.provably_nonnegative(-as_expr(off), facts):
            return off
        return None

    def _chunk_stride(self, extent, offset, step=1):
        """The chunk's coordinate span, so the chunk COUNT lands on the thread count.

        The seam holds one slot per chunk, so whichever of (size, count) is fixed decides how much
        this pass copies. Fixing the SIZE makes the seam grow with the array -- at 4096 an XL
        extent of 5.2e8 still buys 127,000 chunks and a 127,001-element copy. Fixing the COUNT at
        the thread count makes the seam thread-sized no matter how long the array is: one boundary
        element per thread, which is the least a chunked anti-dependence break can copy.

        ``__dace_num_threads`` is defined by frame code and excluded from the ABI, so the stride is
        symbolic but the allocation is a couple of dozen elements. ``int_ceil``, never ``/``: the
        last chunk is short and a floor would drop its iterations.

        A chunk is never shorter than the offset ``D``: the last ``D`` iterations of a full chunk then read the first
        ``D`` cells of the next chunk and nothing beyond, which is the row the seam keeps for it.
        """
        threads = symbolic.pystr_to_symbolic(symbolic.NUM_THREADS_SYMBOL)
        divisor = threads if step == 1 else threads * step
        per_thread = symbolic.int_ceil(symbolic.pystr_to_symbolic(str(extent)), divisor)
        if step != 1:
            per_thread *= step
        # Always clamp by the read-ahead so empty/one-iteration loops never yield stride 0.
        return symbolic.pystr_to_symbolic(f"Max({symbolic.symstr(per_thread)}, {symbolic.symstr(offset)})")

    def seam_row_width(self, sdfg: SDFG, state: SDFGState, arr: str, offset: int | sympy.Expr) -> int | sympy.Expr:
        """Use an allocation-time row bound when an enclosing loop defines the read-ahead."""
        if as_basic(offset).is_Integer:
            return offset
        defined = OrderedSet()
        for loop in enclosing_loops(state):
            if loop.loop_variable:
                defined.add(loop.loop_variable)
            defined.update(a for e in loop.all_interstate_edges(recursive=True) for a in e.data.assignments)
        if not any(str(s) in defined for s in as_basic(offset).free_symbols):
            return offset
        # Hoisting allocates before the loop, where offset is unavailable; copies still move offset cells.
        bound = sdfg.arrays[arr].shape[0]
        # shortcut: this may overallocate; revisit if a kernel needs the tight size and the hoist together.
        return offset if any(str(s) in defined for s in as_basic(bound).free_symbols) else bound

    @staticmethod
    def nested_to_array(state: SDFGState, snap: str, arr: str) -> None:
        for nested in state.nodes():
            if isinstance(nested, nodes.NestedSDFG) and snap in nested.in_connectors:
                desc = copy.deepcopy(state.sdfg.arrays[arr])
                desc.transient = False
                nested.sdfg.arrays[snap] = desc

    def nested_to_seam(
        self,
        state: SDFGState,
        snap: str,
        seam: str,
        slot: int | sympy.Expr,
        base: int | sympy.Expr,
        union: subsets.Range,
        outer_entry: nodes.MapEntry | None,
        chunk_info: tuple[int | sympy.Expr | str, ...] | None,
    ) -> None:
        """Redirect ``snap`` reads inside ``state``'s nested SDFGs at the seam row.

        Each nested SDFG that takes ``snap`` as an input connector gets the seam descriptor instead,
        with the seam's free symbols mapped in; ``chunk_info`` names the row from the outer iteration
        when ``outer_entry`` is given, otherwise ``slot`` is the row.

        :param state: State holding the nested SDFGs.
        :param snap: Local connector name the nested SDFGs read.
        :param seam: Seam buffer that replaces it.
        :param slot: Seam row the reads land on.
        :param base: Column offset subtracted from each read index.
        :param union: Seam subset carried by the edges entering the map scope.
        :param outer_entry: Chunk map entry, or ``None`` inside the nested scope.
        :param chunk_info: ``(lo, hi, read_ahead, shift, step, chunk, iteration)`` of the chunked sweep,
            or ``None`` when the row is already fixed.
        """
        for nested in state.nodes():
            if not isinstance(nested, nodes.NestedSDFG) or snap not in nested.in_connectors:
                continue
            desc = copy.deepcopy(state.sdfg.arrays[seam])
            desc.transient = False
            nested.sdfg.arrays[snap] = desc
            for sym in desc.free_symbols:
                if str(sym) not in nested.sdfg.symbols:
                    nested.sdfg.add_symbol(str(sym), state.symbols_defined_at(nested)[str(sym)])
                if str(sym) not in nested.symbol_mapping:
                    nested.symbol_mapping[str(sym)] = sym
            inner_slot, inner_base = slot, base
            if outer_entry is not None:
                lo, hi, read_ahead, shift, step, chunk, iteration = chunk_info
                behind = not symbolic.provably_nonnegative(read_ahead, contract_facts.contract_facts(read_ahead))
                first = lo if behind else lo + read_ahead
                chunk_id = symbolic.py_floor(symbolic.pystr_to_symbolic(iteration) - first, chunk)
                if behind:
                    inner_slot = chunk_id
                    inner_base = first + chunk_id * chunk + shift + read_ahead
                else:
                    chunk_end = _min(first + (chunk_id + 1) * chunk - step, hi)
                    inner_slot = symbolic.simplify(chunk_id + 1)
                    inner_base = chunk_end + shift + step
            inner_union = subsets.Range([(inner_slot, inner_slot, 1)] + list(union.ranges[1:]))
            for inner in nested.sdfg.states():
                self._redirect_to_seam(inner, snap, snap, inner_slot, inner_base, inner_union, None)

    def _redirect_to_seam(
        self, state: SDFGState, snap: str, seam: str, slot, base, union: subsets.Range, outer_entry, chunk_info=None
    ) -> None:
        """Repoint every ``snap`` read in ``state`` at seam row ``slot``, columns ``(read indices) - base``.

        The edges entering a map scope sit outside it, so they cannot name the parameters ``slot`` and the read
        index are built from, and carry ``union`` instead; the edges inside name one cell. Nested connectors keep
        their local array name but take the seam descriptor and the same redirected indices.
        """
        self.nested_to_seam(state, snap, seam, slot, base, union, outer_entry, chunk_info)
        for n in state.data_nodes():
            if n.data == snap:
                n.data = seam
        for e in state.edges():
            if e.data is None or e.data.data != snap:
                continue
            if isinstance(e.dst, nodes.MapEntry) and (outer_entry is None or e.dst is outer_entry):
                sub = union
            elif len(union) == 1:
                sub = subsets.Range([(slot, slot, 1)])  # offset 1: one cell per row, the row is the slot
            else:
                first, last, _ = e.data.subset[0]
                sub = subsets.Range([(slot, slot, 1), (first - base, last - base, 1)])
            e.data.data = seam
            e.data.subset = copy.deepcopy(sub)
            e.data.volume = required(sub).num_elements()

    def _tile(self, state: SDFGState, sdfg: SDFG, me: nodes.MapEntry, chunk_size) -> nodes.MapEntry:
        """Wrap ``me`` in an outer chunk map and return the outer entry.

        ``MapTiling`` is the existing orthogonal-tiling transformation; it leaves ``me`` as
        the inner map over ``[t, min(t + C - 1, hi)]`` and adds the outer map over the chunk
        starts, with the memlets already propagated.
        """
        MapTiling.apply_to(
            sdfg,
            options=dict(prefix="antidep_chunk", tile_sizes=(chunk_size,), tile_trivial=True),
            map_entry=me,
            save=False,
            verify=False,
        )
        outer = state.entry_node(me)
        assert isinstance(outer, nodes.MapEntry)
        outer.map.schedule = dtypes.ScheduleType.CPU_Multicore
        # Chunks are equal work by construction (the last may be short), so the schedule is static:
        # left Default, ChooseOmpSchedule reads the inner sweep's param-naming bounds as uneven work
        # and picks guided, whose per-trip atomic grabs among a persistent team's threads cost more
        # than the sweep they share out.
        outer.map.schedule = outer.map.schedule.replace(schedule=dtypes.OMPScheduleType.Static)
        # Sequential inner, parallel outer. The differing schedules also stop MapCollapse
        # from fusing the two back into one parallel map, which would race the seam.
        me.map.schedule = dtypes.ScheduleType.Sequential
        widen_mapped_symbols(state, outer)
        return outer

    def sequentialize(
        self,
        state: SDFGState,
        sdfg: SDFG,
        me: nodes.MapEntry,
        arr: str,
        offset: int | sympy.Expr,
        seam: str,
        reverse: bool = False,
    ) -> None:
        """Turn the in-chunk sweep into a ``LoopRegion``, leaving only the chunks a map.

        A Map asserts that its iterations carry NO dependence, and the in-chunk sweep carries one:
        iteration ``i`` reads ``arr[i + 1]``, which iteration ``i + 1`` overwrites, so it is the
        ORDER inside a chunk that makes reading the live array legal here. A ``Sequential`` schedule
        does not say that -- it is a lowering hint, and every consumer is still entitled to act on
        the map's parallelism claim. The tile vectorizer does: it widens the sweep and sinks the
        ``arr[i + 1]`` load past the ``arr[i]`` store, so seven lanes out of eight read values the
        same tile has just overwritten (``s212``, silently wrong ``b``).

        The chunk map above it stays a map, which is where the parallelism actually is: on a
        many-core node the chunks fill the machine, and the sweep inside one is a plain C loop that
        the host compiler is free to vectorize on its own dependence analysis.
        """
        to_loop = MapToForLoop()
        # The sweep sits in the chunk map's scope: MapToForLoop leaves its wrapping NestedSDFG there, as a
        # map scope cannot hold a loop region.
        to_loop.map_entry = me
        counter = me.map.params[0]
        lower, upper, step = me.map.range[0]
        to_loop.apply(state, sdfg)
        # The order is this pass's decision, not an open question: the rendering must not invite parallelizing it
        sweep = to_loop.loop_region
        if reverse:
            sweep.loop_condition = properties.CodeBlock(f"{counter} >= {symbolic.symstr(lower)}")
            sweep.init_statement = properties.CodeBlock(f"{counter} = {symbolic.symstr(upper)}")
            sweep.update_statement = properties.CodeBlock(f"{counter} = {counter} - {symbolic.symstr(step)}")
        sweep.pinned_by = "the ChunkAntiDependence pass, which runs each chunk's iterations in order"
        hint = CHUNK_REVERSE_SWEEP_HINT if reverse else CHUNK_SWEEP_HINT
        sweep.specialization_hint = hint.format(i=counter, arr=arr, offset=offset, seam=seam)

    @staticmethod
    def _drop_copy(copy_state: SDFGState, copy_edge, snap_node: nodes.AccessNode) -> None:
        """Remove the snapshot copy (an edge, a library node or a copy map), its source if nothing else uses it, and its target if it is
        not ``snap_node``."""
        src, written = copy_edge.src, copy_edge.dst
        mapped = copy_source(copy_state, copy_edge)
        if mapped is not None:
            src = mapped[0]
            copy_state.remove_nodes_from(copy_scope(copy_state, copy_edge))
        else:
            copy_state.remove_edge(copy_edge)
        if copy_state.degree(src) == 0:
            copy_state.remove_node(src)
        if written is not snap_node:
            copy_state.remove_node(written)

    @staticmethod
    def _copy_trailing_row(
        seam: SDFGState, arr: str, buf: str, lo, hi, offset, read_ahead, shift, step, last_row
    ) -> None:
        """Copy the ``offset`` cells from ``hi + shift + step`` into seam row ``last_row``. Short and empty loops
        need only the trailing cells their iterations actually read, so a map spells that possibly empty range
        unless the cells provably lie in the array."""
        # As with each tail tile, the global inclusive bound need not have the sweep's residue. The final row belongs
        # to the last actual iteration, not to a non-executed upper bound (an off-residue s116-shaped range).
        last_iteration = as_expr(lo) + step * symbolic.py_floor(as_expr(hi) - lo, step)
        first_cell = last_iteration + shift + step
        last_cell = first_cell + offset - 1
        facts = seam.sdfg.facts()
        runs = symbolic.provably_le(as_expr(lo), as_expr(hi), contract_facts.contract_facts(as_expr(lo), as_expr(hi)))
        in_bounds = symbolic.provably_le(0, first_cell, facts) and symbolic.provably_le(
            last_cell, as_expr(seam.sdfg.arrays[arr].shape[0]) - 1, facts
        )
        if isinstance(offset, int) and (runs or in_bounds):
            # Cells an empty or short loop does not read land in seam slots nothing reads.
            row = [(last_row, last_row, 1)] + ([(0, offset - 1, 1)] if offset != 1 else [])
            trailing = Memlet(
                data=arr, subset=subsets.Range([(first_cell, last_cell, 1)]), other_subset=subsets.Range(row)
            )
            seam.add_nedge(seam.add_read(arr), seam.add_write(buf), trailing)
            return
        first = symbolic.symstr(sympy.Max(0, as_expr(lo) + read_ahead - as_expr(hi) - step))
        out = f"{buf}[{symbolic.symstr(last_row)}]" if offset == 1 else f"{buf}[{symbolic.symstr(last_row)}, _seam_m]"
        seam.add_mapped_tasklet(
            f"{arr}_antidep_trailing",
            {"_seam_m": f"{first}:{symbolic.symstr(offset)}"},
            {"_in": Memlet(f"{arr}[{symbolic.symstr(first_cell)} + _seam_m]")},
            "_out = _in",
            {"_out": Memlet(out)},
            external_edges=True,
        )

    def rewrite_read_behind(self, state: SDFGState, sdfg: SDFG, match: tuple) -> None:
        snap_node, arr, me, lo, hi, step, offset, read_ahead, shift, copy_state, copy_edge = match
        snap = snap_node.data
        parent = state.parent_graph
        extent = _diff(hi, lo - step)
        chunk = self._chunk_stride(extent, offset)
        gather = subsets.Range([(lo + shift + read_ahead, hi + shift + read_ahead, chunk)])
        nchunks = gather.num_elements() if offset == 1 else sympy.Max(0, symbolic.int_ceil(as_expr(extent), chunk))
        self._drop_copy(copy_state, copy_edge, snap_node)
        seam = parent.add_state_before(state, label=f"{arr}_antidep_seams")
        head = parent.add_state_after(state, label=f"{arr}_antidep_seam_iters")
        head_entry = clone_contents(state, head, sdfg)[me]

        declare_num_threads(sdfg)
        threads = symbolic.pystr_to_symbolic(symbolic.NUM_THREADS_SYMBOL)
        buf, _ = sdfg.add_transient(
            f"{arr}_antidep_seam",
            [as_expr(threads) + 1] + ([self.seam_row_width(sdfg, state, arr, offset)] if offset != 1 else []),
            sdfg.arrays[snap].dtype,
            storage=sdfg.arrays[snap].storage,
            lifetime=dtypes.AllocationLifetime.State,
            find_new_name=True,
        )
        gather_start = lo + shift + read_ahead
        if offset == 1:
            seam.add_nedge(
                seam.add_read(arr),
                seam.add_write(buf),
                Memlet(data=arr, subset=gather, other_subset=subsets.Range([(0, nchunks - 1, 1)])),
            )
        else:
            seam.add_mapped_tasklet(
                f"{arr}_antidep_gather",
                {"_seam_j": f"0:{symbolic.symstr(nchunks)}", "_seam_m": f"0:{symbolic.symstr(offset)}"},
                {
                    "_in": Memlet(
                        f"{arr}[{symbolic.symstr(gather_start)} + _seam_j * ({symbolic.symstr(chunk)}) + _seam_m]"
                    )
                },
                "_out = _in",
                {"_out": Memlet(f"{buf}[_seam_j, _seam_m]")},
                external_edges=True,
            )

        me.map.range = subsets.Range([(lo, hi, step)])
        chunks = self._tile(state, sdfg, me, chunk)
        inner_lo, inner_hi, _ = me.map.range[0]
        me.map.range = subsets.Range([(_exact(inner_lo) - read_ahead, _exact(inner_hi), step)])
        for n in state.data_nodes():
            if n.data == snap:
                n.data = arr
        for e in state.edges():
            if e.data is not None and e.data.data == snap:
                e.data.data = arr
        self.nested_to_array(state, snap, arr)
        self.sequentialize(state, sdfg, me, arr, offset, buf, reverse=True)

        head_entry.map.range = subsets.Range([(lo, hi, step)])
        head_outer = self._tile(head, sdfg, head_entry, chunk)
        t_lo, t_hi, _ = head_entry.map.range[0]
        chunk_start, chunk_end = _exact(t_lo), _exact(t_hi)
        last = _min(as_expr(chunk_start) + offset - step, chunk_end)
        head_entry.map.range = subsets.Range([(chunk_start, last, step)])
        chunk_id = symbolic.py_floor(symbolic.pystr_to_symbolic(head_outer.map.params[0]) - lo, chunk)
        every_row = subsets.Range([(0, nchunks - 1, 1)] + ([] if offset == 1 else [(0, offset - 1, 1)]))
        self._redirect_to_seam(
            head,
            snap,
            buf,
            chunk_id,
            as_expr(chunk_start) + shift + read_ahead,
            every_row,
            head_outer,
            (lo, hi, read_ahead, shift, step, chunk, head_entry.map.params[0]),
        )
        run_behind_sweep(state, chunks, head, head_outer, f"{arr}_antidep_chunk")
        sdfg.remove_data(snap)

    def _rewrite(self, state: SDFGState, sdfg: SDFG, match: tuple) -> None:
        snap_node, arr, me, lo, hi, step, offset, read_ahead, shift, copy_state, copy_edge = match
        if not symbolic.provably_nonnegative(read_ahead, contract_facts.contract_facts(read_ahead)):
            self.rewrite_read_behind(state, sdfg, match)
            return
        snap = snap_node.data
        parent = state.parent_graph
        chunk = self._chunk_stride(_diff(hi, lo + read_ahead - step), read_ahead, step)
        # Read the chunk count off the gather range itself rather than spelling the same
        # ceiling a second way: validation compares the two forms syntactically, and DaCe's
        # ``Range.size`` builds a sympy ``ceiling`` that never matches a fresh ``int_ceil``
        # (both print as ``int_ceil`` in C++, so this costs nothing downstream).
        gather = subsets.Range([(lo + shift + read_ahead, hi + shift, chunk)])
        # ``offset == 1`` uses ``gather`` directly on a strided memlet edge, so its ``nchunks`` must match
        # ``gather.num_elements()`` syntactically for SDFG validation (``sympy_intdiv_fix`` prints ``ceiling(e / Max(..))``
        # as ``int_ceil``). For ``offset != 1``, a mapped tasklet iterates ``0:nchunks`` with ``Max(0, int_ceil(...))``.
        nchunks = (
            gather.num_elements()
            if offset == 1
            else sympy.Max(0, symbolic.int_ceil(as_expr(_diff(hi, lo + read_ahead - step)), chunk))
        )
        # The seam is sized by the THREAD COUNT, not by the chunk count it happens to produce:
        # ``nchunks`` is ``int_ceil(E, int_ceil(E, T))``, which is never above ``T`` and equals it
        # for any extent worth chunking. Sizing on ``T`` keeps the allocation one slot per thread
        # plus the trailing read -- the least a chunked anti-dependence break can copy -- and keeps
        # the shape a plain sum instead of a nested rounding.
        declare_num_threads(sdfg)
        threads = symbolic.pystr_to_symbolic(symbolic.NUM_THREADS_SYMBOL)

        # Drop the whole-window snapshot copy; the seam state replaces it.
        self._drop_copy(copy_state, copy_edge, snap_node)

        # Clone the map BEFORE redirecting it, so the prologue and the seam iterations keep
        # reading the snapshot while the chunk body moves to the live array.
        pro = parent.add_state_before(state, label=f"{arr}_antidep_prologue")
        seam = parent.add_state_before(pro, label=f"{arr}_antidep_seams")
        tail = parent.add_state_after(state, label=f"{arr}_antidep_seam_iters")
        pro_entry = clone_contents(state, pro, sdfg)[me]
        tail_entry = clone_contents(state, tail, sdfg)[me]

        # Seam elements: each chunk's first element, gathered into consecutive slots, plus the
        # final read that no chunk boundary lands on. Strided source, contiguous destination.
        # SCOPE lifetime, not the default. The size names ``__dace_num_threads``, which a graph
        # tasklet supplies once the program is running -- a persistent buffer is allocated in
        # ``__dace_init``, where that symbol does not yet exist and the C++ does not compile. The
        # seam is a couple of dozen elements, so allocating it per call costs nothing.
        buf, desc = sdfg.add_transient(
            f"{arr}_antidep_seam",
            [as_expr(threads) + 1] + ([self.seam_row_width(sdfg, state, arr, offset)] if offset != 1 else []),
            sdfg.arrays[snap].dtype,
            storage=sdfg.arrays[snap].storage,
            lifetime=dtypes.AllocationLifetime.State,
            find_new_name=True,
        )
        row = (lambda r: [(r, r, 1)]) if offset == 1 else (lambda r: [(r, r, 1), (0, offset - 1, 1)])
        if offset == 1:
            seam.add_nedge(
                seam.add_read(arr),
                seam.add_write(buf),
                Memlet(data=arr, subset=gather, other_subset=subsets.Range([(0, nchunks - 1, 1)])),
            )
        else:
            seam.add_mapped_tasklet(
                f"{arr}_antidep_gather",
                {"_seam_j": f"0:{symbolic.symstr(nchunks)}", "_seam_m": f"0:{symbolic.symstr(offset)}"},
                {
                    "_in": Memlet(
                        f"{arr}[{symbolic.symstr(lo + shift + read_ahead)} + _seam_j * ({symbolic.symstr(chunk)}) + _seam_m]"
                    )
                },
                "_out = _in",
                {"_out": Memlet(f"{buf}[_seam_j, _seam_m]")},
                external_edges=True,
            )
        self._copy_trailing_row(seam, arr, buf, lo, hi, offset, read_ahead, shift, step, nchunks)
        every_row = subsets.Range([(0, nchunks, 1)] + row(0)[1:])

        # Prologue: the one iteration whose read-ahead has no chunk in front of it, so it
        # reads chunk 0's own first element -- slot 0.
        pro_entry.map.range = subsets.Range([(lo, _min(lo + read_ahead - step, hi), step)])
        # Row 0 is chunk 0's first cells, or the trailing row when the range is too short for any chunk.
        self._redirect_to_seam(
            pro,
            snap,
            buf,
            symbolic.pystr_to_symbolic("0"),
            _min(lo + shift + read_ahead, hi + shift + step),
            every_row,
            None,
        )

        # Chunk body: sequential inside a chunk, so every read-ahead that stays inside the
        # chunk sees the value the sequential loop would have seen -- read the live array.
        me.map.range = subsets.Range([(lo + read_ahead, hi, step)])
        chunks = self._tile(state, sdfg, me, chunk)
        inner_lo, inner_hi, _ = me.map.range[0]
        me.map.range = subsets.Range([(_exact(inner_lo), as_expr(_exact(inner_hi)) - read_ahead, step)])
        for n in state.data_nodes():
            if n.data == snap:
                n.data = arr
        for e in state.edges():
            if e.data is not None and e.data.data == snap:
                e.data.data = arr
        self.nested_to_array(state, snap, arr)
        self.sequentialize(state, sdfg, me, arr, shift + read_ahead, buf)

        # Seam iterations: the last index of every chunk, whose read-ahead crosses into the
        # next chunk and must come from the buffer -- chunk ``k`` reads slot ``k + 1``.
        tail_entry.map.range = subsets.Range([(lo + read_ahead, hi, step)])
        tail_outer = self._tile(tail, sdfg, tail_entry, chunk)
        t_lo, t_hi, _ = tail_entry.map.range[0]
        chunk_end = as_expr(_exact(t_hi))
        # A tile's inclusive upper bound need not have the sweep's residue: s116 tiles 4, 8 into 4:11. Execute its
        # last actual iteration (8), never the tile bound itself (11).
        first_iteration = as_expr(lo) + read_ahead
        last = first_iteration + step * symbolic.py_floor(chunk_end - first_iteration, step)
        # The last ``D`` iterations of the chunk, never before its own start: a short last chunk is all seam. A chunk
        # is never empty, so offset 1 is the single point starting at ``last`` as written.
        first = (
            last
            if offset == 1
            else symbolic.pystr_to_symbolic(
                f"Max({symbolic.symstr(last - read_ahead + step)}, {symbolic.symstr(_exact(t_lo))})"
            )
        )
        tail_entry.map.range = subsets.Range([(first, chunk_end, step)])
        # Off the OUTER chunk parameter, whose stride is C, not off the inner index, whose bounds are a Min and a
        # Max that no division would survive.
        chunk_id = symbolic.py_floor(symbolic.pystr_to_symbolic(tail_outer.map.params[0]) - (lo + read_ahead), chunk)
        self._redirect_to_seam(
            tail,
            snap,
            buf,
            symbolic.simplify(chunk_id + 1),
            last + shift + step,
            subsets.Range([(1, nchunks, 1)] + row(0)[1:]),
            tail_outer,
            (lo, hi, read_ahead, shift, step, chunk, tail_entry.map.params[0]),
        )
        run_behind_sweep(state, chunks, tail, tail_outer, f"{arr}_antidep_chunk")

        # Nothing reads the whole-window snapshot any more; ``remove_data`` validates that.
        sdfg.remove_data(snap)

    def unit_stride_version(self, state: SDFGState, sdfg: SDFG) -> SDFGState | None:
        """Version ``state`` on ``s == 1`` when its snapshot map steps by one free symbol ``s``; the guarded copy.

        A symbolic step (``s175``: ``for i in range(0, N - 1, inc): a[i] = a[i + inc] + b[i]``) keeps the map off the
        unit-stride pattern, so the whole-window snapshot stays. Under ``s == 1`` the copy is that pattern: ``if (s ==
        1)`` runs it chunked, the ``else`` arm runs the snapshot form as it was. The copy gets its own snapshot
        container, since the two arms are two programs.
        """
        owner = state.parent_graph.parent_graph
        if isinstance(owner, ConditionalBlock) and owner.label.endswith(UNIT_STRIDE_SUFFIX):
            return None  # already the strided arm of an earlier run
        for me in state.nodes():
            if not isinstance(me, nodes.MapEntry) or state.entry_node(me) is not None or len(me.map.range) != 1:
                continue
            step = as_basic(me.map.range[0][2])
            if not isinstance(step, sympy.Symbol) or str(step) in me.map.params or str(step) not in sdfg.symbols:
                continue
            local = [
                name
                for name in dict.fromkeys(n.data for n in state.data_nodes())
                if sdfg.arrays[name].transient
                and not any(
                    isinstance(n, nodes.AccessNode) and n.data == name and parent is not state
                    for n, parent in sdfg.all_nodes_recursive()
                )
            ]
            clone = copy.deepcopy(state)
            # Lookups only (its SDFG, for the replacement and the match); ``version_block`` places it
            clone.parent_graph, clone.sdfg = state.parent_graph, sdfg
            repl = {str(step): "1"}
            for name in local:
                repl[name] = sdfg.add_datadesc(name + "_unit", copy.deepcopy(sdfg.arrays[name]), find_new_name=True)
            clone.replace_dict(repl)
            if self._match(clone, sdfg) is None:
                for name in local:
                    sdfg.remove_data(repl[name], validate=False)
                continue
            guard = f"{step} == 1"
            unit, strided = version_block(
                state, f"{state.label}{UNIT_STRIDE_SUFFIX}", (guard, clone, "unit_stride"), (None, state, "strided")
            )[1:]
            label_arms(unit, strided, guard)
            return clone
        return None

    def apply_pass(self, sdfg: SDFG, _pipeline_results: dict[str, Any]) -> int | None:
        """Rewrite every CPU snapshot-broken read-ahead map; returns how many, or ``None``."""
        applied = 0
        for sd in sdfg.all_sdfgs_recursive():
            for state in list(sd.states()):
                match = self._match(state, sd)
                if match is None:
                    versioned = self.unit_stride_version(state, sd)
                    if versioned is not None:
                        state = versioned
                        match = self._match(state, sd)
                if match is None:
                    crowded = self.isolate_crowded_map(state, sd)
                    if crowded is not None:
                        state, match = crowded
                if match is None:
                    continue
                self._rewrite(state, sd, match)
                applied += 1
        return applied or None
