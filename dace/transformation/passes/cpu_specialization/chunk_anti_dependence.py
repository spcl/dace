# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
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
copy and the buffer drop from ``hi - lo`` elements to ``(hi - lo) / C + 1``.

This is a DEVICE SPECIALIZATION, not a canonical form: sequential-within-chunk is a CPU
scheduling decision (one thread per chunk, per-chunk ordering), and it does not offload.
It runs in the CPU lowering band and never matches a GPU-scheduled map, which keeps the
snapshot form.

A read-ahead offset ``D >= 1`` generalizes this: the last ``D`` iterations of a chunk read
the first ``D`` cells of the next one, so the seam holds a ROW of ``D`` cells per chunk,
gathered by one parallel map, and the chunk size is at least ``D`` so a full chunk's row
never reaches past its neighbour. ``D`` may be a symbol: ``BreakAntiDependence`` snapshots a
symbolic read-ahead only behind its ``D >= 0`` entry trap, and ``D = 0`` leaves every seam row
empty. Restricted to a 1-D array under unit stride; a map stepping by one free symbol ``s`` (``s175``) is
versioned ``if (s == 1)`` chunked ``else`` snapshot (:meth:`ChunkAntiDependence.unit_stride_version`). Pure data movement either way -- no arithmetic is reassociated, so the result is
bit-identical.
"""

import copy
from typing import Any

import sympy

from dace import Memlet, data, dtypes, properties, subsets, symbolic
from dace.optionals import required
from dace.ordered import OrderedSet
from dace.sdfg import SDFG, nodes
from dace.sdfg.narrowing import as_basic, as_expr, as_map_entry
from dace.sdfg.state import ConditionalBlock, SDFGState
from dace.transformation import pass_pipeline as ppl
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
    "run after them, reading the next chunk's first cells from {seam}, copied before any chunk starts"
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


def copy_map_source(state: SDFGState, edge) -> tuple[nodes.Node, Any] | None:
    """``(source access node, its edge into the map)`` when ``edge`` leaves a one-dimensional copy map
    (:func:`~dace.transformation.passes.scope_write_through.copy_map_input`), else ``None``. The canonical form keeps
    copies as maps; the chunked rewrite reads the snapshot window off the map's outer memlets."""
    if not isinstance(edge.src, nodes.MapExit) or edge.data.wcr is not None:
        return None
    if len(state.entry_node(edge.src).map.params) != 1:
        return None
    feed = copy_map_input(state, edge.src)
    return None if feed is None else (feed.src, feed)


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

    def _match(self, state: SDFGState, sdfg: SDFG) -> tuple | None:
        """``(snap_node, arr, map_entry, lo, hi, offset, copy_state, copy_edge)`` for the canonical snapshot pattern."""
        from dace.sdfg.scope import is_devicelevel_gpu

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
            if (mapped := copy_map_source(copy_state, copy_edge)) is not None:
                src, src_conn = mapped[0], mapped[1].src_conn
            if not isinstance(src, nodes.AccessNode) or src_conn is not None:
                continue
            arr = src.data
            if len(sdfg.arrays[arr].shape) != 1:
                continue
            # The snapshot must be private to this state: a reader elsewhere would still
            # need the whole window this rewrite is about to stop copying.
            others = [
                n
                for n, _ in sdfg.all_nodes_recursive()
                if isinstance(n, nodes.AccessNode) and n.data == snap_node.data and n not in (snap_node, copy_edge.dst)
            ]
            if others:
                continue
            me = out_edges[0].dst
            if any(e.dst is not me for e in out_edges):
                continue
            if not isinstance(me, nodes.MapEntry) or state.entry_node(me) is not None:
                continue
            copy_map = ()
            if copy_state is state and isinstance(copy_edge.src, nodes.MapExit):
                copy_map = (state.entry_node(copy_edge.src), copy_edge.src)
            if not self.only_computation(state, me, snap_node, copy_map):
                continue
            if me.map.schedule not in _CPU_SCHEDULES or is_devicelevel_gpu(sdfg, state, me):
                continue
            if len(me.map.params) != 1 or len(me.map.range) != 1:
                continue
            lo, hi, step = me.map.range[0]
            if step != 1:
                continue
            offset = self._read_ahead_offset(state, me, snap_node.data, arr)
            if offset is None:
                continue
            return snap_node, arr, me, lo, hi, offset, copy_state, copy_edge
        return None

    @staticmethod
    def only_computation(
        state: SDFGState, me: nodes.MapEntry, snap_node: nodes.AccessNode, copy_map: tuple[nodes.Node, ...] = ()
    ) -> bool:
        """Whether ``me``'s map is all ``state`` computes: the rewrite runs the state three times, prologue, chunks
        and seam iterations, so any other statement there would run three times over its whole range. The snapshot's
        ``copy_map`` (entry and exit) counts with it: the rewrite drops it first."""
        core = OrderedSet([me, state.exit_node(me), snap_node, *copy_map])
        return all(
            node in core
            or isinstance(node, nodes.AccessNode)
            and all((e.dst if e.src is node else e.src) in core for e in state.all_edges(node))
            for node in state.scope_children()[None]
        )

    def _read_ahead_offset(self, state: SDFGState, me: nodes.MapEntry, snap: str, arr: str):
        """The one ``D`` every snapshot read is ``[i + D]`` at, every live ``arr`` access being ``[i]``.

        ``D`` is a constant ``>= 1`` or an iterator-free expression nonnegative under the canonical symbol
        assumption. A live read at a nonzero offset would cross a chunk boundary without a seam behind it.
        """
        param = me.map.params[0]
        offsets: set = set()
        for e in state.edges():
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
            if e.data.data == snap:
                off = self._seam_offset(off)
                if off is None:
                    return None
                offsets.add(off)
            elif off != 0:
                return None
        return offsets.pop() if len(offsets) == 1 else None

    @staticmethod
    def _seam_offset(off):
        """``off`` as an ``int >= 1``, or as an expression nonnegative under the canonical symbol assumption, else None."""
        if as_basic(off).is_Integer:
            return int(off) if int(off) >= 1 else None
        return off if symbolic.provably_nonnegative(off, symbolic.contract_facts(off)) else None

    def _chunk_stride(self, extent, offset):
        """The per-chunk iteration count, so the chunk COUNT lands on the thread count.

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
        per_thread = symbolic.int_ceil(symbolic.pystr_to_symbolic(str(extent)), threads)
        # Always clamp by ``offset`` (>= 1) so empty/1-iteration loops (extent == 0) never yield stride 0.
        return symbolic.pystr_to_symbolic(f"Max({symbolic.symstr(per_thread)}, {symbolic.symstr(offset)})")

    def _redirect_to_seam(
        self, state: SDFGState, snap: str, seam: str, slot, base, union: subsets.Range, outer_entry
    ) -> None:
        """Repoint every ``snap`` read in ``state`` at seam row ``slot``, columns ``(read indices) - base``.

        The edges entering a map scope sit outside it, so they cannot name the parameters ``slot`` and the read
        index are built from, and carry ``union`` instead; the edges inside name one cell.
        """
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
        from dace.transformation.dataflow.tiling import MapTiling

        MapTiling.apply_to(
            sdfg,
            options=dict(prefix="antidep_chunk", tile_sizes=(chunk_size,), tile_trivial=True),
            map_entry=me,
            save=False,
            verify=False,
        )
        outer = state.entry_node(me)
        as_map_entry(outer).map.schedule = dtypes.ScheduleType.CPU_Multicore
        # Sequential inner, parallel outer. The differing schedules also stop MapCollapse
        # from fusing the two back into one parallel map, which would race the seam.
        me.map.schedule = dtypes.ScheduleType.Sequential
        return outer

    def sequentialize(
        self, state: SDFGState, sdfg: SDFG, me: nodes.MapEntry, arr: str, offset: int | sympy.Expr, seam: str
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
        # Avoid import loop: dataflow transformations import the pass pipeline this module defines.
        from dace.transformation.dataflow.map_for_loop import MapToForLoop

        to_loop = MapToForLoop()
        # The loop belongs inside the chunk map's scope, so keep the wrapping NestedSDFG rather
        # than inlining it up to the parent region, where a map scope cannot hold it.
        to_loop.inline_after = False
        to_loop.map_entry = me
        counter = me.map.params[0]
        to_loop.apply(state, sdfg)
        # The order is this pass's decision, not an open question: the rendering must not invite parallelizing it
        sweep = to_loop.loop_region
        sweep.pinned_sequential = True
        sweep.pinned_by = "the ChunkAntiDependence pass, which runs each chunk's iterations in order"
        sweep.specialization_hint = CHUNK_SWEEP_HINT.format(i=counter, arr=arr, offset=offset, seam=seam)

    @staticmethod
    def _drop_copy(copy_state: SDFGState, copy_edge, snap_node: nodes.AccessNode) -> None:
        """Remove the snapshot copy (an edge, or a copy map), its source if nothing else uses it, and its target if it is
        not ``snap_node``."""
        src, written = copy_edge.src, copy_edge.dst
        mapped = copy_map_source(copy_state, copy_edge)
        if mapped is not None:
            exit_node = copy_edge.src
            src = mapped[0]
            copy_state.remove_nodes_from(copy_state.scope_subgraph(copy_state.entry_node(exit_node)).nodes())
        else:
            copy_state.remove_edge(copy_edge)
        if copy_state.degree(src) == 0:
            copy_state.remove_node(src)
        if written is not snap_node:
            copy_state.remove_node(written)

    @staticmethod
    def _copy_trailing_row(seam: SDFGState, arr: str, buf: str, lo, hi, offset, last_row) -> None:
        """Copy the ``offset`` cells after ``hi``, the read no chunk boundary lands on, into seam row ``last_row``. Cell
        ``hi + 1 + m`` is read by iteration ``hi + 1 + m - offset``, so only the cells of iterations at or past ``lo``
        are copied: a range shorter than ``offset`` (none at all when ``hi < lo``) reads fewer, and the rest may lie
        outside the array. A map spells the possibly empty range unless the cells provably lie in the array."""
        first_cell, last_cell = as_expr(hi) + 1, as_expr(hi) + offset
        facts = seam.sdfg.facts()
        runs = symbolic.provably_le(as_expr(lo), as_expr(hi), symbolic.contract_facts(as_expr(lo), as_expr(hi)))
        in_bounds = symbolic.provably_le(0, first_cell, facts) and symbolic.provably_le(
            last_cell, as_expr(seam.sdfg.arrays[arr].shape[0]) - 1, facts
        )
        if isinstance(offset, int) and (runs or in_bounds):
            # Cells ``hi + 1 .. hi + offset`` are the reads of the last ``offset`` iterations, in bounds whenever the
            # loop provably runs at least once or the facts place them in the array (a positive extent): one copy,
            # no map. Cells an empty or short loop does not read land in seam slots nothing reads.
            row = [(last_row, last_row, 1)] + ([(0, offset - 1, 1)] if offset != 1 else [])
            trailing = Memlet(
                data=arr, subset=subsets.Range([(hi + 1, hi + offset, 1)]), other_subset=subsets.Range(row)
            )
            seam.add_nedge(seam.add_read(arr), seam.add_write(buf), trailing)
            return
        first = symbolic.symstr(sympy.Max(0, as_expr(lo) + offset - as_expr(hi) - 1))
        out = f"{buf}[{symbolic.symstr(last_row)}]" if offset == 1 else f"{buf}[{symbolic.symstr(last_row)}, _seam_m]"
        seam.add_mapped_tasklet(
            f"{arr}_antidep_trailing",
            {"_seam_m": f"{first}:{symbolic.symstr(offset)}"},
            {"_in": Memlet(f"{arr}[{symbolic.symstr(hi + 1)} + _seam_m]")},
            "_out = _in",
            {"_out": Memlet(out)},
            external_edges=True,
        )

    def _rewrite(self, state: SDFGState, sdfg: SDFG, match: tuple) -> None:
        snap_node, arr, me, lo, hi, offset, copy_state, copy_edge = match
        snap = snap_node.data
        parent = state.parent_graph
        chunk = self._chunk_stride(_diff(hi, lo + offset - 1), offset)
        # Read the chunk count off the gather range itself rather than spelling the same
        # ceiling a second way: validation compares the two forms syntactically, and DaCe's
        # ``Range.size`` builds a sympy ``ceiling`` that never matches a fresh ``int_ceil``
        # (both print as ``int_ceil`` in C++, so this costs nothing downstream).
        gather = subsets.Range([(lo + offset, hi, chunk)])
        # ``offset == 1`` uses ``gather`` directly on a strided memlet edge, so its ``nchunks`` must match
        # ``gather.num_elements()`` syntactically for SDFG validation (``sympy_intdiv_fix`` prints ``ceiling(e / Max(..))``
        # as ``int_ceil``). For ``offset != 1``, a mapped tasklet iterates ``0:nchunks`` with ``Max(0, int_ceil(...))``.
        nchunks = (
            gather.num_elements()
            if offset == 1
            else sympy.Max(0, symbolic.int_ceil(as_expr(_diff(hi, lo + offset - 1)), chunk))
        )
        # The seam is sized by the THREAD COUNT, not by the chunk count it happens to produce:
        # ``nchunks`` is ``int_ceil(E, int_ceil(E, T))``, which is never above ``T`` and equals it
        # for any extent worth chunking. Sizing on ``T`` keeps the allocation one slot per thread
        # plus the trailing read -- the least a chunked anti-dependence break can copy -- and keeps
        # the shape a plain sum instead of a nested rounding.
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
            [as_expr(threads) + 1] + ([offset] if offset != 1 else []),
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
                        f"{arr}[{symbolic.symstr(lo + offset)} + _seam_j * ({symbolic.symstr(chunk)}) + _seam_m]"
                    )
                },
                "_out = _in",
                {"_out": Memlet(f"{buf}[_seam_j, _seam_m]")},
                external_edges=True,
            )
        self._copy_trailing_row(seam, arr, buf, lo, hi, offset, nchunks)
        every_row = subsets.Range([(0, nchunks, 1)] + row(0)[1:])

        # Prologue: the one iteration whose read-ahead has no chunk in front of it, so it
        # reads chunk 0's own first element -- slot 0.
        pro_entry.map.range = subsets.Range([(lo, _min(lo + offset - 1, hi), 1)])
        # Row 0 is chunk 0's first cells, or the trailing row when the range is too short for any chunk.
        self._redirect_to_seam(
            pro, snap, buf, symbolic.pystr_to_symbolic("0"), _min(lo + offset, hi + 1), every_row, None
        )

        # Chunk body: sequential inside a chunk, so every read-ahead that stays inside the
        # chunk sees the value the sequential loop would have seen -- read the live array.
        me.map.range = subsets.Range([(lo + offset, hi, 1)])
        self._tile(state, sdfg, me, chunk)
        inner_lo, inner_hi, _ = me.map.range[0]
        me.map.range = subsets.Range([(_exact(inner_lo), as_expr(_exact(inner_hi)) - offset, 1)])
        for n in state.data_nodes():
            if n.data == snap:
                n.data = arr
        for e in state.edges():
            if e.data is not None and e.data.data == snap:
                e.data.data = arr
        self.sequentialize(state, sdfg, me, arr, offset, buf)

        # Seam iterations: the last index of every chunk, whose read-ahead crosses into the
        # next chunk and must come from the buffer -- chunk ``k`` reads slot ``k + 1``.
        tail_entry.map.range = subsets.Range([(lo + offset, hi, 1)])
        tail_outer = self._tile(tail, sdfg, tail_entry, chunk)
        t_lo, t_hi, _ = tail_entry.map.range[0]
        chunk_end = _exact(t_hi)
        # The last ``D`` iterations of the chunk, never before its own start: a short last chunk is all seam. A chunk
        # is never empty, so offset 1 is the single point ``[end, end]`` as written.
        first = (
            chunk_end
            if offset == 1
            else symbolic.pystr_to_symbolic(
                f"Max({symbolic.symstr(as_expr(chunk_end) - offset + 1)}, {symbolic.symstr(_exact(t_lo))})"
            )
        )
        tail_entry.map.range = subsets.Range([(first, chunk_end, 1)])
        # Off the OUTER chunk parameter, whose stride is C, not off the inner index, whose bounds are a Min and a
        # Max that no division would survive.
        chunk_id = symbolic.int_floor(symbolic.pystr_to_symbolic(tail_outer.map.params[0]) - (lo + offset), chunk)
        self._redirect_to_seam(
            tail,
            snap,
            buf,
            symbolic.simplify(chunk_id + 1),
            as_expr(chunk_end) + 1,
            subsets.Range([(1, nchunks, 1)] + row(0)[1:]),
            tail_outer,
        )

        # Nothing reads the whole-window snapshot any more; ``remove_data`` validates that.
        sdfg.remove_data(snap)

    def unit_stride_version(self, state: SDFGState, sdfg: SDFG) -> SDFGState | None:
        """Version ``state`` on ``s == 1`` when its snapshot map steps by one free symbol ``s``; the guarded copy.

        A symbolic step (``s175``: ``for i in range(0, N - 1, inc): a[i] = a[i + inc] + b[i]``) keeps the map off the
        unit-stride pattern, so the whole-window snapshot stays. Under ``s == 1`` the copy is that pattern: ``if (s ==
        1)`` runs it chunked, the ``else`` arm runs the snapshot form as it was. The copy gets its own snapshot
        container, since the two arms are two programs.
        """
        from dace.transformation.passes.loop_specialization import label_arms, version_block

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
                    state = self.unit_stride_version(state, sd)
                    match = None if state is None else self._match(state, sd)
                if match is None:
                    continue
                self._rewrite(state, sd, match)
                applied += 1
        return applied or None
