# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Lift a sequential prefix-scan loop to a ``Scan`` library node.

A loop body shaped like ::

    for i in range(start, end + 1):
        out[i + 1, jl, ...] = out[i, jl, ...] OP delta[i + d, jl, ...]

is the textbook inclusive prefix scan along the ``i`` axis: ``out[i+1]`` is the
running reduction of ``delta[start+d .. i+d]`` combined with the seed ``out[start]``.
This pass detects that shape and replaces the loop with three sibling states:

1. **delta-build** -- a ``Map`` over the iteration range that copies ``delta[i+d, ...]``
   into a fresh 1-D transient ``_scan_in_<out>`` (size = trip count).
2. **scan** -- a :class:`~dace.libraries.standard.nodes.scan.Scan` libnode that
   computes ``_scan_out_<out>`` from ``_scan_in_<out>`` (CPU expansion = OpenMP 5.0
   parallel scan; CUDA expansion = ``gpucub::DeviceScan``).
3. **seed-add** -- a ``Map`` that writes ``out[i+1, jl, ...] = seed + _scan_out_<out>[i]``
   where ``seed = out[start, jl, ...]`` (the pre-loop value at the read end of the chain).

A computed delta (``out[i+1] = out[i] + a[i] * b[i] + c[i]``) is built into the delta
buffer first. A first-order LINEAR recurrence (``a[i] = a[i] + a[i-1] * b[i]``) lifts
as ``op=AFFINE``: :func:`match_affine_scan` proves linearity in the carry symbolically.
The SECOND-order one (``a[i] = a[i] + a[i-1] * b[i] + a[i-2] * c[i]``)
lifts as ``op=LINEAR2``, whose carry is the affine map of the pair ``(a[i-1], a[i-2])``.

Compatibility with :class:`~dace.transformation.passes.loop_to_reduce.LoopToReduce`:
``LoopToReduce``'s tasklet matcher refuses any loop whose write subset depends on the
loop variable (its check at the ``_uses(write_subset, loop_var_sym)`` line). The scan
shape *requires* that dependence (``out[i+1]``), so the two pass matchers do not
overlap -- ``LoopToReduce`` declines, ``LoopToScan`` claims. Run order: ``LoopToReduce``
first, ``LoopToScan`` second, then ``LoopToMap``.

Constraint inherited from :class:`~dace.transformation.passes.promote_constant_index_access.\
PromoteConstantIndexAccess`: the rewrite is sound only when no extra per-iteration
state needs ``lastprivate`` semantics to be observable post-loop. The single-tasklet
v1 shape satisfies this trivially -- the only carry is the scan recurrence itself,
captured by the Scan libnode -- but the matcher checks the body explicitly and refuses
on any other carried writes to non-transient arrays.
"""

import ast
import copy
from collections.abc import Sequence
from typing import Any, NamedTuple

import sympy

import dace
from dace import SDFG, data, dtypes, properties, subsets, symbolic
from dace import memlet as mm
from dace.libraries.standard.nodes.scan import (
    COEF2_CONNECTOR_NAME,
    COEF_CONNECTOR_NAME,
    DEN_CONNECTOR_NAME,
    INIT_CONNECTOR_NAME,
    INPUT_CONNECTOR_NAME,
    OUTPUT_CONNECTOR_NAME,
    Scan,
    ScanOp,
    in_connector,
    init_connector,
    out_connector,
)
from dace.optionals import required
from dace.ordered import OrderedSet
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.narrowing import as_basic, as_expr, as_loop, as_state
from dace.sdfg.propagation import propagate_memlets_sdfg
from dace.sdfg.sdfg import InterstateEdge
from dace.sdfg.state import (
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    SDFGState,
    SymbolResolver,
    block_writes,
    is_written,
)

# Re-export the supported associative ops via :class:`ScanOp`; the matcher recognises
# the same four ops the libnode expansions cover.
from dace.sdfg.tasklet_utils import tasklet_assignment
from dace.sdfg.utils import data_in_edges, data_out_edges, scalar_like
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation as xf
from dace.transformation.interstate.state_fusion_with_happens_before import StateFusionExtended
from dace.transformation.passes.analysis import canon_stats, loop_analysis
from dace.transformation.passes.analysis.recurrence import (
    Leaf,
    carry_distance_kind,
    classify_subset,
    fold_identity,
    scan_update,
    split_recurrence,
    value_walk,
)
from dace.transformation.passes.canonicalize.idiom_recognition.candidates import candidate_loops, index_loops
from dace.transformation.passes.canonicalize.idiom_recognition.lift_scans import (
    _DELTA_BUF_PREFIX,
    _SCAN_BUF_PREFIX,
    _SEED_SCALAR_PREFIX,
    _acc_used_outside_body,
    _build_subset,
    _carrier_read_edge,
    _descend_to_content_state,
    _emit_scan_nested,
    _emit_seed_add_nested,
    _find_carried_arrays,
    _find_carried_write_an,
    _lift_nonempty,
    _match_one_carrier,
    _read_survives_rewrite,
    _resolve_input,
    _same_other_indices,
    _Scan,
    _trip,
    contiguous_scan_span,
)
from dace.transformation.passes.loop_specialization import specialize_loop_under_condition
from dace.transformation.passes.parallelization.parallelize_loops import loop_parallelizes, parallelize_loop

#: Prefix for the per-iteration transient buffers the rewrite allocates.
_DELTA_BUF_PREFIX = "_scan_in_"
_SCAN_BUF_PREFIX = "_scan_out_"
_SEED_SCALAR_PREFIX = "_scan_seed_"




class _CompositeBodyScan(NamedTuple):
    """A composite-body scan match (cloudsc ``for_1133`` shape).

    The outer body has a carry-copy state writing ``carrier[*, loop_var] =
    carrier[*, loop_var - 1]`` via an identity-assign tasklet, plus one or more
    sibling accumulate states (possibly inside nested LoopRegions) writing
    ``carrier[*, loop_var] += per-iter-term``. Net recurrence:
    ``carrier[*, loop_var] = carrier[*, loop_var - 1] + sum(terms)`` -- a
    standard prefix scan, but expressed as multiple body writes rather than a
    single binop tasklet. The accumulate inner loops stay as loops in the
    rewrite -- only the outer scan recurrence gets lifted.

    :param out_name: The carrier array name.
    :param scan_axis: Carrier axis along which the prefix scan runs.
    :param other_indices: Non-scan-axis carrier indices ``(axis, expr)`` --
        loop-invariant constants or enclosing-scope symbols (NOT the inner
        loop's iterator -- composite bodies typically write the carrier at a
        per-(inner-iter, scan-axis) slot, e.g. ``pfsqif[jl, jk]``).
    :param iter_start: Loop start (inclusive).
    :param iter_end: Loop end (inclusive).
    :param carry_copy_state: The state whose identity-assign tasklet writes
        ``carrier[*, loop_var] = carrier[*, loop_var - 1]``. The rewrite mutates
        this tasklet to emit ``0`` and severs the carrier-read input.
    :param carry_copy_tasklet: The identity-assign tasklet to mutate.
    :param carry_copy_carry_anchor: The AccessNode the carry input enters; used
        for orphan cleanup after the rewrite severs the carrier-read chain.
    :param carry_copy_in_conn: The tasklet's carrier-read input connector.
    :param carry_copy_out_conn: The tasklet's output connector.
    """

    out_name: str
    scan_axis: int
    other_indices: list[Any]
    iter_start: Any
    iter_end: Any
    carry_copy_state: SDFGState
    carry_copy_tasklet: nodes.Tasklet
    carry_copy_carry_anchor: nodes.Node
    carry_copy_in_conn: str
    carry_copy_out_conn: str
    accumulate_states: list[SDFGState] = []


class _ScalarCarryScan(NamedTuple):
    """A successfully matched scalar-carry prefix-scan loop (TSVC s3112 family).

    Shape (after ``TrivialTaskletElimination``)::

        acc(read, scalar) ──[acc[0]]──> Tasklet(__out = __acc OP __delta)
                                              ↑
                                       delta source AN reading delta[i + delta_offset, ...]
        Tasklet ──[interm[0]]──> interm(scalar transient) ──[acc[0]]──> acc(write)
        acc(write) ──[out[i + out_offset, ...]]──> out  (per-iter prefix output)

    The carry is the SCALAR ``acc``; the per-iter output ``out`` is read
    from the post-RMW value of ``acc`` (inclusive scan semantics). Each
    iteration computes ``acc_i = acc_{i-1} OP delta[i + delta_offset]`` and
    emits ``out[i + out_offset, ...] = acc_i``.

    Distinct from :class:`_Scan` (array-carry, where the same array name is
    both the carrier and the per-iter output written at offset
    ``out[i + k_w, ...]`` while reading ``out[i + k_r, ...]``). See the
    array-carry tuple's docstring for that companion shape.

    :param op: The associative reduction op (one of :class:`ScanOp`).
    :param acc_name: The scalar accumulator's data name.
    :param out_name: The per-iter output array's data name.
    :param out_scan_axis: Which dimension of ``out`` carries the loop iter.
    :param out_offset: Constant offset on ``out_scan_axis`` (the per-iter
        write subset is ``out[loop_var + out_offset, ...]``).
    :param out_other_indices: ``(axis, sympy_expr)`` for non-iter axes of
        ``out`` (must be loop-invariant), same convention as
        :class:`_Scan.other_indices`.
    :param delta_name: The per-iter delta-gather array's data name.
    :param delta_scan_axis: Which dimension of ``delta`` carries the loop iter.
    :param delta_offset: Constant offset on ``delta_scan_axis``.
    :param delta_other_indices: Non-iter axes of ``delta`` (loop-invariant).
    :param iter_start: Loop start expr.
    :param iter_end: Loop inclusive end expr.
    :param body_state: The single content state inside the loop body.
    :param scan_update_tasklet: Tasklet whose body is ``__out = __acc OP __delta``.
    :param acc_in_conn: The tasklet's accumulator-input connector.
    :param delta_in_conn: The tasklet's delta-input connector.
    :param out_conn: The tasklet's output connector.
    :param acc_read_an: The accumulator's READ AccessNode in the body.
    :param acc_write_an: The accumulator's WRITE AccessNode in the body
        (whose outgoing edge feeds the per-iter ``out`` write).
    :param acc_used_post_loop: ``True`` if any state OUTSIDE the loop body
        reads ``acc`` -- in which case the rewrite emits a post-loop
        writeback ``acc[0] = scan_out[trip - 1]``.
    """

    op: ScanOp
    acc_name: str
    out_name: str
    out_scan_axis: int
    out_offset: Any
    out_other_indices: list[Any]
    delta_name: str
    delta_scan_axis: int
    delta_offset: Any
    delta_other_indices: list[Any]
    iter_start: Any
    iter_end: Any
    body_state: SDFGState
    scan_update_tasklet: nodes.Tasklet
    acc_in_conn: str
    delta_in_conn: str
    out_conn: str
    acc_read_an: nodes.AccessNode
    acc_write_an: nodes.AccessNode
    acc_used_post_loop: bool
    #: ``out`` stores the value ``acc`` holds BEFORE the iteration's update (``out[i] = acc; acc = acc OP d[i]``):
    #: an exclusive scan seeded with ``acc``.
    exclusive: bool = False


@properties.make_properties
@xf.explicit_cf_compatible
class LoopToScan(ppl.Pass):
    """Lift prefix-scan loops to a :class:`Scan` libnode.

    Pattern: a ``LoopRegion`` with a unit-stride loop variable whose single-state body
    holds a single tasklet ``out[i+1, ...] = out[i, ...] OP delta[i+d, ...]`` for one
    of the associative ops ``+``, ``*``, ``max``, ``min``. The write and the carried
    read must address the same array on the same scan axis, the read offset must be
    exactly one less than the write offset, and the non-scan-axis indices must match
    exactly between read and write and must not depend on the loop variable.

    The body must not write any other non-transient array (any such write would
    require ``lastprivate``-style preservation that the rewrite doesn't support).
    """

    CATEGORY: str = "Optimization Preparation"

    interchange_carry_with_map = properties.Property(
        dtype=bool,
        default=False,
        desc=(
            "If True, also detect the Map-wrapped carry shape (outer carry-axis "
            "``LoopRegion`` whose body is a single state containing exactly one "
            "Map -- the post-``LoopToMap`` form of the cloudsc ``for_1133`` "
            "kernel) and lift it via loop interchange: the outer ``LoopRegion`` "
            "becomes the new outer parallel ``Map``, and a per-column 1-D "
            "``Scan`` libnode replaces the carry loop inside. Off by default; "
            "opt in for A/B perf comparison against the unchanged "
            "post-``LoopToMap`` shape (outer carry-``LoopRegion`` + inner "
            "parallel Map)."
        ),
    )

    lift_nested_scan = properties.Property(
        dtype=bool,
        default=False,
        desc=(
            "Controls the NESTED (vector) scan shape ``for j: for i: a[j,i] = "
            "a[j-1,i] OP b[j,i]`` -- a carry loop ``j`` wrapping a data-parallel "
            "inner loop ``i``. With the default ``False`` the lift is REFUSED when "
            "the inner loop is parallelizable: the carry loop is left as a plain "
            "sequential ``LoopRegion`` and the inner loop is mapped by ``LoopToMap`` "
            "(``for j(seq): map[i]``) -- a contiguous unit-stride map with no ``Scan`` "
            "libnode, the preferred shape after ``MinimizeAccessStrides`` interchanges "
            "the unit-stride axis innermost. Set ``True`` to still lift the vector "
            "scan (a ``Scan`` with a Map over the inner axis). Non-parallelizable "
            "inner loops are lifted regardless (there is no map to keep)."
        ),
    )

    target = properties.Property(
        dtype=str,
        default="cpu",
        choices=["cpu", "gpu"],
        desc=(
            "Target policy for the lift, mirroring ``WavefrontSkew.target``. Matching is "
            "target-independent; this decides only whether a match is worth taking. ``'gpu'`` "
            "refuses the CONSTANT-stride residue-class scan, whose exposed width is that "
            "constant -- see :func:`residue_classes_too_narrow_for_gpu` for the measurements."
        ),
    )

    def __init__(
        self,
        interchange_carry_with_map: bool = False,
        lift_nested_scan: bool = False,
        target: str = "cpu",
        only: list[LoopRegion] | None = None,
    ):
        super().__init__()
        self.interchange_carry_with_map = interchange_carry_with_map
        self.lift_nested_scan = lift_nested_scan
        self.target = target
        # When given, only these loops are candidates (the segments a split left behind).
        self._only = only

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.Descriptors | ppl.Modifies.Nodes | ppl.Modifies.Memlets

    def should_reapply(self, _modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self):
        return set()




    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Lift the residual composite-body and scalar-carry loops (see class docstring).

        :returns: The number of loops lifted, or ``None`` when none was.
        """
        count = 0
        # Optional interchange pre-pass (unchanged from the former full ``LoopToScan``): relocate
        # the carry LoopRegion into the per-column Map. Tracked by id so the matcher pass below
        # leaves the relocated loops alone.
        interchanged_loop_ids = set()
        if self._only is not None:
            if not self._only:
                return None
            candidates = {id(loop) for loop in self._only}
            keep = lambda entry: id(entry.loop) in candidates and bool(entry.loop.loop_variable)
        else:
            keep = lambda entry: bool(entry.loop.loop_variable)
        if self.interchange_carry_with_map:
            for loop, parent, owner in [e for e in candidate_loops(sdfg, pipeline_results) if keep(e)]:
                shape = _detect_carry_loop_with_inner_map(loop)
                if shape is None:
                    continue
                relocated = _rewrite_interchange_carry_with_map(shape)
                if relocated is None:
                    continue
                if isinstance(relocated, LoopRegion):
                    interchanged_loop_ids.add(id(relocated))
                count += 1

        for loop, parent, owner in [e for e in index_loops(sdfg) if keep(e)]:
            if id(loop) in interchanged_loop_ids:
                continue
            if loop.pinned_sequential:
                continue
            # The COMPOSITE-BODY shape (cloudsc ``for_1133``): outer body has
            # a carry-copy state + sibling accumulate states writing the same
            # carrier (see :func:`_match_composite_body`).
            comp = _match_composite_body(loop, owner)
            if comp is not None:
                if _lift_nonempty(
                    parent, loop, owner, lambda region: _rewrite_composite_body(region, loop, comp, owner)
                ):
                    count += 1
                    continue
            # The scalar-carry shape (TSVC s3112: scalar accumulator whose post-RMW value is
            # written to a per-iter array slot; see :func:`_match_scalar_carry`).
            sc = _match_scalar_carry(loop, owner)
            if sc is not None:
                _lift_nonempty(parent, loop, owner, lambda region: _rewrite_scalar_carry(region, loop, sc, owner))
                count += 1
                continue
        if count > 0:
            propagate_memlets_sdfg(sdfg)
        return count or None














def fuse_body_states(loop: LoopRegion) -> int:
    """Body-local state fusion: merge adjacent SDFGStates inside ``loop`` when
    the existing ``StateFusionExtended`` transformation would accept the fuse.

    Whole-SDFG ``StateFusion`` doesn't reach into LoopRegion bodies via
    ``match_patterns`` (it's a top-level ``MultiStateTransformation``); this
    helper does the same merge directly on the body. Required for the v5 case
    -- the cloudsc ``pfsqrf`` inner loop's body has two content states joined
    by a no-op iedge that the single-content-state matcher otherwise refuses.

    The safety check delegates to ``StateFusionExtended.can_be_applied``
    rather than re-implementing a hand-rolled subset of its analysis. The
    extended variant already understands RAW / WAW hazards between the two
    states' read/write sets and refuses when the merge would race a sibling
    carried scalar (TSVC s252 ``t = s`` carry after ``a[i] = s + t`` -- the
    s1-reads-``t`` / s2-writes-``t`` pattern collapses into one state with
    no ordering edge between the two ``t`` AccessNodes, and codegen
    schedules the write before the read, breaking the carry).

    :param loop: The LoopRegion to mutate in place.
    :returns: The number of fusions performed.
    """
    owner_sdfg = loop.sdfg
    n_fused = 0
    while True:
        blocks = loop.nodes()
        if not all(isinstance(b, SDFGState) for b in blocks):
            return n_fused
        states = [as_state(b) for b in blocks]
        # Find a fusion candidate: a pair (s1, s2) with one s1->s2 edge, both
        # states non-empty, and the ``StateFusionExtended`` matcher's checks
        # all green. The matcher takes the parent CFG region as ``graph`` and
        # the owning SDFG separately.
        cand = None
        for s1 in states:
            outs = loop.out_edges(s1)
            if len(outs) != 1:
                continue
            e = outs[0]
            if e.data is None:
                continue
            s2 = e.dst
            if not isinstance(s2, SDFGState):
                continue
            if len(loop.in_edges(s2)) != 1:
                continue
            if s1.is_empty() or s2.is_empty():
                continue
            xform = StateFusionExtended()
            xform.first_state = s1
            xform.second_state = s2
            try:
                accepts = xform.can_be_applied(loop, expr_index=0, sdfg=owner_sdfg)
            except Exception:
                accepts = False
            # A verdict of True can be CONDITIONAL: the matcher records the WAR / WAW /
            # seed-before-accumulate orderings its own ``apply`` would then wire as empty
            # happens-before edges. ``_merge_state_into`` below is a plain node-gluing merge that
            # wires none of them, so honouring only the boolean would drop exactly the ordering
            # the verdict was conditioned on -- and gluing a seed write onto the accumulate that
            # reads it back leaves one AccessNode with two unordered writers.
            if not accepts or xform.connections_to_make:
                continue
            cand = (s1, s2, e)
            break
        if cand is None:
            return n_fused
        s1, s2, iedge = cand
        _merge_state_into(s1, s2)
        for oe in list(loop.out_edges(s2)):
            loop.add_edge(s1, oe.dst, oe.data)
            loop.remove_edge(oe)
        loop.remove_edge(iedge)
        loop.remove_node(s2)
        n_fused += 1


def _merge_state_into(s1: SDFGState, s2: SDFGState):
    """Move all of ``s2``'s nodes/edges into ``s1``, gluing same-``data`` AccessNodes
    so dataflow read-after-write order is preserved.

    For each AccessNode in ``s2`` that names data written in ``s1``, the s2 node is
    aliased to the s1 write node (so s2's read sees s1's write). All other s2 nodes
    move to s1 unchanged. Edges are then re-added on s1 using the alias-mapped
    endpoints, and ``s2`` is left empty (the caller removes it from the parent CFG).
    """
    # data -> s1's write-side AccessNode (the one with incoming edges).
    s1_writes = {n.data: n for n in s1.data_nodes() if is_written(s1, n)}
    # Snapshot before mutating: s2's nodes and edges, plus the per-node classification.
    s2_nodes = list(s2.nodes())
    s2_edges = list(s2.edges())
    relocate = {}
    for n in s2_nodes:
        if isinstance(n, nodes.AccessNode) and n.data in s1_writes and s2.out_degree(n) > 0 and s2.in_degree(n) == 0:
            relocate[n] = s1_writes[n.data]
    # Drop s2's edges first (so the upcoming node moves don't leave stale incidences).
    for e in s2_edges:
        s2.remove_edge(e)
    # Move every non-aliased s2 node to s1.
    for n in s2_nodes:
        if n in relocate:
            s2.remove_node(n)
            continue
        s2.remove_node(n)
        s1.add_node(n)
    # Re-add the edges on s1, mapping endpoints through ``relocate``.
    for e in s2_edges:
        src = relocate.get(e.src, e.src)
        dst = relocate.get(e.dst, e.dst)
        s1.add_edge(src, e.src_conn, dst, e.dst_conn, e.data)
























# Loop-interchange path for the Map-wrapped carry shape (cloudsc for_1133).
# Gated by the ``LoopToScan.interchange_carry_with_map`` Property.


class _CarryMapShape(NamedTuple):
    """Description of an outer carry-``LoopRegion`` whose body is a single
    state containing exactly one parallel ``Map``, the post-``LoopToMap``
    shape of the cloudsc ``for_1133`` kernel."""

    loop: LoopRegion  # outer carry-axis LoopRegion (e.g. jk in 1:KLEV)
    parent: ControlFlowRegion  # parent of ``loop`` (insertion site for the rewrite)
    body_state: SDFGState  # the single state inside ``loop``
    map_entry: nodes.MapEntry  # the inner Map's entry (e.g. jl in 0:KLON)
    map_exit: nodes.MapExit
    nsdfg: nodes.NestedSDFG  # the NestedSDFG node inside the Map's scope
    inner_state: SDFGState  # the single state inside ``nsdfg.sdfg``
    inner_scan: _Scan  # the scan-update info derived from inner memlets
    inner_carry_name: (
        str  # ``nsdfg.symbol_mapping`` key bound to the carry axis (may differ from ``loop.loop_variable``)
    )


def _detect_carry_loop_with_inner_map(loop: LoopRegion) -> _CarryMapShape | None:
    """Recognise the Map-wrapped carry shape.

    Required structure:
      - ``loop`` is a ``LoopRegion`` with a unit-stride loop variable (the
        carry axis, e.g. ``jk``).
      - ``loop`` body contains exactly one ``SDFGState`` with computation.
      - That state contains exactly one ``MapEntry``/``MapExit`` pair (the
        parallel axis, e.g. ``jl``) and exactly one ``NestedSDFG`` whose
        outer connections route through that Map.
      - The NestedSDFG body is a single ``SDFGState`` whose memlets refer
        to the carry axis via ``symbol_mapping``.
      - The inner state matches the single-carrier scan-update pattern
        (re-uses :func:`_match_one_carrier`).

    Returns the shape description, or ``None`` if any condition fails.
    """
    # 1. Unit-stride loop variable.
    if not loop.loop_variable:
        return None
    stride = loop_analysis.get_loop_stride(loop)
    if stride is None or stride != 1:
        return None
    iter_start = loop_analysis.get_init_assignment(loop)
    iter_end = loop_analysis.get_loop_end(loop)
    if iter_start is None or iter_end is None:
        return None
    parent = loop.parent_graph
    if parent is None:
        return None
    # 2. Single content state in the body.
    body_blocks = [b for b in loop.nodes() if isinstance(b, SDFGState)]
    if len(body_blocks) != 1 or any(not isinstance(b, SDFGState) for b in loop.nodes()):
        return None
    body_state: SDFGState = body_blocks[0]
    # 3. Exactly one MapEntry, one matching MapExit, and one NestedSDFG.
    map_entries = [n for n in body_state.nodes() if isinstance(n, nodes.MapEntry)]
    map_exits = [n for n in body_state.nodes() if isinstance(n, nodes.MapExit)]
    nsdfgs = [n for n in body_state.nodes() if isinstance(n, nodes.NestedSDFG)]
    if len(map_entries) != 1 or len(map_exits) != 1 or len(nsdfgs) != 1:
        return None
    map_entry, map_exit, nsdfg = map_entries[0], map_exits[0], nsdfgs[0]
    if map_exit.map is not map_entry.map:
        return None
    # The Map must be data-parallel (single iteration variable; symbolic
    # bounds are fine), and the NSDFG must live inside its scope (every
    # path NSDFG -> MapExit and MapEntry -> NSDFG).
    if not any(e.src is map_entry for e in body_state.in_edges(nsdfg)):
        return None
    if not any(e.dst is map_exit for e in body_state.out_edges(nsdfg)):
        return None
    # 4. NSDFG body has a single state.
    inner_sdfg = nsdfg.sdfg
    inner_states = list(inner_sdfg.states())
    if len(inner_states) != 1:
        return None
    inner_state = inner_states[0]
    # 5. Find the single-carrier scan-update pattern inside the inner state.
    # The inner state references the outer carry variable through the NSDFG
    # ``symbol_mapping``. Build a copy of the symbol_mapping inverse so the
    # matcher can look for the outer name's inner alias.
    inner_carry_name = None
    for inner_sym, outer_expr in nsdfg.symbol_mapping.items():
        try:
            outer_syms = {str(s) for s in symbolic.pystr_to_symbolic(str(outer_expr)).free_symbols}
        except Exception:
            outer_syms = {str(outer_expr)}
        if loop.loop_variable in outer_syms:
            inner_carry_name = inner_sym
            break
    if inner_carry_name is None:
        return None
    # 6. Find the single carrier inside the inner state via the inner alias.
    inner_carriers = _find_carried_arrays(inner_state, inner_sdfg, inner_carry_name)
    # ``_find_carried_arrays`` returns the inner descriptor names; map back to
    # outer-side names via the NSDFG's connectors. The matcher restricts to
    # connector-named arrays anyway.
    if len(inner_carriers) != 1:
        return None
    inner_carrier_name = inner_carriers[0]
    # 7. Match the scan-update pattern on the inner state using the inner alias.
    inner_match = _match_one_carrier(inner_carry_name, inner_state, inner_carrier_name, iter_start, iter_end)
    if inner_match is None:
        return None
    return _CarryMapShape(
        loop=loop,
        parent=parent,
        body_state=body_state,
        map_entry=map_entry,
        map_exit=map_exit,
        nsdfg=nsdfg,
        inner_state=inner_state,
        inner_scan=inner_match,
        inner_carry_name=inner_carry_name,
    )


def _rewrite_interchange_carry_with_map(shape: _CarryMapShape) -> LoopRegion | None:
    """Loop-interchange rewrite: relocate the outer carry ``LoopRegion[jk]``
    from outside the inner Map into the NestedSDFG, where it becomes a
    sequential per-thread carry loop.

    Before::

        LoopRegion[jk]
          state
            MapEntry[jl]
              NestedSDFG
                state  -- carry tasklet:  out[jk, jl] = out[jk-1, jl] OP delta[jk, jl]
              MapExit[jl]

    After::

        state                              <-- new parent-graph state
          MapEntry[jl]                     <-- now parallel outer
            NestedSDFG
              LoopRegion[jk]               <-- relocated, runs sequentially per thread
                state  -- same tasklet
            MapExit[jl]

    Zero new buffers, zero new tasklets, zero copies. The carry runs as
    a plain sequential loop INSIDE the parallel Map on the host AND inside
    the GPU kernel per thread; the accumulator lives in a register and the
    array reads/writes go straight to ``pfsqrf`` / ``delta`` global memory.
    """
    parent = shape.parent
    loop = shape.loop
    nsdfg_node = shape.nsdfg
    inner_state = shape.inner_state

    # 1. Create a fresh state in the parent graph that will replace ``loop``.
    new_state = parent.add_state(label=f"{loop.label}_interchanged", is_start_block=(parent.start_block is loop))
    # Rewire interstate edges of the parent around the old LoopRegion -> new state.
    for ie in list(parent.in_edges(loop)):
        parent.add_edge(ie.src, new_state, ie.data)
        parent.remove_edge(ie)
    for oe in list(parent.out_edges(loop)):
        parent.add_edge(new_state, oe.dst, oe.data)
        parent.remove_edge(oe)
    parent.remove_node(loop)
    if parent.start_block is loop:
        parent.start_block = parent.node_id(new_state)

    # 2. Move ALL nodes and edges of the original body state (which holds
    #    the Map + AccessNodes + NSDFG) into ``new_state``.
    body_state = shape.body_state
    for n in list(body_state.nodes()):
        new_state.add_node(n)
    for e in list(body_state.edges()):
        new_state.add_edge(e.src, e.src_conn, e.dst, e.dst_conn, e.data)

    # 3. Inside the NestedSDFG, replace its single state with a new
    #    LoopRegion[carry] whose body is that same single state. This is
    #    the actual interchange: the outer carry-loop becomes the NSDFG's
    #    new top-level CFR, executed per Map thread.
    inner_sdfg = nsdfg_node.sdfg
    carry_var = loop.loop_variable
    # The matched inner alias (``shape.inner_carry_name``, from ``symbol_mapping``) can
    # differ from the outer loop variable's own name. The new LoopRegion below is always
    # named after the OUTER variable (its condition/init/update text says so); re-point
    # every inner reference at that name so the alias is not left dangling.
    if shape.inner_carry_name != carry_var:
        inner_sdfg.replace(shape.inner_carry_name, carry_var)
    # Materialise the loop's init / cond / update statements so they don't
    # share Python objects with the soon-removed outer ``LoopRegion``.
    new_inner_loop = LoopRegion(
        label=f"{carry_var}_inner_carry",
        condition_expr=copy.deepcopy(loop.loop_condition),
        loop_var=carry_var,
        initialize_expr=copy.deepcopy(loop.init_statement),
        update_expr=copy.deepcopy(loop.update_statement),
        inverted=loop.inverted,
    )
    # Move ``inner_state`` (and any other blocks the inner SDFG had) into
    # the new ``LoopRegion``. The inner SDFG already had ``inner_state`` as
    # its only state; we relocate it.
    old_inner_blocks = list(inner_sdfg.nodes())
    old_start = inner_sdfg.start_block
    # Remove inner SDFG -> add the new LoopRegion as its single block ->
    # move the old blocks into the LoopRegion.
    for blk in old_inner_blocks:
        inner_sdfg.remove_node(blk)
    inner_sdfg.add_node(new_inner_loop, is_start_block=True)
    for blk in old_inner_blocks:
        new_inner_loop.add_node(blk, is_start_block=(blk is old_start))

    # 4. The inner SDFG previously had the carry axis coming in via
    #    ``symbol_mapping``, keyed by the MATCHED inner alias (which the rename
    #    above may not have touched -- ``symbol_mapping`` lives on the outer
    #    NestedSDFG node, not inside ``inner_sdfg``). Now the carry axis is OWNED
    #    by the new inner LoopRegion (it's the loop variable), so drop the
    #    symbol_mapping entry to avoid a redundant, now-dangling binding.
    if shape.inner_carry_name in nsdfg_node.symbol_mapping:
        del nsdfg_node.symbol_mapping[shape.inner_carry_name]
    if carry_var in inner_sdfg.symbols:
        # The carry variable is now the loop's own iterator; remove it
        # from the inner SDFG's external symbol set so codegen doesn't
        # expect it as a kernel argument.
        inner_sdfg.symbol_repo.remove(carry_var)

    # 5. Clean up the (now empty) ``body_state``. We can't remove it from
    #    its parent because it's the body of the original LoopRegion which
    #    has just been removed; the orphaned reference is harmless.
    return new_inner_loop


def _walk_back_to_computation(state: SDFGState, sdfg: SDFG, src_node, carrier: str):
    """Walk backward from a non-transient carrier write through transient
    intermediates and identity-assign (``__out = __inp``) tasklets, looking for
    the first non-identity computational tasklet (a BinOp) OR a pure data
    copy from the carrier itself. Returns ``(primary, in_edges, carry_in_edge)``
    where ``primary`` is either a Tasklet (BinOp / identity) or an AccessNode
    (pure data copy from carrier -- the post-TrivialTaskletElimination
    carry-copy shape ``pfsqif -> pfsqif_index -> pfsqif``).

    Stops on any branch / multi-input chain other than the identity-assign
    pattern. The walk's primary purpose is to surface the SAME computational
    binop that the matcher would have seen on a flat body, even when the
    frontend has wrapped the carrier write in an extra ``assign_NN`` copy
    tasklet (the cloudsc ``slice_pfsqXf`` shape) -- and to also accept the
    post-TTE pure-AN-chain form where the assign tasklet has been folded away.
    """
    cur = src_node
    seen = set()
    incoming_edge = None  # edge whose dst is ``cur`` (or last-traversed transient)
    while True:
        if id(cur) in seen:
            return None, [], None
        seen.add(id(cur))
        if isinstance(cur, nodes.AccessNode):
            desc = sdfg.arrays.get(cur.data)
            if desc is None:
                return None, [], None
            if not desc.transient:
                # Non-transient source AccessNode. If it's the carrier itself,
                # we've reached a pure data copy from the carrier -- treat the
                # AN as the primary and the chain's last edge as the carrier
                # read whose subset determines carry-copy vs accumulate
                # classification.
                if cur.data == carrier and incoming_edge is not None:
                    return cur, [incoming_edge], incoming_edge
                return None, [], None
            ins = list(state.in_edges(cur))
            if len(ins) != 1:
                return None, [], None
            incoming_edge = ins[0]
            cur = ins[0].src
            continue
        if isinstance(cur, nodes.Tasklet):
            assign = tasklet_assignment(cur)
            if assign is None:
                return None, [], None
            rhs = assign.value
            ie = [e for e in state.in_edges(cur) if e.data is not None and not e.data.is_empty()]
            # Identity-assign: walk through it (its sole input source is the
            # next node back in the chain).
            if isinstance(rhs, ast.Name) and len(ie) == 1:
                # Stop if this identity-tasklet reads carrier directly (the
                # carry-copy case): return it as the primary so the matcher's
                # carry-copy classification handles it.
                src_name, _src_sub = _resolve_input(state, ie[0])
                if src_name == carrier:
                    return cur, ie, ie[0]
                incoming_edge = ie[0]
                cur = ie[0].src
                continue
            # Non-identity: this is the primary.
            return cur, ie, None
        return None, [], None


def _match_composite_body(loop: LoopRegion, sdfg: SDFG) -> _CompositeBodyScan | None:
    """Detect the composite-body scan shape (cloudsc ``for_1133``).

    The outer body has:
    * a carry-copy state with a single identity-assign tasklet (``__out =
      __inp``) reading the carrier at ``[*, loop_var - 1]`` and writing
      ``[*, loop_var]``; AND
    * at least one accumulate state (possibly inside a nested LoopRegion)
      with a binop tasklet whose carry input is the carrier at ``[*, loop_var]``
      and whose write is also to ``[*, loop_var]`` (read-then-modify the same
      slot, accumulating a delta into the level just initialised by the
      carry-copy).

    Returns the match info if both shapes are present on the SAME carrier,
    otherwise ``None``.
    """
    start = loop_analysis.get_init_assignment(loop)
    end = loop_analysis.get_loop_end(loop)
    stride = loop_analysis.get_loop_stride(loop)
    if start is None or end is None or stride is None or stride != 1:
        return None
    loop_var = loop.loop_variable
    if not loop_var:
        return None
    # Per-carrier collection of write sites with their classification.
    # write_sites[carrier] = [(state, primary_tasklet, w_axis, w_others, kind, in_conn, carry_anchor, carry_read)]
    # kind: 'carry_copy' if the chain into the carrier resolves to a pure read of
    #       carrier at offset -1 (no binop -- identity assign)
    #       'accumulate'  if the chain has a binop tasklet whose carry input
    #       resolves to carrier at offset 0
    write_sites: dict[str, list] = {}
    for state in loop.states():
        # Walk backward from each non-transient AccessNode of any array that
        # has in-edges in this state. The first non-identity tasklet upstream
        # is the "primary" tasklet whose shape determines the kind.
        for an in state.data_nodes():
            if state.in_degree(an) == 0:
                continue
            desc = sdfg.arrays.get(an.data)
            if desc is None or desc.transient:
                continue
            carrier = an.data
            in_edges = list(state.in_edges(an))
            if len(in_edges) != 1:
                continue
            write_subset = in_edges[0].data.subset if in_edges[0].data is not None else None
            if write_subset is None:
                continue
            w_axis, k_w, w_others, w_coef = classify_subset(write_subset, loop_var)
            if w_axis is None or w_coef != 1 or k_w != 0:
                continue
            # Walk back: find the first BinOp tasklet upstream (the
            # computational tasklet) by traversing identity-assign tasklets and
            # transient AccessNodes. The walk stops at the first non-identity
            # tasklet OR returns None if it reaches a non-transient source.
            primary, primary_in_edges, primary_carry_in_edge = _walk_back_to_computation(
                state, sdfg, in_edges[0].src, carrier
            )
            if primary is None:
                continue
            kind = None
            in_conn = None
            carry_anchor = None
            # Special case: primary is an AccessNode (post-TTE pure data copy
            # from the carrier itself). Classify the chain's source-edge
            # subset directly.
            if isinstance(primary, nodes.AccessNode):
                if primary.data != carrier or primary_carry_in_edge is None:
                    continue
                src_subset = primary_carry_in_edge.data.subset
                if src_subset is None:
                    continue
                r_axis, k_r, r_others, r_coef = classify_subset(src_subset, loop_var)
                if r_axis == w_axis and r_coef == 1 and _same_other_indices(r_others, w_others) and k_r is not None:
                    try:
                        diff = int(as_expr(symbolic.simplify(k_w - k_r)))
                    except Exception:
                        diff = None
                    if diff == 1:
                        kind = "carry_copy_pure"
                        # No tasklet to mutate -- the rewrite must replace the
                        # AN-source with a tasklet emitting 0.
                        carry_anchor = primary_carry_in_edge.src
                if kind is not None:
                    read = _carrier_read_edge(state, sdfg, primary_carry_in_edge)
                    write_sites.setdefault(carrier, []).append(
                        (state, primary, w_axis, w_others, kind, in_conn, carry_anchor, read)
                    )
                continue
            # Parse the primary tasklet's body.
            assign = tasklet_assignment(primary)
            if assign is None:
                continue
            rhs = assign.value
            carry_read = None
            # Identity-assign primary: the chain into the carrier is a pure
            # read of carrier at SOME subset. Walk back from primary's input to
            # find the source AccessNode subset.
            if isinstance(rhs, ast.Name) and len(primary_in_edges) == 1:
                ie = primary_in_edges[0]
                src_name, src_subset = _resolve_input(state, ie)
                if src_name == carrier and src_subset is not None:
                    r_axis, k_r, r_others, r_coef = classify_subset(src_subset, loop_var)
                    if r_axis == w_axis and r_coef == 1 and _same_other_indices(r_others, w_others) and k_r is not None:
                        try:
                            diff = int(as_expr(symbolic.simplify(k_w - k_r)))
                        except Exception:
                            diff = None
                        if diff == 1:
                            kind = "carry_copy"
                            in_conn = ie.dst_conn
                            carry_anchor = ie.src
                            carry_read = ie
            # BinOp primary tasklet (the accumulate): two inputs, one is the
            # carrier at offset 0.
            update = scan_update(primary)
            if kind is None and update is not None and update.literal is None and len(primary_in_edges) == 2:
                if update.op == ScanOp.SUM:
                    for ie in primary_in_edges:
                        src_name, src_subset = _resolve_input(state, ie)
                        if src_name != carrier or src_subset is None:
                            continue
                        r_axis, k_r, r_others, r_coef = classify_subset(src_subset, loop_var)
                        if r_axis == w_axis and r_coef == 1 and _same_other_indices(r_others, w_others) and k_r == k_w:
                            kind = "accumulate"
                            carry_read = ie
                            break
            if kind is None:
                continue
            read = _carrier_read_edge(state, sdfg, carry_read)
            write_sites.setdefault(carrier, []).append(
                (state, primary, w_axis, w_others, kind, in_conn, carry_anchor, read)
            )

    # Look for a carrier with EXACTLY one carry-copy + at least one accumulate.
    for carrier, sites in write_sites.items():
        carry_copies = [s for s in sites if s[4] in ("carry_copy", "carry_copy_pure")]
        accumulates = [s for s in sites if s[4] == "accumulate"]
        if len(carry_copies) != 1 or not accumulates:
            continue
        cc_state, cc_tasklet, w_axis, w_others, _, cc_in_conn, cc_anchor, _ = carry_copies[0]
        cc_out_edges = [e for e in cc_state.out_edges(cc_tasklet) if e.data is not None and not e.data.is_empty()]
        if len(cc_out_edges) != 1:
            continue
        cc_out_conn = cc_out_edges[0].src_conn
        # Ensure every accumulate carries the SAME other_indices as the carry-copy
        # (same axis assignments). Composite bodies that write different slots
        # would need per-slot handling; out of scope.
        if not all(_same_other_indices(s[3], w_others) and s[2] == w_axis for s in accumulates):
            continue
        # The accumulates keep adding onto the slot, but into the delta buffer: its other reads would see the delta.
        if _read_survives_rewrite(loop, sdfg, {carrier}, [s[7] for s in sites]):
            continue
        return _CompositeBodyScan(
            out_name=carrier,
            scan_axis=w_axis,
            other_indices=w_others,
            iter_start=start,
            iter_end=end,
            carry_copy_state=cc_state,
            carry_copy_tasklet=cc_tasklet,
            carry_copy_carry_anchor=cc_anchor,
            carry_copy_in_conn=cc_in_conn,
            carry_copy_out_conn=cc_out_conn,
            accumulate_states=[s[0] for s in accumulates],
        )
    return None


def _rewrite_composite_body(parent: ControlFlowRegion, loop: LoopRegion, info: _CompositeBodyScan, sdfg: SDFG) -> bool:
    """Rewrite a composite-body scan into a vector-scan-layout chain.

    The crucial design point: the post-loop ``Scan`` libnode walks its input
    LINEARLY in memory. Reading the carrier's sliced region directly (e.g.
    ``pfsqif[0:KLON, 1:KLEV + 1]`` for the cloudsc shape) gives a NON-contiguous
    walk -- the scan reads past the slice on every row boundary. To keep the
    Scan correct we allocate a FRESH contiguous ``delta_buf`` shaped
    ``[trip, inner_size]`` and mutate the body's carrier writes to land in
    that buffer instead of the carrier. Then the standard ``Scan(stride =
    inner_size)`` + ``Map`` seed-add (the same as the nested-scan rewrite)
    handles the post-loop work over a linearly contiguous buffer.

    Returns ``True`` on successful rewrite, ``False`` if the rewrite cannot
    proceed (e.g. inner-loop range cannot be determined). The caller treats a
    ``False`` return as "skip this loop; try other matchers".
    """

    # Determine the inner-loop variable and its range. The inner var is the
    # symbol in ``other_indices`` whose value comes from an enclosing
    # ``LoopRegion`` (the "column" loop). For cloudsc ``for_1133``,
    # ``other_indices = [(0, jl)]`` and ``jl`` is the iterator of the
    # ``for_jl`` LoopRegion that contains the carry-copy state.
    inner_info = _find_composite_inner_loop_range(info)
    if inner_info is None:
        return False
    inner_var, inner_start, inner_end = inner_info
    inner_size = symbolic.simplify(as_expr(inner_end) - as_expr(inner_start) + 1)

    out_desc = sdfg.arrays[info.out_name]
    trip = _trip(info.iter_start, info.iter_end, SymbolResolver().facts_at(parent))
    delta_buf, _ = sdfg.add_array(
        f"{_DELTA_BUF_PREFIX}{info.out_name}", [trip, inner_size], out_desc.dtype, transient=True, find_new_name=True
    )
    scan_buf, _ = sdfg.add_array(
        f"{_SCAN_BUF_PREFIX}{info.out_name}", [trip, inner_size], out_desc.dtype, transient=True, find_new_name=True
    )

    # The OUTER scan loop variable is ``loop.loop_variable`` (the matched
    # outer ``LoopRegion`` that owns the prefix-scan recurrence). The carry-
    # copy state's immediate parent_graph is typically an INNER LoopRegion
    # (e.g. ``for_jl`` in the cloudsc shape) -- walking up to the first
    # ``LoopRegion`` would land on that inner iterator instead of the outer
    # scan axis.
    outer_var = loop.loop_variable
    if not outer_var:
        return False

    # Mutate carry-copy state: write ``0`` to ``delta_buf[outer-iter_start,
    # inner-inner_start]`` instead of the carrier-copy chain.
    if not _composite_replace_carry_copy(info, delta_buf, outer_var, inner_var, inner_start):
        return False

    # Mutate each accumulate state: redirect every carrier AccessNode + memlet
    # to ``delta_buf`` with the [outer, inner] subset. The read+write at the
    # SAME carrier slot becomes read+write at the SAME delta_buf slot
    # (the accumulator semantic is preserved).
    for acc_state in info.accumulate_states:
        _composite_redirect_carrier_to_delta_buf(acc_state, info, delta_buf, outer_var, inner_var, inner_start)

    # Synthesize a ``_Scan`` info to reuse the nested-scan emit helpers. These
    # produce the [trip, inner_size] Scan + 2-D seed-add Map.
    synth = _Scan(
        op=ScanOp.SUM,
        out_name=info.out_name,
        scan_axis=info.scan_axis,
        k_w=0,
        k_r=-1,
        scan_stride=1,
        other_indices=info.other_indices,
        iter_start=info.iter_start,
        iter_end=info.iter_end,
        body_state=info.carry_copy_state,
        scan_update_tasklet=info.carry_copy_tasklet if isinstance(info.carry_copy_tasklet, nodes.Tasklet) else None,
        carry_in_conn="",
        delta_in_conn=None,
        out_conn="",
        carry_anchor=info.carry_copy_carry_anchor,
        literal_delta=None,
        coef=1,
    )

    out_edges = list(parent.out_edges(loop))
    s_scan = parent.add_state(loop.label + "_scan")
    s_apply = parent.add_state(loop.label + "_scan_apply")
    parent.add_edge(loop, s_scan, dace.InterstateEdge())
    parent.add_edge(s_scan, s_apply, dace.InterstateEdge())
    for e in out_edges:
        parent.remove_edge(e)
        parent.add_edge(s_apply, e.dst, e.data)

    _emit_scan_nested(s_scan, synth, delta_buf, scan_buf, trip, inner_start, inner_end)
    _emit_seed_add_nested(s_apply, sdfg, synth, scan_buf, trip, inner_var, inner_start, inner_end)
    return True


def _find_composite_inner_loop_range(info: _CompositeBodyScan):
    """Find the inner-loop range used by the composite-body carrier writes.

    Walks the parent_graph chain of the carry-copy state for a ``LoopRegion``
    whose ``loop_variable`` appears in ``info.other_indices`` and whose
    iteration is unit-stride. Returns ``(inner_var, inner_start, inner_end)``
    or ``None`` if no such range can be determined.
    """
    other_syms = set()
    for _axis, expr in info.other_indices:
        try:
            for s in symbolic.pystr_to_symbolic(str(expr)).free_symbols:
                other_syms.add(str(s))
        except Exception:
            pass
    cur = info.carry_copy_state.parent_graph
    while cur is not None:
        if isinstance(cur, LoopRegion) and cur.loop_variable in other_syms:
            start = loop_analysis.get_init_assignment(cur)
            end = loop_analysis.get_loop_end(cur)
            stride = loop_analysis.get_loop_stride(cur)
            if start is not None and end is not None and stride == 1:
                return cur.loop_variable, start, end
        cur = cur.parent_graph
    return None


def _composite_replace_carry_copy(
    info: _CompositeBodyScan, delta_buf: str, outer_var: str, inner_var: str, inner_start: Any
) -> bool:
    """Mutate the carry-copy state so its single carrier-write becomes a
    ``0``-emit tasklet writing ``delta_buf[outer_var - iter_start, inner_var
    - inner_start]``. Severs the carrier-read chain entirely.

    Returns ``True`` on success.
    """
    state = info.carry_copy_state
    write_an = _find_carried_write_an(state, info.out_name)
    if write_an is None:
        return False
    # Shared-carrier-chain refusal: the cloudsc ``for_1133`` two-carrier
    # shape chains ``pfsqlf[jk-1] -> pfsqlf_index -> pfsqlf[jk] (written) ->
    # pfsqrf_slice -> pfsqrf[jk]``. The just-written carrier feeds the
    # sibling carrier's slice via an outgoing edge. Removing ``write_an``
    # via the prune walk below would sever the edge, leaving the sibling's
    # slice transient with ``in_degree == 0`` while still read by the
    # sibling write -- silent garbage on the second carrier. The
    # carry-copy state should terminate at ``write_an`` with NO downstream
    # consumers in the same state; downstream consumption happens in a
    # subsequent state (e.g. the inner accumulate LoopRegion). Any
    # outgoing edge from ``write_an`` here signals a sibling-chain hazard
    # and we refuse the lift.
    if state.out_degree(write_an) > 0:
        return False
    write_in_edges = list(state.in_edges(write_an))
    if len(write_in_edges) != 1:
        return False
    write_in = write_in_edges[0]
    state.remove_edge(write_in)
    # Sever the carry-read chain. Walk back through transients pruning
    # nodes that become orphaned.
    src = write_in.src
    if isinstance(src, nodes.Tasklet):
        state.remove_node(src)  # the removal cascades to everything feeding the tasklet
    while isinstance(src, nodes.AccessNode):
        if state.out_degree(src) > 0:
            break
        ins = list(state.in_edges(src))
        next_src = ins[0].src if len(ins) == 1 else None
        for ie in ins:
            state.remove_edge(ie)
        state.remove_node(src)
        src = next_src
    # Remove the original write AN entirely; we'll add a fresh delta_buf AN.
    state.remove_node(write_an)
    # Insert ``0``-emit tasklet writing delta_buf at [outer_idx, inner_idx].
    outer_idx = symbolic.simplify(symbolic.pystr_to_symbolic(outer_var) - info.iter_start)
    inner_idx = symbolic.simplify(symbolic.pystr_to_symbolic(inner_var) - inner_start)
    zero_t = state.add_tasklet(state.label + "_zero", inputs=set(), outputs={"_o"}, code="_o = 0")
    db_an = state.add_write(delta_buf)
    state.add_edge(
        zero_t,
        "_o",
        db_an,
        None,
        mm.Memlet(data=delta_buf, subset=subsets.Range([(outer_idx, outer_idx, 1), (inner_idx, inner_idx, 1)])),
    )
    return True


def _composite_redirect_carrier_to_delta_buf(
    state: SDFGState,
    info: _CompositeBodyScan,
    delta_buf: str,
    outer_var: str,
    inner_var: str,
    inner_start: Any,
):
    """Replace each carrier ``AccessNode`` in ``state`` with a FRESH ``delta_buf``
    ``AccessNode`` and update only the BOUNDARY edges' memlets (the edges that
    touched the carrier AN). Intermediate transients (``pfsqif_index_0`` /
    ``pfsqif_slice_plus_*``) keep their original 1-D scalar-slice shapes and
    their interior memlets stay untouched. Element counts match (1 -> 1) on
    every boundary edge, so the post-rewrite SDFG validates and codegens
    correctly.
    """
    outer_idx = symbolic.simplify(symbolic.pystr_to_symbolic(outer_var) - info.iter_start)
    inner_idx = symbolic.simplify(symbolic.pystr_to_symbolic(inner_var) - inner_start)
    new_subset = subsets.Range([(outer_idx, outer_idx, 1), (inner_idx, inner_idx, 1)])
    carrier_ans = [n for n in list(state.nodes()) if isinstance(n, nodes.AccessNode) and n.data == info.out_name]
    for an in carrier_ans:
        # Create the fresh delta_buf AN to replace this carrier endpoint.
        new_an = state.add_access(delta_buf)
        # Move every in-edge to the new AN with a re-subset memlet.
        for e in list(state.in_edges(an)):
            state.remove_edge(e)
            state.add_edge(e.src, e.src_conn, new_an, None, mm.Memlet(data=delta_buf, subset=copy.deepcopy(new_subset)))
        # Move every out-edge from the new AN with a re-subset memlet.
        for e in list(state.out_edges(an)):
            state.remove_edge(e)
            state.add_edge(new_an, None, e.dst, e.dst_conn, mm.Memlet(data=delta_buf, subset=copy.deepcopy(new_subset)))
        state.remove_node(an)


def _match_scalar_carry(loop: LoopRegion, sdfg: SDFG) -> _ScalarCarryScan | None:
    """Match the scalar-carry prefix-scan shape (TSVC s3112).

    Shape::

        acc(read) → Tasklet(__out = __acc OP __delta) → acc(write) → out[i + d, ...]
                              ↑
                       delta source AN at delta[i + d', ...]

    Where:

    * ``acc`` is a transient ``Scalar`` (or length-1 ``Array``) read+written in
      the body via a single RMW tasklet.
    * The post-RMW value of ``acc`` (its write AN) feeds a SINGLE per-iter
      write of one non-transient array ``out`` at ``out[loop_var + out_offset,
      ...]`` (possibly via TrivialTaskletElimination-folded AN-AN copies).
    * The op is one of ``+`` / ``*`` / ``max`` / ``min``.
    * The delta arrives via a non-transient array ``delta[loop_var + d', ...]``
      (gathered into a transient slice; same shape as the array-carry matcher's
      ``_resolve_input``).
    * The body must not write any other non-transient array.

    Refusals:

    * Loop stride != 1 (mirrors array-carry matcher).
    * Body has any block other than the single content state (no nested
      LoopRegion / ConditionalBlock).
    * ``acc`` not a transient scalar / length-1 array.
    * Multiple writes to ``acc`` in the body (only single-RMW chains).
    * Multiple writes from ``acc`` to per-iter outputs (more than one prefix
      emitter is out of scope for v1).
    * The non-RMW reader of ``acc`` is anything other than the per-iter
      output write -- e.g. ``c[i] = sum * 2`` would refuse.
    """
    start = loop_analysis.get_init_assignment(loop)
    end = loop_analysis.get_loop_end(loop)
    stride = loop_analysis.get_loop_stride(loop)
    if start is None or end is None or stride is None or stride != 1:
        return None

    state, inner_loop = _descend_to_content_state(loop)
    if state is None or inner_loop is not None or state.parent_graph is not loop:
        return None  # v1 keeps narrow on flat bodies; nested-scalar-carry is a follow-up.
    for n in state.nodes():
        if not isinstance(n, (nodes.Tasklet, nodes.AccessNode)):
            return None

    loop_var = loop.loop_variable

    # 1. Find a transient scalar accumulator with the RMW shape.
    candidates: list[_ScalarCarryScan] = []
    for acc_name in _find_scalar_carry_candidates(state, sdfg):
        m = _match_one_scalar_carry(loop, sdfg, state, acc_name, start, end, loop_var)
        if m is not None:
            candidates.append(m)
    if len(candidates) != 1:
        return None
    info = candidates[0]

    # 2. Body must not write any non-transient array other than ``info.out_name``. The rewrite drops the loop, so a
    # transient it fills besides the scan is lost too, unless nothing reads it afterwards.
    for n in state.data_nodes():
        if state.in_degree(n) == 0 or n.data in (info.acc_name, info.out_name):
            continue
        desc = sdfg.arrays.get(n.data)
        if desc is None or not desc.transient or _acc_used_outside_body(sdfg, n.data, state):
            return None
    return info


def _find_scalar_carry_candidates(state: SDFGState, sdfg: SDFG) -> list[str]:
    """Names of transient scalars (or length-1 arrays) read AND written in
    ``state`` -- the candidate accumulators. Sorted for determinism.
    """
    candidates: set = set()
    reads: set = set()
    writes: set = set()
    for n in state.data_nodes():
        desc = sdfg.arrays.get(n.data)
        if desc is None or not desc.transient:
            continue
        is_scalar = scalar_like(desc)
        if not is_scalar:
            continue
        candidates.add(n.data)
        if is_written(state, n):
            writes.add(n.data)
        if state.out_degree(n) > 0:
            reads.add(n.data)
    return sorted(candidates & reads & writes)


def _match_one_scalar_carry(
    loop: LoopRegion, sdfg: SDFG, state: SDFGState, acc_name: str, iter_start: Any, iter_end: Any, loop_var: str
) -> _ScalarCarryScan | None:
    """Match the scalar-carry shape for one candidate accumulator ``acc_name``.

    Returns ``None`` on any refusal.
    """
    # Locate the unique READ AN (in_degree == 0, out_degree > 0) and unique WRITE
    # AN (in_degree > 0, out_degree > 0 -- the write AN also feeds the per-iter
    # output, so out_degree must be > 0; pure sink ANs are not the target shape).
    read_an: nodes.AccessNode | None = None
    write_an: nodes.AccessNode | None = None
    sink_an: nodes.AccessNode | None = None
    for n in state.data_nodes():
        if n.data != acc_name:
            continue
        in_d, out_d = state.in_degree(n), state.out_degree(n)
        if in_d == 0 and out_d > 0:
            if read_an is not None:
                return None
            read_an = n
        elif in_d > 0 and out_d > 0:
            if write_an is not None:
                return None
            write_an = n
        elif in_d > 0 and out_d == 0:
            # Pure sink AN: the post-RMW value feeds no output. A scan only when the PRE-RMW value does (exclusive);
            # otherwise a plain reduction, LoopToReduce's job.
            if sink_an is not None:
                return None
            sink_an = n
        # in_d == 0 and out_d == 0 -- isolated AN, ignore.
    exclusive = write_an is None and sink_an is not None
    if exclusive:
        write_an = sink_an
    elif sink_an is not None:
        return None
    if read_an is None or write_an is None:
        return None

    # Walk back from the WRITE AN through copy chain to find the RMW tasklet.
    tasklet, acc_in_conn, delta_in_conn, out_conn, op = _trace_back_to_rmw_tasklet(state, write_an, acc_name)
    if tasklet is None or acc_in_conn is None or delta_in_conn is None or out_conn is None or op is None:
        return None

    # The acc_in_conn's source must trace back (through copies) to the READ AN.
    acc_in_edges = [e for e in state.in_edges(tasklet) if e.dst_conn == acc_in_conn]
    if len(acc_in_edges) != 1:
        return None
    if not _input_traces_to(state, acc_in_edges[0].src, read_an):
        return None

    # The delta_in_conn's source must trace back to a per-iter gather of a
    # non-transient array at offset ``delta[loop_var + d', ...]``.
    delta_in_edges = [e for e in state.in_edges(tasklet) if e.dst_conn == delta_in_conn]
    if len(delta_in_edges) != 1:
        return None
    delta_info = _resolve_per_iter_gather(state, delta_in_edges[0], sdfg, loop_var)
    if delta_info is None:
        return None
    delta_name, delta_axis, delta_offset, delta_others = delta_info
    if delta_others is None:
        return None

    # The WRITE AN's out-edges feed exactly one per-iter array write; for an exclusive scan the READ AN's do, besides
    # the edge into the update.
    if exclusive:
        write_out_edges = [
            e for e in state.out_edges(read_an) if not e.data.is_empty() and not _feeds(state, e.dst, tasklet)
        ]
    else:
        write_out_edges = list(state.out_edges(write_an))
    if len(write_out_edges) != 1:
        return None
    out_info = _resolve_per_iter_write(state, write_out_edges[0], sdfg, loop_var)
    if out_info is None:
        return None
    out_name, out_axis, out_offset, out_others = out_info
    if delta_name == out_name:
        # In place: the scan reads the array as it was before the loop, so no iteration may read a slot an earlier one
        # (or, exclusively, the same one) has stored to. ``delta_axis``/``delta_others`` say which slots those are.
        ahead = symbolic.simplify(delta_offset - out_offset)
        if (
            delta_axis != out_axis
            or not _same_other_indices(delta_others, out_others)
            or not as_basic(ahead).is_Integer
            or int(as_expr(ahead)) < (1 if exclusive else 0)
        ):
            return None

    # Check if ``acc`` is read outside this loop's body (any other state of any
    # nested SDFG, or any interstate edge condition/assignments). When true the
    # rewrite emits a post-loop writeback to preserve the final value.
    acc_used_post_loop = _acc_used_outside_body(sdfg, acc_name, state) or _repeated_by_a_loop(loop)

    return _ScalarCarryScan(
        op=op,
        acc_name=acc_name,
        out_name=out_name,
        out_scan_axis=out_axis,
        out_offset=out_offset,
        out_other_indices=out_others,
        delta_name=delta_name,
        delta_scan_axis=delta_axis,
        delta_offset=delta_offset,
        delta_other_indices=delta_others,
        iter_start=iter_start,
        iter_end=iter_end,
        body_state=state,
        scan_update_tasklet=tasklet,
        acc_in_conn=acc_in_conn,
        delta_in_conn=delta_in_conn,
        out_conn=out_conn,
        acc_read_an=read_an,
        acc_write_an=write_an,
        acc_used_post_loop=acc_used_post_loop,
        exclusive=exclusive,
    )


def _trace_back_to_rmw_tasklet(state: SDFGState, write_an: nodes.AccessNode, acc_name: str):
    """Walk back from ``write_an`` through at most one transient single-use
    intermediate scalar AN to the RMW tasklet. Returns
    ``(tasklet, acc_in_conn, delta_in_conn, out_conn, op)`` on success or
    ``(None, None, None, None, None)`` on any refusal.
    """
    ins = list(state.in_edges(write_an))
    if len(ins) != 1:
        return None, None, None, None, None
    src = ins[0].src
    # Optional one-hop intermediate transient scalar AN.
    if isinstance(src, nodes.AccessNode):
        sub_ins = list(state.in_edges(src))
        if len(sub_ins) != 1 or state.out_degree(src) != 1:
            return None, None, None, None, None
        src = sub_ins[0].src
    if not isinstance(src, nodes.Tasklet):
        return None, None, None, None, None
    tasklet = src

    # The tasklet body: ``__out = __acc OP __delta`` (or ``op(a, b)`` call)
    update = scan_update(tasklet)
    if update is None or update.literal is not None:
        return None, None, None, None, None
    out_conn, op = update.out_conn, update.op

    # Identify which input connector is the accumulator by tracing each input
    # edge's source back: the one whose source AN is ``acc_name`` is __acc.
    in_data_edges = [e for e in state.in_edges(tasklet) if e.data is not None and not e.data.is_empty()]
    if len(in_data_edges) != 2:
        return None, None, None, None, None
    acc_conn: str | None = None
    delta_conn: str | None = None
    for e in in_data_edges:
        if _source_is_acc(state, e.src, acc_name):
            if acc_conn is not None:
                return None, None, None, None, None
            acc_conn = e.dst_conn
        else:
            delta_conn = e.dst_conn
    if acc_conn is None or delta_conn is None:
        return None, None, None, None, None
    if {acc_conn, delta_conn} != set(update.operands):
        return None, None, None, None, None
    return tasklet, acc_conn, delta_conn, out_conn, op


def _feeds(state: SDFGState, node, target) -> bool:
    """Whether ``node`` is ``target`` or reaches it along copies (access nodes and copy tasklets)."""
    seen = set()
    while node not in seen:
        seen.add(node)
        if node is target:
            return True
        if not (isinstance(node, nodes.AccessNode) or _identity_input(state, node) is not None):
            return False
        outs = data_out_edges(state, node)
        if len(outs) != 1:
            return False
        node = outs[0].dst
    return False


def _identity_input(state: SDFGState, node) -> Any:
    """The one data edge into ``node`` when it is a copy tasklet (``out = in``), else ``None``."""
    if not isinstance(node, nodes.Tasklet) or len(node.out_connectors) != 1:
        return None
    ins = [e for e in state.in_edges(node) if e.data is not None and not e.data.is_empty()]
    if len(ins) != 1 or len(node.in_connectors) != 1:
        return None
    assign = tasklet_assignment(node)
    if assign is None:
        return None
    target, value = assign.targets[0], assign.value
    if not (isinstance(target, ast.Name) and target.id in node.out_connectors):
        return None
    if not (isinstance(value, ast.Name) and value.id == ins[0].dst_conn):
        return None
    return ins[0]


def _source_is_acc(state: SDFGState, src, acc_name: str) -> bool:
    """``True`` iff ``src`` is, or traces back through identity transient ANs to,
    an AccessNode of ``acc_name``."""
    cur = src
    seen = set()
    while cur not in seen:
        seen.add(cur)
        if isinstance(cur, nodes.AccessNode):
            if cur.data == acc_name:
                return True
            ins = list(state.in_edges(cur))
            if len(ins) != 1:
                return False
            cur = ins[0].src
            continue
        copied = _identity_input(state, cur)
        if copied is None:
            return False
        cur = copied.src
    return False


def _input_traces_to(state: SDFGState, src, target_an: nodes.AccessNode) -> bool:
    """``True`` iff ``src`` is ``target_an`` directly, or transitively via
    transient AN passthroughs (in=1, out=1) lands at ``target_an``."""
    cur = src
    seen = set()
    while cur not in seen:
        seen.add(cur)
        if cur is target_an:
            return True
        if not isinstance(cur, nodes.AccessNode):
            copied = _identity_input(state, cur)
            if copied is None:
                return False
            cur = copied.src
            continue
        ins = list(state.in_edges(cur))
        if len(ins) != 1:
            return False
        cur = ins[0].src
    return False


def _resolve_per_iter_gather(state: SDFGState, edge, sdfg: SDFG, loop_var: str):
    """Trace ``edge`` (a tasklet input edge) back through transient ANs to the
    source non-transient array and the gather subset. Returns
    ``(arr_name, scan_axis, scan_offset, other_indices)`` or ``None`` if the
    subset doesn't classify as a loop-variable affine-axis-with-offset gather.

    The gather's array-level subset lives on the edge connecting the source
    non-transient AN to the first transient intermediate (memlet
    ``data=arr, subset=arr[...]``), not on any later edge in the chain --
    transient-to-tasklet edges carry ``data=transient, subset=[0]`` after
    ``TrivialTaskletElimination`` folds the copy tasklets.
    """
    cur = edge.src
    last_edge = edge
    seen = set()
    while cur not in seen:
        seen.add(cur)
        if not isinstance(cur, nodes.AccessNode):
            copied = _identity_input(state, cur)
            if copied is None:
                return None
            last_edge = copied
            cur = copied.src
            continue
        desc = sdfg.arrays.get(cur.data)
        if desc is None:
            return None
        # A transient the body only reads is as good a source as an argument
        read_only = state.in_degree(cur) == 0 and not any(
            dn.data == cur.data and is_written(state, dn) for dn in state.data_nodes()
        )
        if not desc.transient or (read_only and classify_subset(last_edge.data.subset, loop_var)[0] is not None):
            # Reached the non-transient source. The array-level gather subset
            # is on ``last_edge`` (the most recent edge we traversed: it goes
            # from this source AN to the first transient intermediate; its
            # memlet's ``data`` is the source array's name).
            sub = last_edge.data.subset if last_edge.data is not None else None
            if sub is None or required(last_edge.data).data != cur.data:
                # Fall back: check the AN's out-edge (chain start) for the
                # case where the chain has zero transient hops -- the tasklet
                # reads directly from the non-transient.
                sub = last_edge.data.subset if last_edge.data is not None else None
                if sub is None:
                    return None
            scan_axis, offset, others, coef = classify_subset(sub, loop_var)
            if scan_axis is None or coef != 1:
                return None
            return cur.data, scan_axis, offset, others
        ins = data_in_edges(state, cur)
        if len(ins) != 1:
            return None
        last_edge = ins[0]
        cur = last_edge.src
    return None


def _resolve_per_iter_write(state: SDFGState, edge, sdfg: SDFG, loop_var: str):
    """Trace ``edge`` (an out-edge of the acc-write AN) forward through any
    transient pass-through ANs to the destination non-transient array, and
    classify the write subset on the loop iterator. Returns
    ``(arr_name, scan_axis, offset, other_indices)`` or ``None`` if no
    well-defined per-iter write reaches a non-transient destination.

    Refuses when:

    * the destination's subset on ``loop_var`` doesn't have the affine
      single-point shape ``(loop_var + const, ...)`` on exactly one axis;
    * the chain ever splits / hits a tasklet (anything other than direct
      AN-AN memlets to passthrough transients).
    """
    cur_edge = edge
    seen = set()
    while True:
        dst = cur_edge.dst
        if dst in seen:
            return None
        seen.add(dst)
        if isinstance(dst, nodes.AccessNode):
            desc = sdfg.arrays.get(dst.data)
            if desc is None:
                return None
            if not desc.transient:
                sub = cur_edge.data.subset
                if sub is None:
                    return None
                scan_axis, offset, others, coef = classify_subset(sub, loop_var)
                if scan_axis is None or coef != 1:
                    return None
                return dst.data, scan_axis, offset, others
            # passthrough transient: continue along the unique out-edge.
            if state.out_degree(dst) != 1:
                return None
            cur_edge = list(state.out_edges(dst))[0]
            continue
        if _identity_input(state, dst) is None or state.out_degree(dst) != 1:
            return None
        cur_edge = list(state.out_edges(dst))[0]


def _repeated_by_a_loop(loop: LoopRegion) -> bool:
    """Whether a loop around ``loop`` runs it again: its next run reads what this one left in the accumulator."""
    parent = loop.parent_graph
    while parent is not None and not isinstance(parent, LoopRegion):
        parent = parent.parent_graph
    return parent is not None


















































































































def _rewrite_scalar_carry(parent: ControlFlowRegion, loop: LoopRegion, info: _ScalarCarryScan, sdfg: SDFG):
    """Rewrite a scalar-carry prefix-scan loop into three sibling states.

    1. **delta-build** -- Map over the iter range copying
       ``delta[i + delta_offset, ...]`` into a fresh 1-D transient
       ``_scan_in_<out>[i - iter_start]``.
    2. **scan** -- :class:`Scan` libnode reading ``_scan_in_<out>`` with init
       connector wired to ``acc[0]`` (the accumulator's value at loop entry),
       writing inclusive prefix into ``_scan_out_<out>``.
    3. **out-write** -- Map over the iter range copying
       ``_scan_out_<out>[i - iter_start]`` into ``out[i + out_offset, ...]``.

    If ``info.acc_used_post_loop`` is ``True``, a fourth state writes the
    last scan output ``_scan_out_<out>[trip - 1]`` back into ``acc[0]`` so
    downstream readers of ``acc`` see the final running value (matches the
    pre-rewrite sequential post-loop scalar value).
    """

    out_desc = sdfg.arrays[info.out_name]
    delta_desc = sdfg.arrays[info.delta_name]
    acc_desc = sdfg.arrays[info.acc_name]
    trip = _trip(info.iter_start, info.iter_end, SymbolResolver().facts_at(parent))

    # Staging elision. The delta build and the out-write are PURE COPIES whenever the delta source
    # and the output already ARE the contiguous 1-D runs the libnode's connectors want, and
    # materialising them costs four extra DRAM streams around a scan whose own traffic is 1R + 1W.
    # On a bandwidth-bound kernel that is the entire runtime -- s3112 measured 0.41x of the
    # sequential loop at LEN_1D = 8257536, where ``scan.hpp``'s own numbers put the best possible
    # scan at 1.3x, so no scan kernel can recover it and only dropping the copies can.
    in_span = contiguous_scan_span(
        delta_desc,
        info.delta_scan_axis,
        info.delta_other_indices,
        symbolic.simplify(info.iter_start + info.delta_offset),
        trip,
    )
    if delta_desc.dtype != out_desc.dtype:
        in_span = None  # the copy also CONVERTS: the buffer carries the output dtype, the source does not
    out_span = contiguous_scan_span(
        out_desc, info.out_scan_axis, info.out_other_indices, symbolic.simplify(info.iter_start + info.out_offset), trip
    )
    if info.exclusive:
        # A single exclusive chain seeds from the op's identity (``Scan``'s contract), so the seed is added on the
        # way to the output.
        out_span = None
    if in_span is not None and out_span is not None and info.delta_name == info.out_name:
        # Aliased delta and output keep one buffer: the blocked scan folds and then writes the same
        # block, so reading straight out of the array it is writing is not a shape scan.hpp promises.
        in_span = None

    delta_buf = None
    if in_span is None:
        delta_buf, _ = sdfg.add_array(
            f"{_DELTA_BUF_PREFIX}{info.out_name}", [trip], out_desc.dtype, transient=True, find_new_name=True
        )
        in_span = subsets.Range([(0, trip - 1, 1)])
    scan_buf = None
    if out_span is None:
        scan_buf, _ = sdfg.add_array(
            f"{_SCAN_BUF_PREFIX}{info.out_name}", [trip], out_desc.dtype, transient=True, find_new_name=True
        )
        out_span = subsets.Range([(0, trip - 1, 1)])

    in_edges = list(parent.in_edges(loop))
    out_edges = list(parent.out_edges(loop))
    is_start = parent.start_block is loop
    s_scan = parent.add_state(loop.label + "_scan_op")
    head_state = s_scan
    if delta_buf is not None:
        s_build = parent.add_state(loop.label + "_scan_build")
        parent.add_edge(s_build, s_scan, dace.InterstateEdge())
        head_state = s_build
    tail_state = s_scan
    if scan_buf is not None:
        s_write = parent.add_state(loop.label + "_scan_write")
        parent.add_edge(s_scan, s_write, dace.InterstateEdge())
        tail_state = s_write
    if info.acc_used_post_loop and loop_analysis._provably_le(1, trip, SymbolResolver().facts_at(parent)):
        s_acc_post = parent.add_state(loop.label + "_scan_acc_post")
        parent.add_edge(tail_state, s_acc_post, dace.InterstateEdge())
        tail_state = s_acc_post
    elif info.acc_used_post_loop:
        # A loop that may not run leaves the accumulator at its seed
        ran = ConditionalBlock(loop.label + "_scan_acc_post_ran", sdfg=sdfg, parent=parent)
        parent.add_node(ran)
        parent.add_edge(tail_state, ran, dace.InterstateEdge())
        branch = ControlFlowRegion(loop.label + "_scan_acc_post_branch", sdfg=sdfg, parent=ran)
        ran.add_branch(CodeBlock(f"({symbolic.symstr(trip)}) > 0"), branch)
        s_acc_post = branch.add_state(loop.label + "_scan_acc_post", is_start_block=True)
        tail_state = ran
    # Reroute predecessors of the loop to ``s_build`` and successors of the
    # loop from ``tail_state`` BEFORE removing the loop node; otherwise the
    # new states would be unreachable / dangling.
    #
    # ``e.data`` is the original :class:`InterstateEdge` object -- passing it
    # through ``add_edge`` preserves any iedge assignments (the symbol
    # bindings the pipeline cascades onto loop boundary edges) verbatim.
    # Conditions are intentionally not duplicated -- canonicalize pipeline
    # callers run after structural cleanup, which strips any non-trivial
    # condition off loop-boundary iedges.
    for e in in_edges:
        parent.remove_edge(e)
        parent.add_edge(e.src, head_state, e.data)
    for e in out_edges:
        parent.remove_edge(e)
        parent.add_edge(tail_state, e.dst, e.data)

    if delta_buf is not None:
        _emit_scalar_carry_delta_build(s_build, sdfg, info, delta_buf)
    _emit_scalar_carry_scan(
        s_scan, sdfg, info, delta_buf or info.delta_name, in_span, scan_buf or info.out_name, out_span
    )
    if scan_buf is not None:
        _emit_scalar_carry_out_write(s_write, sdfg, info, scan_buf, trip)
    if info.acc_used_post_loop:
        # The final running value is the LAST element the scan wrote, wherever it landed. An exclusive scan's last
        # output (seed included) precedes the last update, which the writeback applies.
        if info.exclusive:
            out_desc = sdfg.arrays[info.out_name]
            final = symbolic.simplify(info.iter_end + info.out_offset)
            last_out = _build_subset(out_desc, info.out_scan_axis, final, info.out_other_indices)
            last_delta = symbolic.simplify(in_span[0][1])
            _emit_scalar_carry_acc_post(
                s_acc_post, info, info.out_name, last_out, delta_buf or info.delta_name, last_delta
            )
        else:
            last = symbolic.simplify(out_span[0][1])
            _emit_scalar_carry_acc_post(s_acc_post, info, scan_buf or info.out_name, subsets.Range([(last, last, 1)]))

    # Remove the original loop now that its semantics are captured by the new states.
    parent.remove_node(loop)
    if is_start:
        parent.start_block = parent.node_id(head_state)


#: The combine of two values under each scalar op, as tasklet code.
_SCAN_OP_TO_EXPR = {
    ScanOp.SUM: "{a} + {b}",
    ScanOp.PRODUCT: "{a} * {b}",
    ScanOp.MIN: "min({a}, {b})",
    ScanOp.MAX: "max({a}, {b})",
}


def _emit_scalar_carry_delta_build(state: SDFGState, sdfg: SDFG, info: _ScalarCarryScan, delta_buf: str):
    """Map ``_i`` over ``[0, trip)`` copying
    ``delta[iter_start + _i + delta_offset, ...]`` into ``delta_buf[_i]``."""
    trip = _trip(info.iter_start, info.iter_end, sdfg.facts())
    delta_desc = sdfg.arrays[info.delta_name]
    _i = symbolic.pystr_to_symbolic("_i")
    delta_axis_expr = symbolic.simplify(info.iter_start + _i + info.delta_offset)
    delta_subset = _build_subset(delta_desc, info.delta_scan_axis, delta_axis_expr, info.delta_other_indices)
    state.add_mapped_tasklet(
        f"{state.label}_tasklet",
        {"_i": f"0:{trip}"},
        {"__d": mm.Memlet(data=info.delta_name, subset=delta_subset)},
        "__o = __d",
        {"__o": mm.Memlet(data=delta_buf, subset=subsets.Range([(_i, _i, 1)]))},
        external_edges=True,
    )


def _emit_scalar_carry_scan(
    state: SDFGState,
    sdfg: SDFG,
    info: _ScalarCarryScan,
    in_name: str,
    in_span: subsets.Range,
    out_name: str,
    out_span: subsets.Range,
):
    """Run the ``Scan`` libnode with the accumulator's pre-loop value wired into
    the optional ``_scan_init`` connector. Inclusive semantics +
    ``acc[0]`` seed make ``out[i] = acc_initial OP in[0] OP ... OP in[i]``.

    ``in_name`` / ``out_name`` are the staging buffers, or the delta source and the output array
    themselves when :func:`contiguous_scan_span` found the copies around them to be redundant;
    ``in_span`` / ``out_span`` are the matching subsets either way.

    The seed is read into a per-instance scalar transient to keep the libnode's
    init-connector edge a clean Scalar memlet (the same pattern
    :func:`emit_direct_write_scan` uses). An exclusive scan runs unseeded and the
    out-write adds the seed (:func:`_emit_scalar_carry_out_write`).
    """
    node = Scan(name=f"{state.label}_op", op=info.op, exclusive=info.exclusive)
    state.add_node(node)
    delta_read = state.add_read(in_name)
    scan_write = state.add_write(out_name)
    state.add_edge(delta_read, None, node, INPUT_CONNECTOR_NAME, mm.Memlet(data=in_name, subset=copy.deepcopy(in_span)))
    state.add_edge(
        node, OUTPUT_CONNECTOR_NAME, scan_write, None, mm.Memlet(data=out_name, subset=copy.deepcopy(out_span))
    )
    if info.exclusive:
        return
    node.add_in_connector(INIT_CONNECTOR_NAME)
    acc_desc = sdfg.arrays[info.acc_name]
    seed_name, _ = sdfg.add_scalar(
        f"{_SEED_SCALAR_PREFIX}{info.out_name}", acc_desc.dtype, transient=True, find_new_name=True
    )
    acc_read = state.add_read(info.acc_name)
    seed_an = state.add_access(seed_name)

    state.add_edge(
        acc_read,
        None,
        seed_an,
        None,
        mm.Memlet(data=info.acc_name, subset=subsets.Range([(0, 0, 1)]), other_subset=subsets.Range([(0, 0, 1)])),
    )
    state.add_edge(
        seed_an, None, node, INIT_CONNECTOR_NAME, mm.Memlet(data=seed_name, subset=subsets.Range([(0, 0, 1)]))
    )


def _emit_scalar_carry_out_write(state: SDFGState, sdfg: SDFG, info: _ScalarCarryScan, scan_buf: str, trip: Any):
    """Map ``_i`` over ``[0, trip)`` copying ``scan_buf[_i]`` into
    ``out[iter_start + _i + out_offset, ...]``."""
    out_desc = sdfg.arrays[info.out_name]
    _i = symbolic.pystr_to_symbolic("_i")
    out_axis_expr = symbolic.simplify(info.iter_start + _i + info.out_offset)
    out_subset = _build_subset(out_desc, info.out_scan_axis, out_axis_expr, info.out_other_indices)
    inputs = {"__v": mm.Memlet(data=scan_buf, subset=subsets.Range([(_i, _i, 1)]))}
    code = "__o = __v"
    if info.exclusive:
        # The scan ran unseeded; the accumulator's value on entry is its seed
        inputs["__s"] = mm.Memlet(data=info.acc_name, subset=subsets.Range([(0, 0, 1)]))
        code = f"__o = {_SCAN_OP_TO_EXPR[info.op].format(a='__s', b='__v')}"
    state.add_mapped_tasklet(
        f"{state.label}_tasklet",
        {"_i": f"0:{trip}"},
        inputs,
        code,
        {"__o": mm.Memlet(data=info.out_name, subset=out_subset)},
        external_edges=True,
    )


def _emit_scalar_carry_acc_post(
    state: SDFGState,
    info: _ScalarCarryScan,
    scan_name: str,
    last: subsets.Range,
    delta_name: str | None = None,
    last_delta: Any = None,
):
    """Copy the scan's LAST written element into ``acc[0]`` so downstream readers of
    ``acc`` see the post-loop running value. Single-tasklet state, no Map (it's
    a scalar move). ``scan_name``/``last`` name the staging buffer's final slot, or the output
    array's, when the buffer was elided. For an exclusive scan, ``delta_name[last_delta]`` is the
    last update, combined into the written value."""
    scan_read = state.add_read(scan_name)
    acc_write = state.add_write(info.acc_name)
    inputs = {"__v"} if last_delta is None else {"__v", "__d"}
    code = "__o = __v" if last_delta is None else f"__o = {_SCAN_OP_TO_EXPR[info.op].format(a='__v', b='__d')}"
    t = state.add_tasklet(
        name=f"{state.label}_writeback",
        inputs=inputs,
        outputs={"__o"},
        code=code,
        language=dtypes.Language.Python,
    )
    if last_delta is not None:
        state.add_edge(
            state.add_read(delta_name),
            None,
            t,
            "__d",
            mm.Memlet(data=delta_name, subset=subsets.Range([(last_delta, last_delta, 1)])),
        )
    state.add_edge(scan_read, None, t, "__v", mm.Memlet(data=scan_name, subset=copy.deepcopy(last)))
    state.add_edge(t, "__o", acc_write, None, mm.Memlet(data=info.acc_name, subset=subsets.Range([(0, 0, 1)])))


# AFFINE (first-order linear) recurrence: ``out[i + k_w] = c(i) * out[i + k_w - 1] + d(i)``
# Everything above lifts a loop whose carry is a VALUE combined by one associative scalar op.
# This section lifts the shape those matchers deliberately refuse (see :func:`_stores_scan_result`):
# a recurrence LINEAR in the carry rather than a plain combine. It is still a scan -- the carry is
# the affine map ``x -> a*x + b`` and map composition is associative -- so it lowers to the same
# ``Scan`` libnode with ``op=AFFINE``, which reads a second per-element array.
#
# WHAT IS AND IS NOT LIFTABLE. Linearity in the carry is the whole condition, and it is not a
# formality: ``out[i] = f(out[i-1]) + d[i]`` for a nonlinear ``f`` is still associative under
# composition, but the composed carry is then the FUNCTION and has no bounded-width representation
# to scan over. So the matcher proves linearity symbolically -- it differentiates the body's value
# with respect to the carry and requires the derivative to be carry-free AND the residual to
# vanish -- rather than pattern-matching a ``carry * X + Y`` AST shape, which would happily accept
# ``out[i-1] * out[i-1]`` written as a product of two reads of the same carry.
#
# WHY THE WHOLE BODY IS COMPOSED INTO ONE EXPRESSION. ``c[i]*x[i-1] + d[i]`` is never one tasklet:
# the frontend emits ``_Mult_`` feeding ``_Add_``, and the carry is read by the FIRST of them while
# the carrier is written from the last. Matching a single tasklet finds no carry at all. The walk
# below therefore composes the entire straight-line chain behind the write into one expression over
# LEAF reads, which is also what makes the coefficient and the offset emittable: each is rebuilt as
# a tasklet reading those same leaves, so no precision is lost to a two-point ``f(1) - f(0)``
# extraction and no intermediate of the original chain has to survive.
#
# SCOPE. The 1-D forward unit-stride direct-write shape only: ``out`` one-dimensional, ``k_r ==
# k_w - 1``, no other-axis indices, no enclosing conditional and no inner loop. That is exactly
# ``x[i] = c[i]*x[i-1] + d[i]``. The multi-dimensional, reverse, strided, masked, multi-slot and
# nested variants the scalar ops support have no affine lowering yet and are not matched -- the
# libnode refuses those shapes too, so there is nothing to mis-lower into.

#: Prefix for the per-iteration COEFFICIENT buffer, the affine sibling of ``_DELTA_BUF_PREFIX``.
_COEF_BUF_PREFIX = "_scan_coef_"




























