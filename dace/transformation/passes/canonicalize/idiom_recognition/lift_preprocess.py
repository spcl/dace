# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Normalize an SDFG into the body shape the loop-lifting passes match on.

:class:`~dace.transformation.passes.canonicalize.idiom_recognition.lift_scans.LiftScans` and
:class:`~dace.transformation.passes.loop_to_reduce.LoopToReduce` are pure matchers: they
rewrite only what they recognise and report ``None`` -- "did not modify the SDFG" -- when
they recognise nothing. Their matchers nevertheless need a canonical body: WCR edges
spelled as in-body augmented assignment, no frontend ``__out = __inp`` copy tasklet
between an accumulator and its update, forward iteration, and one content state per loop
body. This pass performs exactly that normalization, so the lifters themselves stay
side-effect free on a no-match.

The canonicalization pipeline wires it in after the first scalar-reduction round and before the
scan-family lifts. ``LiftReductions`` also runs it directly before retrying a refused scalar
reduction. A direct caller that builds an SDFG straight from the Python frontend and wants the
lifts must run it first.
"""

from typing import Any

from dace import SDFG
from dace.sdfg import nodes
from dace.sdfg.narrowing import as_state
from dace.sdfg.state import LoopRegion, SDFGState, is_written
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation as xf
from dace.transformation.interstate.state_fusion_with_happens_before import StateFusionExtended
from dace.transformation.passes.canonicalize.eliminate_trivial_tasklets import EliminateTrivialTasklets
from dace.transformation.passes.canonicalize.idiom_recognition.candidates import index_loops
from dace.transformation.passes.canonicalize.normalization.normalize_negative_stride import NormalizeNegativeStride
from dace.transformation.passes.canonicalize.normalization.revert_nonreduction_wcr import RevertNonReductionWCR
from dace.transformation.passes.symbol_propagation import SymbolPropagation


@xf.explicit_cf_compatible
class LiftPreprocess(ppl.Pass):
    """Canonicalize loop bodies for ``LiftScans`` / ``LoopToReduce`` matching."""

    CATEGORY: str = "Optimization Preparation"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.Symbols | ppl.Modifies.Nodes | ppl.Modifies.Memlets

    def should_reapply(self, _modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Normalize every loop body in ``sdfg`` (and nested SDFGs).

        :returns: The number of normalization rewrites, or ``None`` if the SDFG was
                  left untouched.
        """
        count = 0
        # Reductions written as WCR edges -> in-body augmented assignment, so the matchers
        # see one uniform tasklet shape (no-op if already augassign); avoids the matcher's per-call VF2.
        count += RevertNonReductionWCR().apply_pass(sdfg, {}) or 0
        # Strip frontend ``__out = __inp`` copy tasklets so the matcher sees the bare
        # ``out[i+1] = out[i] + delta[i]`` shape instead of an ``assign_NN`` copy node.
        count += EliminateTrivialTasklets().apply_pass(sdfg, {}) or 0

        # No scalar-copy fold here: ``LiftScans``'s matcher reads the frontend's scalar intermediates itself
        # (``_chase_forward_to_accum``); stripping them regressed ``for_1133_shape_reverse_engineered``.

        # ``LiftScans`` only handles ``stride == 1``; flip backward iteration up front rather
        # than teaching every gate about sign. ``NormalizeNegativeStride`` rebinds the old
        # iterator on the body entry iedge (``jm = N - _loop_pos_X``) rather than rewriting
        # body memlets, so follow up with ``SymbolPropagation`` to express the body subsets in
        # the new positive-stride iterator.
        flipped = NormalizeNegativeStride().apply_pass(sdfg, {})
        if flipped:
            count += flipped
            propagated = SymbolPropagation().apply_pass(sdfg, {})
            count += len(propagated) if propagated else 0

        # Fold adjacent content states inside a loop body: whole-SDFG ``StateFusion`` does not
        # reach into LoopRegion bodies via ``MatchPatterns``, and the matchers want one.
        for loop, parent, owner in [e for e in index_loops(sdfg) if e.loop.loop_variable]:
            count += fuse_body_states(loop)
        return count or None


def fuse_body_states(loop: LoopRegion) -> int:
    """Fuse adjacent body states accepted by StateFusionExtended, honouring its ordering edges."""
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
            # happens-before edges. ``merge_state_into`` below is a plain node-gluing merge that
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
        merge_state_into(s1, s2)
        for oe in list(loop.out_edges(s2)):
            loop.add_edge(s1, oe.dst, oe.data)
            loop.remove_edge(oe)
        loop.remove_edge(iedge)
        loop.remove_node(s2)
        n_fused += 1


def merge_state_into(s1: SDFGState, s2: SDFGState) -> None:
    """Move one state into another, gluing same-data accesses to preserve order."""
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
