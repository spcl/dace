# Copyright 2019-2024 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Eliminates trivial loop"""

from dace import sdfg as sd
from dace import symbolic
from dace.sdfg import graph as gr
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.replace import replace_properties_dict
from dace.sdfg.sdfg import InterstateEdge
from dace.sdfg.state import ControlFlowRegion, LoopRegion
from dace.transformation import helpers, transformation
from dace.transformation.passes.analysis import loop_analysis


def binds_elsewhere(sdfg: sd.SDFG, name: str) -> bool:
    """Whether a loop, a map or an interstate assignment of ``sdfg`` itself (nested SDFGs excluded) binds ``name``."""
    for region in sdfg.all_control_flow_regions():
        if isinstance(region, LoopRegion) and region.loop_variable == name:
            return True
    if any(name in e.data.assignments for e in sdfg.all_interstate_edges()):
        return True
    return any(
        isinstance(node, nodes.MapEntry) and name in node.map.params
        for state in sdfg.states()
        for node in state.nodes()
    )


@transformation.explicit_cf_compatible
class TrivialLoopElimination(transformation.MultiStateTransformation):  # type: ignore[type-var]  # typed for instances, applied to classes
    """
    Eliminates loops that provably run at most once: a single-iteration loop is spliced into its
    parent with the iterator substituted, a ZERO-trip loop is deleted outright (its body must never
    run -- splicing it in would fabricate an iteration, polybench nussinov's ``for j = N; j < N``
    writing ``table[N-1, N]`` one column past the end).
    """

    loop = transformation.PatternNode(LoopRegion)

    @classmethod
    def expressions(cls) -> list[gr.OrderedDiGraph[nodes.Node, None]]:  # type: ignore[override]  # base returns SubgraphViews
        return [sdutil.node_path_graph(cls.loop)]

    def is_zero_trip(self) -> bool:
        """Provably zero iterations: the first condition check already fails. Undecidable is False
        (the sound direction -- an undecidable loop is neither spliced nor deleted)."""
        start = loop_analysis.get_init_assignment(self.loop)
        end = loop_analysis.get_loop_end(self.loop)
        stride = loop_analysis.get_loop_stride(self.loop)
        if start is None or end is None or stride is None:
            return False
        try:
            if stride > 0:
                return bool(start > end)
            return bool(start < end)
        except Exception:
            return False

    def can_be_applied(  # type: ignore[override]  # narrows the graph type
        self, graph: ControlFlowRegion, expr_index: int, sdfg: sd.SDFG, permissive: bool = False
    ) -> bool:
        # Check if this is a for-loop with known range.
        start = loop_analysis.get_init_assignment(self.loop)
        end = loop_analysis.get_loop_end(self.loop)
        stride = loop_analysis.get_loop_stride(self.loop)
        if start is None or end is None or stride is None:
            return False

        # The loop must provably run AT MOST once. ``get_loop_end`` returns the INCLUSIVE last
        # iteration value, so that means no second iteration; whether the single candidate
        # iteration happens at all (splice) or not (delete) is :meth:`is_zero_trip`'s call in
        # ``apply``. An undecidable comparison lands in the ``except`` below and refuses.
        try:
            # No second iteration: reject a loop that runs two or more times.
            if stride > 0 and start + stride < end + 1:
                return False
            if stride < 0 and start + stride > end - 1:
                return False
            # Decidability gate: whether the single candidate iteration runs at all must be
            # provable -- True means zero-trip (``apply`` DELETES the loop), False means exactly
            # one iteration (``apply`` splices it). Undecidable raises into the ``except`` and
            # refuses: such a loop could be neither spliced (might be zero-trip) nor deleted
            # (might run).
            bool(start > end) if stride > 0 else bool(start < end)
        except:
            # if the relation can't be determined it's not a trivial loop
            return False

        # A spliced ``break`` or ``continue`` would be left without its loop.
        return self.is_zero_trip() or not loop_analysis.loop_jumps(self.loop)

    def apply(self, graph: ControlFlowRegion, sdfg: sd.SDFG) -> None:  # type: ignore[override]  # narrows the graph type
        # Bind ONCE: ``self.loop`` re-resolves via ``sdfg.cfg_list``; reparenting below renumbers it (warpx_boris_push).
        loop = self.loop

        # Obtain iteration variable, range and stride
        itervar = loop.loop_variable
        start = loop_analysis.get_init_assignment(loop)
        stride = loop_analysis.get_loop_stride(loop)
        # Shapes sized by the iterator are substituted below, so only blocks and edges count
        uses = loop_analysis.symbol_use_sites(sdfg)[0]
        read_later = loop_analysis.counter_used_outside_loop(itervar, loop, sdfg, uses, set())

        if self.is_zero_trip():
            # The body never runs: delete the loop outright. What remains of the region is its
            # exit binding -- a for-loop that fails its first condition check still executed the
            # init, so downstream reads of the iterator see ``start``. Bound on its own edge so the
            # init expression reads pre-edge values, exactly as the loop would have evaluated it.
            head = graph.add_state(loop.label + "_zero_trip", is_start_block=graph.start_block is loop)
            tail = graph.add_state(loop.label + "_zero_trip_exit")
            for e in graph.in_edges(loop):
                graph.add_edge(e.src, head, e.data)
            graph.add_edge(head, tail, InterstateEdge(assignments={itervar: str(start)}))
            for e in graph.out_edges(loop):
                graph.add_edge(tail, e.dst, e.data)
            graph.remove_node(loop)
            return

        # ``replace`` (``ControlGraphView.replace``, state.py) hand-walks ``nodes()`` / ``edges()`` and
        # never routes through ``replace_dict``, so it silently misses a ``ConditionalBlock``'s branch
        # CONDITIONS (they live in ``_branches``, not ``nodes()``) and a nested ``LoopRegion``'s own
        # init / condition / update -- neither class overrides ``replace``. Those keep naming the
        # eliminated iterator: harmless while a peel/fission sibling still binds the name, but dangling
        # the instant ``UniqueLoopIterators`` renames it (``SDFG.arglist`` -> ``KeyError``, polybench
        # nussinov). ``replace_dict`` is the override-aware path. ``replace_keys=False`` leaves the
        # about-to-be-removed loop's own ``loop_variable`` alone; nested loops keep their own iterators
        # because those names are not in the replacement map.
        loop.replace_dict({itervar: str(start)}, symrepl={symbolic.symbol(itervar): start}, replace_keys=False)

        # Reparent the loop's blocks into the parent graph. A loop body is its own name scope, so a
        # label that was unique inside the loop can already be taken in the destination: sibling loops
        # cloned from one original (loop peeling's ``L_p0``/``L_p1``, LoopFission's ``L_fis0``/``L_fis1``)
        # each carry a body block of the SAME name, and eliminating the second one lands it next to the
        # first. Rename on arrival -- ``ensure_unique_name`` is what every other reparenting site uses
        # (``move_if_into_loop``, ``move_loop_invariant_if_up``, ``fuse_loops``) -- so the graph is never
        # left holding two blocks with one name. Every block is added explicitly here, up front: the
        # edge loop below would otherwise auto-add the non-start blocks (``OrderedDiGraph.add_edge``),
        # which bypasses the unique naming entirely. Edges are wired by object reference, so relabelling
        # is safe. ``start_block`` goes first to keep the parent's node order as it was.
        spliced = [loop.start_block] + [b for b in loop.nodes() if b is not loop.start_block]
        for block in spliced:
            graph.add_node(block, ensure_unique_name=True)
        for e in graph.in_edges(loop):
            graph.add_edge(e.src, loop.start_block, e.data)
        # One body sink leaves the body itself; only several need an empty join state.
        body_sinks = loop.sink_nodes()
        if len(body_sinks) == 1:
            sink = body_sinks[0]
        else:
            sink = graph.add_state(loop.label + "_sink")
            for n in body_sinks:
                graph.add_edge(n, sink, InterstateEdge())
        for e in graph.out_edges(loop):
            graph.add_edge(sink, e.dst, e.data)
        if read_later:
            # The loop left its iterator one stride past the only iteration
            graph.add_state_after(sink, loop.label + "_exit", assignments={itervar: symbolic.symstr(start + stride)})
        for e in loop.edges():
            graph.add_edge(e.src, e.dst, e.data)

        # Remove loop and if necessary also the loop variable.
        graph.remove_node(loop)
        # ``loop.replace_dict`` reaches the body, not ``sdfg.arrays``: a transient sized by the iterator
        # (``__tmp0[C*(g + 1) - C*g]``, a conv2d's one-group loop) would keep naming it, a free symbol nothing
        # binds once the loop is gone. Substitute there too, unless another scope of this SDFG still binds the name.
        sized = [desc for desc in sdfg.arrays.values() if any(str(s) == itervar for s in desc.free_symbols)]
        if sized and not binds_elsewhere(sdfg, itervar):
            for desc in sized:
                replace_properties_dict(desc, {itervar: str(start)}, {symbolic.symbol(itervar): start})
        if itervar in sdfg.symbols and helpers.is_symbol_unused(sdfg, itervar):
            sdfg.remove_symbol(itervar)

        # The substitution above can turn a body guard CONSTANT (a boundary split's single-trip
        # segment under ``if i < end``, spliced at ``i = end`` -- cloudsc), and the dead branch
        # then holds memlets that read as statically out of bounds. Resolve those trivial branches
        # now, scoped to the spliced blocks plus one level of the parent (for a conditional that
        # was spliced in directly) -- not a whole-graph pass.
        from dace.transformation.passes.lift_trivial_if import LiftTrivialIf  # avoid import loop

        lift = LiftTrivialIf()
        for block in spliced:
            if isinstance(block, ControlFlowRegion) and block.parent_graph is graph:
                lift.lift_in_region(block)
        lift.lift_in_region(graph, recursive=False)
