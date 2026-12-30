# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Loop unroll transformation"""

import copy

from ordered_set import OrderedSet

from dace import data, dtypes, subsets, symbolic
from dace import sdfg as sd
from dace.properties import Property, make_properties
from dace.sdfg import SDFG, nodes
from dace.sdfg import graph as gr
from dace.sdfg import utils as sdutil
from dace.sdfg.nodes import NestedSDFG
from dace.sdfg.replace import replace_properties_dict
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    ConditionalBlock,
    ControlFlowRegion,
    LoopRegion,
    SDFGState,
)
from dace.sdfg.utils import data_in_edges
from dace.transformation import transformation as xf
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.privatize_transients import surely_written_subsets


def written_before_read(state: SDFGState, node: nodes.AccessNode) -> bool:
    """Whether ``node`` holds a value its own iteration wrote: every data edge out of it is covered by a plain
    (non-WCR) write into it, so no value of an earlier iteration can reach it."""
    if any(e.data.wcr is not None for e in data_in_edges(state, node)):
        return False
    written = surely_written_subsets(state, node)
    if not written:
        return False
    desc = state.sdfg.arrays[node.data]
    facts = state.sdfg.facts()
    for edge in (e for e in state.out_edges(node) if not e.data.is_empty()):
        read = edge.data.get_src_subset(edge, state)
        read = read if read is not None else subsets.Range.from_array(desc)
        if not any(w.covers_precise(read, facts) for w in written):
            return False
    return True


def loop_local_names(loop: LoopRegion, sdfg: SDFG) -> OrderedSet[str]:
    """Descriptors only ``loop`` binds, so each unrolled copy can own one.

    Codegen emits a View's binding once per allocation scope, so copies sharing a descriptor all use
    the first one's binding. A transient every access of which sits inside a map is private to one map
    iteration: copies sharing it make one allocation scope spanning several kernels, which a GPU
    offload then places in global memory shared by all threads (CloudSC's ``_wcr_priv`` accumulator).
    A descriptor an outer block also names must keep its own, and so must one an iteration reads before it
    writes: its value is carried from the previous iteration, which a clone would not hold.

    :param loop: The loop about to be unrolled.
    :param sdfg: The SDFG holding ``loop``.
    :returns: The descriptor names safe to uniquify per unrolled copy.
    """
    body = set(loop.states())
    names: OrderedSet[str] = OrderedSet()
    outside_map: set[str] = set()
    for state in body:
        for node in state.data_nodes():
            desc = sdfg.arrays[node.data]
            if isinstance(desc, data.View) or desc.transient:
                names.add(node.data)
            if not isinstance(desc, data.View) and (
                state.entry_node(node) is None or not written_before_read(state, node)
            ):
                outside_map.add(node.data)
    names.difference_update(outside_map)
    for state in sdfg.states():
        if state in body:
            continue
        for node in state.data_nodes():
            names.discard(node.data)
    inside = set(loop.all_interstate_edges())
    for edge in sdfg.all_interstate_edges():
        if edge not in inside:
            names.difference_update([str(sym) for sym in edge.data.free_symbols])
    return names


def written_in_iteration(loop: LoopRegion, state: SDFGState, node: nodes.AccessNode) -> bool:
    """Whether the iteration of ``loop`` writes what ``node`` holds before ``state`` reads it: into ``node`` itself,
    or in a block of the body that every path to ``state`` runs first. A resized buffer holds no value from before, so
    any write counts, as code generation's ``written_before_read`` asks; a WCR write reads the old value."""

    def writes(graph: SDFGState, access: nodes.AccessNode) -> bool:
        return any(edge.data.wcr is None for edge in data_in_edges(graph, access))

    if writes(state, node):
        return True
    reader = state
    while reader.parent_graph is not loop:
        reader = reader.parent_graph
    for block in loop.nodes():
        if block is reader:
            continue
        # Every path runs the start block; a walk begins in it, so leaving it out of the successors would not skip it
        if block is not loop.start_block and reader in loop_analysis.reachable(
            loop.start_block, lambda b: (s for s in loop.successors(b) if s != block)
        ):
            continue  # a path skips the block
        states = [block] if isinstance(block, SDFGState) else block.states()
        for other_state in states:
            # A write in a branch may not run
            graph = other_state.parent_graph
            while graph is not loop and not isinstance(graph, ConditionalBlock):
                graph = graph.parent_graph
            if graph is loop and any(n.data == node.data and writes(other_state, n) for n in other_state.data_nodes()):
                return True
    return False


def per_iteration_sizes(loop: LoopRegion, sdfg: SDFG) -> tuple[OrderedSet[str], OrderedSet[str]] | None:
    """The containers of ``loop`` whose size changes with the iteration, and the symbols the body assigns that size
    them. Each copy of an iteration needs its own of both: a shared one would be allocated at two sizes.

    :returns: ``(containers, symbols)``, or None if the copies would have to share one: it is used outside the loop,
              read before the iteration writes it, or its size symbol is read before the iteration assigns it.
    """
    assigned = OrderedSet(key for edge in loop.all_interstate_edges() for key in edge.data.assignments)
    varying = assigned | OrderedSet([loop.loop_variable])
    body = set(loop.states())
    containers: OrderedSet[str] = OrderedSet()
    symbols: OrderedSet[str] = OrderedSet()
    for state in loop.states():
        for node in state.data_nodes():
            sizes = OrderedSet(sorted(str(s) for s in sdfg.arrays[node.data].free_symbols))
            if sizes & varying:
                containers.add(node.data)
                symbols |= sizes & assigned
    if not containers:
        return containers, symbols
    if any(node.data in containers for state in sdfg.states() if state not in body for node in state.data_nodes()):
        return None
    inside = set(loop.all_interstate_edges())
    if any(containers & {str(s) for s in edge.data.free_symbols} for edge in sdfg.all_interstate_edges()):
        return None
    for state in loop.states():
        for node in state.data_nodes():
            if node.data not in containers or isinstance(sdfg.arrays[node.data], data.View):
                continue
            if any(not e.data.is_empty() for e in state.out_edges(node)):
                if not written_in_iteration(loop, state, node):
                    return None
    # What the body reads before assigning it comes from the previous iteration
    _, _, read_first = ControlFlowRegion._used_symbols_internal(loop, all_symbols=True)
    if symbols & read_first:
        return None
    return containers, symbols


def own_sizes(
    block: ControlFlowRegion | SDFGState,
    sdfg: SDFG,
    containers: OrderedSet[str],
    symbols: OrderedSet[str],
    iterator: str,
    value: symbolic.SymbolicType,
) -> None:
    """Give ``block``, a copy of the iteration ``iterator = value``, its own size symbols and containers (see
    :func:`per_iteration_sizes`)."""
    renamed: dict[str, str] = {}
    for name in symbols:
        if name not in sdfg.symbols:
            sdfg.add_symbol(name, dtypes.int64)
        renamed[name] = sdfg.add_symbol(name, sdfg.symbols[name], find_new_name=True)
    sizes = {**renamed, iterator: symbolic.symstr(value)}
    for name in containers:
        desc = sdfg.arrays[name].clone()
        replace_properties_dict(desc, sizes, sdfg=sdfg)
        renamed[name] = sdfg.add_datadesc(name, desc, find_new_name=True)
    if isinstance(block, SDFGState):
        block.replace_dict(renamed)
    else:
        # A region keeps assignment targets unless told otherwise
        block.replace_dict(renamed, replace_keys=True)


@make_properties
@xf.explicit_cf_compatible
class LoopUnroll(xf.MultiStateTransformation):  # type: ignore[type-var]  # typed for instances, applied to classes
    """Unrolls a for-loop into multiple individual control flow regions"""

    loop = xf.PatternNode(LoopRegion)

    count = Property(
        dtype=int,
        default=0,
        category="Parameters",
        desc="Number of iterations to unroll, or zero for all iterations (loop must be constant-sized for 0)",
    )

    inline_iterations = Property(
        dtype=bool,
        default=True,
        category="Parameters",
        desc="Whether or not to inline individual iterations' CFGs after unrolling",
    )

    @classmethod
    def expressions(cls) -> list[gr.OrderedDiGraph[nodes.Node, None]]:  # type: ignore[override]  # base returns SubgraphViews
        return [sdutil.node_path_graph(cls.loop)]

    def can_be_applied(  # type: ignore[override]  # narrows the graph type
        self, graph: ControlFlowRegion, expr_index: int, sdfg: SDFG, permissive: bool = False
    ) -> bool:
        # If loop information cannot be determined, fail.
        start = loop_analysis.get_init_assignment(self.loop)
        end = loop_analysis.get_loop_end(self.loop)
        step = loop_analysis.get_loop_stride(self.loop)
        itervar = self.loop.loop_variable
        if start is None or end is None or step is None or itervar is None:
            return False
        # An unrolled iteration has no loop left for its break or continue to jump out of.
        if loop_analysis.loop_jumps(self.loop):
            return False

        # If loop stride is not specialized or constant-sized, fail
        if symbolic.issymbolic(step, sdfg.constants):
            return False
        # A zero stride never advances the iterate, so there is no finite unrolling to emit.
        if symbolic.evaluate(step, sdfg.constants) == 0:
            return False
        # If loop range diff is not constant-sized, fail
        if symbolic.issymbolic(end - start, sdfg.constants):
            return False
        return per_iteration_sizes(self.loop, sdfg) is not None

    def apply(self, graph: ControlFlowRegion, sdfg: SDFG) -> None:  # type: ignore[override]  # narrows the graph type
        # Loop must be fully unrollable for now.
        if self.count != 0:
            raise NotImplementedError  # TODO(later)

        # Obtain loop information
        start = loop_analysis.get_init_assignment(self.loop)
        end = loop_analysis.get_loop_end(self.loop)
        loop_stride = loop_analysis.get_loop_stride(self.loop)
        assert start is not None and end is not None and loop_stride is not None

        try:
            stride = int(symbolic.evaluate(loop_stride, sdfg.constants))
            loop_diff = int(symbolic.evaluate(end - start, sdfg.constants))
        except TypeError:
            raise TypeError("Loop difference and strides cannot be symbolic.")

        # ``get_loop_end`` reports the INCLUSIVE last value of the iterate, so the iterate offsets are
        # ``0, stride, 2*stride, ...`` up to and including ``loop_diff``. A Python ``range`` takes an
        # EXCLUSIVE bound, which therefore has to sit one unit PAST ``loop_diff`` in the direction of
        # travel: above it while ascending, but BELOW it while descending. Hardcoding ``+1`` here left a
        # descending loop's bound two units short of where it belongs and silently truncated the last
        # ``ceil(2 / |stride|)`` iterations (2 of them at stride -1, 1 at stride -2). A loop that runs
        # zero times still yields an empty range under either sign: the bound then lies on the wrong
        # side of the start for the given stride.
        offsets = range(0, loop_diff + (1 if stride > 0 else -1), stride)

        # A start-block loop has no in-edges, so the unrolled chain would inherit none and leave the
        # parent with an ambiguous start. Prepend an empty ``pre -> loop`` start state so the loop is a
        # normal interior block; ``pre`` stays the single start and is absorbed by the following fusion.
        # Guard on the ITERATION COUNT, not on the sign of ``loop_diff``, which is negative for every
        # descending loop that does have iterations; a zero-trip loop instead gets its own start state
        # below.
        if len(offsets) > 0 and graph.start_block is self.loop:
            pre_state = graph.add_state(self.loop.label + "_unroll_pre", is_start_block=True)
            graph.add_edge(pre_state, self.loop, sd.InterstateEdge())

        # Create states for loop subgraph
        # A state is returned as a replacement when the loop body is empty
        sized = per_iteration_sizes(self.loop, sdfg)
        if sized is None:
            raise ValueError(f"{self.loop.label}: its iterations share a container whose size they change")
        containers, symbols = sized
        local_names = loop_local_names(self.loop, sdfg) - containers
        unrolled_iterations: list[ControlFlowRegion | SDFGState] = []
        for position, i in enumerate(offsets):
            # Instantiate loop contents as a new control flow region with iterate value.
            # `position` (0, 1, 2, ...) is instantiate_loop_iteration's label-safety fallback,
            # NOT `i` itself: for a decrementing loop (negative stride) `i` walks 0, -1, -2, ...
            # and is just as unsafe to embed in a name as a symbolic iterate value would be.
            current_index = start + i
            iteration_region = self.instantiate_loop_iteration(graph, self.loop, current_index, position)
            if position > 0 and local_names:
                # Copy 0 keeps the originals; later copies need one binding each.
                repl = {v: sdfg.add_datadesc(v, sdfg.arrays[v].clone(), find_new_name=True) for v in local_names}  # type: ignore[attr-defined]  # every concrete Data defines clone, the base does not
                iteration_region.replace_dict(repl)
            # The last copy keeps the names, so that what follows the loop reads the last iteration's symbols
            if position < len(offsets) - 1:
                own_sizes(iteration_region, sdfg, containers, symbols, self.loop.loop_variable, current_index)
            else:
                for name in containers:
                    last = {self.loop.loop_variable: symbolic.symstr(current_index)}
                    replace_properties_dict(sdfg.arrays[name], last, sdfg=sdfg)
            iteration_region.replace_dict({self.loop.loop_variable: current_index}, replace_keys=True)  # type: ignore[dict-item]  # replace_dict takes symbolic values, its annotation says str
            iteration_region.replace_meta_accesses({self.loop.loop_variable: symbolic.symstr(current_index)})

            # Connect iterations with unconditional edges
            if len(unrolled_iterations) > 0:
                assert unrolled_iterations[-1] in graph.nodes()
                assert iteration_region in graph.nodes()
                graph.add_edge(unrolled_iterations[-1], iteration_region, sd.InterstateEdge())
            unrolled_iterations.append(iteration_region)

        if len(unrolled_iterations) == 0:
            empty = graph.add_state(label="empty_unroll", is_start_block=graph.start_block is self.loop)
            unrolled_iterations.append(empty)

        # The loop leaves the first value that fails its condition in its variable, the start value without an
        # iteration. What reads it after the loop needs that assignment once the loop is gone.
        first = unrolled_iterations[0]
        last = unrolled_iterations[-1]
        itervar = self.loop.loop_variable
        if loop_analysis.read_outside(sdfg, self.loop, {itervar}, set()):
            last = graph.add_state(self.loop.label + "_unroll_post")
            final = symbolic.symstr(start + len(offsets) * stride)
            graph.add_edge(unrolled_iterations[-1], last, sd.InterstateEdge(assignments={itervar: final}))

        for ie in graph.in_edges(self.loop):
            graph.add_edge(ie.src, first, ie.data)
        for oe in graph.out_edges(self.loop):
            graph.add_edge(last, oe.dst, oe.data)

        # The loop is never the start block here (a start-block loop got an empty ``pre`` predecessor
        # above), so removing it cannot orphan the parent's start -- no start-block re-designation needed.
        graph.remove_node(self.loop)

        if self.inline_iterations:
            for it in unrolled_iterations:
                # SDFGState does not have an inline attribute
                if isinstance(it, SDFGState):
                    continue
                it.inline()

    def instantiate_loop_iteration(
        self,
        graph: ControlFlowRegion,
        loop: LoopRegion,
        value: symbolic.SymbolicType,
        index: int,
        label_suffix: str | None = None,
    ) -> ControlFlowRegion:
        it_label = (
            loop.label
            + "_"
            + loop.loop_variable
            + (label_suffix if label_suffix is not None else symbolic.symstr(value))
        )
        if not dtypes.validate_name(it_label):
            # A concrete (non-symbolic) iterate value can still render into an invalid
            # identifier -- e.g. a negative int's ``str()`` contains a bare ``-``
            # (confirmed on a real CloudSC loop counting down: label
            # ``for_1260_jn-1`` rejected by validate_name). The enumeration index is
            # always a small non-negative int, always identifier-safe; fall back to it
            # rather than trying to enumerate every character ``str(value)`` could ever
            # produce.
            it_label = loop.label + "_" + loop.loop_variable + str(index)
        # Assembled DETACHED and attached to ``graph`` once, at the end: adding a region to an attached
        # region rebuilds the whole tree's ``cfg_list``, once per region-typed body block. A detached
        # region rebuilds only its own subtree, and the final attach rebuilds the tree once.
        iteration_region = ControlFlowRegion(it_label, graph.sdfg)

        block_map = {}

        for block in loop.nodes():
            # A deepcopy copies a block ~9x faster than a to/from JSON round-trip (measured on a
            # CloudSC loop body: 0.38ms vs 3.37ms). ``ControlFlowBlock.__deepcopy__`` detaches the
            # parent SDFG on the whole subtree, where the old JSON path carried it in via the
            # deserialization context. Restore the two pointers deepcopy drops, before
            # ``replace_dict`` dereferences them:
            #  * every control-flow block's ``.sdfg``. ``all_control_flow_blocks`` (non-recursive)
            #    reaches nested regions at any depth but stops at nested-SDFG boundaries, whose
            #    states must keep pointing at their own SDFG.
            #  * each DIRECT nested SDFG's ``parent_sdfg``: the block's own memo had no reference to
            #    the outer SDFG, so ``SDFG.__deepcopy__`` nulled it (``parent`` and
            #    ``parent_nsdfg_node`` survived via the memo). Deeper nested SDFGs, whose parents
            #    were inside the memo, keep their own SDFG. Mirrors ``SDFGState.add_node``.
            new_block = copy.deepcopy(block)
            cfg_blocks = [new_block]
            if isinstance(new_block, AbstractControlFlowRegion):
                cfg_blocks.extend(new_block.all_control_flow_blocks())
            for cfg_block in cfg_blocks:
                cfg_block.sdfg = graph.sdfg
                if isinstance(cfg_block, SDFGState):
                    for nsdfg_node in cfg_block.nodes():
                        if isinstance(nsdfg_node, NestedSDFG):
                            nsdfg_node.sdfg.parent_sdfg = graph.sdfg
            assert block not in block_map
            block_map[block] = new_block
            new_block.replace_dict({loop.loop_variable: value})  # type: ignore[dict-item]  # replace_dict takes symbolic values, its annotation says str
            iteration_region.add_node(new_block, is_start_block=(block is loop.start_block))

        # symstr, not str(): a raw str() prints e.g. ``>>`` as ``__right_shift``. Nested regions and nested-SDFG
        # symbol mappings were substituted by ``replace_dict`` above.
        value_str = symbolic.symstr(value)
        for edge in loop.edges():
            data = copy.deepcopy(edge.data)
            data.replace_dict({loop.loop_variable: value_str})
            iteration_region.add_edge(block_map[edge.src], block_map[edge.dst], data)

        # ``ensure_unique_name``: the label is derived from the loop label + iterate value, which is
        # NOT unique when several sibling loops share a label (e.g. many deepcopies of one inner loop
        # left by unrolling an enclosing loop). Without this, every such loop emits the same
        # ``<label>_<var><value>`` iteration regions into one parent -- a "multiple blocks with the
        # same name" validation failure. On inline the unique region label prefixes its promoted
        # children too, so the fix carries through both the inline and no-inline paths.
        graph.add_node(iteration_region, ensure_unique_name=True)
        return iteration_region
