# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Detect scalar-accumulator loops -> ``Reduce`` nodes.

Emitted ``Reduce`` uses ``identity=None`` so the pre-loop accumulator seeds the fold.

Three shapes:

- **Tasklet**: single state, one two-input tasklet writing the accumulator.
- **Interstate edge**: 2 empty states + one iedge assigning ``{sym: sym <op> arr[<f(i)>]}``.
- **Conditional interstate edge**: single ``ConditionalBlock``, one branch guarded by
  ``sym <cmp> arr[<f(i)>]`` (``cmp`` in ``>``/``>=``/``<``/``<=``); branch = the 2-empty-states
  shape assigning ``{sym: arr[<f(i)>]}``. ``>``/``>=`` -> ``max``, ``<``/``<=`` -> ``min``.

Accumulator: ``Scalar``, length-1 ``Array``, or one loop-invariant slice of an ``Array`` (``C[k]``).
"""

import ast
import copy
from collections.abc import Iterator
from typing import Any, NamedTuple, Optional

import sympy
from ordered_set import OrderedSet

import dace
from dace import SDFG, SDFGState, data, dtypes, nodes, properties, subsets, symbolic
from dace import memlet as mm
from dace.codegen.targets.framecode import written_before_read
from dace.libraries.standard.nodes.reduce import Reduce
from dace.sdfg import graph as gr
from dace.sdfg.analysis.injectivity import write_subset_is_injective
from dace.sdfg.propagation import propagate_memlets_sdfg, propagate_subset
from dace.sdfg.sdfg import forget_all_facts, memoize_facts
from dace.sdfg.state import (
    BreakBlock,
    ConditionalBlock,
    ControlFlowRegion,
    LoopRegion,
    ReturnBlock,
    SymbolResolver,
    is_written,
)
from dace.symbolic import Subscript
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation as xf
from dace.transformation.dataflow.wcr_conversion import AugAssignToWCR, sole_access
from dace.transformation.interstate.loop_to_map import (
    exact_accesses,
    loop_varying_symbols,
    rmw_edges,
    smt_proves_disjoint_boxes,
)
from dace.transformation.passes.analysis import array_facts, loop_analysis
from dace.transformation.passes.analysis.loop_analysis import enclosing_loops, innermost_loop
from dace.transformation.passes.analysis.recurrence import extreme_wcr, guarded_update, reduction_fold
from dace.transformation.passes.canonicalize.eliminate_trivial_tasklets import EliminateTrivialTasklets
from dace.transformation.passes.canonicalize.value_forwarding import ForwardValues
from dace.transformation.passes.loop_fission import LoopFission, single_compute_state
from dace.transformation.passes.parallelization.parallelize_loops import ProbeSession, rescuing_wcr

#: The WCR of each update operator a ``Reduce`` folds: ``AugAssignToWCR.increment``'s, except subtraction, which is no
#: fold of the read array over the accumulator.
_REDUCE_WCR = {op: f"lambda a, b: {op}(a, b)" for op in ("min", "max")}
_REDUCE_WCR |= {op: f"lambda a, b: a {op} b" for op in ("+", "*", "^", "&", "|")}
_REDUCE_WCR |= {"or": _REDUCE_WCR["|"], "and": _REDUCE_WCR["&"]}


def expose_as_input(sdfg: SDFG, name: str) -> None:
    """Expose a read of ``name`` as an input of enclosing write-only nested SDFGs so inlining/fusion sees the read."""
    node = sdfg.parent_nsdfg_node
    state = sdfg.parent
    if node is None or name in node.in_connectors:
        return
    written = [e for e in state.out_edges(node) if e.src_conn == name]
    # Another writer of the container in that state would race the fresh read
    others = [n for n in state.data_nodes() if n.data == name and state.in_degree(n) > 0]
    if len(written) != 1 or len(others) != 1:
        return
    # Locally seeded transient reads no outer value; only externally seeded transients are read in.
    outer = state.sdfg.arrays[state.memlet_path(written[0])[-1].dst.data]
    if outer.transient and written_before_read(sdfg, name, list(sdfg.states())):
        return
    entries = []
    entry = state.entry_node(node)
    while entry is not None:
        entries.insert(0, entry)
        entry = state.entry_node(entry)
    # The same name as its output connector: a nested SDFG's in/out pair is one container
    node.add_in_connector(name, force=True)
    inner = copy.deepcopy(state.memlet_path(written[0])[0].data)
    state.add_memlet_path(state.add_read(name), *entries, node, dst_conn=name, memlet=inner)
    expose_as_input(state.sdfg, name)


def _owner_sdfg(region: ControlFlowRegion) -> SDFG:
    """SDFG owning the descriptors ``region`` names; recursive walks may enter an inner NestedSDFG."""
    root = region
    while not isinstance(root, SDFG):
        root = root.parent_graph
    return root


class _Reduction(NamedTuple):
    wcr: str
    accum: str  # data-descriptor name, or DaCe symbol
    accum_subset: subsets.Subset
    array: str
    array_subset: subsets.Subset


def lift_scalar_reductions(
    sdfg: SDFG, permissive: bool = False, prefer: str = "reduce-libnode", only: list[LoopRegion] | None = None
) -> int | None:
    """Lift scalar-accumulator loops to ``Reduce`` nodes or WCR-scalar loops.

    :returns: The number of reductions lifted, zero for a distributing-only rewrite, or ``None`` for no change.
    """
    count = 0
    selected = None if only is None else {id(loop) for loop in only}
    if selected is not None and not selected:
        return None
    # Split accumulator loops first; skipped under ``only`` because splits replace loop ids.
    distributed = distribute_accumulator_loops(sdfg) if selected is None else 0
    with memoize_facts(sdfg):
        # Innermost first so an outer loop widens the Reduce its inner loop became.
        for node, parent in reversed(list(sdfg.all_nodes_recursive())):
            if not isinstance(node, LoopRegion) or (selected is not None and id(node) not in selected):
                continue
            info = _extract(node, _owner_sdfg(parent), permissive=permissive)
            if info is None:
                continue
            with memoize_facts(sdfg, active=False):
                if prefer == "wcr-scalar":
                    # Carry pinned_by onto the replacement loop to keep nested reductions sequential.
                    _lift_wcr_scalar(parent, node, info)
                else:
                    _lift(parent, node, info)
            forget_all_facts(sdfg)
            count += 1

    if count > 0:
        # Narrow reduced memlets to the reduction-axis range for codegen/DCE.
        propagate_memlets_sdfg(sdfg)
    # A distributing-only rewrite reports 0, not None.
    return count if count or distributed else None


def matches_reduction(loop: LoopRegion, parent: ControlFlowRegion, permissive: bool = False) -> bool:
    """Whether :func:`lift_scalar_reductions` lifts ``loop``, a node of ``parent`` or a copy of one, to a ``Reduce``.

    Read-only: lets a caller decide before it rewrites the region around ``loop``."""
    return _extract(loop, _owner_sdfg(parent), permissive=permissive) is not None


def writes_only_accumulators(loop: LoopRegion) -> bool:
    """Whether a single compute state writes several loop-invariant single-element accumulators."""
    state = single_compute_state(loop)
    if state is None:
        return False
    written = [
        edge.data.get_dst_subset(edge, state)
        for node in state.data_nodes()
        for edge in state.in_edges(node)
        if not edge.data.is_empty()
    ]

    # Assigned symbols or nest iterators indexing a slot make it vary, not an accumulator.
    varying = loop_varying_symbols(loop) | {level.loop_variable for level in perfect_nest(loop)}
    return len(written) > 1 and all(
        subset is not None
        and symbolic.equal_valued(1, subset.num_elements())
        and not varying & {str(symbol) for symbol in subset.free_symbols}
        for subset in written
    )


def perfect_nest(loop: LoopRegion) -> list[LoopRegion]:
    """``loop`` and every loop around it whose body is the loop it encloses and nothing else, innermost first."""
    nest = [loop]
    while isinstance(nest[-1].parent_graph, LoopRegion) and len(nest[-1].parent_graph.nodes()) == 1:
        nest.append(nest[-1].parent_graph)
    return nest


def breaks_out(loop: LoopRegion) -> bool:
    """Whether ``loop`` returns or holds a break of its own: it runs in order, never as a map."""
    for block in loop.all_control_flow_blocks():
        if isinstance(block, ReturnBlock):
            return True
        if isinstance(block, BreakBlock) and innermost_loop(block) is loop:
            return True
    return False


def distribute_accumulator_loops(sdfg: SDFG) -> int:
    """Split loops writing independent accumulators into one perfect nest per accumulator; returns nest count."""
    count = 0
    changed = True
    while changed:
        changed = False
        for loop in list(sdfg.all_control_flow_regions(recursive=True)):
            if not isinstance(loop, LoopRegion):
                continue
            nest = perfect_nest(loop)
            # Pinned nests keep their summation order.
            if any(level.pinned_by for level in nest):
                continue
            # Splitting inside an outer loop leaves its body sequential unless the outer loop breaks out.
            outer = innermost_loop(nest[-1])
            if outer is not None and not breaks_out(outer):
                continue
            if writes_only_accumulators(loop) and LoopFission.can_fission(loop) and LoopFission.fission(loop):
                # Split enclosing levels in turn after the innermost.
                for level in nest[1:]:
                    if not LoopFission.fission(level):
                        break
                count += 1
                changed = True
                break
    return count


def accumulator_copies_to_wcr(sdfg: SDFG) -> int | None:
    """Collapse accumulator copy chains, then privatize WCR writes; returns rewrite count or ``None``."""
    count = collapse_accumulator_chains(sdfg) + (retarget_wcr_accumulators(sdfg) or 0)
    # After the chain matchers, which read the staging scalars this folds
    if forward_element_stores(sdfg):
        count += 1 + _augassign_to_wcr_per_state(sdfg) + (retarget_wcr_accumulators(sdfg) or 0)
    return count or None


def collapse_accumulator_chains(sdfg: SDFG) -> int:
    """Fold trivial accumulator copy tasklets so ``AugAssignToWCR`` can rewrite them to WCR."""
    count = EliminateTrivialTasklets().apply_pass(sdfg, {}) or 0
    # Demoted scalar accumulator copies (including indexed ones) must fold before matching.
    count += ForwardValues(scopes=False).apply_pass(sdfg, {}) or 0
    count += reassociate_accumulator_chains(sdfg)
    count += _augassign_to_wcr_per_state(sdfg)
    return count


def retarget_wcr_accumulators(sdfg: SDFG) -> int | None:
    """Privatize multi-state in-body WCR accumulator writes into transient scalars for downstream mapping."""
    count = 0
    # Pinned loops stay sequential without retargeting.
    for node, parent in list(sdfg.all_nodes_recursive()):
        if not isinstance(node, LoopRegion) or node.pinned_by:
            continue
        wcr_info = _extract_wcr_body(node, _owner_sdfg(parent))
        if wcr_info is None:
            continue
        _lift_wcr_scalar_retarget(parent, node, *wcr_info)
        count += 1

    # Extracted chains per loop, one at a time (unrolled sums may carry several lane accumulators).
    for node, parent in list(sdfg.all_nodes_recursive()):
        if not isinstance(node, LoopRegion) or node.pinned_by:
            continue
        owner = _owner_sdfg(parent)
        while (chain_info := _extract_multi_state_chain(node, owner)) is not None:
            _lift_multi_state_chain(parent, node, chain_info)
            count += 1

    if count > 0:
        propagate_memlets_sdfg(sdfg)
    return count or None


def forward_element_stores(sdfg: SDFG) -> int:
    """Forward transient scalar stores from their computing tasklet to the destination element; returns count."""
    forwarded = 0
    for state in sdfg.states():
        owner = state.sdfg
        for scalar in [n for n in state.data_nodes() if isinstance(owner.arrays[n.data], data.Scalar)]:
            desc = owner.arrays[scalar.data]
            if not desc.transient or state.in_degree(scalar) != 1 or state.out_degree(scalar) != 1:
                continue
            compute, store = state.in_edges(scalar)[0], state.out_edges(scalar)[0]
            if not (isinstance(compute.src, nodes.Tasklet) and isinstance(store.dst, nodes.AccessNode)):
                continue
            element = store.data.get_dst_subset(store, state)
            target = owner.arrays[store.dst.data]
            if element is None or element.num_elements() != 1 or store.data.wcr is not None or compute.data.wcr:
                continue
            if target.dtype != desc.dtype or isinstance(target, data.View):
                continue
            if not any(e.data.data == store.dst.data and e.data.subset == element for e in state.in_edges(compute.src)):
                continue
            # Control flow or conditions reading scalar by name refuse the forward.
            if not sole_access(owner, scalar):
                continue
            memlet = mm.Memlet(data=store.dst.data, subset=copy.deepcopy(element))
            state.add_edge(compute.src, compute.src_conn, store.dst, store.dst_conn, memlet)
            state.remove_node(scalar)
            owner.remove_data(scalar.data, validate=False)
            forwarded += 1
    return forwarded


class ChainStep(NamedTuple):
    """One ``out = carried <op> operand`` tasklet of an accumulator chain."""

    tasklet: nodes.Tasklet
    carried: gr.MultiConnectorEdge[mm.Memlet]
    operand: gr.MultiConnectorEdge[mm.Memlet]
    op: str


def accumulator_chain(state: SDFGState, read: nodes.AccessNode) -> list[ChainStep] | None:
    """Chained staged accumulator operator tasklets from ``read`` to store, or ``None`` if fewer than two."""
    owner = state.sdfg
    dtype = owner.arrays[read.data].dtype
    load = edge = state.out_edges(read)[0]
    steps: list[ChainStep] = []
    while isinstance(edge.dst, nodes.Tasklet):
        tasklet = edge.dst
        ins, outs = data_in_edges(state, tasklet), data_out_edges(state, tasklet)
        if (
            len(ins) != 2
            or len(outs) != 1
            or state.degree(tasklet) != 3
            or tasklet.language is not dtypes.Language.Python
        ):
            return None
        found = AugAssignToWCR.name_increment(tasklet, outs[0].src_conn, edge.dst_conn)
        operand = ins[0] if ins[1] is edge else ins[1]
        if found is None or found[1].id != operand.dst_conn:
            return None
        steps.append(ChainStep(tasklet, edge, operand, found[0]))
        edge = outs[0]
        staged = edge.dst
        if not isinstance(staged, nodes.AccessNode):
            return None
        if staged.data != read.data:
            # The staging scalar, then the next operator or the store
            if (
                state.in_degree(staged) != 1
                or state.out_degree(staged) != 1
                or owner.arrays[staged.data].dtype != dtype
            ):
                return None
            edge = state.out_edges(staged)[0]
            if isinstance(edge.dst, nodes.Tasklet):
                continue
        if not (isinstance(edge.dst, nodes.AccessNode) and edge.dst.data == read.data):
            return None
        store = mm.Memlet(data=read.data, subset=edge.data.get_dst_subset(edge, state))
        if len(steps) < 2 or load.data.data != read.data or load.data.subset != store.subset:
            return None
        ops = {step.op for step in steps}
        # One order-independent operator, or a signed sum
        if len(ops) != 1 and not ops <= {"+", "-"}:
            return None
        last = steps[-1].operand.data.data
        if last is None or owner.arrays[last].dtype != dtype:
            return None
        # Partial results read elsewhere must stay intact.
        if not all(sole_access(owner, step.carried.src) for step in steps[1:]):
            return None
        return steps
    return None


def reassociate_accumulator_chains(sdfg: SDFG) -> int:
    """Reassociate chained accumulator updates into the single form ``AugAssignToWCR`` matches; may change rounding."""
    count = 0
    for state in sdfg.states():
        for read in state.data_nodes():
            if state.out_degree(read) != 1:
                continue
            steps = accumulator_chain(state, read)
            if steps is None:
                continue
            first, last = steps[0], steps[-1]
            if last.op == "-":
                # Factor a final subtraction out by flipping preceding signs.
                for step in steps[:-1]:
                    (out,) = step.tasklet.out_connectors
                    sign = "+" if step.op == "-" else "-"
                    step.tasklet.code = properties.CodeBlock(
                        f"{out} = {step.carried.dst_conn} {sign} {step.operand.dst_conn}"
                    )
            for edge, dst, conn in (
                (last.operand, first.tasklet, first.carried.dst_conn),
                (first.carried, last.tasklet, last.carried.dst_conn),
                (last.carried, last.tasklet, last.operand.dst_conn),
            ):
                state.remove_edge(edge)
                state.add_edge(edge.src, edge.src_conn, dst, conn, edge.data)
            count += 1
    return count


#: ``{PatternNode: node}`` binding for one ``AugAssignToWCR`` candidate.
AugAssignBinding = dict[Any, nodes.Node]


def data_in_edges(state: SDFGState, node: nodes.Node) -> list[gr.MultiConnectorEdge[mm.Memlet]]:
    return [e for e in state.in_edges(node) if e.data is not None and not e.data.is_empty()]


def data_out_edges(state: SDFGState, node: nodes.Node) -> list[gr.MultiConnectorEdge[mm.Memlet]]:
    return [e for e in state.out_edges(node) if e.data is not None and not e.data.is_empty()]


def staging_successor(state: SDFGState, node: nodes.Node) -> list[nodes.AccessNode]:
    """Private 1-in/1-out staging AccessNode successors of ``node``."""
    return [
        e.dst
        for e in data_out_edges(state, node)
        if isinstance(e.dst, nodes.AccessNode) and state.in_degree(e.dst) == 1 and state.out_degree(e.dst) == 1
    ]


def staging_predecessor(state: SDFGState, node: nodes.Node) -> list[nodes.AccessNode]:
    """Private 1-in/1-out staging AccessNode predecessors of ``node``."""
    return [
        e.src
        for e in data_in_edges(state, node)
        if isinstance(e.src, nodes.AccessNode) and state.in_degree(e.src) == 1 and state.out_degree(e.src) == 1
    ]


def free_tasklet_augassign_candidates(
    state: SDFGState, tasklet: nodes.Tasklet
) -> Iterator[tuple[int, AugAssignBinding]]:
    """Local ``AugAssignToWCR`` candidates 0/2/3 anchored on a free combining tasklet."""
    aug = AugAssignToWCR
    inputs = [e.src for e in data_in_edges(state, tasklet) if isinstance(e.src, nodes.AccessNode)]
    outputs = [e.dst for e in data_out_edges(state, tasklet) if isinstance(e.dst, nodes.AccessNode)]

    for inp in inputs:
        for out in outputs:
            yield 0, {aug.input: inp, aug.tasklet: tasklet, aug.output: out}

    for copy_in in staging_predecessor(state, tasklet):
        (pred,) = state.in_edges(copy_in)
        if not isinstance(pred.src, nodes.AccessNode):
            continue
        for copy_out in staging_successor(state, tasklet):
            (succ,) = state.out_edges(copy_out)
            if not isinstance(succ.dst, nodes.AccessNode):
                continue
            yield (
                2,
                {
                    aug.input: pred.src,
                    aug.copy_in: copy_in,
                    aug.tasklet: tasklet,
                    aug.copy_out: copy_out,
                    aug.output: succ.dst,
                },
            )

    for inp in inputs:
        for combine_out in staging_successor(state, tasklet):
            (mid,) = state.out_edges(combine_out)
            copyback = mid.dst
            if not isinstance(copyback, nodes.Tasklet):
                continue
            for out_edge in data_out_edges(state, copyback):
                if isinstance(out_edge.dst, nodes.AccessNode):
                    yield (
                        3,
                        {
                            aug.input: inp,
                            aug.tasklet: tasklet,
                            aug.combine_out: combine_out,
                            aug.copyback: copyback,
                            aug.output: out_edge.dst,
                        },
                    )


def map_tasklet_augassign_candidates(
    state: SDFGState, map_entry: nodes.MapEntry, tasklet: nodes.Tasklet
) -> Iterator[tuple[int, AugAssignBinding]]:
    """Local ``AugAssignToWCR`` candidates 1/4 anchored on a top-level map tasklet."""
    aug = AugAssignToWCR
    map_exit = state.exit_node(map_entry)
    if map_exit is None:
        return
    inputs = [e.src for e in data_in_edges(state, map_entry) if isinstance(e.src, nodes.AccessNode)]
    outputs = [e.dst for e in data_out_edges(state, map_exit) if isinstance(e.dst, nodes.AccessNode)]

    if any(e.dst is map_exit for e in data_out_edges(state, tasklet)):
        for inp in inputs:
            for out in outputs:
                yield (
                    1,
                    {
                        aug.input: inp,
                        aug.map_entry: map_entry,
                        aug.tasklet: tasklet,
                        aug.map_exit: map_exit,
                        aug.output: out,
                    },
                )

    for inp in inputs:
        for combine_out in staging_successor(state, tasklet):
            (mid,) = state.out_edges(combine_out)
            copyback = mid.dst
            if not isinstance(copyback, nodes.Tasklet):
                continue
            if not any(e.dst is map_exit for e in data_out_edges(state, copyback)):
                continue
            for out in outputs:
                yield (
                    4,
                    {
                        aug.input: inp,
                        aug.map_entry: map_entry,
                        aug.tasklet: tasklet,
                        aug.combine_out: combine_out,
                        aug.copyback: copyback,
                        aug.map_exit: map_exit,
                        aug.output: out,
                    },
                )


class WcrRescues:
    """Shared per-loop WCR rescue cache and probe session; ``rewritten`` invalidates probes after a rewrite."""

    def __init__(self) -> None:
        self.rescued: dict[LoopRegion, frozenset[str] | None] = {}
        self.probes = ProbeSession()

    def rewritten(self, sdfg: SDFG) -> None:
        self.probes.forget(sdfg)


def refused_on(loop: LoopRegion, names: set[str], cache: WcrRescues) -> bool:
    """Whether ``loop`` is refused only on some ``names`` container that becomes valid if its pure RMWs are WCR."""
    if not names:
        return False
    if loop not in cache.rescued:
        admitted: dict[str, bool] = {}

        def admits(refusal) -> bool:
            if refusal.container not in admitted:
                admitted[refusal.container] = only_read_modify_written(loop, refusal.container)
            return admitted[refusal.container]

        cache.rescued[loop] = rescuing_wcr(loop, admits, cache.probes)
    rescued = cache.rescued[loop]
    return rescued is not None and not rescued.isdisjoint(names)


def only_read_modify_written(loop: ControlFlowRegion, name: str) -> bool:
    """Whether every ``name`` access is its update's RMW/WCR or iteration-disjoint; control reads refuse."""
    if name in loop_analysis.control_reads(loop):
        return False
    states = list(loop.states())
    writes, reads, names = rmw_edges(states, frozenset({name}))
    if name not in names:
        return False
    accesses = [(state, node) for state in states for node in state.data_nodes() if node.data == name]
    if any(id(e) not in writes and e.data.wcr is None for state, node in accesses for e in data_in_edges(state, node)):
        return False
    stored = [e.data.get_dst_subset(e, state) for state, node in accesses for e in data_in_edges(state, node)]
    for state, node in accesses:
        for read in data_out_edges(state, node):
            if id(read) in reads and read_by_its_update(state, read, name):
                continue
            if not apart_across_iterations(loop, read.data.get_src_subset(read, state), stored):
                return False
    return True


def apart_across_iterations(loop: ControlFlowRegion, read: subsets.Subset, stored: list[subsets.Subset]) -> bool:
    """Whether no iteration of ``loop`` reads ``read`` where another writes one of ``stored``."""
    if not isinstance(loop, LoopRegion):
        return False
    start, end, step = (
        loop_analysis.get_init_assignment(loop),
        loop_analysis.get_loop_end(loop),
        loop_analysis.get_loop_stride(loop),
    )
    if start is None or end is None or step is None:
        return False
    itersym, varying = symbolic.pystr_to_symbolic(loop.loop_variable), loop_varying_symbols(loop)
    return all(smt_proves_disjoint_boxes(read, store, itersym, start, end, step, varying) for store in stored)


def read_by_its_update(state: SDFGState, read: gr.MultiConnectorEdge[mm.Memlet], name: str) -> bool:
    """Whether every leaf reached by ``read`` updates ``name`` back."""
    return all(leaf_updates(state, leaf, name) for leaf in state.memlet_tree(read).leaves())


def leaf_updates(state: SDFGState, leaf: gr.MultiConnectorEdge[mm.Memlet], name: str) -> bool:
    reader = leaf.dst
    if isinstance(reader, nodes.NestedSDFG):
        return leaf.dst_conn in reader.out_connectors and (
            only_read_modify_written(reader.sdfg, leaf.dst_conn) or updates_apart_from_the_rest(reader, leaf.dst_conn)
        )
    # Single-element staging may be forwarded; slabs are operands, not updates.
    if isinstance(reader, nodes.AccessNode) and state.out_degree(reader) == 1 and leaf.data.num_elements() == 1:
        reader = state.memlet_path(state.out_edges(reader)[0])[-1].dst
    if not isinstance(reader, nodes.Tasklet):
        return False
    written = [state.memlet_path(e)[-1].dst for e in data_out_edges(state, reader)]
    for _ in range(3):  # ``tasklet -> tmp -> copy -> tmp -> name`` at most
        if any(isinstance(n, nodes.AccessNode) and n.data == name for n in written):
            return True
        staged = [e for n in written if isinstance(n, nodes.AccessNode) for e in data_out_edges(state, n)]
        staged += [
            e
            for n in written
            if isinstance(n, nodes.Tasklet) and len(data_in_edges(state, n)) == 1
            for e in data_out_edges(state, n)
            if AugAssignToWCR.is_copy(n, e.src_conn, data_in_edges(state, n)[0].dst_conn)
        ]
        written = [state.memlet_path(e)[-1].dst for e in staged]
    return False


def updates_apart_from_the_rest(nsdfg: nodes.NestedSDFG, conn: str) -> bool:
    """Whether ``conn`` RMW-updated elements are disjoint from all other accesses/control reads in ``nsdfg``."""
    sdfg = nsdfg.sdfg
    if conn in loop_analysis.control_reads(sdfg):
        return False
    states = [b for b in sdfg.all_control_flow_blocks() if isinstance(b, SDFGState)]
    writes, reads, names = rmw_edges(states, frozenset({conn}))
    if conn not in names:
        return False
    updated: list[subsets.Subset] = []
    others: list[tuple[SDFGState, subsets.Subset]] = []
    for state in states:
        for node in state.data_nodes():
            if node.data != conn:
                continue
            for e in data_in_edges(state, node):
                subset = e.data.get_dst_subset(e, state)
                if subset is None:
                    return False
                # A constant store beside a same-element read is not an update.
                if (id(e) in writes or e.data.wcr is not None) and any(
                    ie.data.data == conn and ie.data.get_src_subset(ie, state) == subset
                    for ie in state.in_edges(e.src)
                    if not ie.data.is_empty()
                ):
                    updated.append(subset)
                else:
                    others.append((state, subset))
            for e in data_out_edges(state, node):
                subset = e.data.get_src_subset(e, state)
                if subset is None:
                    return False
                if not (id(e) in reads and isinstance(e.dst, nodes.Tasklet) and e.dst.out_connectors):
                    others.append((state, subset))
    resolver = SymbolResolver()
    return bool(updated) and all(
        subsets.intersects(subset, mine, resolver.facts_at(state)) == symbolic.Truth.FALSE
        for state, subset in others
        for mine in updated
    )


def names_across_nesting(state: SDFGState, name: str) -> dict[SDFG, set[str]]:
    """The containers a write of ``name`` in ``state`` reaches in each SDFG around it, through the nested SDFGs'
    output connectors."""
    names = {state.sdfg: {name}}
    sdfg = state.sdfg
    while sdfg.parent_nsdfg_node is not None and sdfg.parent is not None:
        nsdfg, outer = sdfg.parent_nsdfg_node, sdfg.parent
        reached = {e.data.data for e in outer.out_edges(nsdfg) if e.src_conn in names[sdfg] and not e.data.is_empty()}
        if not reached:
            break
        sdfg = outer.sdfg
        names[sdfg] = reached
    return names


def enclosing_loops_across_nesting(state: SDFGState) -> list[LoopRegion]:
    """The loops around ``state``, through the nested SDFGs it sits in."""
    loops: list[LoopRegion] = []
    block = state
    while block is not None:
        parent = block.parent_graph
        if isinstance(parent, LoopRegion):
            loops.append(parent)
        if isinstance(parent, SDFG):
            block = parent.parent
            continue
        block = parent
    return loops


def map_scope_conflict_free(state: SDFGState, entry: nodes.MapEntry, edges: list, names: set[str]) -> bool:
    """Whether the writes ``edges`` hand to ``names`` through the map ``entry`` are disjoint across iterations."""
    writes: dict[str, list[tuple[subsets.Subset, Any]]] = {name: [] for name in names}
    for edge in edges:
        if edge.data is None or edge.data.data not in writes:
            continue
        exact = exact_accesses(state, edge)
        if exact is None:
            if edge.data.subset is None:
                return False
            writes[edge.data.data].append((edge.data.subset, None))
            continue
        for access in exact:
            if access.subset is None:
                return False
            writes[edge.data.data].append((access.subset, access.guard))
    return array_facts.map_writes_conflict_free(state, entry, writes)


def accumulates(state: SDFGState, tasklet: nodes.Tasklet, cache: WcrRescues) -> bool:
    """Whether tasklet writes repeat across an enclosing iterator or refused loop that a WCR would unlock.

    Non-repeating writes, iteration-separated slots, and loop-private containers do not accumulate.
    """
    out_edges = [edge for edge in state.out_edges(tasklet) if edge.data.subset is not None]
    writes = [edge.data.subset for edge in out_edges]
    # Accumulator targets in both tasklet and staged-write namespaces.
    targets = {edge.dst.data for edge in out_edges if isinstance(edge.dst, nodes.AccessNode)}
    targets |= {
        staged.dst.data
        for edge in out_edges
        if isinstance(edge.dst, nodes.AccessNode)
        for staged in state.out_edges(edge.dst)
        if isinstance(staged.dst, nodes.AccessNode)
    }

    # What the innermost nest crossed so far writes of the accumulator, in the namespace being walked
    handed: list = []

    def separates(name: str | None, outer_name: str | None = None) -> bool:
        if name is not None and writes and all(write_subset_is_injective(w, [name]) for w in writes):
            return True
        return (
            outer_name is not None and bool(handed) and all(write_subset_is_injective(w, [outer_name]) for w in handed)
        )

    rename: dict[str, str] | None = None  # outer -> tasklet namespace while crossing nests
    block = state
    while block is not None:
        parent = block.parent_graph
        if isinstance(parent, LoopRegion) and parent.loop_variable:
            var = parent.loop_variable
            if not separates(var if rename is None else rename.get(var), var) and refused_on(parent, targets, cache):
                return True
        if isinstance(parent, SDFG):
            nsdfg = parent.parent_nsdfg_node
            outer = parent.parent
            if nsdfg is None or outer is None:
                return False
            out = [e for e in outer.out_edges(nsdfg) if e.src_conn in targets and not e.data.is_empty()]
            targets = {e.data.data for e in out}
            # Exact handed subsets avoid hiding row-specific writes behind a connector box.
            handed = [
                subset
                for e in out
                if e.data.subset is not None
                for subset in [m.subset for m in exact_accesses(outer, e) or []] or [e.data.subset]
            ]
            # Nest-owned containers are private to each call.
            if not targets:
                return False
            mapped = {}
            for inner, value in nsdfg.symbol_mapping.items():
                inner_name = str(inner) if rename is None else rename.get(str(inner))
                if inner_name is None:
                    continue
                for sym in symbolic.pystr_to_symbolic(str(value)).free_symbols:
                    mapped[str(sym)] = inner_name
            rename = mapped
            scope = outer.entry_node(nsdfg)
            while scope is not None:
                if not all(separates(rename.get(param), param) for param in scope.map.params):
                    proven = isinstance(scope, nodes.MapEntry) and map_scope_conflict_free(outer, scope, out, targets)
                    if not proven:
                        return not private_to_scope(outer, scope, targets)
                scope = outer.entry_node(scope)
            block = outer
            continue
        block = parent
    return False


def private_to_scope(state: SDFGState, entry: nodes.MapEntry, names: set[str]) -> bool:
    """Whether each of ``names`` is a transient every access of which lies in the scope of ``entry``: each
    iteration then works on its own copy."""
    sdfg = state.sdfg
    if not all(name in sdfg.arrays and sdfg.arrays[name].transient for name in names):
        return False
    inside = set(state.scope_subgraph(entry).nodes())
    for st in sdfg.states():
        for node in st.data_nodes():
            if node.data in names and (st is not state or node not in inside):
                return False
    return True


def augassign_to_wcr_candidates(
    state: SDFGState, cache: WcrRescues | None = None
) -> Iterator[tuple[int, AugAssignBinding]]:
    """Yield ``(expr_index, binding)`` local ``AugAssignToWCR`` candidates for tasklets in ``state``."""
    cache = WcrRescues() if cache is None else cache
    for node in state.nodes():
        if not isinstance(node, nodes.Tasklet):
            continue
        entry = state.entry_node(node)
        if entry is None:
            if accumulates(state, node, cache):
                yield from free_tasklet_augassign_candidates(state, node)
        elif isinstance(entry, nodes.MapEntry):
            yield from map_tasklet_augassign_candidates(state, entry, node)


def augassign_to_wcr_in_state(
    xform: AugAssignToWCR, sdfg: SDFG, state: SDFGState, cache: WcrRescues | None = None
) -> int:
    """Apply ``AugAssignToWCR`` to fixpoint in ``state`` using ``state.sdfg`` and a reused transform."""
    cache = WcrRescues() if cache is None else cache
    cfg_id = state.parent_graph.cfg_id
    state_id = state.block_id
    applied = 0
    changed = True
    while changed:
        changed = False
        for expr_index, binding in augassign_to_wcr_candidates(state, cache):
            xform.setup_match(sdfg, cfg_id, state_id, binding, expr_index, override=True)
            if not xform.can_be_applied(state, expr_index, sdfg, permissive=False):
                continue
            names = names_across_nesting(state, binding[AugAssignToWCR.output].data)
            xform.apply(state, sdfg)
            cache.rewritten(sdfg)
            for loop in enclosing_loops_across_nesting(state):
                # Keep cached rescues the rewrite made WCR.
                if not names.get(loop.sdfg, set()) & set(cache.rescued.get(loop) or ()):
                    cache.rescued.pop(loop, None)
            applied += 1
            changed = True
            break
    return applied


def _augassign_to_wcr_per_state(sdfg: SDFG) -> int:
    """Drive state-local ``AugAssignToWCR`` directly without repeated SDFG isomorphism scans.

    Re-read region nodes because rewrites may split off new states; non-permissive mode is required
    so scan recurrences are not rewritten as reductions.
    """
    xform = AugAssignToWCR()
    cache = WcrRescues()
    count = 0
    for cfr in sdfg.all_control_flow_regions(recursive=True):
        # Re-read nodes per step; apply may append a fission state.
        visited = OrderedSet()
        while True:
            block = next((b for b in cfr.nodes() if isinstance(b, SDFGState) and b not in visited), None)
            if block is None:
                break
            visited.add(block)
            # Use block.sdfg so nested SDFG descriptors resolve.
            count += augassign_to_wcr_in_state(xform, block.sdfg, block, cache)

    changed = True
    while changed:
        changed = False
        for cfr in sdfg.all_control_flow_regions(recursive=True):
            for block in list(cfr.nodes()):
                if not isinstance(block, SDFGState):
                    continue
                found = augassign_to_wcr_in_state(xform, block.sdfg, block, cache)
                count += found
                changed = changed or found > 0
    return count


def loop_iteration_assigned_symbols(loop: LoopRegion) -> set[str]:
    """Symbols reassigned per iteration anywhere in ``loop``, including guarded/nested iedges."""
    assigned: set[str] = set()
    for region in (loop, *loop.all_control_flow_regions(recursive=True)):
        for edge in region.edges():
            assigned.update(edge.data.assignments.keys())
    return assigned


def constant_element_count(subset, facts: symbolic.Facts) -> int | None:
    """Integer number of elements in ``subset``, or ``None`` if non-constant."""
    if subset is None:
        return None
    try:
        s = symbolic.simplify(subset.num_elements(), facts)
    except Exception:
        return None
    return int(s) if s.is_Integer else None


def subset_uses_symbol(subset: subsets.Subset, sym: sympy.Symbol) -> bool:
    # Compare by name because symbol identity includes dtype.
    return subset is not None and str(sym) in subset.free_symbols


def _scalar_equiv(sdfg: SDFG, a: str, b: str) -> bool:
    """Same descriptor, or two distinct dtype-compatible scalar-equivalents."""
    if a == b:
        return True
    da, db = sdfg.arrays.get(a), sdfg.arrays.get(b)
    if da is None or db is None or da.dtype != db.dtype:
        return False

    def scalar_like(d) -> bool:
        return isinstance(d, data.Scalar) or (isinstance(d, data.Array) and all(s == 1 for s in d.shape))

    return scalar_like(da) and scalar_like(db)


def chase_forward_to_accum(state, sdfg: SDFG, start_node, start_subset, facts: symbolic.Facts):
    """Chase single-element transient copy chains to their destination, returning ``(name, subset, walked)``."""
    cur, cur_sub = start_node, start_subset
    visited = []
    while True:
        if cur in visited:
            return cur.data, cur_sub, visited
        visited.append(cur)
        desc = sdfg.arrays.get(cur.data)
        if desc is None or not desc.transient:
            return cur.data, cur_sub, visited
        out_edges = state.out_edges(cur)
        in_edges = state.in_edges(cur)
        if len(out_edges) != 1 or len(in_edges) != 1:
            return cur.data, cur_sub, visited
        oe = out_edges[0]
        if (
            not isinstance(oe.dst, nodes.AccessNode)
            or oe.data is None
            or oe.data.subset is None
            or constant_element_count(oe.data.subset, facts) != constant_element_count(cur_sub, facts)
        ):
            return cur.data, cur_sub, visited
        cur, cur_sub = oe.dst, oe.data.subset


def _expand_over_loop(
    subset: subsets.Subset, loop_var: sympy.Symbol, start, end, facts: symbolic.Facts, loop_stride=1
) -> subsets.Range | None:
    """Widen one affine ascending integer reduction axis over ``[start, end]`` by ``loop_stride``; other axes stay."""
    if not isinstance(subset, subsets.Range):
        return None
    loop_var_name = str(loop_var)
    ranges = []
    widened = False
    for rb, re_, rs in subset.ndrange():
        if rb != re_ or rs != 1:
            return None
        rb_sym = symbolic.pystr_to_symbolic(str(rb))
        ivar = next((s for s in rb_sym.free_symbols if str(s) == loop_var_name), None)
        if ivar is None:
            ranges.append((rb, re_, 1))
            continue
        if widened:
            return None  # diagonal index, not one widened box
        widened = True
        coeff = symbolic.simplify(sympy.diff(rb_sym, ivar), facts)
        off = symbolic.simplify(rb_sym - coeff * ivar, facts)
        if coeff.has(ivar) or off.has(ivar):
            return None  # non-linear
        if not (
            symbolic.integral_quotient(coeff)
            and symbolic.ask(symbolic.predicate_relation(symbolic.Predicate.POSITIVE, coeff), facts)
            is symbolic.Truth.TRUE
        ):
            return None  # only ascending integer read stride
        step = symbolic.simplify(coeff * loop_stride, facts)
        ranges.append(
            (symbolic.simplify(coeff * start + off, facts), symbolic.simplify(coeff * end + off, facts), step)
        )
    return subsets.Range(ranges)


def _cmp_to_wcr(cond, target: str, array: str) -> str | None:
    """Map a ``sym <cmp> arr[...]`` (or reversed) guard to a max/min WCR."""
    try:
        tree = ast.parse(cond.as_string, mode="eval").body
    except (SyntaxError, TypeError, ValueError):
        return None

    def is_target(node: ast.expr) -> bool:
        return isinstance(node, ast.Name) and node.id == target

    def is_array(node: ast.expr) -> bool:
        return isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == array

    found = guarded_update(tree, is_array, is_target)
    return None if found is None else extreme_wcr(found.op)


def _extract_any_pattern(
    cond, const_rhs: int, target: str, sdfg: SDFG, loop_var_sym, start, end, stride, facts: symbolic.Facts
) -> Optional["_Reduction"]:
    """Match ``{sym: const}`` guarded conditional-iedge any/all; assumes guard array is 0/1-valued."""
    if const_rhs == 1:
        wcr = "lambda a, b: a | b"
    elif const_rhs == 0:
        wcr = "lambda a, b: a & b"
    else:
        return None

    try:
        tree = ast.parse(cond.as_string, mode="eval").body
    except (SyntaxError, TypeError, ValueError):
        return None
    if not isinstance(tree, ast.Compare) or len(tree.ops) != 1:
        return None
    left, right = tree.left, tree.comparators[0]

    def _is_subscript_on_array(n):
        return isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id in sdfg.arrays

    def _is_int_const(n):
        return isinstance(n, ast.Constant) and isinstance(n.value, int)

    if _is_subscript_on_array(left) and _is_int_const(right):
        sub = left
    elif _is_subscript_on_array(right) and _is_int_const(left):
        sub = right
    else:
        return None

    array = sub.value.id
    slice_node = sub.slice
    args_ast = slice_node.elts if isinstance(slice_node, ast.Tuple) else [slice_node]

    try:
        sym_args = [symbolic.pystr_to_symbolic(ast.unparse(a)) for a in args_ast]
    except Exception:
        return None

    if len(sym_args) != len(sdfg.arrays[array].shape):
        return None

    # Exactly one linear axis may depend on the loop variable (matched by name).
    loop_var_name = str(loop_var_sym)
    axis_for_iter = None
    offset = None
    for i, a in enumerate(sym_args):
        ivar = next((s for s in a.free_symbols if str(s) == loop_var_name), None)
        if ivar is not None:
            if axis_for_iter is not None:
                return None
            axis_for_iter = i
            try:
                off = symbolic.simplify(a - ivar, facts)
            except Exception:
                return None
            if off.has(ivar):
                return None
            offset = off
    if axis_for_iter is None:
        return None

    ranges = []
    for i, a in enumerate(sym_args):
        if i == axis_for_iter:
            ranges.append((symbolic.simplify(start + offset, facts), symbolic.simplify(end + offset, facts), stride))
        else:
            ranges.append((a, a, 1))
    return _Reduction(
        wcr=wcr,
        accum=target,
        accum_subset=subsets.Range([(0, 0, 1)]),
        array=array,
        array_subset=subsets.Range(ranges),
    )


def _extract_reduce_nest(
    loop: LoopRegion, state: SDFGState, loop_var_sym, start, end, stride, facts: symbolic.Facts
) -> _Reduction | None:
    """Widen an inner ``Reduce`` over the same loop-invariant accumulator slot along the moving loop axis."""
    reduces = [n for n in state.nodes() if isinstance(n, Reduce)]
    if len(reduces) != 1 or state.number_of_nodes() != 3:
        return None
    red = reduces[0]
    in_edges, out_edges = state.in_edges(red), state.out_edges(red)
    if red.identity is not None or len(in_edges) != 1 or len(out_edges) != 1:
        return None
    src, dst = in_edges[0].src, out_edges[0].dst
    if not isinstance(src, nodes.AccessNode) or not isinstance(dst, nodes.AccessNode) or src.data == dst.data:
        return None
    read, accum_subset = in_edges[0].data.subset, out_edges[0].data.subset
    if red.axes is not None and sorted(red.axes) != list(range(read.dims())):
        return None
    if constant_element_count(accum_subset, facts) != 1 or subset_uses_symbol(accum_subset, loop_var_sym):
        return None
    assigned = loop_iteration_assigned_symbols(loop)
    if any(str(sym) in assigned for subset in (read, accum_subset) for sym in subset.free_symbols):
        return None
    ranges = list(read.ndrange())
    moving = [k for k, rng in enumerate(ranges) if subset_uses_symbol(subsets.Range([rng]), loop_var_sym)]
    if len(moving) != 1:
        return None
    widened = _expand_over_loop(subsets.Range([ranges[moving[0]]]), loop_var_sym, start, end, facts, stride)
    if widened is None:
        return None
    ranges[moving[0]] = widened.ndrange()[0]
    return _Reduction(red.wcr, dst.data, copy.deepcopy(accum_subset), src.data, subsets.Range(ranges))


def _extract(loop: LoopRegion, sdfg: SDFG, permissive: bool = False) -> _Reduction | None:
    if not loop.loop_variable:
        return None
    start = loop_analysis.get_init_assignment(loop)
    end = loop_analysis.get_loop_end(loop)
    stride = loop_analysis.get_loop_stride(loop)
    if start is None or end is None or stride is None:
        return None
    facts = sdfg.facts()
    # Only ascending integer strides fold into the reduced subset.
    if stride != 1:
        try:
            if int(stride) <= 0:
                return None
        except (TypeError, ValueError):
            return None

    blocks = loop.nodes()
    loop_var = loop.loop_variable
    # Carry the declared dtype: ``has``/subtraction below match on symbol identity, which includes it.
    loop_var_sym = symbolic.symbol(loop_var, sdfg.symbols.get(loop_var))

    # Tasklet pattern: single state, one tasklet, exactly two data inputs; this keeps GEMM contractions
    # off the Reduce path for LiftContractions.
    if len(blocks) == 1 and isinstance(blocks[0], SDFGState):
        state = blocks[0]
        nest = _extract_reduce_nest(loop, state, loop_var_sym, start, end, stride, facts)
        if nest is not None:
            return nest
        tasklet = None
        for n in state.nodes():
            if isinstance(n, nodes.Tasklet):
                if tasklet is not None:
                    return None
                tasklet = n
            elif not isinstance(n, nodes.AccessNode):
                return None
        if tasklet is None:
            return None
        if tasklet.code.language != dtypes.Language.Python:
            return None

        # Tasklet must have exactly 2 data inputs and 1 data output.
        def _has_data(e):
            return e.data is not None and not e.data.is_empty()

        in_edges = [e for e in state.in_edges(tasklet) if _has_data(e)]
        out_edges = [e for e in state.out_edges(tasklet) if _has_data(e)]
        if len(in_edges) != 2 or len(out_edges) != 1:
            return None

        write_edge = out_edges[0]
        if not isinstance(write_edge.dst, nodes.AccessNode):
            return None
        update = AugAssignToWCR.assignment(tasklet, write_edge.src_conn)
        if update is None:
            return None
        accum = write_edge.dst.data
        if accum not in sdfg.arrays:
            return None
        write_subset = write_edge.data.subset
        if constant_element_count(write_subset, facts) != 1 or subset_uses_symbol(write_subset, loop_var_sym):
            return None
        # A slot indexed by a loop-iedge-assigned symbol moves each iteration, not one reduction slot.
        loop_iedge_assignees = set()
        for e in loop.edges():
            loop_iedge_assignees.update(e.data.assignments.keys())
        for free_sym in write_subset.free_symbols:
            if str(free_sym) in loop_iedge_assignees:
                return None
        # Chase staging copies so scalar-like accesses match their destination descriptor.
        final_accum, final_subset, chain = chase_forward_to_accum(state, sdfg, write_edge.dst, write_subset, facts)

        # Resolve each tasklet input.
        resolved = []
        for e in in_edges:
            src = e.src
            if not isinstance(src, nodes.AccessNode):
                return None
            desc = sdfg.arrays.get(src.data)
            if desc is None:
                return None
            if desc.transient and len(state.in_edges(src)) == 1 and len(state.out_edges(src)) == 1:
                pred = state.in_edges(src)[0]
                if (
                    not isinstance(pred.src, nodes.AccessNode)
                    or pred.data is None
                    or pred.data.subset is None
                    or constant_element_count(e.data.subset, facts) != constant_element_count(pred.data.subset, facts)
                ):
                    return None
                resolved.append((pred.src.data, copy.deepcopy(pred.data.subset), e.dst_conn))
            else:
                resolved.append((src.data, e.data.subset, e.dst_conn))

        # Accumulator must be loop-carried; loop-invariant scalars are not reductions.
        carried = {an.data for st in loop.states() for an in st.data_nodes() if is_written(st, an)}
        accum_ok = False
        array, arr_subset = None, None
        carried_accum, carried_sub, carried_conn, array_conn = None, None, None, None
        for name, sub, conn in resolved:
            if subset_uses_symbol(sub, loop_var_sym):
                if array is not None:
                    return None
                array, arr_subset, array_conn = name, sub, conn
            elif (
                constant_element_count(sub, facts) == 1
                and name in carried
                and (
                    (name == accum and sub == write_subset)
                    or (name == final_accum and sub == final_subset)
                    or (name == final_accum and name != accum and _scalar_equiv(sdfg, name, accum))
                )
            ):
                accum_ok = True
                carried_accum, carried_sub, carried_conn = name, sub, conn
        if not accum_ok or array is None or array == accum:
            return None
        # Only a direct fold of the two inputs matches a raw-array Reduce.
        found = AugAssignToWCR.increment(update.value, carried_conn)
        if found is None or found[0] not in _REDUCE_WCR:
            return None
        if not (isinstance(found[1], ast.Name) and found[1].id == array_conn):
            return None
        wcr = _REDUCE_WCR[found[0]]

        # Reduce into the carried accumulator holding the pre-loop seed, not a temporary staging target.
        if carried_accum != accum:
            if staged_elsewhere(sdfg, loop, [n for n in chain if n.data != carried_accum]):
                return None
            accum, write_subset = carried_accum, carried_sub

        # A pure reduction writes only the accumulator (and its staging chain); any other live write is
        # a scan output. A running carry copied to a moving slot also refuses, while loop-local
        # tasklet-written staging temps stay allowed.
        allowed = {accum} | ({carried_accum} if carried_accum is not None else set())
        for st in loop.states():
            for an in st.data_nodes():
                if not is_written(st, an):
                    continue
                if an.data in allowed:
                    # A second accumulator writer ends the fold.
                    if an not in chain:
                        return None
                    continue
                if not sdfg.arrays[an.data].transient:
                    return None
                for e in st.in_edges(an):
                    src, sub = e.src, (e.data.subset if e.data is not None else None)
                    if (
                        isinstance(src, nodes.AccessNode)
                        and src.data in allowed
                        and sub is not None
                        and (
                            subset_uses_symbol(sub, loop_var_sym)
                            or any(str(fs) in loop_iedge_assignees for fs in sub.free_symbols)
                        )
                    ):
                        return None

        expanded = _expand_over_loop(arr_subset, loop_var_sym, start, end, facts, stride)
        if expanded is None:
            return None
        # An input wider than the accumulator would be truncated before the fold, not after each update
        acc_dtype = sdfg.arrays[accum].dtype
        if dtypes.result_type_of(acc_dtype, sdfg.arrays[array].dtype) != acc_dtype:
            return None
        return _Reduction(wcr, accum, write_subset, array, expanded)

    # Interstate-edge pattern: two empty states and one assignment edge, possibly under a guarded branch.
    cond = None
    body: ControlFlowRegion = loop
    if len(blocks) == 1 and isinstance(blocks[0], ConditionalBlock):
        cb = blocks[0]
        if len(cb.branches) != 1:
            return None
        cond, body = cb.branches[0]
        if cond is None:
            return None
        blocks = body.nodes()

    if len(blocks) == 2 and all(isinstance(b, SDFGState) for b in blocks):
        s1, s2 = blocks
        if s1.nodes() or s2.nodes():
            return None
        edges = body.edges()
        if len(edges) != 1:
            return None
        (edge,) = edges
        if {edge.src, edge.dst} != {s1, s2}:
            return None
        assignments = edge.data.assignments or {}
        if len(assignments) != 1:
            return None
        ((target, expr_str),) = assignments.items()
        # Interstate-edge assignment targets are always DaCe symbols.
        if target not in sdfg.symbols:
            return None

        try:
            expr = symbolic.pystr_to_symbolic(expr_str)
        except Exception:
            return None

        if cond is None:
            fold = reduction_fold(expr, target)
            if fold is None:
                return None
            wcr, arr_call = fold
            if not (isinstance(arr_call, Subscript) and symbolic.arrays(arr_call) & sdfg.arrays.keys()):
                return None
        else:
            # Any/all assumes permissively that the guard array is 0/1-valued.
            if permissive and isinstance(expr, sympy.Integer) and int(expr) in (0, 1):
                return _extract_any_pattern(cond, int(expr), target, sdfg, loop_var_sym, start, end, stride, facts)
            # Pure copy ``sym = arr[f(i)]`` gated by a max/min comparison.
            if not (isinstance(expr, Subscript) and symbolic.arrays(expr) & sdfg.arrays.keys()):
                return None
            arr_call = expr
            wcr = _cmp_to_wcr(cond, target, str(arr_call.args[0]))
            if wcr is None:
                return None

        array = str(arr_call.args[0])
        # ``Subscript`` carries the head plus indices, so a 1-D access has two args.
        if len(sdfg.arrays[array].shape) != 1 or len(arr_call.args) != 2:
            return None
        # A loop-invariant index repeats one element and is refused.
        index = arr_call.args[1]
        ivar = next((s for s in index.free_symbols if str(s) == str(loop_var_sym)), None)
        if ivar is None:
            return None
        offset = symbolic.simplify(index - ivar, facts)
        if offset.has(ivar):
            return None

        return _Reduction(
            wcr=wcr,
            accum=target,
            accum_subset=subsets.Range([(0, 0, 1)]),
            array=array,
            array_subset=subsets.Range(
                [(symbolic.simplify(start + offset, facts), symbolic.simplify(end + offset, facts), stride)]
            ),
        )

    return None


def _lift(parent: ControlFlowRegion, loop: LoopRegion, info: _Reduction):
    """Replace ``loop`` with a ``Reduce`` into its data accumulator or a seeded symbol temporary."""
    root = _owner_sdfg(parent)
    facts = root.facts()
    fsyms = set(root.free_symbols)

    was_start = parent.start_block is loop
    in_edges = list(parent.in_edges(loop))
    out_edges = list(parent.out_edges(loop))
    extra_assignments: dict[str, str] = {}

    if info.accum in root.arrays:
        red_state = parent.add_state(loop.label + "_reduce", is_start_block=was_start)
        entry = red_state
        dest_name, dest_subset = info.accum, info.accum_subset
    else:
        tmp_name, _ = root.add_scalar(
            f"_red_tmp_{info.accum}", dtype=root.symbols[info.accum], transient=True, find_new_name=True
        )
        init_state = parent.add_state(loop.label + "_init", is_start_block=was_start)
        red_state = parent.add_state(loop.label + "_reduce")
        parent.add_edge(init_state, red_state, dace.InterstateEdge())
        seed = init_state.add_tasklet("seed", set(), {"_out"}, f"_out = {info.accum}")
        init_state.add_edge(
            seed,
            "_out",
            init_state.add_write(tmp_name),
            None,
            mm.Memlet(data=tmp_name, subset=subsets.Range([(0, 0, 1)])),
        )
        entry = init_state
        dest_name = tmp_name
        dest_subset = subsets.Range([(0, 0, 1)])
        extra_assignments[info.accum] = tmp_name

    for e in in_edges:
        parent.add_edge(e.src, entry, e.data)
    for e in out_edges:
        assigns = dict(e.data.assignments or {})
        assigns.update(extra_assignments)
        cond = e.data.condition.as_string if e.data.condition is not None else "1"
        parent.add_edge(red_state, e.dst, dace.InterstateEdge(condition=cond, assignments=assigns))
    parent.remove_node(loop)
    # Removing the consumed loop removes the iterator definition; undeclare it to avoid dangling symbols in nests.
    var = loop.loop_variable
    if var in root.free_symbols - fsyms and var in root.symbols:
        if root.parent_nsdfg_node is None or var not in root.parent_nsdfg_node.symbol_mapping:
            root.remove_symbol(var)

    arr = red_state.add_read(info.array)
    dst = red_state.add_write(dest_name)
    red = red_state.add_reduce(info.wcr, axes=list(range(len(info.array_subset))), identity=None)
    red_state.add_edge(arr, None, red, "_in", mm.Memlet(data=info.array, subset=info.array_subset))
    red_state.add_edge(red, "_out", dst, None, mm.Memlet(data=dest_name, subset=dest_subset))


def _lift_wcr_scalar(parent: ControlFlowRegion, loop: LoopRegion, info: _Reduction):
    """Replace ``loop`` with seeded explicit loop carrying a WCR-on-scalar memlet and writeback for mapping."""

    root = _owner_sdfg(parent)

    was_start = parent.start_block is loop
    in_edges = list(parent.in_edges(loop))
    out_edges = list(parent.out_edges(loop))
    extra_assignments: dict[str, str] = {}

    accum_in_arrays = info.accum in root.arrays
    dtype = root.arrays[info.accum].dtype if accum_in_arrays else root.symbols[info.accum]
    priv_name, _ = root.add_scalar(f"_priv_{info.accum}", dtype=dtype, transient=True, find_new_name=True)

    init_state = parent.add_state(loop.label + "_priv_init", is_start_block=was_start)
    if accum_in_arrays:
        seed_r = init_state.add_read(info.accum)
        seed_w = init_state.add_write(priv_name)
        init_state.add_edge(
            seed_r, None, seed_w, None, mm.Memlet(data=info.accum, subset=copy.deepcopy(info.accum_subset))
        )
    else:
        seed = init_state.add_tasklet("seed", set(), {"_out"}, f"_out = {info.accum}")
        init_state.add_edge(
            seed,
            "_out",
            init_state.add_write(priv_name),
            None,
            mm.Memlet(data=priv_name, subset=subsets.Range([(0, 0, 1)])),
        )

    new_loop = LoopRegion(
        loop.label + "_priv",
        condition_expr=loop.loop_condition.as_string,
        loop_var=loop.loop_variable,
        initialize_expr=loop.init_statement.as_string,
        update_expr=loop.update_statement.as_string,
    )
    # Carry the sequential pin so nested reductions stay sequential downstream.
    new_loop.pinned_by = loop.pinned_by
    parent.add_node(new_loop, ensure_unique_name=True)  # derived label; wired below by object ref

    body = new_loop.add_state(loop.label + "_body", is_start_block=True)
    arr_an = body.add_read(info.array)
    priv_an = body.add_write(priv_name)
    # Project the widened reduction axis back onto its per-iteration index; invariant axes stay.
    iter_sym = symbolic.pystr_to_symbolic(loop.loop_variable)
    loop_start = loop_analysis.get_init_assignment(loop)
    loop_end = loop_analysis.get_loop_end(loop)
    loop_stride = loop_analysis.get_loop_stride(loop)
    facts = SymbolResolver().facts_at(loop)
    per_iter_ranges = []
    for axis, (lo, hi, st) in enumerate(info.array_subset.ndrange()):
        # The reduction axis is the one whose element count matches the iteration count.
        is_reduction_axis = False
        coeff = None
        if loop_start is not None and loop_end is not None and loop_stride is not None and loop_stride != 0 and st != 0:
            coeff = symbolic.simplify(st / loop_stride, facts)
            axis_elems = symbolic.simplify((hi - lo) / st + 1, facts)
            iters = symbolic.simplify((loop_end - loop_start) / loop_stride + 1, facts)
            if (
                symbolic.integral_quotient(coeff)
                and symbolic.ask(symbolic.predicate_relation(symbolic.Predicate.POSITIVE, coeff), facts)
                is symbolic.Truth.TRUE
                and not symbolic.inequal_symbols(axis_elems, iters)
            ):
                is_reduction_axis = True
        if is_reduction_axis:
            idx = symbolic.simplify(coeff * iter_sym + (lo - coeff * loop_start), facts)
            per_iter_ranges.append((idx, idx, 1))
        else:
            per_iter_ranges.append((lo, hi, st))
    body.add_edge(
        arr_an,
        None,
        priv_an,
        None,
        mm.Memlet(
            data=info.array,
            subset=subsets.Range(per_iter_ranges),
            other_subset=subsets.Range([(0, 0, 1)]),
            wcr=info.wcr,
        ),
    )

    wb_state = parent.add_state(loop.label + "_priv_wb")
    if accum_in_arrays:
        wb_r = wb_state.add_read(priv_name)
        wb_w = wb_state.add_write(info.accum)
        wb_state.add_edge(wb_r, None, wb_w, None, mm.Memlet(data=info.accum, subset=copy.deepcopy(info.accum_subset)))
    else:
        extra_assignments[info.accum] = priv_name

    parent.add_edge(init_state, new_loop, dace.InterstateEdge())
    parent.add_edge(new_loop, wb_state, dace.InterstateEdge())
    for e in in_edges:
        parent.add_edge(e.src, init_state, e.data)
    for e in out_edges:
        assigns = dict(e.data.assignments or {})
        assigns.update(extra_assignments)
        cond = e.data.condition.as_string if e.data.condition is not None else "1"
        parent.add_edge(wb_state, e.dst, dace.InterstateEdge(condition=cond, assignments=assigns))
    parent.remove_node(loop)
    if accum_in_arrays:
        expose_as_input(root, info.accum)


def _extract_wcr_body(loop: LoopRegion, sdfg: SDFG):
    """Locate exactly one WCR write to a loop-invariant single-element non-transient slot."""
    facts = sdfg.facts()
    if not loop.loop_variable:
        return None
    loop_var_sym = symbolic.pystr_to_symbolic(loop.loop_variable)
    loop_iedge_assignees = loop_iteration_assigned_symbols(loop)
    candidates = []
    for state in loop.states():
        # A WCR write inside a nested loop is the nested loop's reduction, not ours.
        if enclosing_loops(state, loop):
            continue
        for e in state.edges():
            if e.data is None or e.data.wcr is None:
                continue
            if not isinstance(e.dst, nodes.AccessNode):
                continue
            desc = sdfg.arrays.get(e.dst.data)
            if desc is None or desc.transient:
                continue
            if e.data.subset is None or subset_uses_symbol(e.data.subset, loop_var_sym):
                continue
            if constant_element_count(e.data.subset, facts) != 1:
                continue
            if any(str(s) in loop_iedge_assignees for s in e.data.subset.free_symbols):
                continue
            # Constant tasklet increments are induction variables, not array folds.
            if isinstance(e.src, nodes.Tasklet) and not e.src.in_connectors:
                continue
            candidates.append((state, e, e.dst.data, copy.deepcopy(e.data.subset)))
    if len(candidates) != 1:
        return None
    # Loop-invariant updates are induction variables, not parallel reductions.
    if not reads_loop_varying(candidates[0][0], loop_var_sym):
        return None
    wcr_edge, accum_name, accum_subset = candidates[0][1], candidates[0][2], candidates[0][3]
    if slot_accessed_besides(loop, {wcr_edge}, accum_name, accum_subset, sdfg.arrays[accum_name]):
        return None
    return candidates[0]


def reads_loop_varying(state: SDFGState, loop_var: symbolic.symbol) -> bool:
    """Whether ``state`` reads a memlet subset or runs a tasklet that names ``loop_var``."""
    name = str(loop_var)
    for edge in state.edges():
        if not edge.data.is_empty() and edge.data.subset is not None and subset_uses_symbol(edge.data.subset, loop_var):
            return True
    return any(isinstance(node, nodes.Tasklet) and name in node.free_symbols for node in state.nodes())


def slot_accessed_besides(
    loop: LoopRegion,
    own_edges: set[gr.MultiConnectorEdge[mm.Memlet]],
    accum_name: str,
    accum_subset: subsets.Subset,
    accum_desc: data.Data,
) -> bool:
    """Whether any non-``own_edges`` access or control read touches the privatized slot over ``loop``."""
    facts = SymbolResolver().facts_at(loop)
    # Propagate each access over all loop iterations before comparing with the slot.
    start, end, stride = (
        loop_analysis.get_init_assignment(loop),
        loop_analysis.get_loop_end(loop),
        loop_analysis.get_loop_stride(loop),
    )
    iterations = None if None in (start, end, stride) else subsets.Range([(start, end, stride)])
    for state in loop.states():
        for node in state.data_nodes():
            if node.data != accum_name:
                continue
            touched = [(e, e.data.get_dst_subset(e, state)) for e in state.in_edges(node)]
            touched += [(e, e.data.get_src_subset(e, state)) for e in state.out_edges(node)]
            for edge, subset in touched:
                if edge in own_edges or edge.data.is_empty():
                    continue
                # Missing subset refuses conservatively; a wrong retarget would drop terms.
                if subset is None:
                    return True
                if iterations is not None:
                    subset = propagate_subset(
                        [mm.Memlet(data=accum_name, subset=subset)], accum_desc, [loop.loop_variable], iterations, facts
                    ).subset
                if subsets.intersects(subset, accum_subset, facts) is not symbolic.Truth.FALSE:
                    return True
    return accum_name in loop_analysis.control_reads(loop)


def staged_elsewhere(sdfg: SDFG, loop: LoopRegion, staged: list[nodes.AccessNode]) -> bool:
    """Whether staging-copy containers are used outside their chain, where a fold would change them."""
    names = {node.data for node in staged}
    if not names:
        return False
    if names & loop_analysis.control_reads(loop):
        return True
    if any(n.data in names and n not in staged for st in loop.states() for n in st.data_nodes()):
        return True
    return loop_analysis.read_outside(sdfg, loop, names, names)


def wrap_private_accumulator(
    parent: ControlFlowRegion, loop: LoopRegion, accum_name: str, accum_subset: subsets.Subset, priv_name: str
) -> None:
    """Wrap one privatized loop in its seed and write-back states, preserving external edges in place."""
    was_start = parent.start_block is loop
    in_edges = list(parent.in_edges(loop))
    out_edges = list(parent.out_edges(loop))

    init_state = parent.add_state(loop.label + "_priv_init", is_start_block=was_start)
    init_state.add_edge(
        init_state.add_read(accum_name),
        None,
        init_state.add_write(priv_name),
        None,
        mm.Memlet(data=accum_name, subset=copy.deepcopy(accum_subset)),
    )
    wb_state = parent.add_state(loop.label + "_priv_wb")
    wb_state.add_edge(
        wb_state.add_read(priv_name),
        None,
        wb_state.add_write(accum_name),
        None,
        mm.Memlet(data=accum_name, subset=copy.deepcopy(accum_subset)),
    )

    for e in in_edges:
        parent.remove_edge(e)
        parent.add_edge(e.src, init_state, e.data)
    parent.add_edge(init_state, loop, dace.InterstateEdge())
    parent.add_edge(loop, wb_state, dace.InterstateEdge())
    for e in out_edges:
        parent.remove_edge(e)
        parent.add_edge(wb_state, e.dst, e.data)
    expose_as_input(_owner_sdfg(parent), accum_name)


def _lift_wcr_scalar_retarget(
    parent: ControlFlowRegion,
    loop: LoopRegion,
    wcr_state: SDFGState,
    wcr_edge,
    accum_name: str,
    accum_subset: subsets.Subset,
):
    """Wrap ``loop`` with seed/writeback and retarget its in-body WCR to a transient scalar."""

    root = _owner_sdfg(parent)

    desc = root.arrays[accum_name]
    priv_name, _ = root.add_scalar(f"_priv_{accum_name}", dtype=desc.dtype, transient=True, find_new_name=True)

    accum_sink = wcr_edge.dst
    wcr_state.remove_edge(wcr_edge)
    priv_an = wcr_state.add_write(priv_name)
    wcr_state.add_edge(
        wcr_edge.src,
        wcr_edge.src_conn,
        priv_an,
        None,
        mm.Memlet(data=priv_name, subset=subsets.Range([(0, 0, 1)]), wcr=wcr_edge.data.wcr),
    )
    if wcr_state.degree(accum_sink) == 0:
        wcr_state.remove_node(accum_sink)

    wrap_private_accumulator(parent, loop, accum_name, accum_subset, priv_name)


def _extract_multi_state_chain(loop: LoopRegion, sdfg: SDFG):
    """Find an accumulator carry/update/passthrough chain longer than ``AugAssignToWCR``'s 5-node pattern."""
    facts = sdfg.facts()
    if not loop.loop_variable:
        return None
    loop_var_sym = symbolic.pystr_to_symbolic(loop.loop_variable)
    # Slot-index symbols assigned on body iedges can move a scatter target without naming the iterator.
    loop_iedge_assignees = loop_iteration_assigned_symbols(loop)
    for state in loop.states():
        # Inner-loop reduction chains belong to the inner loop; wrapping the outer would lose per-outer reset.
        if enclosing_loops(state, loop):
            continue
        by_data: dict[str, list[nodes.AccessNode]] = {}
        for n in state.nodes():
            if isinstance(n, nodes.AccessNode):
                by_data.setdefault(n.data, []).append(n)
        for data_name, ans in by_data.items():
            sources = [n for n in ans if state.in_degree(n) == 0 and state.out_degree(n) >= 1]
            sinks = [n for n in ans if state.in_degree(n) >= 1 and state.out_degree(n) == 0]
            if len(sources) != 1 or len(sinks) != 1:
                continue
            src_an, sink_an = sources[0], sinks[0]

            # Carry source's single edge must feed a tasklet.
            src_out = list(state.out_edges(src_an))
            if len(src_out) != 1:
                continue
            carry_in_edge = src_out[0]
            if not isinstance(carry_in_edge.dst, nodes.Tasklet):
                continue
            final_tasklet = carry_in_edge.dst

            # Walk back through transient passthroughs to the same final tasklet.
            sink_in = list(state.in_edges(sink_an))
            if len(sink_in) != 1:
                continue
            last_write_edge = sink_in[0]
            # Already a reduction write (a chain this pass retargeted): nothing left to collapse.
            if last_write_edge.data is not None and last_write_edge.data.wcr is not None:
                continue
            cur_edge = last_write_edge
            cur_src = cur_edge.src
            staged: list[nodes.AccessNode] = []
            while isinstance(cur_src, nodes.AccessNode):
                desc = sdfg.arrays.get(cur_src.data)
                if (
                    desc is None
                    or not desc.transient
                    or state.in_degree(cur_src) != 1
                    or state.out_degree(cur_src) != 1
                ):
                    break
                staged.append(cur_src)
                prev = list(state.in_edges(cur_src))[0]
                cur_edge = prev
                cur_src = cur_edge.src
            if cur_src is not final_tasklet:
                continue
            first_write_edge = cur_edge

            # Carry read and final write must name the same constant invariant slot.
            carry_subset = carry_in_edge.data.subset if carry_in_edge.data is not None else None
            write_subset = last_write_edge.data.subset if last_write_edge.data is not None else None
            if carry_subset is None or write_subset is None:
                continue
            if constant_element_count(carry_subset, facts) != 1 or constant_element_count(write_subset, facts) != 1:
                continue
            if subset_uses_symbol(carry_subset, loop_var_sym) or subset_uses_symbol(write_subset, loop_var_sym):
                continue
            if any(
                str(sym) in loop_iedge_assignees
                for subset in (carry_subset, write_subset)
                for sym in subset.free_symbols
            ):
                continue
            if str(carry_subset) != str(write_subset):
                continue

            # Tasklet: exactly 2 data inputs (carry + value), 1 data output.
            data_in = [e for e in state.in_edges(final_tasklet) if e.data is not None and not e.data.is_empty()]
            data_out = [e for e in state.out_edges(final_tasklet) if e.data is not None and not e.data.is_empty()]
            if len(data_in) != 2 or len(data_out) != 1:
                continue
            if carry_in_edge not in data_in:
                continue
            # Only a direct carry operator update is an accumulation.
            assign = AugAssignToWCR.assignment(final_tasklet, data_out[0].src_conn)
            update = None if assign is None else AugAssignToWCR.increment(assign.value, carry_in_edge.dst_conn)
            if update is None:
                continue

            # The chain must carry the tasklet result, not merely be ordered by an empty memlet.
            if first_write_edge is not data_out[0]:
                continue

            # Last body-wide check: other reads/writes of the slot would alias the seeded original.
            if slot_accessed_besides(
                loop, {carry_in_edge, last_write_edge}, data_name, carry_subset, sdfg.arrays[data_name]
            ):
                continue

            # The staging copies then hold the increment, not the running value.
            if staged_elsewhere(sdfg, loop, staged):
                continue

            return (
                state,
                final_tasklet,
                carry_in_edge,
                first_write_edge,
                last_write_edge,
                src_an,
                sink_an,
                update,
                data_name,
                copy.deepcopy(carry_subset),
            )
    return None


def _lift_multi_state_chain(parent: ControlFlowRegion, loop: LoopRegion, info):
    """Drop the chain's carry input, make its final write a WCR, and seed/write back a private scalar."""

    (
        state,
        final_tasklet,
        carry_in_edge,
        first_write_edge,
        last_write_edge,
        src_an,
        sink_an,
        update,
        accum_name,
        accum_subset,
    ) = info

    root = _owner_sdfg(parent)

    desc = root.arrays[accum_name]
    # Scalars are already private; wrapper copies would make an enclosing loop sequential.
    privatize = not isinstance(desc, data.Scalar)
    priv_name = accum_name
    if privatize:
        priv_name, _ = root.add_scalar(f"_priv_{accum_name}", dtype=desc.dtype, transient=True, find_new_name=True)

    AugAssignToWCR.write_increment(final_tasklet, first_write_edge.src_conn, *update)
    wcr = _REDUCE_WCR["+" if update[0] == "-" else update[0]]
    carry_conn = carry_in_edge.dst_conn

    state.remove_edge(carry_in_edge)
    if carry_conn in final_tasklet.in_connectors:
        final_tasklet.remove_in_connector(carry_conn)
    if state.degree(src_an) == 0:
        state.remove_node(src_an)

    # Retarget final write to private scalar with WCR.
    last_src = last_write_edge.src
    last_src_conn = last_write_edge.src_conn
    state.remove_edge(last_write_edge)
    priv_sink_an = state.add_write(priv_name)
    state.add_edge(
        last_src,
        last_src_conn,
        priv_sink_an,
        None,
        mm.Memlet(data=priv_name, subset=subsets.Range([(0, 0, 1)]), wcr=wcr),
    )
    if state.degree(sink_an) == 0:
        state.remove_node(sink_an)
    if not privatize:
        return

    wrap_private_accumulator(parent, loop, accum_name, accum_subset, priv_name)


@properties.make_properties
@xf.explicit_cf_compatible
class LoopToReduce(ppl.Pass):
    """Lift scalar-accumulator loops to Reduction library nodes (main's name for :func:`lift_scalar_reductions`)."""

    permissive = properties.Property(
        dtype=bool,
        default=False,
        category="Applicability",
        desc="Enable extractors that make semantic assumptions about input "
        "data (e.g. the ``any``/``all`` conditional-const-assign pattern "
        "which assumes the guard array is 0/1-valued).",
    )

    def __init__(self, permissive: bool = False):
        super().__init__()
        self.permissive = permissive

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.Nodes | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & ppl.Modifies.CFG)

    def apply_pass(self, sdfg: SDFG, _) -> int | None:
        return lift_scalar_reductions(sdfg, permissive=self.permissive)
