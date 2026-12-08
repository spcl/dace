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

from dace import SDFG, SDFGState, data, dtypes, nodes, properties, subsets, symbolic
from dace import memlet as mm
from dace.codegen.targets.framecode import written_before_read
from dace.ordered import OrderedSet
from dace.sdfg import graph as gr
from dace.sdfg.propagation import propagate_subset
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
from dace.symbolic import AND, OR, Subscript, bitwise_and, bitwise_or
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation as xf
from dace.transformation.dataflow.wcr_conversion import AugAssignToWCR, sole_access
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.loop_fission import LoopFission, _single_compute_state

#: The WCR of each update operator a ``Reduce`` folds: ``AugAssignToWCR.increment``'s, except subtraction, which is no
#: fold of the read array over the accumulator.
_REDUCE_WCR = {op: f"lambda a, b: {op}(a, b)" for op in ("min", "max")}
_REDUCE_WCR |= {op: f"lambda a, b: a {op} b" for op in ("+", "*", "^", "&", "|")}
_REDUCE_WCR |= {"or": _REDUCE_WCR["|"], "and": _REDUCE_WCR["&"]}
# Guard `lhs <cmp> rhs` with body `sym = arr[i]`: reduction = max iff guard fires when arr > sym.
_CMP_GT = (ast.Gt, ast.GtE)
_CMP_LT = (ast.Lt, ast.LtE)


def expose_as_input(sdfg: SDFG, name: str) -> None:
    """Make the read of ``name`` a privatization seeds from an input of every nested SDFG around ``sdfg`` that only
    writes it: inlined, an output-only read would sit in its map without a path through the map entry, and fusion
    would not see the map read the data (a fill distributed off the reduction stays a kernel of its own)."""
    node = sdfg.parent_nsdfg_node
    state = sdfg.parent
    if node is None or name in node.in_connectors:
        return
    written = [e for e in state.out_edges(node) if e.src_conn == name]
    # Another writer of the container in that state would race the fresh read
    others = [n for n in state.data_nodes() if n.data == name and state.in_degree(n) > 0]
    if len(written) != 1 or len(others) != 1:
        return
    # A transient the nest seeds itself (bicgstab's row sums) reads no outer value: reading it in would make the row
    # sum an N-sized buffer filled by a loop of its own. One seeded outside (``y = np.zeros_like(x)``) is read in.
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
    """The SDFG whose ``arrays``/``symbols`` the blocks inside ``region`` name.

    ``all_nodes_recursive`` descends into NestedSDFGs, so a ``LoopRegion`` it yields may
    live in an INNER SDFG while the pass was handed the top-level one. Every matcher here
    resolves descriptors by name -- a name the inner SDFG defines and the outer one does
    not makes the matcher refuse a reduction it should lift, and a name BOTH define
    silently answers from the wrong repository: the ``transient`` flag that decides
    whether a per-iteration write is a live output flips (a local temp in the outer is a
    non-transient connector in the inner), so the lift drops writes it had to preserve.
    Resolve against the owner instead.
    """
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


@properties.make_properties
@xf.explicit_cf_compatible
class LoopToReduce(ppl.Pass):
    """Lift scalar-accumulator loops to Reduction library nodes."""

    permissive = properties.Property(
        dtype=bool,
        default=False,
        category="Applicability",
        desc="Enable extractors that make semantic assumptions about input "
        "data (e.g. the ``any``/``all`` conditional-const-assign pattern "
        "which assumes the guard array is 0/1-valued).",
    )

    prefer = properties.Property(
        dtype=str,
        default="reduce-libnode",
        choices=("reduce-libnode", "wcr-scalar"),
        desc="Emission strategy. ``reduce-libnode`` (default) emits a single "
        "``Reduce`` library node; ``wcr-scalar`` keeps a LoopRegion that "
        "accumulates into a transient scalar with WCR, plus init + writeback "
        "states. The wcr-scalar form lets downstream ``LoopToMap`` parallelize "
        "the loop into a Map+WCR-on-scalar shape that the WCR codegen lowers "
        "to ``#pragma omp parallel for reduction(op:scalar)`` -- the right "
        "lowering for accumulator ops the ``Reduce`` libnode cannot express.",
    )

    def __init__(self, permissive: bool = False, prefer: str = "reduce-libnode", only: list | None = None):
        super().__init__()
        self.permissive = permissive
        self.prefer = prefer
        # When given, only these loops are candidates (the segments a split left behind).
        self._only = only

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.Nodes | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & ppl.Modifies.CFG)

    def apply_pass(self, sdfg: SDFG, _) -> int | None:
        """Lift reduction loops to ``Reduce`` library nodes.

        :returns: The number of reductions lifted, or ``None`` when none was and no loop was split -- in which
                  case the SDFG is left untouched.

        ``apply_pass`` returning ``None`` means "did not modify the SDFG", and callers act
        on it: the pipeline skips its per-stage ``validate()`` and leaves ``self._modified``
        alone, so cached analyses are reused and a ``FixedPointPipeline`` stops iterating.
        The normalization the matcher needs therefore does NOT live here -- it is
        :class:`~dace.transformation.passes.lift_preprocess.LiftPreprocess` (uniform augassign
        bodies), which the canonicalization pipeline runs before this pass and which a direct
        caller must run itself. The multi-tasklet shapes this matcher refuses belong to
        :class:`RetargetWCRAccumulator`, run after. Mirrored in ``LoopToScan``.
        """
        count = 0
        only = None if self._only is None else {id(loop) for loop in self._only}
        if only is not None and not only:
            return None
        # One loop per accumulator first: the matcher takes one update per loop.
        # shortcut: not under ``only``, whose loop ids a split would replace; distribute there too if a segment needs it.
        distributed = distribute_accumulator_loops(sdfg) if only is None else 0
        # The matcher reads the facts of each loop's SDFG; they are derived once per SDFG between lifts
        with memoize_facts(sdfg):
            # Innermost first: an outer loop whose body is the ``Reduce`` its inner loop became widens that ``Reduce``
            for node, parent in reversed(list(sdfg.all_nodes_recursive())):
                if not isinstance(node, LoopRegion) or (only is not None and id(node) not in only):
                    continue
                info = _extract(node, _owner_sdfg(parent), permissive=self.permissive)
                if info is None:
                    continue
                with memoize_facts(sdfg, active=False):
                    if self.prefer == "wcr-scalar":
                        # Lift even a pinned (nested) reduction; ``_lift_wcr_scalar`` carries the pin
                        # onto the new loop so the downstream ``LoopToMap`` keeps it sequential.
                        _lift_wcr_scalar(parent, node, info)
                    else:
                        _lift(parent, node, info)
                forget_all_facts(sdfg)
                count += 1

        if count > 0:
            # Narrow memlets on the new ``Reduce`` libnode + read/write edges: lifting
            # uses array-extent memlets, propagation collapses to the reduction-axis
            # range so codegen / DCE see the tight subset.
            from dace.sdfg.propagation import propagate_memlets_sdfg

            propagate_memlets_sdfg(sdfg)
        # A split that lifted nothing still changed the graph: 0, not ``None``
        return count if count or distributed else None


def writes_only_accumulators(loop: LoopRegion) -> bool:
    """Whether ``loop``'s body is one compute state whose every write is one element invariant in its perfect nest:
    several running sums (cp2k trs4's three traces), each a reduction of its own once the nest is split."""
    state = _single_compute_state(loop)
    if state is None:
        return False
    written = [
        edge.data.get_dst_subset(edge, state)
        for node in state.data_nodes()
        for edge in state.in_edges(node)
        if not edge.data.is_empty()
    ]
    from dace.transformation.interstate.loop_to_map import loop_varying_symbols  # avoid an import cycle

    # A slot indexed by a symbol the body assigns (``b[idx[i]]``) or by a loop of its perfect nest is no accumulator
    varying = loop_varying_symbols(loop) | {level.loop_variable for level in perfect_nest(loop)}
    # One loop-invariant element each: a scalar, a length-1 array or a fixed slot ``out[k]``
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


def enclosing_loop(region: ControlFlowRegion) -> LoopRegion | None:
    """The innermost ``LoopRegion`` around ``region`` within its SDFG."""
    parent = region.parent_graph
    while parent is not None and not isinstance(parent, SDFG):
        if isinstance(parent, LoopRegion):
            return parent
        parent = parent.parent_graph
    return None


def breaks_out(loop: LoopRegion) -> bool:
    """Whether ``loop`` returns or holds a break of its own: it runs in order, never as a map."""
    for block in loop.all_control_flow_blocks():
        if isinstance(block, ReturnBlock):
            return True
        if isinstance(block, BreakBlock) and enclosing_loop(block) is loop:
            return True
    return False


def distribute_accumulator_loops(sdfg: SDFG) -> int:
    """Split every loop of ``sdfg`` that :func:`writes_only_accumulators`, with its perfect nest, into one nest per
    independent accumulator (:class:`~dace.transformation.passes.loop_fission.LoopFission`).

    :returns: The number of nests split.
    """
    count = 0
    changed = True
    while changed:
        changed = False
        for loop in list(sdfg.all_control_flow_regions(recursive=True)):
            if not isinstance(loop, LoopRegion):
                continue
            nest = perfect_nest(loop)
            # A pinned nest keeps its summation order (a sunk scan, a sequential fallback)
            if any(level.pinned_sequential for level in nest):
                continue
            # Split inside an outer loop, the sums leave two loops in its body, which then stays sequential; a loop
            # that breaks out runs in order anyway (cp2k trs4's purification loop around its three traces)
            outer = enclosing_loop(nest[-1])
            if outer is not None and not breaks_out(outer):
                continue
            if writes_only_accumulators(loop) and LoopFission.can_fission(loop) and LoopFission.fission(loop):
                # Each split leaves the level above a body of independent loops to split in turn
                for level in nest[1:]:
                    if not LoopFission.fission(level):
                        break
                count += 1
                changed = True
                break
    return count


@xf.explicit_cf_compatible
class AccumulatorCopyChainToWCR(ppl.Pass):
    """Collapse each frontend accumulator copy chain into a single WCR write
    (:func:`collapse_accumulator_chains`), then privatize the loop accumulators those writes leave into
    transient scalars (:func:`retarget_wcr_accumulators`).

    Run it after ``LoopToReduce(prefer='wcr-scalar')``, never before: the collapse destroys the augassign tasklet
    shape that matcher claims, and a ``LoopToReduce`` after it mis-claims the interleaved two-accumulator shape.
    """

    CATEGORY: str = "Optimization Preparation"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.Nodes | ppl.Modifies.Memlets

    def should_reapply(self, _modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, _) -> int | None:
        """:returns: The number of rewrites, or ``None`` if the SDFG was left untouched."""
        count = collapse_accumulator_chains(sdfg) + (retarget_wcr_accumulators(sdfg) or 0)
        # After the chain matchers, which read the staging scalars this folds
        if forward_element_stores(sdfg):
            count += 1 + _augassign_to_wcr_per_state(sdfg) + (retarget_wcr_accumulators(sdfg) or 0)
        return count or None


def collapse_accumulator_chains(sdfg: SDFG) -> int:
    """Fold the trivial ``out = in`` tasklets around each accumulator load/store, so ``AugAssignToWCR`` (the 5-node
    ``arr -> copy_in -> tasklet -> copy_out -> arr`` shape) sees a clean pattern, and rewrite it to the
    ``WCR-on-accum[c]`` write.

    :returns: The number of rewrites.
    """
    from dace.transformation.passes.canonicalize.eliminate_trivial_tasklets import EliminateTrivialTasklets
    from dace.transformation.passes.canonicalize.fold_scalar_read_copies import FoldScalarReadCopies

    count = EliminateTrivialTasklets().apply_pass(sdfg, {}) or 0
    # An integer accumulator's load was a symbol assignment; demoted, ``o[b] -> o_index -> (o_index + 1) -> o[b]``
    # matches no ``AugAssignToWCR`` shape until the copy folds.
    count += FoldScalarReadCopies(reads_only=True).apply_pass(sdfg, {}) or 0
    count += reassociate_accumulator_chains(sdfg)
    count += _augassign_to_wcr_per_state(sdfg)
    return count


def retarget_wcr_accumulators(sdfg: SDFG) -> int | None:
    """Privatize each loop's in-body WCR accumulator write into a transient scalar.

    Multi-tasklet ``compute then accumulate`` shapes (TSVC s313/vdotr ``dot[0] += a[i]*b[i]``, s4115 gather+sum)
    do not match ``LoopToReduce``'s single-tasklet matcher, which refuses them by design (relaxing it would lift GEMM
    contractions to a ``Reduce`` libnode, bypassing ``LiftEinsum``); this claims them, emitting the ``wcr-scalar``
    shape ``LoopToMap`` lowers to an OpenMP ``reduction(op:scalar)`` clause. It needs the copy chains collapsed
    (:func:`collapse_accumulator_chains`).

    :returns: The number of loops retargeted, or ``None`` if none was.
    """
    count = 0
    # A pinned loop stays a loop: its accumulation needs no reduction
    for node, parent in list(sdfg.all_nodes_recursive()):
        if not isinstance(node, LoopRegion) or node.pinned_sequential:
            continue
        wcr_info = _extract_wcr_body(node, _owner_sdfg(parent))
        if wcr_info is None:
            continue
        _lift_wcr_scalar_retarget(parent, node, *wcr_info)
        count += 1

    # The gather+sum shape (TSVC s4115 ``s += a[i] * b[ip[i]]``): transient scalar accumulator, body split into
    # pre-load + compute states joined by a gather-index iedge, final write through an extra transient AccessNode.
    # Every chain of the loop, one at a time: an unrolled sum keeps one accumulator per lane
    # (``s0 += a[i]; s1 += a[i + 1]; ...``), and one left behind keeps the loop sequential.
    for node, parent in list(sdfg.all_nodes_recursive()):
        if not isinstance(node, LoopRegion) or node.pinned_sequential:
            continue
        owner = _owner_sdfg(parent)
        while (chain_info := _extract_multi_state_chain(node, owner)) is not None:
            _lift_multi_state_chain(parent, node, chain_info)
            count += 1

    if count > 0:
        from dace.sdfg.propagation import propagate_memlets_sdfg

        propagate_memlets_sdfg(sdfg)
    return count or None


def forward_element_stores(sdfg: SDFG) -> int:
    """Write the element a transient scalar is only copied into from the tasklet computing it: the store half of
    the ``FoldScalarReadCopies`` load fold. A symbol accumulator demoted to a scalar reaches its store through such a scalar,
    ``s -> (s + x) -> t -> s`` (bicgstab's ``__cb9``, a sum a break reads), which no ``AugAssignToWCR`` shape matches.

    :returns: how many scalars were forwarded.
    """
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
            # The update of that element, not any store
            if not any(e.data.data == store.dst.data and e.data.subset == element for e in state.in_edges(compute.src)):
                continue
            # A branch or loop condition reads the scalar by name, like an interstate edge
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
    """The tasklets of ``s = ((s <op> a) <op> b) ...`` from the accumulator's only read to its store, each staged
    through a private scalar of the accumulator's type; ``None`` if ``read`` starts no such chain of two or more."""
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
        # A partial result read elsewhere would change
        if not all(sole_access(owner, step.carried.src) for step in steps[1:]):
            return None
        return steps
    return None


def reassociate_accumulator_chains(sdfg: SDFG) -> int:
    """Move the accumulator of an update ``s = ((s <op> a) <op> b) <op> c`` to its last operator,
    ``s = s <op> ((c <op> a) <op> b)``: the single update ``AugAssignToWCR`` matches. ``<op>`` is one
    order-independent operator, or ``+`` and ``-`` mixed with the running value on the left of every ``-``.
    Only the association changes, so floating-point results may differ by rounding.

    :returns: how many updates were reassociated.
    """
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
                # ``s - (c - a + b)`` for ``s + a - b - c``: the partial sum is taken away once, every sign flipped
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
    """AccessNode successors of ``node`` shaped like a private staging copy: exactly one
    in-edge and one out-edge -- candidate ``copy_out``/``combine_out``."""
    return [
        e.dst
        for e in data_out_edges(state, node)
        if isinstance(e.dst, nodes.AccessNode) and state.in_degree(e.dst) == 1 and state.out_degree(e.dst) == 1
    ]


def staging_predecessor(state: SDFGState, node: nodes.Node) -> list[nodes.AccessNode]:
    """AccessNode predecessors of ``node`` shaped like a private staging copy -- candidate
    ``copy_in``."""
    return [
        e.src
        for e in data_in_edges(state, node)
        if isinstance(e.src, nodes.AccessNode) and state.in_degree(e.src) == 1 and state.out_degree(e.src) == 1
    ]


def free_tasklet_augassign_candidates(
    state: SDFGState, tasklet: nodes.Tasklet
) -> Iterator[tuple[int, AugAssignBinding]]:
    """Candidates anchored on a combining tasklet outside any map: expr 0 (direct RMW),
    2 (copy-wrapped RMW), 3 (combine-then-copyback). Mirrors ``AugAssignToWCR.expressions()``
    node-for-node -- a bounded local walk, not an isomorphism search."""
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
    """Candidates anchored on a combining tasklet at the top level of a map: expr 1 (direct
    RMW), 4 (combine-then-copyback). Mirror of :func:`free_tasklet_augassign_candidates`."""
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


def refused_on(loop: LoopRegion, names: set[str], refusals: dict[LoopRegion, Any]) -> bool:
    """Whether ``LoopToMap`` refuses ``loop`` as the graph stands and accepts it once the read-modify-writes of the
    containers it refuses on, each only read-modify-written in it (:func:`only_read_modify_written`), are WCR writes
    (:attr:`~dace.transformation.interstate.loop_to_map.LoopLift.assume_wcr`), one of them in ``names``. ``refusals``
    caches each loop's containers (``None`` when none such) for the caller, which drops a loop's entry once it rewrites
    inside it, unless the rewrite made one of those containers WCR."""
    from dace.transformation.passes.parallelization.parallelize_loops import ParallelizeLoops

    if not names:
        return False
    if loop not in refusals:
        admitted: dict[str, bool] = {}

        def admits(refusal) -> bool:
            if refusal.container not in admitted:
                admitted[refusal.container] = only_read_modify_written(loop, refusal.container)
            return admitted[refusal.container]

        refusals[loop] = ParallelizeLoops().rescuing_wcr(loop, admits)
    rescued = refusals[loop]
    return rescued is not None and not rescued.isdisjoint(names)


def only_read_modify_written(loop: ControlFlowRegion, name: str) -> bool:
    """Whether every access of ``name`` in ``loop`` is an update's own read-modify-write
    (:func:`~dace.transformation.interstate.loop_to_map.rmw_edges`, :func:`read_by_its_update`) or already a WCR write,
    and no condition or interstate edge reads it: a WCR then leaves it without a conflict. Any other reader (a term of
    the increment, householder's ``V @ Q[k:, :]`` beside ``Q[k:, :] -= ...``) sees the accumulated value, which a WCR
    does not order, unless no iteration reads what another writes (s118's ``a[i - j - 1]`` beside ``a[i] += ...``)."""
    from dace.transformation.interstate.loop_to_map import rmw_edges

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
    from dace.transformation.interstate.loop_to_map import _smt_proves_disjoint_boxes, loop_varying_symbols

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
    return all(_smt_proves_disjoint_boxes(read, store, itersym, start, end, step, varying) for store in stored)


def read_by_its_update(state: SDFGState, read: gr.MultiConnectorEdge[mm.Memlet], name: str) -> bool:
    """Whether everything ``read`` reaches, a map fanning it out included, is an update of ``name``: a tasklet that,
    past a staging copy of the load, writes ``name`` back, past one of the store (``staging_successor``), or a nested
    SDFG whose body only updates the connector."""
    return all(leaf_updates(state, leaf, name) for leaf in state.memlet_tree(read).leaves())


def leaf_updates(state: SDFGState, leaf: gr.MultiConnectorEdge[mm.Memlet], name: str) -> bool:
    reader = leaf.dst
    if isinstance(reader, nodes.NestedSDFG):
        return leaf.dst_conn in reader.out_connectors and (
            only_read_modify_written(reader.sdfg, leaf.dst_conn) or updates_apart_from_the_rest(reader, leaf.dst_conn)
        )
    # One element only: a staged slab is the operand of whatever reads it, householder's ``V @ Q[k:, :]``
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
    """Whether the elements ``nsdfg`` updates in place through ``conn`` (read-modify-writes) are touched by nothing else
    in its body: every other read or write of ``conn`` provably lies apart from them under the ranges of the loops
    around, and no condition or interstate edge reads ``conn``. A WCR on those elements then leaves no conflict even
    though the body also stores elsewhere in ``conn`` (CloudSC's ``zq[4]`` summed over the species beside the zeroing of
    ``zq[jn - 1]``)."""
    from dace.sdfg.state import SymbolResolver
    from dace.transformation.interstate.loop_to_map import rmw_edges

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
                # A store of a constant beside a read of the same element is no update: the tasklet must read it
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


def accumulates(state: SDFGState, tasklet: nodes.Tasklet, refusals: dict[LoopRegion, Any]) -> bool:
    """Whether the writes of ``tasklet`` repeat on one element across an enclosing map iteration, or across the
    iterations of an enclosing loop the accumulation alone keeps from mapping (:func:`refused_on`).

    Only such a read-modify-write is an accumulation worth a WCR. One that runs once (a peeled ``A[N-1] += 1``)
    or whose element every enclosing iterator separates injectively (``zqlhs[jn, jm, jl] /= ...``, but not
    ``b[i // 2] += a[i]``) accumulates nothing; as a WCR it only loses its order against the plain writes beside
    it and its indexed form in the rendering. Neither does one repeated across a loop refused on something else
    (bicgstab's ``x[i] += alpha * p[i]`` across the solver iterations): the WCR maps no loop. Iterators are
    compared in the tasklet's namespace: an outer one a nested SDFG does not receive cannot index the write, so
    it repeats it -- unless the write the nest hands out separates it: a nest given ``A[i]`` writes ``A[0]``. Nor
    does one into a container each iteration owns: a nest's own transient, or one only that map scope accesses.
    """
    from dace.transformation.passes.vectorization.utils.injectivity import write_subset_is_injective

    out_edges = [edge for edge in state.out_edges(tasklet) if edge.data.subset is not None]
    writes = [edge.data.subset for edge in out_edges]
    # The accumulator, in the namespace of the graph being walked: what the tasklet writes, or what the staging
    # copy after it writes (the ``copy_out -> arr`` of a copy-wrapped update).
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

    rename: dict[str, str] | None = None  # outer name -> the tasklet's name; None while still in its SDFG
    block = state
    while block is not None:
        parent = block.parent_graph
        if isinstance(parent, LoopRegion) and parent.loop_variable:
            var = parent.loop_variable
            if not separates(var if rename is None else rename.get(var), var) and refused_on(parent, targets, refusals):
                return True
        if isinstance(parent, SDFG):
            nsdfg = parent.parent_nsdfg_node
            outer = parent.parent
            if nsdfg is None or outer is None:
                return False
            out = [e for e in outer.out_edges(nsdfg) if e.src_conn in targets and not e.data.is_empty()]
            targets = {e.data.data for e in out}
            # What the nest really writes of each container: its one connector's box would hide a row apart from the
            # iterator's own (``zq[jn - 1:5]`` for the rows ``jn - 1`` and ``4``)
            from dace.transformation.interstate.loop_to_map import exact_accesses  # avoid an import loop

            handed = [
                subset
                for e in out
                if e.data.subset is not None
                for subset in [m.subset for m in exact_accesses(outer, e) or []] or [e.data.subset]
            ]
            # A container the nest owns is private to each of its calls: nothing outside repeats the write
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
                # The lift proved the update of each target conflict-free across this map (array facts, a contract)
                proven = targets <= set(scope.map.conflict_free_writes)
                if not proven and not all(separates(rename.get(param), param) for param in scope.map.params):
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
    state: SDFGState, refusals: dict[LoopRegion, Any] | None = None
) -> Iterator[tuple[int, AugAssignBinding]]:
    """Enumerate ``(expr_index, binding)`` for every ``AugAssignToWCR`` candidate anchored on
    a combining Tasklet in ``state``.

    All five of ``AugAssignToWCR.expressions()`` are anchored on the same combining tasklet,
    so the candidates can be enumerated by walking the tasklets of a state directly, the same
    traversal-half shape :class:`~dace.transformation.passes.canonicalize.revert_nonreduction_wcr.RevertNonReductionWCR`
    uses for ``WCRToAugAssign``. Endpoint types pick the shape; legality stays on the
    transformation.

    :param state: The state to scan.
    :param refusals: The loop refusals :func:`accumulates` reads, cached across the walk (a fresh cache if ``None``).
    :returns: Yields a pattern index and the node binding to match it with.
    """
    refusals = {} if refusals is None else refusals
    for node in state.nodes():
        if not isinstance(node, nodes.Tasklet):
            continue
        entry = state.entry_node(node)
        if entry is None:
            if accumulates(state, node, refusals):
                yield from free_tasklet_augassign_candidates(state, node)
        elif isinstance(entry, nodes.MapEntry):
            yield from map_tasklet_augassign_candidates(state, entry, node)


def augassign_to_wcr_in_state(
    xform: AugAssignToWCR, sdfg: SDFG, state: SDFGState, refusals: dict[LoopRegion, Any] | None = None
) -> int:
    """Apply ``AugAssignToWCR`` at every candidate ``state`` accepts, restarting the scan
    after each rewrite. ``xform`` is reused across candidates and states: ``setup_match``
    with ``override=True`` binds it straight to the node objects the traversal found, no
    ``node_id`` round-trip and no per-candidate instance.

    :param xform: A single, reused ``AugAssignToWCR`` instance.
    :param sdfg: ``state``'s OWN owning SDFG (``state.sdfg``) -- a nested SDFG's states have
                 descriptors the top-level SDFG does not carry; passing the wrong one makes
                 ``can_be_applied`` miss every descriptor lookup and refuse a real candidate.
    :param state: The state to rewrite in place.
    :param refusals: The loop refusals :func:`accumulates` reads; a rewrite drops those of the loops around it.
    :returns: Number of rewrites performed in ``state``.
    """
    refusals = {} if refusals is None else refusals
    cfg_id = state.parent_graph.cfg_id
    state_id = state.block_id
    applied = 0
    changed = True
    while changed:
        changed = False
        for expr_index, binding in augassign_to_wcr_candidates(state, refusals):
            xform.setup_match(sdfg, cfg_id, state_id, binding, expr_index, override=True)
            if not xform.can_be_applied(state, expr_index, sdfg, permissive=False):
                continue
            names = names_across_nesting(state, binding[AugAssignToWCR.output].data)
            xform.apply(state, sdfg)
            for loop in enclosing_loops_across_nesting(state):
                # A loop lifting with the container assumed WCR still does now that it is
                if not names.get(loop.sdfg, set()) & set(refusals.get(loop) or ()):
                    refusals.pop(loop, None)
            applied += 1
            changed = True
            break
    return applied


def _augassign_to_wcr_per_state(sdfg: SDFG) -> int:
    """Drive ``AugAssignToWCR`` to a fixpoint with a dedicated traversal, one state at a time.

    ``PatternMatchAndApplyRepeated`` re-derives every match from scratch after each single
    application -- ``SDFG.all_control_flow_regions`` plus a VF2 subgraph isomorphism per state
    per sweep -- and re-enumerates the WHOLE SDFG's control-flow regions on every one of those
    per-state calls, even though only one state is being probed: on CloudSC, 78 s of matching
    for 99 rewrites, almost all of it that repeated enumeration. ``AugAssignToWCR`` is
    anchored entirely on a combining tasklet visible within one state (no cross-state legality
    check anywhere in its ``can_be_applied``), so :func:`augassign_to_wcr_candidates` finds the
    same candidates by walking the tasklets directly, and ``augassign_to_wcr_in_state`` drives
    them to a fixpoint without any isomorphism search.

    States that ``apply`` splits off (``isolate_tasklet``) are appended to their region, so
    re-reading ``nodes()`` each step reaches them. The closing sweep replays the old driver's
    final matchless round for parity: cheap here since it is the same direct walk, not VF2.

    ``permissive=False`` is required: permissive mode matches scan-shape bodies (TSVC
    recurrence_down ``b[i] = b[i+1] + a[i]`` after ``LoopToScan``) as reductions and rewrites
    them to WCR writes later parallelised -> carried dependence lost, off-by-one. Pinned by
    the descending-recurrence value-preservation test.
    """
    xform = AugAssignToWCR()
    refusals: dict[LoopRegion, Any] = {}
    count = 0
    for cfr in sdfg.all_control_flow_regions(recursive=True):
        # Re-read ``nodes()`` per step rather than walking a snapshot: ``apply`` may append a
        # fission state to the region it is rewriting.
        visited = OrderedSet()
        while True:
            block = next((b for b in cfr.nodes() if isinstance(b, SDFGState) and b not in visited), None)
            if block is None:
                break
            visited.add(block)
            # ``block.sdfg``, not ``sdfg``: a state inside a NestedSDFG carries descriptors the
            # top-level SDFG does not, and ``can_be_applied`` resolves them off the SDFG passed in.
            count += augassign_to_wcr_in_state(xform, block.sdfg, block, refusals)

    changed = True
    while changed:
        changed = False
        for cfr in sdfg.all_control_flow_regions(recursive=True):
            for block in list(cfr.nodes()):
                if not isinstance(block, SDFGState):
                    continue
                found = augassign_to_wcr_in_state(xform, block.sdfg, block, refusals)
                count += found
                changed = changed or found > 0
    return count


def loop_iteration_assigned_symbols(loop: LoopRegion) -> set[str]:
    """Every symbol ``loop`` reassigns per iteration, at any depth inside it.

    ``loop.edges()`` alone sees only the body's top level. A histogram computes its bin index on an
    iedge inside a guard (``if lo <= r <= hi: b = ...``), so the symbol that moves the accumulator
    slot each iteration is invisible there, and a scatter then reads as a single-slot reduction.
    """
    assigned: set[str] = set()
    for region in (loop, *loop.all_control_flow_regions(recursive=True)):
        for edge in region.edges():
            assigned.update(edge.data.assignments.keys())
    return assigned


def _one_elem(subset, facts: symbolic.Facts) -> int | None:
    """Integer number of elements in ``subset``, or ``None`` if non-constant."""
    if subset is None:
        return None
    try:
        s = symbolic.simplify(subset.num_elements(), facts)
    except Exception:
        return None
    return int(s) if s.is_Integer else None


def _uses(subset: subsets.Subset, sym: sympy.Symbol) -> bool:
    # By name: ``free_symbols`` already yields names, and re-minting them would compare a default-typed
    # instance against one carrying the loop variable's own dtype.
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


def _chase_forward_to_accum(state, sdfg: SDFG, start_node, start_subset, facts: symbolic.Facts):
    """Walk a copy chain forward from ``start_node`` to its non-transient destination.

    Hop only across a transient AccessNode with exactly 1 in-edge + 1 out-edge whose
    memlet preserves the single-element write scope. Halts at non-transient, branch, or
    scope break. Returns ``(name, subset)`` of the final node.

    Lets ``_extract`` see the frontend's ``compute -> tmp -> assign-copy -> accumulator``
    staging: without it ``_scalar_equiv`` rejects an accumulator like ``sum_out: float64[N]``
    written at ``[0]`` (descriptor not scalar-like though the access is).

    :returns: The final ``(name, subset)`` and the access nodes walked, in order.
    """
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
            or _one_elem(oe.data.subset, facts) != _one_elem(cur_sub, facts)
        ):
            return cur.data, cur_sub, visited
        cur, cur_sub = oe.dst, oe.data.subset


def _expand_over_loop(
    subset: subsets.Subset, loop_var: sympy.Symbol, start, end, facts: symbolic.Facts, loop_stride=1
) -> subsets.Range | None:
    """Widen ``subset`` dims that use ``loop_var`` linearly over ``[start, end]`` (inclusive)
    stepped by ``loop_stride``. Dims not involving ``loop_var`` (e.g. outer ``jl`` in a
    per-row inner reduction ``arr[jl, jm]`` over ``jm``) stay as-is; only the reduction axis widens.

    Read index ``coeff*loop_var + off`` over ``[start, end : loop_stride]`` -> arithmetic
    sequence first ``coeff*start + off``, last ``coeff*end + off``, step ``coeff*loop_stride``.
    So a strided read (``a[2*k]``) and a strided loop (``range(0, N, 2)``) both fold into one
    strided reduce subset. Only ascending integer read coeff; symbolic/zero/negative refused
    (left to LoopToMap).

    ``loop_var`` is matched by NAME and the analysis then uses the instance the index
    actually carries. ``symbol._hashable_content`` includes the dtype, so a loop variable
    minted from ``sdfg.symbols`` is a different sympy object than the default-typed one
    ``pystr_to_symbolic`` puts in the parsed index; containment/``diff``/``has`` all answer by
    identity, so the mismatch silently calls the reduction axis independent and copies it
    through unwidened -- the ``Reduce`` then reads one element at the freed iteration
    variable (``B[jl, jm]``) and a strided read keeps step 1."""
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
            ranges.append((rb, re_, 1))  # axis independent of reduction
            continue
        if widened:
            return None  # a[i, i] is a diagonal, not the box of its two axes
        widened = True
        # read index = coeff*loop_var + off (affine)
        coeff = symbolic.simplify(sympy.diff(rb_sym, ivar), facts)
        off = symbolic.simplify(rb_sym - coeff * ivar, facts)
        if coeff.has(ivar) or off.has(ivar):
            return None  # non-linear
        if not (
            symbolic._integral(coeff)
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
    if not isinstance(tree, ast.Compare) or len(tree.ops) != 1:
        return None
    op_type = type(tree.ops[0])
    if op_type not in _CMP_GT and op_type not in _CMP_LT:
        return None

    def _is_target(n):
        return isinstance(n, ast.Name) and n.id == target

    def _is_array(n):
        return isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id == array

    left, right = tree.left, tree.comparators[0]
    if _is_target(left) and _is_array(right):
        array_on_left = False
    elif _is_array(left) and _is_target(right):
        array_on_left = True
    else:
        return None
    is_gt = op_type in _CMP_GT
    arr_is_larger = array_on_left == is_gt
    return "lambda a, b: max(a, b)" if arr_is_larger else "lambda a, b: min(a, b)"


def _extract_any_pattern(
    cond, const_rhs: int, target: str, sdfg: SDFG, loop_var_sym, start, end, stride, facts: symbolic.Facts
) -> Optional["_Reduction"]:
    """Match ``{sym: const}`` conditional-iedge "any"/"all".

    Body = ``ConditionalBlock``, one branch, guard ``arr[<subs>] <cmp> C`` (C int),
    branch = 2 empty states + iedge ``{sym: <const_rhs>}``, ``const_rhs`` in {0, 1}.

    Guard array assumed 0/1-valued -> ``any(arr[...] == 1)`` = bitwise-OR of ``arr[...]``,
    so plain ``Reduce(|)`` suffices. ``const_rhs == 1`` -> OR; ``const_rhs == 0`` -> AND.
    """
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

    # Exactly one axis must depend on the loop variable (linearly, offset free of sym).
    # Located by NAME, then measured against the instance the index carries -- see
    # ``_expand_over_loop`` for why identity-based ``has``/subtraction answers wrongly.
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
    """The body ``arr[.., f(i), ..] -> Reduce -> accum[c]`` of a loop whose inner reduction was lifted: a ``Reduce``
    over every axis, seeded from a loop-invariant accumulator slot, folds the same slot on every iteration, so the loop
    is one ``Reduce`` over ``arr`` widened along the axis the loop variable moves."""
    from dace.libraries.standard.nodes.reduce import Reduce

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
    if _one_elem(accum_subset, facts) != 1 or _uses(accum_subset, loop_var_sym):
        return None
    assigned = loop_iteration_assigned_symbols(loop)
    if any(str(sym) in assigned for subset in (read, accum_subset) for sym in subset.free_symbols):
        return None
    ranges = list(read.ndrange())
    moving = [k for k, rng in enumerate(ranges) if _uses(subsets.Range([rng]), loop_var_sym)]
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
    # A strided loop (``range(0, N, 2)``) folds its stride into the reduce subset
    # (see ``_expand_over_loop``); only an ascending integer loop stride is handled.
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

    # Tasklet pattern: single state with exactly one tasklet.
    #
    # The single-tasklet + EXACTLY-2-data-inputs constraints also guarantee this pass
    # does NOT lift GEMM/tensor contractions: ``for k: c[i,j] += a[i,k] * b[k,j]`` gives
    # either 2 tasklets (Mul then Add) or 1 tasklet with 3 data inputs (acc + 2 gathers),
    # both refused -> contraction goes to ``LoopToMap`` + WCR, the canonical input for
    # :class:`~dace.transformation.dataflow.lift_einsum.LiftEinsum` (``ik,kj->ij``).
    # Relaxing the 2-input constraint without contraction-detection would silently turn
    # matmuls into ``Reduce`` libnodes, bypassing that BLAS path.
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
        if _one_elem(write_subset, facts) != 1 or _uses(write_subset, loop_var_sym):
            return None
        # Refuse when the write subset uses a symbol REASSIGNED on a loop iedge
        # (e.g. ``k = k + j + 1``): value changes each iteration -> N independent
        # writes, not a single-slot reduction. Pinned by TSVC s141
        # (``flat_2d_array[k] = flat_2d_array[k] + bb[j, i]``, ``k`` incremented per iter).
        loop_iedge_assignees = set()
        for e in loop.edges():
            loop_iedge_assignees.update(e.data.assignments.keys())
        for free_sym in write_subset.free_symbols:
            if str(free_sym) in loop_iedge_assignees:
                return None
        # Chase forward through the copy chain (``compute -> tmp -> assign-copy -> accumulator``)
        # so the carry-input check can match an accumulator whose descriptor is not
        # scalar-like (``sum_out: float64[N]`` written at ``[0]``) but whose access is.
        final_accum, final_subset, chain = _chase_forward_to_accum(state, sdfg, write_edge.dst, write_subset, facts)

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
                    or _one_elem(e.data.subset, facts) != _one_elem(pred.data.subset, facts)
                ):
                    return None
                resolved.append((pred.src.data, copy.deepcopy(pred.data.subset), e.dst_conn))
            else:
                resolved.append((src.data, e.data.subset, e.dst_conn))

        # Accumulator input must be loop-carried: resolved data is written inside the loop,
        # so its value flows from a prior iteration. This makes ``acc = acc op x`` a reduction
        # and distinguishes a genuine carried accumulator (maybe via a scalar-equivalent staging
        # copy) from a loop-invariant scalar that merely happens to be scalar-equivalent to the
        # write target -- e.g. scaled scatter ``out_slice = arr[jl, jk] * zq`` (``zq = 1/ptsphy``
        # hoisted out), NOT a reduction.
        carried = {an.data for st in loop.states() for an in st.data_nodes() if is_written(st, an)}
        accum_ok = False
        array, arr_subset = None, None
        carried_accum, carried_sub, carried_conn, array_conn = None, None, None, None
        for name, sub, conn in resolved:
            if _uses(sub, loop_var_sym):
                if array is not None:
                    return None
                array, arr_subset, array_conn = name, sub, conn
            elif (
                _one_elem(sub, facts) == 1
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
        # The tasklet folds exactly the two inputs: ``Reduce`` reads the array raw, so anything else the tasklet
        # computes (``acc + 2.0 * a[i]``, ``acc * 0.5 + a[i]``) is no fold of it.
        found = AugAssignToWCR.increment(update.value, carried_conn)
        if found is None or found[0] not in _REDUCE_WCR:
            return None
        if not (isinstance(found[1], ast.Name) and found[1].id == array_conn):
            return None
        wcr = _REDUCE_WCR[found[0]]

        # The carried accumulator (survives across iterations, read downstream) may differ
        # from the tasklet's write target when the frontend stages via a temp
        # (``tmp = acc + a[i]; acc = tmp``). Reduce into the carried accumulator, not the temp:
        # it holds the pre-loop seed so the seeded ``Reduce`` (identity=None) folds correctly,
        # and the temp must not outlive the body.
        if carried_accum != accum:
            if staged_elsewhere(sdfg, loop, [n for n in chain if n.data != carried_accum]):
                return None
            accum, write_subset = carried_accum, carried_sub

        # A pure reduction READS the folded array and writes ONLY the accumulator, at a slot
        # that does not move with the loop. A write to any OTHER non-transient array -- or a
        # write BACK into the folded ``array`` itself -- is a per-iteration output, not part of
        # the fold: the scalarised prefix-sum ``acc = acc + a[i]; a[i+1] = acc`` writes the
        # running value into ``a`` every step, and ``sum = sum + a[i]; b[i] = sum`` writes it
        # into ``b``. A single ``Reduce`` emits one final value, never the running sequence, so
        # collapsing either shape drops the scan outputs -- leave it for LoopToScan. ``array`` is
        # deliberately NOT exempt: the writeback into the folded array is exactly the scan tell
        # (surfaced once the pipeline stamps out intra-iteration scalar intermediates and inlines
        # NestedSDFGs, so a non-transient writeback is always a visible AccessNode here). Only the
        # accumulator (and its loop-local transient staging copy) may be written.
        # A pure reduction writes ONLY the accumulator; any OTHER write is a per-iteration output, and a
        # single ``Reduce`` (one final value) would drop the running sequence -- leave it for LoopToScan.
        # Refuse when the body also:
        #   (a) writes any live (non-transient) array -- the scalarised prefix ``sum = sum + a[i];
        #       b[i] = sum`` and the writeback ``a[i+1] = c`` (881e55d79); or
        #   (b) stamps the ACCUMULATOR itself into another container at a MOVING slot -- the hole
        #       881e55d79 missed: gpu_scc's vertical-flux carry written into the *transient* double-buffer
        #       ``ZPFPLSX[jk_ip1]`` (slot toggled per level by a loop-iedge symbol), which the plain
        #       non-transient guard let through. The tell is the running carry (``accum`` /
        #       ``carried_accum`` AccessNode) flowing to a moving slot; a staging transient written from a
        #       TASKLET (not the accumulator) is loop-local and stays allowed, so strided reductions that
        #       stage into a moving-slot temp are not affected.
        allowed = {accum} | ({carried_accum} if carried_accum is not None else set())
        for st in loop.states():
            for an in st.data_nodes():
                if not is_written(st, an):
                    continue
                if an.data in allowed:
                    # Another write of the accumulator ends the fold (``acc = acc + a[i]; acc = b``)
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
                            _uses(sub, loop_var_sym) or any(str(fs) in loop_iedge_assignees for fs in sub.free_symbols)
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

    # Interstate-edge pattern: 2 empty states + 1 edge with 1 assignment, at loop level
    # or inside a single-branch ConditionalBlock guarded by a >/>=/</<= accumulator-vs-array cmp.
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

        # ``pystr_to_symbolic`` renders ``B[i]`` as ``Subscript(B, i)`` (head, indices).
        if cond is None:
            # Top-level op must be a 2-arg commutative reduction.
            if isinstance(expr, sympy.Add) and len(expr.args) == 2:
                wcr = "lambda a, b: a + b"
            elif isinstance(expr, sympy.Mul) and len(expr.args) == 2:
                wcr = "lambda a, b: a * b"
            elif isinstance(expr, (OR, bitwise_or)) and len(expr.args) == 2:
                wcr = "lambda a, b: a | b"
            elif isinstance(expr, (AND, bitwise_and)) and len(expr.args) == 2:
                wcr = "lambda a, b: a & b"
            else:
                return None

            target_sym = symbolic.pystr_to_symbolic(target)
            arr_call = None
            other = None
            for arg in expr.args:
                if isinstance(arg, Subscript) and symbolic.arrays(arg) & sdfg.arrays.keys():
                    if arr_call is not None:
                        return None
                    arr_call = arg
                else:
                    other = arg
            if arr_call is None or other != target_sym:
                return None
        else:
            # Conditional-iedge path.
            # "any"/"all": ``{sym: <const>}`` with array-predicate guard -> OR/AND over the
            # (0/1-valued) guard array. Gated on ``permissive``: only sound if the guard
            # array holds only 0/1, which the pass can't verify statically.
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
        # By NAME, then measured against the instance the index carries (see ``_expand_over_loop``).
        # A loop-invariant index (``B[3]``) has no such symbol and is refused: repeating one element
        # N times is not a fold over an array axis.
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
    """Replace ``loop`` with a ``Reduce``. Data-descriptor accumulator -> write directly;
    symbol accumulator -> synthesize a transient scalar, seed from the symbol, assign back on exit."""
    import dace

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
    # The consumed LoopRegion was the only DEFINITION of its iteration variable; left declared
    # in ``root.symbols`` the variable becomes a FREE symbol of ``root``. Harmless at the top
    # level, fatal one level down: a NestedSDFG's ``symbol_mapping`` has no entry for it and
    # validation reports ``Missing symbols on nested SDFG``. Same cleanup ``LoopToMap`` does
    # when it consumes a loop; only the iterator is dropped, since the bridge seed newly READS the accumulator symbol.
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
    """Replace ``loop`` with ``init -> LoopRegion(WCR-on-scalar body) -> writeback``.

    Mirrors the reduce-libnode lift but keeps iteration explicit so downstream
    :class:`~dace.transformation.interstate.loop_to_map.LoopToMap` turns the LoopRegion
    into a Map with a WCR-on-scalar exit memlet -> WCR codegen lowers it to
    ``#pragma omp parallel for reduction(op:scalar)``.

    Body: ``arr_an --(arr[f(i)], wcr)--> priv_an``. The AN-to-AN WCR memlet tells codegen
    to combine via ``info.wcr`` (no intermediate tasklet). Init seeds the scalar from
    ``info.accum[info.accum_subset]`` (or a symbol assignment); writeback copies the
    post-loop scalar back (or assigns the symbol via an out-edge iedge).
    """
    import dace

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
    # Carry the sequential pin forward: a nested reduction stays sequential downstream
    # (``LoopToMap`` honors the flag) so it opens no OpenMP region per outer iteration.
    new_loop.pinned_sequential = loop.pinned_sequential
    new_loop.pinned_by = loop.pinned_by
    parent.add_node(new_loop, ensure_unique_name=True)  # derived label; wired below by object ref

    body = new_loop.add_state(loop.label + "_body", is_start_block=True)
    arr_an = body.add_read(info.array)
    priv_an = body.add_write(priv_name)
    # ``info.array_subset`` is the union-over-iterations extent. Project each axis whose
    # range spans the loop (``loop_start`` -> ``loop_end``) back onto ``loop_var + per-iter
    # offset``; loop-invariant constant slices stay as-is. Covers full-array (``a[0:N]`` for
    # ``range(N)``) and offset (``a[1:N]`` for ``range(1, N)``).
    iter_sym = symbolic.pystr_to_symbolic(loop.loop_variable)
    loop_start = loop_analysis.get_init_assignment(loop)
    loop_end = loop_analysis.get_loop_end(loop)
    loop_stride = loop_analysis.get_loop_stride(loop)
    facts = SymbolResolver().facts_at(loop)
    per_iter_ranges = []
    for axis, (lo, hi, st) in enumerate(info.array_subset.ndrange()):
        # Reduction axis = axis whose element count equals the iteration count.
        # ``_expand_over_loop`` widened ``coeff*i + off`` into
        # ``(coeff*start+off, coeff*end+off, coeff*loop_stride)``; invert via
        # ``coeff = st / loop_stride`` to recover the per-iter index. Unit read over
        # unit loop -> ``coeff == 1``; strided read/loop -> ``coeff >= 1``.
        is_reduction_axis = False
        coeff = None
        if loop_start is not None and loop_end is not None and loop_stride is not None and loop_stride != 0 and st != 0:
            coeff = symbolic.simplify(st / loop_stride, facts)
            axis_elems = symbolic.simplify((hi - lo) / st + 1, facts)
            iters = symbolic.simplify((loop_end - loop_start) / loop_stride + 1, facts)
            if (
                symbolic._integral(coeff)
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
        # Symbol accumulator: lift the value via an iedge assignment on the writeback
        # state's OUT-edge, same as the reduce-libnode path.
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
    # Once wired: whether the nest writes the accumulator ahead of the seed depends on the edges into it
    if accum_in_arrays:
        expose_as_input(root, info.accum)


def _state_in_nested_loop(state: SDFGState, loop: LoopRegion) -> bool:
    """True iff ``state`` is inside a ``LoopRegion`` nested within ``loop``.

    The WCR accumulator of a nested reduction belongs to that nested loop, not to
    the outer one; retargeting the outer loop would leave the accumulator result
    unreachable for consumers in the outer loop body.
    """
    g = state.parent_graph
    while g is not None and g is not loop:
        if isinstance(g, LoopRegion):
            return True
        g = g.parent_graph
    return False


def _extract_wcr_body(loop: LoopRegion, sdfg: SDFG):
    """Locate a single WCR-bearing write to a constant slot of a non-transient array.

    After ``TTE + AugAssignToWCR``, a multi-tasklet ``compute then accumulate`` shape
    (``dot[0] = dot[0] + a[i]*b[i]``) collapses to a clean WCR write to ``accum[c]``.
    Refuse any body without exactly one such write (multiple independent reductions =
    ambiguous, not privatised as one accumulator).

    :returns: ``(wcr_state, wcr_edge, accum_name, accum_subset)`` or ``None``.
    """
    facts = sdfg.facts()
    if not loop.loop_variable:
        return None
    loop_var_sym = symbolic.pystr_to_symbolic(loop.loop_variable)
    # Same per-iter-mutated-symbol guard as ``_extract``: write subset must not reference
    # a symbol reassigned on a loop iedge (TSVC s141 ``k = k + j + 1``), else each iteration
    # writes a different slot -> not a single-accumulator reduction.
    loop_iedge_assignees = loop_iteration_assigned_symbols(loop)
    candidates = []
    for state in loop.states():
        # A WCR write inside a nested loop is the nested loop's reduction, not ours.
        if _state_in_nested_loop(state, loop):
            continue
        for e in state.edges():
            if e.data is None or e.data.wcr is None:
                continue
            if not isinstance(e.dst, nodes.AccessNode):
                continue
            desc = sdfg.arrays.get(e.dst.data)
            if desc is None or desc.transient:
                continue
            if e.data.subset is None or _uses(e.data.subset, loop_var_sym):
                continue
            if _one_elem(e.data.subset, facts) != 1:
                continue
            if any(str(s) in loop_iedge_assignees for s in e.data.subset.free_symbols):
                continue
            candidates.append((state, e, e.dst.data, copy.deepcopy(e.data.subset)))
    if len(candidates) != 1:
        return None
    wcr_edge, accum_name, accum_subset = candidates[0][1], candidates[0][2], candidates[0][3]
    if slot_accessed_besides(loop, {wcr_edge}, accum_name, accum_subset, sdfg.arrays[accum_name]):
        return None
    return candidates[0]


def slot_accessed_besides(
    loop: LoopRegion,
    own_edges: set[gr.MultiConnectorEdge[mm.Memlet]],
    accum_name: str,
    accum_subset: subsets.Subset,
    accum_desc: data.Data,
) -> bool:
    """True iff the loop reads or writes ``accum_name[accum_subset]`` through any edge but ``own_edges``.

    The retarget redirects its own accumulate to the private scalar and writes that scalar back over
    the slot after the loop. Every other access keeps using the original array: a plain
    read-modify-write chain on the slot accumulates there and the writeback then overwrites it, and a
    read sees a value that is missing this loop's terms. seissol_tensor_contraction has the first
    case: after ``ShortLoopUnroll`` its ``l`` loop body holds nine accumulations into one output slot,
    only the last of which ``AccumulatorCopyChainToWCR`` turned into a WCR write. CloudSC's ``zexplicit = 0.0`` beside
    its chain is the same: retargeted, every ``zqxn[jm, jl]`` read a running total. cp2k_grid_integrate
    has the second: its ``l`` loop reads the running ``binomial_k_lxa`` product that the enclosing
    ``k`` loop's chain accumulates, so a retarget froze it at its seed. A read can also sit in an
    interstate edge or a loop or branch condition, which are checked as well.

    :param loop: the loop being considered for retargeting, nested regions included.
    :param own_edges: the edges the retarget itself rewrites (the WCR write, or the chain's carry
                      read and final write).
    :param accum_name: the accumulator's data name.
    :param accum_subset: the slot the retarget privatizes.
    :param accum_desc: the accumulator's descriptor.
    """
    facts = SymbolResolver().facts_at(loop)
    # An access is compared over every iteration of the loop: s118's ``a[i - j - 1]`` read names a
    # different element than the ``a[i]`` slot for each ``j`` in ``0..i-1``, which the per-iteration
    # subset alone cannot show.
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
                # ``intersects`` answers False for a missing subset and None when it cannot decide;
                # both count as an access here, since a wrong retarget drops terms silently.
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
    """Whether the containers of the staging copies ``staged`` of an accumulation in ``loop`` are used anywhere else:
    a fold drops them or changes what they hold."""
    names = {node.data for node in staged}
    if not names:
        return False
    if names & loop_analysis.control_reads(loop):
        return True
    if any(n.data in names and n not in staged for st in loop.states() for n in st.data_nodes()):
        return True
    return loop_analysis.read_outside(sdfg, loop, names, names)


def _lift_wcr_scalar_retarget(
    parent: ControlFlowRegion,
    loop: LoopRegion,
    wcr_state: SDFGState,
    wcr_edge,
    accum_name: str,
    accum_subset: subsets.Subset,
):
    """Wrap ``loop`` with ``init -> loop -> writeback`` and retarget the in-body WCR write
    from ``accum[accum_subset]`` to a fresh transient scalar ``_priv_<accum>``.

    Preserves the body (incl. any compute chain feeding the accumulator); only the WCR
    edge's destination changes. Same Map-able shape as
    :func:`~dace.transformation.passes.canonicalize.privatize_reduction_accumulator.privatize_reduction_accumulator`
    after ``AugAssignToWCR + LoopToMap``, but parallelisation happens later (downstream ``LoopToMap``) not here.
    """
    import dace

    root = _owner_sdfg(parent)

    desc = root.arrays[accum_name]
    priv_name, _ = root.add_scalar(f"_priv_{accum_name}", dtype=desc.dtype, transient=True, find_new_name=True)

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
    expose_as_input(root, accum_name)


def _extract_multi_state_chain(loop: LoopRegion, sdfg: SDFG):
    """Find a body state with a ``read-accum -> op-tasklet -> (transient passthrough)* ->
    write-accum`` chain on the SAME constant slot, beyond ``AugAssignToWCR``'s reach (an
    extra transient AccessNode between combining tasklet and sink takes it past the 5-node
    ``arr -> copy_in -> tasklet -> copy_out -> arr`` pattern). Walks transient AccessNodes
    with in_degree == out_degree == 1 either direction.

    Accepts transient (TSVC s4115 ``s``) and non-transient accumulators; either way the
    privatised scalar is seeded/written-back at the boundary.

    :returns: ``(state, final_tasklet, carry_in_edge, first_write_edge, last_write_edge, accum_source_an,
              accum_sink_an, (op, inc), accum_name, accum_subset)`` or ``None``.
    """
    facts = sdfg.facts()
    if not loop.loop_variable:
        return None
    loop_var_sym = symbolic.pystr_to_symbolic(loop.loop_variable)
    # Same per-iteration-mutated-symbol guard as ``_extract_wcr_body``. The loop variable is not the
    # only thing that moves the slot: a SCATTER (``sums[x[i]] += v[i]``) reaches the accumulator
    # through a symbol assigned on a body iedge (``__sc0_x0_index = x[i]``), so its subset never
    # mentions the loop variable and the ``_uses`` test below passes. Privatising that collapses
    # every scattered bin onto one scalar -- azimint_naive lost 999 of 1000 bins to it, silently.
    loop_iedge_assignees = loop_iteration_assigned_symbols(loop)
    for state in loop.states():
        # A reduction chain inside a nested loop belongs to that nested loop; retargeting
        # the outer loop would wrap the init/writeback outside the inner reduction and lose
        # the per-outer-iteration accumulator reset (TSVC s212/s319 family with a guarded
        # recurrence surrounding an inner reduction).
        if _state_in_nested_loop(state, loop):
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

            # Source's single out-edge must go to a Tasklet (the carry input).
            src_out = list(state.out_edges(src_an))
            if len(src_out) != 1:
                continue
            carry_in_edge = src_out[0]
            if not isinstance(carry_in_edge.dst, nodes.Tasklet):
                continue
            final_tasklet = carry_in_edge.dst

            # Walk back from sink through 1-in/1-out transient passthroughs to a Tasklet;
            # must be the same ``final_tasklet`` reached from the source.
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

            # Carry-read and final write must use the same constant single-element,
            # loop-invariant slot.
            carry_subset = carry_in_edge.data.subset if carry_in_edge.data is not None else None
            write_subset = last_write_edge.data.subset if last_write_edge.data is not None else None
            if carry_subset is None or write_subset is None:
                continue
            if _one_elem(carry_subset, facts) != 1 or _one_elem(write_subset, facts) != 1:
                continue
            if _uses(carry_subset, loop_var_sym) or _uses(write_subset, loop_var_sym):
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
            # The update ``out = carry <op> inc``, any other computation of the carry (``carry * 0.5 + x``) being no
            # accumulation. ``first_write_edge`` below is this output.
            assign = AugAssignToWCR.assignment(final_tasklet, data_out[0].src_conn)
            update = None if assign is None else AugAssignToWCR.increment(assign.value, carry_in_edge.dst_conn)
            if update is None:
                continue

            # The chain must carry the tasklet's RESULT into the accumulator. Walking back from the
            # sink can arrive at the tasklet over an EMPTY memlet -- a sequencing edge that carries
            # no data -- in which case the value stored is whatever the intermediate node already
            # held, and the tasklet only happens to be ordered before it. TSVC s255's rotation
            # ``y = x`` reaches ``_Add_`` exactly that way (``_Add_ -[]-> x -[x[0] -> y[0]]-> y``):
            # it looks like ``y = y + <sum>``, but ``y`` is OVERWRITTEN with ``x``. Folding that
            # into a WCR turns a copy into an accumulation and drops ``y`` from the sum, silently
            # computing ``(b[i] + b[i-1]) * 0.333``.
            if first_write_edge is not data_out[0]:
                continue

            # Last, because it is the only check here that walks the whole body. The retarget leaves the original slot
            # at its seed until the writeback: a read of the running value (a scan) sees that seed, a re-initialization
            # (per-iteration scratch) is hoisted out, and a second chain keeps accumulating into the original.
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
    """Rewrite the chain found by ``_extract_multi_state_chain``:

    - Drop the tasklet's carry input (RHS keeps only the value subexpr; remove carry
      in-edge + connector).
    - Add WCR to the final write edge, retarget the sink AccessNode to ``_priv_<accum>``.
    - Add ``init`` (accum -> ``_priv_X``) and ``wb`` (``_priv_X`` -> accum) states around the loop.
    """
    import dace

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
    # A scalar accumulator already is the private scalar: the WCR writes it directly, and the init and writeback
    # copies a private one needs would sit in an enclosing loop's body as a plain write that keeps it sequential.
    privatize = not isinstance(desc, data.Scalar)
    priv_name = accum_name
    if privatize:
        priv_name, _ = root.add_scalar(f"_priv_{accum_name}", dtype=desc.dtype, transient=True, find_new_name=True)

    # rewrite the tasklet's RHS to drop the carry operand
    AugAssignToWCR.write_increment(final_tasklet, first_write_edge.src_conn, *update)
    wcr = _REDUCE_WCR["+" if update[0] == "-" else update[0]]
    carry_conn = carry_in_edge.dst_conn

    state.remove_edge(carry_in_edge)
    if carry_conn in final_tasklet.in_connectors:
        final_tasklet.remove_in_connector(carry_conn)
    if state.degree(src_an) == 0:
        state.remove_node(src_an)

    # retarget the final write to ``_priv_X`` with WCR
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

    # wrap the loop with init + writeback states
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
    expose_as_input(root, accum_name)
