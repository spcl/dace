# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Turn a guard on an accumulation's coefficient into a masked coefficient.

``if P(c[k]): y[i] = y[i] - a * c[k] * X[i, k]`` becomes ``y[i] = y[i] - a * merge(c[k], 0, P(c[k])) * X[i, k]``:
the read of ``c[k]`` goes through ``__out = __in if P(__in) else 0`` and the guard is gone, so the nest is perfect and
lifts to a matrix-vector product (QE ``add_nlxx_pot``: ``IF (ABS(deexx(ikb)) < eps_occ) CYCLE``). A branch on a
loop-invariant condition then left alone in the loop body is unswitched out of that one loop.

The rewrite assumes a well-structured program: no signed zeros, NaNs or Infs. There, a term whose
coefficient is zero adds zero, so running the body with ``c[k] = 0`` is skipping it. The pass checks that the guard
reads one element ``c[k]`` and nothing else, and that every store of the guarded body rewrites the element it reads
(``y = y + t``, or a WCR sum) with a ``t`` that vanishes when ``c[k]`` is zero.
"""

import ast
import copy
from typing import Any

import sympy
from ordered_set import OrderedSet
from sympy.core.function import AppliedUndef

from dace import SDFG, InterstateEdge, Memlet, data, dtypes, subsets, symbolic
from dace.frontend.operations import detect_reduction_type
from dace.frontend.python import astutils
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import (
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    SDFGState,
    is_written,
)
from dace.transformation import pass_pipeline as ppl
from dace.transformation.interstate.move_loop_invariant_if_up import MoveLoopInvariantIfUp
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.canonicalize.empty_state_elimination import EmptyStateElimination
from dace.transformation.passes.canonicalize.guard_values import guard_source
from dace.transformation.passes.dead_dataflow_elimination import DeadDataflowElimination

#: The symbols standing for the coefficient element and for the element a store rewrites.
COEFF, PRIOR = sympy.Symbol("__masked_coeff"), sympy.Symbol("__masked_prior")


class SympyCalls(ast.NodeTransformer):
    """``x.real`` / ``x.real()`` / ``conj(x)`` / ``dace.complex128(x)`` in the spelling sympy reads."""

    def visit_Call(self, node: ast.Call) -> ast.AST:
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in ("real", "imag") and not node.args:
            return ast.Call(ast.Name("re" if func.attr == "real" else "im"), [self.visit(func.value)], [])
        self.generic_visit(node)
        name = astutils.unparse(func)
        if name in ("conj", "np.conj", "numpy.conj", "conjugate"):
            return ast.Call(ast.Name("conjugate"), node.args, [])
        if name.startswith("dace.") and len(node.args) == 1:
            return node.args[0]  # a type cast keeps the value
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        self.generic_visit(node)
        if node.attr in ("real", "imag"):
            return ast.Call(ast.Name("re" if node.attr == "real" else "im"), [node.value], [])
        return node


def tasklet_value(tasklet: nodes.Tasklet) -> sympy.Basic | None:
    """The single value ``tasklet`` assigns, as sympy over its connector names, or ``None``."""
    code = tasklet.code.code
    if tasklet.code.language != dtypes.Language.Python or not isinstance(code, list) or len(code) != 1:
        return None
    if not isinstance(code[0], ast.Assign) or len(tasklet.out_connectors) != 1:
        return None
    try:
        return symbolic.pystr_to_symbolic(astutils.unparse(SympyCalls().visit(copy.deepcopy(code[0].value))))
    except (TypeError, ValueError, AttributeError, SyntaxError, sympy.SympifyError):
        return None


def same_element(memlet: Memlet, array: str, index: tuple[sympy.Basic, ...]) -> bool:
    """Whether ``memlet`` reads exactly the single element ``array[index]``."""
    if memlet.data != array or memlet.subset is None or memlet.subset.num_elements() != 1:
        return False
    points = [begin for begin, end, step in memlet.subset.ndrange()]
    return len(points) == len(index) and all(symbolic.simplify(p - i) == 0 for p, i in zip(points, index))


def element_read(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> Memlet:
    """What ``edge`` reads of the access node it leaves. A copy's memlet may name its destination (``x[1]``, the source
    in ``other_subset``); the subset is ``None`` where the memlet does not say."""
    return Memlet(data=edge.src.data, subset=copy.deepcopy(edge.data.get_src_subset(edge, state)))


def value_of(
    state: SDFGState,
    edge: MultiConnectorEdge[Memlet],
    coeff: tuple[str, tuple[sympy.Basic, ...]],
    prior: Memlet | None,
    leaves: list[sympy.Symbol],
    staged: dict[str, sympy.Basic],
) -> sympy.Basic | None:
    """What ``edge`` carries, in terms of ``COEFF`` (the coefficient element), ``PRIOR`` (the stored element), the
    ``staged`` values of scalars set in earlier states, and an opaque symbol per other read."""
    source = edge.src
    if isinstance(source, nodes.AccessNode):
        read = element_read(state, edge)
        if same_element(read, *coeff):
            return COEFF
        if prior is not None and same_element(read, prior.data, tuple(b for b, end, step in prior.subset.ndrange())):
            return PRIOR
        desc = state.sdfg.arrays[source.data]
        if desc.transient and desc.total_size == 1 and state.in_degree(source) == 1:
            return value_of(state, state.in_edges(source)[0], coeff, prior, leaves, staged)
        if not is_written(state, source) and source.data in staged:
            return staged[source.data]  # set by a hoisted invariant (a loop preheader)
        leaves.append(sympy.Symbol(f"__masked_leaf{len(leaves)}"))
        return leaves[-1]
    if not isinstance(source, nodes.Tasklet):
        return None
    expr = tasklet_value(source)
    if expr is None:
        return None
    inputs = {}
    for in_edge in state.in_edges(source):
        if in_edge.data.is_empty():
            continue  # an ordering edge carries no operand
        value = value_of(state, in_edge, coeff, prior, leaves, staged)
        if value is None:
            return None
        inputs[in_edge.dst_conn] = value
    try:
        return expr.xreplace({free: inputs[str(free)] for free in expr.free_symbols if str(free) in inputs})
    except (TypeError, ValueError):
        return None  # sympy cannot compose them (a ``Max`` of a non-comparable value)


def readers_follow_writer(
    states: list[SDFGState],
    name: str,
    write_state: SDFGState,
    dominators: dict[ControlFlowBlock, set[ControlFlowBlock]],
) -> bool:
    """Whether one writer reaches every bare read of ``name`` on every control-flow path."""
    readers = [state for state in states if name in loop_analysis.upward_exposed_reads(state)]
    return write_state not in readers and all(write_state in dominators.get(state, ()) for state in readers)


def carried_scalars(
    states: list[SDFGState], dominators: dict[ControlFlowBlock, set[ControlFlowBlock]]
) -> OrderedSet[str]:
    """The transient scalars ``states`` write and may read (or add to by WCR) before they wrote them: their value
    comes from an earlier run of the guarded body."""
    written: dict[str, list[SDFGState]] = {}
    read: list[tuple[str, SDFGState]] = []
    for state in states:
        read += [(name, state) for name in sorted(loop_analysis.upward_exposed_reads(state))]
        for node in state.data_nodes():
            for edge in state.in_edges(node):
                if edge.data.wcr is not None:
                    read.append((node.data, state))
                elif not edge.data.is_empty():
                    written.setdefault(node.data, []).append(state)
    arrays = states[0].sdfg.arrays
    return OrderedSet(
        name
        for name, state in read
        if arrays[name].transient
        and arrays[name].total_size == 1
        and name in written
        and not any(writer is not state and writer in dominators.get(state, ()) for writer in written[name])
    )


#: Per SDFG, its interstate edges by the symbol they assign, and the dominators of its blocks
GuardFlow = dict[SDFG, tuple[dict[str, list[Any]], dict[ControlFlowBlock, set[ControlFlowBlock]]]]


def flow_of(sdfg: SDFG, flow: GuardFlow) -> tuple[dict[str, list[Any]], dict[ControlFlowBlock, set[ControlFlowBlock]]]:
    """The entry of ``sdfg`` in ``flow``, collected on first use. It holds while the control flow and its assignments
    stay as they are."""
    if sdfg not in flow:
        assignments: dict[str, list[Any]] = {}
        for edge in sdfg.all_interstate_edges():
            for name in edge.data.assignments:
                assignments.setdefault(name, []).append(edge)
        dominators: dict[ControlFlowBlock, set[ControlFlowBlock]] = {}
        sdutil.get_control_flow_block_dominators(sdfg, all_dom=dominators)
        flow[sdfg] = assignments, dominators
    return flow[sdfg]


def staged_values(
    states: list[SDFGState], coeff: tuple[str, tuple[sympy.Basic, ...]], flow: GuardFlow
) -> dict[str, sympy.Basic]:
    """The value of each transient scalar that exactly one access node of ``states`` writes, by one edge."""
    writers: dict[str, list] = {}
    for state in states:
        for node in state.data_nodes():
            desc = state.sdfg.arrays[node.data]
            if desc.transient and desc.total_size == 1 and is_written(state, node):
                writers.setdefault(node.data, []).append((state, node))
    dominators = flow_of(states[0].sdfg, flow)[1] if writers and states else {}
    staged: dict[str, sympy.Basic] = {}
    for round_index in range(2):  # a staged value may read one staged before it
        for name, found in writers.items():
            if (
                len(found) == 1
                and found[0][0].in_degree(found[0][1]) == 1
                and readers_follow_writer(states, name, found[0][0], dominators)
            ):
                state, node = found[0]
                value = value_of(state, state.in_edges(node)[0], coeff, None, [], staged)
                if value is not None:
                    staged[name] = value
    return staged


def live_out_scalar_write(sdfg: SDFG, states: list[SDFGState]) -> bool:
    """Whether the guarded states overwrite a scalar with a dataflow or control-flow use."""
    written: OrderedSet[str] = OrderedSet()
    for state in states:
        for node in state.data_nodes():
            desc = state.sdfg.arrays[node.data]
            stores = any(not edge.data.is_empty() for edge in state.in_edges(node))
            if desc.transient and desc.total_size == 1 and stores:
                written.add(node.data)
    guarded = OrderedSet(states)
    outside_states = [
        block
        for block in sdfg.all_control_flow_blocks(recursive=True)
        if isinstance(block, SDFGState) and block not in guarded
    ]
    dataflow_read = any(
        node.data in written and any(not edge.data.is_empty() for edge in state.out_edges(node))
        for state in outside_states
        for node in state.data_nodes()
    )
    edge_read = any(
        name in written
        for edge in sdfg.all_interstate_edges(recursive=True)
        for name in edge.data.used_arrays(sdfg.arrays)
    )
    control_read = False
    for region in sdfg.all_control_flow_regions(recursive=True):
        blocks = []
        if isinstance(region, ConditionalBlock):
            blocks.extend(condition for condition, branch in region.branches)
        if isinstance(region, LoopRegion):
            blocks.extend((region.loop_condition, region.init_statement, region.update_statement))
        control_read |= any(
            block is not None and any(name in written for name in block.get_free_symbols()) for block in blocks
        )
    return dataflow_read or edge_read or control_read


def loaded_symbols(sdfg: SDFG) -> set[str]:
    """The symbols ``sdfg``'s interstate edges assign from an array read (``k = idx[i]``)."""
    return {
        name
        for edge in sdfg.all_interstate_edges()
        for name, value in edge.data.assignments.items()
        if InterstateEdge(assignments={name: value}).used_arrays(sdfg.arrays)
    }


def access_checked(
    state: SDFGState,
    edge: MultiConnectorEdge[Memlet],
    read_subset: subsets.Subset,
    coeff: tuple[str, tuple[sympy.Basic, ...]],
    assigned: dict[str, sympy.Basic],
    loaded: set[str],
    written: set[str],
) -> bool:
    """Whether read ``edge`` needs no guard at a loaded index: the branch never writes the data, and each such
    index matches the guard's element in a same-extent dimension (QE ``vkb[ig, ikb]`` by ``deexx[ikb]``)."""
    arrays = state.sdfg.arrays
    if edge.src.data in written or coeff[0] not in arrays:
        return False
    guard_extents = arrays[coeff[0]].shape
    shape = arrays[edge.src.data].shape
    for (begin, end, step), extent in zip(read_subset.ndrange(), shape):
        index = symbolic.pystr_to_symbolic(begin)
        if not {str(f) for f in index.free_symbols} & loaded:
            continue
        if symbolic.simplify(symbolic.pystr_to_symbolic(end) - index) != 0:
            return False
        index = index.xreplace({f: assigned[str(f)] for f in index.free_symbols if str(f) in assigned})
        if not any(
            symbolic.simplify(index - guard_index) == 0 and symbolic.equal(extent, guard_extent) is True
            for guard_index, guard_extent in zip(coeff[1], guard_extents)
        ):
            return False
    return True


def vanishes(
    state: SDFGState,
    coeff: tuple[str, tuple[sympy.Basic, ...]],
    staged: dict[str, sympy.Basic],
    loaded: set[str],
    assigned: dict[str, sympy.Basic] | None = None,
    written: set[str] | None = None,
    carried: OrderedSet[str] | None = None,
) -> bool:
    """Whether every store in ``state`` keeps its element when the coefficient is zero; a loaded index is read
    only when access-checked (:func:`access_checked`). A copy that does not say what it reads or writes may not."""
    for edge in state.edges():
        if not isinstance(edge.src, nodes.AccessNode) or edge.data.is_empty():
            continue
        read_subset = edge.data.get_src_subset(edge, state)
        if read_subset is None:
            return False
        expressions = [bound for dimension in read_subset.ndrange() for bound in dimension]
        indirect = {str(s) for expr in expressions for s in expr.free_symbols} & loaded
        if edge.data.dynamic or (
            indirect and not access_checked(state, edge, read_subset, coeff, assigned or {}, loaded, written or set())
        ):
            return False  # speculating an indirect read may evaluate an address the guard prevents
        if any(str(read.args[0]) == coeff[0] for expr in expressions for read in expr.atoms(symbolic.Subscript)):
            return False
    for node in state.nodes():
        if isinstance(node, (nodes.Tasklet, nodes.AccessNode)):
            continue
        return False  # a map, nested SDFG or library node: not checked
    for node in state.data_nodes():
        desc = state.sdfg.arrays[node.data]
        staged_scalar = desc.transient and desc.total_size == 1 and node.data not in (carried or ())
        if not is_written(state, node) or staged_scalar:
            continue  # a read, or a staged value
        for edge in state.in_edges(node):
            if edge.data.is_empty():
                continue  # an ordering edge stores nothing
            # The stored element is the destination's: a copy ``x_slice[0] -> x[1]`` names its source in ``data``
            element = edge.data.get_dst_subset(edge, state)
            if element is None or edge.data.dynamic or {str(f) for f in element.free_symbols} & loaded:
                return False  # a scatter through an index array
            wcr = edge.data.wcr is not None
            if wcr and detect_reduction_type(edge.data.wcr) != dtypes.ReductionType.Sum:
                return False
            stored = Memlet(data=node.data, subset=copy.deepcopy(element))
            value = value_of(state, edge, coeff, None if wcr else stored, [], staged)
            try:
                if value is None or symbolic.simplify(value.xreplace({COEFF: 0}) - (0 if wcr else PRIOR)) != 0:
                    return False
            except (TypeError, ValueError):
                return False
    return True


def guard_element(predicate: sympy.Basic) -> tuple[tuple[str, tuple[sympy.Basic, ...]], sympy.Basic] | None:
    """``((array, index), P(__in))`` when ``predicate`` reads exactly one array element, else ``None``."""
    found = None
    for read in predicate.atoms(symbolic.Subscript):
        rest = predicate.xreplace({read: sympy.Symbol("__in")})
        if not rest.atoms(symbolic.Subscript):
            if found is not None:
                return None
            found = ((str(read.args[0]), tuple(read.args[1:])), rest)
    return found


#: Function heads with no Python-tasklet spelling: the generated prelude binds no unsigned shift,
#: no ``conj`` and no ``int_sqrt``, and a bare ``floor``/``ceiling`` is not the ``int_floor``/``int_ceil``
#: its divided forms print as (see :data:`dace.codegen.python.emit.PRELUDE`). An applied undefined function
#: (C's ``trunc``, a user's ``foo``) has none either.
_NO_TASKLET_SPELLING: tuple[type, ...] = (
    symbolic.logical_left_shift,
    symbolic.logical_right_shift,
    symbolic.conj,
    symbolic.int_sqrt,
    sympy.floor,
    sympy.ceiling,
)


def python_spelling(predicate: sympy.Basic) -> str | None:
    """``predicate`` as Python a tasklet can evaluate, or ``None`` where it has none: a ``math.`` or ``numpy.`` call,
    a head from :data:`_NO_TASKLET_SPELLING`, or an applied undefined function."""
    try:
        source = symbolic.symstr(predicate, cpp_mode=False)
    except NotImplementedError:  # a DaCe function with no Python spelling
        return None
    if any(
        isinstance(node, _NO_TASKLET_SPELLING) or isinstance(node, AppliedUndef)
        for node in predicate.atoms(sympy.Function)
    ):
        return None
    return None if "math." in source or "numpy." in source else source


def mask_reads(
    state: SDFGState, coeff: tuple[str, tuple[sympy.Basic, ...]], predicate: str, scalars: list[str]
) -> None:
    """Route every read of the coefficient element in ``state`` through ``__out = __in if P else 0``; ``P`` reads the
    ``scalars`` through connectors ``__in_<name>``."""
    sdfg = state.sdfg
    for edge in list(state.edges()):
        if not isinstance(edge.src, nodes.AccessNode) or edge.data.is_empty():
            continue
        read = element_read(state, edge)
        if not same_element(read, *coeff):
            continue
        name, desc = sdfg.add_scalar("masked_coeff", sdfg.arrays[coeff[0]].dtype, transient=True, find_new_name=True)
        mask = state.add_tasklet(
            "mask_coeff",
            {"__in", *(f"__in_{scalar}" for scalar in scalars)},
            {"__out"},
            f"__out = __in if ({predicate}) else 0",
        )
        for scalar in scalars:
            state.add_edge(state.add_access(scalar), None, mask, f"__in_{scalar}", Memlet(f"{scalar}[0]"))
        masked = state.add_access(name)
        state.add_edge(edge.src, edge.src_conn, mask, "__in", read)
        state.add_edge(mask, "__out", masked, None, Memlet(f"{name}[0]"))
        destination = (
            copy.deepcopy(edge.data.get_dst_subset(edge, state)) if isinstance(edge.dst, nodes.AccessNode) else None
        )
        value = Memlet(data=name, subset="0", other_subset=destination, wcr=edge.data.wcr)
        state.add_edge(masked, None, edge.dst, edge.dst_conn, value)
        state.remove_edge(edge)


def names_used(sdfg: SDFG, skip: ConditionalBlock) -> set[str]:
    """Every symbol name a block, edge or condition of ``sdfg`` reads, ``skip``'s own conditions aside."""
    used: set[str] = set()
    for region in sdfg.all_control_flow_regions(recursive=True):
        for edge in region.edges():
            used |= {str(s) for s in edge.data.free_symbols}
        if isinstance(region, ConditionalBlock) and region is not skip:
            used |= {str(s) for c, branch in region.branches if c is not None for s in c.get_free_symbols()}
    for state in sdfg.states():
        used |= {str(s) for s in state.free_symbols}
    return used


def mask_guards(sdfg: SDFG) -> int:
    """Replace guards on accumulation coefficients by masked reads; return how many guards were removed."""
    regions = []
    # What ``guard_predicate`` reads of each SDFG, until a guard goes
    flow: GuardFlow = {}
    # all_control_flow_blocks(recursive=True) also enters nested SDFGs: each block is unguarded in its own SDFG
    for block in [b for b in sdfg.all_control_flow_blocks(recursive=True) if isinstance(b, ConditionalBlock)]:
        region = unguard(block.sdfg, block, flow)
        if region is not None:
            regions.append(region)
            flow.clear()
    if regions:
        # The guard's own computation is dead now: drop it, so a branch left alone in a loop body can be hoisted
        ppl.Pipeline([DeadDataflowElimination(), EmptyStateElimination()]).apply_pass(sdfg, {})
    for region in regions:
        if isinstance(region, LoopRegion):
            # A branch on a loop-invariant condition left alone in the body (QE's ``gamma_only``) goes above the
            # loop, so the contraction under it is a perfect nest
            MoveLoopInvariantIfUp.hoist(region)
    return len(regions)


def spelled(source: str) -> sympy.Basic:
    """The Python ``source`` of a guard value, in the spelling sympy reads."""
    return symbolic.pystr_to_symbolic(astutils.unparse(SympyCalls().visit(ast.parse(source, mode="eval").body)))


def guard_predicate(
    sdfg: SDFG, cond: ConditionalBlock, flow: GuardFlow
) -> tuple[sympy.Basic, list[tuple[Any, str]], list[str]] | None:
    """The condition of ``cond`` over array elements and scalar arguments, or ``None``.

    A boolean symbol the SDFG assigns once, on an edge that precedes ``cond`` on every path, stands for its value,
    and so does any symbol the edge into ``cond`` assigns (an index symbol elsewhere stays one). A transient scalar
    written once, by a state that precedes ``cond``, stands for what that write stores. The result holds the
    predicate, the (edge, name) assignments it read and the non-transient scalars it reads. ``flow`` is that of
    :func:`flow_of`.
    """
    assignments, dominators = flow_of(sdfg, flow)
    preceding = dominators[cond]
    predicate = symbolic.pystr_to_symbolic(cond.branches[0][0].as_string)
    used: list[tuple[Any, str]] = []
    for round_index in range(8):  # a value may read one defined before it
        values: dict[sympy.Basic, sympy.Basic] = {}
        for free in predicate.free_symbols:
            name = str(free)
            defining = assignments.get(name, [])
            if name in sdfg.arrays and isinstance(sdfg.arrays[name], data.Scalar) and sdfg.arrays[name].transient:
                source = guard_source(sdfg, name, cond)
                value = None if source is None else spelled(source)
            elif (
                len(defining) == 1
                and defining[0].src in preceding
                and (defining[0].dst is cond or sdfg.symbols.get(name) == dtypes.bool_)
            ):
                value = symbolic.pystr_to_symbolic(defining[0].data.assignments[name])
                if free in value.free_symbols:
                    continue  # ``k = k + 1`` is no value of ``k``
                used.append((defining[0], name))
            else:
                continue
            if value is None:
                return None
            values[free] = value
        if not values:
            break
        predicate = predicate.xreplace(values)
    names = [str(free) for free in predicate.free_symbols]
    if any(name in sdfg.arrays and sdfg.arrays[name].transient for name in names):
        return None
    return predicate, used, [name for name in names if name in sdfg.arrays]


class MaskGuards(ppl.Pass):
    """The bulk-operator preprocessing as a pass: guards on accumulation coefficients become masked reads."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> set[type[ppl.Pass] | ppl.Pass]:
        return set()

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: how many guards were removed, or ``None``."""
        return mask_guards(sdfg) or None


def unguard(sdfg: SDFG, cond: ConditionalBlock, flow: GuardFlow) -> ControlFlowRegion | None:
    """Mask a guard on an accumulation coefficient and drop it; returns the region ``cond`` sat in, else ``None``.
    ``flow`` is that of :func:`flow_of`."""
    region = cond.parent_graph
    if not isinstance(region, ControlFlowRegion) or len(cond.branches) != 1 or region.in_degree(cond) > 1:
        return None
    condition, branch = cond.branches[0]
    in_edges = region.in_edges(cond)
    if condition is None or any(not edge.data.is_unconditional() for edge in in_edges):
        return None
    resolved = guard_predicate(sdfg, cond, flow)
    if resolved is None:
        return None
    predicate, used, scalars = resolved
    found = guard_element(predicate)
    if found is None:
        return None
    coeff, tested = found
    if coeff[0] not in sdfg.arrays:
        return None
    if any(e.data.assignments for r in branch.all_control_flow_regions() for e in r.edges()):
        return None  # the body sets a symbol (an argmax's ``maxv = a[i]``): a store the masked read cannot undo
    states = [b for b in branch.all_control_flow_blocks(recursive=True) if isinstance(b, SDFGState)]
    if not states or live_out_scalar_write(sdfg, states):
        return None
    staged = staged_values(states, coeff, flow)
    loaded = loaded_symbols(sdfg)
    written = {n.data for state in states for n in state.data_nodes() if is_written(state, n)}
    if set(scalars) & written:
        return None  # the masked read would see an operand the body has changed
    assigned = {
        name: symbolic.pystr_to_symbolic(value) for edge in in_edges for name, value in edge.data.assignments.items()
    }
    carried = carried_scalars(states, flow_of(sdfg, flow)[1])
    if not all(vanishes(state, coeff, staged, loaded, assigned, written, carried) for state in states):
        return None
    if any(node.data == coeff[0] and is_written(state, node) for state in states for node in state.data_nodes()):
        return None  # the body writes the coefficient array
    # The guard's symbols die with it unless something else reads them
    read = names_used(sdfg, cond)
    unread = [(edge, name) for edge, name in dict.fromkeys(used) if name not in read]
    operands = {free: sympy.Symbol(f"__in_{free}") for free in tested.free_symbols if str(free) in scalars}
    source = python_spelling(tested.xreplace(operands))
    if source is None:
        return None
    for state in states:
        mask_reads(state, coeff, source, scalars)
    was_start = region.start_block is cond
    out_edges = list(region.out_edges(cond))
    region.remove_node(cond)
    region.add_node(branch, is_start_block=was_start)
    for edge, name in unread:
        del edge.data.assignments[name]
    for edge in in_edges:
        region.add_edge(edge.src, branch, edge.data)
    for out in out_edges:
        region.add_edge(branch, out.dst, out.data)
    branch.inline()
    return region
