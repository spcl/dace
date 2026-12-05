# Copyright 2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Turn a guard on an accumulation's coefficient into a masked coefficient.

``if P(c[k]): y[i] = y[i] - a * c[k] * X[i, k]`` becomes ``y[i] = y[i] - a * merge(c[k], 0, P(c[k])) * X[i, k]``:
the read of ``c[k]`` goes through ``__out = __in if P(__in) else 0`` and the guard is gone, so the nest is perfect and
lifts to a matrix-vector product (QE ``add_nlxx_pot``: ``IF (ABS(deexx(ikb)) < eps_occ) CYCLE``). A branch on a
loop-invariant condition then left alone in the loop body is unswitched out of that one loop.

The rewrite assumes a well-structured program, as CPF does: no signed zeros, NaNs or Infs. There, a term whose
coefficient is zero adds zero, so running the body with ``c[k] = 0`` is skipping it. The pass checks that the guard
reads one element ``c[k]`` and nothing else, and that every store of the guarded body rewrites the element it reads
(``y = y + t``, or a WCR sum) with a ``t`` that vanishes when ``c[k]`` is zero.
"""

import ast
import copy
from typing import Any

import sympy

from dace import SDFG, InterstateEdge, Memlet, dtypes, symbolic
from dace.frontend.operations import detect_reduction_type
from dace.frontend.python import astutils
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation.interstate.move_loop_invariant_if_up import MoveLoopInvariantIfUp
from dace.transformation.transformation import explicit_cf_compatible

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


def same_element(memlet: Memlet, array: str, index: tuple) -> bool:
    if memlet.data != array or memlet.subset is None or memlet.subset.num_elements() != 1:
        return False
    points = [begin for begin, end, step in memlet.subset.ndrange()]
    return len(points) == len(index) and all(symbolic.simplify(p - i) == 0 for p, i in zip(points, index))


def value_of(
    state: SDFGState,
    edge: MultiConnectorEdge[Memlet],
    coeff: tuple,
    prior: Memlet | None,
    leaves: list,
    staged: dict[str, sympy.Basic],
) -> sympy.Basic | None:
    """What ``edge`` carries, in terms of ``COEFF`` (the coefficient element), ``PRIOR`` (the stored element), the
    ``staged`` values of scalars set in earlier states, and an opaque symbol per other read."""
    source = edge.src
    if isinstance(source, nodes.AccessNode):
        # The element read from ``source``: a copy's memlet may name its destination (``x[1]``, source in other_subset)
        read = Memlet(data=source.data, subset=copy.deepcopy(edge.data.get_src_subset(edge, state)))
        if same_element(read, *coeff):
            return COEFF
        if prior is not None and same_element(read, prior.data, tuple(b for b, end, step in prior.subset.ndrange())):
            return PRIOR
        desc = state.sdfg.arrays[source.data]
        if desc.transient and desc.total_size == 1 and state.in_degree(source) == 1:
            return value_of(state, state.in_edges(source)[0], coeff, prior, leaves, staged)
        if state.in_degree(source) == 0 and source.data in staged:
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


def readers_follow_writer(states: list[SDFGState], name: str, write_state: SDFGState, dominators: dict) -> bool:
    """Whether one writer reaches every bare read of ``name`` on every control-flow path."""
    readers = [
        state
        for state in states
        if any(
            node.data == name and state.in_degree(node) == 0 and state.out_degree(node) > 0
            for node in state.data_nodes()
        )
    ]
    return write_state not in readers and all(write_state in dominators.get(state, ()) for state in readers)


def staged_values(states: list[SDFGState], coeff: tuple) -> dict[str, sympy.Basic]:
    """The value of each transient scalar that exactly one access node of ``states`` writes, by one edge."""
    writers: dict[str, list] = {}
    for state in states:
        for node in state.data_nodes():
            desc = state.sdfg.arrays[node.data]
            if desc.transient and desc.total_size == 1 and state.in_degree(node):
                writers.setdefault(node.data, []).append((state, node))
    dominators = {}
    if writers and states:
        sdutil.get_control_flow_block_dominators(states[0].sdfg, all_dom=dominators)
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
    written: dict[str, None] = {}
    for state in states:
        for node in state.data_nodes():
            desc = state.sdfg.arrays[node.data]
            stores = any(not edge.data.is_empty() for edge in state.in_edges(node))
            if desc.transient and desc.total_size == 1 and stores:
                written[node.data] = None
    guarded = dict.fromkeys(states)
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
    edge,
    read_subset,
    coeff: tuple,
    assigned: dict[str, sympy.Basic],
    loaded: set[str],
    written: set[str],
) -> bool:
    """Whether the read ``edge`` makes needs no guard although a loaded symbol indexes it: the branch never writes the
    data, and each index naming a loaded symbol is an index of the guard's own element in a dimension of the same
    extent. The guard reads that element on every path, so the index is in range there and here (an access-checked
    read: QE ``vkb[ig, ikb]`` beside the guard's ``deexx[ikb]``)."""
    arrays = state.sdfg.arrays
    if edge.data.data in written or coeff[0] not in arrays:
        return False
    guard_extents = arrays[coeff[0]].shape
    shape = arrays[edge.data.data].shape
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
    coeff: tuple,
    staged: dict[str, sympy.Basic],
    loaded: set[str],
    assigned: dict[str, sympy.Basic] | None = None,
    written: set[str] | None = None,
) -> bool:
    """Whether every store in ``state`` leaves its element as it was when the coefficient element is zero, through
    an index no array read gives: a masked scatter lifts to nothing and writes a zero where the guard skipped. A read
    at a loaded index is speculated only when it is access-checked (:func:`access_checked`)."""
    for edge in state.edges():
        if not isinstance(edge.src, nodes.AccessNode) or edge.data.is_empty():
            continue
        read_subset = edge.data.get_src_subset(edge, state)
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
        if state.in_degree(node) == 0 or (desc.transient and desc.total_size == 1):
            continue  # a read, or a staged value
        for edge in state.in_edges(node):
            if edge.data.is_empty():
                continue  # an ordering edge stores nothing
            if edge.data.dynamic or {str(f) for f in edge.data.subset.free_symbols} & loaded:
                return False  # a scatter through an index array
            wcr = edge.data.wcr is not None
            if wcr and detect_reduction_type(edge.data.wcr) != dtypes.ReductionType.Sum:
                return False
            # The stored element is the destination's: a copy ``x_slice[0] -> x[1]`` names its source in ``data``
            stored = Memlet(data=node.data, subset=copy.deepcopy(edge.data.get_dst_subset(edge, state)))
            value = value_of(state, edge, coeff, None if wcr else stored, [], staged)
            try:
                if value is None or symbolic.simplify(value.xreplace({COEFF: 0}) - (0 if wcr else PRIOR)) != 0:
                    return False
            except (TypeError, ValueError):
                return False
    return True


def guard_element(predicate: sympy.Basic) -> tuple[tuple, sympy.Basic] | None:
    """``((array, index), P(__in))`` when ``predicate`` reads exactly one array element, else ``None``."""
    found = None
    for read in predicate.atoms(symbolic.Subscript):
        rest = predicate.xreplace({read: sympy.Symbol("__in")})
        if not rest.atoms(symbolic.Subscript):
            if found is not None:
                return None
            found = ((str(read.args[0]), tuple(read.args[1:])), rest)
    return found


def operators_spelled(expr: sympy.Basic) -> sympy.Basic:
    """``expr`` with every DaCe head that is one Python operator (:class:`~dace.symbolic.PythonOperatorHead`, e.g.
    ``left_shift``) replaced by a symbol named by its Python spelling, innermost first, so SymPy's Python printer,
    which knows none of these heads, prints them verbatim."""
    if not expr.args:
        return expr
    args = [operators_spelled(arg) for arg in expr.args]
    if not isinstance(expr, symbolic.PythonOperatorHead):
        return expr.func(*args) if args != list(expr.args) else expr
    operands = [f"({sympy.pycode(arg)})" for arg in args]
    if len(operands) == 1:
        return sympy.Symbol(f"({expr.python_operator}{operands[0]})")
    return sympy.Symbol("(" + f" {expr.python_operator} ".join(operands) + ")")


def python_spelling(predicate: sympy.Basic) -> str | None:
    """``predicate`` as Python a tasklet can evaluate, or ``None`` where it has none: a ``math.`` or ``numpy.`` call,
    or a function SymPy's Python printer refuses (an unsigned shift such as ``logical_left_shift``)."""
    try:
        source = sympy.pycode(operators_spelled(predicate))
    except NotImplementedError:  # ``PrintMethodNotImplementedError``: no Python spelling of a DaCe function
        return None
    return None if "math." in source or "numpy." in source else source


def mask_reads(state: SDFGState, coeff: tuple, predicate: str) -> None:
    """Route every read of the coefficient element in ``state`` through ``__out = __in if P else 0``."""
    sdfg = state.sdfg
    for edge in [e for e in state.edges() if isinstance(e.src, nodes.AccessNode) and same_element(e.data, *coeff)]:
        name, desc = sdfg.add_scalar("masked_coeff", sdfg.arrays[coeff[0]].dtype, transient=True, find_new_name=True)
        mask = state.add_tasklet("mask_coeff", {"__in"}, {"__out"}, f"__out = __in if ({predicate}) else 0")
        masked = state.add_access(name)
        # A copy's ``other_subset`` indexes its destination: the tasklet reads the source element only
        state.add_edge(
            edge.src, edge.src_conn, mask, "__in", Memlet(data=edge.data.data, subset=copy.deepcopy(edge.data.subset))
        )
        state.add_edge(mask, "__out", masked, None, Memlet(f"{name}[0]"))
        destination = (
            copy.deepcopy(edge.data.get_dst_subset(edge, state)) if isinstance(edge.dst, nodes.AccessNode) else None
        )
        state.add_edge(masked, None, edge.dst, edge.dst_conn, Memlet(data=name, subset="0", other_subset=destination))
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


@explicit_cf_compatible
class MaskGuardedAccumulation(ppl.Pass):
    """Replace a guard on an accumulation's coefficient by a masked read of the coefficient (module docstring)."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & ppl.Modifies.CFG)

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        count = 0
        # all_control_flow_blocks(recursive=True) also enters nested SDFGs: each block is unguarded in its own SDFG
        for block in [b for b in sdfg.all_control_flow_blocks(recursive=True) if isinstance(b, ConditionalBlock)]:
            count += self.unguard(block.sdfg, block)
        return count or None

    def unguard(self, sdfg: SDFG, cond: ConditionalBlock) -> int:
        region = cond.parent_graph
        if not isinstance(region, ControlFlowRegion) or len(cond.branches) != 1 or region.in_degree(cond) != 1:
            return 0
        condition, branch = cond.branches[0]
        edge = region.in_edges(cond)[0]
        prep = edge.src
        if (
            condition is None
            or not isinstance(prep, SDFGState)
            or prep.number_of_nodes()
            or region.out_degree(prep) != 1
        ):
            return 0
        if not edge.data.is_unconditional():
            return 0
        assigned = {name: symbolic.pystr_to_symbolic(value) for name, value in edge.data.assignments.items()}
        predicate = symbolic.pystr_to_symbolic(condition.as_string)
        predicate = predicate.xreplace({f: assigned[str(f)] for f in predicate.free_symbols if str(f) in assigned})
        found = guard_element(predicate)
        if found is None:
            return 0
        coeff, tested = found
        if coeff[0] not in sdfg.arrays:
            return 0
        if any(e.data.assignments for r in branch.all_control_flow_regions() for e in r.edges()):
            return 0  # the body sets a symbol (an argmax's ``maxv = a[i]``): a store the masked read cannot undo
        states = [b for b in branch.all_control_flow_blocks(recursive=True) if isinstance(b, SDFGState)]
        if not states or live_out_scalar_write(sdfg, states):
            return 0
        staged = staged_values(states, coeff)
        loaded = loaded_symbols(sdfg)
        written = {n.data for state in states for n in state.data_nodes() if state.in_degree(n)}
        if not all(vanishes(state, coeff, staged, loaded, assigned, written) for state in states):
            return 0
        if any(node.data == coeff[0] and state.in_degree(node) for state in states for node in state.data_nodes()):
            return 0  # the body writes the coefficient array
        if set(assigned) & names_used(sdfg, cond):
            return 0  # a guard symbol is read elsewhere: dropping its assignment would leave it undefined
        source = python_spelling(tested)
        if source is None:
            return 0
        for state in states:
            mask_reads(state, coeff, source)
        # prep -> branch body -> cond's successors
        was_start = region.start_block is cond
        out_edges = list(region.out_edges(cond))
        region.remove_node(cond)
        region.add_node(branch, is_start_block=was_start)
        region.add_edge(prep, branch, type(edge.data)())
        for out in out_edges:
            region.add_edge(branch, out.dst, out.data)
        branch.inline()
        if isinstance(region, LoopRegion):
            # A branch on a loop-invariant condition left alone in the body (QE's ``gamma_only``) goes above the loop,
            # so the contraction under it is a perfect nest
            MoveLoopInvariantIfUp.hoist(region)
        return 1


__all__ = ["MaskGuardedAccumulation"]
