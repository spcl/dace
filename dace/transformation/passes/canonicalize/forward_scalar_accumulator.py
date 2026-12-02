# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Accumulate into the output element instead of a scalar copied to it after the loop.

``acc = c; for l: acc = acc + A(l) * B(l); C[idx] = acc`` becomes ``C[idx] = c; for l: C[idx] = C[idx] + A(l) * B(l)``.
Both spellings of a dot or matrix product then reach the lifts in one form: ``LoopToEinsum`` matches an update of the
output element, never a scalar staged after the loop. Only a contraction is forwarded (a tasklet multiplying two
arrays' values): a plain sum or a conditional one stays in its scalar, a register, as the row-sum lowering wants.

A copy-out that scales the scalar and adds a term ``C[idx] = a * acc + g`` (``a`` a number, ``g`` reading no value
the loop writes) becomes ``acc = c; C[idx] = a * acc + g; for l: C[idx] = C[idx] + a * (A(l) * B(l))``: QE's
gamma-point overlap ``2 * acc - A[i, 0] * B[j, 0]``.

A zero seed added to the element ``acc = 0; for l: acc = acc + A(l) * B(l); C[idx] = C[idx] + acc`` becomes
``for l: C[idx] = C[idx] + A(l) * B(l)``: the copy-out is the identity on ``C[idx]``, so neither a fill nor a
staged update stays behind.

The rewrite keeps every value: ``acc`` is a transient scalar that only the three blocks touch, the loop never
accesses ``C``, ``idx`` reads nothing the loop assigns, and ``acc`` and ``C`` share a dtype, so the loop leaves the
same value in ``C[idx]`` (``c`` when it runs no trip).
"""

import ast
import copy
from typing import Any

import sympy

from dace import SDFG, InterstateEdge, Memlet, data, dtypes, subsets, symbolic
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import ControlFlowRegion, LoopRegion, SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.canonicalize.loop_to_einsum import _tasklet_expr as tasklet_expr
from dace.transformation.passes.canonicalize.loop_to_transpose import _is_copy_tasklet as is_copy_tasklet
from dace.transformation.transformation import explicit_cf_compatible


def is_scalar_transient(sdfg: SDFG, name: str) -> bool:
    """Whether ``name`` is a transient holding one element."""
    desc = sdfg.arrays[name]
    return desc.transient and (isinstance(desc, data.Scalar) or (isinstance(desc, data.Array) and desc.total_size == 1))


def plain_edge(region: ControlFlowRegion, src: Any, dst: Any, assigning: bool = False) -> bool:
    """Whether ``src`` reaches ``dst`` by one unconditional edge, and by no other edge; without assignments unless
    ``assigning``."""
    edges = region.edges_between(src, dst)
    return (
        len(edges) == 1
        and region.out_degree(src) == 1
        and region.in_degree(dst) == 1
        and edges[0].data.is_unconditional()
        and (assigning or not edges[0].data.assignments)
    )


def constant_store(sdfg: SDFG, state: SDFGState) -> str | None:
    """The scalar transient ``state`` sets from a constant (an input-free tasklet into one access node), else None."""
    tasklets = [n for n in state.nodes() if isinstance(n, nodes.Tasklet)]
    accesses = [n for n in state.nodes() if isinstance(n, nodes.AccessNode)]
    if len(tasklets) != 1 or len(accesses) != 1 or state.number_of_nodes() != 2 or state.in_degree(tasklets[0]):
        return None
    name = accesses[0].data
    return name if state.out_degree(tasklets[0]) == 1 and is_scalar_transient(sdfg, name) else None


def copy_out(state: SDFGState, scalar: str) -> tuple[str, subsets.Subset] | None:
    """``(C, idx)`` when ``state`` only copies ``scalar`` into one element ``C[idx]`` (directly, or through a copy
    tasklet ``__out = __inp``), else None."""
    accesses = [n for n in state.nodes() if isinstance(n, nodes.AccessNode)]
    copies = [n for n in state.nodes() if is_copy_tasklet(n)]
    if len(accesses) != 2 or state.number_of_nodes() != 2 + len(copies) or len(copies) > 1:
        return None
    if state.number_of_edges() != 1 + len(copies):
        return None
    source = next((n for n in accesses if n.data == scalar and state.in_degree(n) == 0), None)
    if source is None or state.out_degree(source) != 1:
        return None
    edge = state.out_edges(source)[0]
    if copies:
        if edge.dst is not copies[0] or state.out_degree(copies[0]) != 1:
            return None
        edge = state.out_edges(copies[0])[0]
    if not isinstance(edge.dst, nodes.AccessNode) or edge.data.wcr is not None:
        return None
    target = edge.dst.data
    subset = edge.data.subset if edge.data.data == target else edge.data.other_subset
    if subset is None or subset.num_elements() != 1 or target == scalar:
        return None
    return target, subset


#: The symbol standing for the accumulator in an affine copy-out.
ACC = sympy.Symbol("__forwarded_acc")


def value_of(
    sdfg: SDFG, state: SDFGState, edge: MultiConnectorEdge[Memlet], scalar: str, leaves: list[sympy.Symbol]
) -> sympy.Basic | None:
    """The value ``edge`` carries in terms of ``ACC`` (the ``scalar``), every other read an opaque symbol."""
    source = edge.src
    if isinstance(source, nodes.AccessNode):
        if source.data == scalar:
            return ACC
        if is_scalar_transient(sdfg, source.data) and state.in_degree(source) == 1:
            return value_of(sdfg, state, state.in_edges(source)[0], scalar, leaves)
        leaves.append(sympy.Symbol(f"__forwarded_leaf{len(leaves)}"))
        return leaves[-1]
    if not isinstance(source, nodes.Tasklet) or state.out_degree(source) != 1:
        return None
    inputs = {}
    for in_edge in state.in_edges(source):
        value = value_of(sdfg, state, in_edge, scalar, leaves)
        if value is None:
            return None
        inputs[in_edge.dst_conn] = value
    if not any(value.has(ACC) for value in inputs.values()):
        leaves.append(sympy.Symbol(f"__forwarded_leaf{len(leaves)}"))
        return leaves[-1]  # a value of the other reads alone
    expr = tasklet_expr(source)
    if expr is None:
        return None
    return expr.subs({free: inputs[str(free)] for free in expr.free_symbols if str(free) in inputs})


def affine_out(sdfg: SDFG, state: SDFGState, scalar: str) -> tuple[str, subsets.Subset, sympy.Basic] | None:
    """``(C, idx, a)`` when ``state`` only writes one element ``C[idx] = a * scalar + g``, ``a`` a nonzero number and
    ``g`` free of ``scalar``, else None."""
    sinks = [n for n in state.data_nodes() if state.out_degree(n) == 0]
    reads = [n for n in state.data_nodes() if n.data == scalar]
    if len(sinks) != 1 or len(reads) != 1 or state.in_degree(reads[0]) or state.in_degree(sinks[0]) != 1:
        return None
    edge = state.in_edges(sinks[0])[0]
    target = sinks[0].data
    if edge.data.wcr is not None or edge.data.data != target or target == scalar:
        return None
    if edge.data.subset is None or edge.data.subset.num_elements() != 1:
        return None
    for node in state.data_nodes():
        if node is not sinks[0] and state.in_degree(node) and not is_scalar_transient(sdfg, node.data):
            return None  # a second written array
    value = value_of(sdfg, state, edge, scalar, [])
    if value is None:
        return None
    slope = sympy.diff(value, ACC)
    if not slope.is_Number or slope == 0 or sympy.expand(value - slope * ACC).has(ACC):
        return None
    return target, edge.data.subset, slope


def stores_zero(state: SDFGState) -> bool:
    """Whether the one tasklet of the constant store ``state`` writes 0."""
    tasklet = next(n for n in state.nodes() if isinstance(n, nodes.Tasklet))
    code = tasklet.code.code if tasklet.code.language == dtypes.Language.Python else []
    if len(code) != 1 or not isinstance(code[0], ast.Assign):
        return False
    try:
        return ast.literal_eval(code[0].value) == 0
    except ValueError:
        return False


def adds_to_itself(sdfg: SDFG, state: SDFGState, scalar: str) -> bool:
    """Whether ``state`` is ``C[e] = C[e] + scalar``: it reads one element, the one it writes, and adds the scalar to
    it through copies and scalar temporaries."""
    sinks = [n for n in state.data_nodes() if state.out_degree(n) == 0]
    reads = [n for n in state.data_nodes() if state.in_degree(n) == 0 and n.data != scalar]
    if len(sinks) != 1 or state.in_degree(sinks[0]) != 1 or len(reads) != 1 or reads[0].data != sinks[0].data:
        return False
    write = state.in_edges(sinks[0])[0]
    if state.out_degree(reads[0]) != 1 or state.out_edges(reads[0])[0].data.src_subset != write.data.subset:
        return False
    tasklets = [n for n in state.nodes() if isinstance(n, nodes.Tasklet)]
    if sum(not is_copy_tasklet(t) for t in tasklets) != 1:
        return False  # one sum, the rest copies: a leaf is the element itself
    leaves: list[sympy.Symbol] = []
    value = value_of(sdfg, state, write, scalar, leaves)
    return value is not None and len(leaves) == 1 and sympy.expand(value - ACC - leaves[0]) == 0


def scale_terms(state: SDFGState, scalar: str, slope: sympy.Basic) -> None:
    """Multiply the term each update of ``scalar`` in ``state`` adds by ``slope``, through a tasklet of its own."""
    sdfg = state.sdfg
    for update in [n for n in state.nodes() if isinstance(n, nodes.Tasklet)]:
        if not any(access_data(e.src) == scalar for e in state.in_edges(update)):
            continue
        for edge in [e for e in state.in_edges(update) if access_data(e.src) != scalar]:
            name, desc = sdfg.add_scalar(
                "forwarded_scaled_term", sdfg.arrays[edge.data.data].dtype, transient=True, find_new_name=True
            )
            scale = state.add_tasklet("scale_term", {"__in"}, {"__out"}, f"__out = {slope} * __in")
            scaled = state.add_access(name)
            state.add_edge(edge.src, edge.src_conn, scale, "__in", copy.deepcopy(edge.data))
            state.add_edge(scale, "__out", scaled, None, Memlet(f"{name}[0]"))
            state.add_edge(scaled, None, update, edge.dst_conn, Memlet(f"{name}[0]"))
            state.remove_edge(edge)


def update_terms(states: list[SDFGState], scalar: str) -> int:
    """How many terms the updates of ``scalar`` in ``states`` add, or -1 when one is not a staged value."""
    count = 0
    for state in states:
        for update in (n for n in state.nodes() if isinstance(n, nodes.Tasklet)):
            if any(access_data(e.src) == scalar for e in state.in_edges(update)):
                terms = [e for e in state.in_edges(update) if access_data(e.src) != scalar]
                if any(not isinstance(e.src, nodes.AccessNode) or e.data.data is None for e in terms):
                    return -1
                count += len(terms)
    return count


def loop_states(loop: LoopRegion) -> list[SDFGState]:
    return [b for b in loop.all_control_flow_blocks(recursive=True) if isinstance(b, SDFGState)]


def assigned_in(loop: LoopRegion) -> set[str]:
    """The symbols ``loop`` defines: its iterators, nested ones, and interstate assignments."""
    names = {r.loop_variable for r in loop.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)}
    names.add(loop.loop_variable)
    for edge in loop.all_interstate_edges(recursive=True):
        names.update(edge.data.assignments)
    return {name for name in names if name}


def retarget(state: SDFGState, scalar: str, target: str, element: subsets.Subset) -> None:
    """Make every access of ``scalar`` in ``state`` one of ``target[element]``."""
    for node in state.data_nodes():
        if node.data == scalar:
            node.data = target
    for edge in state.edges():
        memlet = edge.data
        if memlet.data == scalar:
            memlet.data = target
            memlet.subset = copy.deepcopy(element)
        elif memlet.other_subset is not None and target in (access_data(edge.src), access_data(edge.dst)):
            memlet.other_subset = copy.deepcopy(element)


def access_data(node: nodes.Node) -> str | None:
    return node.data if isinstance(node, nodes.AccessNode) else None


def array_reads_upstream(sdfg: SDFG, state: SDFGState, node: nodes.Node) -> int:
    """How many element reads of arrays (not staged scalars) feed ``node`` in ``state``, through tasklets and the
    scalars between them."""
    reads, frontier, seen = 0, [node], set()
    while frontier:
        current = frontier.pop()
        for edge in state.in_edges(current):
            source = edge.src
            if isinstance(source, nodes.AccessNode) and not is_scalar_transient(sdfg, source.data):
                reads += 1
            elif id(source) not in seen:
                seen.add(id(source))
                frontier.append(source)
    return reads


def upstream_tasklets(sdfg: SDFG, state: SDFGState, node: nodes.Node) -> list[nodes.Tasklet]:
    """The tasklets feeding ``node`` in ``state`` through tasklets and the staged scalars between them."""
    found, frontier, seen = [], [node], set()
    while frontier:
        for edge in state.in_edges(frontier.pop()):
            source = edge.src
            if id(source) in seen:
                continue
            seen.add(id(source))
            if isinstance(source, nodes.Tasklet):
                found.append(source)
                frontier.append(source)
            elif isinstance(source, nodes.AccessNode) and is_scalar_transient(sdfg, source.data):
                frontier.append(source)
    return found


def accumulates_a_product(sdfg: SDFG, states: list[SDFGState], scalar: str) -> bool:
    """Whether the update of ``scalar`` adds a product of two array element reads (``acc += A[i, l] * B[j, l]``,
    ``conj`` allowed on either): the update of a contraction, which the lifts take only as an update of its output
    element. A plain or conditional sum stays staged in its scalar, a register."""
    for state in states:
        for update in (n for n in state.nodes() if isinstance(n, nodes.Tasklet)):
            # The sum may go to a staging scalar copied back into ``scalar`` (``acc = acc + t``)
            if not any(access_data(e.src) == scalar for e in state.in_edges(update)):
                continue
            for edge in state.in_edges(update):
                term = edge.src
                if access_data(term) == scalar or not isinstance(term, nodes.AccessNode):
                    continue
                # The product may sit under a sum of products (``acc += re(a) * re(b) + im(a) * im(b)``)
                producers = upstream_tasklets(sdfg, state, term)
                if any("*" in p.code.as_string and array_reads_upstream(sdfg, state, p) >= 2 for p in producers):
                    return True
    return False


@explicit_cf_compatible
class ForwardScalarAccumulator(ppl.Pass):
    """Forward every loop's staged scalar accumulator into the element it is copied to (module docstring)."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Descriptors | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        forwarded = 0
        # The recursive walk enters nested SDFGs: each loop reads the descriptors of its own SDFG.
        for loop in [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]:
            forwarded += self.forward(loop.sdfg, loop)
        return forwarded or None

    def forward(self, sdfg: SDFG, loop: LoopRegion) -> int:
        region = loop.parent_graph
        if region is None or loop not in region.nodes():
            return 0
        before, after = region.predecessors(loop), region.successors(loop)
        if len(before) != 1 or len(after) != 1 or not all(isinstance(b, SDFGState) for b in (*before, *after)):
            return 0
        init, out = before[0], after[0]
        if not plain_edge(region, init, loop) or not plain_edge(region, loop, out, assigning=True):
            return 0
        scalar = constant_store(sdfg, init)
        if scalar is None:
            return 0
        found, slope = copy_out(out, scalar), None
        if found is None:
            affine = affine_out(sdfg, out, scalar)
            if affine is None or region.edges_between(loop, out)[0].data.assignments:
                return 0  # the affine copy-out runs before the loop, so it reads no symbol the edge assigns
            target, element, slope = affine
            found = target, element
        target, element = found
        # The frontend binds an index expression on the edge into the copy (``__sym_i_plus_nb = i + nb``): the loop
        # runs before that assignment, so the element it accumulates into is the assigned value
        assignments = region.edges_between(loop, out)[0].data.assignments
        if {str(s) for s in element.free_symbols} & set(assignments):
            element = copy.deepcopy(element)
            element.replace({name: symbolic.pystr_to_symbolic(value) for name, value in assignments.items()})
        body = loop_states(loop)
        if not accumulates_a_product(sdfg, body, scalar):
            return 0  # no contraction to lift: the scalar keeps the sum in a register
        users = [s for s in sdfg.states() if any(n.data == scalar for n in s.data_nodes())]
        if any(s not in (init, out) and s not in body for s in users):
            return 0  # the scalar is read elsewhere: its value after the copy matters
        if any(n.data == target for s in body for n in s.data_nodes()):
            return 0  # the loop reads or writes the output: the staged value is not its value
        if {str(s) for s in element.free_symbols} & assigned_in(loop):
            return 0  # the element moves with the loop
        if sdfg.arrays[scalar].dtype != sdfg.arrays[target].dtype:
            return 0  # a narrower or wider accumulator rounds differently
        if slope == 1 and stores_zero(init) and adds_to_itself(sdfg, out, scalar):
            # ``acc = 0; loop; C[e] = C[e] + acc``: the loop adds its terms to ``C[e]`` itself, nothing to fill
            for state in body:
                retarget(state, scalar, target, element)
            init.remove_nodes_from(list(init.nodes()))
            out.remove_nodes_from(list(out.nodes()))
            if not any(n.data == scalar for s in sdfg.states() for n in s.data_nodes()):
                sdfg.remove_data(scalar, validate=False)
            return 1
        if slope is not None:
            return self.forward_affine(region, init, loop, out, body, scalar, target, element, slope)
        for state in (init, *body):
            retarget(state, scalar, target, element)
        out.remove_nodes_from(list(out.nodes()))
        if not any(n.data == scalar for s in sdfg.states() for n in s.data_nodes()):
            sdfg.remove_data(scalar, validate=False)
        return 1

    def forward_affine(
        self,
        region: ControlFlowRegion,
        init: SDFGState,
        loop: LoopRegion,
        out: SDFGState,
        body: list[SDFGState],
        scalar: str,
        target: str,
        element: subsets.Subset,
        slope: sympy.Basic,
    ) -> int:
        """Run the affine copy-out ``out`` before ``loop``, then accumulate ``slope`` times each term into
        ``target[element]``."""
        written = {n.data for s in body for n in s.data_nodes() if s.in_degree(n)}
        accessed = {n.data for s in body for n in s.data_nodes()}
        out_reads = {n.data for n in out.data_nodes() if not out.in_degree(n)} - {scalar}
        out_writes = {n.data for n in out.data_nodes() if out.in_degree(n)}
        if out_reads & written or out_writes & accessed:
            return 0  # the copy-out reads a value the loop writes, or the loop reads its staging
        if update_terms(body, scalar) != 1:
            return 0  # one staged term to scale
        if slope != 1:
            for state in body:
                scale_terms(state, scalar, slope)
        for state in body:
            retarget(state, scalar, target, element)
        # init -> out -> loop -> (out's successors)
        tail = list(region.out_edges(out))
        for edge in [*region.edges_between(init, loop), *region.edges_between(loop, out), *tail]:
            region.remove_edge(edge)
        region.add_edge(init, out, InterstateEdge())
        region.add_edge(out, loop, InterstateEdge())
        for edge in tail:
            region.add_edge(loop, edge.dst, edge.data)
        return 1


__all__ = ["ForwardScalarAccumulator"]
