# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Forward a scalar staged on its way into one array element into that element.

Three cases: loop accumulator into its copy-out element (contractions only, so the
lifts see one update spelling); staged scalar a state copies into one element;
zero-seeded scalar a map sums into the element it is added to, by a tasklet or by the
enclosing map's own sum. The finish slot also
hoists the constant a map's nested body seeds its output element with into a fill
before the map. Refuses when the scalar is read elsewhere, the loop touches the
target, dtypes differ, or the accumulation is not a contraction/product sum."""

import ast
import copy
from typing import Any

import sympy
from ordered_set import OrderedSet

from dace import SDFG, InterstateEdge, data, dtypes, properties, subsets, symbolic
from dace.frontend.operations import detect_reduction_type
from dace.libraries.standard.nodes.reduce import Reduce
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.analysis import cfg
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, SDFGState, is_written
from dace.sdfg.tasklet_utils import tasklet_assignment
from dace.sdfg.utils import data_in_edges
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.canonicalize.annotate_loop_kinds import as_outer
from dace.transformation.passes.canonicalize.idiom_recognition.contraction import is_copy_tasklet, tasklet_expr
from dace.transformation.transformation import explicit_cf_compatible


def is_scalar_transient(sdfg: SDFG, name: str) -> bool:
    """Whether ``name`` is a transient holding one element."""
    desc = sdfg.arrays[name]
    return desc.transient and (isinstance(desc, data.Scalar) or (isinstance(desc, data.Array) and desc.total_size == 1))


def plain_edge(region: ControlFlowRegion, src: Any, dst: Any, assigning: bool = False) -> bool:
    """Whether ``src`` reaches ``dst`` by one unconditional edge, and by no other edge; without assignments unless ``assigning``."""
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
    """``(C, idx)`` when ``state`` only copies ``scalar`` into one element ``C[idx]`` (directly, or through a copy tasklet ``__out = __inp``), else None."""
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
    """``(C, idx, a)`` when ``state`` only writes one element ``C[idx] = a * scalar + g``, ``a`` a nonzero number and ``g`` free of ``scalar``, else None."""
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
        if node is not sinks[0] and is_written(state, node) and not is_scalar_transient(sdfg, node.data):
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
    """Whether ``state`` is ``C[e] = C[e] + scalar``: it reads one element, the one it writes, and adds the scalar to it through copies and scalar temporaries."""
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
    """How many element reads of arrays (not staged scalars) feed ``node`` in ``state``, through tasklets and the scalars between them."""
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
    """Whether the update of ``scalar`` adds a product of two array element reads (``acc += A[i, l] * B[j, l]``, ``conj`` allowed on either): the update of a contraction, which the lifts take only as an update of its output element."""
    for state in states:
        for update in (n for n in state.nodes() if isinstance(n, nodes.Tasklet)):
            # The sum may go to a staging scalar copied back into ``scalar`` (``acc = acc + t``)
            if not any(access_data(e.src) == scalar for e in state.in_edges(update)):
                continue
            # A sum: a ``max`` or ``min`` of products is no contraction
            if "+" not in update.code.as_string:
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


class LoopAccumulator:
    """Case 1: forward every loop's staged scalar accumulator into the element it is copied to."""

    def run(self, sdfg: SDFG) -> int:
        forwarded = 0
        # The recursive walk enters nested SDFGs: each loop reads the descriptors of its own SDFG.
        for loop in [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]:
            forwarded += self.forward(loop.sdfg, loop)
        return forwarded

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
        """Run the affine copy-out ``out`` before ``loop``, then accumulate ``slope`` times each term into ``target[element]``."""
        written = {n.data for s in body for n in s.data_nodes() if is_written(s, n)}
        accessed = {n.data for s in body for n in s.data_nodes()}
        out_reads = {n.data for n in out.data_nodes() if not is_written(out, n)} - {scalar}
        out_writes = {n.data for n in out.data_nodes() if is_written(out, n)}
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


def element_copy(
    sdfg: SDFG, state: SDFGState, scalar: list[nodes.AccessNode]
) -> tuple[MultiConnectorEdge[Memlet], nodes.AccessNode, subsets.Range] | None:
    """The one copy of the scalar into an element of another container, directly or out of its scope, the copy's destination, and that element; else None."""
    reads = [e for n in scalar for e in state.out_edges(n) if not e.data.is_empty()]
    if len(reads) != 1 or reads[0].data.wcr is not None:
        return None
    edge = reads[0]
    target = state.memlet_path(edge)[-1].dst
    if not isinstance(edge.dst, (nodes.AccessNode, nodes.ExitNode)) or not isinstance(target, nodes.AccessNode):
        return None
    desc = sdfg.arrays[target.data]
    if isinstance(desc, data.View) or target.data == edge.src.data:
        return None
    element = edge.data.get_dst_subset(edge, state)
    if element is None or element.num_elements() != 1 or desc.dtype != sdfg.arrays[edge.src.data].dtype:
        return None
    return edge, target, element


def forward_staged_copy(sdfg: SDFG, state: SDFGState, name: str) -> bool:
    """Make the element the scalar ``name`` is copied to hold its value from the first write on; whether it did."""
    scalar = [n for n in state.data_nodes() if n.data == name]
    found = element_copy(sdfg, state, scalar)
    if found is None:
        return False
    edge, target, element = found
    last = edge.src
    scope = state.scope_dict()
    if any(scope[n] is not scope[last] for n in scalar):
        return False
    # The scalar is a register. Only a body that kernel fission splits (a second map beside the reduction, VT's clip
    # beside its CFL maximum) would leave the copy a one-thread kernel; a lone reduction stays one kernel that reduces
    # in a register (SpMV's row sum ``s``, one thread block per row)
    if sum(isinstance(n, nodes.MapEntry) and scope[n] is None for n in state.nodes()) < 2:
        return False
    # A reduction staged in the scalar: a constant seed, WCR edges out of maps, or a Reduce. Another writer (a nested
    # SDFG's connector, CloudSC's zcorqsice) keeps its scalar descriptor inside, which an element would not match
    for node in scalar:
        for write in state.in_edges(node):
            seed = isinstance(write.src, nodes.Tasklet) and all(e.data.is_empty() for e in state.in_edges(write.src))
            folded = isinstance(write.src, nodes.MapExit) and write.data.wcr is not None
            if not (write.data.is_empty() or seed or folded or isinstance(write.src, Reduce)):
                return False
    # The target's only access is the copy's destination, which nothing but the copy writes
    if state.in_degree(target) != 1 or any(n.data == target.data and n is not target for n in state.data_nodes()):
        return False
    # Every write of the scalar happens before the copy reads it
    if any(n is not last and is_written(state, n) and last not in state.bfs_nodes(n) for n in scalar):
        return False

    for node in scalar:
        for adjacent in state.all_edges(node):
            if adjacent.data.is_empty() or adjacent is edge:
                continue
            if adjacent.data.data != name:  # a copy from or to another container: its side of the scalar
                adjacent.data.other_subset = copy.deepcopy(element)
                continue
            for tree in state.memlet_tree(adjacent).root().traverse_children(include_self=True):
                if tree.edge.data.data == name:
                    tree.edge.data.data = target.data
                    tree.edge.data.subset = copy.deepcopy(element)
        node.data = target.data
    if edge.dst is target:
        state.remove_edge(edge)
        for out in state.out_edges(target):
            state.add_edge(last, out.src_conn, out.dst, out.dst_conn, out.data)
        state.remove_node(target)
    else:  # the element leaves the scope as itself
        edge.data = Memlet(data=target.data, subset=copy.deepcopy(element))
    sdfg.remove_data(name, validate=False)
    return True


def forward_staged_copies(sdfg: SDFG) -> int:
    """Case 2: forward every transient scalar a state copies into one element into that element."""
    forwarded = 0
    for sd in sdfg.all_sdfgs_recursive():
        accessed: dict[str, list[SDFGState]] = {}
        for state in sd.states():
            for node in state.data_nodes():
                states = accessed.setdefault(node.data, [])
                if not states or states[-1] is not state:
                    states.append(state)
        symbols: OrderedSet[str] = OrderedSet()
        for edge in sd.all_interstate_edges(recursive=True):
            symbols |= edge.data.free_symbols
        for block in sd.all_control_flow_blocks(recursive=True):
            if isinstance(block, (ConditionalBlock, LoopRegion)):
                symbols |= {m.data for m in block.get_meta_read_memlets()}
        for name, states in accessed.items():
            desc = sd.arrays[name]
            if not desc.transient or desc.total_size != 1 or isinstance(desc, data.View) or name in symbols:
                continue
            if len(states) == 1 and forward_staged_copy(sd, states[0], name):
                forwarded += 1
    return forwarded


def assigned_value(tasklet: nodes.Tasklet) -> ast.expr | None:
    """The value of a one-statement Python tasklet ``out = value``, else None."""
    stmt = tasklet_assignment(tasklet)
    if stmt is None or not isinstance(stmt.targets[0], ast.Name):
        return None
    return stmt.value


def zero_seed(state: SDFGState, node: nodes.AccessNode) -> nodes.Tasklet | None:
    """The input-free tasklet writing 0 into ``node``, its only data producer, else None."""
    edges = data_in_edges(state, node)
    if len(edges) != 1 or len(state.in_edges(node)) != 1 or not isinstance(edges[0].src, nodes.Tasklet):
        return None
    seed = edges[0].src
    if any(not e.data.is_empty() for e in state.in_edges(seed)) or state.out_degree(seed) != 1:
        return None
    value = assigned_value(seed)
    try:
        return seed if value is not None and ast.literal_eval(value) == 0 else None
    except ValueError:
        return None


def adds_operands(tasklet: nodes.Tasklet) -> bool:
    """Whether ``tasklet`` is ``out = a + b`` over its two input connectors."""
    value = assigned_value(tasklet)
    if not isinstance(value, ast.BinOp) or not isinstance(value.op, ast.Add):
        return False
    names = {o.id for o in (value.left, value.right) if isinstance(o, ast.Name)}
    return len(names) == 2 and names == set(tasklet.in_connectors) and len(tasklet.out_connectors) == 1


class MapSum:
    """Case 3: forward a zero-seeded scalar a map sums into the element it is added to."""

    def run(self, sdfg: SDFG) -> int:
        forwarded = 0
        for sd in sdfg.all_sdfgs_recursive():
            for state in sd.states():
                for node in [n for n in state.data_nodes() if n in state.nodes()]:
                    if node in state.nodes() and self.forward(sd, state, node):
                        forwarded += 1
        return forwarded

    def forward(self, sdfg: SDFG, state: SDFGState, summed: nodes.AccessNode) -> bool:
        """Forward the sum ``summed`` receives from a map into the element it is added to; whether it did."""
        name = summed.data
        desc = sdfg.arrays[name]
        if not desc.transient or desc.total_size != 1 or state.in_degree(summed) != 1 or state.out_degree(summed) != 1:
            return False
        reduction = state.in_edges(summed)[0]
        if (
            not isinstance(reduction.src, nodes.MapExit)
            or reduction.data.wcr is None
            or detect_reduction_type(reduction.data.wcr) != dtypes.ReductionType.Sum
        ):
            return False
        inner_exit: nodes.MapExit = reduction.src
        inner_entry = state.entry_node(inner_exit)
        scope = state.scope_dict()
        outer_entry = scope[summed]
        if outer_entry is None or scope[inner_entry] is not outer_entry:
            return False  # only an outer map gains: its body becomes the inner map, and the two collapse
        # The seed: one other access node of the scalar, ordering the map and feeding nothing else.
        seeded = [n for n in state.data_nodes() if n.data == name and n is not summed and scope[n] is outer_entry]
        if len(seeded) != 1 or any(not e.data.is_empty() for e in state.out_edges(seeded[0])):
            return False
        merge = (
            self.zero_seed_fold(sdfg, state, summed, seeded[0])
            or self.zero_seed_update(state, summed, seeded[0])
            or self.element_seed_writeback(state, summed, seeded[0])
        )
        if merge is None:
            return False
        read, write, doomed = merge
        target = write.data.data
        if write.data.is_empty() or target == name or write.data.subset.num_elements() != 1:
            return False
        if read is not None:
            if read.data.is_empty() or read.data.data != target or read.data.subset != write.data.subset:
                return False
            if write.data.wcr is not None or read.data.wcr is not None:
                return False
            # The outer scope reads ``target`` only for the merge and writes it only by it.
            if read.src is not outer_entry:
                return False
        if not isinstance(write.dst, nodes.MapExit) or state.entry_node(write.dst) is not outer_entry:
            return False
        inside = state.scope_subgraph(outer_entry, include_entry=False, include_exit=False)
        others = [
            e
            for e in inside.edges()
            if e is not read and e is not write and not e.data.is_empty() and e.data.data == target
        ]
        if others or any(isinstance(n, nodes.AccessNode) and n.data == target for n in inside.nodes()):
            return False
        if any(n.data == name for s in sdfg.states() for n in s.data_nodes() if n not in (summed, seeded[0])):
            return False
        element = write.data.subset
        for tree in state.memlet_tree(reduction).root().traverse_children(include_self=True):
            edge = tree.edge
            if edge.data.data != name:
                continue
            # A copy from a scalar node keeps that node's element as its source subset
            source = (
                copy.deepcopy(edge.data.get_src_subset(edge, state)) if isinstance(edge.src, nodes.AccessNode) else None
            )
            edge.data = Memlet(data=target, subset=copy.deepcopy(element), wcr=edge.data.wcr, other_subset=source)
        new = state.add_edge(
            inner_exit,
            reduction.src_conn,
            write.dst,
            write.dst_conn,
            Memlet(data=target, subset=copy.deepcopy(element), wcr=reduction.data.wcr),
        )
        for tree in state.memlet_tree(new).root().traverse_children(include_self=True):
            tree.edge.data.wcr = reduction.data.wcr
        if read is not None:
            self.drop_read(state, read)
        for node in doomed:
            state.remove_node(node)
        if state.in_degree(inner_entry) == 0:  # only the seed's ordering edge held it in the outer scope
            state.add_nedge(outer_entry, inner_entry, Memlet())
        if not any(n.data == name for s in sdfg.states() for n in s.data_nodes()):
            sdfg.remove_data(name, validate=False)
        return True

    @staticmethod
    def zero_seed_fold(
        sdfg: SDFG, state: SDFGState, summed: nodes.AccessNode, seeded: nodes.AccessNode
    ) -> tuple[None, MultiConnectorEdge, list[nodes.Node]] | None:
        """``acc = 0; map: acc += t; x (+)= acc`` through the exit of the enclosing map, into one element for all of its
        iterations (the private NormalizeWCR gives a nested sum): the fold and the nodes that go, else None."""
        fold = state.out_edges(summed)[0]
        if not isinstance(fold.dst, nodes.MapExit) or fold.data.wcr is None or fold.data.data == summed.data:
            return None
        if detect_reduction_type(fold.data.wcr) != dtypes.ReductionType.Sum:
            return None
        if sdfg.arrays[fold.data.data].dtype != sdfg.arrays[summed.data].dtype:
            return None
        if {str(s) for s in fold.data.subset.free_symbols} & set(fold.dst.map.params):
            return None
        seed = zero_seed(state, seeded)
        return None if seed is None else (None, fold, [summed, seed, seeded])

    @staticmethod
    def zero_seed_update(
        state: SDFGState, summed: nodes.AccessNode, seeded: nodes.AccessNode
    ) -> tuple[MultiConnectorEdge, MultiConnectorEdge, list[nodes.Node]] | None:
        """``acc = 0; map: acc += t; X[s] = X[s] + acc``: the update's read and write of ``X[s]`` and the nodes that go, else None."""
        update = state.out_edges(summed)[0].dst
        if not isinstance(update, nodes.Tasklet) or not adds_operands(update) or state.out_degree(update) != 1:
            return None
        seed = zero_seed(state, seeded)
        read = next((e for e in state.in_edges(update) if e.src is not summed), None)
        if seed is None or read is None:
            return None
        return read, state.out_edges(update)[0], [update, summed, seed, seeded]

    @staticmethod
    def element_seed_writeback(
        state: SDFGState, summed: nodes.AccessNode, seeded: nodes.AccessNode
    ) -> tuple[MultiConnectorEdge, MultiConnectorEdge, list[nodes.Node]] | None:
        """``acc = X[s]; map: acc += t; X[s] = acc`` (a privatized accumulator): the seed's read and the write-back of ``X[s]`` and the nodes that go, else None."""
        doomed: list[nodes.Node] = [summed, seeded]
        write = state.out_edges(summed)[0]
        if is_copy_tasklet(write.dst) and state.out_degree(write.dst) == 1:
            doomed.append(write.dst)
            write = state.out_edges(write.dst)[0]
        elif write.data.data == summed.data:
            return None
        if len(state.in_edges(seeded)) != 1:
            return None
        read = state.in_edges(seeded)[0]
        if is_copy_tasklet(read.src) and state.in_degree(read.src) == 1 and state.out_degree(read.src) == 1:
            doomed.append(read.src)
            read = state.in_edges(read.src)[0]
        elif read.data.data == seeded.data:
            return None
        return read, write, doomed

    @staticmethod
    def drop_read(state: SDFGState, read: MultiConnectorEdge) -> None:
        """Remove ``read`` and, when nothing else uses it, the path that brought the element to it, through every enclosing map entry."""
        state.remove_edge(read)
        src = read.src
        # An empty memlet that only kept the node in its scope orders nothing once the node feeds nothing: kept, it
        # became isolated when a later pass nested the scope (qe_regterg's GPU block tiling)
        if (
            isinstance(src, nodes.AccessNode)
            and state.out_degree(src) == 0
            and all(edge.data.is_empty() for edge in state.in_edges(src))
        ):
            state.remove_node(src)
        if isinstance(src, nodes.MapEntry) and read.src_conn is not None:
            if any(e.src_conn == read.src_conn for e in state.out_edges(src)):
                return
            in_conn = "IN_" + read.src_conn[len("OUT_") :]
            for e in list(state.in_edges_by_connector(src, in_conn)):
                MapSum.drop_read(state, e)
            src.remove_out_connector(read.src_conn)
            src.remove_in_connector(in_conn)


def constant_seed(state: SDFGState, node: nodes.AccessNode) -> str | None:
    """The literal an input-free tasklet stores into ``node``, its only producer, which feeds nothing; else None."""
    if state.in_degree(node) != 1 or any(not e.data.is_empty() for e in state.out_edges(node)):
        return None
    seed = state.in_edges(node)[0].src
    if not isinstance(seed, nodes.Tasklet) or state.out_degree(seed) != 1:
        return None
    if any(not e.data.is_empty() for e in state.in_edges(seed)):
        return None
    value = assigned_value(seed)
    if value is None:
        return None
    try:
        literal = ast.literal_eval(value)
    except ValueError:
        return None
    return repr(literal) if isinstance(literal, (int, float, bool)) else None


def touched_only_in(nested: SDFG, name: str, state: SDFGState) -> bool:
    """Whether ``state`` holds every access of ``name`` in ``nested``, and runs once on every path through it."""
    if state.parent_graph is not nested:
        return False
    if any(n.data == name for s in nested.states() if s is not state for n in s.data_nodes()):
        return False
    for edge in nested.all_interstate_edges(recursive=True):
        if name in edge.data.free_symbols:
            return False
    for block in nested.all_control_flow_blocks(recursive=True):
        if isinstance(block, (ConditionalBlock, LoopRegion)) and any(
            m.data == name for m in block.get_meta_read_memlets()
        ):
            return False
    dominators = cfg.all_dominators(nested)
    return all(sink is state or state in dominators[sink] for sink in nested.sink_nodes())


def fill_seed(state: SDFGState, entry: nodes.MapEntry, name: str, element: subsets.Subset, value: str) -> None:
    """Store ``value`` into ``name[element]`` over ``entry``'s range, before ``entry``."""
    ranges = {param: copy.deepcopy(rng) for param, rng in zip(entry.map.params, entry.map.range.ranges)}
    fill_exit = state.add_mapped_tasklet(
        f"{name}_seed",
        ranges,
        {},
        f"__out = {value}",
        {"__out": Memlet(data=name, subset=copy.deepcopy(element))},
        external_edges=True,
    )[2]
    filled = state.out_edges(fill_exit)[0].dst
    state.add_nedge(filled, entry, Memlet())


def accumulate_seed(state: SDFGState, out: MultiConnectorEdge[Memlet], body: SDFGState, name: str) -> None:
    """Give the map's write of the element the operator every remaining write in ``body`` accumulates with."""
    writes = [e for n in body.data_nodes() if n.data == name for e in body.in_edges(n) if not e.data.is_empty()]
    operators = {e.data.wcr for e in writes}
    if len(operators) != 1 or None in operators:
        return
    wcr = operators.pop()
    for tree in state.memlet_tree(out).root().traverse_children(include_self=True):
        tree.edge.data.wcr = wcr


def hoist_seed(state: SDFGState, entry: nodes.MapEntry, call: nodes.NestedSDFG) -> bool:
    """Hoist one constant seed of ``call``'s outputs out of the map ``entry``; whether it did."""
    nested = call.sdfg
    for out in state.out_edges(call):
        name = out.src_conn
        if out.data.is_empty() or name in call.in_connectors or out.dst is not state.exit_node(entry):
            continue
        outer_name = out.data.data
        inner, outer = nested.arrays[name], state.sdfg.arrays[outer_name]
        if isinstance(inner, data.View) or list(inner.shape) != list(outer.shape):
            continue
        exit_node = state.exit_node(entry)
        if any(e is not out and e.data.data == outer_name for e in state.in_edges(exit_node)):
            continue
        after = set(state.bfs_nodes(exit_node))
        if any(n.data == outer_name and n not in after for n in state.data_nodes()):
            continue
        for body in nested.states():
            for node in body.data_nodes():
                value = constant_seed(body, node) if node.data == name else None
                if value is None or not touched_only_in(nested, name, body):
                    continue
                if any(n.data == name and n is not node and n not in body.bfs_nodes(node) for n in body.data_nodes()):
                    continue
                write = body.in_edges(node)[0]
                element = as_outer(write.data.get_dst_subset(write, body), call.symbol_mapping)
                if element.num_elements() != 1 or str(element) != str(out.data.subset):
                    continue
                fill_seed(state, entry, outer_name, element, value)
                body.remove_nodes_from([write.src, node])
                accumulate_seed(state, out, body, name)
                return True
    return False


def hoist_constant_seeds(sdfg: SDFG) -> int:
    """Hoist every constant a top-level map's nested body seeds its output element with into a fill map."""
    hoisted = 0
    for sd in sdfg.all_sdfgs_recursive():
        for state in sd.states():
            scope = state.scope_dict()
            for call in [n for n in state.nodes() if isinstance(n, nodes.NestedSDFG)]:
                entry = scope[call]
                if isinstance(entry, nodes.MapEntry) and scope[entry] is None and hoist_seed(state, entry, call):
                    hoisted += 1
    return hoisted


#: How two terms of a reduction are combined in a tasklet, per built-in operator.
TERM_JOINS = {
    dtypes.ReductionType.Sum: "({} + {})",
    dtypes.ReductionType.Product: "({} * {})",
    dtypes.ReductionType.Min: "min({}, {})",
    dtypes.ReductionType.Max: "max({}, {})",
}


def reduction_terms(state: SDFGState, entry: nodes.MapEntry) -> list[list[MultiConnectorEdge]]:
    """Groups of edges by which one iteration of ``entry`` reduces several terms into the same elements with one
    operator, while nothing else in the scope accesses their container."""
    sdfg = state.sdfg
    exit_node = state.exit_node(entry)
    groups: dict[tuple[str, str, str, dtypes.ReductionType, bool], list[MultiConnectorEdge]] = {}
    for edge in state.in_edges(exit_node):
        memlet = edge.data
        if memlet.is_empty() or memlet.wcr is None or memlet.dynamic or memlet.data is None:
            continue
        kind = detect_reduction_type(memlet.wcr)
        term_is_scalar = isinstance(edge.src, nodes.Tasklet) or (
            isinstance(edge.src, nodes.AccessNode)
            and is_scalar_transient(sdfg, edge.src.data)
            and sdfg.arrays[edge.src.data].dtype == sdfg.arrays[memlet.data].dtype
        )
        if kind in TERM_JOINS and term_is_scalar and memlet.subset.num_elements() == 1:
            key = (edge.dst_conn, memlet.data, str(memlet.subset), kind, memlet.wcr_nonatomic)
            groups.setdefault(key, []).append(edge)
    scope = state.scope_subgraph(entry, include_entry=False, include_exit=False)
    inside = [*scope.edges(), *state.out_edges(entry), *state.in_edges(exit_node)]
    joinable = []
    for (unused_conn, name, unused_subset, kind, unused_atomic), edges in groups.items():
        reads = any(
            e.data.data == name and (e.data.wcr is None or detect_reduction_type(e.data.wcr) != kind) for e in inside
        )
        if len(edges) > 1 and not reads:
            joinable.append(edges)
    return joinable


def join_reduction_terms(state: SDFGState, entry: nodes.MapEntry, edges: list[MultiConnectorEdge]) -> None:
    """Combine the terms ``edges`` carry in one tasklet, which reduces the result through one edge."""
    sdfg, exit_node = state.sdfg, state.exit_node(entry)
    name = edges[0].data.data
    dtype = sdfg.arrays[name].dtype
    kind = detect_reduction_type(edges[0].data.wcr)
    into_exit, conn = copy.deepcopy(edges[0].data), edges[0].dst_conn
    inputs = [f"__term{k}" for k in range(len(edges))]
    expression = inputs[0]
    for term in inputs[1:]:
        expression = TERM_JOINS[kind].format(expression, term)
    join = state.add_tasklet("join_terms", set(inputs), {"__out"}, f"__out = {expression}")
    for edge, term in zip(edges, inputs):
        if isinstance(edge.src, nodes.AccessNode):
            source = edge.src
        else:
            scalar, unused_desc = sdfg.add_scalar("term", dtype, transient=True, find_new_name=True)
            source = state.add_access(scalar)
            state.add_edge(edge.src, edge.src_conn, source, None, Memlet(scalar))
        state.add_edge(source, None, join, term, Memlet(source.data, subset="0"))
        state.remove_edge(edge)
    total, unused_desc = sdfg.add_scalar("terms", dtype, transient=True, find_new_name=True)
    held = state.add_access(total)
    state.add_edge(join, "__out", held, None, Memlet(total))
    state.add_edge(held, None, exit_node, conn, into_exit)


def join_all_reduction_terms(sdfg: SDFG) -> int:
    """Join the terms of every map of ``sdfg`` and its nested SDFGs, see :func:`reduction_terms`."""
    joined = 0
    for node, state in list(sdfg.all_nodes_recursive()):
        if isinstance(node, nodes.MapEntry):
            for edges in reduction_terms(state, node):
                join_reduction_terms(state, node, edges)
                joined += 1
    return joined


@properties.make_properties
@explicit_cf_compatible
class JoinReductionTerms(ppl.Pass):
    """Add the terms one map iteration reduces into one element before reducing: one update of memory per iteration
    instead of one per term. A reduction promises no order, so the terms may be combined first. Fused stencil
    directions reach this shape; GCC does not merge the updates itself inside an OpenMP region."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return (
            ppl.Modifies.Nodes
            | ppl.Modifies.AccessNodes
            | ppl.Modifies.Edges
            | ppl.Modifies.Descriptors
            | ppl.Modifies.Memlets
        )

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & ppl.Modifies.Nodes)

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        return join_all_reduction_terms(sdfg) or None


@properties.make_properties
@explicit_cf_compatible
class ForwardToElement(ppl.Pass):
    """Forward every staged scalar into the element it reaches, in the three cases of the module docstring."""

    CATEGORY: str = "Canonicalization"
    hoist_seeds = properties.Property(
        dtype=bool,
        default=False,
        desc="Move a constant a map's nested body seeds its output element with into a fill map before it.",
    )

    def __init__(self, hoist_seeds: bool | None = None):
        super().__init__()
        if hoist_seeds is not None:
            self.hoist_seeds = hoist_seeds

    def modifies(self) -> ppl.Modifies:
        return (
            ppl.Modifies.Nodes
            | ppl.Modifies.AccessNodes
            | ppl.Modifies.Edges
            | ppl.Modifies.Descriptors
            | ppl.Modifies.Memlets
        )

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.Nodes | ppl.Modifies.AccessNodes))

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        forwarded = LoopAccumulator().run(sdfg) + forward_staged_copies(sdfg) + MapSum().run(sdfg)
        if self.hoist_seeds:
            forwarded += hoist_constant_seeds(sdfg)
        return forwarded or None
