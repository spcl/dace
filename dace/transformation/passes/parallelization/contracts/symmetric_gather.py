# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Turn an accumulating scatter through a symmetric neighbour table into an owner-computes gather.

``for k, e: A[T[k, e], r] += V[e, r]``, over every slot ``k`` and entity ``e`` of the table ``T``, adds into entity
``f`` the addend of every ``e`` once per slot of ``e`` that names ``f``. Under ``SYMMETRIC_ADJACENCY`` of ``T`` (``e``
lists ``f`` as often as ``f`` lists ``e``) that is ``sum_k V[T[k, f], r]``, so the loop becomes
``A[e, r] += V[T[k, e], r]``: its store is injective in ``e`` and the slot loop a plain reduction, with no atomics and
no private copies. A blocked entity set ``(blocks, nproma)`` reads its neighbour as ``(B[k, e], T[k, e])``, the block
table ``B`` the fact's ``segments``.

The addend may depend on the source entity, not on the slot: a per-slot weight ``W[k, e]`` would need the reverse
slot ``k'`` with ``T[k', T[k, e]] = e``, which the premise does not carry (not done).

A declared fact is trusted. Without one, with guards on, the loop is versioned on a check hoisted before the
outermost loop that keeps the tables: one parallel pass, O(entities * degree^2), that every entry is in range and
each pair is listed as often in both directions; the original scatter is the fallback.
"""

import ast
from typing import NamedTuple

import dace
from dace import SDFG, Memlet, SDFGState, data, dtypes, symbolic
from dace.cpf_lowering import LoopClass
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import ControlFlowRegion, LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.loop_specialization import accumulation, specialize_loop_under_condition
from dace.transformation.passes.parallelization.contracts.under_constraint import attached, pointer_check_host

HINT = (
    LoopClass.PARALLEL.prefix + "gather -- {provenance} symmetric adjacency of {tables}: the scatter into {target} "
    "is the owner-computes gather over the same table, each entity summing its neighbours' addends, no atomics"
)


class AdjacencyScatter(NamedTuple):
    """One sum ``target[nbr(k, e), r] += addend[e, r]`` in ``state``, over the slot loop and the entity loops."""

    state: SDFGState
    slot: LoopRegion
    #: The entity loops, outermost first: one per coordinate of an entity.
    entity: list[LoopRegion]
    #: The read and the write of the target element.
    target: list[MultiConnectorEdge[Memlet]]
    addend: MultiConnectorEdge[Memlet]
    #: Per coordinate: the target dimension holding the neighbour's coordinate, the addend dimension holding the
    #: entity's, the symbol the neighbour's coordinate is loaded into, and the table it is loaded from.
    target_dims: list[int]
    addend_dims: list[int]
    symbols: list[str]
    tables: list[str]
    #: The row copies of the tables the neighbours are loaded from (empty when they are loaded from the tables).
    rows: list[str]


def same(a: symbolic.SymbolicType, b: symbolic.SymbolicType) -> bool:
    """Whether the two extents are the same expression."""
    return symbolic.pystr_to_symbolic(f"({a}) - ({b})").expand() == 0


def zero_based(loop: LoopRegion) -> symbolic.SymbolicType | None:
    """The trip count of ``loop`` when it runs its variable from 0 by 1, else None."""
    first, last = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop)
    if first is None or last is None or first != 0 or loop_analysis.get_loop_stride(loop) != 1:
        return None
    return last + 1


def subscript(value: str) -> tuple[str, list[str]] | None:
    """``(array, [index, ...])`` of an expression ``array[index, ...]``, else None."""
    try:
        expr = ast.parse(value, mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(expr, ast.Subscript) or not isinstance(expr.value, ast.Name):
        return None
    index = expr.slice.elts if isinstance(expr.slice, ast.Tuple) else [expr.slice]
    return expr.value.id, [ast.unparse(i) for i in index]


def points(memlet: Memlet) -> list[str] | None:
    """The index of each dimension of a single-element memlet, else None."""
    if memlet.subset is None or memlet.subset.num_elements() != 1:
        return None
    return [symbolic.symstr(r[0]) for r in memlet.subset.ndrange()]


def row_table(slot: LoopRegion, name: str, extents: list[symbolic.SymbolicType]) -> str | None:
    """The table ``T`` of which ``name`` is the row of the current slot, copied by one state of ``slot``'s own body
    (``name = T[k, ...]``) and written nowhere else, else None."""
    sdfg = slot.sdfg
    writers = [
        (state, node)
        for state in sdfg.states()
        for node in state.data_nodes()
        if node.data == name and state.in_degree(node) > 0
    ]
    if len(writers) != 1 or writers[0][0].parent_graph is not slot:
        return None
    state, node = writers[0]
    edges = state.in_edges(node)
    if len(edges) != 1 or not isinstance(edges[0].src, nodes.AccessNode) or edges[0].data.wcr is not None:
        return None
    copy = edges[0].data
    table = edges[0].src.data
    source = copy.subset if copy.data == table else copy.other_subset
    if source is None:
        return None
    rows = source.ndrange()
    full = [lo == 0 and same(hi + 1, extent) and step == 1 for (lo, hi, step), extent in zip(rows[1:], extents)]
    if len(rows) != len(extents) + 1 or not all(full) or str(rows[0][0]) != slot.loop_variable:
        return None
    return table


def entity_loops(state: SDFGState, count: int) -> tuple[list[LoopRegion], LoopRegion] | None:
    """The ``count`` perfectly nested loops around ``state``, outermost first, and the slot loop around them; the
    innermost runs one empty state, then ``state``."""
    loops = []
    block = state
    for depth in range(count):
        region = block.parent_graph
        if not isinstance(region, LoopRegion) or not region.loop_variable:
            return None
        if loops and region.nodes() != [loops[-1]]:
            return None
        loops.append(region)
        block = region
    inner = loops[0]
    others = [b for b in inner.nodes() if b is not state]
    if len(others) != 1 or not isinstance(others[0], SDFGState) or others[0].nodes():
        return None
    slot = loops[-1].parent_graph
    if not isinstance(slot, LoopRegion) or not slot.loop_variable:
        return None
    return loops[::-1], slot


def adjacency_scatter(state: SDFGState, count: int) -> AdjacencyScatter | None:
    """The :class:`AdjacencyScatter` of ``state`` over ``count`` entity coordinates, else None."""
    found = entity_loops(state, count)
    if found is None:
        return None
    entity, slot = found
    sdfg = state.sdfg
    tasklets = [n for n in state.nodes() if isinstance(n, nodes.Tasklet)]
    if len(tasklets) != 1 or len(state.nodes()) != 4:
        return None
    tasklet = tasklets[0]
    outs = state.out_edges(tasklet)
    if len(outs) != 1 or not isinstance(outs[0].dst, nodes.AccessNode) or outs[0].data.wcr is not None:
        return None
    write = outs[0]
    target = write.dst.data
    desc = sdfg.arrays[target]
    if desc.transient or not isinstance(desc, data.Array) or accumulation(tasklet, state, write.data) != "a sum":
        return None
    reads = [e for e in state.in_edges(tasklet) if e.data.data == target]
    others = [e for e in state.in_edges(tasklet) if e.data.data != target]
    if len(reads) != 1 or len(others) != 1 or str(reads[0].data.subset) != str(write.data.subset):
        return None
    addend = others[0]
    assignments = {}
    for edge in entity[-1].in_edges(state):
        assignments.update(edge.data.assignments)
    variables = [loop.loop_variable for loop in entity]
    extents = [zero_based(loop) for loop in entity]
    degree = zero_based(slot)
    at, of = points(write.data), points(addend.data)
    if at is None or of is None or degree is None or any(e is None for e in extents):
        return None
    symbols = [i for i in at if i in assignments]
    if len(symbols) != count or len(set(symbols)) != count:
        return None
    tables, rows = [], []
    for name in symbols:
        loaded = subscript(assignments[name])
        if loaded is None:
            return None
        array, index = loaded
        if index == [slot.loop_variable, *variables]:
            tables.append(array)
        elif index == variables and sdfg.arrays[array].transient:
            tables.append(row_table(slot, array, extents))
            rows.append(array)
        else:
            return None
    if set(assignments) != set(symbols):
        return None
    target_dims = [at.index(s) for s in symbols]
    if any(v not in of for v in variables):
        return None
    addend_dims = [of.index(v) for v in variables]
    match = AdjacencyScatter(
        state, slot, entity, [reads[0], write], addend, target_dims, addend_dims, symbols, tables, rows
    )
    return match if consistent(match, degree, extents) else None


def consistent(match: AdjacencyScatter, degree: symbolic.SymbolicType, extents: list) -> bool:
    """Whether ``match``'s tables, target and addend all span the entity set its loops run, nothing else of the slot
    loop touches the target, and the addend does not change with the slot."""
    sdfg = match.state.sdfg
    loop_names = {match.slot.loop_variable, *(loop.loop_variable for loop in match.entity), *match.symbols}
    written = loop_analysis.written_names(sdfg)
    for table in match.tables:
        desc = sdfg.arrays.get(table) if table is not None else None
        if desc is None or desc.transient or table in written or desc.dtype not in dtypes.INTEGER_TYPES:
            return False
        if len(desc.shape) != len(extents) + 1 or not same(desc.shape[0], degree):
            return False
        if not all(same(s, e) for s, e in zip(desc.shape[1:], extents)):
            return False
    shapes = [sdfg.arrays[e.data.data].shape for e in (match.target[1], match.addend)]
    for shape, dims in zip(shapes, (match.target_dims, match.addend_dims)):
        if not all(same(shape[d], e) for d, e in zip(dims, extents)):
            return False
    for edge, dims in ((match.target[1], match.target_dims), (match.addend, match.addend_dims)):
        rest = [r[0] for d, r in enumerate(edge.data.subset.ndrange()) if d not in dims]
        if any(loop_names.intersection(symbolic.free_symbol_names([r])) for r in rest):
            return False
    target, addend = match.target[1].data.data, match.addend.data.data
    accesses = [n for s in match.slot.states() for n in s.data_nodes() if n.data == target]
    if len(accesses) != 2 or addend == target or addend in match.tables:
        return False
    return movable(match)


def movable(match: AdjacencyScatter) -> bool:
    """Whether the slot loop can move innermost: its body is the entity loops, after at most one state of copies
    that, but for the row copies, do not change with the slot, into transients only the slot loop reads; the
    addend is written by none of the loops."""
    slot, sdfg = match.slot, match.state.sdfg
    loops = [slot, *match.entity]
    if (
        any(loop.inverted or loop.known_parallel for loop in loops)
        or len({l.update_before_condition for l in loops}) > 1
    ):
        return False
    copies = [b for b in slot.nodes() if b is not match.entity[0]]
    if len(copies) > 1 or any(not isinstance(b, SDFGState) or b is not slot.start_block for b in copies):
        return False
    inside = {id(s) for s in slot.states()}
    for state in copies:
        edges = state.edges()
        if any(not isinstance(n, nodes.AccessNode) for n in state.nodes()):
            return False
        if any(not isinstance(e.src, nodes.AccessNode) or state.in_degree(e.src) > 0 for e in edges):
            return False
        for edge in edges:
            name = edge.dst.data
            if name in match.rows:
                continue
            if not sdfg.arrays[name].transient or slot.loop_variable in edge.data.free_symbols:
                return False
            if edge.src.data in loop_analysis.written_names(slot):
                return False
            outside = [s for s in sdfg.states() if id(s) not in inside and any(n.data == name for n in s.data_nodes())]
            if outside:
                return False
    written = loop_analysis.written_names(match.entity[0])
    return match.addend.data.data not in written


def declared(sdfg: SDFG, tables: list[str]) -> bool:
    """Whether ``tables`` (block table first) are declared a symmetric adjacency."""
    blocks = tables[0] if len(tables) == 2 else None
    return any(
        f.kind is symbolic.DataFactKind.SYMMETRIC_ADJACENCY and f.segments == blocks
        for f in sdfg.data_assumptions(tables[-1])
    )


def forwarded(edge: MultiConnectorEdge[Memlet], at: list[str], extents: tuple) -> str | None:
    """The source element ``edge``, a whole copy ``V = S[...]`` of shape ``extents``, holds at ``V[at]``, else None."""
    copy = edge.data
    source = copy.subset if copy.data == edge.src.data else copy.other_subset
    if source is None:
        return None
    ranges = source.ndrange()
    ranged = [d for d, r in enumerate(ranges) if r[0] != r[1]]
    if len(ranged) != len(at) or any(ranges[d][2] != 1 for d in ranged):
        return None
    if not all(same(ranges[d][1] - ranges[d][0] + 1, e) for d, e in zip(ranged, extents)):
        return None
    index = [symbolic.symstr(r[0]) for r in ranges]
    for d, i in zip(ranged, at):
        index[d] = f"({index[d]}) + ({i})"
    return f"{edge.src.data}[{', '.join(index)}]"


def swap(match: AdjacencyScatter) -> None:
    """Store into the entity's own element, read the addend at the neighbour, and run the slots innermost: each
    entity sums its neighbours in slot order, one store per entity and no conflict between entities."""
    slot, sdfg = match.slot, match.state.sdfg
    variables = [loop.loop_variable for loop in match.entity]
    for edge, dims, values in (
        *((e, match.target_dims, variables) for e in match.target),
        (match.addend, match.addend_dims, match.symbols),
    ):
        index = points(edge.data)
        for d, v in zip(dims, values):
            index[d] = v
        edge.data = Memlet(f"{edge.data.data}[{', '.join(index)}]")
    # The neighbours come straight from the tables, whose row copies go
    for edge in match.entity[-1].in_edges(match.state):
        for name, table in zip(match.symbols, match.tables):
            edge.data.assignments[name] = f"{table}[{', '.join([slot.loop_variable, *variables])}]"
    region = slot.parent_graph
    addend = match.addend.data.data
    for state in [b for b in slot.nodes() if b is not match.entity[0]]:
        # A whole copy the addend is read from is read at its source instead: the copy cannot follow the indirect
        # read into a perfect nest, and would keep the entity loops apart from the loop around them
        for edge in [e for e in state.edges() if e.dst.data == addend]:
            element = forwarded(edge, points(match.addend.data), sdfg.arrays[addend].shape)
            if element is not None:
                match.addend.src.data = edge.src.data
                match.addend.data = Memlet(element)
                state.remove_node(edge.dst)
        for node in [n for n in state.data_nodes() if n.data in match.rows]:
            state.remove_node(node)
        for node in [n for n in state.data_nodes() if state.degree(n) == 0]:
            state.remove_node(node)
        slot.remove_node(state)
        slot.start_block = slot.node_id(match.entity[0])
        if not state.nodes():
            continue
        # The other copies do not change with the slot: they run once, before the loops
        was_start = region.start_block is slot
        region.add_node(state)
        for edge in list(region.in_edges(slot)):
            region.remove_edge(edge)
            region.add_edge(edge.src, state, edge.data)
        region.add_edge(state, slot, dace.InterstateEdge())
        if was_start:
            region.start_block = region.node_id(state)
    # Rotate the headers: the slot loop takes the outer entity loop's, ..., the innermost entity loop the slot's
    loops = [slot, *match.entity]
    headers = [(l.loop_variable, l.init_statement, l.loop_condition, l.update_statement) for l in loops]
    for loop, header in zip(loops, headers[1:] + headers[:1]):
        loop.loop_variable, loop.init_statement, loop.loop_condition, loop.update_statement = header


def blocked_check_sdfg(degree, blocks, nproma, btype: dtypes.typeclass, itype: dtypes.typeclass) -> SDFG:
    """Adds to ``bad[0]`` the slots of ``(blk, idx)`` that name an entity out of range, or a neighbour listed a
    different number of times in the two directions. The caller zeroes ``bad[0]``: a zero inside the nest next to
    the sum would make memlet propagation give the nest's border memlet the sum's WCR, and the zero an update."""

    def check(bad: dace.int64[1], blk: btype[degree, blocks, nproma], idx: itype[degree, blocks, nproma]):
        for b, p in dace.map[0:blocks, 0:nproma]:
            miss = 0
            for k in range(degree):
                fb = blk[k, b, p]
                fp = idx[k, b, p]
                if fb < 0 or fb >= blocks or fp < 0 or fp >= nproma:
                    miss = miss + 1
                else:
                    there = 0
                    back = 0
                    for m in range(degree):
                        if blk[m, b, p] == fb and idx[m, b, p] == fp:
                            there = there + 1
                        if blk[m, fb, fp] == b and idx[m, fb, fp] == p:
                            back = back + 1
                    if there != back:
                        miss = miss + 1
            bad[0] += miss

    return dace.program(check).to_sdfg(simplify=True)


def flat_check_sdfg(degree, count, itype: dtypes.typeclass) -> SDFG:
    """:func:`blocked_check_sdfg` of a table over one entity coordinate."""

    def check(bad: dace.int64[1], idx: itype[degree, count]):
        for e in dace.map[0:count]:
            miss = 0
            for k in range(degree):
                f = idx[k, e]
                if f < 0 or f >= count:
                    miss = miss + 1
                else:
                    there = 0
                    back = 0
                    for m in range(degree):
                        if idx[m, e] == f:
                            there = there + 1
                        if idx[m, f] == e:
                            back = back + 1
                    if there != back:
                        miss = miss + 1
            bad[0] += miss

    return dace.program(check).to_sdfg(simplify=True)


def nest(state: SDFGState, inner: SDFG, inputs: dict[str, str], outputs: dict[str, str]) -> None:
    """Call ``inner`` in ``state``, each connector bound to ``array[subset]``."""
    node = state.add_nested_sdfg(inner, dict.fromkeys(inputs), dict.fromkeys(outputs))
    for conn, bind in inputs.items():
        state.add_edge(state.add_read(bind.split("[")[0]), None, node, conn, Memlet(bind))
    for conn, bind in outputs.items():
        state.add_edge(node, conn, state.add_write(bind.split("[")[0]), None, Memlet(bind))


def symmetry_guard(match: AdjacencyScatter) -> tuple[str, LoopRegion]:
    """The condition that the tables are a symmetric adjacency, and the outermost loop around the scatter that keeps
    the tables and their extents, before which it is computed once."""
    sdfg = match.state.sdfg
    shape = sdfg.arrays[match.tables[-1]].shape
    bounds = symbolic.free_symbol_names(list(shape))
    hosts = [pointer_check_host(match.slot, table, bounds) for table in match.tables]
    host = match.slot
    while host not in hosts:
        host = host.parent_graph
    region: ControlFlowRegion = host.parent_graph
    count = sdfg.find_new_symbol(f"{match.tables[-1]}_asymmetric")
    sdfg.add_symbol(count, dtypes.int64)
    total = sdfg.add_array(f"{count}_total", [1], dtypes.int64, transient=True, find_new_name=True)[0]
    state = region.add_state_before(
        host, f"{count}_check", is_start_block=region.start_block is host, assignments={count: f"{total}[0]"}
    )
    span = ", ".join(f"0:{symbolic.symstr(s)}" for s in shape)
    tables = {name: f"{table}[{span}]" for name, table in zip(("blk", "idx")[-len(match.tables) :], match.tables)}
    types = [sdfg.arrays[t].dtype for t in match.tables]
    inner = blocked_check_sdfg(*shape, *types) if len(match.tables) == 2 else flat_check_sdfg(*shape, *types)
    for entry in [n for n, parent in inner.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]:
        entry.specialization_hint = (
            f"runtime check: one pass over the neighbour tables {', '.join(match.tables)} (O(entities * degree^2)) "
            f"counts the slots out of range or listed a different number of times in the two directions into {count}"
        )
    zero = region.add_state_before(state, f"{count}_zero", is_start_block=region.start_block is state)
    seed = zero.add_tasklet("zero", {}, {f"{count}_seed"}, f"{count}_seed = 0")
    zero.add_edge(seed, f"{count}_seed", zero.add_write(total), None, Memlet(f"{total}[0]"))
    nest(state, inner, tables, {"bad": f"{total}[0]"})
    return f"{count} == 0", host


class SymmetricScatterToGather(ppl.Pass):
    """Rewrite the accumulating scatters through symmetric neighbour tables into gathers (module doc)."""

    CATEGORY: str = "Optimization Preparation"

    def __init__(self, guards: bool = True, assume: bool = False) -> None:
        super().__init__()
        self.guards = guards
        self.assume = assume

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results) -> int | None:
        """Rewrite each declared match; version each undeclared one on :func:`symmetry_guard` when guards are on.

        :returns: The number of scatters rewritten or versioned, or None if none.
        """
        done = 0
        for sd in sdfg.all_sdfgs_recursive():
            for state in list(sd.states()):
                if not attached(state, sd):
                    continue
                match = adjacency_scatter(state, 2) or adjacency_scatter(state, 1)
                if match is None or (not declared(sd, match.tables) and not self.guards):
                    continue
                provenance = "declared" if declared(sd, match.tables) else "guarded"
                hint = HINT.format(
                    provenance=provenance, tables=", ".join(match.tables), target=match.target[1].data.data
                )
                if provenance == "declared":
                    swap(match)
                    match.entity[0].specialization_hint = hint
                    done += 1
                    continue
                condition, host = symmetry_guard(match)

                def rewrite(
                    par_loop: LoopRegion,
                    par_region: ControlFlowRegion,
                    owner: SDFG,
                    tables: list[str] = match.tables,
                    hint: str = hint,
                ) -> None:
                    found = [adjacency_scatter(s, len(tables)) for s in list(par_loop.states())]
                    found = [m for m in found if m is not None and m.tables == tables]
                    if not found:
                        raise ValueError(f"{par_loop.label}: the copy lost its neighbour scatter")
                    for copy in found:
                        swap(copy)
                        copy.entity[0].specialization_hint = hint

                specialize_loop_under_condition(host, condition, rewrite, sd, assume=self.assume, pin=False)
                done += 1
        return done or None


__all__ = ["SymmetricScatterToGather", "adjacency_scatter", "symmetry_guard"]
