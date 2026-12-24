# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Turn a map over columns that folds each column down its rows into a loop over rows around a map over columns.

``map j: { init(j); for r: fold(j, A[r, j]) }`` walks ``A`` down one column per iteration of ``j``: consecutive loads
of the fold lie a row apart, one cache line each. Viterbi's column argmax (``K = 8192``) spent 31.9 s against numba's
2.1 s there. The pass expands the values the fold carries from row to row into one element per column, gives the
init a map of its own, and moves the row loop outside the map
(:class:`~dace.transformation.interstate.map_loop_interchange.MapLoopInterchange`)::

    map j: init(j)                       # the carried values, one per column: c[j]
    for r: map j: fold(j, A[r, j])       # rows outside, the contiguous column axis inside

:class:`~dace.transformation.passes.cpu_specialization.strip_mine_interchange.StripMineInterchange` then tiles ``j``
and moves the tiles outside ``r``: each thread folds a block of columns down every row, one row segment at a time
(viterbi 31.9 s -> 5.0 s). Work in the map apart from the fold (viterbi's ``V`` update) splits off first
(:class:`~dace.transformation.dataflow.map_fission.MapFission`).

A carrier that ends up holding its column's maximum -- seeded from row 0, every later row read once, updated only by
a max guard -- also answers a max reduction over axis 0 of the same array right after the loop, which would read
every row again: the reduction becomes a copy of the carrier (:func:`share_maximum`).

Legal because the iterations of a map are independent: each column still runs its init and then its rows in order,
and the expanded carrier gives each column the copy it had. CPU only, and only where the fold reads an array whose
unit stride is the map's axis while the rows lie wider apart.
"""

import ast
import copy
from typing import Any

import sympy

from dace import SDFG, data, dtypes, properties, subsets, symbolic
from dace.frontend.operations import detect_reduction_type
from dace.libraries.standard.nodes.reduce import Reduce
from dace.memlet import Memlet
from dace.sdfg import dealias, nodes, propagation
from dace.sdfg import utils as sdutil
from dace.sdfg.state import BreakBlock, ConditionalBlock, ContinueBlock, LoopRegion, ReturnBlock, SDFGState, is_written
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow.map_fission import MapFission
from dace.transformation.interstate import map_loop_interchange as mli
from dace.transformation.interstate.loop_peeling import propagate_memlets_of_states
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.analysis.loop_analysis import upward_exposed_reads
from dace.transformation.passes.canonicalize.guard_values import guard_source


def loop_states(loop: LoopRegion) -> list[SDFGState]:
    return [b for b in loop.all_control_flow_blocks() if isinstance(b, SDFGState)]


def code_names(loop: LoopRegion) -> set[str]:
    """The names the loop's conditions, assignments and headers read."""
    names: set[str] = set()
    for edge in loop.all_interstate_edges():
        names |= set(edge.data.free_symbols)
    for region in [loop, *loop.all_control_flow_regions()]:
        for code in region.get_meta_codeblocks():
            names |= {str(s) for s in code.get_free_symbols()}
    return names


def walks_columns(body: SDFG, loop: LoopRegion, param: str) -> bool:
    """Whether the fold reads a container at unit stride in ``param`` and a wider stride in the loop variable."""
    for state in loop_states(loop):
        for edge in state.edges():
            if edge.data.is_empty():
                continue
            # A copy names one end in ``data``; the subset of each access node end is read off that end
            ends = (
                (edge.src, edge.data.get_src_subset(edge, state)),
                (edge.dst, edge.data.get_dst_subset(edge, state)),
            )
            for node, subset in ends:
                if not isinstance(node, nodes.AccessNode) or subset is None or body.arrays[node.data].transient:
                    continue
                strides = body.arrays[node.data].strides
                offset = sympy.expand(sum(b * s for b, s in zip(subset.min_element(), strides)))
                names = {str(s): s for s in offset.free_symbols}
                if param in names and loop.loop_variable in names:
                    if offset.coeff(names[param]) == 1 and offset.coeff(names[loop.loop_variable]) not in (0, 1):
                        return True
    return False


def carriers(body: SDFG, init: SDFGState, loop: LoopRegion) -> list[str] | None:
    """The transients that carry a value into or along the loop, or ``None`` when one is not a scalar."""
    states = loop_states(loop)
    read_by_code = code_names(loop)
    found: list[str] = []
    for name, desc in body.arrays.items():
        if not desc.transient:
            continue
        users = [s for s in states if any(n.data == name for n in s.data_nodes())]
        in_loop = bool(users) or name in read_by_code
        from_init = in_loop and any(n.data == name for n in init.data_nodes())
        along = len(users) > 1 or (len(users) == 1 and name in upward_exposed_reads(users[0]))
        if from_init or along:
            if desc.total_size != 1:
                return None
            found.append(name)
    return found


def carries_symbol(loop: LoopRegion) -> bool:
    assigned = {name for edge in loop.all_interstate_edges() for name in edge.data.assignments}
    return any(
        mli.free_names(rhs) & assigned for edge in loop.all_interstate_edges() for rhs in edge.data.assignments.values()
    )


def split_body(body: SDFG) -> tuple[SDFGState, LoopRegion] | None:
    """``(init, loop)`` of a body that is one state followed by one loop, or ``None``."""
    blocks = body.nodes()
    if len(blocks) != 2 or len(body.edges()) != 1:
        return None
    edge = body.edges()[0]
    if not isinstance(edge.src, SDFGState) or not isinstance(edge.dst, LoopRegion):
        return None
    if not edge.data.is_unconditional() or edge.data.assignments:
        return None
    return edge.src, edge.dst


#: Guards ``if x OP c: c = x`` that keep the column's largest element in ``c``; a NaN-propagating spelling too.
MAX_GUARDS = ("{x} > {c}", "({x} != {x}) or ({x} > {c})", "({c} == {c}) and (({x} != {x}) or ({x} > {c}))")


class UnresolvedGuard(Exception):
    """A name of the guard condition has no single definition on the edge into the guard."""


def guard_expression(condition: Any, guard: ConditionalBlock, loop: LoopRegion) -> ast.AST | None:
    """``condition`` with its guard scalars and the names assigned on the edges into ``guard`` resolved, or ``None``
    when a name it reads is assigned more than once in ``loop`` or off those edges (the value at the guard is then not
    that assignment)."""
    assigned: dict[str, list[tuple[str, bool]]] = {}
    into = loop.in_edges(guard)
    for edge in loop.all_interstate_edges():
        for lhs, rhs in edge.data.assignments.items():
            assigned.setdefault(lhs, []).append((rhs, edge in into))

    def expand(node: ast.AST, seen: frozenset[str]) -> ast.AST:
        if isinstance(node, ast.Name) and node.id in assigned and node.id not in seen:
            if len(assigned[node.id]) != 1 or not assigned[node.id][0][1]:
                raise UnresolvedGuard(node.id)
            return expand(ast.parse(assigned[node.id][0][0], mode="eval").body, seen | {node.id})
        if isinstance(node, ast.Name) and node.id not in seen:
            source = guard_source(loop.sdfg, node.id, guard)
            if source is not None:
                return expand(ast.parse(source, mode="eval").body, seen | {node.id})
        for field, value in ast.iter_fields(node):
            if isinstance(value, list):
                setattr(node, field, [expand(v, seen) if isinstance(v, ast.AST) else v for v in value])
            elif isinstance(value, ast.AST):
                setattr(node, field, expand(value, seen))
        return node

    try:
        return expand(ast.parse(condition.as_string, mode="eval").body, frozenset())
    except UnresolvedGuard:
        return None


def element(subset: subsets.Range | None) -> list | None:
    """The indices of a one-element subset, or ``None``."""
    if subset is None or any(size != 1 for size in subset.size()):
        return None
    return list(subset.min_element())


def copies_into(state: SDFGState, name: str) -> list[tuple[str, list]]:
    """``(source, indices)`` of every copy of one element of a container into ``name`` in ``state``."""
    found = []
    for edge in state.edges():
        if isinstance(edge.dst, nodes.AccessNode) and edge.dst.data == name:
            indices = element(edge.data.get_src_subset(edge, state)) if isinstance(edge.src, nodes.AccessNode) else None
            found.append((edge.src.data if indices is not None else "", indices))
    return found


def column_maximum(body: SDFG, init: SDFGState, loop: LoopRegion, carrier: str, param: str) -> str | None:
    """The container whose column maximum ``carrier`` ends up holding, or ``None``.

    ``carrier`` starts at row 0 of the column, the loop reads every later row once, and the only update is a max guard
    of that row's element: ``c = A[0, j]; for r: x = A[r + d, j]; if x > c: c = A[r + d, j]``.
    """
    seed = copies_into(init, carrier)
    if len(seed) != 1 or seed[0][1] is None or len(seed[0][1]) != 2:
        return None
    source, (row0, col) = seed[0]
    if (
        source not in body.arrays
        or body.arrays[source].transient
        or not symbolic.provably_equal(row0, 0)
        or not symbolic.provably_equal(col, param)
    ):
        return None
    writes = [(state, w) for state in loop_states(loop) for w in copies_into(state, carrier)]
    if len(writes) != 1 or writes[0][1][0] != source:
        return None
    state, (row, col) = writes[0][0], writes[0][1][1]
    var = loop.loop_variable
    offset = symbolic.simplify(symbolic.pystr_to_symbolic(row) - symbolic.pystr_to_symbolic(var))
    if not symbolic.provably_equal(col, param) or var in {str(s) for s in offset.free_symbols}:
        return None
    # The rows the fold reads are 1 .. R-1
    start, end = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop)
    if start is None or end is None or loop_analysis.get_loop_stride(loop) != 1:
        return None
    if not symbolic.provably_equal(start + offset, 1) or not symbolic.provably_equal(
        end + offset, body.arrays[source].shape[0] - 1
    ):
        return None
    branch = state.parent_graph
    guard = branch.parent_graph
    if not isinstance(guard, ConditionalBlock) or guard.parent_graph is not loop or len(guard.branches) != 1:
        return None
    condition = guard.branches[0][0]
    if condition is None:
        return None
    resolved = guard_expression(condition, guard, loop)
    if resolved is None:
        return None
    tested = {ast.unparse(read) for read in ast.walk(resolved) if isinstance(read, ast.Subscript)}
    if len(tested) != 1:
        return None
    (element_read,) = tested
    read = symbolic.pystr_to_symbolic(element_read)
    if str(read.args[0]) != source or not all(
        symbolic.provably_equal(a, b) for a, b in zip(read.args[1:], [row, col], strict=True)
    ):
        return None
    spelled = ast.dump(resolved)
    guards = (ast.parse(g.format(x=element_read, c=carrier), mode="eval").body for g in MAX_GUARDS)
    return source if any(spelled == ast.dump(g) for g in guards) else None


def outer_name(state: SDFGState, entry: nodes.MapEntry, nsdfg: nodes.NestedSDFG, connector: str) -> str | None:
    for edge in state.out_edges(entry):
        if edge.dst is nsdfg and edge.dst_conn == connector:
            return state.memlet_path(edge)[0].src.data
    return None


def share_maximum(state: SDFGState, column: str, source: str) -> bool:
    """Replace a ``Reduce`` max over axis 0 of ``source`` in ``state`` with a copy of ``column``, which holds it.

    Equal under the stage's floating-point assumptions: no NaN, so the fold's guard and the reduction keep the same
    largest element of every column.
    """
    sdfg = state.sdfg
    for node in state.nodes():
        if not isinstance(node, Reduce) or detect_reduction_type(node.wcr) != dtypes.ReductionType.Max:
            continue
        if node.axes is None or list(node.axes) != [0]:
            continue
        src, dst = node.input_edge(state), node.output_edge(state)
        if not isinstance(src.src, nodes.AccessNode) or src.src.data != source or state.in_degree(src.src) != 0:
            continue
        if not isinstance(dst.dst, nodes.AccessNode) or src.data.subset != subsets.Range.from_array(
            sdfg.arrays[source]
        ):
            continue
        out_desc = sdfg.arrays[dst.dst.data]
        if dst.data.subset != subsets.Range.from_array(out_desc) or out_desc.shape != sdfg.arrays[column].shape:
            continue
        if any(isinstance(n, nodes.AccessNode) and n.data == column and is_written(state, n) for n in state.nodes()):
            continue
        reader = src.src
        before, after = state.ordering_neighbors(node)
        state.remove_node(node)
        if state.degree(reader) == 0:
            state.remove_node(reader)
        copy_memlet = Memlet.from_array(column, sdfg.arrays[column])
        copy_memlet.other_subset = subsets.Range.from_array(out_desc)
        copied = state.add_read(column)
        state.add_edge(copied, None, dst.dst, None, copy_memlet)
        state.carry_order(before, after, [copied], [dst.dst])
        return True
    return False


class Match:
    """A map over columns, its nested SDFG and the init and fold the nested SDFG splits into."""

    def __init__(
        self,
        state: SDFGState,
        entry: nodes.MapEntry,
        nsdfg: nodes.NestedSDFG,
        init: SDFGState,
        loop: LoopRegion,
        carried: list[str],
        maxima: dict[str, str],
    ) -> None:
        self.state, self.entry, self.nsdfg, self.init, self.loop, self.carried = (
            state,
            entry,
            nsdfg,
            init,
            loop,
            carried,
        )
        #: carrier -> the outer container whose column maximum it holds once the loop ends
        self.maxima = maxima


def match(state: SDFGState, entry: nodes.MapEntry) -> Match | None:
    """The map ``entry`` as a column fold the pass can interchange, or ``None``."""
    if len(entry.map.params) != 1:  # shortcut: one map axis; expand along several when a kernel needs it
        return None
    if entry.map.range[0][2] != 1:
        return None
    inner = [n for n in state.scope_children()[entry] if not isinstance(n, nodes.MapExit)]
    folds = [n for n in inner if isinstance(n, nodes.NestedSDFG)]
    if len(folds) != 1:
        return None
    nsdfg = folds[0]
    exit_node = state.exit_node(entry)
    # Other work in the map splits off into maps of its own first, which needs it apart from the fold
    if len(inner) > 1:
        apart = all(e.src is entry for e in state.in_edges(nsdfg)) and all(
            e.dst is exit_node for e in state.out_edges(nsdfg)
        )
        if not apart or not MapFission.can_be_applied_to(state.sdfg, map_entry=entry):
            return None
    param = entry.map.params[0]
    if str(nsdfg.symbol_mapping.get(param)) != param:
        return None
    parts = split_body(nsdfg.sdfg)
    if parts is None:
        return None
    init, loop = parts
    if any(not isinstance(e.src, nodes.AccessNode) for e in state.in_edges(entry)) or any(
        not isinstance(e.dst, nodes.AccessNode) for e in state.out_edges(exit_node)
    ):
        return None
    if any(isinstance(b, (BreakBlock, ContinueBlock, ReturnBlock)) for b in loop.all_control_flow_blocks()):
        return None
    if loop.loop_variable in state.sdfg.symbols or loop.loop_variable in state.sdfg.arrays:
        return None
    statements = [c for c in (loop.init_statement, loop.loop_condition, loop.update_statement) if c is not None]
    bounds = {str(s) for code in statements for s in code.get_free_symbols()} - {loop.loop_variable}
    if any(n == param or n in nsdfg.sdfg.arrays or str(nsdfg.symbol_mapping.get(n)) != n for n in bounds):
        return None
    if carries_symbol(loop) or not walks_columns(nsdfg.sdfg, loop, param):
        return None
    carried = carriers(nsdfg.sdfg, init, loop)
    if carried is None:
        return None
    maxima: dict[str, str] = {}
    for name in carried:
        source = column_maximum(nsdfg.sdfg, init, loop, name, param)
        columns = subsets.Range([(0, nsdfg.sdfg.arrays[source].shape[1] - 1, 1)]) if source is not None else None
        if source is not None and entry.map.range == columns and (outer := outer_name(state, entry, nsdfg, source)):
            maxima[name] = outer
    return Match(state, entry, nsdfg, init, loop, carried, maxima)


def used_by(state: SDFGState | None, loop: LoopRegion | None) -> set[str]:
    names = {n.data for n in state.data_nodes()} if state is not None else set()
    if loop is not None:
        names |= {n.data for s in loop_states(loop) for n in s.data_nodes()} | code_names(loop)
    return names


def drop_unused(body: SDFG, keep: set[str]) -> None:
    for name in [n for n, d in body.arrays.items() if not d.transient and n not in keep]:
        body.remove_data(name, validate=False)


def interchange(m: Match) -> list[SDFGState]:
    """Rewrite one match in place (module docstring); returns the states whose memlets are left to propagate."""
    nsdfg = m.nsdfg
    entry = m.entry
    if len(m.state.scope_children()[entry]) > 2:
        MapFission.apply_to(m.state.sdfg, map_entry=entry, annotate=False)
        # The init copies the memlets into the fold's nested SDFG, which propagation sets
        propagation.propagate_memlets_state(m.state.sdfg, m.state)
        entry = m.state.entry_node(nsdfg)
    state = mli.isolate_map(m.state, entry)
    outer = state.sdfg
    exit_node = state.exit_node(entry)
    param = entry.map.params[0]
    begin = entry.map.range[0][0]
    position = symbolic.pystr_to_symbolic(param) - begin
    expanded: dict[str, str] = {}
    for name in m.carried:
        desc = nsdfg.sdfg.arrays[name]
        expanded[name] = outer.add_transient(
            f"{name}_columns", [entry.map.range.num_elements()], desc.dtype, find_new_name=True
        )[0]
        # A one-element window of the column array, which widening restates as the whole array
        nsdfg.sdfg.arrays[name] = data.Array(desc.dtype, [1])

    def column(name: str) -> Memlet:
        return Memlet(data=expanded[name], subset=subsets.Range([(position, position, 1)]))

    def whole(name: str) -> Memlet:
        return Memlet.from_array(expanded[name], outer.arrays[expanded[name]])

    def carry_out(st: SDFGState, node: nodes.NestedSDFG, scope_exit: nodes.MapExit, name: str) -> None:
        # By hand, not ``add_memlet_path``: propagation refuses the scalar connector widening restates afterwards
        conn = scope_exit.next_connector(expanded[name])
        scope_exit.add_in_connector(f"IN_{conn}")
        scope_exit.add_out_connector(f"OUT_{conn}")
        st.add_edge(node, name, scope_exit, f"IN_{conn}", column(name))
        st.add_edge(scope_exit, f"OUT_{conn}", st.add_write(expanded[name]), None, whole(name))

    def carry_in(st: SDFGState, node: nodes.NestedSDFG, scope_entry: nodes.MapEntry, name: str) -> None:
        conn = scope_entry.next_connector(expanded[name])
        scope_entry.add_in_connector(f"IN_{conn}")
        scope_entry.add_out_connector(f"OUT_{conn}")
        st.add_edge(st.add_read(expanded[name]), None, scope_entry, f"IN_{conn}", whole(name))
        st.add_edge(scope_entry, f"OUT_{conn}", node, name, column(name))

    # The init runs in a map of its own, in a state before the fold's.
    init_body = copy.deepcopy(nsdfg.sdfg)
    init_body.remove_node(next(b for b in init_body.nodes() if isinstance(b, LoopRegion)))
    init_used = used_by(m.init, None)
    drop_unused(init_body, init_used | set(m.carried))
    init_state = state.parent_graph.add_state_before(state, f"{state.label}_init")
    ins = {c: None for c in nsdfg.in_connectors if c in init_used}
    init_written = {n.data for n in m.init.data_nodes() if is_written(m.init, n)}
    outs = {c: None for c in nsdfg.out_connectors if c in init_written}
    outs.update(dict.fromkeys(m.carried))
    init_node = init_state.add_nested_sdfg(init_body, ins, outs, symbol_mapping=dict(nsdfg.symbol_mapping))
    init_map = nodes.Map(f"{entry.map.label}_init", [param], copy.deepcopy(entry.map.range))
    init_entry, init_exit = nodes.MapEntry(init_map), nodes.MapExit(init_map)
    for edge in state.out_edges(entry):
        if edge.dst is nsdfg and edge.dst_conn in ins:
            source = state.memlet_path(edge)[0].src
            init_state.add_memlet_path(
                init_state.add_read(source.data),
                init_entry,
                init_node,
                memlet=copy.deepcopy(edge.data),
                dst_conn=edge.dst_conn,
            )
    for edge in state.in_edges(exit_node):
        if edge.src is nsdfg and edge.src_conn in outs:
            sink = state.memlet_path(edge)[-1].dst
            init_state.add_memlet_path(
                init_node,
                init_exit,
                init_state.add_write(sink.data),
                memlet=copy.deepcopy(edge.data),
                src_conn=edge.src_conn,
            )
    for name in m.carried:
        carry_out(init_state, init_node, init_exit, name)
    if not ins:
        init_state.add_nedge(init_entry, init_node, Memlet())

    # The fold keeps the loop and reads and writes the carried values of its column.
    nsdfg.sdfg.remove_node(m.init)
    fold_used = used_by(None, m.loop)
    for edge in list(state.out_edges(entry)) + list(state.in_edges(exit_node)):
        conn = edge.dst_conn if edge.dst is nsdfg else edge.src_conn
        if (edge.dst is nsdfg or edge.src is nsdfg) and conn not in fold_used:
            sdutil.remove_edge_and_dangling_path(state, edge)
            if edge.dst is nsdfg:
                nsdfg.remove_in_connector(conn)
            else:
                nsdfg.remove_out_connector(conn)
    drop_unused(nsdfg.sdfg, fold_used | set(m.carried))
    fold_written = {n.data for st in loop_states(m.loop) for n in st.data_nodes() if is_written(st, n)}
    for name in m.carried:
        nsdfg.add_in_connector(name)
        carry_in(state, nsdfg, entry, name)
        # A carried value the fold only reads (a guard's operand the init loaded) is not written back
        if name in fold_written:
            nsdfg.add_out_connector(name, force=True)
            carry_out(state, nsdfg, exit_node, name)

    # Each carried value is now an element of its column array: restate the scalar connectors as the arrays.
    dealias.widen_windowed_connectors(init_body)
    dealias.widen_windowed_connectors(nsdfg.sdfg)
    mli.MapLoopInterchange.apply_to(outer, map_entry=entry, nested_sdfg=nsdfg, annotate=False)
    # A max reduction of the same columns right after the loop reads them all again: it takes the fold's value
    after = [e.dst for e in m.loop.parent_graph.out_edges(m.loop)]
    if len(after) == 1 and isinstance(after[0], SDFGState):
        for name, source in m.maxima.items():
            share_maximum(after[0], expanded[name], source)
    return [init_state, state]


@properties.make_properties
class InterchangeColumnFolds(ppl.Pass):
    """Move the row loop of a column fold outside its map over columns (module docstring)."""

    CATEGORY: str = "CPU Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> set:
        return set()

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Interchange every column fold; returns how many, or ``None``."""
        applied = 0
        changed: list[SDFGState] = []
        # One at a time: a rewrite splits its state, which stales the other matches found with it
        while (m := self.first_match(sdfg)) is not None:
            changed += interchange(m)
            applied += 1
        # Matching reads only the folds' nested bodies: the rewritten states propagate once, after the last
        propagate_memlets_of_states(changed)
        return applied or None

    @staticmethod
    def first_match(sdfg: SDFG) -> Match | None:
        for sd in sdfg.all_sdfgs_recursive():
            for state in sd.states():
                for node in state.nodes():
                    if isinstance(node, nodes.MapEntry) and state.entry_node(node) is None:
                        if (m := match(state, node)) is not None:
                            return m
        return None
