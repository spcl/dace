# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Real and conjugate-symmetric FFT inputs, read from the HERMITIAN premise by the FFT lowering.

A complex FFT of an input whose elements are all real is the real-to-complex transform, mirrored; a complex inverse
FFT of a conjugate-symmetric input (``X[-k] = conj X[k]``) is the complex-to-real transform of its half spectrum.
Either halves the transform (:func:`dace.libraries.fft.nodes.fft.symmetric_fft_sdfg`). The lowering proves the two
input properties with a greatest fixpoint over the containers of the top-level SDFG, flow-insensitive: a property of a
container holds if every write to it establishes the property from the properties of what it reads.

- **Real** (``R``): real types are; a tasklet of ``+ - * /``, ``conj`` and casts keeps it; an FFT of a
  conjugate-symmetric input and an inverse FFT of one are real.
- **Conjugate-symmetric on grid G** (``H``): a container of ``prod(G)`` elements read in C order as ``G``. An
  elementwise map over the whole container of ``H`` operands and real scalars keeps it; so does a whole copy; an FFT
  or inverse FFT of a real input gives it. A zero fill followed by the mirror scatter ``A[plus] = v``,
  ``A[minus] = conj(v)`` gives it under the premise that ``minus`` is ``-plus`` on G and ``v`` is real where the two
  meet (:attr:`~dace.symbolic_facts.FactKind.HERMITIAN`, QE's gamma-only ``psi``, ``nl``, ``nlm``).

The premise is Declared (``PremiseKind.HERMITIAN``) or, with guards on, Guarded: an O(n) check at entry sets a
symbol, and each rewritten FFT runs the real transform while it is 0, the complex one otherwise
(``FourierTransform.premise_guard``). The nodes keep the premise and its
provenance (``FourierTransform.premise``).

``mark_hermitian_inputs`` proves and marks on the flat, ingest-normalized SDFG (the proof reads every write, so it
needs the pre-nesting form: marking the frontend-fresh graph finds nothing, and a nested one sees only its own
states). The canonicalize ingest hook (:class:`MarkHermitianInputs`) runs it there; the vendor expansion runs
:func:`ensure_hermitian_marks`, which marks SDFGs that reach expansion without canonicalize and skips the solved
ones. Either way the lowering, not a canonicalize pass, owns the reading.
"""

import ast
import copy
import functools
import operator
import re
from collections.abc import Iterator
from typing import Any, NamedTuple

import dace
from dace import SDFG, Memlet, data, dtypes, graphlib, symbolic
from dace.libraries.fft.nodes import FFT, IFFT
from dace.sdfg import nodes
from dace.sdfg.state import ControlFlowRegion, SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation

#: Calls a real or conjugate-symmetric operand passes through unchanged in kind.
KEEPING_CALLS = frozenset({"conj", "complex64", "complex128", "float32", "float64", "int32", "int64"})
KEEPING_OPERATORS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub, ast.UAdd)


class Premise(NamedTuple):
    """``minus`` is ``-plus`` on ``grid``, and ``values`` (``None``: a real operand) is real where they meet."""

    values: str | None
    plus: str
    minus: str
    grid: tuple[Any, ...]


class Scatter(NamedTuple):
    """A map storing ``value`` (``(conj, container, subset)`` over the canonical index ``__k``) at ``index[__k]``."""

    exit: nodes.MapExit
    index: str
    value: tuple[bool, str, str] | None


class Lattice:
    """The greatest fixpoint of ``R`` and ``H`` over the containers of one SDFG."""

    def __init__(self, sdfg: SDFG, declared: list[Premise]) -> None:
        self.sdfg = sdfg
        self.declared = declared
        self.used: dict[Premise, str] = {}
        self.writes: dict[str, list[tuple[SDFGState, Any]]] = {}
        self.written: set[str] = set()
        for state in sdfg.states():
            for node in state.data_nodes():
                for edge in state.in_edges(node):
                    if not edge.data.is_empty():
                        self.writes.setdefault(node.data, []).append((state, edge))
                        self.written.add(node.data)
        # Only transients: an argument's contents come from the caller
        self.real: set[str] = {n for n, d in sdfg.arrays.items() if d.transient and d.dtype.is_complex()}
        self.symmetric: set[tuple[str, tuple[Any, ...]]] = set()

    def is_real(self, name: str) -> bool:
        return not self.sdfg.arrays[name].dtype.is_complex() or name in self.real

    def solve(self, grids: list[tuple[Any, ...]]) -> None:
        self.symmetric = {
            (name, grid)
            for grid in grids
            for name, desc in self.sdfg.arrays.items()
            if desc.transient and c_order(desc)
        }
        changed = True
        while changed:
            changed = False
            for name in list(self.real):
                if not all(self.write_keeps_real(state, edge) for state, edge in self.writes.get(name, [])):
                    self.real.discard(name)
                    changed = True
            for name, grid in list(self.symmetric):
                if not self.writes_keep_symmetric(name, grid):
                    self.symmetric.discard((name, grid))
                    changed = True
        # The premises the surviving facts rest on, recorded in a final pass
        self.used = {}
        for name, grid in self.symmetric:
            self.writes_keep_symmetric(name, grid, record=True)

    # Real values

    def write_keeps_real(self, state: SDFGState, edge: Any) -> bool:
        src = edge.src
        if isinstance(src, nodes.AccessNode):
            return self.is_real(src.data)
        if isinstance(src, (FFT, IFFT)):
            source = input_of(state, src)
            return source is not None and self.symmetric_input(src, source)
        tasklet = producing_tasklet(state, edge)
        if tasklet is None:
            return False
        return keeps_kind(tasklet.code.code) and all(
            self.is_real(e.data.data) for e in state.in_edges(tasklet) if not e.data.is_empty()
        )

    # Conjugate symmetry

    def writes_keep_symmetric(self, name: str, grid: tuple[Any, ...], record: bool = False) -> bool:
        by_state: dict[SDFGState, list[Any]] = {}
        for state, edge in self.writes.get(name, []):
            by_state.setdefault(state, []).append(edge)
        for state, edges in by_state.items():
            plain = [e for e in edges if self.write_keeps_symmetric(state, e, name, grid)]
            if len(plain) != len(edges) and not self.mirror_group(state, edges, name, grid, record):
                return False
        return True

    def write_keeps_symmetric(self, state: SDFGState, edge: Any, name: str, grid: tuple[Any, ...]) -> bool:
        src = edge.src
        if isinstance(src, nodes.AccessNode):
            return whole(self.sdfg, edge) and (src.data, grid) in self.symmetric
        if isinstance(src, (FFT, IFFT)):
            source = input_of(state, src)
            return (
                source is not None
                and src.axes is None
                and not src.half_spectrum
                and same_shape(self.sdfg.arrays[source.data].shape, grid)
                and self.is_real(source.data)
            )
        tasklet = producing_tasklet(state, edge)
        if tasklet is None or not keeps_kind(tasklet.code.code):
            return False
        entry = state.entry_node(tasklet)
        params = [] if entry is None else list(entry.map.params)
        # The write itself: the tasklet may have other outputs, and edges that only order it
        if not covers(self.sdfg.arrays[name], state.memlet_path(edge)[0].data, params, entry):
            return False
        for e in state.in_edges(tasklet):
            if e.data.is_empty():
                continue
            if e.data.subset is None:
                return False
            if e.data.volume == 1 and not set(params) & {str(s) for s in e.data.subset.free_symbols}:
                if not self.is_real(e.data.data):
                    return False
            elif not (
                identity(e.data, params)
                and same_shape(self.sdfg.arrays[e.data.data].shape, self.sdfg.arrays[name].shape)
                and (e.data.data, grid) in self.symmetric
            ):
                return False
        return True

    def mirror_group(self, state: SDFGState, edges: list[Any], name: str, grid: tuple[Any, ...], record: bool) -> bool:
        """``edges`` (every write to ``name`` in ``state``) are a whole fill of a real constant, then the stores of a
        value through ``plus`` and of its conjugate through ``minus``, read only after both, under a premise."""
        fills = [e for e in edges if self.write_keeps_symmetric(state, e, name, grid) and constant_fill(state, e)]
        scatters = [scatter_of(state, e) for e in edges if e not in fills]
        if len(fills) != 1 or len(edges) != 3 or any(s is None for s in scatters):
            return False
        first, second = scatters
        if first.value is None or second.value is None or not before(state, fills[0].src, first, second, name):
            return False
        for plus, minus in ((first, second), (second, first)):
            premise = self.premise_for(state, plus, minus, grid)
            if premise is not None:
                if record:
                    self.used[premise] = "Declared" if premise in self.declared else "Guarded"
                return True
        return False

    def premise_for(self, state: SDFGState, plus: Scatter, minus: Scatter, grid: tuple[Any, ...]) -> Premise | None:
        (conj_p, leaf_p, at_p), (conj_m, leaf_m) = plus.value, minus.value[:2]
        if leaf_p != leaf_m or at_p != minus.value[2] or not self.ready(state, leaf_p, (plus, minus)):
            return None
        real = not self.sdfg.arrays[leaf_p].dtype.is_complex()
        if not real and conj_p == conj_m:
            return None
        # The value at a point where plus and minus meet must be real: a real operand, or the premise's own values
        values = None if real else leaf_p
        if values is not None and not at_p.endswith("__k"):
            return None
        for premise in self.declared:
            if (premise.plus, premise.minus) == (plus.index, minus.index) and same_shape(premise.grid, grid):
                if values is None or premise.values == values:
                    return premise
        inputs = [plus.index, minus.index] + ([values] if values else [])
        if any(self.sdfg.arrays[n].transient or n in self.written for n in inputs):
            return None
        return Premise(values, plus.index, minus.index, tuple(grid))

    def ready(self, state: SDFGState, name: str, scatters: tuple[Scatter, Scatter]) -> bool:
        """Whether every write of ``name`` in ``state`` runs before both scatters read it."""
        own = [e for s, e in self.writes.get(name, []) if s is state]
        return all(graphlib.has_path(state.nx, e.dst, state.entry_node(s.exit)) for e in own for s in scatters)

    def symmetric_input(self, fft: nodes.LibraryNode, source: nodes.AccessNode) -> bool:
        shape = tuple(self.sdfg.arrays[source.data].shape)
        return fft.axes is None and not fft.half_spectrum and (source.data, shape) in self.symmetric


def product(grid: tuple[Any, ...]) -> Any:
    """The number of points of ``grid``."""
    return functools.reduce(operator.mul, grid, 1)


def same_shape(first: Any, second: Any) -> bool:
    """Whether two shapes agree on every extent."""
    return len(first) == len(second) and all(symbolic.equal(a, b) is True for a, b in zip(first, second))


def input_of(state: SDFGState, node: nodes.LibraryNode) -> nodes.AccessNode | None:
    """The access node feeding ``node``'s whole ``_inp``, or ``None`` when it is not one whole read."""
    edges = [e for e in state.in_edges(node) if e.dst_conn == "_inp"]
    if len(edges) != 1 or not isinstance(edges[0].src, nodes.AccessNode) or not whole(state.sdfg, edges[0]):
        return None
    return edges[0].src


def whole(sdfg: SDFG, edge: Any) -> bool:
    """Whether ``edge`` moves all of its source container onto all of its destination container, both in C order (a
    reshape is a whole copy: element ``i`` of one is element ``i`` of the other)."""
    memlet = edge.data
    sides = [
        (memlet.src_subset, sdfg.arrays[edge.src.data]) if isinstance(edge.src, nodes.AccessNode) else None,
        (memlet.dst_subset, sdfg.arrays[edge.dst.data]) if isinstance(edge.dst, nodes.AccessNode) else None,
    ]
    return all(side is None or (full(*side) and c_order(side[1])) for side in sides)


def full(subset: Any, desc: data.Data) -> bool:
    """Whether ``subset`` moves all of ``desc``, in order."""
    return (
        subset is not None
        and len(subset.ranges) == len(desc.shape)
        and all(
            symbolic.equal(lo, 0) is True and symbolic.equal(hi + 1, extent) is True and step == 1
            for (lo, hi, step), extent in zip(subset.ranges, desc.shape)
        )
    )


def c_order(desc: data.Data) -> bool:
    """Whether ``desc`` lays out in C order."""
    expected = [product(tuple(desc.shape[d + 1 :])) for d in range(len(desc.shape))]
    return all(symbolic.equal(s, e) is True for s, e in zip(desc.strides, expected))


def producing_tasklet(state: SDFGState, edge: Any) -> nodes.Tasklet | None:
    """The tasklet whose output ``edge`` stores, directly or through one map exit."""
    path = state.memlet_path(edge)
    if not isinstance(path[0].src, nodes.Tasklet) or len(path) > 2:
        return None
    return path[0].src


def keeps_kind(code: list[ast.AST]) -> bool:
    """Whether ``code`` builds its outputs from its inputs with ``+ - * /``, ``conj``, casts, real literals and
    subscripts only, so real operands give a real result and conjugate-symmetric ones a conjugate-symmetric one."""
    for statement in code:
        if not isinstance(statement, ast.AST):
            # Unparsed code: the expansion reads forms ingest would have normalized first, so this is unprovable.
            return False
        for node in ast.walk(statement):
            if isinstance(node, ast.Call):
                callee = node.func.attr if isinstance(node.func, ast.Attribute) else called_name(node.func)
                if callee not in KEEPING_CALLS or len(node.args) != 1:
                    return False
            elif isinstance(node, ast.Constant):
                if isinstance(node.value, complex):
                    return False
            elif isinstance(node, (ast.BinOp, ast.UnaryOp)) and not isinstance(node.op, KEEPING_OPERATORS):
                return False
            elif isinstance(node, (ast.IfExp, ast.If, ast.Compare, ast.BoolOp, ast.Lambda)):
                return False
    return True


def called_name(func: ast.AST) -> str:
    """The name a call expression calls, or empty when it is not a plain name."""
    return func.id if isinstance(func, ast.Name) else ""


def identity(memlet: Memlet, params: list[str]) -> bool:
    """Whether ``memlet`` moves exactly the element at ``params``, in order; an unknown subset proves nothing."""
    if memlet.subset is None:
        return False
    ranges = memlet.subset.ndrange()
    return [str(r[0]) for r in ranges] == params and all(r[0] == r[1] for r in ranges)


def covers(desc: data.Data, memlet: Memlet, params: list[str], entry: nodes.MapEntry | None) -> bool:
    """Whether a map over ``params`` stores ``memlet`` at every element of ``desc``, once."""
    if entry is None or not identity(memlet, params) or len(desc.shape) != len(params):
        return False
    return all(
        symbolic.equal(lo, 0) is True and symbolic.equal(hi + 1, extent) is True and step == 1
        for (lo, hi, step), extent in zip(entry.map.range.ranges, desc.shape)
    )


def constant_fill(state: SDFGState, edge: Any) -> bool:
    """Whether ``edge`` stores a constant from an input-free tasklet."""
    tasklet = producing_tasklet(state, edge)
    if tasklet is None or any(not e.data.is_empty() for e in state.in_edges(tasklet)):
        return False
    body = tasklet.code.code
    return len(body) == 1 and isinstance(body[0], ast.Assign) and isinstance(body[0].value, ast.Constant)


def scatter_of(state: SDFGState, edge: Any) -> Scatter | None:
    """``A[index[k]] = value[k]``: a one-dimensional map whose tasklet stores one input at the position another input
    reads from an index container at the map parameter."""
    tasklet = producing_tasklet(state, edge)
    entry = None if tasklet is None else state.entry_node(tasklet)
    if entry is None or len(entry.map.params) != 1:
        return None
    body = tasklet.code.code
    if len(body) != 1 or not isinstance(body[0], ast.Assign) or not isinstance(body[0].targets[0], ast.Subscript):
        return None
    target, value = body[0].targets[0], body[0].value
    if not isinstance(target.slice, ast.Name) or not isinstance(value, ast.Name):
        return None
    inputs = {e.dst_conn: e.data for e in state.in_edges(tasklet) if not e.data.is_empty()}
    index, stored = inputs.get(target.slice.id), inputs.get(value.id)
    param = entry.map.params[0]
    if index is None or stored is None or not identity(index, [param]):
        return None
    return Scatter(state.exit_node(entry), index.data, value_of(state, stored, param))


def value_of(state: SDFGState, memlet: Memlet, param: str, depth: int = 2) -> tuple[bool, str, str] | None:
    """``(conjugated, container, subset over __k)`` of the value ``memlet`` reads at map parameter ``param``, looking
    through a transient another map of ``state`` fills elementwise with ``conj`` of a container. ``None`` when the
    subset is unknown."""
    if memlet.subset is None:
        return None
    leaf = (False, memlet.data, re.sub(rf"\b{param}\b", "__k", str(memlet.subset)))
    writers = [e for n in state.data_nodes() if n.data == memlet.data for e in state.in_edges(n)]
    if depth == 0 or len(writers) != 1 or not identity(memlet, [param]):
        return leaf
    tasklet = producing_tasklet(state, writers[0])
    entry = None if tasklet is None else state.entry_node(tasklet)
    body = None if tasklet is None else tasklet.code.code
    if entry is None or len(entry.map.params) != 1 or len(body) != 1 or not isinstance(body[0], ast.Assign):
        return leaf
    if not covers(state.sdfg.arrays[memlet.data], state.memlet_path(writers[0])[0].data, list(entry.map.params), entry):
        return leaf
    call = body[0].value
    if not (isinstance(call, ast.Call) and called_name(call.func) == "conj" and isinstance(call.args[0], ast.Name)):
        return leaf
    source = next((e.data for e in state.in_edges(tasklet) if e.dst_conn == call.args[0].id), None)
    inner = None if source is None else value_of(state, source, entry.map.params[0], depth - 1)
    return None if inner is None else (not inner[0], inner[1], inner[2])


def before(state: SDFGState, fill: nodes.Node, first: Scatter, second: Scatter, name: str) -> bool:
    """Whether the fill runs before both scatters and every read of ``name`` in ``state`` after both."""
    if not all(graphlib.has_path(state.nx, fill, state.entry_node(s.exit)) for s in (first, second)):
        return False
    entries = {state.entry_node(s.exit) for s in (first, second)}
    reads = [
        e.dst
        for n in state.data_nodes()
        if n.data == name
        for e in state.out_edges(n)
        if not e.data.is_empty() and e.dst not in entries
    ]
    return all(graphlib.has_path(state.nx, s.exit, r) for s in (first, second) for r in reads)


def declared_premises(sdfg: SDFG) -> list[Premise]:
    """The HERMITIAN premises declared on ``sdfg``'s non-transient containers."""
    return [
        Premise(name, fact.partners[0], fact.partners[1], tuple(fact.grid))
        for name, desc in sdfg.arrays.items()
        if not desc.transient
        for fact in sdfg.premises(name)
        if fact.kind is symbolic.FactKind.HERMITIAN and fact.partners is not None and fact.grid
    ]


def neg_index(index: str, grid: tuple[Any, ...]) -> str:
    """The C-order flat index of ``-G`` on ``grid`` for the flat index ``index`` of ``G``, as tasklet code."""
    extents = [f"({symbolic.symstr(e)})" for e in grid]
    terms = []
    for d, extent in enumerate(extents):
        stride = " * ".join(extents[d + 1 :]) or "1"
        coordinate = f"(({index}) // ({stride})) % {extent}"
        terms.append(f"(({extent} - {coordinate}) % {extent}) * ({stride})")
    return " + ".join(terms)


def add_check(sdfg: SDFG, premises: list[Premise]) -> str:
    """States at the entry of ``sdfg`` that count the violations of ``premises``: an index of ``minus`` that is not
    ``-plus``, a grid point stored twice, a ``values`` entry with an imaginary part where ``plus`` and ``minus``
    meet. Returns the symbol the count is bound to; every count is O(n) in the containers it reads."""
    count = sdfg.add_scalar("hermitian_violations_count", dtypes.int64, transient=True, find_new_name=True)[0]
    symbol = sdfg.find_new_symbol("hermitian_violations")
    old_start = sdfg.start_block
    last = sdfg.add_state("hermitian_check", is_start_block=True)
    zero = last.add_tasklet("zero", {}, {"o"}, "o = 0")
    last.add_edge(zero, "o", last.add_write(count), None, Memlet(f"{count}[0]"))
    # Written only on a violation, so a clean input costs no update of the count
    total = Memlet(f"{count}[0]", wcr="lambda a, b: a + b", dynamic=True)
    indexed = {(p.plus, p.minus) for p in premises if p.values is not None}
    premises = [p for p in premises if p.values is not None or (p.plus, p.minus) not in indexed]
    for premise in premises:
        grid_size = symbolic.symstr(product(premise.grid))
        # Each index stores its own position at G and -G: a grid point hit twice keeps one owner, so the other
        # position reads back a different one (no scratch to clear, no counting reduction over the grid)
        owner = sdfg.add_array(
            "hermitian_owner", [product(premise.grid)], dtypes.int64, transient=True, find_new_name=True
        )[0]
        extent = symbolic.symstr(sdfg.arrays[premise.plus].shape[0])
        whole = f"{owner}[0:{grid_size}]"
        reads = {"p": Memlet(f"{premise.plus}[__k]"), "q": Memlet(f"{premise.minus}[__k]")}
        state = sdfg.add_state_after(last, "hermitian_check_owners")
        state.add_mapped_tasklet(
            "owners",
            {"__k": f"0:{extent}"},
            copy.deepcopy(reads),
            f"s[p] = __k\nif q != p:\n    s[q] = __k\nif q != ({neg_index('p', premise.grid)}):\n    b = 1",
            {"s": Memlet(whole, dynamic=True, volume=2), "b": copy.deepcopy(total)},
            external_edges=True,
        )
        state = sdfg.add_state_after(state, "hermitian_check_once")
        state.add_mapped_tasklet(
            "once",
            {"__k": f"0:{extent}"},
            {**copy.deepcopy(reads), "s": Memlet(whole, dynamic=True, volume=2)},
            "if s[p] != __k or s[q] != __k:\n    b = 1",
            {"b": copy.deepcopy(total)},
            external_edges=True,
        )
        last = state
        if premise.values is not None:
            desc = sdfg.arrays[premise.values]
            rows = {f"__r{d}": f"0:{symbolic.symstr(e)}" for d, e in enumerate(desc.shape[:-1])}
            at = ", ".join([*rows, "__k"])
            last = sdfg.add_state_after(last, "hermitian_check_real")
            last.add_mapped_tasklet(
                "real_where_met",
                {**rows, "__k": f"0:{extent}"},
                {
                    "p": Memlet(f"{premise.plus}[__k]"),
                    "q": Memlet(f"{premise.minus}[__k]"),
                    "v": Memlet(f"{premise.values}[{at}]", dynamic=True),
                },
                "if p == q and v.imag != 0:\n    b = 1",
                {"b": copy.deepcopy(total)},
                external_edges=True,
            )
    sdfg.add_edge(last, old_start, dace.InterstateEdge(assignments={symbol: count}))
    return symbol


def premise_text(used: dict[Premise, str]) -> str:
    """The human-readable provenance of each used premise, for the marked nodes."""
    return "; ".join(
        f"{p.values or 'a real operand'} scattered through {p.plus} (G) and {p.minus} (-G) is conjugate-symmetric "
        f"({provenance})"
        for p, provenance in used.items()
    )


def fft_nodes(region: ControlFlowRegion) -> Iterator[tuple[SDFGState, nodes.LibraryNode]]:
    """Every FFT and inverse FFT of ``region``'s top-level states, with its state."""
    for state in region.states():
        for node in state.nodes():
            if isinstance(node, (FFT, IFFT)):
                yield state, node


def mark(lattice: Lattice, text: str) -> list[nodes.LibraryNode]:
    """Set the premise flags of every complex transform of ``lattice``'s SDFG whose input is real (FFT) or
    conjugate-symmetric (IFFT)."""
    marked = []
    for state, node in fft_nodes(lattice.sdfg):
        source = input_of(state, node)
        if source is None or node.half_spectrum or not state.sdfg.arrays[source.data].dtype.is_complex():
            continue
        if isinstance(node, IFFT) and lattice.symmetric_input(node, source):
            node.input_hermitian = True
        elif isinstance(node, FFT) and source.data in lattice.real:
            node.input_real = True
        else:
            continue
        node.premise = text
        marked.append(node)
    return marked


def mark_hermitian_inputs(sdfg: SDFG) -> int | None:
    """Mark the FFTs whose input is real or conjugate-symmetric under the HERMITIAN premise (see the module).

    Runs on the flat SDFG: the proof reads every write of every container, so nested SDFGs (whose facts stay local)
    would hide the writes it needs.

    :param sdfg: The SDFG whose FFT nodes to mark, in place.
    :returns: How many FFTs were marked, or ``None`` when none qualified.
    """
    grids = []
    for state, node in fft_nodes(sdfg):
        source = input_of(state, node)
        shape = None if source is None else tuple(sdfg.arrays[source.data].shape)
        if shape is not None and not any(same_shape(shape, g) for g in grids):
            grids.append(shape)
    declared = declared_premises(sdfg)
    if not grids:
        return None
    lattice = Lattice(sdfg, declared)
    lattice.solve(grids)
    guarded = [p for p, provenance in lattice.used.items() if provenance == "Guarded"]
    marked = mark(lattice, premise_text(lattice.used))
    if not marked:
        return None
    if not guarded:
        return len(marked)
    # The version sits at each call (the expansion branches on the symbol), so the loops keep their schedule
    symbol = add_check(sdfg, guarded)
    for node in marked:
        node.premise_guard = symbol
    return len(marked)


def ensure_hermitian_marks(sdfg: SDFG) -> None:
    """Mark the FFTs of ``sdfg``'s outermost SDFG under its HERMITIAN premises, unless already marked.

    The vendor expansion calls this before reading a node's flags: the first transform expanded marks them all (and
    adds the guarded entry check, if any), later ones reuse the flags. Re-marking would add the entry check twice,
    so a node that already carries a premise verdict skips the solved lattice.

    :param sdfg: The SDFG holding the FFT node being expanded, possibly nested; the root SDFG is marked.
    """
    from dace.sdfg.sdfg import root_sdfg

    root = root_sdfg(sdfg)
    if any(
        isinstance(node, (FFT, IFFT)) and (node.input_real or node.input_hermitian or node.premise)
        for node, parent in root.all_nodes_recursive()
    ):
        return
    mark_hermitian_inputs(root)


@transformation.explicit_cf_compatible
class MarkHermitianInputs(ppl.Pass):
    """Ingest hook for the FFT lowering's HERMITIAN reading: mark the FFTs, then let canonicalize nest them.

    Pipeline stages hold passes, so the marking rides one thin hook at the ingest position its proof needs (flat,
    normalized, pre-nesting). The vendor expansion calls :func:`ensure_hermitian_marks` for SDFGs that reach it
    without canonicalize. The analysis lives in this module, owned by the lowering.
    """

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.CFG | ppl.Modifies.Descriptors | ppl.Modifies.Symbols

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Mark ``sdfg``'s FFTs under its HERMITIAN premises; how many were marked, or ``None`` if none qualified."""
        return mark_hermitian_inputs(sdfg)


__all__ = ["MarkHermitianInputs", "ensure_hermitian_marks", "mark_hermitian_inputs"]
