# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Cut a loop whose iterations all do nothing once a weight read at the loop index is zero, at the first zero.

Quantum ESPRESSO's exact exchange loops over every band, though only the bands with occupation ``occ[j] > 0`` add
anything: the occupation multiplies the pair potential, so a band past the last occupied one runs two FFTs for an
all-zero ``vc``. When the weight array ends in zeros (``occ`` non-increasing and exactly zero past some band: the
``ZERO_TAIL`` fact), the iterations that do nothing are a suffix of the loop, and one binary search finds where it
starts::

    for j in range(lo, hi):             k = first x in [lo + c, hi + c) with occ[row, x] == 0
        body(j)  # adds occ[row, j + c] * f   ->   for j in range(lo, lo + k - c): body(j)

An iteration does nothing when it leaves every container that outlives it as it was. The proof tracks one question
per value: is it zero when the weight is zero? A product with a zero factor, a sum of zeros, a gather from a zero array
and the bilinear and linear library nodes (MatMul, FFT, transposes) keep it so, and a container that every store fills
with such values is zero. The loop's own effect is then a sequence of ``D[x] = D[x] + zero`` updates (also through a
temporary copied back, and through a sum WCR) of the containers read after the loop. Values are finite by the CPF
floating-point contract, so ``0 * finite == 0``.

The premise is the ``ZERO_TAIL`` fact on the weight array. With ``check`` on (config
``optimizer.canonicalization.guards``) the loop is versioned on a hoisted O(n) count of the positions where a zero is
followed by a nonzero, and the original loop is the fallback. With ``check`` off the declared fact is trusted. Without
a declared fact the loop is left untouched. Only loops with a loop, map or library node in the body are cut: bounding a
leaf loop saves no more than the check costs.
"""

import ast
from typing import Any, NamedTuple

import networkx as nx
import sympy

from dace import SDFG, Memlet, data, dtypes, subsets, symbolic
from dace.frontend.operations import detect_reduction_type
from dace.libraries.blas.nodes.matmul import MatMul
from dace.libraries.fft.nodes.fft import FFT, IFFT
from dace.libraries.linalg.nodes.transpose import Transpose
from dace.libraries.linalg.nodes.ttranspose import TensorTranspose
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import (
    BreakBlock,
    ContinueBlock,
    ControlFlowRegion,
    LoopRegion,
    ReturnBlock,
    SDFGState,
    SymbolResolver,
    is_written,
)
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import array_facts, loop_analysis
from dace.transformation.passes.loop_specialization import body_assignments, specialize_loop_under_condition
from dace.transformation.passes.parallelization.contracts.under_constraint import attached, pointer_check_host

#: The evidence a cut loop carries: the premise and where it comes from.
CUT_HINT = (
    "loop bound from a zero tail: every iteration adds a multiple of {weight}, and {array} is zero from its first "
    "zero on ({provenance}), so the iterations from the first zero are no-ops; found once by binary search"
)

#: The first index of ``__a[0:__n]`` holding zero (``__n`` when none does): the zeros are a suffix.
SEARCH = """
__l = 0
__h = __n
while __l < __h:
    __m = (__l + __h) // 2
    if __a[__m] == 0:
        __h = __m
    else:
        __l = __m + 1
__k = __l
"""

#: Calls whose result is zero when their one argument is.
ZERO_PRESERVING = {"conj", "real", "imag", "abs", "complex128", "complex64", "float64", "float32"}
#: Library nodes that are zero when one input is (bilinear) or when their one input is (linear).
BILINEAR = (MatMul,)
LINEAR = (FFT, IFFT, TensorTranspose, Transpose)


class Value(NamedTuple):
    """What is known of a value when the weight is zero: ``zero``; ``same`` as element ``point`` of ``array``;
    ``held``, a temporary that holds ``array[point]`` at its element ``at``; or ``other``."""

    kind: str
    array: str = ""
    point: tuple[Any, ...] = ()
    at: tuple[Any, ...] = ()


ZERO = Value("zero")
OTHER = Value("other")


class Weight(NamedTuple):
    """The read ``array[rows..., var + offset]`` of the loop's weight."""

    array: str
    rows: tuple[Any, ...]
    offset: Any


def point_of(subset: subsets.Subset | None) -> tuple[Any, ...] | None:
    """The one element ``subset`` names, else ``None``."""
    if subset is None or any(not symbolic.equal_valued(rng[1] - rng[0], 0) for rng in subset.ndrange()):
        return None
    return tuple(rng[0] for rng in subset.ndrange())


def same_point(first: tuple[Any, ...] | None, second: tuple[Any, ...]) -> bool:
    """Whether the points ``first`` and ``second`` name the same element."""
    return (
        first is not None
        and len(first) == len(second)
        and all(symbolic.equal_valued(a - b, 0) for a, b in zip(first, second))
    )


def expression_value(node: ast.expr, env: dict[str, Value]) -> Value:
    """The :class:`Value` of a tasklet expression over ``env``."""
    if isinstance(node, ast.Constant):
        return ZERO if node.value == 0 else OTHER
    if isinstance(node, ast.Name):
        return env.get(node.id, OTHER)
    if isinstance(node, ast.UnaryOp):
        inner = expression_value(node.operand, env)
        return inner if isinstance(node.op, ast.UAdd) or inner == ZERO else OTHER
    if isinstance(node, ast.BinOp):
        left, right = expression_value(node.left, env), expression_value(node.right, env)
        if isinstance(node.op, ast.Mult):
            return ZERO if ZERO in (left, right) else OTHER
        if isinstance(node.op, ast.Div):
            return ZERO if left == ZERO else OTHER
        if isinstance(node.op, (ast.Add, ast.Sub)):
            if left == ZERO and right == ZERO:
                return ZERO
            # D + 0 and D - 0 are D, and 0 + D is D
            if right == ZERO and left.kind == "same":
                return left
            if left == ZERO and right.kind == "same" and isinstance(node.op, ast.Add):
                return right
        return OTHER
    if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
        func = node.func
        name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
        return ZERO if name in ZERO_PRESERVING and expression_value(node.args[0], env) == ZERO else OTHER
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        return ZERO if env.get(node.value.id, OTHER) == ZERO else OTHER
    return OTHER


def tasklet_values(code: str, env: dict[str, Value]) -> dict[str, Value]:
    """The :class:`Value` of every name ``code`` assigns, run statement by statement over ``env``; nothing is known of a
    statement that is not a plain assignment."""
    env = dict(env)
    for statement in ast.parse(code).body:
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            target = statement.targets[0]
            target = target.value if isinstance(target, ast.Subscript) else target
            if isinstance(target, ast.Name):
                env[target.id] = expression_value(statement.value, env)
                continue
        return {}
    return env


def join(values: list[Value]) -> Value:
    """The one :class:`Value` every entry of ``values`` is, else ``other``."""
    return values[0] if values and all(v == values[0] for v in values) and values[0].kind != "other" else OTHER


def bounded(subset: subsets.Subset) -> subsets.Subset:
    """``subset`` with every index of the form ``x mod c`` widened to the whole of ``0 .. c - 1``."""
    ranges = []
    for begin, end, step in subset.ndrange():
        if begin == end and isinstance(begin, sympy.Mod) and begin.args[1].is_Integer and begin.args[1] > 0:
            begin, end = 0, begin.args[1] - 1
        ranges.append((begin, end, step))
    return subsets.Range(ranges)


def is_sum(edge: MultiConnectorEdge) -> bool:
    """Whether the memlet of ``edge`` is a sum WCR."""
    return edge.data.wcr is not None and detect_reduction_type(edge.data.wcr) == dtypes.ReductionType.Sum


class Proof:
    """Whether an iteration of ``loop`` with ``weight`` zero leaves every container read after the loop unchanged."""

    def __init__(self, loop: LoopRegion, weight: Weight) -> None:
        self.loop, self.weight, self.sdfg = loop, weight, loop.sdfg
        self.states = list(loop.states())
        var = symbolic.pystr_to_symbolic(loop.loop_variable)
        self.bound = {
            symbolic.pystr_to_symbolic(k): symbolic.pystr_to_symbolic(v) for k, v in body_assignments(loop).items()
        }
        self.read_point = (*weight.rows, var + weight.offset)
        self.members: dict[str, set[str]] = {}
        self.root: dict[str, str] = {}
        for state in self.states:
            for edge in state.edges():
                if "views" in (edge.src_conn, edge.dst_conn) and isinstance(edge.src, nodes.AccessNode):
                    self.merge(edge.src.data, edge.dst.data)
        written = {
            self.name_root(dn.data) for state in self.states for dn in state.data_nodes() if is_written(state, dn)
        }
        self.written = written
        self.persistent = {
            r
            for r in written
            if not self.sdfg.arrays[r].transient
            or loop_analysis.read_outside(self.sdfg, loop, set(), self.members.get(r, {r}))
        }
        self.values: dict[str, Value] = {}
        self.memo: dict[tuple[int, int], dict[str, Value]] = {}

    def resolve(self, point: tuple[Any, ...]) -> tuple[Any, ...]:
        """``point`` with the symbols the body binds replaced by their values."""
        for depth in range(4):
            point = tuple(sympy.sympify(p).subs(self.bound) for p in point)
        return point

    def point(self, subset: subsets.Subset | None) -> tuple[Any, ...] | None:
        found = point_of(subset)
        return None if found is None else self.resolve(found)

    def merge(self, first: str, second: str) -> None:
        a, b = self.name_root(first), self.name_root(second)
        if a != b:
            self.members.setdefault(a, {a}).update(self.members.pop(b, {b}))
            for name in self.members[a]:
                self.root[name] = a

    def name_root(self, name: str) -> str:
        return self.root.get(name, name)

    def read_value(self, state: SDFGState, path: list[MultiConnectorEdge]) -> Value:
        """The value an access node delivers along ``path``."""
        last = path[-1]
        subset = last.data.get_src_subset(last, state) if isinstance(last.src, nodes.AccessNode) else last.data.subset
        root = self.name_root(path[0].src.data)
        point = self.point(subset)
        if root == self.weight.array and same_point(point, self.read_point):
            return ZERO
        if root in self.persistent:
            return OTHER if point is None else Value("same", root, point)
        return self.values.get(root, ZERO) if root in self.written else OTHER

    def source_value(self, state: SDFGState, edge: MultiConnectorEdge) -> Value:
        """The value delivered along ``edge``, into a node of ``state``."""
        path = state.memlet_path(edge)
        src = path[0].src
        if isinstance(src, nodes.AccessNode):
            return self.read_value(state, path)
        if isinstance(src, (nodes.Tasklet, nodes.LibraryNode)):
            return self.node_values(state, src).get(path[0].src_conn, OTHER)
        return OTHER

    def node_values(self, state: SDFGState, node: nodes.Node) -> dict[str, Value]:
        key = (id(state), id(node))
        if key not in self.memo:
            self.memo[key] = {}
            ins = {e.dst_conn: self.source_value(state, e) for e in state.in_edges(node) if not e.data.is_empty()}
            if isinstance(node, nodes.Tasklet) and node.language == dtypes.Language.Python:
                found = tasklet_values(node.code.as_string, ins)
                self.memo[key] = {c: found.get(c, OTHER) for c in node.out_connectors}
            elif isinstance(node, nodes.LibraryNode):
                zero = (
                    ZERO in ins.values()
                    if isinstance(node, BILINEAR)
                    else bool(ins) and all(v == ZERO for v in ins.values())
                    if isinstance(node, LINEAR)
                    else False
                )
                self.memo[key] = dict.fromkeys(node.out_connectors, ZERO if zero else OTHER)
        return self.memo[key]

    def stores(self):
        """``(state, node, path, value)`` of every store into a container of the loop."""
        for state in self.states:
            for dn in state.data_nodes():
                for edge in state.in_edges(dn):
                    if edge.data.is_empty() or "views" in (edge.src_conn, edge.dst_conn):
                        continue
                    path = state.memlet_path(edge)
                    src = path[0].src
                    if isinstance(src, nodes.AccessNode):
                        value = self.read_value(state, path)
                    else:
                        value = self.node_values(state, src).get(path[0].src_conn, OTHER)
                    yield state, dn, path, value

    def written_subset(self, state: SDFGState, path: list[MultiConnectorEdge]) -> subsets.Subset | None:
        first = path[0]
        return first.data.get_dst_subset(first, state) if isinstance(first.dst, nodes.AccessNode) else first.data.subset

    def stored_value(self, state: SDFGState, path: list[MultiConnectorEdge], value: Value) -> Value:
        """The value a store leaves in a private container."""
        if is_sum(path[0]):
            return ZERO if value == ZERO else OTHER
        if value.kind == "same" and not isinstance(path[0].src, nodes.AccessNode):
            point = self.point(self.written_subset(state, path))
            return OTHER if point is None else Value("held", value.array, value.point, point)
        return value if value == ZERO else OTHER

    def identity(self, state: SDFGState, dn: nodes.AccessNode, path: list[MultiConnectorEdge], value: Value) -> bool:
        """Whether the store leaves its element of the persistent container as it was."""
        root = self.name_root(dn.data)
        if is_sum(path[0]):
            return value == ZERO
        target = self.written_subset(state, path)
        if value.kind == "same" and not isinstance(path[0].src, nodes.AccessNode):
            return value.array == root and same_point(self.point(target), value.point)
        if value.kind == "held" and isinstance(path[0].src, nodes.AccessNode) and value.array == root:
            element = self.copied_element(state, path, value.at)
            return element is not None and same_point(self.resolve(element), value.point)
        return False

    def copied_element(self, state: SDFGState, path: list[MultiConnectorEdge], at: tuple[Any, ...]):
        """Where the copy ``path`` puts the element ``at`` of the temporary it reads, else ``None``: the dimensions
        of both ends that are not one element pair up in order."""
        first = path[0]
        source = first.data.get_src_subset(first, state)
        if source is None:
            source = subsets.Range.from_array(self.sdfg.arrays[first.src.data])
        src, dst = source.ndrange(), self.written_subset(state, path).ndrange()
        free_src = [k for k, (b, e, st) in enumerate(src) if not symbolic.equal_valued(e - b, 0)]
        free_dst = [k for k, (b, e, st) in enumerate(dst) if not symbolic.equal_valued(e - b, 0)]
        pinned = [k for k in range(len(src)) if k not in free_src]
        if len(src) != len(at) or len(free_src) != len(free_dst):
            return None
        if any(not symbolic.equal_valued(at[k] - src[k][0], 0) for k in pinned):
            return None
        element = [rng[0] for rng in dst]
        for sk, dk in zip(free_src, free_dst):
            element[dk] = dst[dk][0] + at[sk] - src[sk][0]
        return tuple(element)

    def settle(self) -> None:
        """Lower :attr:`values` to the greatest fixpoint: every private container's value joins its stores'."""
        for rounds in range(8):
            self.memo.clear()
            found: dict[str, list[Value]] = {}
            for state, dn, path, value in self.stores():
                root = self.name_root(dn.data)
                if root not in self.persistent:
                    found.setdefault(root, []).append(self.stored_value(state, path, value))
            new = {root: join(values) for root, values in found.items()}
            if new == self.values:
                return
            self.values = {r: v if r not in self.values or self.values[r] == v else OTHER for r, v in new.items()}
        self.values = dict.fromkeys(self.values, OTHER)

    def seal(self) -> None:
        """Nothing is known of a private container no store was seen to fill."""
        for root in self.written - self.persistent:
            self.values.setdefault(root, OTHER)

    def accessed(self, root: str, facts: symbolic.Facts):
        """``(state, node, subset, is_store)`` of every read and every full-value store of the container ``root``, in
        the coordinates of ``root``. An access through a view reads all of ``root`` and stores all of it only when
        the view spans ``root`` and the store fills the view."""
        whole = subsets.Range.from_array(self.sdfg.arrays[root])
        for state in self.states:
            for dn in state.data_nodes():
                if self.name_root(dn.data) != root:
                    continue
                full = subsets.Range.from_array(self.sdfg.arrays[dn.data])
                spans = dn.data == root or any(
                    "views" in (e.src_conn, e.dst_conn)
                    and root in (e.src.data, e.dst.data)
                    and e.data.subset is not None
                    and e.data.subset.covers_precise(whole, facts)
                    for e in state.all_edges(dn)
                )
                for edge in state.out_edges(dn):
                    if not edge.data.is_empty() and "views" not in (edge.src_conn, edge.dst_conn):
                        read = edge.data.get_src_subset(edge, state) or full
                        yield state, dn, bounded(read) if dn.data == root else whole, False
                for edge in state.in_edges(dn):
                    if not edge.data.is_empty() and "views" not in (edge.src_conn, edge.dst_conn):
                        if edge.data.wcr is None and not edge.data.dynamic:
                            stored = edge.data.get_dst_subset(edge, state) or full
                            if dn.data == root:
                                yield state, dn, stored, True
                            elif spans and stored.covers_precise(full, facts):
                                yield state, dn, whole, True

    def ancestry(self, state: SDFGState) -> list[Any]:
        """``state`` and every block that contains it, up to the loop."""
        chain: list[Any] = [state]
        while chain[-1] is not self.loop:
            chain.append(chain[-1].parent_graph)
        return chain

    def dominates(self, write: SDFGState, read: SDFGState, write_node, read_node) -> bool:
        """Whether ``write`` runs before ``read`` on every path through an iteration."""
        chain = self.ancestry(read)
        region = write.parent_graph
        if not any(block is region for block in chain):
            return False
        block = chain[[b is region for b in chain].index(True) - 1]
        if block is write:
            return nx.has_path(write.nx, write_node, read_node)
        idom = nx.immediate_dominators(region.nx, region.start_block)
        while block is not region.start_block:
            block = idom[block]
            if block is write:
                return True
        return write is region.start_block

    def covered(self, root: str) -> bool:
        """Whether every element of the container ``root`` that the loop reads was stored earlier in the same
        iteration, by stores that run on every path to the read."""
        facts = SymbolResolver().facts_at(self.loop)
        events = list(self.accessed(root, facts))
        stores = [e for e in events if e[3]]
        for state, dn, subset, is_store in events:
            if is_store:
                continue
            if not any(
                self.dominates(ws, state, wn, dn) and w_subset.covers_precise(subset, facts)
                for ws, wn, w_subset, w_store in stores
            ):
                return False
        return True

    def holds(self) -> bool:
        if any(len(self.members.get(r, {r})) > 1 for r in self.persistent):
            return False
        self.settle()
        self.seal()
        if any(v.kind != "other" and not self.covered(r) for r, v in self.values.items()):
            return False
        self.memo.clear()
        return all(
            self.identity(state, dn, path, value)
            for state, dn, path, value in self.stores()
            if self.name_root(dn.data) in self.persistent
        )


def weight_candidates(loop: LoopRegion) -> list[Weight]:
    """The reads ``A[rows..., var + c]`` of an array the loop does not write, with ``rows`` and ``c`` invariant."""
    sdfg = loop.sdfg
    var = symbolic.pystr_to_symbolic(loop.loop_variable)
    written = loop_analysis.written_names(loop)
    mapping = {symbolic.pystr_to_symbolic(k): symbolic.pystr_to_symbolic(v) for k, v in body_assignments(loop).items()}
    invariant = set(sdfg.symbols) - written - {loop.loop_variable}
    found: dict[tuple[str, str], Weight] = {}
    for state in loop.states():
        for dn in state.data_nodes():
            desc = sdfg.arrays[dn.data]
            if dn.data in written or desc.transient or not isinstance(desc, data.Array) or not desc.shape:
                continue
            for edge in state.out_edges(dn):
                if edge.data.is_empty():
                    continue
                point = point_of(state.memlet_path(edge)[-1].data.subset)
                if point is None:
                    continue
                point = tuple(sympy.sympify(p).subs(mapping) for p in point)
                offset = sympy.simplify(point[-1] - var)
                names = {str(s) for p in (*point[:-1], offset) for s in p.free_symbols}
                if names <= invariant:
                    found.setdefault((dn.data, str(point)), Weight(dn.data, tuple(point[:-1]), offset))
    return list(found.values())


def heavy(loop: LoopRegion) -> bool:
    """Whether ``loop``'s body holds a loop, map or library node, and nothing that jumps or nests an SDFG."""
    blocks = list(loop.all_control_flow_blocks())
    if any(isinstance(b, (BreakBlock, ContinueBlock, ReturnBlock)) for b in blocks):
        return False
    held = [n for b in blocks if isinstance(b, SDFGState) for n in b.nodes()]
    if any(isinstance(n, nodes.NestedSDFG) for n in held):
        return False
    return any(isinstance(b, LoopRegion) for b in blocks) or any(
        isinstance(n, (nodes.MapEntry, nodes.LibraryNode)) for n in held
    )


def zero_weighted(loop: LoopRegion, unread_after: bool = True) -> Weight | None:
    """The :class:`Weight` whose zero turns every iteration of ``loop`` into a no-op, else ``None``. With
    ``unread_after`` off the symbols the body binds may be read elsewhere: the fallback copy of a versioned loop reads
    them too, but only one of the two runs."""
    sdfg = loop.sdfg
    var = loop.loop_variable
    if not var or loop_analysis.get_loop_stride(loop) != 1 or not heavy(loop):
        return None
    if loop_analysis.get_init_assignment(loop) is None or loop_analysis.get_loop_end(loop) is None:
        return None
    # Skipped iterations no longer bind the symbols the body assigns, nor leave the loop variable at its exit value
    symbols = {name for edge in loop.all_interstate_edges() for name in edge.data.assignments} | {var}
    if unread_after and loop_analysis.read_outside(sdfg, loop, symbols, set()):
        return None
    for weight in weight_candidates(loop):
        if Proof(loop, weight).holds():
            return weight
    return None


def premise(loop: LoopRegion, weight: Weight) -> bool:
    """Whether a ``ZERO_TAIL`` fact on entry to ``loop`` covers the last axis of the weight array."""
    shape = loop.sdfg.arrays[weight.array].shape
    return any(
        fact.kind is symbolic.DataFactKind.ZERO_TAIL
        and fact.lo is not None
        and fact.hi is not None
        and symbolic.equal_valued(fact.lo, 0)
        and symbolic.equal_valued(fact.hi, shape[-1] - 1)
        for fact in array_facts.facts_at(loop.sdfg, loop, [weight.array])
    )


def cut_loop(loop: LoopRegion, weight: Weight, provenance: str) -> None:
    """Search the first zero of the weight before ``loop`` and stop ``loop`` there."""
    sdfg = loop.sdfg
    region: ControlFlowRegion = loop.parent_graph
    var = loop.loop_variable
    low = symbolic.symstr(loop_analysis.get_init_assignment(loop))
    high = symbolic.symstr(loop_analysis.get_loop_end(loop) + 1)
    shift = symbolic.symstr(weight.offset)
    rows = "".join(f"{symbolic.symstr(r)}, " for r in weight.rows)
    found = sdfg.add_array(f"{weight.array}_tail", [1], dtypes.int64, transient=True, find_new_name=True)[0]
    tail = sdfg.find_new_symbol(f"{var}_tail")
    sdfg.add_symbol(tail, dtypes.int64)
    search = region.add_state_before(
        loop,
        f"{weight.array}_tail_search",
        is_start_block=region.start_block is loop,
        assignments={tail: f"{low} + {found}[0]"},
    )
    tasklet = search.add_tasklet(
        f"{weight.array}_tail_search", {"__a": None}, {"__k": dtypes.int64}, f"__n = {high} - ({low})\n{SEARCH}"
    )
    window = Memlet(f"{weight.array}[{rows}({low}) + ({shift}):({high}) + ({shift})]")
    search.add_edge(search.add_read(weight.array), None, tasklet, "__a", window)
    search.add_edge(tasklet, "__k", search.add_write(found), None, Memlet(f"{found}[0]"))
    loop.loop_condition = CodeBlock(f"{var} < {tail}")
    loop.specialization_hint = CUT_HINT.format(
        weight=f"{weight.array}[{rows}{var} + ({shift})]", array=weight.array, provenance=provenance
    )


def zero_tail_check(sdfg: SDFG, before: LoopRegion, array: str, rows: str, extent: str) -> str:
    """Count, in one parallel pass right before ``before``, the positions ``c`` of the last axis of ``array`` (row
    ``rows``) where a zero is followed by a nonzero; returns the new symbol holding the count."""
    count = sdfg.find_new_symbol(f"{array}_tail_breaks")
    sdfg.add_symbol(count, dtypes.int64)
    total = sdfg.add_array(f"{count}_total", [1], dtypes.int64, transient=True, find_new_name=True)[0]
    region = before.parent_graph
    scan = region.add_state_before(
        before, f"{count}_check", is_start_block=region.start_block is before, assignments={count: f"{total}[0]"}
    )
    zero = region.add_state_before(scan, f"{count}_zero", is_start_block=region.start_block is scan)
    init = zero.add_tasklet(f"{count}_zero", {}, {"__out": None}, "__out = 0")
    zero.add_edge(init, "__out", zero.add_write(total), None, Memlet(f"{total}[0]"))
    index = f"{count}_c"
    entry, exit_ = scan.add_map(f"{count}_scan", {index: f"0:({extent}) - 1"})
    entry.specialization_hint = (
        f"runtime check: one pass over {array}[{rows}0:{extent}] (O(n)) counts the positions where a zero is followed "
        f"by a nonzero into {count}; the loops after it branch on {count}"
    )
    step = scan.add_tasklet(
        f"{count}_step", {"__lo": None, "__hi": None}, {"__out": None}, "__out = 1 if (__lo == 0 and __hi != 0) else 0"
    )
    source = scan.add_read(array)
    scan.add_memlet_path(source, entry, step, dst_conn="__lo", memlet=Memlet(f"{array}[{rows}{index}]"))
    scan.add_memlet_path(source, entry, step, dst_conn="__hi", memlet=Memlet(f"{array}[{rows}{index} + 1]"))
    scan.add_memlet_path(
        step, exit_, scan.add_write(total), src_conn="__out", memlet=Memlet(f"{total}[0]", wcr="lambda a, b: a + b")
    )
    return count


class ZeroTailLoopBound(ppl.Pass):
    """Cut the loops whose iterations do nothing from the first zero of a weight on (module doc)."""

    CATEGORY: str = "Canonicalization"

    def __init__(self, check: bool = True) -> None:
        super().__init__()
        self.check = check

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results) -> int | None:
        """Cut (or, with ``check`` on, version and cut) every matching loop.

        :returns: The number of loops cut, or ``None`` if none.
        """
        # Only a declared ZERO_TAIL fact is a premise: without one no loop is cut, so skip the per-loop proof
        if not any(
            fact.kind is symbolic.DataFactKind.ZERO_TAIL
            for sd in sdfg.all_sdfgs_recursive()
            for name in sd.arrays
            for fact in sd.symbol_repo.data_facts(name)
        ):
            return None
        done = 0
        for sd in sdfg.all_sdfgs_recursive():
            for loop in [r for r in sd.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]:
                # A loop inside one versioned above sits in the copy left behind
                weight = zero_weighted(loop) if attached(loop, sd) else None
                if weight is None:
                    continue
                # No declared fact: the loop stays as it is, so later passes still see it
                if not premise(loop, weight):
                    continue
                if not self.check:
                    cut_loop(loop, weight, "declared")
                    done += 1
                    continue
                rows = "".join(f"{symbolic.symstr(r)}, " for r in weight.rows)
                extent = symbolic.symstr(sd.arrays[weight.array].shape[-1])
                names = symbolic.free_symbol_names([*weight.rows, sd.arrays[weight.array].shape[-1]])
                host = pointer_check_host(loop, weight.array, names)
                count = zero_tail_check(sd, host, weight.array, rows, extent)

                def schedule(par_loop: LoopRegion, par_region: ControlFlowRegion, owner: SDFG) -> None:
                    found = zero_weighted(par_loop, unread_after=False)
                    if found is None:
                        raise ValueError(f"{par_loop.label}: the copy lost its zero weight")
                    cut_loop(par_loop, found, "declared, checked on entry")

                specialize_loop_under_condition(loop, f"{count} == 0", schedule, sd, pin=False)
                done += 1
        return done or None


__all__ = ["ZeroTailLoopBound", "zero_weighted", "premise", "cut_loop"]
