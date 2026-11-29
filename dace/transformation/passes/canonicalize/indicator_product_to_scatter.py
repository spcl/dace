# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Lower the product of a one-hot matrix with a data matrix to a scatter by label.

``onehot = (labels[:, None] == ids[None, :]).astype(float)`` with ``ids = arange(K)`` selects, per row ``i``, the
column ``labels[i]``. ``onehot.T @ X`` is then the sum of the rows of ``X`` per label (kmeans' centroid update):
``out[labels[i], :] += X[i, :]`` where ``0 <= labels[i] < K`` (a label out of range selects no column). The product
reads an ``N x K`` matrix the map materializes (4.6 GB at kmeans XL) for ``N x D`` useful additions; the scatter
reads ``X`` once and the parallel axes decision gives it per-thread copies of ``out``, as numba's chunked sums do.
"""

import ast
import copy
from typing import Any

from dace import SDFG, InterstateEdge, properties, subsets, symbolic
from dace.libraries.blas.nodes.matmul import MatMul
from dace.libraries.linalg.nodes.transpose import Transpose
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.utils import find_new_name


def single_in(state: SDFGState, node: nodes.Node) -> Any:
    """The only in-edge of ``node``, or ``None``."""
    edges = state.in_edges(node)
    return edges[0] if len(edges) == 1 else None


def tasklet_expr(tasklet: nodes.Tasklet) -> ast.expr | None:
    """The right-hand side of a one-statement Python tasklet ``out = expr``."""
    try:
        body = ast.parse(tasklet.code.as_string.strip()).body
    except SyntaxError:
        return None
    if len(body) != 1 or not isinstance(body[0], ast.Assign) or len(body[0].targets) != 1:
        return None
    return body[0].value


def is_cast_of(expr: ast.expr, name: str) -> bool:
    """Whether ``expr`` is ``name`` or a call casting it (``dace.float64(name)``)."""
    if isinstance(expr, ast.Name):
        return expr.id == name
    return isinstance(expr, ast.Call) and len(expr.args) == 1 and is_cast_of(expr.args[0], name)


@properties.make_properties
class IndicatorProductToScatter(ppl.Pass):
    """Lower ``onehot.T @ X`` over a label one-hot matrix to a zero fill and a guarded scatter of the rows of ``X``."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Memlets | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        count = 0
        for g in sdfg.all_sdfgs_recursive():
            for state in g.states():
                for node in [n for n in state.nodes() if isinstance(n, MatMul) and state.entry_node(n) is None]:
                    count += self.lower(g, state, node)
        return count or None

    @staticmethod
    def element_producer(sdfg: SDFG, name: str) -> tuple[SDFGState, nodes.MapEntry, nodes.Tasklet, list[str]] | None:
        """``(state, map, tasklet, index)`` of the one map writing ``name``, each element ``name[index]`` from one
        tasklet over a zero-based unit-step range, ``index`` the map's parameters in order of the dimensions."""
        writers = [(st, n) for st in sdfg.states() for n in st.data_nodes() if n.data == name and st.in_degree(n)]
        if len(writers) != 1:
            return None
        state, written_node = writers[0]
        edge = single_in(state, written_node)
        if edge is None or not isinstance(edge.src, nodes.MapExit):
            return None
        entry = state.entry_node(edge.src)
        if any(r[0] != 0 or r[2] != 1 for r in entry.map.range):
            return None
        inner = list(state.in_edges_by_connector(edge.src, edge.src_conn.replace("OUT_", "IN_")))
        if len(inner) != 1 or not isinstance(inner[0].src, nodes.Tasklet):
            return None
        written = inner[0].data.subset
        if not isinstance(written, subsets.Range) or written.num_elements() != 1:
            return None
        index = [str(rng[0]) for rng in written.ranges]
        if sorted(index) != sorted(entry.map.params):
            return None
        return state, entry, inner[0].src, index

    def counts_up(self, sdfg: SDFG, name: str, extent: Any) -> bool:
        """Whether ``name`` is ``arange(extent)``: one map stores its parameter ``p`` into ``name[p]`` over
        ``0:extent``."""
        site = self.element_producer(sdfg, name)
        if site is None or len(site[3]) != 1:
            return False
        state, entry, tasklet, (param,) = site
        rhs = tasklet_expr(tasklet)
        reads = [e for e in state.in_edges(tasklet) if not e.data.is_empty()]
        if reads or rhs is None or symbolic.simplify(entry.map.range[0][1] + 1 - extent) != 0:
            return False
        try:
            # ``int64_t(0)``: the frontend's typed constant, a cast sympy reads as a call
            value = symbolic.pystr_to_symbolic(ast.unparse(rhs).replace("int64_t", ""))
        except (TypeError, ValueError, SyntaxError):
            return False
        return symbolic.simplify(value - symbolic.pystr_to_symbolic(param)) == 0

    def onehot_labels(
        self, sdfg: SDFG, product_state: SDFGState, onehot: nodes.AccessNode
    ) -> tuple[str, nodes.AccessNode | None, Any] | None:
        """``(labels, its access node, K)`` when ``onehot[i, l] = float(labels[i] == ids[l])`` over ``0:N, 0:K``,
        the comparison in the cast's map or in a map of its own, and ``ids[l] == l``. The node is ``None`` when the
        comparison is in another state than the product: the product then reads ``labels`` afresh, which holds what
        the comparison read as long as only the comparison's state writes it (checked here)."""
        cast_site = self.element_producer(sdfg, onehot.data)
        if cast_site is None or len(cast_site[3]) != 2:
            return None
        state, entry, cast, index = cast_site
        cast_in = single_in(state, cast)
        cast_rhs = tasklet_expr(cast)
        if cast_in is None or cast_rhs is None or not is_cast_of(cast_rhs, cast_in.dst_conn):
            return None
        compare = cast_in.src
        if isinstance(compare, nodes.MapEntry):
            # The comparison stored into an array of its own, read back element for element
            if [str(rng[0]) for rng in cast_in.data.subset.ranges] != index:
                return None
            compare_site = self.element_producer(sdfg, cast_in.data.data)
            if compare_site is None:
                return None
            state, entry, compare, index = compare_site
        rhs = tasklet_expr(compare) if isinstance(compare, nodes.Tasklet) else None
        if not (
            isinstance(rhs, ast.Compare)
            and len(rhs.ops) == 1
            and isinstance(rhs.ops[0], ast.Eq)
            and isinstance(rhs.left, ast.Name)
            and isinstance(rhs.comparators[0], ast.Name)
        ):
            return None
        reads = {e.dst_conn: e for e in state.in_edges(compare)}
        names = [rhs.left.id, rhs.comparators[0].id]
        if sorted(names) != sorted(reads) or any(reads[n].data.subset.num_elements() != 1 for n in names):
            return None
        by_index = {str(reads[n].data.subset): reads[n].data.data for n in names}
        row, col = index
        if set(by_index) != {row, col}:
            return None
        labels, ids = by_index[row], by_index[col]
        extent = entry.map.range[entry.map.params.index(col)][1] + 1
        if not self.counts_up(sdfg, ids, extent):
            return None
        if any(
            n.data == labels and st.in_degree(n) for st in sdfg.states() if st is not state for n in st.data_nodes()
        ):
            return None
        if state is not product_state:
            return labels, None, extent
        # The node the map reads the labels from: the scatter reads them there, after their writer in this state
        label_node = state.memlet_path(next(reads[n] for n in names if reads[n].data.data == labels))[0].src
        return (labels, label_node, extent) if isinstance(label_node, nodes.AccessNode) else None

    @staticmethod
    def scatter_body(sdfg: SDFG, out: str, labels: str, x: str, extent: Any, row: str, column: str) -> SDFG:
        """``__out[__l, column] += __x[row, column]`` where ``__l = __lab[row]`` lies in ``0:extent``: the nested form
        the frontend gives an indirect accumulation, which the range-privatization analysis reads (an interstate
        binding, a guard). Each connector describes its whole outer container, indexed as outside."""
        body = SDFG(f"{out}_scatter_by_{labels}")
        for inner, outer in (("__lab", labels), ("__x", x), ("__out", out)):
            desc = copy.deepcopy(sdfg.arrays[outer])
            desc.transient = False
            body.add_datadesc(inner, desc)
        body.add_symbol("__l", sdfg.arrays[labels].dtype)
        start = body.add_state("bind", is_start_block=True)
        guard = ConditionalBlock("in_range")
        branch = ControlFlowRegion("add")
        write = branch.add_state("add_row", is_start_block=True)
        tasklet = write.add_tasklet("add", {"__in": None}, {"__o": None}, "__o = __in")
        write.add_edge(write.add_read("__x"), None, tasklet, "__in", Memlet(f"__x[{row}, {column}]"))
        write.add_edge(
            tasklet, "__o", write.add_write("__out"), None, Memlet(f"__out[__l, {column}]", wcr="lambda a, b: a + b")
        )
        guard.add_branch(CodeBlock(f"(__l >= 0) and (__l < {symbolic.symstr(extent)})"), branch)
        body.add_node(guard)
        body.add_edge(start, guard, InterstateEdge(assignments={"__l": f"__lab[{row}]"}))
        return body

    def lower(self, sdfg: SDFG, state: SDFGState, node: MatMul) -> int:
        ins = {e.dst_conn: e for e in state.in_edges(node)}
        outs = state.out_edges(node)
        if set(ins) != {"_a", "_b"} or len(outs) != 1 or not isinstance(outs[0].dst, nodes.AccessNode):
            return 0
        a, b, out = ins["_a"], ins["_b"], outs[0]
        transposed = a.src
        transpose = single_in(state, transposed) if isinstance(transposed, nodes.AccessNode) else None
        if transpose is None or not isinstance(transpose.src, Transpose) or state.out_degree(transposed) != 1:
            return 0
        source = single_in(state, transpose.src)
        if source is None or not isinstance(source.src, nodes.AccessNode) or not isinstance(b.src, nodes.AccessNode):
            return 0
        onehot = source.src
        found = self.onehot_labels(sdfg, state, onehot)
        if found is None:
            return 0
        labels, label_node, extent = found
        x_desc, out_desc = sdfg.arrays[b.data.data], sdfg.arrays[out.data.data]
        if len(x_desc.shape) != 2 or len(out_desc.shape) != 2 or not sdfg.arrays[transposed.data].transient:
            return 0
        if any(str(e.data.subset) != ", ".join(f"0:{s}" for s in sdfg.arrays[e.data.data].shape) for e in (b, out)):
            return 0
        npoints, dim = x_desc.shape
        if symbolic.simplify(out_desc.shape[0] - extent) != 0 or symbolic.simplify(out_desc.shape[1] - dim) != 0:
            return 0

        out_node, x_node = out.dst, b.src
        state.remove_node(node)
        state.remove_node(transpose.src)
        if state.degree(transposed) == 0:
            state.remove_node(transposed)
        if state.degree(onehot) == 0:
            state.remove_node(onehot)
        taken = set(sdfg.arrays) | set(sdfg.symbols) | set(sdfg.constants)
        i, d, o = (find_new_name(n, taken) for n in ("__sc_i", "__sc_d", "__sc_o"))
        if label_node is None:
            label_node = state.add_access(labels)
        zeroed = state.add_access(out.data.data)
        state.add_mapped_tasklet(
            f"{node.label}_zero",
            {i: f"0:{extent}", d: f"0:{dim}"},
            {},
            f"{o} = 0",
            {o: Memlet(f"{out.data.data}[{i}, {d}]")},
            external_edges=True,
            output_nodes={out.data.data: zeroed},
        )
        # A label out of ``0:K`` matches no ``ids`` entry: its row selects no column and adds nothing
        body = self.scatter_body(sdfg, out.data.data, labels, b.data.data, extent, i, d)
        entry, exit_node = state.add_map(f"{node.label}_scatter", {i: f"0:{npoints}", d: f"0:{dim}"})
        nest = state.add_nested_sdfg(body, {"__lab": None, "__x": None}, {"__out": None})
        state.add_memlet_path(label_node, entry, nest, dst_conn="__lab", memlet=Memlet(f"{labels}[{i}]"))
        state.add_memlet_path(x_node, entry, nest, dst_conn="__x", memlet=Memlet(f"{b.data.data}[{i}, {d}]"))
        whole = ", ".join(f"0:{symbolic.symstr(s)}" for s in out_desc.shape)
        state.add_memlet_path(
            nest,
            exit_node,
            out_node,
            src_conn="__out",
            memlet=Memlet(f"{out.data.data}[{whole}]", wcr="lambda x, y: x + y", dynamic=True),
        )
        state.add_nedge(zeroed, entry, Memlet())
        return 1

    def report(self, pass_retval: int) -> str:
        return f"Lowered {pass_retval} one-hot matrix product(s) to scatters by label."
