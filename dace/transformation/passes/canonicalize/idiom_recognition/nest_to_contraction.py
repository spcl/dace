# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Lift a perfect loop/map nest around one contraction library node to a single ``Einsum``."""

import string
from typing import Any

from dace import SDFG, subsets, symbolic
from dace.libraries.blas import nodes as blas
from dace.libraries.blas.nodes.einsum import Einsum
from dace.libraries.linalg.nodes.tensordot import TensorDot
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import LoopRegion, SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.canonicalize.annotate_loop_kinds import CONTRACTION_TYPES
from dace.transformation.passes.canonicalize.idiom_recognition.candidates import candidate_loops, index_loops
from dace.transformation.passes.canonicalize.idiom_recognition.contraction import (
    Axis,
    BodyMatcher,
    Contraction,
    Operand,
    Point,
)
from dace.transformation.passes.canonicalize.loop_iteration_value import perfect_nest, replace_loop_with_state
from dace.transformation.passes.canonicalize.zero_prior import zero_before_block
from dace.transformation.transformation import explicit_cf_compatible


def loop_axis(loop: LoopRegion) -> Axis | None:
    if loop.inverted or not loop.loop_variable:
        return None
    begin = loop_analysis.get_init_assignment(loop)
    end = loop_analysis.get_loop_end(loop)
    stride = loop_analysis.get_loop_stride(loop)
    if begin is None or end is None or stride is None or not symbolic.equal_valued(1, stride):
        return None
    return Axis(loop.loop_variable, begin, end, False)


def map_axes(entry: nodes.MapEntry) -> list[Axis] | None:
    axes = []
    for param, (begin, end, step) in zip(entry.map.params, entry.map.range):
        if not symbolic.equal_valued(1, step):
            return None
        axes.append(Axis(param, begin, end, True))
    return axes


def matmul_terms(ra: int, rb: int, trans_a: bool, trans_b: bool) -> tuple[str, str, str] | None:
    """numpy ``matmul`` index strings for operand ranks ``ra``, ``rb``; ``None`` for a broadcast it cannot name."""
    a = {1: "k", 2: "ik", 3: "bik"}.get(ra)
    b = {1: "k", 2: "kj", 3: "bkj"}.get(rb)
    if a is None or b is None or (ra == 3 and rb == 1) or (ra == 1 and rb == 3):
        return None
    if trans_a and ra >= 2:
        a = a[:-2] + a[-1] + a[-2]
    if trans_b and rb >= 2:
        b = b[:-2] + b[-1] + b[-2]
    out = ("b" if 3 in (ra, rb) else "") + ("i" if ra >= 2 else "") + ("j" if rb >= 2 else "")
    return a, b, out


def body_contraction(node: nodes.LibraryNode, ranks: dict[str, int]) -> tuple[str, list[str], str, Any, Any] | None:
    """``(einsum string, operand connectors in term order, output connector, alpha, beta)`` of ``node``."""
    if isinstance(node, blas.Einsum):
        if "->" not in node.einsum_str or "." in node.einsum_str or len(node.out_connectors) != 1:
            return None
        conns = sorted(node.in_connectors)
        if any(c in ("_alpha", "_beta") for c in conns):
            return None
        return node.einsum_str.replace(" ", ""), conns, next(iter(node.out_connectors)), node.alpha, node.beta
    if isinstance(node, (blas.MatMul, blas.BatchedMatMul, blas.Gemm)):
        if isinstance(node, blas.Gemm) and (node.alpha_input or node.beta_input):
            return None
        terms = matmul_terms(ranks.get("_a"), ranks.get("_b"), node.transA, node.transB)
        if terms is None or (isinstance(node, blas.Gemm) and (ranks["_a"], ranks["_b"]) != (2, 2)):
            return None
        return f"{terms[0]},{terms[1]}->{terms[2]}", ["_a", "_b"], "_c", node.alpha, node.beta
    if isinstance(node, blas.Gemv):
        if (ranks.get("_A"), ranks.get("_x")) != (2, 1):
            return None
        return ("ji,j->i" if node.transA else "ij,j->i"), ["_A", "_x"], "_y", node.alpha, node.beta
    if isinstance(node, blas.Dot):
        if node.conjugate or (ranks.get("_x"), ranks.get("_y")) != (1, 1):
            return None
        return "k,k->", ["_x", "_y"], "_result", 1, 0
    if isinstance(node, TensorDot):
        if "_left_tensor" not in ranks or "_right_tensor" not in ranks:
            return None
        letters = iter(string.ascii_letters)
        left = [next(letters) for axis in range(ranks["_left_tensor"])]
        right = [
            left[node.left_axes[node.right_axes.index(i)]] if i in node.right_axes else next(letters)
            for i in range(ranks["_right_tensor"])
        ]
        out = [c for i, c in enumerate(left) if i not in node.left_axes]
        out += [c for i, c in enumerate(right) if i not in node.right_axes]
        if node.permutation:
            out = [out[i] for i in node.permutation]
        terms = f"{''.join(left)},{''.join(right)}->{''.join(out)}"
        return terms, ["_left_tensor", "_right_tensor"], "_out_tensor", 1, 0
    return None


def descend(state: SDFGState, entry: nodes.MapEntry | None) -> list[nodes.MapEntry] | None:
    """The map chain from ``entry`` (or the top level) down to the scope holding the library node."""
    children = state.scope_children()
    chain = [] if entry is None else [entry]
    while True:
        level = [n for n in children[chain[-1] if chain else None] if not isinstance(n, nodes.MapExit)]
        if any(isinstance(n, nodes.LibraryNode) for n in level):
            return chain
        inner = [n for n in level if isinstance(n, nodes.MapEntry)]
        others = [n for n in level if not isinstance(n, (nodes.MapEntry, nodes.AccessNode))]
        if len(inner) != 1 or others or (chain and len(level) != 1):
            return None
        chain.append(inner[0])


def widened(sdfg: SDFG, operand: Operand, axes: dict[str, Axis]) -> subsets.Range:
    shape = sdfg.arrays[operand.array].shape
    return subsets.Range(
        [
            (0, n - 1, 1)
            if d is None
            else (d.index, d.index, 1)
            if isinstance(d, Point)
            else (axes[d].begin, axes[d].end, 1)
            for d, n in zip(operand.dims, shape)
        ]
    )


def checked_axes(loops: list[LoopRegion], chain: list[nodes.MapEntry]) -> dict[str, Axis] | None:
    """The nest's axes by parameter: rectangular, unit step, each parameter once."""
    axes_list = [loop_axis(loop) for loop in loops]
    for entry in chain:
        more = map_axes(entry)
        if more is None:
            return None
        axes_list.extend(more)
    if not axes_list or any(a is None for a in axes_list):
        return None
    axes = {a.param: a for a in axes_list}
    if len(axes) != len(axes_list):
        return None
    for axis in axes_list:
        bounds = symbolic.pystr_to_symbolic(axis.begin).free_symbols | symbolic.pystr_to_symbolic(axis.end).free_symbols
        if {str(s) for s in bounds} & axes.keys():
            return None
    return axes


def read_operands(
    matcher: BodyMatcher, node: nodes.LibraryNode
) -> tuple[dict[str, Operand], Operand, bool, MultiConnectorEdge[Memlet]] | None:
    """The library node's input operands by connector, its output operand, whether the body accumulates into the
    output, and the node's output edge."""
    state = matcher.state
    inputs: dict[str, Operand] = {}
    for edge in state.in_edges(node):
        operand = matcher.resolve(edge, incoming=True)
        if operand is None:
            return None
        inputs[edge.dst_conn] = operand
    out_edges = state.out_edges(node)
    if len(out_edges) != 1:
        return None
    output = matcher.resolve(out_edges[0], incoming=False)
    accumulates = output is None
    if accumulates:
        output = matcher.accumulation(out_edges[0])
        if output is None:
            return None
    return inputs, output, accumulates, out_edges[0]


def body_is_claimed(
    state: SDFGState, loops: list[LoopRegion], chain: list[nodes.MapEntry], level: list[nodes.Node], claimed: dict
) -> bool:
    """Every node of the body is part of the contraction, and no ordering edge touches the nest."""
    if any(n not in claimed for n in level if not isinstance(n, nodes.MapExit)):
        return False
    if (
        loops
        and chain
        and any(
            n not in claimed and n is not chain[0] and n is not state.exit_node(chain[0])
            for n in state.scope_children()[None]
        )
    ):
        return False
    scope_edges = state.scope_subgraph(chain[0]).edges() if chain else state.edges()
    if any(e.data.is_empty() for e in scope_edges):
        return False
    return not (
        chain
        and any(e.data.is_empty() for e in [*state.in_edges(chain[0]), *state.out_edges(state.exit_node(chain[0]))])
    )


def local_einsum(
    node: nodes.LibraryNode,
    inputs: dict[str, Operand],
    output: Operand,
    accumulates: bool,
    out_edge: MultiConnectorEdge[Memlet],
    axes: dict[str, Axis],
) -> tuple[str, list[str], str, list[Operand], Any, Any] | None:
    """The body node's einsum, its input terms and output term, its operands in term order, alpha and beta (1 when
    the body accumulates), or ``None`` when the operands do not fit the node."""
    ranks = {conn: sum(1 for d in op.dims if d is None) for conn, op in inputs.items()}
    body = body_contraction(node, ranks)
    if body is None:
        return None
    einsum_str, conns, out_conn, alpha, beta = body
    if out_conn != out_edge.src_conn:
        return None
    for conn, operand in inputs.items():
        if conn in conns:
            continue
        # The prior output a nonzero-beta Gemm (``_c``), MatMul (``_cin``) or Gemv (``_y``) reads: the output region.
        if conn not in ("_c", "_cin", "_y") or operand.array != output.array or operand.dims != output.dims:
            return None
    if accumulates:
        if not symbolic.equal_valued(0, beta):
            return None
        beta = 1
    for coefficient in (alpha, beta):
        if {str(s) for s in symbolic.pystr_to_symbolic(coefficient).free_symbols} & axes.keys():
            return None
    terms, out_term = einsum_str.split("->")
    terms = terms.split(",")
    if len(terms) != len(conns) or any(len(t) != ranks[c] for t, c in zip(terms, conns)):
        return None
    if len(out_term) != sum(1 for d in output.dims if d is None):
        return None
    operands = [inputs[c] for c in conns]
    if any(op.array == output.array for op in operands):
        return None
    return einsum_str, terms, out_term, operands, alpha, beta


def match_nest(
    sdfg: SDFG, state: SDFGState, loops: list[LoopRegion], chain: list[nodes.MapEntry], state_counts: dict[str, int]
) -> Contraction | None:
    """The contraction a nest computes, or ``None`` when it breaks the module contract."""
    axes = checked_axes(loops, chain)
    if axes is None:
        return None
    innermost = chain[-1] if chain else None
    level = [
        n for n in state.scope_children()[innermost] if not (innermost is not None and n is state.exit_node(innermost))
    ]
    libs = [n for n in level if isinstance(n, nodes.LibraryNode)]
    if len(libs) != 1 or not isinstance(libs[0], CONTRACTION_TYPES):
        return None
    node = libs[0]
    matcher = BodyMatcher(sdfg, state, axes, state_counts, {node: None})
    found = read_operands(matcher, node)
    if found is None:
        return None
    inputs, output, accumulates, out_edge = found
    local = local_einsum(node, inputs, output, accumulates, out_edge, axes)
    if local is None:
        return None
    einsum_str, terms, out_term, operands, alpha, beta = local
    if not body_is_claimed(state, loops, chain, level, matcher.claimed):
        return None
    lifted = nest_einsum(einsum_str, terms, out_term, operands, output, axes, matcher.wcr_sum)
    if lifted is None:
        return None
    einsum, contracted = lifted
    if contracted and not symbolic.equal_valued(1, beta):
        return None
    # Summing onto zeros stored just before the nest (``C[:] = 0``) is overwriting; covered, they are dead.
    zeros = zero_before_block(loops[0], output.array) if loops and symbolic.equal_valued(1, beta) else None
    region = None if zeros is None else widened(sdfg, output, axes)
    if zeros is None or not zeros.subset.covers_precise(region, sdfg.facts()):
        return Contraction(einsum, alpha, beta, operands, output, axes)
    dead = None if zeros.observed or not region.covers_precise(zeros.subset, sdfg.facts()) else zeros
    return Contraction(einsum, alpha, 0, operands, output, axes, dead)


def nest_einsum(
    einsum_str: str,
    terms: list[str],
    out_term: str,
    operands: list[Operand],
    output: Operand,
    axes: dict[str, Axis],
    wcr_sum: bool,
) -> tuple[str, bool] | None:
    """The body's einsum with a letter per nest axis, and whether an axis is contracted."""
    unused = iter(c for c in string.ascii_letters if c not in einsum_str)
    letters = {param: next(unused, None) for param in axes}
    if None in letters.values():
        return None

    def extend(operand: Operand, local: str) -> str:
        chars = iter(local)
        return "".join(next(chars) if d is None else letters[d] for d in operand.dims if not isinstance(d, Point))

    full_terms = [extend(op, t) for op, t in zip(operands, terms)]
    full_out = extend(output, out_term)
    contracted = False
    for param, axis in axes.items():
        letter = letters[param]
        if not any(letter in t for t in full_terms):
            return None
        if letter not in full_out:
            if axis.parallel and not wcr_sum:
                return None
            contracted = True
    return f"{','.join(full_terms)}->{full_out}", contracted


def add_einsum(sdfg: SDFG, state: SDFGState, label: str, contraction: Contraction, reuse: bool) -> nodes.LibraryNode:
    axes = contraction.axes
    node = Einsum(label)
    node.einsum_str = contraction.einsum_str
    node.alpha = contraction.alpha
    node.beta = contraction.beta
    state.add_node(node)
    reads: dict[str, nodes.AccessNode] = {}
    for i, operand in enumerate(contraction.operands):
        conn = f"_ein{i:02d}"
        node.add_in_connector(conn)
        if not reuse and operand.array not in reads:
            reads[operand.array] = state.add_read(operand.array)
        src = operand.root if reuse else reads[operand.array]
        state.add_edge(src, None, node, conn, Memlet(data=operand.array, subset=widened(sdfg, operand, axes)))
    output = contraction.output
    node.add_out_connector("_out")
    dst = output.root if reuse else state.add_write(output.array)
    state.add_edge(node, "_out", dst, None, Memlet(data=output.array, subset=widened(sdfg, output, axes)))
    return node


def state_counts_of(sdfg: SDFG) -> dict[str, int]:
    counts: dict[str, int] = {}
    for state in sdfg.states():
        for name in dict.fromkeys(n.data for n in state.data_nodes()):
            counts[name] = counts.get(name, 0) + 1
    return counts


@explicit_cf_compatible
class NestToContraction(ppl.Pass):
    """Replace a perfect loop/map nest around one contraction library node by one ``Einsum`` (module docstring)."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.Nodes | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & ppl.Modifies.CFG)

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        kinds = CONTRACTION_TYPES
        count = 0
        indexed = candidate_loops(sdfg, pipeline_results)
        for sd in sdfg.all_sdfgs_recursive():
            if not any(isinstance(n, kinds) for state in sd.states() for n in state.nodes()):
                continue
            lifted = self.lift_loops(sd, [entry.loop for entry in indexed if entry.owner is sd]) + self.lift_maps(sd)
            if lifted:
                count += lifted
                indexed = index_loops(sdfg)
        return count or None

    def lift_loops(self, sdfg: SDFG, candidates: list[LoopRegion]) -> int:
        gone: dict[LoopRegion, None] = {}
        counts = state_counts_of(sdfg)
        count = 0
        for loop in candidates:
            if loop in gone:
                continue
            found = perfect_nest(loop)
            if found is None:
                continue
            loops, state = found
            chain = descend(state, None)
            if chain is None:
                continue
            contraction = match_nest(sdfg, state, loops, chain, counts)
            if contraction is None:
                continue
            for region in loop.all_control_flow_regions():
                gone[region] = None
            new_state = replace_loop_with_state(loop.parent_graph, loop, loop.label + "_contraction")
            add_einsum(sdfg, new_state, loop.label + "_contraction", contraction, reuse=False)
            if contraction.dead_zeros is not None:
                contraction.dead_zeros.remove()
            counts = state_counts_of(sdfg)
            count += 1
        return count

    def lift_maps(self, sdfg: SDFG) -> int:
        kinds = CONTRACTION_TYPES
        count = 0
        counts = state_counts_of(sdfg)
        for state in list(sdfg.states()):
            if not any(isinstance(n, kinds) for n in state.nodes()):
                continue
            for entry in [n for n in state.scope_children()[None] if isinstance(n, nodes.MapEntry)]:
                chain = descend(state, entry)
                if chain is None:
                    continue
                contraction = match_nest(sdfg, state, [], chain, counts)
                if contraction is None:
                    continue
                roots = [op.root for op in contraction.operands] + [contraction.output.root]
                sources = dict.fromkeys(e.src for e in state.in_edges(entry))
                outside = [*sources, *(e.dst for e in state.out_edges(state.exit_node(entry)))]
                state.remove_nodes_from(state.scope_subgraph(entry, include_entry=True, include_exit=True).nodes())
                einsum = add_einsum(sdfg, state, entry.map.label + "_contraction", contraction, reuse=True)
                state.remove_nodes_from(
                    [
                        n
                        for n in dict.fromkeys(outside)
                        if n not in roots and n in state.nodes() and state.degree(n) == 0
                    ]
                )
                # A source the einsum does not read (the prior value of an accumulated ``X``) still orders the
                # nest after its producer: beta=1 reads ``X`` in place through the output edge.
                for n in sources:
                    if n not in roots and n in state.nodes():
                        state.add_nedge(n, einsum, Memlet())
                counts = state_counts_of(sdfg)
                count += 1
        return count


__all__ = ["NestToContraction"]
