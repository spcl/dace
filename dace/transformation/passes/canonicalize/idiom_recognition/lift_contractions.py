# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Lift contraction nests to library nodes, one family row at a time.

A loop or map nest computing ``C[out] (+)= prod(A_k[idx_k])`` over summed indices becomes one library node;
each row below is one property of that contraction (a predicate in
:mod:`dace.transformation.passes.canonicalize.idiom_recognition.contraction`) with the member pass it replaces.
The rewrite is one function over the row; a new kernel adds a row, never a pass.

| Row | Property | Replaces | Emits |
|---|---|---|---|
| PERMUTATION | ``is_permutation``: one operand, a permuted index, no sum | ``LoopToTranspose`` | ``Transpose`` / ``TensorTranspose`` |
"""

from collections.abc import Sequence
from typing import Any

import sympy

import dace
from dace import subsets, symbolic
from dace.libraries.linalg.nodes.transpose import Transpose
from dace.libraries.linalg.nodes.ttranspose import TensorTranspose
from dace.memlet import Memlet
from dace.sdfg.narrowing import as_basic, as_expr
from dace.sdfg.state import ControlFlowRegion, LoopRegion, SDFGState, SymbolResolver
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.canonicalize.idiom_recognition.candidates import candidate_loops
from dace.transformation.passes.canonicalize.idiom_recognition.contraction import match_copy_chain
from dace.transformation.passes.canonicalize.loop_iteration_value import perfect_nest
from dace.transformation.transformation import explicit_cf_compatible


def const_pos_int(value: symbolic.SymbolicType) -> int | None:
    """``value`` as a positive Python ``int`` if constant, else ``None``."""
    try:
        s = symbolic.simplify(symbolic.pystr_to_symbolic(str(value)))
    except Exception:
        return None
    return int(as_expr(s)) if as_basic(s).is_Integer and int(as_expr(s)) > 0 else None


def extract_permutation_copy(state: SDFGState) -> tuple[str, str, subsets.Subset, subsets.Subset] | None:
    """Match a pure copy chain from one ``d``-D array to a DISTINCT one, both at a single point."""
    m = match_copy_chain(state)
    if m is None:
        return None
    src, sink, read_subset, write_subset = m
    if src.data == sink.data:
        return None  # in-place -- LoopToSymmetrize's domain
    if read_subset is None or write_subset is None:
        return None
    return src.data, sink.data, read_subset, write_subset


def axis_affine(
    idx: symbolic.SymbolicType, loop_var_syms: Sequence[sympy.Symbol]
) -> tuple[sympy.Symbol, int, symbolic.SymbolicType] | None:
    """Classify a single-point index expression ``idx``."""
    # Equalized first: membership, diff and the subtraction below all go through symbol IDENTITY, and the loop variable
    # reaches here as a different instance than the one inside idx.
    idx, *loop_var_syms = symbolic.equalize_symbols_across(idx, *loop_var_syms)
    used = [v for v in loop_var_syms if v in idx.free_symbols]
    if len(used) != 1:
        return None
    v = used[0]
    try:
        coeff = symbolic.simplify(sympy.diff(idx, v))
        off = symbolic.simplify(idx - coeff * v)
    except Exception:
        return None
    if not (as_basic(coeff).is_Integer and int(as_expr(coeff)) > 0):
        return None
    if any(lv in as_basic(off).free_symbols for lv in loop_var_syms):
        return None
    return v, int(as_expr(coeff)), off


def classify_side(
    subset: subsets.Subset, loop_var_syms: Sequence[sympy.Symbol], ndims: int
) -> tuple[dict[sympy.Symbol, int], dict[sympy.Symbol, int], dict[sympy.Symbol, symbolic.SymbolicType]] | None:
    """Match every axis of ``subset`` (a point subset of ``ndims`` axes) to one loop variable."""
    ndr = list(subset.ndrange())
    if len(ndr) != ndims:
        return None
    axis_of_var: dict[sympy.Symbol, int] = {}
    coeff_of_var: dict[sympy.Symbol, int] = {}
    off_of_var: dict[sympy.Symbol, symbolic.SymbolicType] = {}
    for axis, (lo, hi, st) in enumerate(ndr):
        if symbolic.simplify(lo - hi) != 0 or symbolic.simplify(st - 1) != 0:
            return None  # not a single point
        res = axis_affine(symbolic.pystr_to_symbolic(str(lo)), loop_var_syms)
        if res is None:
            return None
        v, coeff, off = res
        if v in axis_of_var:
            return None  # variable used on two axes -- not a bijection
        axis_of_var[v] = axis
        coeff_of_var[v] = coeff
        off_of_var[v] = off
    if dict.fromkeys(axis_of_var) != dict.fromkeys(loop_var_syms):
        return None
    return axis_of_var, coeff_of_var, off_of_var


class Plan:
    """Everything needed to emit the transpose libnode for a matched nest."""

    def __init__(
        self,
        in_array: str,
        out_array: str,
        axes: list[int],
        read_range: subsets.Range,
        write_range: subsets.Range,
    ) -> None:
        self.in_array = in_array
        self.out_array = out_array
        self.axes = axes
        self.read_range = read_range
        self.write_range = write_range


@explicit_cf_compatible
class LiftContractions(ppl.Pass):
    """Lift a contraction nest to its library node.

    PERMUTATION row (moved from ``LoopToTranspose``): a pure tensor-permutation loop nest becomes a ``Transpose``
    (2-D) or ``TensorTranspose`` (N-D) library node. Later tickets add the remaining rows of the family table above.
    """

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.Nodes | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: dace.SDFG, pipeline_results: dict[str, Any]) -> int | None:
        count = 0
        for entry in candidate_loops(sdfg, pipeline_results):
            # A lift of an enclosing nest removed this loop with it
            if entry.loop in entry.parent.nodes() and self.try_lift(entry.parent, entry.loop, entry.owner):
                count += 1
        return count or None

    def try_lift(self, cfg: ControlFlowRegion, outer: LoopRegion, sdfg: dace.SDFG) -> bool:
        # PERMUTATION row: the loop-form spelling of ``is_permutation`` -- one copied operand under a permuted
        # index, no sum, no scaling. The checks below are that predicate, kept as named refusals.
        nest = perfect_nest(outer)
        if nest is None or len(nest[0]) < 2:
            return False
        loops, body = nest

        # Per-loop (init, last-inclusive, stride); stride must be a positive int constant.
        ranges: dict[sympy.Symbol, tuple[symbolic.SymbolicType, symbolic.SymbolicType, int]] = {}
        loop_var_syms: list[sympy.Symbol] = []
        for loop in loops:
            if not loop.loop_variable:
                return False
            lo = loop_analysis.get_init_assignment(loop)
            last = loop_analysis.get_loop_end(loop)
            inc = loop_analysis.get_loop_stride(loop)
            if lo is None or last is None or inc is None:
                return False
            inc_i = const_pos_int(inc)
            if inc_i is None:
                return False
            v = symbolic.pystr_to_symbolic(loop.loop_variable)
            if v in ranges:
                return False  # duplicated iterator name -- not a clean nest
            ranges[v] = (symbolic.pystr_to_symbolic(str(lo)), symbolic.pystr_to_symbolic(str(last)), inc_i)
            loop_var_syms.append(v)

        # A bound naming another iterator makes the nest triangular, and a triangular window is not a
        # transposable box: the lift would splice that iterator into the view subsets, stranding it as a
        # free symbol (`for j in range(i+1, M)` -> `B[..., _loop_it_0 + 1:M]`).
        nest_syms = set(loop_var_syms)
        for lo, last, _ in ranges.values():
            if (as_basic(lo).free_symbols | as_basic(last).free_symbols) & nest_syms:
                return False

        d = len(loops)
        extracted = extract_permutation_copy(body)
        if extracted is None:
            return False
        in_array, out_array, read_subset, write_subset = extracted

        in_desc = sdfg.arrays.get(in_array)
        out_desc = sdfg.arrays.get(out_array)
        if in_desc is None or out_desc is None:
            return False
        if len(in_desc.shape) != d or len(out_desc.shape) != d:
            return False
        if in_desc.dtype != out_desc.dtype or in_desc.storage != out_desc.storage:
            return False

        read_side = classify_side(read_subset, loop_var_syms, d)
        write_side = classify_side(write_subset, loop_var_syms, d)
        if read_side is None or write_side is None:
            return False
        in_axis, in_coeff, in_off = read_side
        out_axis, out_coeff, out_off = write_side

        # Permutation: output axis b is indexed by some loop var w; axes[b] is the INPUT axis that same w indexes.
        var_at_out = {b: v for v, b in out_axis.items()}
        axes = [in_axis[var_at_out[b]] for b in range(d)]
        if axes == list(range(d)):
            return False  # identity permutation -- a plain copy, not a transpose

        # The views and library calls below are sized by the loop counts: an empty loop must not size them negative.
        facts = SymbolResolver().facts_at(cfg)
        if not all(symbolic.provably_nonnegative(last - lo + 1, facts) for lo, last, _ in ranges.values()):
            return False

        # Per-axis accessed ranges (the exact lo:hi:inc sub-grid, incl. affine coeff/off).
        def side_ranges(
            axis_of_var: dict[sympy.Symbol, int],
            coeff_of_var: dict[sympy.Symbol, int],
            off_of_var: dict[sympy.Symbol, symbolic.SymbolicType],
            ndims: int,
        ) -> list[tuple[symbolic.SymbolicType, symbolic.SymbolicType, symbolic.SymbolicType]]:
            var_at_axis = {a: v for v, a in axis_of_var.items()}
            out: list[tuple[symbolic.SymbolicType, symbolic.SymbolicType, symbolic.SymbolicType]] = []
            for a in range(ndims):
                v = var_at_axis[a]
                c, off = coeff_of_var[v], off_of_var[v]
                lo_v, last_v, inc_v = ranges[v]
                out.append(
                    (
                        symbolic.simplify(c * lo_v + off),
                        symbolic.simplify(c * last_v + off),
                        symbolic.simplify(c * inc_v),
                    )
                )
            return out

        in_ranges = side_ranges(in_axis, in_coeff, in_off, d)
        out_ranges = side_ranges(out_axis, out_coeff, out_off, d)

        plan = Plan(
            in_array,
            out_array,
            axes,
            subsets.Range(in_ranges),
            subsets.Range(out_ranges),
        )
        self.replace_nest(cfg, outer, sdfg, plan, in_desc, out_desc, d)
        return True

    def replace_nest(
        self,
        cfg: ControlFlowRegion,
        outer: LoopRegion,
        sdfg: dace.SDFG,
        plan: Plan,
        in_desc: dace.data.Data,
        out_desc: dace.data.Data,
        d: int,
    ) -> None:
        """Splice ``outer`` out, replacing the nest with a state holding the
        transpose library node wired to the operand arrays' sub-regions."""
        was_start = cfg.start_block is outer
        in_edges = list(cfg.in_edges(outer))
        out_edges = list(cfg.out_edges(outer))
        state = cfg.add_state(outer.label + "_transpose", is_start_block=was_start)

        if d == 2:
            node = Transpose(outer.label + "_transpose", dtype=in_desc.dtype)
            in_conn, out_conn = "_inp", "_out"
        else:
            node = TensorTranspose(outer.label + "_transpose", axes=list(plan.axes))
            in_conn, out_conn = "_inp_tensor", "_out_tensor"
        state.add_node(node)

        state.add_edge(
            state.add_read(plan.in_array),
            None,
            node,
            in_conn,
            Memlet(data=plan.in_array, subset=subsets.Range(list(plan.read_range.ndrange()))),
        )
        state.add_edge(
            node,
            out_conn,
            state.add_write(plan.out_array),
            None,
            Memlet(data=plan.out_array, subset=subsets.Range(list(plan.write_range.ndrange()))),
        )

        for e in in_edges:
            cfg.add_edge(e.src, state, e.data)
        for e in out_edges:
            cfg.add_edge(state, e.dst, e.data)
        cfg.remove_node(outer)


__all__ = ["LiftContractions"]
