# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for :func:`carried_values` and :func:`classify`: one test program per reduction member, one per row."""

import dataclasses

import numpy as np
import sympy

import dace
from dace import InterstateEdge, symbolic
from dace.libraries.standard.nodes.find_first import FindFirst
from dace.libraries.standard.nodes.reduce import Reduce
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation.passes.canonicalize.idiom_recognition.carried import (
    ACC_PREV,
    LiftReductions,
    Row,
    carried_values,
    classify,
    conditional_match,
    join_guard,
    resolve_guard_cond,
)
from dace.transformation.passes.canonicalize.idiom_recognition.find_first import LiftFindFirst
from dace.transformation.passes.canonicalize.idiom_recognition.masked import MaskGuards
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.canonicalize.value_forwarding import ForwardValues

N = dace.symbol("N")
M = dace.symbol("M")
K = dace.symbol("K")
NB = dace.symbol("NB")
P = dace.symbol("P")
Q = dace.symbol("Q")
NT = dace.symbol("NT")
KL = dace.symbol("KL")
NC = dace.symbol("NC")


def loops_of(sdfg: dace.SDFG) -> list[LoopRegion]:
    """Every loop of ``sdfg``, outer before inner."""
    return [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]


def num_reduces(sdfg: dace.SDFG) -> int:
    """How many ``Reduce`` library nodes ``sdfg`` holds."""
    return sum(1 for node, _ in sdfg.all_nodes_recursive() if isinstance(node, Reduce))


def num_find_firsts(sdfg: dace.SDFG) -> int:
    """How many ``FindFirst`` library nodes ``sdfg`` holds."""
    return sum(1 for node, _ in sdfg.all_nodes_recursive() if isinstance(node, FindFirst))


def num_conditionals(sdfg: dace.SDFG) -> int:
    """How many ``ConditionalBlock`` guards ``sdfg`` holds."""
    return sum(1 for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, ConditionalBlock))


def num_wcr(sdfg: dace.SDFG) -> int:
    """How many WCR memlets ``sdfg`` holds."""
    return sum(1 for e, _ in sdfg.all_edges_recursive() if getattr(getattr(e, "data", None), "wcr", None) is not None)


def by_container(loop: LoopRegion) -> dict[str, object]:
    """The carried values of ``loop`` keyed by container, first update wins."""
    table: dict[str, object] = {}
    for carried in carried_values(loop):
        table.setdefault(carried.container, carried)
    return table


def mentions_prev(update: sympy.Basic) -> bool:
    """Whether ``update`` reads the previous value."""
    return ACC_PREV in {str(sym) for sym in update.free_symbols}


@dace.program
def scalar_sum(a: dace.float64[N], out: dace.float64[1]):
    s = 0.0
    for i in range(N):
        s = s + a[i]
    out[0] = s


def test_scalar_sum_is_carried_without_guard():
    """LoopToReduce: ``s = s + a[i]`` is carried, unguarded, and read by nothing else."""
    sdfg = scalar_sum.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    carried = by_container(loop)["s"]
    assert mentions_prev(carried.update)
    assert carried.guard is None
    assert carried.read_in_body is False


def test_copy_chain_resolves_to_the_accumulator():
    """AccumulatorCopyChainToWCR: staging transients in the body still report the loop-level ``s``."""
    sdfg = scalar_sum.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    (state,) = [b for b in loop.nodes() if len(b.nodes()) > 0]
    transients = [n.data for n in state.data_nodes() if sdfg.arrays[n.data].transient]
    assert transients, "the body must stage through a transient for this test"
    assert by_container(loop)["s"].container == "s"


@dace.program
def guarded_sum(a: dace.float64[N], out: dace.float64[1]):
    s = 0.0
    for i in range(N):
        if a[i] > 0:
            s = s + a[i]
    out[0] = s


def test_guarded_sum_carries_its_guard():
    """The masked row: the update runs only where ``a[i] > 0`` holds."""
    sdfg = guarded_sum.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    carried = by_container(loop)["s"]
    assert mentions_prev(carried.update)
    assert carried.guard is not None
    assert carried.read_in_body is False


@dace.program
def masked_accumulation(y: dace.float64[1], c: dace.float64[K], x: dace.float64[K]):
    for k in range(K):
        if c[k] > 0:
            y[0] = y[0] - c[k] * x[k]


def test_coefficient_guard_is_carried():
    """the masked-reduction row: a guarded ``y -= c * x`` still carries ``y``."""
    sdfg = masked_accumulation.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    carried = by_container(loop)["y"]
    assert mentions_prev(carried.update)
    assert carried.guard is not None


@dace.program
def chained(s: dace.float64[1], a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], d: dace.float64[N]):
    acc = 0.0
    for i in range(N):
        a[i] = c[i] + d[i]
        acc = acc + a[i]
        b[i] = c[i] + a[i]
        acc = acc + b[i]
    s[0] = acc


def test_chained_updates_share_one_carried():
    """FuseChainedScalarReductions: two ``acc +=`` updates in one body are one carried value."""
    sdfg = chained.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    table = by_container(loop)
    assert mentions_prev(table["acc"].update)
    assert len([c for c in carried_values(loop) if c.container == "acc"]) == 1
    assert "a" not in table and "b" not in table


@dace.program
def boxes(offsets: dace.int64[NB], vals: dace.float64[NB, P, Q], out: dace.float64[NT]):
    for b in range(NB):
        o = offsets[b]
        row = np.sum(vals[b, :, :], axis=1)
        out[o : o + P] = out[o : o + P] + row


def test_in_place_slice_update_is_carried():
    """``LiftReductions``' array row: ``out[s] = out[s] + r`` at a data slice is carried."""
    sdfg = boxes.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    carried = by_container(loop)["out"]
    assert mentions_prev(carried.update)
    assert carried.guard is None
    assert carried.read_in_body is False


@dace.program
def rowsum(b: dace.float64[K, N], out: dace.float64[N]):
    out[:] = 0.0
    for k in range(K):
        for i in dace.map[0:N]:
            out[i] = out[i] + b[k, i]


def test_mapped_update_is_carried_before_specialization():
    """The array row: the in-place map update is carried even at symbolic extents."""
    sdfg = rowsum.to_sdfg(simplify=True)
    ForwardValues(scopes=False).apply_pass(sdfg, {})
    (loop,) = loops_of(sdfg)
    carried = by_container(loop)["out"]
    assert mentions_prev(carried.update)
    assert carried.read_in_body is False


def test_identity_seed_is_recorded():
    """``LiftReductions``: the ``s = 0`` store before the loop is the seed."""
    sdfg = scalar_sum.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    carried = by_container(loop)["s"]
    assert carried.seed is not None
    assert carried.seed.dst.data == "s"


def test_combine_read_is_recorded():
    """FoldCombineIntoReduce: the ``out[0] = s`` read after the loop is the combine."""
    sdfg = scalar_sum.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    carried = by_container(loop)["s"]
    assert carried.combine is not None
    assert carried.combine.src.data == "s"


@dace.program
def any_per_row(g: dace.bool_[KL, NC], flag: dace.bool_[KL]):
    for k in range(KL):
        for c in range(NC):
            if g[k, c]:
                flag[k] = True


def test_truth_store_is_carried_under_guard():
    """ConstantStoreToLogicalReduction: a guarded ``True`` store is carried with no accumulator read."""
    sdfg = any_per_row.to_sdfg(simplify=True)
    inner = next(loop for loop in loops_of(sdfg) if loop.loop_variable == "c")
    carried = by_container(inner)["flag"]
    assert not mentions_prev(carried.update)
    assert carried.guard is not None
    assert carried.read_in_body is False


@dace.program
def argmax(a: dace.float64[N], out: dace.float64[2]):
    best = a[0]
    index = 0
    for i in range(N):
        if a[i] > best:
            best = a[i]
            index = i
    out[0] = best
    out[1] = float(index)


def test_argmax_pair_is_carried() -> None:
    """arg-reduction phase: the best value updates under the comparison guard (the index rides symbols)."""
    sdfg = argmax.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    table = by_container(loop)
    assert table["best"].guard is not None
    assert table["best"].read_in_body is False


@dace.program
def capture(a: dace.float64[N], out_index: dace.int64[1], out_value: dace.float64[1]):
    out_index[0] = -1
    out_value[0] = -1.0
    for i in range(N):
        if a[i] > 0.9:
            out_index[0] = i
            out_value[0] = a[i]
            break


def test_early_exit_record_is_carried():
    """The find-first row: the recorded index is carried under the hit guard."""
    sdfg = capture.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    carried = by_container(loop)["out_index"]
    assert carried.guard is not None
    assert carried.read_in_body is False


@dace.program
def running_prefix(b: dace.float64[N], a: dace.float64[N], out: dace.float64[1]):
    s = 0.0
    for i in range(N):
        a[i] = s
        s = s + b[i]
    out[0] = s


def test_extra_read_marks_scan():
    """A value the body reads beyond its update (``a[i] = s``) is a scan, not a reduction."""
    sdfg = running_prefix.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    table = by_container(loop)
    assert table["s"].read_in_body is True
    assert "a" not in table


@dace.program
def plain_copy(a: dace.float64[N], b: dace.float64[N]):
    for i in range(N):
        b[i] = a[i] + 1.0


def test_plain_indexed_store_is_not_carried():
    """A loop-indexed store of a fresh value is carried by no iteration."""
    sdfg = plain_copy.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    assert by_container(loop) == {}


def test_classify_plain_reduce():
    """LoopToReduce: ``s = s + a[i]`` is a plain reduction."""
    sdfg = scalar_sum.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    assert classify(by_container(loop)["s"]) is Row.REDUCE


def test_classify_masked_reduce():
    """The masked row and the masked-reduction row: a guarded fold is masked."""
    sdfg = guarded_sum.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    assert classify(by_container(loop)["s"]) is Row.MASKED_REDUCE
    sdfg = masked_accumulation.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    assert classify(by_container(loop)["y"]) is Row.MASKED_REDUCE


def test_classify_opaque_guard_is_masked():
    """An opaque guard still guards: a fold under ``symbol("guard")`` is masked, never plain."""
    sdfg = scalar_sum.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    assert classify(by_container(loop)["s"]) is Row.REDUCE
    opaque = dataclasses.replace(by_container(loop)["s"], guard=symbolic.pystr_to_symbolic("guard"))
    assert classify(opaque) is Row.MASKED_REDUCE


def test_lift_opaque_guard_refuses_instead_of_crashing():
    """An unparseable guard is opaque: the masked row reaches a member that refuses it, never a parser that raises."""
    sdfg = guarded_sum.to_sdfg(simplify=True)
    block = next(b for b in sdfg.all_control_flow_blocks(recursive=True) if isinstance(b, ConditionalBlock))
    condition, branch = block.branches[0]
    assert condition is not None
    block.branches[0] = (CodeBlock("a @ a"), branch)
    LiftReductions().apply_pass(sdfg, {})
    sdfg.validate()


def test_classify_array_reduce():
    """The array row's probe member: an in-place slice update is an array reduction."""
    sdfg = boxes.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    assert classify(by_container(loop)["out"]) is Row.ARRAY_REDUCE
    sdfg = rowsum.to_sdfg(simplify=True)
    ForwardValues(scopes=False).apply_pass(sdfg, {})
    (loop,) = loops_of(sdfg)
    assert classify(by_container(loop)["out"]) is Row.ARRAY_REDUCE


def test_classify_arg_reduce() -> None:
    """arg-reduction phase: the ``best`` value a guard compares against is an arg reduction (the index rides a symbol)."""
    sdfg = argmax.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    table = by_container(loop)
    assert classify(table["best"]) is Row.ARG_REDUCE
    assert "index" not in table


@dace.program
def argmax_array_index(a: dace.float64[N], out_best: dace.float64[1], out_index: dace.int64[1]):
    best = a[0]
    for i in range(N):
        if a[i] > best:
            best = a[i]
            out_index[0] = i
    out_best[0] = best


def test_classify_arg_reduce_pair() -> None:
    """arg-reduction phase with an array index: both halves of the ``(best, index)`` pair are an arg reduction."""
    sdfg = argmax_array_index.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    table = by_container(loop)
    assert classify(table["best"]) is Row.ARG_REDUCE
    assert classify(table["out_index"]) is Row.ARG_REDUCE


def test_classify_logical():
    """ConstantStoreToLogicalReduction: a guarded ``True`` store is a logical reduction."""
    sdfg = any_per_row.to_sdfg(simplify=True)
    inner = next(loop for loop in loops_of(sdfg) if loop.loop_variable == "c")
    assert classify(by_container(inner)["flag"]) is Row.LOGICAL


def test_classify_find_first():
    """The find-first row: the index and the value an early-exit loop records are find-first."""
    sdfg = capture.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    table = by_container(loop)
    assert classify(table["out_index"]) is Row.FIND_FIRST
    assert classify(table["out_value"]) is Row.FIND_FIRST


def test_classify_scan_is_none():
    """A value the body reads beyond its update is a scan, not a reduction."""
    sdfg = running_prefix.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    assert classify(by_container(loop)["s"]) is None


def test_classify_unguarded_store_is_none():
    """An unguarded store of a fresh value last-wins instead of folding: no row."""
    sdfg = capture.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    plain = dataclasses.replace(by_container(loop)["out_value"], guard=None)
    assert classify(plain) is None


@dace.program
def max_from_one(a: dace.float64[N], result: dace.float64[1]):
    x = a[0]
    for i in range(1, N):
        if a[i] > x:
            x = a[i]
    result[0] = x


@dace.program
def guarded_slice(offsets: dace.int64[NB], vals: dace.float64[NB, P, Q], out: dace.float64[NT]):
    for b in range(NB):
        o = offsets[b]
        if b > 0:
            row = np.sum(vals[b, :, :], axis=1)
            out[o : o + P] = out[o : o + P] + row


def test_lift_plain_reduce():
    """REDUCE: ``s = s + a[i]`` becomes one ``Reduce``, the loop and seed go, values match."""
    sdfg = scalar_sum.to_sdfg(simplify=True)
    assert LiftReductions().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    assert num_reduces(sdfg) == 1
    assert loops_of(sdfg) == []

    n = 16
    rng = np.random.default_rng(12)
    a = rng.standard_normal(n)
    out = np.zeros(1)
    sdfg(a=a, out=out, N=n)
    assert np.isclose(out[0], a.sum())


def test_cyclic_guard_bindings_refuse_instead_of_recursing():
    """A cyclic interstate binding is unresolved and cannot leak into a masked tasklet."""
    sdfg = guarded_sum.to_sdfg(simplify=True)
    sdfg.add_symbol("b_index", dace.float64)
    (loop,) = loops_of(sdfg)
    match = conditional_match(loop, sdfg)
    assert match is not None
    start = loop.start_block
    (edge,) = list(loop.edges())
    target = edge.dst
    mid = loop.add_state("mid_empty", is_start_block=False)
    loop.remove_edge(edge)
    loop.add_edge(start, mid, InterstateEdge(assignments={"a_index": "b_index"}))
    loop.add_edge(mid, target, InterstateEdge(assignments={"b_index": "a_index"}))
    match = dataclasses.replace(match, cond_codeblock=CodeBlock("a_index > 0"))
    assert resolve_guard_cond(match, sdfg, {}) is None
    assert MaskGuards().apply_pass(sdfg, {}) is None
    sdfg.validate()
    assert MaskGuards().apply_pass(sdfg, {}) is None
    sdfg.validate()


def test_lift_masked_reduce():
    """MASKED_REDUCE: ``if a[i] > 0: s = s + a[i]`` loses its guard for a masked tasklet, values match."""
    sdfg = guarded_sum.to_sdfg(simplify=True)
    assert LiftReductions().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    assert num_conditionals(sdfg) == 0
    bodies = [n.code.as_string for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.Tasklet)]
    assert any("if " in b and "else" in b for b in bodies), "expected a masked (ternary) tasklet"

    n = 16
    rng = np.random.default_rng(13)
    a = rng.standard_normal(n)
    out = np.zeros(1)
    sdfg(a=a, out=out, N=n)
    assert np.isclose(out[0], float(a[a > 0].sum()))


def test_lift_masked_coefficient():
    """MASKED_REDUCE: a guard on the coefficient becomes a masked read, the accumulation stays, values match."""
    sdfg = masked_accumulation.to_sdfg(simplify=True)
    assert LiftReductions().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    assert num_conditionals(sdfg) == 0
    assert len(loops_of(sdfg)) == 1

    k = 8
    rng = np.random.default_rng(14)
    c = rng.standard_normal(k)
    x = rng.standard_normal(k)
    y = np.zeros(1)
    sdfg(y=y, c=c, x=x, K=k)
    assert np.isclose(y[0], -float(np.sum(c[c > 0] * x[c > 0])))


def test_lift_chained_fuses():
    """REDUCE with two updates: the chained re-association fuses them, values match (S4/S9 finish the lift)."""
    sdfg = chained.to_sdfg(simplify=True)
    assert LiftReductions().apply_pass(sdfg, {}) is not None
    sdfg.validate()

    n = 12
    rng = np.random.default_rng(15)
    c, d = rng.random(n), rng.random(n)
    s, a, b = np.zeros(1), np.zeros(n), np.zeros(n)
    sdfg(s=s, a=a, b=b, c=c, d=d, N=n)
    assert np.isclose(s[0], float(3 * c.sum() + 2 * d.sum()))


def test_lift_array_reduce():
    """ARRAY_REDUCE: the mapped in-place update becomes a WCR write at concrete extents, values match."""
    sdfg = rowsum.to_sdfg(simplify=True)
    sdfg.replace("K", "5")
    sdfg.replace("N", "7")
    assert LiftReductions().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    assert num_wcr(sdfg) >= 1

    rng = np.random.default_rng(16)
    b = rng.standard_normal((5, 7))
    out = np.full(7, -123.0)
    sdfg(b=b.copy(), out=out)
    assert np.allclose(out, b.sum(axis=0))


def test_lift_array_refuses_symbolic():
    """ARRAY_REDUCE keeps its cost refusal: at symbolic extents nothing becomes WCR and the loop stays."""
    sdfg = rowsum.to_sdfg(simplify=True)
    LiftReductions().apply_pass(sdfg, {})
    sdfg.validate()
    assert num_wcr(sdfg) == 0
    assert len(loops_of(sdfg)) == 1


def test_lift_arg_reduce():
    """ARG_REDUCE: ``if a[i] > x: x = a[i]`` becomes one ``Reduce``, values match."""
    sdfg = max_from_one.to_sdfg(simplify=True)
    assert LiftReductions().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    assert num_reduces(sdfg) == 1
    assert loops_of(sdfg) == []

    n = 16
    rng = np.random.default_rng(17)
    a = rng.standard_normal(n)
    result = np.zeros(1)
    sdfg(a=a, result=result, N=n)
    assert np.isclose(result[0], a.max())


def test_lift_logical():
    """LOGICAL: the guarded ``True`` store becomes a logical WCR, values match."""
    sdfg = any_per_row.to_sdfg(simplify=True)
    assert LiftReductions().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    assert any(
        getattr(edge.data, "wcr", None) == "lambda a, b: a or b"
        for edge, _ in sdfg.all_edges_recursive()
        if edge.data is not None
    ), "expected the or-WCR of the True store"

    kl, nc = 4, 6
    rng = np.random.default_rng(18)
    g = rng.random((kl, nc)) > 0.5
    flag = np.zeros(kl, dtype=np.bool_)
    sdfg(g=g, flag=flag, KL=kl, NC=nc)
    assert np.array_equal(flag, g.any(axis=1))


def test_lift_find_first():
    """FIND_FIRST: the early-exit record becomes one ``FindFirst``, values match with and without a hit."""
    sdfg = capture.to_sdfg(simplify=True)
    assert LiftFindFirst().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    assert num_find_firsts(sdfg) == 1

    n = 9
    a = np.full(n, 0.1)
    a[5] = 0.95
    out_index = np.zeros(1, dtype=np.int64)
    out_value = np.zeros(1)
    sdfg(a=a, out_index=out_index, out_value=out_value, N=n)
    assert out_index[0] == 5
    assert np.isclose(out_value[0], 0.95)

    a = np.full(n, 0.1)
    out_index = np.zeros(1, dtype=np.int64)
    out_value = np.zeros(1)
    sdfg(a=a, out_index=out_index, out_value=out_value, N=n)
    assert out_index[0] == -1
    assert np.isclose(out_value[0], -1.0)


def test_lift_guarded_slice_is_array():
    """A guarded fold into a slice is an array reduction (the mask row is for scalars); S5/S6 lift it."""
    sdfg = guarded_slice.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    assert classify(by_container(loop)["out"]) is Row.ARRAY_REDUCE
    LiftReductions().apply_pass(sdfg, {})
    sdfg.validate()
    assert num_wcr(sdfg) == 0
    assert len(loops_of(sdfg)) == 1


def test_lift_ignores_scans_and_copies():
    """A scan and an elementwise copy plan no row and gain no Reduce, WCR or FindFirst."""
    for prog in (running_prefix, plain_copy):
        sdfg = prog.to_sdfg(simplify=True)
        LiftReductions().apply_pass(sdfg, {})
        sdfg.validate()
        assert LiftReductions().reduction_plan(sdfg, {}) == []
        assert num_reduces(sdfg) == 0
        assert num_find_firsts(sdfg) == 0
        assert num_wcr(sdfg) == 0


@dace.program
def or_carrier_with_observer(c: dace.bool_[N], seen: dace.int64[N], out: dace.bool_[1]):
    flag = np.zeros(1, dtype=np.bool_)
    flag[0] = False
    for i in range(N):
        if flag[0]:
            seen[i] = 1
        flag[0] = flag[0] or c[i]
    out[0] = flag[0]


# Reproducer: an or-carrier whose value a branch condition also reads (through a second alias) became a WCR and the
# loop was parallelized, so ``seen`` lost its prefix-or dependence.
def test_or_carrier_observed_by_a_condition_stays_sequential():
    sdfg = or_carrier_with_observer.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True)
    c = np.zeros(17, dtype=np.bool_)
    c[[3, 11]] = True
    seen = np.zeros(17, dtype=np.int64)
    out = np.zeros(1, dtype=np.bool_)
    sdfg(c=c, seen=seen, out=out, N=17)
    assert np.array_equal(seen, (np.cumsum(c) - c > 0).astype(np.int64))
    assert out[0]


if __name__ == "__main__":
    test_scalar_sum_is_carried_without_guard()
    test_copy_chain_resolves_to_the_accumulator()
    test_guarded_sum_carries_its_guard()
    test_coefficient_guard_is_carried()
    test_chained_updates_share_one_carried()
    test_in_place_slice_update_is_carried()
    test_mapped_update_is_carried_before_specialization()
    test_identity_seed_is_recorded()
    test_combine_read_is_recorded()
    test_truth_store_is_carried_under_guard()
    test_argmax_pair_is_carried()
    test_early_exit_record_is_carried()
    test_extra_read_marks_scan()
    test_plain_indexed_store_is_not_carried()
    test_classify_plain_reduce()
    test_classify_masked_reduce()
    test_classify_opaque_guard_is_masked()
    test_lift_opaque_guard_refuses_instead_of_crashing()
    test_classify_array_reduce()
    test_classify_arg_reduce()
    test_classify_arg_reduce_pair()
    test_classify_logical()
    test_classify_find_first()
    test_classify_scan_is_none()
    test_classify_unguarded_store_is_none()
    test_cyclic_guard_bindings_refuse_instead_of_recursing()
    test_lift_plain_reduce()
    test_lift_masked_reduce()
    test_lift_masked_coefficient()
    test_lift_chained_fuses()
    test_lift_array_reduce()
    test_lift_array_refuses_symbolic()
    test_lift_arg_reduce()
    test_lift_logical()
    test_lift_find_first()
    test_lift_guarded_slice_is_array()
    test_lift_ignores_scans_and_copies()
    test_or_carrier_observed_by_a_condition_stays_sequential()


# Reproducer: dace-fortran CI (run 48865387291) crashed in LiftReductions with "expecting bool or Boolean, not
# AND(if_cond_670, if_cond_674)": a branch condition parsed to DaCe's AND, and joining it with the enclosing guard
# through sympy.And raised.
def test_a_guard_parsed_to_dace_and_joins_with_an_enclosing_guard():
    inner = symbolic.pystr_to_symbolic("p and q")
    outer = symbolic.pystr_to_symbolic("c > 0")
    joined = join_guard(outer, inner)
    p, q, c = (symbolic.pystr_to_symbolic(name) for name in ("p", "q", "c"))
    yes, no = sympy.true, sympy.false
    for values, expected in (
        ({p: yes, q: yes, c: 1}, True),
        ({p: yes, q: no, c: 1}, False),
        ({p: yes, q: yes, c: 0}, False),
    ):
        assert bool(symbolic.refold_booleans(joined.subs(values))) is expected
