# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for :func:`carried_values` and :func:`classify`: one test program per reduction member, one per row."""

import dataclasses

import numpy as np
import sympy

import dace
from dace import symbolic
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.fold_scalar_read_copies import FoldScalarReadCopies
from dace.transformation.passes.canonicalize.idiom_recognition.carried import (
    ACC_PREV,
    Row,
    carried_values,
    classify,
)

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
    """LoopToConditionalReduce: the update runs only where ``a[i] > 0`` holds."""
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
    """MaskGuardedAccumulation: a guarded ``y -= c * x`` still carries ``y``."""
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
    """CarriedAccumulationToWCR: ``out[s] = out[s] + r`` at a data slice is carried."""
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
    """LiftLoopCarriedReduction: the in-place map update is carried even at symbolic extents."""
    sdfg = rowsum.to_sdfg(simplify=True)
    FoldScalarReadCopies().apply_pass(sdfg, {})
    (loop,) = loops_of(sdfg)
    carried = by_container(loop)["out"]
    assert mentions_prev(carried.update)
    assert carried.read_in_body is False


def test_identity_seed_is_recorded():
    """FoldIdentitySeedIntoReduce: the ``s = 0`` store before the loop is the seed."""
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


def test_argmax_pair_is_carried():
    """ArgMaxLift: the best value updates under the comparison guard (the index rides symbols)."""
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
    """LiftBreakToFindFirst: the recorded index is carried under the hit guard."""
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
    """LoopToConditionalReduce and MaskGuardedAccumulation: a guarded fold is masked."""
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


def test_classify_array_reduce():
    """CarriedAccumulationToWCR and LiftLoopCarriedReduction: an in-place slice update is an array reduction."""
    sdfg = boxes.to_sdfg(simplify=True)
    (loop,) = loops_of(sdfg)
    assert classify(by_container(loop)["out"]) is Row.ARRAY_REDUCE
    sdfg = rowsum.to_sdfg(simplify=True)
    FoldScalarReadCopies().apply_pass(sdfg, {})
    (loop,) = loops_of(sdfg)
    assert classify(by_container(loop)["out"]) is Row.ARRAY_REDUCE


def test_classify_arg_reduce():
    """ArgMaxLift: the ``best`` value a guard compares against is an arg reduction (the index rides a symbol)."""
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


def test_classify_arg_reduce_pair():
    """ArgMaxLift with an array index: both halves of the ``(best, index)`` pair are an arg reduction."""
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
    """LiftBreakToFindFirst: the index and the value an early-exit loop records are find-first."""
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
    test_classify_array_reduce()
    test_classify_arg_reduce()
    test_classify_arg_reduce_pair()
    test_classify_logical()
    test_classify_find_first()
    test_classify_scan_is_none()
    test_classify_unguarded_store_is_none()
