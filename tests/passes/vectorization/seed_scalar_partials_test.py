# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A reduction in a map the vectorizer leaves scalar starts its private partial at the identity."""

import numpy as np
import pytest

import dace
from dace.dtypes import ScheduleType
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA
from dace.transformation.passes.vectorization.seed_scalar_partials import SeedScalarPartials, unset_partials
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim

ROWS, COLS = 5, 13
#: The fold, its start value and NumPy's version of it.
FOLDS = {"sum": ("p + q", "0", np.sum), "prod": ("p * q", "1", np.prod), "max": ("max(p, q)", "-1000000", np.max)}


def row_folds(fold: str, exits: int, dtype: dace.typeclass) -> dace.SDFG:
    """``map r: acc = start; map i: v = -a[r, i]; map j: acc = fold(acc, v * a[j, i]); out[r] = acc``. ``v`` keeps
    the maps ``i`` and ``j`` apart, so the fold leaves through two map exits, which the vectorizer does not tile.
    With one exit there is no map ``i``: ``map j: acc = fold(acc, -a[r, 0] * a[j, 0])``."""
    op, start = FOLDS[fold][:2]
    sdfg = dace.SDFG(f"row_folds_{fold}_{exits}_{dtype.to_string()}")
    sdfg.add_array("a", [ROWS, COLS], dtype)
    sdfg.add_array("out", [ROWS], dtype)
    sdfg.add_scalar("v", dtype, transient=True)
    sdfg.add_transient("acc", [1], dtype, storage=dace.StorageType.Register)
    state = sdfg.add_state()
    rows, rows_exit = state.add_map("rows", {"r": f"0:{ROWS}"}, schedule=ScheduleType.CPU_Multicore)
    folded, folded_exit = state.add_map("fold", {"j": f"0:{ROWS}"}, schedule=ScheduleType.Sequential)
    init = state.add_tasklet("init", {}, {"y"}, f"y = {start}")
    negate = state.add_tasklet("negate", {"x"}, {"y"}, "y = -x")
    mult = state.add_tasklet("mult", {"p", "q"}, {"y"}, "y = p * q")
    first, last, v, a = (state.add_access(name) for name in ("acc", "acc", "v", "a"))
    state.add_nedge(rows, init, dace.Memlet())
    state.add_edge(init, "y", first, None, dace.Memlet("acc[0]"))
    outer: tuple[list, list] = ([], [])
    column = "0"
    if exits == 2:
        cols, cols_exit = state.add_map("cols", {"i": f"0:{COLS}"}, schedule=ScheduleType.Sequential)
        outer, column = ([cols], [cols_exit]), "i"
    state.add_nedge(first, outer[0][0] if exits == 2 else negate, dace.Memlet())
    state.add_memlet_path(a, rows, *outer[0], negate, dst_conn="x", memlet=dace.Memlet(f"a[r, {column}]"))
    state.add_edge(negate, "y", v, None, dace.Memlet("v[0]"))
    state.add_memlet_path(v, folded, mult, dst_conn="p", memlet=dace.Memlet("v[0]"))
    state.add_memlet_path(a, rows, *outer[0], folded, mult, dst_conn="q", memlet=dace.Memlet(f"a[j, {column}]"))
    memlet = dace.Memlet("acc[0]", wcr=f"lambda p, q: {op}")
    state.add_memlet_path(mult, folded_exit, *outer[1], last, src_conn="y", memlet=memlet)
    state.add_memlet_path(last, rows_exit, state.add_write("out"), memlet=dace.Memlet("out[r]", other_subset="0"))
    sdfg.validate()
    return sdfg


# Reproducer: the partial kept an undefined start value, so C++ returned wrong row sums, and the Triton kernel of
# tile_fixes_test's rows_through_buffer raised NameError ``__acc_out_1``
@pytest.mark.parametrize("dtype", [dace.float64, dace.int64])
@pytest.mark.parametrize("exits", [1, 2])
@pytest.mark.parametrize("fold", list(FOLDS))
def test_a_vectorized_fold_matches_numpy_whether_or_not_its_map_tiles(fold, exits, dtype):
    sdfg = row_folds(fold, exits, dtype)
    VectorizeCPUMultiDim(VectorizeConfig(widths=(4,), target_isa=ISA.SCALAR)).apply_pass(sdfg, {})
    assert not list(unset_partials(sdfg))

    rng = np.random.default_rng(3)
    # Ones only for the integers, whose product then neither overflows nor vanishes
    a = rng.choice([-1, 1], (ROWS, COLS)) if dtype == dace.int64 else rng.random((ROWS, COLS)) + 0.3
    a = a.astype(dtype.type)
    out = np.zeros(ROWS, dtype.type)
    sdfg(a=a, out=out)
    terms = -a[:, None, :] * a[None, :, :] if exits == 2 else -a[:, None, :1] * a[None, :, :1]
    np.testing.assert_allclose(out, FOLDS[fold][2](terms, axis=(1, 2)), rtol=1e-12)


def test_a_partial_only_a_branch_folds_into_is_set_when_the_branch_is_not_taken():
    """``map i: p = 0; if a[i] > 0: p += a[i]; total += p``, with the fold and the branch in a nested SDFG."""
    body = dace.SDFG("positive_part")
    body.add_array("a", [COLS], dace.float64)
    body.add_array("p", [1], dace.float64)
    body.add_symbol("i", dace.int64)
    entry_block = body.add_state("before", is_start_block=True)
    guard = ConditionalBlock("guard", body, body)
    branch = ControlFlowRegion("positive", body, guard)
    guard.add_branch(CodeBlock("a[i] > 0"), branch)
    fold = branch.add_state("fold", is_start_block=True)
    load = fold.add_tasklet("load", {"x"}, {"y"}, "y = x")
    fold.add_edge(fold.add_read("a"), None, load, "x", dace.Memlet("a[i]"))
    fold.add_edge(load, "y", fold.add_write("p"), None, dace.Memlet("p[0]", wcr="lambda x, y: x + y"))
    body.add_node(guard)
    body.add_edge(entry_block, guard, dace.InterstateEdge())

    sdfg = dace.SDFG("positive_sum")
    sdfg.add_array("a", [COLS], dace.float64)
    sdfg.add_array("total", [1], dace.float64)
    sdfg.add_scalar("partial", dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("sum", {"i": f"0:{COLS}"}, schedule=ScheduleType.Sequential)
    nest = state.add_nested_sdfg(body, ["a"], ["p"], {"i": "i"})
    partial = state.add_access("partial")
    state.add_memlet_path(state.add_read("a"), entry, nest, dst_conn="a", memlet=dace.Memlet(f"a[0:{COLS}]"))
    state.add_edge(nest, "p", partial, None, dace.Memlet("partial[0]"))
    memlet = dace.Memlet("total[0]", wcr="lambda x, y: x + y")
    state.add_memlet_path(partial, exit_node, state.add_write("total"), memlet=memlet)

    assert SeedScalarPartials().apply_pass(sdfg, {}) == 1
    assert SeedScalarPartials().apply_pass(sdfg, {}) is None
    sdfg.validate()
    a = np.random.default_rng(5).random(COLS) - 0.5
    total = np.zeros(1)
    sdfg(a=a, total=total)
    np.testing.assert_allclose(total, a[a > 0].sum(), rtol=1e-12)


def test_two_partials_of_one_nested_sdfg_are_both_set():
    """``map i: p = 0; q = 0; p += a[i]; q += a[i] ** 2``: the start states of ``p`` and ``q`` follow each other."""
    body = dace.SDFG("two_folds")
    body.add_array("a", [COLS], dace.float64)
    body.add_symbol("i", dace.int64)
    inner = body.add_state()
    sdfg = dace.SDFG("two_sums")
    sdfg.add_array("a", [COLS], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("sum", {"i": f"0:{COLS}"}, schedule=ScheduleType.Sequential)
    nest = state.add_nested_sdfg(body, ["a"], ["p", "q"], {"i": "i"})
    state.add_memlet_path(state.add_read("a"), entry, nest, dst_conn="a", memlet=dace.Memlet(f"a[0:{COLS}]"))
    for name, code in (("p", "y = x"), ("q", "y = x * x")):
        body.add_array(name, [1], dace.float64)
        fold = inner.add_tasklet(name, {"x"}, {"y"}, code)
        inner.add_edge(inner.add_read("a"), None, fold, "x", dace.Memlet("a[i]"))
        inner.add_edge(fold, "y", inner.add_write(name), None, dace.Memlet(f"{name}[0]", wcr="lambda x, y: x + y"))
        sdfg.add_array(f"total_{name}", [1], dace.float64)
        sdfg.add_scalar(f"partial_{name}", dace.float64, transient=True)
        partial = state.add_access(f"partial_{name}")
        state.add_edge(nest, name, partial, None, dace.Memlet(f"partial_{name}[0]"))
        memlet = dace.Memlet(f"total_{name}[0]", wcr="lambda x, y: x + y")
        state.add_memlet_path(partial, exit_node, state.add_write(f"total_{name}"), memlet=memlet)

    assert SeedScalarPartials().apply_pass(sdfg, {}) == 2
    sdfg.validate()
    a = np.random.default_rng(6).random(COLS)
    total_p, total_q = np.zeros(1), np.zeros(1)
    sdfg(a=a, total_p=total_p, total_q=total_q)
    np.testing.assert_allclose([total_p[0], total_q[0]], [a.sum(), (a * a).sum()], rtol=1e-12)


if __name__ == "__main__":
    test_two_partials_of_one_nested_sdfg_are_both_set()
    test_a_partial_only_a_branch_folds_into_is_set_when_the_branch_is_not_taken()
    for fold_name in FOLDS:
        for exit_count in (1, 2):
            for element in (dace.float64, dace.int64):
                test_a_vectorized_fold_matches_numpy_whether_or_not_its_map_tiles(fold_name, exit_count, element)
