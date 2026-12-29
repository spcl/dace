# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""What canonicalization assumes of a symbol, stated by the caller or taken by a pass without a proof, is a fact of the
SDFG that every call checks, wherever it was taken, and no state of the program."""

import numpy as np
import pytest
import sympy

import dace
from dace import PremiseKind as P
from dace import subsets, symbolic
from dace.codegen.premises import program_premises
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.sdfg.symbol_scopes import readable_on_entry
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.canonicalize.untile_loops import UntileLoops
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.scalar_to_symbol import ScalarToSymbolPromotion

N = dace.symbol("N", dtype=dace.int64)
K = dace.symbol("K", dtype=dace.int64)
BS = dace.symbol("BS", dtype=dace.int64)

EVEN_TILE = symbolic.Relation(symbolic.RelationKind.DIVIDES, sympy.Integer(2), BS)


@dace.program
def axpy(a: dace.float64, x: dace.float64[N], y: dace.float64[N]):
    for i in dace.map[0:N]:
        y[i] = a * x[i] + y[i]


def axpy_sdfg() -> dace.SDFG:
    sdfg = axpy.to_sdfg(simplify=True)
    sdfg.add_premise("N", P.NONNEGATIVE)
    return sdfg


def test_a_broken_symbol_premise_raises_and_the_program_has_no_guard_state():
    sdfg = axpy_sdfg()
    canonicalize(sdfg)
    canonicalize(sdfg)
    assert not [n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.Tasklet) and n.side_effects]
    rng = np.random.default_rng(42)
    x, y = rng.random(16), rng.random(16)
    ref = 2.0 * x + y
    compiled = sdfg.compile()
    compiled(a=2.0, x=x, y=y, N=16)
    assert np.allclose(y, ref)
    with pytest.raises(ValueError, match="0 <= N .*does not hold for N=-1"):
        compiled(a=2.0, x=x, y=y, N=-1)


@pytest.mark.gpu
def test_a_broken_symbol_premise_raises_before_a_kernel_is_launched():
    import cupy

    sdfg = axpy_sdfg()
    sdfg.name = "axpy_gpu"
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu")
    x, y = cupy.arange(16.0), cupy.ones(16)
    compiled = sdfg.compile()
    compiled(a=2.0, x=x, y=y, N=16)
    assert np.array_equal(y.get(), 2.0 * np.arange(16.0) + 1.0)
    with pytest.raises(ValueError, match="0 <= N .*does not hold for N=-1"):
        compiled(a=2.0, x=x, y=y, N=-1)


def test_a_symbol_read_only_by_a_branch_is_not_checked():
    """fuse_move_ifs: ``if K > 0`` is written for negative ``K``, which no size or index assumes nonnegative."""

    @dace.program
    def branch(x: dace.float64[N], y: dace.float64[N]):
        if K > 0:
            y[:] = x
        else:
            y[:] = -x

    sdfg = branch.to_sdfg(simplify=True)
    sdfg.add_premise("N", P.NONNEGATIVE)
    canonicalize(sdfg)
    x, y = np.arange(4, dtype=np.float64), np.zeros(4)
    sdfg(x=x, y=y, N=4, K=-1)
    assert np.array_equal(y, -x)


def test_a_positive_symbol_is_refused_at_zero():
    """A positive size lets canonicalization drop empty-range guards, so zero breaks it (cegterg's ``nkb = 0``)."""
    sdfg = axpy.to_sdfg(simplify=True)
    sdfg.add_premise("N", P.POSITIVE)
    sdfg.add_premise("N", P.NONNEGATIVE)
    assert sdfg.symbol_repo.predicates["N"] == {symbolic.Predicate.POSITIVE}
    with pytest.raises(ValueError, match="0 < N"):
        sdfg(a=2.0, x=np.zeros(1), y=np.zeros(1), N=0)


def unproven_map_bounds(sdfg: dace.SDFG) -> set[str]:
    """The symbols of map ranges the facts of their SDFG do not prove nonnegative."""
    return {
        str(s)
        for n, parent in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.MapEntry)
        for rng in n.map.range.ndrange()
        for bound in rng
        for s in sympy.sympify(bound).free_symbols
        if str(s) in parent.sdfg.symbols and not symbolic.provably_nonnegative(s, parent.sdfg.facts())
    }


def test_a_reparsed_map_bound_keeps_the_premise():
    """The premise is a fact of the SDFG, not of the symbol objects, so a bound a later stage re-parses keeps it."""
    sdfg = axpy_sdfg()
    canonicalize(sdfg)
    (entry,) = [n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    entry.map.range = subsets.Range.from_string(str(entry.map.range))
    assert not unproven_map_bounds(sdfg)


def test_a_nonnegative_scalar_argument_promoted_to_a_symbol_stays_nonnegative():
    @dace.program
    def strided(n: dace.int64, x: dace.float64[N]):
        for i in range(0, N, n):
            x[i] = 1.0

    sdfg = strided.to_sdfg(simplify=False)
    sdfg.add_premise("n", P.NONNEGATIVE)
    promote = ScalarToSymbolPromotion()
    promote.transients_only = False
    assert "n" in promote.apply_pass(sdfg, {})
    assert symbolic.Predicate.NONNEGATIVE in sdfg.symbol_repo.predicates["n"]


def tiled_copy(sdfg: dace.SDFG) -> None:
    """``for i in range(0, N, BS): for ii in range(i, min(N, i + BS), 2): b[ii] = a[ii]``, one loop over
    ``range(0, N, 2)`` if 2 divides ``BS``."""
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    outer = LoopRegion("tiles", "i < N", "i", "i = 0", "i = i + BS")
    inner = LoopRegion("points", "ii < min(N, i + BS)", "ii", "ii = i", "ii = ii + 2")
    sdfg.add_node(outer, is_start_block=True)
    outer.add_node(inner, is_start_block=True)
    state = inner.add_state("copy", is_start_block=True)
    tasklet = state.add_tasklet("copy", {"x"}, {"y"}, "y = x")
    state.add_edge(state.add_read("a"), None, tasklet, "x", dace.Memlet("a[ii]"))
    state.add_edge(tasklet, "y", state.add_write("b"), None, dace.Memlet("b[ii]"))


def nested_tiled_copy(tile: str) -> tuple[dace.SDFG, dace.SDFG]:
    """:func:`tiled_copy` in a nested SDFG whose tile ``BS`` is the caller's ``tile``, under a loop over ``t``."""
    inner = dace.SDFG("tiled_inner")
    for name in ("N", "BS"):
        inner.add_symbol(name, dace.int64)
    tiled_copy(inner)
    sdfg = dace.SDFG(f"tiled_outer_{tile}")
    for name in ("N", "T"):
        sdfg.add_symbol(name, dace.int64)
    for name in ("a", "b"):
        sdfg.add_array(name, [N], dace.float64)
    loop = LoopRegion("sweeps", "t < 3", "t", "t = 2", "t = t + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("call", is_start_block=True)
    node = state.add_nested_sdfg(inner, {"a"}, {"b"}, {"N": "N", "BS": tile})
    state.add_edge(state.add_read("a"), None, node, "a", dace.Memlet("a[0:N]"))
    state.add_edge(node, "b", state.add_write("b"), None, dace.Memlet("b[0:N]"))
    sdfg.validate()
    return sdfg, inner


# Reproducer: the divisibility an untiled nest rests on lived in an attribute of the SDFG object, so neither a nested
# SDFG's nor a loaded SDFG's was checked
def test_what_untiling_assumes_in_a_nested_sdfg_is_checked_on_every_call_of_a_loaded_program():
    sdfg, inner = nested_tiled_copy("T")
    assert UntileLoops().apply_pass(sdfg, {}) == 1
    assert list(inner.symbol_repo.runtime_premises) == [EVEN_TILE]
    loaded = dace.SDFG.from_json(sdfg.to_json())
    assert program_premises(loaded) == [EVEN_TILE.replaced({"BS": symbolic.pystr_to_symbolic("T")})]
    a, b = np.arange(1.0, 9.0), np.zeros(8)
    loaded(a=a, b=b, N=8, T=4)
    assert np.array_equal(b, np.where(np.arange(8) % 2 == 0, a, 0.0))
    with pytest.raises(ValueError, match="2 divides T"):
        loaded(a=a, b=b, N=8, T=3)


def test_untiling_refuses_an_assumption_the_entry_cannot_check():
    """The tile is the iterator of a loop around the nested SDFG: no value of it is known at the call."""
    sdfg, inner = nested_tiled_copy("t")
    assert not readable_on_entry(inner, {"BS"}) and readable_on_entry(inner, {"N"})
    assert UntileLoops().apply_pass(sdfg, {}) is None
    assert program_premises(sdfg) == []


def test_canonicalization_keeps_the_symbol_only_an_assumption_names():
    """Untiling leaves no use of the tile ``BS`` but its assumption, which pruning unused symbols must not undeclare."""
    sdfg = dace.SDFG("tiled_top")
    for name in ("N", "BS"):
        sdfg.add_symbol(name, dace.int64)
    tiled_copy(sdfg)
    canonicalize(sdfg, validate=True)
    assert EVEN_TILE in program_premises(sdfg)
    with pytest.raises(ValueError, match="2 divides BS"):
        sdfg(a=np.zeros(8), b=np.zeros(8), N=8, BS=3)


if __name__ == "__main__":
    test_a_broken_symbol_premise_raises_and_the_program_has_no_guard_state()
    # test_a_broken_symbol_premise_raises_before_a_kernel_is_launched() needs a GPU
    test_a_symbol_read_only_by_a_branch_is_not_checked()
    test_a_positive_symbol_is_refused_at_zero()
    test_a_reparsed_map_bound_keeps_the_premise()
    test_a_nonnegative_scalar_argument_promoted_to_a_symbol_stays_nonnegative()
    test_what_untiling_assumes_in_a_nested_sdfg_is_checked_on_every_call_of_a_loaded_program()
    test_untiling_refuses_an_assumption_the_entry_cannot_check()
    test_canonicalization_keeps_the_symbol_only_an_assumption_names()
