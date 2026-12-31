# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A zero stored by one map ahead of a map whose per-iteration Reduce folds onto it becomes that Reduce's identity."""

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes.reduce import Reduce
from dace.sdfg import nodes
from dace.transformation.passes.canonicalize.reduce_absorbs_init import ReduceAbsorbsInit

N, M = (dace.symbol(s) for s in "NM")


def zero_then_row_sums(fill: float = 0.0, read_between: bool = False) -> dace.SDFG:
    """``s[i] = fill`` in one map, then ``s[i] += sum(a[i, :])`` as a Reduce without identity in a second map."""
    sdfg = dace.SDFG(f"reduce_absorbs_init_{str(fill).replace('.', '_')}_{read_between}")
    sdfg.add_array("a", [N, M], dace.float64)
    sdfg.add_array("s", [N], dace.float64)
    sdfg.add_array("copy", [N], dace.float64)
    state = sdfg.add_state()
    zeroed = state.add_access("s")
    state.add_mapped_tasklet(
        "init",
        {"i": "0:N"},
        {},
        f"o = {fill}",
        {"o": dace.Memlet("s[i]")},
        external_edges=True,
        output_nodes={"s": zeroed},
    )
    entry, exit_ = state.add_map("rows", {"i": "0:N"})
    reduce = state.add_reduce("lambda x, y: x + y", [1], None)
    state.add_memlet_path(state.add_read("a"), entry, reduce, dst_conn="_in", memlet=dace.Memlet("a[i, 0:M]"))
    summed = state.add_access("s")
    state.add_memlet_path(reduce, exit_, summed, src_conn="_out", memlet=dace.Memlet("s[i]"))
    state.add_nedge(zeroed, entry, dace.Memlet())
    if read_between:
        state.add_nedge(zeroed, state.add_write("copy"), dace.Memlet("s[0:N]"))
    sdfg.validate()
    return sdfg


def reduces(sdfg: dace.SDFG) -> list[Reduce]:
    return [n for st in sdfg.states() for n in st.nodes() if isinstance(n, Reduce)]


def run(sdfg: dace.SDFG, rows: int = 5, cols: int = 3) -> np.ndarray:
    a = np.random.default_rng(1).standard_normal((rows, cols))
    s = np.full(rows, 7.0)
    sdfg(a=a, s=s, copy=np.zeros(rows), N=rows, M=cols)
    assert np.allclose(s, a.sum(axis=1))
    return s


def tasklet_then_sum(fill: float = 0.0, read_between: bool = False) -> dace.SDFG:
    """``s = fill`` in one tasklet, then ``s += sum(a)`` as a Reduce without identity in the same scope."""
    sdfg = dace.SDFG(f"reduce_absorbs_tasklet_{str(fill).replace('.', '_')}_{read_between}")
    sdfg.add_array("a", [M], dace.float64)
    sdfg.add_array("s", [1], dace.float64)
    sdfg.add_array("copy", [1], dace.float64)
    state = sdfg.add_state()
    seed = state.add_tasklet("seed", {}, {"o": None}, f"o = {fill}")
    stored = state.add_access("s")
    state.add_edge(seed, "o", stored, None, dace.Memlet("s[0]"))
    reduce = state.add_reduce("lambda x, y: x + y", None, None)
    state.add_edge(state.add_read("a"), None, reduce, "_in", dace.Memlet("a[0:M]"))
    target = state.add_access("s")
    state.add_edge(reduce, "_out", target, None, dace.Memlet("s[0]"))
    state.add_nedge(stored, reduce, dace.Memlet())
    if read_between:
        reader = state.add_read("s")
        state.add_nedge(stored, reader, dace.Memlet())
        copy = state.add_tasklet("copy", {"v": None}, {"o": None}, "o = v")
        state.add_edge(reader, None, copy, "v", dace.Memlet("s[0]"))
        state.add_edge(copy, "o", state.add_write("copy"), None, dace.Memlet("copy[0]"))
        state.add_nedge(copy, reduce, dace.Memlet())
    sdfg.validate()
    return sdfg


def tasklet_then_int_min(fill: int) -> dace.SDFG:
    """``s = fill`` in one tasklet, then ``s = min(s, min(a))`` as an int64 Reduce without identity."""
    sdfg = dace.SDFG(f"reduce_absorbs_int_min_{fill}")
    sdfg.add_array("a", [M], dace.int64)
    sdfg.add_array("s", [1], dace.int64)
    state = sdfg.add_state()
    seed = state.add_tasklet("seed", {}, {"o": None}, f"o = {fill}")
    stored = state.add_access("s")
    state.add_edge(seed, "o", stored, None, dace.Memlet("s[0]"))
    reduce = state.add_reduce("lambda x, y: min(x, y)", None, None)
    state.add_edge(state.add_read("a"), None, reduce, "_in", dace.Memlet("a[0:M]"))
    state.add_edge(reduce, "_out", state.add_access("s"), None, dace.Memlet("s[0]"))
    state.add_nedge(stored, reduce, dace.Memlet())
    sdfg.validate()
    return sdfg


def test_zero_store_becomes_reduce_identity():
    sdfg = zero_then_row_sums()
    assert sdfg.apply_transformations_repeated(ReduceAbsorbsInit) == 1
    assert reduces(sdfg)[0].identity == 0
    assert sum(isinstance(n, nodes.MapEntry) for n in sdfg.start_state.nodes()) == 1
    run(sdfg)


def test_non_identity_store_is_kept():
    sdfg = zero_then_row_sums(fill=1.0)
    assert sdfg.apply_transformations_repeated(ReduceAbsorbsInit) == 0
    assert reduces(sdfg)[0].identity is None


def test_store_read_before_the_reduce_is_kept():
    sdfg = zero_then_row_sums(read_between=True)
    assert sdfg.apply_transformations_repeated(ReduceAbsorbsInit) == 0


def test_tasklet_zero_store_becomes_reduce_identity():
    sdfg = tasklet_then_sum()
    assert sdfg.apply_transformations_repeated(ReduceAbsorbsInit) == 1
    assert reduces(sdfg)[0].identity == 0
    assert not any(isinstance(n, nodes.Tasklet) for n in sdfg.start_state.nodes())
    a = np.random.default_rng(2).standard_normal(4)
    s = np.array([3.0])
    sdfg(a=a, s=s, copy=np.zeros(1), M=4)
    assert np.allclose(s, a.sum())


def test_tasklet_non_identity_store_is_kept():
    sdfg = tasklet_then_sum(fill=1.0)
    assert sdfg.apply_transformations_repeated(ReduceAbsorbsInit) == 0
    assert reduces(sdfg)[0].identity is None


def test_tasklet_store_read_before_the_reduce_is_kept():
    sdfg = tasklet_then_sum(read_between=True)
    assert sdfg.apply_transformations_repeated(ReduceAbsorbsInit) == 0


# Reproducer: the seed was compared to the identity in float, so int64 2**63 - 2 passed for the identity 2**63 - 1
@pytest.mark.parametrize("fill, absorbed", [(2**63 - 1, True), (2**63 - 2, False)])
def test_an_int_store_is_the_identity_only_when_exactly_equal(fill, absorbed):
    sdfg = tasklet_then_int_min(fill)
    assert sdfg.apply_transformations_repeated(ReduceAbsorbsInit) == int(absorbed)
    s = np.array([0], np.int64)
    sdfg(a=np.full(4, 2**63 - 1, np.int64), s=s, M=4)
    assert s[0] == fill


MIN_I64 = -9223372036854775808


def int_max_with_seed(fill: int) -> dace.SDFG:
    sdfg = dace.SDFG("reduce_absorbs_int_max")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("a", [N, M], dace.int64)
    sdfg.add_array("s", [N], dace.int64)
    state = sdfg.add_state()
    stored = state.add_access("s")
    state.add_mapped_tasklet(
        "init",
        {"i": "0:N"},
        {},
        f"o = {fill}",
        {"o": dace.Memlet("s[i]")},
        external_edges=True,
        output_nodes={"s": stored},
    )
    entry, exit_ = state.add_map("rows", {"i": "0:N"})
    reduce = state.add_reduce("lambda x, y: max(x, y)", [1], None)
    state.add_memlet_path(state.add_read("a"), entry, reduce, dst_conn="_in", memlet=dace.Memlet("a[i, 0:M]"))
    summed = state.add_access("s")
    state.add_memlet_path(reduce, exit_, summed, src_conn="_out", memlet=dace.Memlet("s[i]"))
    state.add_nedge(stored, entry, dace.Memlet())
    sdfg.validate()
    return sdfg


# Reproducer: a int64 seed one above the max-reduction identity compared equal to it through float() and was deleted.
def test_an_int64_seed_that_differs_by_one_is_kept():
    sdfg = int_max_with_seed(MIN_I64 + 1)
    assert sdfg.apply_transformations_repeated(ReduceAbsorbsInit) == 0
    assert reduces(sdfg)[0].identity is None
    a = np.full((2, 3), MIN_I64, dtype=np.int64)
    s = np.zeros(2, dtype=np.int64)
    sdfg(a=a, s=s, N=2, M=3)
    assert np.array_equal(s, np.full(2, MIN_I64 + 1, dtype=np.int64))


def test_the_exact_int64_identity_is_still_absorbed():
    sdfg = int_max_with_seed(MIN_I64)
    assert sdfg.apply_transformations_repeated(ReduceAbsorbsInit) == 1
    assert reduces(sdfg)[0].identity == MIN_I64
    a = np.full((2, 3), MIN_I64, dtype=np.int64)
    s = np.zeros(2, dtype=np.int64)
    sdfg(a=a, s=s, N=2, M=3)
    assert np.array_equal(s, np.full(2, MIN_I64, dtype=np.int64))


if __name__ == "__main__":
    test_zero_store_becomes_reduce_identity()
    test_non_identity_store_is_kept()
    test_store_read_before_the_reduce_is_kept()
    test_tasklet_zero_store_becomes_reduce_identity()
    test_tasklet_non_identity_store_is_kept()
    test_tasklet_store_read_before_the_reduce_is_kept()
    test_an_int_store_is_the_identity_only_when_exactly_equal(2**63 - 1, True)
    test_an_int_store_is_the_identity_only_when_exactly_equal(2**63 - 2, False)
    test_an_int64_seed_that_differs_by_one_is_kept()
    test_the_exact_int64_identity_is_still_absorbed()
