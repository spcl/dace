# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A zero stored by one map ahead of a map whose per-iteration Reduce folds onto it becomes that Reduce's identity."""

import numpy as np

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


if __name__ == "__main__":
    test_zero_store_becomes_reduce_identity()
    test_non_identity_store_is_kept()
    test_store_read_before_the_reduce_is_kept()
