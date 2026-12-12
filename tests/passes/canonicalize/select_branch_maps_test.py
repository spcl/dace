# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Row 5 map if-conversion: an ``if/else`` on a symbol whose branches each map the same range into the same array
becomes one map selecting per element, which then fuses with its producer."""

import numpy as np
import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion
from dace.transformation.passes.canonicalize.guards import NormalizeGuards
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N, M = dace.symbol("N"), dace.symbol("M")


@dace.program
def limiter(a: dace.float64[N], b: dace.float64[N], out: dace.float64[N]):
    bl = a - b
    br = a + b
    if M == 5:
        for i in dace.map[0:N]:
            out[i] = bl[i] * br[i]
    else:
        for i in dace.map[0:N]:
            out[i] = 3.0 * abs(bl[i]) - br[i]


@dace.program
def limiter_on_a_scalar(a: dace.float64[N], b: dace.float64[N], out: dace.float64[N], mode: dace.int64):
    bl = a - b
    br = a + b
    ord_ = mode
    if abs(ord_) == 5:
        for i in dace.map[0:N]:
            out[i] = bl[i] * br[i]
    else:
        for i in dace.map[0:N]:
            out[i] = 3.0 * abs(bl[i]) - br[i]


def expected(a, b, m):
    bl, br = a - b, a + b
    return bl * br if m == 5 else 3.0 * np.abs(bl) - br


@dace.program
def lone_branches(a: dace.float64[N], out: dace.float64[N]):
    if M == 5:
        for i in dace.map[0:N]:
            out[i] = a[i] + 1.0
    else:
        for i in dace.map[0:N]:
            out[i] = a[i] - 1.0


@dace.program
def divisor_guarded_by_the_branch(a: dace.int64[N], b: dace.int64[N], out: dace.int64[N]):
    bl = a - b
    br = a + b
    if M == 5:
        for i in dace.map[0:N]:
            out[i] = bl[i] // br[i]
    else:
        for i in dace.map[0:N]:
            out[i] = bl[i] - br[i]


@dace.program
def read_kept_in_range_by_the_branch(a: dace.float64[N], c: dace.float64[N], out: dace.float64[N]):
    bl = a + 1.0
    if M == 5:
        for i in dace.map[0:N]:
            out[i] = bl[i] * c[i + M]
    else:
        for i in dace.map[0:N]:
            out[i] = bl[i] - 1.0


def test_a_branch_the_guard_protects_stays_a_branch():
    """Merged, every element would compute the guarded arm: a division by zero, a read past the end of ``c``."""
    for program in (divisor_guarded_by_the_branch, read_kept_in_range_by_the_branch):
        sdfg = program.to_sdfg(simplify=True)
        # Row 5 must not merge: other rows may still sink the guard into the maps.
        assert NormalizeGuards().if_convert(sdfg) == 0


# Reproducer: Fix the canon-perf regressions extended CI caught (06303cc353)
def test_branch_maps_without_a_fusion_partner_stay_apart():
    """Merged, each element would compute both arms with nothing to fuse with: the branch stays."""
    sdfg = lone_branches.to_sdfg(simplify=True)
    assert NormalizeGuards().apply_pass(sdfg, {}) is None
    assert any(isinstance(b, ConditionalBlock) for b in sdfg.all_control_flow_blocks())


def test_the_two_branch_maps_become_one_selecting_map():
    sdfg = limiter.to_sdfg(simplify=True)
    assert any(isinstance(b, ConditionalBlock) for b in sdfg.all_control_flow_blocks())
    # Row 5 of the family merges the maps; the trivial guard folds in a later row.
    assert NormalizeGuards().if_convert(sdfg) == 1
    sdfg.validate()
    rng = np.random.default_rng(0)
    a, b = rng.random(16) - 0.5, rng.random(16) - 0.5
    for m in (5, 3):
        out = np.zeros(16)
        sdfg(a=a, b=b, out=out, N=16, M=m)
        assert np.allclose(out, expected(a, b, m))


def test_a_branch_copying_beside_its_map_stays_a_branch():
    """cloudsc_monolith's else arm copies ``zvqx[k]`` into a scalar beside its map: merged, the copy is lost."""
    sdfg = limiter.to_sdfg(simplify=True)
    sdfg.add_array("c", [1], dace.float64)
    block = next(b for b in sdfg.all_control_flow_blocks() if isinstance(b, ConditionalBlock))
    state = next(st for _, region in block.branches for st in region.nodes() if st.number_of_nodes() > 0)
    state.add_nedge(state.add_read("a"), state.add_write("c"), dace.Memlet("a[0] -> [0]"))
    sdfg.validate()

    assert NormalizeGuards().apply_pass(sdfg, {}) is None
    assert any(isinstance(b, ConditionalBlock) for b in sdfg.all_control_flow_blocks())


def test_canonicalization_fuses_the_select_with_its_producers():
    sdfg = limiter.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    assert not any(isinstance(b, ConditionalBlock) for b in sdfg.all_control_flow_blocks())
    top = [n for st in sdfg.states() for n in st.nodes() if isinstance(n, nodes.MapEntry) and st.entry_node(n) is None]
    assert len(top) == 1, f"expected one fused map, got {[m.map.label for m in top]}"
    rng = np.random.default_rng(1)
    a, b = rng.random(16) - 0.5, rng.random(16) - 0.5
    for m in (5, 2):
        out = np.zeros(16)
        sdfg(a=a, b=b, out=out, N=16, M=m)
        assert np.allclose(out, expected(a, b, m))


def test_a_condition_on_a_scalar_is_handed_to_the_select():
    """fv3_dycore's limiter choice reads a scalar copied from an argument; the select reads it per element."""
    sdfg = limiter_on_a_scalar.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    assert not any(isinstance(b, ConditionalBlock) for b in sdfg.all_control_flow_blocks())
    rng = np.random.default_rng(2)
    a, b = rng.random(16) - 0.5, rng.random(16) - 0.5
    for m in (5, -5, 1):
        out = np.zeros(16)
        sdfg(a=a, b=b, out=out, mode=m, N=16)
        assert np.allclose(out, expected(a, b, abs(m)))


def guarded_arm_sdfg(name: str, cond: str, flag: bool) -> dace.SDFG:
    """``if <cond>: y = a * 3 else: y = a * 2`` then ``z = y + 1``; ``flag`` guards the else arm on ``d > 0``."""
    sdfg = dace.SDFG(name)
    for arr, size in (("a", 4), ("y", 4), ("z", 4), ("c", 1)):
        sdfg.add_array(arr, [size], dace.float64)
    sdfg.add_symbol("d", dace.int64)
    block = ConditionalBlock("branch", sdfg=sdfg, parent=sdfg)
    sdfg.add_node(block, is_start_block=True)
    after = sdfg.add_state_after(block, "after")
    after.add_mapped_tasklet(
        "use", {"i": "0:4"}, {"q": dace.Memlet("y[i]")}, "o = q + 1", {"o": dace.Memlet("z[i]")}, external_edges=True
    )
    for code, tag, arm in (("o = q * 3", "t", cond), ("o = q * 2", "f", None)):
        region = ControlFlowRegion(tag, sdfg=sdfg, parent=block)
        block.add_branch(CodeBlock(arm) if arm else None, region)
        first = region.add_state(f"first_{tag}", is_start_block=True)
        state = first
        if flag and tag == "f":
            state = region.add_state("guarded")
            region.add_edge(first, state, dace.InterstateEdge("d > 0"))
        state.add_mapped_tasklet(
            tag, {"i": "0:4"}, {"q": dace.Memlet("a[i]")}, code, {"o": dace.Memlet("y[i]")}, external_edges=True
        )
    sdfg.reset_cfg_list()
    return sdfg


def test_an_arm_behind_an_interstate_condition_stays_a_branch():
    sdfg = guarded_arm_sdfg("select_guarded_arm", "d > 5", True)
    assert NormalizeGuards().apply_pass(sdfg, {}) is None


def test_a_one_element_array_condition_keeps_a_valid_select():
    sdfg = guarded_arm_sdfg("select_subscripted_cond", "c[0] > 0", False)
    assert NormalizeGuards().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    y, z = np.zeros(4), np.zeros(4)
    sdfg(a=np.arange(4.0), y=y, z=z, c=np.ones(1), d=0)
    assert np.array_equal(z, np.arange(4.0) * 3 + 1)


def test_a_gather_the_guard_protects_stays_a_branch():
    """``out[i] = A[idx[i]]`` in a tasklet handed all of ``A``: ``idx`` may be valid only where the guard holds."""
    sdfg = dace.SDFG("select_guarded_gather")
    for name in ("A", "out", "B"):
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_array("idx", [N], dace.int64)
    sdfg.add_symbol("flag", dace.int64)
    block = ConditionalBlock("pick")
    sdfg.add_node(block, is_start_block=True)
    then, other = ControlFlowRegion("then", sdfg=sdfg), ControlFlowRegion("other", sdfg=sdfg)
    block.add_branch(CodeBlock("flag == 5"), then)
    block.add_branch(None, other)
    then.add_state("gather", is_start_block=True).add_mapped_tasklet(
        "gather",
        dict(i="0:N"),
        {"a": dace.Memlet("A[0:N]"), "j": dace.Memlet("idx[i]")},
        "o = a[j]",
        {"o": dace.Memlet("out[i]")},
        external_edges=True,
    )
    other.add_state("scale", is_start_block=True).add_mapped_tasklet(
        "scale",
        dict(i="0:N"),
        {"a": dace.Memlet("A[i]")},
        "o = a * 2.0",
        {"o": dace.Memlet("out[i]")},
        external_edges=True,
    )
    sdfg.add_state_after(block, "after").add_mapped_tasklet(
        "plus",
        dict(i="0:N"),
        {"a": dace.Memlet("out[i]")},
        "o = a + 1.0",
        {"o": dace.Memlet("B[i]")},
        external_edges=True,
    )
    assert NormalizeGuards().apply_pass(sdfg, {}) is None
    A, out, B = np.arange(1.0, 9.0), np.zeros(8), np.zeros(8)
    sdfg(A=A, idx=np.full(8, 2**40, dtype=np.int64), out=out, B=B, flag=0, N=8)
    assert np.array_equal(out, 2.0 * A)


@dace.program
def row_branch(y: dace.float64[N], a: dace.float64[N, M], c: dace.float64[N, M]):
    for i in range(N):
        if y[i] > 0.0:
            for j in range(M):
                c[i, j] = a[i, j] * 2.0
        else:
            for j in range(M):
                c[i, j] = 0.0


@pytest.mark.parametrize("target", ["cpu", "gpu"])
def test_a_row_branch_of_two_maps_becomes_one_two_dimensional_map(target: str):
    """An if/else that is a map's whole body pays without a fusion partner: the merge perfects the nest, which
    collapses to ``[i, j]`` (an ``[i]`` kernel with a sequential ``j`` before)."""
    sdfg = row_branch.to_sdfg(simplify=True)
    canonicalize(sdfg, target=target, validate=True)
    dims = sorted(len(n.map.params) for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))
    assert dims == [2], dims
    if target == "gpu":
        return
    y = np.array([1.0, -1.0, 2.0, 0.0])
    a = np.arange(12.0).reshape(4, 3).copy()
    c = np.full((4, 3), 7.0)
    sdfg(y=y, a=a, c=c, N=4, M=3)
    np.testing.assert_array_equal(c, np.where(y[:, None] > 0.0, 2.0 * a, 0.0))


if __name__ == "__main__":
    test_a_branch_the_guard_protects_stays_a_branch()
    test_branch_maps_without_a_fusion_partner_stay_apart()
    test_the_two_branch_maps_become_one_selecting_map()
    test_a_branch_copying_beside_its_map_stays_a_branch()
    test_canonicalization_fuses_the_select_with_its_producers()
    test_a_condition_on_a_scalar_is_handed_to_the_select()
    test_an_arm_behind_an_interstate_condition_stays_a_branch()
    test_a_one_element_array_condition_keeps_a_valid_select()
    test_a_gather_the_guard_protects_stays_a_branch()
    test_a_row_branch_of_two_maps_becomes_one_two_dimensional_map("cpu")
    test_a_row_branch_of_two_maps_becomes_one_two_dimensional_map("gpu")
