# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Reproducer tests for joint scatter axis projection and inner-loop GPU guard gating.

On ICON ``zekin_gather_scatter`` (``dst[s_blk[jb, jc], jk, s_idx[jb, jc]]``), hoisting the scatter
guard out of the parallel ``jk`` map into ``for jb`` used to fold ``jk`` into both the joint key
array (``NLEV * NPROMA``) and the owner table (``NB * NLEV * NPROMA``), even though ``jk`` is an
independent injective affine axis that cannot cause collisions. These tests verify:

1. Independent injective crossed map dims are projected out of the joint key and owner domain.
2. A crossed map dim that also appears in another dim (e.g. ``s_blk[jb, jk, jc]``) becomes a row axis of
   the key: each ``jk`` row is checked alone, so the owner spans one row.
3. :class:`GateInnerLoopScatterGuards` gates inner-loop dispatch guards behind ``min_elements``
   while preserving exact semantics both below and above the threshold.
"""

import numpy as np
import pytest

import dace
from dace import symbolic
from dace.libraries.sort.nodes.scatter_conflict_check import ScatterConflictCheck
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, LoopRegion, SDFGState
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.gpu_specialization.gate_inner_loop_scatter_guards import (
    GateInnerLoopScatterGuards,
    match_hoistable_guarded_loop,
)
from dace.transformation.passes.parallelization.contracts.guarded_scatter import _wrap_loop_in_dispatcher

NB = dace.symbol("NB", dtype=dace.int64)
NLEV = dace.symbol("NLEV", dtype=dace.int64)
NPROMA = dace.symbol("NPROMA", dtype=dace.int64)


@dace.program
def zekin_projected_scatter(
    coeff: dace.float64[NB, NPROMA],
    s_idx: dace.int32[NB, NPROMA],
    s_blk: dace.int32[NB, NPROMA],
    src: dace.float64[NB, NLEV, NPROMA],
    dst: dace.float64[NB, NLEV, NPROMA],
):
    for jb in range(NB):
        for jk in range(NLEV):
            for jc in range(NPROMA):
                dst[s_blk[jb, jc], jk, s_idx[jb, jc]] = coeff[jb, jc] * src[jb, jk, jc]


@dace.program
def coupled_level_scatter(
    coeff: dace.float64[NB, NPROMA],
    s_idx: dace.int32[NB, NLEV, NPROMA],
    s_blk: dace.int32[NB, NLEV, NPROMA],
    src: dace.float64[NB, NLEV, NPROMA],
    dst: dace.float64[NB, NLEV, NPROMA],
):
    for jb in range(NB):
        for jk in range(NLEV):
            for jc in range(NPROMA):
                dst[s_blk[jb, jk, jc], jk, s_idx[jb, jk, jc]] = coeff[jb, jc] * src[jb, jk, jc]


def make_zekin_inputs(
    nb: int, nlev: int, nproma: int, colliding: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic colliding or conflict-free inputs and exact sequential reference."""
    rng = np.random.default_rng(7 if colliding else 13)
    coeff = rng.random((nb, nproma))
    src = rng.random((nb, nlev, nproma))
    s_blk = np.zeros((nb, nproma), dtype=np.int32)
    s_idx = np.zeros((nb, nproma), dtype=np.int32)
    for jb in range(nb):
        if colliding:
            s_blk[jb, :] = jb
            s_idx[jb, :] = np.arange(nproma, dtype=np.int32) % max(1, nproma // 2)
        else:
            perm = rng.permutation(nb * nproma)[:nproma]
            s_blk[jb, :] = (perm // nproma).astype(np.int32)
            s_idx[jb, :] = (perm % nproma).astype(np.int32)
    ref = np.zeros((nb, nlev, nproma), dtype=np.float64)
    for jb in range(nb):
        for jc in range(nproma):
            ref[s_blk[jb, jc], :, s_idx[jb, jc]] = coeff[jb, jc] * src[jb, :, jc]
    return coeff, s_idx, s_blk, src, ref


def test_independent_injective_map_dim_projected_from_joint_key() -> None:
    """``jk`` is projected out so key has shape ``(NPROMA,)`` and owner has ``(NB * NPROMA,)``."""
    sdfg = zekin_projected_scatter.to_sdfg()
    canonicalize(sdfg, target="cpu", validate=True)

    key_names = [name for name in sdfg.arrays if name.startswith("_scatter_joint_key_dst")]
    owner_names = [name for name in sdfg.arrays if name.startswith("_scatter_guard_owner__scatter_joint_key_dst")]
    assert len(key_names) == 1
    assert len(owner_names) == 1

    key_shape = sdfg.arrays[key_names[0]].shape
    owner_shape = sdfg.arrays[owner_names[0]].shape
    assert len(key_shape) == 1 and symbolic.simplify(key_shape[0] - NPROMA) == 0, f"got key shape {key_shape}"
    assert len(owner_shape) == 1 and symbolic.simplify(owner_shape[0] - NB * NPROMA) == 0, (
        f"got owner shape {owner_shape}"
    )

    compiled = sdfg.compile()
    for colliding in (False, True):
        nb, nlev, nproma = 4, 5, 8
        coeff, s_idx, s_blk, src, ref = make_zekin_inputs(nb, nlev, nproma, colliding=colliding)
        dst = np.zeros_like(ref)
        compiled(coeff=coeff, s_idx=s_idx, s_blk=s_blk, src=src, dst=dst, NB=nb, NLEV=nlev, NPROMA=nproma)
        assert np.allclose(dst, ref), f"mismatch for colliding={colliding}"


def test_coupled_map_dim_becomes_a_row_axis_of_the_joint_key() -> None:
    """When ``s_blk`` also reads ``jk``, the key keeps one row per ``jk`` and each row is checked alone, so the
    owner spans one row's slots ``(NB * NPROMA,)``, not ``(NB * NLEV * NPROMA,)``."""
    sdfg = coupled_level_scatter.to_sdfg()
    canonicalize(sdfg, target="cpu", validate=True)

    key_names = [name for name in sdfg.arrays if name.startswith("_scatter_joint_key_dst")]
    owner_names = [name for name in sdfg.arrays if name.startswith("_scatter_guard_owner__scatter_joint_key_dst")]
    assert len(key_names) == 1
    assert len(owner_names) == 1

    key_shape = sdfg.arrays[key_names[0]].shape
    owner_shape = sdfg.arrays[owner_names[0]].shape
    assert len(key_shape) == 1 and symbolic.simplify(key_shape[0] - NLEV * NPROMA) == 0, (
        f"expected one key row per level (NLEV * NPROMA,), got {key_shape}"
    )
    assert len(owner_shape) == 1 and symbolic.simplify(owner_shape[0] - NB * NPROMA) == 0, (
        f"expected one row's owner (NB * NPROMA,), got {owner_shape}"
    )
    (check,) = [n for n, state in sdfg.all_nodes_recursive() if isinstance(n, ScatterConflictCheck)]
    assert symbolic.simplify(check.rows - NLEV) == 0

    compiled = sdfg.compile()
    for colliding in (False, True):
        nb, nlev, nproma = 4, 5, 8
        coeff, s_idx, s_blk, src, ref = make_zekin_inputs(nb, nlev, nproma, colliding=colliding)
        dst = np.zeros_like(ref)
        compiled(
            coeff=coeff,
            s_idx=np.ascontiguousarray(np.repeat(s_idx[:, None, :], nlev, axis=1)),
            s_blk=np.ascontiguousarray(np.repeat(s_blk[:, None, :], nlev, axis=1)),
            src=src,
            dst=dst,
            NB=nb,
            NLEV=nlev,
            NPROMA=nproma,
        )
        assert np.allclose(dst, ref), f"mismatch for colliding={colliding}"


@pytest.mark.parametrize("min_elements", [1024, 4])
def test_gate_inner_loop_scatter_guards_below_and_above_threshold(min_elements: int) -> None:
    """Gating skips the check below ``min_elements`` and runs it above, matching the oracle in both regimes."""
    sdfg = zekin_projected_scatter.to_sdfg()
    sdfg.name = f"zekin_gated_{min_elements}"
    canonicalize(sdfg, target="cpu", validate=True)

    gated = GateInnerLoopScatterGuards(min_elements=min_elements).apply_pass(sdfg, {})
    assert gated == 1
    sdfg.validate()

    gate_blocks = [
        block
        for block in sdfg.all_control_flow_blocks()
        if isinstance(block, ConditionalBlock) and block.label.startswith("_scatter_guard_profitability_")
    ]
    assert len(gate_blocks) == 1
    assert f">= {min_elements}" in gate_blocks[0].branches[0][0].as_string

    compiled = sdfg.compile()
    for colliding in (False, True):
        nb, nlev, nproma = 4, 5, 8
        coeff, s_idx, s_blk, src, ref = make_zekin_inputs(nb, nlev, nproma, colliding=colliding)
        dst = np.zeros_like(ref)
        compiled(coeff=coeff, s_idx=s_idx, s_blk=s_blk, src=src, dst=dst, NB=nb, NLEV=nlev, NPROMA=nproma)
        assert np.allclose(dst, ref), f"mismatch for min_elements={min_elements}, colliding={colliding}"


def add_map_local_scalar(state: SDFGState, entry: nodes.MapEntry) -> None:
    """Stage a value through a scalar ``local`` inside the map at ``entry`` into a new array ``probe``."""
    sdfg = state.sdfg
    sdfg.add_scalar("local", dace.float64, transient=True)
    sdfg.add_array("probe", [1], dace.float64, transient=True)
    make = state.add_tasklet("make", {}, {"o": None}, "o = 1.0")
    use = state.add_tasklet("use", {"v": None}, {"o": None}, "o = v")
    local = state.add_access("local")
    state.add_nedge(entry, make, dace.Memlet())
    state.add_edge(make, "o", local, None, dace.Memlet("local[0]"))
    state.add_edge(local, None, use, "v", dace.Memlet("local[0]"))
    state.add_memlet_path(
        use, state.exit_node(entry), state.add_write("probe"), src_conn="o", memlet=dace.Memlet("probe[0]")
    )


def test_each_gated_arm_owns_its_map_local_transients() -> None:
    """The unguarded arm is a copy of the loop's maps: a transient both arms name is allocated outside them."""
    sdfg = zekin_projected_scatter.to_sdfg()
    canonicalize(sdfg, target="cpu", validate=True)
    matches = (
        match_hoistable_guarded_loop(r)
        for r in sdfg.all_control_flow_regions(recursive=True)
        if isinstance(r, LoopRegion)
    )
    dispatcher, _ = next(m for m in matches if m is not None)
    # A map of the sequential arm, the one the unguarded clone copies
    state, entry = next(
        (state, node)
        for node, state in dispatcher.branches[0][1].all_nodes_recursive()
        if isinstance(node, nodes.MapEntry) and state.sdfg is sdfg and state.entry_node(node) is None
    )
    add_map_local_scalar(state, entry)
    sdfg.validate()

    assert GateInnerLoopScatterGuards(min_elements=4).apply_pass(sdfg, {}) == 1
    sdfg.validate()
    holders = [s for s in sdfg.states() for n in s.data_nodes() if n.data.startswith("local")]
    names = [n.data for s in sdfg.states() for n in s.data_nodes() if n.data.startswith("local")]
    assert len(holders) == 2 and len(set(names)) == 2, names


def scatter_in_a_map() -> tuple[dace.SDFG, SDFGState, nodes.MapEntry, LoopRegion]:
    """A map around a nested loop ``A[idx[i]] = 1``: the block a guard hoisted out of the map dispatches on."""
    inner = dace.SDFG("body")
    inner.add_symbol("NPROMA", dace.int64)
    inner.add_array("A", [NPROMA], dace.float64)
    inner.add_array("idx", [NPROMA], dace.int32)
    loop = LoopRegion("scatter", "i < NPROMA", "i", "i = 0", "i = i + 1", sdfg=inner)
    inner.add_node(loop, is_start_block=True)
    body = loop.add_state("store", is_start_block=True)
    store = body.add_tasklet("store", {"at": None}, {"o": None}, "o[at] = 1.0")
    body.add_edge(body.add_read("idx"), None, store, "at", dace.Memlet("idx[i]"))
    body.add_edge(store, "o", body.add_write("A"), None, dace.Memlet("A[0:NPROMA]"))

    sdfg = dace.SDFG("scatter_in_a_map")
    sdfg.add_symbol("NPROMA", dace.int64)
    sdfg.add_symbol("flag", dace.int64)
    sdfg.add_array("A", [NPROMA], dace.float64)
    sdfg.add_array("idx", [NPROMA], dace.int32)
    state = sdfg.add_state(is_start_block=True)
    entry, exit_ = state.add_map("levels", {"k": "0:1"})
    nest = state.add_nested_sdfg(inner, {"idx"}, {"A"}, symbol_mapping={"NPROMA": "NPROMA"})
    state.add_memlet_path(state.add_read("idx"), entry, nest, dst_conn="idx", memlet=dace.Memlet("idx[0:NPROMA]"))
    state.add_memlet_path(nest, exit_, state.add_write("A"), src_conn="A", memlet=dace.Memlet("A[0:NPROMA]"))
    return sdfg, state, entry, loop


def test_each_dispatch_arm_of_a_map_state_owns_its_map_local_scalar() -> None:
    """The fallback arm is a copy of the whole map state: a scalar both arms name is allocated outside the maps."""
    sdfg, state, entry, loop = scatter_in_a_map()
    add_map_local_scalar(state, entry)
    sdfg.validate()

    _wrap_loop_in_dispatcher(sdfg, loop, "flag > 0", frozenset({"A"}), block=state)

    sdfg.validate()
    names = [n.data for s in sdfg.states() for n in s.data_nodes() if n.data.startswith("local")]
    assert len(names) == 2 and len(set(names)) == 2, names


if __name__ == "__main__":
    test_each_gated_arm_owns_its_map_local_transients()
    test_each_dispatch_arm_of_a_map_state_owns_its_map_local_scalar()
    test_independent_injective_map_dim_projected_from_joint_key()
    test_coupled_map_dim_becomes_a_row_axis_of_the_joint_key()
    test_gate_inner_loop_scatter_guards_below_and_above_threshold(1024)
    test_gate_inner_loop_scatter_guards_below_and_above_threshold(4)
