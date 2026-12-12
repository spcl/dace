# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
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
from dace.sdfg.state import ConditionalBlock
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.gpu_specialization.gate_inner_loop_scatter_guards import (
    GateInnerLoopScatterGuards,
)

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


if __name__ == "__main__":
    test_independent_injective_map_dim_projected_from_joint_key()
    test_coupled_map_dim_becomes_a_row_axis_of_the_joint_key()
    test_gate_inner_loop_scatter_guards_below_and_above_threshold(1024)
    test_gate_inner_loop_scatter_guards_below_and_above_threshold(4)
