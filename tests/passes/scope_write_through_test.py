# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``ArrayElimination`` folds a transient that leaves its map scope through one copy into a slice of an outer array:
the scope then writes the slice itself, strided where the slice is."""

import numpy as np

import dace
from dace.transformation.passes.canonicalize.pipeline import canonicalize

NB, K, NP = (dace.symbol(name) for name in ("NB", "K", "NP"))


def transients(sdfg: dace.SDFG, rank: int) -> list[str]:
    return [
        name
        for sd in sdfg.all_sdfgs_recursive()
        for name, desc in sd.arrays.items()
        if desc.transient and len(desc.shape) >= rank
    ]


@dace.program
def zeta_levels(
    vn: dace.float64[NB, K, NP],
    blk: dace.int32[6, NB, NP],
    idx: dace.int32[6, NB, NP],
    g: dace.float64[NB, 6, NP],
    zeta: dace.float64[NB, K, NP],
):
    for jk in range(K):
        acc = np.zeros((NB, NP), dtype=np.float64)
        for n in range(6):
            gathered = np.empty((NB, NP), dtype=np.float64)
            for b in range(NB):
                for p in range(NP):
                    gathered[b, p] = vn[blk[n, b, p], jk, idx[n, b, p]]
            acc += gathered * g[:, n, :]
        zeta[:, jk, :] = acc


def gather_inputs(nb: int, k: int, npr: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {
        "vn": rng.random((nb, k, npr)),
        "blk": rng.integers(0, nb, (6, nb, npr)).astype(np.int32),
        "idx": rng.integers(0, npr, (6, nb, npr)).astype(np.int32),
        "g": rng.random((nb, 6, npr)),
    }


def test_a_per_level_accumulator_writes_its_strided_output_slice():
    """Reproducer: velocity_tendencies' ``acc = zeros(nblks, nproma); acc += ...; zeta[:, jk, :] = acc`` kept a
    level-sized transient per level, zeroed and copied out, because the copy leaves the level map through its exit
    into a strided slice of ``zeta``."""
    sdfg = zeta_levels.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True)
    assert "acc" not in transients(sdfg, 2)
    # The zero fill fuses into the accumulation in place: the accumulation's write leaves through the block map's
    # exit, which the fusion once did not follow to ``zeta``
    lane_maps = [
        n
        for n, parent in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.MapEntry) and "NP" in map(str, n.map.range.free_symbols)
    ]
    assert len(lane_maps) == 1, [n.map.params for n in lane_maps]
    nb, k, npr = 2, 3, 5
    args = gather_inputs(nb, k, npr)
    zeta = np.zeros((nb, k, npr))
    sdfg(**args, zeta=zeta, NB=nb, K=k, NP=npr)
    ref = np.zeros_like(zeta)
    for jk in range(k):
        for n in range(6):
            ref[:, jk, :] += args["vn"][args["blk"][n], jk, args["idx"][n]] * args["g"][:, n, :]
    assert np.allclose(zeta, ref)


@dace.program
def guarded_zeta_levels(
    vn: dace.float64[NB, K, NP],
    blk: dace.int32[6, NB, NP],
    idx: dace.int32[6, NB, NP],
    g: dace.float64[NB, 6, NP],
    zeta: dace.float64[NB, K, NP],
    flag: dace.int64,
):
    if not flag:
        for jk in range(K):
            acc = np.zeros((NB, NP), dtype=np.float64)
            for n in range(6):
                gathered = np.empty((NB, NP), dtype=np.float64)
                for b in range(NB):
                    for p in range(NP):
                        gathered[b, p] = vn[blk[n, b, p], jk, idx[n, b, p]]
                acc += gathered * g[:, n, :]
            zeta[:, jk, :] = acc


def test_a_guarded_per_level_accumulator_writes_its_strided_output_slice():
    """Reproducer: velocity_tendencies' ``z_w_v`` under ``if not lvn_only`` kept its level-sized accumulator: the
    guard moved into the level loop and its maps, with nothing beside it to fuse with, and split the level body."""
    sdfg = guarded_zeta_levels.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True)
    assert not transients(sdfg, 2), transients(sdfg, 2)
    nb, k, npr = 2, 3, 5
    args = gather_inputs(nb, k, npr)
    for flag in (0, 1):
        zeta = np.full((nb, k, npr), 7.0)
        sdfg(**args, zeta=zeta, flag=flag, NB=nb, K=k, NP=npr)
        ref = np.full_like(zeta, 7.0)
        if not flag:
            ref[:] = 0.0
            for jk in range(k):
                for n in range(6):
                    ref[:, jk, :] += args["vn"][args["blk"][n], jk, args["idx"][n]] * args["g"][:, n, :]
        assert np.allclose(zeta, ref)


@dace.program
def reads_the_previous_level(a: dace.float64[K, NP], out: dace.float64[K, NP]):
    for jk in range(1, K):
        acc = np.zeros(NP, dtype=np.float64)
        acc += a[jk, :] + out[jk - 1, :]
        out[jk, :] = acc


def test_a_scope_reading_the_target_keeps_its_transient():
    """The level reads the target's previous slice: the loop is sequential, and folding must keep the result."""
    sdfg = reads_the_previous_level.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True)
    a = np.random.default_rng(1).random((4, 6))
    out = np.ones((4, 6))
    ref = out.copy()
    for jk in range(1, 4):
        ref[jk] = a[jk] + ref[jk - 1]
    sdfg(a=a, out=out, K=4, NP=6)
    assert np.allclose(out, ref)


@dace.program
def every_level_into_one_row(a: dace.float64[K, NB, NP], out: dace.float64[NB, NP], s: dace.float64[K]):
    for jk in dace.map[0:K]:
        acc = np.zeros((NB, NP), dtype=np.float64)
        acc += a[jk, :, :]
        s[jk] = np.sum(acc)


def test_a_slice_shared_by_every_iteration_is_not_a_target():
    """A copy whose slice does not depend on the map parameter would make every iteration write one slice: refused,
    so the per-iteration transient stays private."""
    sdfg = every_level_into_one_row.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True)
    a = np.random.default_rng(2).random((3, 2, 4))
    out, s = np.zeros((2, 4)), np.zeros(3)
    sdfg(a=a, out=out, s=s, K=3, NB=2, NP=4)
    assert np.allclose(s, a.sum(axis=(1, 2)))


if __name__ == "__main__":
    test_a_per_level_accumulator_writes_its_strided_output_slice()
    test_a_guarded_per_level_accumulator_writes_its_strided_output_slice()
    test_a_scope_reading_the_target_keeps_its_transient()
    test_a_slice_shared_by_every_iteration_is_not_a_target()
