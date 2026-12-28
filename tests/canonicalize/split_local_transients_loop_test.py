# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A scratch array two level loops overwrite at each iteration's start is each loop's own: both lift to maps (ICON
velocity tendencies' ``acc_dwa``), and a level map CPU specialization runs in order keeps its proof in the comment."""

import numpy as np
import pytest

import dace
from dace.codegen.cpf import render
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.canonicalize.split_local_transients import SplitLocalTransients
from dace.transformation.passes.finalize.finalize import finalize_for_target

NB, NP, NL, NE = (dace.symbol(s, dace.int64, positive=True) for s in ("NB", "NP", "NL", "NE"))


@dace.program
def level_sums(
    w: dace.float64[NB, NE, NL, NP],
    awv: dace.float64[NB, 3, NP],
    idx: dace.int64[NB, 3, NP],
    blk: dace.int64[NB, 3, NP],
    z: dace.float64[NB, NL, NP],
    z2: dace.float64[NB, NL, NP],
):
    for jk in range(NL):
        acc = np.zeros((NB, NP), dtype=np.float64)
        for n in range(3):
            for b in range(NB):
                for p in range(NP):
                    acc[b, p] += awv[b, n, p] * w[blk[b, n, p], idx[b, n, p], jk, p]
        z[:, jk, :] = acc
    for jk in range(NL):
        acc = np.zeros((NB, NP), dtype=np.float64)
        for n in range(3):
            for b in range(NB):
                for p in range(NP):
                    acc[b, p] += awv[b, n, p] * z[blk[b, n, p], jk, p]
        z2[:, jk, :] = acc


@dace.program
def carried_sums(a: dace.float64[NL, NP], z: dace.float64[NL, NP], z2: dace.float64[NL, NP]):
    acc = np.zeros((NP,), dtype=np.float64)
    for jk in range(NL):
        acc[:] = 0.0
        for p in range(NP):
            acc[p] += a[jk, p]
        z[jk, :] = acc
    for jk in range(NL):
        for p in range(NP):
            acc[p] += a[jk, p]
        z2[jk, :] = acc


def reference(w, awv, idx, blk, nl):
    nb, np_ = awv.shape[0], awv.shape[2]
    z, z2 = np.zeros((nb, nl, np_)), np.zeros((nb, nl, np_))
    lanes = np.arange(np_)[None, :]
    for jk in range(nl):
        z[:, jk, :] = sum(awv[:, n, :] * w[blk[:, n, :], idx[:, n, :], jk, lanes] for n in range(3))
    for jk in range(nl):
        z2[:, jk, :] = sum(awv[:, n, :] * z[blk[:, n, :], jk, lanes] for n in range(3))
    return z, z2


def operands():
    rng = np.random.default_rng(0)
    nb, np_, nl, ne = 3, 5, 4, 3
    return (
        rng.random((nb, ne, nl, np_)),
        rng.random((nb, 3, np_)),
        rng.integers(0, ne, (nb, 3, np_)),
        rng.integers(0, nb, (nb, 3, np_)),
        nb,
        np_,
        nl,
        ne,
    )


def test_two_level_loops_sharing_a_scratch_row_both_become_maps():
    """Reproducer: the frontend bound both ``acc`` to one container, so LoopToMap refused each level loop (every
    iteration writes the same elements of acc)."""
    sdfg = level_sums.to_sdfg()
    canonicalize(sdfg)
    assert not any(isinstance(r, LoopRegion) for r in sdfg.all_control_flow_regions(recursive=True))
    w, awv, idx, blk, nb, np_, nl, ne = operands()
    z, z2 = np.zeros((nb, nl, np_)), np.zeros((nb, nl, np_))
    sdfg(w=w, awv=awv, idx=idx, blk=blk, z=z, z2=z2, NB=nb, NP=np_, NL=nl, NE=ne)
    ref_z, ref_z2 = reference(w, awv, idx, blk, nl)
    assert np.allclose(z, ref_z) and np.allclose(z2, ref_z2)


def test_a_demoted_level_loop_keeps_its_proof():
    """Reproducer: CPU specialization ran the level map in order and its comment read ``unknown``, though the map
    was proven parallel."""
    sdfg = level_sums.to_sdfg()
    canonicalize(sdfg)
    finalize_for_target(sdfg, "cpu")
    code = render(sdfg, language="c++").code
    assert "// unknown" not in code and "// sequential" not in code, code
    lines = [line.strip() for line in code.splitlines()]
    level = next(n for n, line in enumerate(lines) if line.startswith("for (") and "< NL)" in line)
    assert lines[level - 1].startswith("// parallel -- "), lines[level - 1]
    assert "not parallelized: its levels run in order" in lines[level - 1], lines[level - 1]


def test_a_row_carried_from_one_loop_into_the_next_stays_one_row():
    """The second loop adds to what the first left in ``acc``: it does not start by overwriting it, so the two
    loops share it and the values carry over."""
    sdfg = carried_sums.to_sdfg()
    canonicalize(sdfg)
    a = np.random.default_rng(1).random((4, 5))
    z, z2 = np.zeros((4, 5)), np.zeros((4, 5))
    sdfg(a=a, z=z, z2=z2, NL=4, NP=5)
    assert np.allclose(z, a)
    assert np.allclose(z2, a[-1] + np.cumsum(a, axis=0))


# SplitLocalTransients derives the SDFG facts once, not once per access of every loop and array: each coverage
# proof used to call ``sdfg.facts()``, which walks the SDFG, so an SDFG with thousands of states stalled for minutes.
LOOPS = 3


def shared_scratch() -> dace.SDFG:
    """``LOOPS`` loops, each overwriting the whole transient ``t`` first and then copying it into ``out``."""
    sdfg = dace.SDFG("shared_scratch")
    sdfg.add_array("src", [4], dace.float64)
    sdfg.add_array("out", [4], dace.float64)
    sdfg.add_transient("t", [4], dace.float64)
    for k in range(LOOPS):
        loop = LoopRegion(f"loop{k}", f"i{k} < 2", f"i{k}", f"i{k} = 0", f"i{k} = i{k} + 1")
        sdfg.add_node(loop, is_start_block=k == 0)
        if k:
            sdfg.add_edge(sdfg.nodes()[-2], loop, dace.InterstateEdge())
        state = loop.add_state("body", is_start_block=True)
        state.add_nedge(state.add_read("src"), state.add_access("t"), dace.Memlet("src[0:4]"))
        state.add_nedge(state.nodes()[-1], state.add_write("out"), dace.Memlet("t[0:4]"))
    return sdfg


def test_facts_derived_once() -> None:
    sdfg = shared_scratch()
    derived = [0]
    original = dace.SDFG.derive_facts

    def counting(self: dace.SDFG, assigned=None):
        derived[0] += 1
        return original(self, assigned)

    dace.SDFG.derive_facts = counting
    try:
        SplitLocalTransients().apply_pass(sdfg, {})
    finally:
        dace.SDFG.derive_facts = original
    assert derived[0] == 1, derived[0]


if __name__ == "__main__":
    test_two_level_loops_sharing_a_scratch_row_both_become_maps()
    test_a_demoted_level_loop_keeps_its_proof()
    test_a_row_carried_from_one_loop_into_the_next_stays_one_row()
    test_facts_derived_once()


def add_tasklet(state, code, source, source_memlet, target, target_memlet):
    tasklet = state.add_tasklet("t", {"x"} if source else set(), {"y"}, code)
    if source:
        state.add_edge(source, None, tasklet, "x", dace.Memlet(source_memlet))
    state.add_edge(tasklet, "y", target, None, dace.Memlet(target_memlet))


def two_owning_loops_then_a_condition_on_the_scalar() -> dace.SDFG:
    sdfg = dace.SDFG("split_condition_reads")
    sdfg.add_symbol("p", dace.int64)
    for name in ("a", "b", "c"):
        sdfg.add_array(name, [8], dace.float64)
    sdfg.add_array("o", [1], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    chosen = ConditionalBlock("chosen")
    sdfg.add_node(chosen, is_start_block=True)
    for k, (condition, target, code) in enumerate((("p > 0", "b", "y = x"), ("p <= 0", "c", "y = x * 2"))):
        branch = ControlFlowRegion(f"branch{k}", sdfg=sdfg)
        chosen.add_branch(CodeBlock(condition), branch)
        loop = LoopRegion(f"l{k}", f"i{k} < 8", f"i{k}", f"i{k} = 0", f"i{k} = i{k} + 1")
        branch.add_node(loop, is_start_block=True)
        state = loop.add_state(f"w{k}", is_start_block=True)
        value = state.add_access("t")
        add_tasklet(state, code, state.add_read("a"), f"a[i{k}]", value, "t[0]")
        add_tasklet(state, "y = x", value, "t[0]", state.add_write(target), f"{target}[i{k}]")
    after = ConditionalBlock("after")
    sdfg.add_node(after)
    sdfg.add_edge(chosen, after, dace.InterstateEdge())
    branch = ControlFlowRegion("large", sdfg=sdfg)
    after.add_branch(CodeBlock("t > 5"), branch)
    state = branch.add_state("flag", is_start_block=True)
    add_tasklet(state, "y = 1", None, None, state.add_write("o"), "o[0]")
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("p", [0, 1])
def test_a_transient_a_later_condition_reads_keeps_one_container(p):
    sdfg = two_owning_loops_then_a_condition_on_the_scalar()
    o = np.zeros(1)
    sdfg(a=np.arange(8.0), b=np.zeros(8), c=np.zeros(8), o=o, p=p)
    assert o[0] == 1
