# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A map axis whose body only runs where the axis equals a loaded value is that value (QE ``ityp[na] == nt``).

Each species ``nt`` updates the atoms ``na`` of that species; at most one ``nt`` iteration does any work, so the
axis is a lookup ``nt = ityp[na]`` behind a range guard, and the remaining axes keep the map. The negated guard is no
equality, so its axis stays."""

import numpy as np

import dace
from dace.frontend.python.parser import DaceProgram
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, SDFGState
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target

NTYP = dace.symbol("NTYP")
NAT = dace.symbol("NAT")
NGMS = dace.symbol("NGMS")


@dace.program
def species_update(
    tvanp: dace.bool_[NTYP],
    ityp: dace.int64[NAT],
    out: dace.float64[NAT, NGMS],
):
    """Each species updates the atoms of that species (QE ``addusxx_g``'s ``ityp[na] == nt``)."""
    for nt in range(NTYP):
        for na in range(NAT):
            for ig in range(NGMS):
                if tvanp[nt] and ityp[na] == nt:
                    out[na, ig] = out[na, ig] + 1.0


@dace.program
def species_update_except(
    tvanp: dace.bool_[NTYP],
    ityp: dace.int64[NAT],
    out: dace.float64[NAT, NGMS],
):
    """The negated guard: every species but the atom's own updates it, so the axis is no lookup."""
    for nt in range(NTYP):
        for na in range(NAT):
            for ig in range(NGMS):
                if tvanp[nt] and ityp[na] != nt:
                    out[na, ig] = out[na, ig] + 1.0


@dace.program
def species_update_float(
    tvanp: dace.bool_[NTYP],
    ityp: dace.float64[NAT],
    out: dace.float64[NAT, NGMS],
):
    """A float compared with an index: a value that is not whole names no species."""
    for nt in range(NTYP):
        for na in range(NAT):
            for ig in range(NGMS):
                if tvanp[nt] and ityp[na] == nt:
                    out[na, ig] = out[na, ig] + 1.0


def canonical(program: DaceProgram) -> dace.SDFG:
    """``program`` through the canonicalization pipeline, where NormalizeGuards row 6 binds the axis."""
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    return sdfg


def map_pairs(sdfg: dace.SDFG) -> list[tuple[SDFGState, nodes.MapEntry]]:
    """Every map of every SDFG with the state holding it."""
    return [
        (state, node)
        for nested in sdfg.all_sdfgs_recursive()
        for state in nested.states()
        for node in state.nodes()
        if isinstance(node, nodes.MapEntry)
    ]


def range_text(entry: nodes.MapEntry) -> str:
    """Every bound of ``entry``'s ranges as one string, to name the symbols the map spans."""
    return "".join(str(bound) for rect in entry.map.range for bound in rect)


def reference(tvanp: np.ndarray, ityp: np.ndarray, ngms: int) -> np.ndarray:
    """The update run as loops, the values the bound map must equal."""
    out = np.zeros((ityp.size, ngms))
    for nt in range(tvanp.size):
        for na in range(ityp.size):
            for ig in range(ngms):
                if tvanp[nt] and ityp[na] == nt:
                    out[na, ig] += 1.0
    return out


def test_an_equality_guarded_axis_binds_to_the_loaded_value() -> None:
    sdfg = canonical(species_update)
    pairs = map_pairs(sdfg)
    assert pairs, "the triple loop became maps"
    assert not any(len(entry.map.params) == 3 for state, entry in pairs), "the nt axis is gone"
    twos = [(state, entry) for state, entry in pairs if len(entry.map.params) == 2]
    assert len(twos) == 1, "the na and ig axes keep one map"
    state, entry = twos[0]
    text = range_text(entry)
    assert "NAT" in text and "NGMS" in text and "NTYP" not in text
    nests = [node for node in state.scope_children()[entry] if isinstance(node, nodes.NestedSDFG)]
    assert len(nests) == 1, "the map body is one nested SDFG"
    inner = nests[0].sdfg
    binds = [block for block in inner.states() if block.label.endswith("_bind")]
    assert len(binds) == 1, "the axis is bound once before anything reads it"
    axis = binds[0].label[: -len("_bind")]
    value = f"{axis}_value"
    assert any(edge.data.assignments.get(axis) == value for edge in inner.all_interstate_edges())
    assert any(
        not edge.data.is_empty()
        and isinstance(edge.src, nodes.AccessNode)
        and edge.src.data == "ityp"
        and isinstance(edge.dst, nodes.AccessNode)
        and edge.dst.data == value
        for edge in binds[0].edges()
    ), "the bound value is loaded from the index array"
    guards = [
        block
        for block in inner.all_control_flow_blocks()
        if isinstance(block, ConditionalBlock) and block.label == f"{axis}_in_range"
    ]
    assert len(guards) == 1, "the loaded value is range-checked once"
    [(condition, body)] = guards[0].branches
    assert condition is not None and axis in condition.as_string and "NTYP" in condition.as_string
    assert isinstance(body, ControlFlowRegion)
    rng = np.random.default_rng(0)
    ntyp, nat, ngms = 4, 6, 3
    tvanp = rng.integers(0, 2, ntyp).astype(bool)
    ityp = rng.integers(0, ntyp, nat).astype(np.int64)
    out = np.zeros((nat, ngms))
    finalize_for_target(sdfg, "cpu")
    sdfg(tvanp=tvanp, ityp=ityp, out=out, NTYP=ntyp, NAT=nat, NGMS=ngms)
    np.testing.assert_allclose(out, reference(tvanp, ityp, ngms), rtol=1e-12)


def test_an_inequality_guard_keeps_the_axis() -> None:
    sdfg = canonical(species_update_except)
    pairs = map_pairs(sdfg)
    assert pairs, "the triple loop became maps"
    threes = [(state, entry) for state, entry in pairs if len(entry.map.params) == 3]
    assert len(threes) == 1 and "NTYP" in range_text(threes[0][1]), "no axis equals a loaded value"


# Reproducer (never remove): the bound axis truncated a float guard value to an index (canonicalize review)
def test_a_float_guard_value_keeps_the_axis() -> None:
    sdfg = canonical(species_update_float)
    tvanp = np.ones(4, bool)
    ityp = np.array([0.5, 1.0, 2.5, 3.0])
    out = np.zeros((4, 3))
    finalize_for_target(sdfg, "cpu")
    sdfg(tvanp=tvanp, ityp=ityp, out=out, NTYP=4, NAT=4, NGMS=3)
    np.testing.assert_allclose(out, reference(tvanp, ityp, 3), rtol=1e-12)


if __name__ == "__main__":
    test_an_equality_guarded_axis_binds_to_the_loaded_value()
    test_an_inequality_guard_keeps_the_axis()
    test_a_float_guard_value_keeps_the_axis()
