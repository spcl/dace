# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A write-only scratch scalar in a map body must not blind the passes that inspect that body.

``SDFGState.all_nodes_between`` discards its ENTIRE result the moment the walk reaches a node with
no out-edge, and a write-only scratch scalar -- a transient ``AccessNode`` with one in-edge and none
out, the shape CloudSC spells ``zanew_0`` -- is exactly such a node. A body predicate built on that
walk then reports a clean body having inspected nothing, and a body counter reports zero for a body
full of nodes.

Every case below plants that sink in an otherwise ordinary map body and pins what each
canonicalization pass must then do. ``NormalizeIterationDomains`` (which rebases the map range,
then substitutes the shift into the body it walked) now reads scope membership, so the sink no
longer changes the answer.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MPI4PY_RC_INITIALIZE", "0")
os.environ.setdefault("OMPI_MCA_pml", "ob1")
os.environ.setdefault("OMPI_MCA_btl", "self,vader")
os.environ.setdefault("UCX_VFS_ENABLE", "n")


import numpy as np

import dace
from dace import dtypes
from dace.memlet import Memlet
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg.dealias import convert_legacy_nested_sdfgs
from dace.transformation.passes.analysis import map_scope
from dace.transformation.passes.canonicalize.normalization.iteration_domains import NormalizeIterationDomains
from dace.transformation.passes.canonicalize.normalization.normalize_map_body import NormalizeMapBody

SCRATCH = "zanew_0"


def plant_write_only_scratch(sdfg: SDFG, state: SDFGState, map_entry: nodes.MapEntry, name: str = SCRATCH) -> None:
    """Give ``map_entry``'s scope a transient Register scalar that is written and never read."""
    sdfg.add_scalar(
        name,
        dace.float64,
        transient=True,
        storage=dtypes.StorageType.Register,
        lifetime=dtypes.AllocationLifetime.Automatic,
    )
    writer = state.add_tasklet(f"write_{name}", {}, {f"{name}_out"}, f"{name}_out = 0.0")
    state.add_edge(map_entry, None, writer, None, Memlet())
    state.add_edge(writer, f"{name}_out", state.add_access(name), None, Memlet(f"{name}[0]"))


def scaled_copy_map(begin: int, extent: int, with_scratch: bool) -> tuple[SDFG, SDFGState, nodes.MapEntry]:
    """``B[i] = 2 * A[i]`` over ``i in [begin, extent)``, optionally beside a write-only scratch."""
    sdfg = SDFG("scaled_copy")
    sdfg.add_array("A", [extent], dace.float64)
    sdfg.add_array("B", [extent], dace.float64)
    state = sdfg.add_state("s")
    read = state.add_access("A")
    entry, exit_node = state.add_map("m", dict(i=f"{begin}:{extent}"))
    body = state.add_tasklet("scale", {"inp"}, {"out"}, "out = inp * 2.0")
    state.add_memlet_path(read, entry, body, dst_conn="inp", memlet=Memlet("A[i]"))
    state.add_memlet_path(body, exit_node, state.add_access("B"), src_conn="out", memlet=Memlet("B[i]"))
    if with_scratch:
        plant_write_only_scratch(sdfg, state, entry)
    sdfg.validate()
    return sdfg, state, entry


def rebinding_map(begin: int, extent: int) -> tuple[SDFG, nodes.MapEntry]:
    """A map whose body NestedSDFG binds the map parameter under a different inner name.

    That binding is what ``rebinds_params`` refuses: the rebase substitutes ``i -> i + begin`` in a
    body that spells the parameter ``k``, finds nothing to rewrite, and hands ``k`` the shifted
    value. The scratch beside it is what used to hide the NestedSDFG from the refusal.
    """
    inner = SDFG("inner")
    inner.add_array("iin", [extent], dace.float64)
    inner.add_array("iout", [extent], dace.float64)
    inner.add_symbol("k", dace.int64)
    istate = inner.add_state("is")
    itasklet = istate.add_tasklet("scale", {"x"}, {"y"}, "y = x * 2.0")
    istate.add_edge(istate.add_access("iin"), None, itasklet, "x", Memlet("iin[k]"))
    istate.add_edge(itasklet, "y", istate.add_access("iout"), None, Memlet("iout[k]"))

    sdfg = SDFG("rebinding")
    sdfg.add_array("A", [extent], dace.float64)
    sdfg.add_array("B", [extent], dace.float64)
    state = sdfg.add_state("s")
    read = state.add_access("A")
    entry, exit_node = state.add_map("m", dict(i=f"{begin}:{extent}"))
    nested = state.add_nested_sdfg(inner, {"iin": None}, {"iout": None}, {"k": "i"})
    state.add_memlet_path(read, entry, nested, dst_conn="iin", memlet=Memlet(f"A[0:{extent}]"))
    state.add_memlet_path(nested, exit_node, state.add_access("B"), src_conn="iout", memlet=Memlet("B[i]"))
    plant_write_only_scratch(sdfg, state, entry)
    # Already in the nested SDFG contract: converting a legacy body would rename ``k`` to ``i``.
    sdfg.validate()
    return sdfg, entry


def increment_leaf(name: str) -> SDFG:
    """A one-state ``y = x + 1`` SDFG, the shape MapFusion leaves as a map-body sibling."""
    inner = SDFG(name)
    inner.add_array("x", [1], dace.float64)
    inner.add_array("y", [1], dace.float64)
    state = inner.add_state("s")
    tasklet = state.add_tasklet("inc", {"a"}, {"b"}, "b = a + 1.0")
    state.add_edge(state.add_access("x"), None, tasklet, "a", Memlet("x[0]"))
    state.add_edge(tasklet, "b", state.add_access("y"), None, Memlet("y[0]"))
    return inner


def map_of_sibling_nsdfgs(siblings: int, with_scratch: bool) -> tuple[SDFG, SDFGState, nodes.MapEntry]:
    """A map body holding ``siblings`` independent NestedSDFGs, optionally beside a scratch sink."""
    sdfg = SDFG("siblings")
    for name in ("A", "B", "C"):
        sdfg.add_array(name, [16], dace.float64)
    state = sdfg.add_state("s")
    read = state.add_access("A")
    entry, exit_node = state.add_map("m", dict(i="0:16"))
    for index, out_name in enumerate(("B", "C")[:siblings]):
        nested = state.add_nested_sdfg(increment_leaf(f"leaf{index}"), {"x": None}, {"y": None}, {})
        state.add_memlet_path(read, entry, nested, dst_conn="x", memlet=Memlet("A[i]"))
        state.add_memlet_path(
            nested, exit_node, state.add_access(out_name), src_conn="y", memlet=Memlet(f"{out_name}[i]")
        )
    if with_scratch:
        plant_write_only_scratch(sdfg, state, entry)
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()
    return sdfg, state, entry


def body_node_names(state: SDFGState, entry: nodes.MapEntry) -> list[str]:
    return sorted(str(n) for n in map_scope.map_body_nodes(state, entry))


def nsdfgs_in_body(state: SDFGState, entry: nodes.MapEntry) -> list[nodes.NestedSDFG]:
    return [n for n in map_scope.map_body_nodes(state, entry) if isinstance(n, nodes.NestedSDFG)]


def test_a_map_scope_holding_nothing_counts_zero_body_nodes():
    """The empty bracket: a map entry wired straight to its exit must count zero, or no non-zero
    count from this helper means anything."""
    sdfg = SDFG("empty_body")
    state = sdfg.add_state("s")
    entry, exit_node = state.add_map("m", dict(i="0:16"))
    state.add_edge(entry, None, exit_node, None, Memlet())
    sdfg.validate()

    assert map_scope.map_body_nodes(state, entry) == []


def test_a_write_only_scratch_scalar_is_a_map_body_node():
    """The other half of the bracket: the sink and everything beside it are counted, where the
    reachability walk reported the whole body as empty."""
    sdfg, state, entry = scaled_copy_map(begin=2, extent=16, with_scratch=True)

    scratch = next(n for n in state.nodes() if isinstance(n, nodes.AccessNode) and n.data == SCRATCH)
    assert state.out_edges(scratch) == [], "the planted scratch must be the sink shape that empties the walk"
    assert body_node_names(state, entry) == ["scale", "write_zanew_0", "zanew_0"]
    assert state.all_nodes_between(entry, state.exit_node(entry)) == set(), (
        "the reachability walk is expected to keep discarding this body -- that is the bug being worked around"
    )


def test_rebasing_a_map_beside_a_write_only_scratch_shifts_the_body_reads():
    """``NormalizeIterationDomains`` on ``i in [2, 16)``: the range becomes 0-based AND every body
    memlet gains the ``+ 2``. Shifting one without the other reads the wrong two elements."""
    sdfg, state, entry = scaled_copy_map(begin=2, extent=16, with_scratch=True)

    NormalizeIterationDomains().apply_pass(sdfg, {})

    assert str(entry.map.range) == "0:14"
    scale = next(n for n in state.nodes() if isinstance(n, nodes.Tasklet) and n.label == "scale")
    assert sorted(str(e.data) for e in state.all_edges(scale)) == ["A[i + 2]", "B[i + 2]"]
    sdfg.validate()

    a = np.arange(16, dtype=np.float64)
    b = np.zeros(16, dtype=np.float64)
    sdfg(A=a, B=b)
    expected = np.zeros(16, dtype=np.float64)
    expected[2:] = a[2:] * 2.0
    assert np.array_equal(b, expected)


def test_rebasing_is_refused_when_a_scratch_bearing_body_rebinds_the_map_parameter():
    """A body NestedSDFG binding ``k -> i`` cannot be shifted, and the scratch beside it must not
    hide that NestedSDFG from the refusal: the map range stays exactly as written."""
    sdfg, entry = rebinding_map(begin=2, extent=16)

    NormalizeIterationDomains().apply_pass(sdfg, {})

    assert str(entry.map.range) == "2:16"


def test_sibling_nested_sdfgs_beside_a_write_only_scratch_are_still_merged():
    """``NormalizeMapBody`` must see both siblings through the scratch and sequence them into one
    NestedSDFG -- the merge that exposes same-condition guards to ConditionFusion."""
    sdfg, state, entry = map_of_sibling_nsdfgs(siblings=2, with_scratch=True)
    assert len(nsdfgs_in_body(state, entry)) == 2

    merged = NormalizeMapBody().apply_pass(sdfg, {})

    assert merged == 1
    assert len(nsdfgs_in_body(state, entry)) == 1
    sdfg.validate()


def test_a_lone_nested_sdfg_beside_a_write_only_scratch_is_left_alone():
    """One sibling is nothing to merge: the pass must report no change rather than rewrite a body
    it can now finally see."""
    sdfg, state, entry = map_of_sibling_nsdfgs(siblings=1, with_scratch=True)

    merged = NormalizeMapBody().apply_pass(sdfg, {})

    assert merged is None
    assert len(nsdfgs_in_body(state, entry)) == 1
    sdfg.validate()


def test_rebasing_is_refused_when_nested_sdfg_connector_or_shift_symbol_would_desync():
    """Rebasing a loop ``i = start .. N`` when a body NestedSDFG binds ``i`` without ``start`` (or connects a
    transient whose shape depends on ``i``) must refuse rather than desynchronizing the nested descriptor."""
    from dace.sdfg.state import LoopRegion

    inner = SDFG("inner")
    inner.add_symbol("i", dace.int64)
    inner.add_array("buf", ["i + 1"], dace.float64)
    istate = inner.add_state("is")
    t = istate.add_tasklet("zero", {}, {"out"}, "out = 0.0")
    istate.add_edge(t, "out", istate.add_write("buf"), None, Memlet("buf[0]"))

    sdfg = SDFG("outer_symbolic_rebase")
    sdfg.add_symbol("start", dace.int64)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("buf", ["i + 1"], dace.float64, transient=True)
    loop = LoopRegion("L", "i < N", "i", "i = start", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("body", is_start_block=True)
    nsdfg = state.add_nested_sdfg(inner, {}, {"buf"}, {"i": "i"})
    state.add_edge(nsdfg, "buf", state.add_write("buf"), None, Memlet("buf[0:i + 1]"))
    sdfg.validate()

    assert NormalizeIterationDomains().apply_pass(sdfg, {}) is None
    assert loop.init_statement.as_string == "i = start"
    sdfg.validate()


if __name__ == "__main__":
    test_a_map_scope_holding_nothing_counts_zero_body_nodes()
    test_a_write_only_scratch_scalar_is_a_map_body_node()
    test_rebasing_a_map_beside_a_write_only_scratch_shifts_the_body_reads()
    test_rebasing_is_refused_when_a_scratch_bearing_body_rebinds_the_map_parameter()
    test_sibling_nested_sdfgs_beside_a_write_only_scratch_are_still_merged()
    test_a_lone_nested_sdfg_beside_a_write_only_scratch_is_left_alone()
    test_rebasing_is_refused_when_nested_sdfg_connector_or_shift_symbol_would_desync()
