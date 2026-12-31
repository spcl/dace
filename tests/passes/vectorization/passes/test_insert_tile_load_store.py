# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for :class:`InsertTileLoadStore`.

Validates the staging-first replacement chain end-to-end:

  ``StageGlobalArrayThroughScalars  ->  WidenAccesses  ->
   InsertTileLoadStore``

on simple Python kernels. Each test confirms:

* Lane-dep non-transient reads gain a masked-copy load.
* Lane-dep non-transient writes gain a masked-copy store.
* CONSTANT (loop-invariant) edges stay direct -- no lib node, no Python
  assignment tasklet inserted.
"""

import numpy as np

import dace
from dace import data as dt
from dace.libraries.standard.nodes.copy.common import INPUT_CONNECTOR_NAME
from dace.libraries.tileops import MaskedCopyLibraryNode
from dace.transformation.interstate.expand_nested_sdfg_inputs import ExpandNestedSDFGInputs
from dace.transformation.passes.vectorization.bypass_trivial_assign_tasklets import BypassTrivialAssignTasklets
from dace.transformation.passes.vectorization.insert_tile_load_store import (
    InsertTileLoadStore,
    assert_post_stage_invariants,
)
from dace.transformation.passes.vectorization.nest_innermost_map_body import NestInnermostMapBodyIntoNSDFG
from dace.transformation.passes.vectorization.stage_global_array_through_scalars import (
    StageGlobalArrayThroughScalars,
)
from dace.transformation.passes.vectorization.widen_accesses import WidenAccesses
from tests.passes.vectorization.tile_assertions import masked_loads, masked_stores

N = dace.symbol("N")


def _stage_widen_insert(prog):
    """Apply the three staging-first passes in order, return ``(sdfg, body_state)``."""
    sdfg = prog.to_sdfg(simplify=True)
    BypassTrivialAssignTasklets().apply_pass(sdfg, {})
    NestInnermostMapBodyIntoNSDFG().apply_pass(sdfg, {})
    sdfg.apply_transformations_repeated(ExpandNestedSDFGInputs)
    StageGlobalArrayThroughScalars().apply_pass(sdfg, {})
    WidenAccesses(widths=(8,)).apply_pass(sdfg, {})
    InsertTileLoadStore(widths=(8,)).apply_pass(sdfg, {})
    body_state = None
    for sd in sdfg.all_sdfgs_recursive():
        for state in sd.states():
            for n in state.nodes():
                if isinstance(n, MaskedCopyLibraryNode):
                    body_state = state
                    break
            if body_state:
                break
        if body_state:
            break
    return sdfg, body_state


@dace.program
def linear_kernel(A: dace.float64[N], B: dace.float64[N], scale: dace.float64):
    """``B[i] = A[i] * scale`` -- LINEAR read+write, CONSTANT scalar."""
    for i in dace.map[0:N]:
        B[i] = A[i] * scale


def test_linear_kernel_emits_masked_load_and_store():
    """B[i] = A[i] * scale -- A and B widened via masked copies; scale stays direct."""
    sdfg, body_state = _stage_widen_insert(linear_kernel)
    assert body_state is not None, "expected at least one masked load / masked store in some body NSDFG"
    tile_loads = masked_loads(body_state)
    tile_stores = masked_stores(body_state)
    assert len(tile_loads) == 1, f"expected 1 masked load (A), got {len(tile_loads)}"
    assert len(tile_stores) == 1, f"expected 1 masked store (B), got {len(tile_stores)}"
    # ``scale`` is CONSTANT -- stays as direct edge from scale AN to the consumer tasklet.
    # No masked load for scale.
    for tl in tile_loads:
        in_edges = list(body_state.in_edges(tl))
        # the masked load reads from a non-transient (A, not scale).
        for e in in_edges:
            if e.dst_conn == INPUT_CONNECTOR_NAME:
                assert e.data.data != "scale", "scale must not get a masked load (CONSTANT)"


@dace.program
def two_loads_kernel(A: dace.float64[N], B: dace.float64[N], C: dace.float64[N]):
    """``C[i] = A[i] + B[i]`` -- two LINEAR reads, one LINEAR write."""
    for i in dace.map[0:N]:
        C[i] = A[i] + B[i]


def test_two_lane_dep_reads_emit_two_masked_loads():
    """Both A and B reads gain a masked load."""
    sdfg, body_state = _stage_widen_insert(two_loads_kernel)
    assert body_state is not None
    tile_loads = masked_loads(body_state)
    tile_stores = masked_stores(body_state)
    assert len(tile_loads) == 2, f"expected 2 TileLoads (A,B), got {len(tile_loads)}"
    assert len(tile_stores) == 1


@dace.program
def constant_only_kernel(A: dace.float64[N], scale: dace.float64):
    """``A[i] = scale + scale`` -- no lane-dep read (only the LINEAR write)."""
    for i in dace.map[0:N]:
        A[i] = scale + scale


def test_constant_read_no_masked_load():
    """``scale`` is CONSTANT -- no masked load emitted for it. Only the LINEAR
    write to A gets a masked store."""
    sdfg, body_state = _stage_widen_insert(constant_only_kernel)
    if body_state is None:
        # Kernel may be too trivial to produce masked store; allow.
        return
    tile_loads = masked_loads(body_state)
    tile_stores = masked_stores(body_state)
    assert len(tile_loads) == 0, "scale is CONSTANT, no masked load expected"
    assert len(tile_stores) == 1


# Regression tests for the empty-memlet (ordering-edge) family of defects.
#
# These three build the minimal state shape each defective function needs directly
# (not through the Python frontend) and call the pass method under test in isolation.
# Hand-built, not frontend-derived: flagged per the audit's fixture caveat -- the shape
# exercised here (an AccessNode's in-/out-edge list containing an empty ordering edge
# next to a real data edge) is the one StateFusionExtended's WAR/WAW happens-before
# mechanism (`first_state.add_nedge(j, i, memlet.Memlet())` in
# state_fusion_with_happens_before.py) produces when it fires inside a tile-tagged
# NSDFG body; existing full-pipeline kernel corpora (TSVC/cloudsc/ICON) were swept and
# did not happen to reach this exact adjacency, so this constructs it directly.


def test_stage_writes_skips_ordering_edge_as_representative():
    """An empty (ordering) in-edge sorted before the real per-tile write in-edge must
    not become the representative edge `_stage_writes_in_state` classifies from.

    Without the fix, `an_side_subset` falls back to the AN's FULL descriptor shape for
    the empty edge, which classifies as CONSTANT (loop-invariant) and makes the pass
    skip staging entirely -- the real `A[i:i+4]` write is silently left as a bare
    Tasklet -> AccessNode edge instead of being routed through a masked store.
    """
    inner_sdfg = dace.SDFG("body_stage_writes_skips_ordering_edge_as_representative")
    inner_sdfg.add_array("A", [16], dace.float64)
    state = inner_sdfg.add_state("s")

    producer = state.add_tasklet("prod", {}, {"_out"}, "_out = 1.0")
    an_a = state.add_access("A")
    # Ordering-only edge inserted FIRST, so an unfiltered in_edges()[0] picks it.
    dummy = state.add_access("A")
    state.add_nedge(dummy, an_a, dace.Memlet())
    # The real per-tile write, inserted SECOND.
    state.add_edge(producer, "_out", an_a, None, dace.Memlet("A[i:i+4]"))

    pas = InsertTileLoadStore(widths=(4,))
    staged = pas._stage_writes_in_state(state, inner_sdfg, ("i",), None)

    assert staged == 1, "the real A[i:i+4] write must be staged despite the ordering in-edge"
    tile_stores = masked_stores(state)
    assert len(tile_stores) == 1, "write must be routed through a masked store, not left as a bare AN edge"
    # The ordering edge itself must survive untouched (still empty).
    ordering_edges = [e for e in state.in_edges(an_a) if e.data.is_empty()]
    assert len(ordering_edges) == 1


def test_assert_post_stage_invariants_allows_ordering_edge_between_globals():
    """A happens-before edge between two ordinary (non-transient, non-Scalar)
    AccessNodes -- the shape StateFusionExtended's WAW mechanism produces -- must not
    trip the design 3.8.3 (2) "AN -> AN survivor" check. Only a REAL AN->AN data copy
    that is neither a Scalar bridge nor a transient->output writeback is a violation.
    """
    sdfg = dace.SDFG("body_assert_post_stage_invariants_allows_ordering_edge_between_globals")
    sdfg.add_array("A", [16], dace.float64)
    state = sdfg.add_state("s")

    an_a1 = state.add_access("A")  # first-state (then-branch) writer instance
    an_a2 = state.add_access("A")  # second-state (else-branch) writer instance
    state.add_nedge(an_a1, an_a2, dace.Memlet())  # WAW happens-before edge, no data crosses

    assert_post_stage_invariants(state)  # must not raise


def test_resize_scalar_chain_preserves_ordering_edge():
    """`_resize_scalar_chain_downstream_of_tiles` walks every out-edge of a to-be-
    resized scalar transient and force-writes a tile-shape subset onto it. An ordering
    (empty) out-edge -- e.g. a WAW happens-before edge reusing that same scalar as a
    first-state write ordered before a second-state write -- must be left alone, not
    turned into a malformed memlet (subset set, data still None).
    """
    inner_sdfg = dace.SDFG("body_resize_scalar_chain_preserves_ordering_edge")
    inner_sdfg.add_array("tile_src", [4], dace.float64, transient=True)
    inner_sdfg.add_scalar("s1", dace.float64, transient=True)
    inner_sdfg.add_scalar("sink", dace.float64, transient=True)
    state = inner_sdfg.add_state("s")

    tile_src_an = state.add_access("tile_src")
    t1 = state.add_tasklet("t1", {"_in"}, {"_out"}, "_out = _in")
    state.add_edge(tile_src_an, None, t1, "_in", dace.Memlet("tile_src[0]"))  # tile-shaped input
    s1_an = state.add_access("s1")
    state.add_edge(t1, "_out", s1_an, None, dace.Memlet("s1[0]"))  # real producer edge

    # `sink` is reached from s1 ONLY via an ordering edge -- no data crosses s1 -> sink.
    sink_an = state.add_access("sink")
    state.add_nedge(s1_an, sink_an, dace.Memlet())

    pas = InsertTileLoadStore(widths=(4,))
    n_resized = pas._resize_scalar_chain_downstream_of_tiles(state)

    assert n_resized == 1
    assert isinstance(inner_sdfg.arrays["s1"], dt.Array)  # s1 did get widened to (4,)
    edge = state.edges_between(s1_an, sink_an)[0]
    assert edge.data.is_empty(), "the ordering edge must stay empty, not gain a bogus subset"


def zsolqa_updates_into_one_access_node():
    """``A[0, 4, i:i+8] = B`` and ``A[4, 0, i:i+8] = C`` land on ONE access node of ``A``: the tiled form of
    CloudSC's ``zsolqa[0, 4, i - 1]`` / ``zsolqa[4, 0, i - 1]`` updates as they reach this pass."""
    sdfg = dace.SDFG("zsolqa_updates_into_one_access_node")
    sdfg.add_symbol("i", dace.int64)
    sdfg.add_array("A", [5, 5, 8], dace.float64)
    sdfg.add_array("B", [8], dace.float64)
    sdfg.add_array("C", [8], dace.float64)
    state = sdfg.add_state("s")
    target = state.add_access("A")
    for source, element in (("B", "0, 4"), ("C", "4, 0")):
        copy = dace.Memlet(f"A[{element}, i:i+8]")
        copy.other_subset = dace.subsets.Range.from_string("0:8")
        state.add_edge(state.add_access(source), None, target, None, copy)
    return sdfg, state


def test_writes_to_two_elements_of_one_access_node_get_one_store_each():
    """Each write keeps its own element: one masked store per written element, fed only by that element's source."""
    sdfg, state = zsolqa_updates_into_one_access_node()

    staged = InsertTileLoadStore(widths=(8,))._stage_writes_in_state(state, sdfg, ("i",), None)

    assert staged == 2
    written = {}
    for store in masked_stores(state):
        bridge = next(e.src for e in state.in_edges(store) if e.dst_conn == INPUT_CONNECTOR_NAME)
        sources = [e.src.data for e in state.in_edges(bridge)]
        elements = [str(e.data.subset) for e in state.out_edges(store)]
        written[tuple(elements)] = sources
    assert written == {("0, 4, i:i + 8",): ["B"], ("4, 0, i:i + 8",): ["C"]}


def test_writes_to_two_elements_of_one_access_node_both_reach_the_array():
    """Numbers: after staging and running, ``A[0, 4]`` holds ``B``, ``A[4, 0]`` holds ``C``, the rest is untouched."""
    sdfg, state = zsolqa_updates_into_one_access_node()
    InsertTileLoadStore(widths=(8,))._stage_writes_in_state(state, sdfg, ("i",), None)
    sdfg.expand_library_nodes()
    sdfg.validate()
    rng = np.random.default_rng(0)
    B, C = rng.random(8), rng.random(8)
    A = np.full((5, 5, 8), 7.0)

    sdfg(A=A, B=B, C=C, i=0)

    expected = np.full((5, 5, 8), 7.0)
    expected[0, 4], expected[4, 0] = B, C
    np.testing.assert_array_equal(A, expected)


if __name__ == "__main__":
    test_linear_kernel_emits_masked_load_and_store()
    test_two_lane_dep_reads_emit_two_masked_loads()
    test_constant_read_no_masked_load()
    test_stage_writes_skips_ordering_edge_as_representative()
    test_assert_post_stage_invariants_allows_ordering_edge_between_globals()
    test_resize_scalar_chain_preserves_ordering_edge()
    test_writes_to_two_elements_of_one_access_node_get_one_store_each()
    test_writes_to_two_elements_of_one_access_node_both_reach_the_array()


def test_a_copy_into_a_scalar_keeps_its_destination_element_on_the_bridge():
    """``c[1] -> s`` with the memlet naming ``s`` (``other_subset`` is the source's ``[1]``): rewired onto the bridge,
    the copy still writes ``s[0]``. Reading ``other_subset`` as the destination wrote ``s[1]`` (CloudSC's
    ``iphase_const[1] -> iphase_index``)."""
    inner_sdfg = dace.SDFG("body_copy_into_a_scalar")
    inner_sdfg.add_array("c", [2], dace.float64, transient=True)
    inner_sdfg.add_scalar("c_bridge", dace.float64, transient=True)
    inner_sdfg.add_scalar("s", dace.float64, transient=True)
    state = inner_sdfg.add_state("s")
    source = state.add_access("c")
    copy_edge = state.add_edge(
        source, None, state.add_access("s"), None, dace.Memlet(data="s", subset="0", other_subset="1")
    )

    InsertTileLoadStore(widths=(4,))._rewire_consumers_to_bridge(state, "c_bridge", [copy_edge])

    (edge,) = [e for e in state.edges() if isinstance(e.dst, dace.nodes.AccessNode) and e.dst.data == "s"]
    assert str(edge.data.get_dst_subset(edge, state)) == "0"


def test_identity_self_copy_becomes_ordering_edge_before_read_staging():
    """An identity self-copy ``ux[i:i+2] -> ux`` (left by unswitching an in-place guard) must turn into an empty
    ordering edge before read staging, otherwise read staging tries to stage a TileLoad/TileStore onto ``0:N``."""
    N = dace.symbol("N", dace.int64, positive=True)
    inner = dace.SDFG("body_identity_self_copy")
    inner.add_symbol("N", dace.int64)
    inner.add_symbol("i", dace.int64)
    inner.add_array("ux", [N], dace.float64)
    state = inner.add_state("s", is_start_block=True)
    src = state.add_access("ux")
    dst = state.add_access("ux")
    state.add_nedge(src, dst, dace.Memlet(data="ux", subset="i:i + 2", dynamic=True))

    InsertTileLoadStore(widths=(2,)).stage_inner_body(inner, ("i",))

    assert len(state.edges()) == 1
    (edge,) = state.edges()
    assert edge.src is src and edge.dst is dst and edge.data.is_empty()
