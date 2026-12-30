# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for :class:`NormalizeMapBody`.

The pass consolidates a map body that mixes control flow with siblings into a
single NestedSDFG (sequencing the siblings), so downstream ``ConditionFusion``
can fold same-condition guards that MapFusion left in separate nested SDFGs.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MPI4PY_RC_INITIALIZE", "0")
os.environ.setdefault("OMPI_MCA_pml", "ob1")
os.environ.setdefault("OMPI_MCA_btl", "self,vader")
os.environ.setdefault("UCX_VFS_ENABLE", "n")

import numpy as np
import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.dealias import convert_legacy_nested_sdfgs
from dace.sdfg.graph import SubgraphView
from dace.sdfg.propagation import propagate_memlets_sdfg
from dace.sdfg.sdfg import scope_bound_names
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion
from dace.transformation.dataflow import OTFMapFusion
from dace.transformation.dataflow.map_fusion_horizontal import MapFusionHorizontal
from dace.transformation.helpers import nest_state_subgraph
from dace.transformation.interstate.loop_to_map import LoopToMap
from dace.transformation.interstate.state_fusion_with_happens_before import StateFusionExtended
from dace.transformation.passes.canonicalize.normalization.normalize_map_body import NormalizeMapBody
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.pattern_matching import PatternMatchAndApplyRepeated
from tests.cfg_tree import assert_tree_matches_a_reset, spy_on_resets

N = dace.symbol("N")
M = dace.symbol("M")


@dace.program
def _two_guarded_loops_idx(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    for i in range(N):
        if i % 2 == 0:
            b[i] = a[i] + 1.0
    for i in range(N):
        if i % 2 == 0:
            c[i] = a[i] * 2.0


@dace.program
def _two_plain_loops(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    for i in range(N):
        b[i] = a[i] + 1.0
    for i in range(N):
        c[i] = a[i] * 2.0


def _body_nsdfg_count(sdfg: dace.SDFG) -> int:
    """Max number of NestedSDFG nodes inside any single top-level map body."""
    counts = [0]
    for st in sdfg.states():
        counts.extend(
            sum(1 for x in st.all_nodes_between(n, st.exit_node(n)) if isinstance(x, nodes.NestedSDFG))
            for n in st.nodes()
            if isinstance(n, nodes.MapEntry) and st.entry_node(n) is None
        )
    return max(counts)


def _num_condblocks(sdfg: dace.SDFG) -> int:
    return sum(1 for cb in sdfg.all_control_flow_regions(recursive=True) if isinstance(cb, ConditionalBlock))


def test_merges_two_sibling_nsdfgs_into_one():
    """A fused map body with two guarded nested SDFGs -> one nested SDFG whose
    CFG sequences both; ConditionFusion then folds the two guards; valid + exact."""
    # Canonicalize up to (but not through) the map-body normalization by using
    # the standalone pass on the already-fused two-guarded-map form.
    sdfg = _two_guarded_loops_idx.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    # The pipeline now already normalizes+merges, so the end state has one guard;
    # re-running the pass must be a safe no-op, and the merged form must be valid.
    assert _num_condblocks(sdfg) == 1, "canon must leave a single merged in-map guard"
    assert _body_nsdfg_count(sdfg) <= 1, "the map body must be a single nested SDFG"
    assert NormalizeMapBody().apply_pass(sdfg, {}) is None, "re-run must be a no-op on the normalized form"
    sdfg.validate()

    n = 16
    rng = np.random.default_rng(0)
    a = rng.random(n)
    b, c = np.zeros(n), np.zeros(n)
    sdfg(a=a.copy(), b=b, c=c, N=n)
    even = np.arange(n) % 2 == 0
    assert np.allclose(b, np.where(even, a + 1.0, 0.0))
    assert np.allclose(c, np.where(even, a * 2.0, 0.0))


def test_all_tasklet_body_untouched():
    """A map body with no nested SDFG (all tasklets) is left unchanged."""
    sdfg = _two_plain_loops.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    before = _body_nsdfg_count(sdfg)
    assert NormalizeMapBody().apply_pass(sdfg, {}) is None, "no control flow -> no-op"
    assert _body_nsdfg_count(sdfg) == before
    sdfg.validate()

    n = 16
    rng = np.random.default_rng(1)
    a = rng.random(n)
    b, c = np.zeros(n), np.zeros(n)
    sdfg(a=a.copy(), b=b, c=c, N=n)
    assert np.allclose(b, a + 1.0)
    assert np.allclose(c, a * 2.0)


def _sibling_nsdfg(label: str, with_tmp_conn: bool, with_tmp_array: bool):
    """A one-state nested SDFG: reads scalar ``x`` -> writes scalar ``o``. Optionally the
    writing tasklet's out-connector is named ``tmp`` (``with_tmp_conn``) or an inner
    transient scalar is named ``tmp`` (``with_tmp_array``)."""
    nsdfg = dace.SDFG(label)
    nsdfg.add_scalar("x", dace.float64)
    nsdfg.add_scalar("o", dace.float64)
    st = nsdfg.add_state("st_" + label)
    conn = "tmp" if with_tmp_conn else "r"
    rd = st.add_access("x")
    if with_tmp_array:
        nsdfg.add_scalar("tmp", dace.float64, transient=True)
        t = st.add_tasklet(label + "_t", {"a"}, {conn}, f"{conn} = a + 1.0")
        mid = st.add_access("tmp")
        st.add_edge(rd, None, t, "a", dace.Memlet("x[0]"))
        st.add_edge(t, conn, mid, None, dace.Memlet("tmp[0]"))
        st.add_edge(mid, None, st.add_access("o"), None, dace.Memlet("o[0]"))
    else:
        t = st.add_tasklet(label + "_t", {"a"}, {conn}, f"{conn} = a + 2.0")
        st.add_edge(rd, None, t, "a", dace.Memlet("x[0]"))
        st.add_edge(t, conn, st.add_access("o"), None, dace.Memlet("o[0]"))
    return nsdfg


# Reproducer: Canonicalization + vectorization: Symm BLAS lift, WCR nested-reduction fix, pow/ipow cleanup (9b80c9ac52)
def test_merge_siblings_data_vs_connector_name_collision():
    """``_merge_siblings`` must uniquify a tail array against base's tasklet connector
    names, not only its array names: base sibling writes through a connector ``tmp``,
    tail sibling owns an array ``tmp`` -- merging the array in unchecked collides with the
    connector (``'tmp' already used as ... array name``). The tail array must be renamed."""
    sdfg = dace.SDFG("merge_conn_collision")
    for arr in ("X", "A", "B"):
        sdfg.add_array(arr, [N], dace.float64)
    state = sdfg.add_state()
    me, mx = state.add_map("m", {"i": "0:N"})
    # sibling A: tasklet out-connector named 'tmp'; sibling B: inner array named 'tmp'.
    sibA = _sibling_nsdfg("sibA", with_tmp_conn=True, with_tmp_array=False)
    sibB = _sibling_nsdfg("sibB", with_tmp_conn=False, with_tmp_array=True)
    nA = state.add_nested_sdfg(sibA, {"x"}, {"o"})
    nB = state.add_nested_sdfg(sibB, {"x"}, {"o"})
    rd = state.add_read("X")
    state.add_memlet_path(rd, me, nA, dst_conn="x", memlet=dace.Memlet("X[i]"))
    state.add_memlet_path(rd, me, nB, dst_conn="x", memlet=dace.Memlet("X[i]"))
    state.add_memlet_path(nA, mx, state.add_write("A"), src_conn="o", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(nB, mx, state.add_write("B"), src_conn="o", memlet=dace.Memlet("B[i]"))
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()

    assert NormalizeMapBody().apply_pass(sdfg, {}) is not None, "the two siblings should merge"
    sdfg.validate()  # would raise the connector/array-name collision without the fix
    merged = [n for st in sdfg.states() for n in st.nodes() if isinstance(n, nodes.NestedSDFG)]
    assert len(merged) == 1, "siblings merged into one nested SDFG"

    n = 8
    rng = np.random.default_rng(0)
    X = rng.random(n)
    A, B = np.zeros(n), np.zeros(n)
    sdfg(X=X.copy(), A=A, B=B, N=n)
    assert np.allclose(A, X + 2.0) and np.allclose(B, X + 1.0)


def test_merge_siblings_carries_a_constant_of_the_tail():
    """``constants_prop`` holds ``(descriptor, value)``: the tail's array constant arrives in the merged body as is."""
    sdfg = dace.SDFG("merge_constant")
    for arr in ("X", "A", "B"):
        sdfg.add_array(arr, [N], dace.float64)
    state = sdfg.add_state()
    me, mx = state.add_map("m", {"i": "0:N"})
    base = _sibling_nsdfg("sibA", with_tmp_conn=True, with_tmp_array=False)
    tail = _sibling_nsdfg("sibB", with_tmp_conn=False, with_tmp_array=True)
    table = np.array([2, 3, 4], dtype=np.int32)
    tail.add_constant("table", table)
    n_base = state.add_nested_sdfg(base, {"x"}, {"o"})
    n_tail = state.add_nested_sdfg(tail, {"x"}, {"o"})
    read = state.add_read("X")
    state.add_memlet_path(read, me, n_base, dst_conn="x", memlet=dace.Memlet("X[i]"))
    state.add_memlet_path(read, me, n_tail, dst_conn="x", memlet=dace.Memlet("X[i]"))
    state.add_memlet_path(n_base, mx, state.add_write("A"), src_conn="o", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(n_tail, mx, state.add_write("B"), src_conn="o", memlet=dace.Memlet("B[i]"))
    convert_legacy_nested_sdfgs(sdfg)

    assert NormalizeMapBody().apply_pass(sdfg, {}) is not None
    merged = next(n for st in sdfg.states() for n in st.nodes() if isinstance(n, nodes.NestedSDFG))
    assert np.array_equal(merged.sdfg.constants_prop["table"][1], table)


def test_the_merged_node_declares_an_extent_with_the_type_of_the_sibling():
    """A scratch array of the tail has the extent ``K``, an int64 that the first sibling does not know: the merged node
    declares it int64 (velocity_tendencies: ``Symbol "p_int_geofac_rot_d0" has the type int, but needs int64_t``)."""
    sdfg = dace.SDFG("merge_extent_type")
    sdfg.add_symbol("K", dace.int64)
    for arr in ("X", "A", "B"):
        sdfg.add_array(arr, [N], dace.float64)
    state = sdfg.add_state()
    me, mx = state.add_map("m", {"i": "0:N"})
    base = _sibling_nsdfg("sibA", with_tmp_conn=True, with_tmp_array=False)
    tail = _sibling_nsdfg("sibB", with_tmp_conn=False, with_tmp_array=True)
    tail.remove_data("tmp", validate=False)
    tail.add_symbol("K", dace.int64)
    tail.add_transient("tmp", ["K"], dace.float64)
    n_base = state.add_nested_sdfg(base, {"x"}, {"o"})
    n_tail = state.add_nested_sdfg(tail, {"x"}, {"o"}, symbol_mapping={"K": "K"})
    read = state.add_read("X")
    state.add_memlet_path(read, me, n_base, dst_conn="x", memlet=dace.Memlet("X[i]"))
    state.add_memlet_path(read, me, n_tail, dst_conn="x", memlet=dace.Memlet("X[i]"))
    state.add_memlet_path(n_base, mx, state.add_write("A"), src_conn="o", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(n_tail, mx, state.add_write("B"), src_conn="o", memlet=dace.Memlet("B[i]"))
    convert_legacy_nested_sdfgs(sdfg)

    assert NormalizeMapBody().apply_pass(sdfg, {}) is not None
    (merged,) = (n for st in sdfg.states() for n in st.nodes() if isinstance(n, nodes.NestedSDFG))
    assert merged.sdfg.symbols["K"] == dace.int64
    sdfg.validate()


def test_siblings_joined_through_a_tasklet_stay_apart():
    """``A`` feeds a tasklet that feeds ``B``: merged, the node would write the tasklet's input and read its output,
    a cycle (warpx_esirkepov_deposition on GPU: ``State should be acyclic``)."""
    sdfg = dace.SDFG("merge_through_tasklet")
    for arr in ("X", "B"):
        sdfg.add_array(arr, [N], dace.float64)
    sdfg.add_array("t", [N], dace.float64, transient=True)
    sdfg.add_array("u", [N], dace.float64, transient=True)
    state = sdfg.add_state()
    me, mx = state.add_map("m", {"i": "0:N"})
    first = state.add_nested_sdfg(_sibling_nsdfg("first", False, False), {"x"}, {"o"})
    second = state.add_nested_sdfg(_sibling_nsdfg("second", False, False), {"x"}, {"o"})
    triple = state.add_tasklet("triple", {"a"}, {"b"}, "b = 3 * a")
    t, u = state.add_access("t"), state.add_access("u")
    state.add_memlet_path(state.add_read("X"), me, first, dst_conn="x", memlet=dace.Memlet("X[i]"))
    state.add_edge(first, "o", t, None, dace.Memlet("t[i]"))
    state.add_edge(t, None, triple, "a", dace.Memlet("t[i]"))
    state.add_edge(triple, "b", u, None, dace.Memlet("u[i]"))
    state.add_edge(u, None, second, "x", dace.Memlet("u[i]"))
    state.add_memlet_path(second, mx, state.add_write("B"), src_conn="o", memlet=dace.Memlet("B[i]"))
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()

    assert NormalizeMapBody().apply_pass(sdfg, {}) is None, "a cycle-risk pair must refuse the merge"
    assert sum(1 for n in state.nodes() if isinstance(n, nodes.NestedSDFG)) == 2, "both siblings stay apart"
    assert triple in state.nodes(), "the tasklet between the siblings is preserved"
    assert any(e.dst is triple for e in state.edges()) and any(e.src is triple for e in state.edges()), (
        "the through-tasklet edges are preserved"
    )
    sdfg.validate()
    X = np.random.default_rng(1).random(8)
    B = np.zeros(8)
    sdfg(X=X.copy(), B=B, N=8)
    assert np.allclose(B, 3 * (X + 2.0) + 2.0)


def test_a_third_sibling_merges_past_a_cycle_risk_pair():
    """``first -> tasklet -> second`` refuses the merge (a cycle), but an independent ``third``
    still merges into ``first``: the pass skips the linked pair (``continue``) instead of stopping
    (``break``), and the through-tasklet edges are preserved."""
    n = 8
    sdfg = dace.SDFG("merge_past_cycle_risk")
    for arr in ("X", "B", "C"):
        sdfg.add_array(arr, [n], dace.float64)
    sdfg.add_array("t", [n], dace.float64, transient=True)
    sdfg.add_array("u", [n], dace.float64, transient=True)
    state = sdfg.add_state()
    me, mx = state.add_map("m", {"i": f"0:{n}"})
    first = state.add_nested_sdfg(_sibling_nsdfg("first", False, False), {"x"}, {"o"})
    second = state.add_nested_sdfg(_sibling_nsdfg("second", False, False), {"x"}, {"o"})
    third = state.add_nested_sdfg(_sibling_nsdfg("third", False, False), {"x"}, {"o"})
    triple = state.add_tasklet("triple", {"a"}, {"b"}, "b = 3 * a")
    t, u = state.add_access("t"), state.add_access("u")
    state.add_memlet_path(state.add_read("X"), me, first, dst_conn="x", memlet=dace.Memlet("X[i]"))
    state.add_edge(first, "o", t, None, dace.Memlet("t[i]"))
    state.add_edge(t, None, triple, "a", dace.Memlet("t[i]"))
    state.add_edge(triple, "b", u, None, dace.Memlet("u[i]"))
    state.add_edge(u, None, second, "x", dace.Memlet("u[i]"))
    state.add_memlet_path(second, mx, state.add_write("B"), src_conn="o", memlet=dace.Memlet("B[i]"))
    state.add_memlet_path(state.add_read("X"), me, third, dst_conn="x", memlet=dace.Memlet("X[i]"))
    state.add_memlet_path(third, mx, state.add_write("C"), src_conn="o", memlet=dace.Memlet("C[i]"))
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()

    assert NormalizeMapBody().apply_pass(sdfg, {}) == 1, "the independent third sibling must merge past the pair"
    nested = [nd for nd in state.nodes() if isinstance(nd, nodes.NestedSDFG)]
    assert len(nested) == 2, f"partial merge leaves two nested SDFGs, got {len(nested)}"
    assert triple in state.nodes(), "the tasklet between the refused pair is preserved"
    assert any(e.dst is triple for e in state.edges()) and any(e.src is triple for e in state.edges()), (
        "the through-tasklet edges are preserved"
    )
    sdfg.validate()

    rng = np.random.default_rng(1)
    X = rng.random(n)
    B, C = np.zeros(n), np.zeros(n)
    sdfg(X=X.copy(), B=B, C=C)
    assert np.allclose(B, 3 * (X + 2.0) + 2.0)
    assert np.allclose(C, X + 2.0)


@dace.program
def two_level_siblings(a: dace.float64[N, M], b: dace.float64[N, M], c: dace.float64[N, M]):
    for i in range(N):
        for j in range(M):
            b[i, j] = a[i, j] + 1.0
    for i in range(N):
        for j in range(M):
            c[i, j] = a[i, j] * 2.0


def two_level_sibling_sdfg() -> dace.SDFG:
    """Two independent doubly-nested loops (writing ``b``/``c`` from ``a``), taken through real
    transformations -- NOT hand-built -- to the exact shape ``correlation``'s two-level
    ``LoopToMap`` nesting plus sibling merge hits: ``LoopToMap`` converts each branch's outer AND
    inner loop (2 applications per branch, 4 total), so each branch is its own
    ``Map{NestedSDFG{Map{NestedSDFG}}}`` (3 SDFG levels). ``StateFusionExtended`` then co-locates
    the two branches' states, and ``MapFusionHorizontal`` fuses their outer maps into ONE top-level
    map holding the two branches as SIBLING NestedSDFGs -- each sibling still owning its own
    further-nested Map+NestedSDFG underneath."""
    sdfg = two_level_siblings.to_sdfg(simplify=True)
    sdfg.simplify()
    PatternMatchAndApplyRepeated([LoopToMap()]).apply_pass(sdfg, {})
    PatternMatchAndApplyRepeated([StateFusionExtended()]).apply_pass(sdfg, {})
    PatternMatchAndApplyRepeated([MapFusionHorizontal()]).apply_pass(sdfg, {})
    return sdfg


def sdfg_backpointer_violations(sdfg: dace.SDFG):
    """Every state under ``sdfg`` (through its OWN control-flow regions, never through a
    ``NestedSDFG`` codenode) must have ``state.sdfg is sdfg``; recurse into each NestedSDFG's own
    SDFG separately. Returns the ``(sdfg label, state label)`` pairs that violate this."""
    violations = []
    for state in sdfg.states():
        if state.sdfg is not sdfg:
            violations.append((sdfg.label, state.label))
        for node in state.nodes():
            if isinstance(node, nodes.NestedSDFG):
                violations += sdfg_backpointer_violations(node.sdfg)
    return violations


def test_merge_siblings_preserves_deep_nested_state_backpointers():
    """``_merge_siblings`` must re-point only the blocks ``base`` actually owns.

    Before the fix, its cleanup loop swept ``all_control_flow_blocks(recursive=True)`` -- which
    descends THROUGH NestedSDFG codenodes -- and stamped ``base`` onto states owned by the
    sibling's OWN further-nested SDFG (a third level down), even though that deeper SDFG has its
    own private arrays ``base`` does not. Both the direct backpointer invariant and
    ``sdfg.validate()`` must hold after the merge, and the merged SDFG must still run exact."""
    sdfg = two_level_sibling_sdfg()
    assert NormalizeMapBody().apply_pass(sdfg, {}) == 1, "the two top-level siblings must merge"
    assert sdfg_backpointer_violations(sdfg) == [], "a state's .sdfg must be its immediate owning SDFG"
    sdfg.validate()

    n, m = 6, 5
    rng = np.random.default_rng(0)
    a = rng.random((n, m))
    b, c = np.zeros((n, m)), np.zeros((n, m))
    sdfg(a=a.copy(), b=b, c=c, N=n, M=m)
    assert np.allclose(b, a + 1.0) and np.allclose(c, a * 2.0)


def _scalar_body(name: str, in_conn: str, out_conn: str, code: str) -> dace.SDFG:
    """A one-state nested SDFG computing ``out_conn = f(in_conn)`` on scalars."""
    inner = dace.SDFG(name)
    inner.add_array(in_conn, [1], dace.float64)
    inner.add_array(out_conn, [1], dace.float64)
    st = inner.add_state("body", is_start_block=True)
    # The input connector is not named ``i``: under the nested SDFG contract the body also sees the map parameter.
    t = st.add_tasklet("t", {"v"}, {"o"}, code)
    st.add_edge(st.add_read(in_conn), None, t, "v", dace.Memlet(f"{in_conn}[0]"))
    st.add_edge(t, "o", st.add_write(out_conn), None, dace.Memlet(f"{out_conn}[0]"))
    return inner


def _producer_consumer_siblings() -> dace.SDFG:
    """A map body of two nested SDFGs wired producer -> carrier -> consumer.

    The shape ``MapFusion`` leaves behind when the computations it co-locates are data-dependent.
    Merging them makes the carrier both a predecessor and a successor of the single surviving
    node, which no state can express.
    """
    sdfg = dace.SDFG("sibling_carrier")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("c", [N], dace.float64)
    sdfg.add_scalar("carrier", dace.float64, transient=True)

    state = sdfg.add_state("main", is_start_block=True)
    me, mx = state.add_map("m", dict(i="0:N"))
    producer = state.add_nested_sdfg(_scalar_body("produce", "x", "y", "o = v + 1.0"), {"x"}, {"y"})
    consumer = state.add_nested_sdfg(_scalar_body("consume", "y", "z", "o = v * 2.0"), {"y"}, {"z"})
    carrier = state.add_access("carrier")

    state.add_memlet_path(state.add_read("a"), me, producer, dst_conn="x", memlet=dace.Memlet("a[i]"))
    state.add_edge(producer, "y", carrier, None, dace.Memlet("carrier[0]"))
    state.add_edge(carrier, None, consumer, "y", dace.Memlet("carrier[0]"))
    state.add_memlet_path(consumer, mx, state.add_write("c"), src_conn="z", memlet=dace.Memlet("c[i]"))
    return sdfg


# Reproducer: Fix ordering-edge, WCR and View handling across the simplify and canonicalize passes (4d46aa8edf)
def test_data_dependent_siblings_merge_without_a_cycle():
    """The carrier's dependence must move INSIDE the merged nested SDFG.

    Re-adding the consumer's boundary edge after the merge points the carrier node at the very
    node that produces it -- ``State should be acyclic but contains cycles``. ``_append_cfg``
    already sequences the two bodies, so binding them to one inner array carries the value across
    that ordering edge instead.
    """
    sdfg = _producer_consumer_siblings()
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()

    assert NormalizeMapBody().apply_pass(sdfg, {}) == 1, "the two siblings must merge"
    sdfg.validate()
    state = next(iter(sdfg.states()))
    nested = [n for n in state.nodes() if isinstance(n, nodes.NestedSDFG)]
    assert len(nested) == 1, f"the map body must be a single nested SDFG, got {len(nested)}"
    merged = nested[0]
    assert not (set(state.predecessors(merged)) & set(state.successors(merged))), (
        "a node may not both produce and consume the same access node"
    )
    assert not [n for n in state.data_nodes() if n.data == "carrier"], (
        "the carrier is produced and consumed inside the merged nested SDFG: its outer node is dead"
    )
    me = [n for n in state.nodes() if isinstance(n, nodes.MapEntry)][0]
    assert merged in state.all_nodes_between(me, state.exit_node(me)), (
        "a sink the map exit cannot reach makes the whole body invisible to all_nodes_between"
    )

    n = 16
    rng = np.random.default_rng(0)
    a = rng.random(n)
    c = np.zeros(n)
    sdfg(a=a, c=c, N=n)
    assert np.allclose(c, (a + 1.0) * 2.0), f"got {c[:3]}"


def _inner_read_write() -> dace.SDFG:
    """Sibling body ``b = a + 1``."""
    inner = dace.SDFG("inner_rw_inner_read_write")
    inner.add_array("a", [1], dace.float64)
    inner.add_array("b", [1], dace.float64)
    st = inner.add_state()
    tasklet = st.add_tasklet("add", {"__i"}, {"__o"}, "__o = __i + 1.0")
    st.add_edge(st.add_read("a"), None, tasklet, "__i", dace.Memlet("a[0]"))
    st.add_edge(tasklet, "__o", st.add_write("b"), None, dace.Memlet("b[0]"))
    return inner


def _inner_const_write() -> dace.SDFG:
    """Sibling body ``c = 7``, no in-connectors."""
    inner = dace.SDFG("inner_const")
    inner.add_array("c", [1], dace.float64)
    st = inner.add_state()
    tasklet = st.add_tasklet("const", {}, {"__o"}, "__o = 7.0")
    st.add_edge(tasklet, "__o", st.add_write("c"), None, dace.Memlet("c[0]"))
    return inner


def _sibling_nsdfgs_with_ordering_edge(n: int) -> dace.SDFG:
    """``map i: { nsdfg(b=a+1) ; nsdfg(c=7) }``; the reader-less sibling is held by an empty memlet."""
    sdfg = dace.SDFG("ordering_edge_siblings")
    for name in ("A", "B", "C"):
        sdfg.add_array(name, [n], dace.float64)
    state = sdfg.add_state()
    me, mx = state.add_map("m", dict(i=f"0:{n}"))
    me.add_in_connector("IN_A")
    me.add_out_connector("OUT_A")
    for conn in ("B", "C"):
        mx.add_in_connector(f"IN_{conn}")
        mx.add_out_connector(f"OUT_{conn}")

    first = state.add_nested_sdfg(_inner_read_write(), {"a"}, {"b"})
    second = state.add_nested_sdfg(_inner_const_write(), {}, {"c"})

    state.add_edge(state.add_read("A"), None, me, "IN_A", dace.Memlet(f"A[0:{n}]"))
    state.add_edge(me, "OUT_A", first, "a", dace.Memlet("A[i]"))
    state.add_edge(first, "b", mx, "IN_B", dace.Memlet("B[i]"))
    state.add_edge(mx, "OUT_B", state.add_write("B"), None, dace.Memlet(f"B[0:{n}]"))
    state.add_edge(me, None, second, None, dace.Memlet())
    state.add_edge(second, "c", mx, "IN_C", dace.Memlet("C[i]"))
    state.add_edge(mx, "OUT_C", state.add_write("C"), None, dace.Memlet(f"C[0:{n}]"))
    return sdfg


# Reproducer: Fix ordering-edge, WCR and View handling across the simplify and canonicalize passes (4d46aa8edf)
def test_ordering_memlet_into_sibling_keeps_no_connector():
    """An ordering (empty) memlet into the dropped sibling must move over WITHOUT a connector."""
    n = 8
    sdfg = _sibling_nsdfgs_with_ordering_edge(n)
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()

    assert NormalizeMapBody().apply_pass(sdfg, {}) == 1, "the two siblings must merge"

    state = next(iter(sdfg.states()))
    nested = [nd for nd in state.nodes() if isinstance(nd, nodes.NestedSDFG)]
    assert len(nested) == 1, f"the map body must be a single nested SDFG, got {len(nested)}"
    merged = nested[0]
    assert None not in merged.in_connectors, f"ordering memlet became a connector: {merged.in_connectors}"
    assert None not in merged.out_connectors, f"ordering memlet became a connector: {merged.out_connectors}"
    me = [nd for nd in state.nodes() if isinstance(nd, nodes.MapEntry)][0]
    assert any(e.data.is_empty() for e in state.edges_between(me, merged)), (
        "the happens-before edge that held the reader-less sibling in the scope was dropped"
    )
    sdfg.validate()

    a = np.arange(n, dtype=np.float64)
    b = np.zeros(n)
    c = np.zeros(n)
    sdfg(A=a, B=b, C=c)
    assert np.allclose(b, a + 1.0), f"got {b}"
    assert np.allclose(c, 7.0), f"got {c}"


def single_tasklet_body(name: str) -> dace.SDFG:
    """A trivial map body: ``o[0] = a[0] + 1``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("a", [1], dace.float64)
    sdfg.add_array("o", [1], dace.float64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("t", {"__in"}, {"__out"}, "__out = __in + 1.0")
    state.add_edge(state.add_read("a"), None, tasklet, "__in", dace.Memlet("a[0]"))
    state.add_edge(tasklet, "__out", state.add_write("o"), None, dace.Memlet("o[0]"))
    return sdfg


def outer_map_over_two_inner_maps() -> tuple:
    """One outer map holding two sibling inner maps, each with its own single-NestedSDFG body.

    The nested SDFGs are two scopes down from the outer entry, so they are reachable between it and
    its exit while belonging to neither its body nor each other's.
    """
    sdfg = dace.SDFG("outer_map_over_two_inner_maps")
    for name in ("A", "B", "C"):
        sdfg.add_array(name, [N], dace.float64)
    state = sdfg.add_state()
    read = state.add_read("A")
    outer_entry, outer_exit = state.add_map("outer", {"i": "0:N"})
    for name in ("B", "C"):
        inner_entry, inner_exit = state.add_map("inner_" + name, {"j": "0:N"})
        nested = state.add_nested_sdfg(single_tasklet_body("leaf_" + name), {"a"}, {"o"})
        state.add_memlet_path(read, outer_entry, inner_entry, nested, dst_conn="a", memlet=dace.Memlet("A[j]"))
        state.add_memlet_path(
            nested, inner_exit, outer_exit, state.add_write(name), src_conn="o", memlet=dace.Memlet(name + "[j]")
        )
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()
    return sdfg, state


def test_a_map_body_collects_only_its_own_scopes_nested_sdfgs():
    """Only the outer map's OWN body may be consolidated.

    Collecting the body by reachability instead of by scope reaches through a nested map entry, and
    merging what it finds moves a node out of the scope its own MapEntry opened. The graph stays
    valid to the eye -- the damage is a MapExit whose scope parent is a foreign MapEntry, which
    every later ``scope_dict`` refuses with "Leftover nodes in queue".
    """
    sdfg, state = outer_map_over_two_inner_maps()
    NormalizeMapBody().apply_pass(sdfg, {})

    state._clear_scopedict_cache()
    scope = state.scope_dict()
    unpaired = [(n, scope[n]) for n in state.nodes() if isinstance(n, nodes.MapExit) and scope[n].map is not n.map]
    assert not unpaired, "a map exit was left inside a foreign map scope: " + ", ".join(
        f"{exit_node} in scope {parent}" for exit_node, parent in unpaired
    )
    sdfg.validate()


def test_a_sibling_inner_map_keeps_the_nested_sdfg_that_forms_its_body():
    """Each inner map still owns exactly one nested SDFG, so nothing was merged across the boundary."""
    sdfg, state = outer_map_over_two_inner_maps()
    NormalizeMapBody().apply_pass(sdfg, {})

    state._clear_scopedict_cache()
    scope = state.scope_dict()
    for entry in [n for n in state.nodes() if isinstance(n, nodes.MapEntry) and n.map.label.startswith("inner_")]:
        owned = [n for n in state.nodes() if isinstance(n, nodes.NestedSDFG) and scope[n] is entry]
        assert len(owned) == 1, f"{entry.map.label} owns {len(owned)} nested SDFGs, expected 1"


def guarded_scalar_body(name: str, taken_condition: str) -> dace.SDFG:
    """A nested SDFG whose whole control-flow graph is one ``ConditionalBlock``:
    ``if <taken_condition>: o = x + 1 else: o = x - 1``, the shape a guarded map body reaches the pass in."""
    inner = dace.SDFG(name)
    inner.add_array("x", [1], dace.float64)
    inner.add_array("o", [1], dace.float64)
    cond = ConditionalBlock("cond", inner)
    inner.add_node(cond, is_start_block=True)
    for label, condition, code in (
        ("taken", CodeBlock(taken_condition), "r = v + 1.0"),
        ("otherwise", None, "r = v - 1.0"),
    ):
        branch = ControlFlowRegion(label, inner)
        st = branch.add_state(f"{label}_body", is_start_block=True)
        t = st.add_tasklet(label, {"v"}, {"r"}, code)
        st.add_edge(st.add_read("x"), None, t, "v", dace.Memlet("x[0]"))
        st.add_edge(t, "r", st.add_write("o"), None, dace.Memlet("o[0]"))
        cond.add_branch(condition, branch)
    return inner


def guarded_siblings_sdfg(maps: int, siblings: int) -> dace.SDFG:
    """``maps`` maps in one state; each body holds ``siblings`` guarded nested SDFGs writing A<k>/B<k>."""
    sdfg = dace.SDFG(f"guarded_siblings_{maps}_{siblings}")
    sdfg.add_array("X", [N], dace.float64)
    state = sdfg.add_state()
    rd = state.add_read("X")
    for k in range(maps):
        me, mx = state.add_map(f"m{k}", {"i": "0:N"})
        for s in range(siblings):
            out = f"O{k}_{s}"
            sdfg.add_array(out, [N], dace.float64)
            body = state.add_nested_sdfg(
                guarded_scalar_body(f"body{k}_{s}", "1 > 0" if s == 0 else "0 > 0"), {"x"}, {"o"}
            )
            state.add_memlet_path(rd, me, body, dst_conn="x", memlet=dace.Memlet("X[i]"))
            state.add_memlet_path(body, mx, state.add_write(out), src_conn="o", memlet=dace.Memlet(f"{out}[i]"))
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()
    return sdfg


def test_a_map_with_one_nested_body_never_sorts_its_state(monkeypatch):
    """Each map entry used to sort its whole state, even with nothing to merge: once per map, over
    every node of the state, the common case of a canonicalize run."""
    calls = []
    sort = sdutil.dfs_topological_sort
    monkeypatch.setattr(sdutil, "dfs_topological_sort", lambda *a, **k: calls.append(1) or sort(*a, **k))
    assert NormalizeMapBody().apply_pass(guarded_siblings_sdfg(maps=4, siblings=1), {}) is None
    assert calls == [], f"the state was sorted {len(calls)} times for maps with nothing to merge"


def test_merging_conditional_block_siblings_keeps_the_cfg_list_of_a_fresh_reset(monkeypatch):
    """A sibling whose body IS a ``ConditionalBlock`` moves region blocks into the merge base; the
    CFG list the moves leave must equal what a fresh ``reset_cfg_list`` builds, or ``cfg_id`` disagrees
    with the tree the next time anything resets it. The moves keep it so without a reset of their own."""
    sdfg = guarded_siblings_sdfg(maps=1, siblings=2)
    resets = spy_on_resets(monkeypatch)
    assert NormalizeMapBody().apply_pass(sdfg, {}) == 1, "the two siblings should merge"
    monkeypatch.undo()
    assert resets == []
    assert_tree_matches_a_reset(sdfg)
    merged = [n for st in sdfg.states() for n in st.nodes() if isinstance(n, nodes.NestedSDFG)]
    assert len(merged) == 1
    assert len([b for b in merged[0].sdfg.nodes() if isinstance(b, ConditionalBlock)]) == 2
    before = list(sdfg.cfg_list)
    sdfg.reset_cfg_list()
    assert before == sdfg.cfg_list, "the CFG list differs from a fresh reset"
    sdfg.validate()

    x = np.random.default_rng(0).random(8)
    a, b = np.zeros(8), np.zeros(8)
    sdfg(X=x, O0_0=a, O0_1=b, N=8)
    assert np.allclose(a, x + 1.0) and np.allclose(b, x - 1.0)


@dace.program
def scale_then_neighbors(A: dace.float64[N], B: dace.float64[N]):
    t = np.empty(N, dace.float64)
    for i in dace.map[0:N]:
        t[i] = A[i] * 2
    for i in dace.map[1 : N - 1]:
        B[i] = t[i - 1] + t[i + 1]


def test_producers_of_one_window_merge_with_their_own_element_and_index():
    """``OTFMapFusion`` leaves one producer per window element, each writing its element of one buffer and binding
    its own ``_i0``: merged, all three write the one buffer, and each keeps its index."""
    sdfg = scale_then_neighbors.to_sdfg(simplify=True)
    state = sdfg.start_block
    for entry in [n for n in state.nodes() if isinstance(n, nodes.MapEntry)]:
        body = [n for n in state.scope_children()[entry] if n is not state.exit_node(entry)]
        nest_state_subgraph(sdfg, state, SubgraphView(state, body))
    propagate_memlets_sdfg(sdfg)
    assert sdfg.apply_transformations(OTFMapFusion, options={"recompute_windows": True}) == 1
    A, B = np.random.rand(12), np.zeros(12)
    expected = np.zeros(12)
    expected[1:-1] = 2 * A[:-2] + 2 * A[2:]

    assert NormalizeMapBody().apply_pass(sdfg, {}) == 1

    sdfg.validate()
    assert len([n for n in state.nodes() if isinstance(n, nodes.NestedSDFG)]) == 1
    sdfg(A=A, B=B, N=12)
    assert np.allclose(B, expected)


def symbol_writer(name: str, symbol: str, out: str, bump: bool) -> dace.SDFG:
    inner = dace.SDFG(name)
    inner.add_array(out, [8], dace.int64)
    inner.add_symbol(symbol, dace.int64)
    inner.add_symbol("i", dace.int64)
    first = inner.add_state("first", is_start_block=True)
    second = inner.add_state("second")
    inner.add_edge(first, second, dace.InterstateEdge(assignments={symbol: f"{symbol} + 1"} if bump else {}))
    tasklet = second.add_tasklet("write", {}, {"o"}, f"o = {symbol}")
    second.add_edge(tasklet, "o", second.add_write(out), None, dace.Memlet(f"{out}[i]"))
    return inner


def test_a_symbol_the_nest_reassigns_is_no_alias_of_its_bound_value():
    """Both siblings bind a symbol to ``i``; the first advances its own before writing it."""
    sdfg = dace.SDFG("alias_reassigned_in_the_nest")
    sdfg.add_array("B", [8], dace.int64)
    sdfg.add_array("C", [8], dace.int64)
    state = sdfg.add_state("main", is_start_block=True)
    entry, exit_node = state.add_map("m", dict(i="0:8"))
    first = state.add_nested_sdfg(
        symbol_writer("advance", "p", "B", True), {}, {"B": None}, symbol_mapping={"p": "i", "i": "i"}
    )
    second = state.add_nested_sdfg(
        symbol_writer("keep", "q", "C", False), {}, {"C": None}, symbol_mapping={"q": "i", "i": "i"}
    )
    for nest, name in ((first, "B"), (second, "C")):
        state.add_nedge(entry, nest, dace.Memlet())
        state.add_memlet_path(nest, exit_node, state.add_write(name), src_conn=name, memlet=dace.Memlet(f"{name}[0:8]"))

    assert NormalizeMapBody().apply_pass(sdfg, {}) == 1

    sdfg.validate()
    B, C = np.zeros(8, np.int64), np.zeros(8, np.int64)
    sdfg(B=B, C=C)
    assert np.array_equal(B, np.arange(1, 9))
    assert np.array_equal(C, np.arange(8))


def lane_binder_sibling() -> dace.SDFG:
    """Receives the outer value as ``i_lane`` (the lane hoist's name for it) and binds ``i`` itself with a one-trip map."""
    sd = dace.SDFG("lane_binder")
    sd.add_array("x", [N], dace.float64)
    sd.add_array("o", [N], dace.float64)
    sd.add_symbol("i_lane", dace.int64)
    st = sd.add_state("st")
    me, mx = st.add_map("inner", {"i": "0:1"})
    t = st.add_tasklet("t", {"a"}, {"r"}, "r = a + i")
    st.add_memlet_path(st.add_access("x"), me, t, dst_conn="a", memlet=dace.Memlet("x[i_lane]"))
    st.add_memlet_path(t, mx, st.add_access("o"), src_conn="r", memlet=dace.Memlet("o[i_lane]"))
    return sd


def outer_symbol_sibling() -> dace.SDFG:
    """Takes the outer map parameter as an SDFG symbol of the same name, ``i``."""
    sd = dace.SDFG("outer_symbol")
    sd.add_array("x", [N], dace.float64)
    sd.add_array("o", [N], dace.float64)
    sd.add_symbol("i", dace.int64)
    st = sd.add_state("st")
    t = st.add_tasklet("t", {"a"}, {"r"}, "r = a + i")
    st.add_edge(st.add_access("x"), None, t, "a", dace.Memlet("x[i]"))
    st.add_edge(t, "r", st.add_access("o"), None, dace.Memlet("o[i]"))
    return sd


def symbol_vs_scope_siblings(binder_first: bool) -> dace.SDFG:
    """``map i: { binder(A = X + 0) ; symbol(B = X + i) }``. The pipeline keeps the lane symbol aliased (``i_lane`` is
    ``i``), so no ``convert_legacy_nested_sdfgs`` here: it would dealias ``i_lane`` and rename the inner ``i``."""
    sdfg = dace.SDFG("symbol_vs_scope_siblings")
    for arr in ("X", "A", "B"):
        sdfg.add_array(arr, [N], dace.float64)
    state = sdfg.add_state()
    me, mx = state.add_map("m", {"i": "0:N"})
    binder = (lane_binder_sibling(), "A", {"i_lane": "i", "N": "N"})
    symbol = (outer_symbol_sibling(), "B", {"i": "i", "N": "N"})
    read = state.add_read("X")
    for inner, out, mapping in (binder, symbol) if binder_first else (symbol, binder):
        node = state.add_nested_sdfg(inner, {"x"}, {"o"}, symbol_mapping=mapping)
        state.add_memlet_path(read, me, node, dst_conn="x", memlet=dace.Memlet("X[0:N]"))
        state.add_memlet_path(node, mx, state.add_write(out), src_conn="o", memlet=dace.Memlet(f"{out}[0:N]"))
    return sdfg


@pytest.mark.parametrize("binder_first", [True, False])
def test_merge_siblings_renames_a_symbol_the_other_sibling_binds(binder_first):
    """One sibling opens a scope on ``i`` and takes the outer value as ``i_lane``; the other takes it as the symbol
    ``i``. Copying that symbol into the first, which binds ``i`` with a map, raised ``FileExistsError`` (and a merged
    body that both declares and binds ``i`` is invalid). The symbol must move onto a fresh name or onto ``i_lane``."""
    sdfg = symbol_vs_scope_siblings(binder_first)
    sdfg.validate()

    assert NormalizeMapBody().apply_pass(sdfg, {}) is not None, "the two siblings should merge"
    sdfg.validate()
    merged = [n for st in sdfg.states() for n in st.nodes() if isinstance(n, nodes.NestedSDFG)]
    assert len(merged) == 1, "siblings merged into one nested SDFG"
    assert not set(merged[0].sdfg.symbols) & scope_bound_names(merged[0].sdfg), (
        "a name is a symbol or scope-bound, not both"
    )

    n = 8
    X = np.random.default_rng(0).random(n)
    A, B = np.zeros(n), np.zeros(n)
    sdfg(X=X.copy(), A=A, B=B, N=n)
    assert np.allclose(A, X) and np.allclose(B, X + np.arange(n))


# Reproducer: gather_twice (tests/codegen/cpf/test_aliased_connectors.py) bound ``nbr_idx[n, b, p]`` to its loop body
# twice once CPU nests stopped collapsing (21aa5aa378): each sibling's read kept a map-entry connector pair of its own
def test_siblings_reading_one_element_through_connectors_of_their_own_take_it_once():
    """Two siblings read ``X[i]`` from one access node, each through its own map-entry connectors: the merged body
    binds ``X`` once, and the map entry keeps the one connector pair left in use."""
    sdfg = dace.SDFG("siblings_own_connectors")
    for name in ("X", "B", "C"):
        sdfg.add_array(name, [N], dace.float64)
    state = sdfg.add_state()
    read = state.add_read("X")
    entry, exit_node = state.add_map("m", {"i": "0:N"})
    for k, (out, code) in enumerate((("B", "o = v + 1.0"), ("C", "o = v * 2.0"))):
        body = state.add_nested_sdfg(_scalar_body(f"body_{out}", "x", "y", code), {"x"}, {"y"})
        entry.add_in_connector(f"IN_{k}")
        entry.add_out_connector(f"OUT_{k}")
        state.add_edge(read, None, entry, f"IN_{k}", dace.Memlet("X[0:N]"))
        state.add_edge(entry, f"OUT_{k}", body, "x", dace.Memlet("X[i]"))
        state.add_memlet_path(body, exit_node, state.add_write(out), src_conn="y", memlet=dace.Memlet(f"{out}[i]"))
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()

    assert NormalizeMapBody().apply_pass(sdfg, {}) == 1, "the two siblings must merge"
    sdfg.validate()
    (merged,) = [n for n in state.nodes() if isinstance(n, nodes.NestedSDFG)]
    assert [e.data.data for e in state.in_edges(merged)] == ["X"]
    assert len(entry.in_connectors) == len(entry.out_connectors) == 1

    x = np.random.default_rng(0).random(8)
    b, c = np.zeros(8), np.zeros(8)
    sdfg(X=x, B=b, C=c, N=8)
    assert np.allclose(b, x + 1.0) and np.allclose(c, x * 2.0)


# Reproducer: the consumer read the producer's published array and wrote its update back to it; merged, the one
# connector both published and updated (cloudsc_monolith's zqxn, "cannot have more than one outgoing edge")
def test_a_consumer_updating_the_array_the_producer_publishes_stays_apart():
    sdfg = dace.SDFG("sibling_published_update")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("q", [N], dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    me, mx = state.add_map("m", dict(i="0:N"))
    producer = state.add_nested_sdfg(_scalar_body("produce", "x", "y", "o = v + 1.0"), {"x"}, {"y"})
    # The consumer updates its input in place: one connector name for the read and the write
    update = dace.SDFG("update")
    update.add_array("y", [1], dace.float64)
    body = update.add_state("body", is_start_block=True)
    twice = body.add_tasklet("t", {"v"}, {"o"}, "o = v * 2.0")
    body.add_edge(body.add_read("y"), None, twice, "v", dace.Memlet("y[0]"))
    body.add_edge(twice, "o", body.add_write("y"), None, dace.Memlet("y[0]"))
    consumer = state.add_nested_sdfg(update, {"y"}, {"y"})
    carrier, q = state.add_access("q"), state.add_write("q")
    state.add_memlet_path(state.add_read("a"), me, producer, dst_conn="x", memlet=dace.Memlet("a[i]"))
    state.add_edge(producer, "y", carrier, None, dace.Memlet("q[i]"))
    state.add_edge(carrier, None, consumer, "y", dace.Memlet("q[i]"))
    state.add_memlet_path(carrier, mx, q, memlet=dace.Memlet("q[i]"))
    state.add_memlet_path(consumer, mx, q, src_conn="y", memlet=dace.Memlet("q[i]"))
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()

    merged = NormalizeMapBody().apply_pass(sdfg, {})
    sdfg.validate()
    assert merged is None
    a, out = np.arange(4.0), np.zeros(4)
    sdfg(a=a, q=out, N=4)
    assert np.allclose(out, (a + 1.0) * 2.0)


if __name__ == "__main__":
    test_merges_two_sibling_nsdfgs_into_one()
    test_all_tasklet_body_untouched()
    test_merge_siblings_data_vs_connector_name_collision()
    test_merge_siblings_carries_a_constant_of_the_tail()
    test_the_merged_node_declares_an_extent_with_the_type_of_the_sibling()
    test_siblings_joined_through_a_tasklet_stay_apart()
    test_a_third_sibling_merges_past_a_cycle_risk_pair()
    test_merge_siblings_preserves_deep_nested_state_backpointers()
    test_data_dependent_siblings_merge_without_a_cycle()
    test_ordering_memlet_into_sibling_keeps_no_connector()
    test_a_map_body_collects_only_its_own_scopes_nested_sdfgs()
    test_a_sibling_inner_map_keeps_the_nested_sdfg_that_forms_its_body()
    with pytest.MonkeyPatch.context() as patch:
        test_a_map_with_one_nested_body_never_sorts_its_state(patch)
    with pytest.MonkeyPatch.context() as patch:
        test_merging_conditional_block_siblings_keeps_the_cfg_list_of_a_fresh_reset(patch)
    test_producers_of_one_window_merge_with_their_own_element_and_index()
    test_a_symbol_the_nest_reassigns_is_no_alias_of_its_bound_value()
    test_merge_siblings_renames_a_symbol_the_other_sibling_binds(True)
    test_merge_siblings_renames_a_symbol_the_other_sibling_binds(False)
    test_siblings_reading_one_element_through_connectors_of_their_own_take_it_once()
    test_a_consumer_updating_the_array_the_producer_publishes_stays_apart()
