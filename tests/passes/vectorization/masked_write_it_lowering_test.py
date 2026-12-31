# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Masked-write lowering: a frontend boolean-masked assignment ``A[mask] = value``
lowers (``newast.py``) to a bare-if tasklet ``if __in_cond: __out = value``.

``NormalizeMaskedWriteTasklets`` rewrites that (in the tiled bodies only) to the
first-class write-only conditional-write function ``__out = IT(__in_cond, value)``
-- write ``value`` where the condition holds, else leave the destination unchanged,
with NO old-value read (unlike ``ITE(c, t, e)``). ``ConvertTaskletsToTileOps`` then
lowers ``IT`` to a masked ``TileScatter`` (the ``cond`` gates the store; inactive lanes
are left untouched). This test pins both the structural rewrite and the end-to-end
numerics against NumPy.
"""

import os

os.environ.setdefault("MPI4PY_RC_INITIALIZE", "0")
os.environ.setdefault("OMPI_MCA_pml", "ob1")
os.environ.setdefault("OMPI_MCA_btl", "self,vader")
os.environ.setdefault("UCX_VFS_ENABLE", "n")

import ast
import copy

import numpy as np
import pytest

import dace
from dace.libraries.tileops.dispatch import detect_host_isa
from dace.sdfg import nodes as nd
from dace.transformation.dataflow import MapFusionVertical
from dace.transformation.interstate import LoopToMap
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.convert_tasklets_to_tile_ops import unlowerable_tasklet_violations
from dace.transformation.passes.vectorization.enums import ISA, BranchMode, RemainderStrategy
from dace.transformation.passes.vectorization.normalize_masked_write_tasklets import NormalizeMaskedWriteTasklets
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim
from tests.passes.vectorization.tile_assertions import assert_tiled

N = dace.symbol("N")
#: The host's best runnable SIMD ISA; vectorization enforces arch-native, so a hardcoded AVX-512
#: would SIGILL-refuse on an AVX2-only or ARM host.
HOST_ISA = detect_host_isa()


def _bare_if_tasklets(sdfg):
    hits = []
    for n, _ in sdfg.all_nodes_recursive():
        if isinstance(n, nd.Tasklet) and n.code.language == dace.dtypes.Language.Python:
            try:
                body = ast.parse(n.code.as_string).body
            except (SyntaxError, ValueError):
                continue
            if any(isinstance(s, ast.If) for s in body):
                hits.append(n)
    return hits


@dace.program
def masked_zero(A: dace.float64[N], thresh: dace.float64):
    A[A > thresh] = 0.0


@dace.program
def masked_val(A: dace.float64[N], x: dace.float64[N], m: dace.bool[N]):
    A[m] = x


def _base(prog):
    sdfg = prog.to_sdfg(simplify=False)
    sdfg.simplify(validate=True)
    sdfg.apply_transformations_repeated(LoopToMap)
    sdfg.apply_transformations_repeated(MapFusionVertical)
    sdfg.simplify(validate=True)
    return sdfg


def test_masked_write_bare_if_becomes_it():
    """The frontend bare-if masked-write tasklet is rewritten to the write-only
    ``IT(cond, value)`` form -- no bare-if survives and NO ``*_old`` self-read
    connector is added (``IT`` never reads the destination's prior value)."""
    sdfg = masked_zero.to_sdfg(simplify=True)
    assert len(_bare_if_tasklets(sdfg)) >= 1, "test setup: expected a frontend bare-if tasklet"
    n = NormalizeMaskedWriteTasklets().apply_pass(sdfg, {})
    assert n and n >= 1
    survivors = _bare_if_tasklets(sdfg)
    assert not survivors, f"bare-if tasklets survived: {[t.code.as_string for t in survivors]}"
    it_tasklets = [
        t
        for t, _ in sdfg.all_nodes_recursive()
        if isinstance(t, nd.Tasklet) and t.code.language == dace.dtypes.Language.Python and "IT(" in t.code.as_string
    ]
    assert it_tasklets, "expected an ``IT(...)`` conditional-write tasklet"
    for t in it_tasklets:
        # Write-only: the IT rewrite must NOT introduce an old-value self-read connector.
        assert not any(c.endswith("_old") for c in t.in_connectors), (
            f"IT tasklet must not read the destination's old value: {sorted(t.in_connectors)}"
        )
        assert t.code.as_string.strip().startswith(next(iter(t.out_connectors)) + " = IT(")
    sdfg.validate()


def test_normalize_skips_scalar_tail():
    """Normalize (run standalone) rewrites every masked write to ``IT`` -- but inside
    the full pipeline it skips scalar-tail scopes, which keep the bare-if. Here, with no
    tail markers present, all masked writes are rewritten (structural precondition)."""
    sdfg = masked_zero.to_sdfg(simplify=True)
    NormalizeMaskedWriteTasklets().apply_pass(sdfg, {})
    assert not _bare_if_tasklets(sdfg)


@pytest.mark.parametrize("isa", [ISA.SCALAR, HOST_ISA])
@pytest.mark.parametrize("remainder", [RemainderStrategy.SCALAR_POSTAMBLE, RemainderStrategy.MASKED_TAIL])
def test_masked_const_write_matches_numpy(isa, remainder):
    """``A[A > thresh] = 0`` lowers through the tile pipeline (interior masked store +
    scalar/masked tail) bit-exact vs NumPy, at a non-tile-divisible size."""
    sdfg = _base(masked_zero)
    VectorizeCPUMultiDim(
        VectorizeConfig(
            widths=(8,), target_isa=isa, remainder_strategy=remainder, branch_mode=BranchMode.MERGE, validate_all=True
        )
    ).apply_pass(sdfg, {})
    assert_tiled(sdfg, _base(masked_zero))
    rng = np.random.default_rng(0)
    Nval = 37
    A = rng.random(Nval)
    thresh = 0.5
    ref = A.copy()
    ref[ref > thresh] = 0.0
    work = A.copy()
    sdfg(A=work, thresh=thresh, N=Nval)
    assert np.array_equal(work, ref), f"{work[:6]} != {ref[:6]}"


@pytest.mark.parametrize("isa", [ISA.SCALAR, HOST_ISA])
@pytest.mark.parametrize("remainder", [RemainderStrategy.SCALAR_POSTAMBLE, RemainderStrategy.MASKED_TAIL])
def test_masked_value_write_matches_numpy(isa, remainder):
    """``A[m] = x`` (value tile, not a constant) lowers bit-exact vs NumPy. The
    ``masked_tail`` config exercises the AND-combine of ``cond`` with the tile
    iteration mask on the remainder store."""
    sdfg = _base(masked_val)
    VectorizeCPUMultiDim(
        VectorizeConfig(
            widths=(8,), target_isa=isa, remainder_strategy=remainder, branch_mode=BranchMode.MERGE, validate_all=True
        )
    ).apply_pass(sdfg, {})
    assert_tiled(sdfg, _base(masked_val))
    rng = np.random.default_rng(1)
    Nval = 37
    A = rng.random(Nval)
    x = rng.random(Nval)
    m = rng.random(Nval) > 0.5
    ref = A.copy()
    ref[m] = x[m]
    work = A.copy()
    sdfg(A=work, x=x.copy(), m=m.copy(), N=Nval)
    assert np.array_equal(work, ref), f"{work[:6]} != {ref[:6]}"


@dace.program
def overwrite_then_accumulate(total: dace.float64[N], cust: dace.float64[N], acc: dace.float64[N], eps: dace.float64):
    for jl in range(N):
        if total[jl] < eps:
            cust[jl] = 0.0
        acc[jl] = acc[jl] + cust[jl]


def canonical_overwrite_then_accumulate() -> dace.SDFG:
    sdfg = overwrite_then_accumulate.to_sdfg(simplify=False)
    canonicalize(sdfg, validate=True)
    return sdfg


def test_a_masked_overwrite_read_again_keeps_the_old_value_on_unwritten_lanes():
    """CloudSC's ``if zlfinalsum < zepsec: zacust = 0; zsolac = zsolac + zacust``: the accumulate reads the
    overwritten element, so the lanes the condition leaves unwritten must still see the old value."""
    sdfg = canonical_overwrite_then_accumulate()
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=HOST_ISA, validate=True)).apply_pass(sdfg, {})
    assert_tiled(sdfg, canonical_overwrite_then_accumulate())
    rng = np.random.default_rng(4)
    Nval = 37
    total, cust, acc = rng.random(Nval), rng.random(Nval), rng.random(Nval)
    expected_cust = np.where(total < 0.5, 0.0, cust)
    expected_acc = acc + expected_cust
    sdfg(total=total, cust=cust, acc=acc, eps=0.5, N=Nval)
    assert np.array_equal(cust, expected_cust), f"{cust[:6]} != {expected_cust[:6]}"
    assert np.array_equal(acc, expected_acc), f"{acc[:6]} != {expected_acc[:6]}"


def blend_over_an_element_the_body_already_updated() -> dace.SDFG:
    """``out[i] = out[i] + 2 x[i]`` into an access node, then ``out[i] = ITE(c[i] < -0.5, 3 x[i], <that node>)``."""
    sdfg = dace.SDFG("blend_over_an_updated_element")
    for name in ("c", "x", "out"):
        sdfg.add_array(name, [N], dace.float64)
    state = sdfg.add_state()
    me, mx = state.add_map("m", dict(i="0:N"))
    x = state.add_read("x")
    first = state.add_tasklet("first", {"a", "o"}, {"r"}, "r = o + a * 2.0")
    state.add_memlet_path(x, me, first, dst_conn="a", memlet=dace.Memlet("x[i]"))
    state.add_memlet_path(state.add_read("out"), me, first, dst_conn="o", memlet=dace.Memlet("out[i]"))
    updated = state.add_access("out")
    state.add_edge(first, "r", updated, None, dace.Memlet("out[i]"))
    blend = state.add_tasklet("blend", {"_c", "_t", "_e"}, {"_o"}, "_o = ITE(_c, _t, _e)")
    state.add_memlet_path(state.add_read("c"), me, blend, dst_conn="_c", memlet=dace.Memlet("c[i]"))
    state.add_memlet_path(x, me, blend, dst_conn="_t", memlet=dace.Memlet("x[i]"))
    state.add_edge(updated, None, blend, "_e", dace.Memlet("out[i]"))
    state.add_memlet_path(blend, mx, state.add_write("out"), src_conn="_o", memlet=dace.Memlet("out[i]"))
    sdfg.validate()
    return sdfg


def test_a_blend_over_an_element_the_body_already_updated_stays_a_blend():
    """Two guarded updates of ``out[i]`` in one map body: demoting the second to ``IT(cond, value)`` leaves the
    unwritten lanes at the value in memory, which a tiled body has not stored the first update into, so the
    first update vanished on every lane the second condition left unwritten."""
    sdfg = blend_over_an_element_the_body_already_updated()
    NormalizeMaskedWriteTasklets().apply_pass(sdfg, {})
    sdfg.validate()

    blend = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nd.Tasklet) and n.label == "blend")
    assert "ITE(" in blend.code.as_string, blend.code.as_string
    state = next(s for s in sdfg.states() if blend in s.nodes())
    assert [e.dst_conn for e in state.in_edges(blend) if e.dst_conn == "_e"] == ["_e"]


def blend_on_a_symbol_condition() -> dace.SDFG:
    """``out[i] = ITE(flag, x[i], out[i])`` with ``flag`` a bool symbol, CloudSC's ``llfall_index_2_0`` select."""
    sdfg = dace.SDFG("blend_on_a_symbol_condition")
    for name in ("x", "out"):
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_symbol("flag", dace.bool_)
    state = sdfg.add_state()
    me, mx = state.add_map("m", dict(i="0:N"))
    blend = state.add_tasklet("blend", {"_t", "_e"}, {"_o"}, "_o = ITE(flag, _t, _e)")
    state.add_memlet_path(state.add_read("x"), me, blend, dst_conn="_t", memlet=dace.Memlet("x[i]"))
    state.add_memlet_path(state.add_read("out"), me, blend, dst_conn="_e", memlet=dace.Memlet("out[i]"))
    state.add_memlet_path(blend, mx, state.add_write("out"), src_conn="_o", memlet=dace.Memlet("out[i]"))
    sdfg.validate()
    return sdfg


def test_a_blend_on_a_symbol_condition_stays_a_blend():
    """Demoting ``ITE(flag, value, out)`` to ``IT(flag, value)`` leaves a masked write with no condition connector to
    gate the store on, so the tile converter refused the whole SDFG (CloudSC vectorized to zero tile nodes)."""
    sdfg = blend_on_a_symbol_condition()
    NormalizeMaskedWriteTasklets().apply_pass(sdfg, {})
    sdfg.validate()

    blend = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nd.Tasklet) and n.label == "blend")
    assert blend.code.as_string.strip() == "_o = ITE(flag, _t, _e)", blend.code.as_string


@pytest.mark.parametrize("flag", [False, True])
def test_a_blend_on_a_symbol_condition_tiles_and_matches_numpy(flag):
    """The symbol-condition blend tiles (``TileITE`` with an inline predicate) and keeps the NumPy result."""
    sdfg = blend_on_a_symbol_condition()
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=HOST_ISA, validate=True)).apply_pass(sdfg, {})
    assert_tiled(sdfg, blend_on_a_symbol_condition())
    rng = np.random.default_rng(5)
    Nval = 37
    x, out = rng.random(Nval), rng.random(Nval)
    expected = x.copy() if flag else out.copy()
    sdfg(x=x, out=out, flag=flag, N=Nval)
    assert np.array_equal(out, expected), f"{out[:6]} != {expected[:6]}"


def blend_read_through_an_access_node_in_the_map() -> dace.SDFG:
    """``out[i] = ITE(c[i] > 0, x[i], out[i])`` whose old value enters through an access node inside the map, as an
    inlined body reads it."""
    sdfg = dace.SDFG("blend_read_through_an_access_node_in_the_map")
    for name in ("c", "x", "out"):
        sdfg.add_array(name, [N], dace.float64)
    state = sdfg.add_state()
    me, mx = state.add_map("m", dict(i="0:N"))
    cond = state.add_tasklet("cond", {"a"}, {"r"}, "r = a > 0")
    sdfg.add_scalar("flag", dace.bool_, transient=True)
    flag = state.add_access("flag")
    state.add_memlet_path(state.add_read("c"), me, cond, dst_conn="a", memlet=dace.Memlet("c[i]"))
    state.add_edge(cond, "r", flag, None, dace.Memlet("flag[0]"))
    blend = state.add_tasklet("blend", {"_c", "_t", "_e"}, {"_o"}, "_o = ITE(_c, _t, _e)")
    state.add_edge(flag, None, blend, "_c", dace.Memlet("flag[0]"))
    state.add_memlet_path(state.add_read("x"), me, blend, dst_conn="_t", memlet=dace.Memlet("x[i]"))
    old = state.add_access("out")
    state.add_memlet_path(state.add_read("out"), me, old, memlet=dace.Memlet("out[i]"))
    state.add_edge(old, None, blend, "_e", dace.Memlet("out[i]"))
    state.add_memlet_path(blend, mx, state.add_write("out"), src_conn="_o", memlet=dace.Memlet("out[i]"))
    sdfg.validate()
    return sdfg


def test_a_blend_read_through_an_access_node_in_the_map_tiles_and_matches_numpy():
    """The demoted blend leaves no dead read of ``out`` in the map body, which would hide the map from the
    tile-candidate gate."""
    sdfg = blend_read_through_an_access_node_in_the_map()
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=HOST_ISA, validate=True)).apply_pass(sdfg, {})
    assert_tiled(sdfg, blend_read_through_an_access_node_in_the_map())
    rng = np.random.default_rng(6)
    c, x, out = rng.random(37) - 0.5, rng.random(37), rng.random(37)
    expected = np.where(c > 0, x, out)
    sdfg(c=c, x=x, out=out, N=37)
    assert np.array_equal(out, expected)


def guarded_store_of_a_scalar(ordered: bool) -> dace.SDFG:
    """``value = sqrt(x[i]); if value <= 0.5: value = 1; out[i] = 2 value``, the body of one map. The guard reads
    ``value`` if ``ordered``, else ``x[i]``, and then no path orders the two writes of ``value``."""
    sdfg = dace.SDFG(f"guarded_store_of_a_scalar_{ordered}")
    for name in ("x", "out"):
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_scalar("value", dace.float64, transient=True)
    sdfg.add_scalar("small", dace.bool_, transient=True)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", dict(i="0:N"))
    x = state.add_read("x")
    root = state.add_tasklet("root", {"a"}, {"r"}, "r = sqrt(a)")
    test = state.add_tasklet("test", {"a"}, {"r"}, "r = a <= 0.5")
    guarded = state.add_tasklet("guarded", {"c"}, {"r"}, "if c:\n    r = 1.0")
    double = state.add_tasklet("double", {"a"}, {"r"}, "r = 2.0 * a")
    first, small, last = state.add_access("value"), state.add_access("small"), state.add_access("value")
    state.add_memlet_path(x, entry, root, dst_conn="a", memlet=dace.Memlet("x[i]"))
    state.add_edge(root, "r", first, None, dace.Memlet("value[0]"))
    if ordered:
        state.add_edge(first, None, test, "a", dace.Memlet("value[0]"))
    else:
        state.add_memlet_path(x, entry, test, dst_conn="a", memlet=dace.Memlet("x[i]"))
    state.add_edge(test, "r", small, None, dace.Memlet("small[0]"))
    state.add_edge(small, None, guarded, "c", dace.Memlet("small[0]"))
    state.add_edge(guarded, "r", last, None, dace.Memlet("value[0]", dynamic=True))
    state.add_edge(last, None, double, "a", dace.Memlet("value[0]"))
    state.add_memlet_path(double, exit_, state.add_write("out"), src_conn="r", memlet=dace.Memlet("out[i]"))
    return sdfg


def test_a_guarded_store_the_body_reads_later_tiles_and_matches_numpy():
    """Reproducer (12-25): the write has no store to mask, and the tile conversion raised in the middle of
    AutoSpecializeKernels (``value[value <= 0.5] = 1.0; width = 2 * value`` in one kernel)."""
    sdfg = guarded_store_of_a_scalar(ordered=True)
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=HOST_ISA, validate=True)).apply_pass(sdfg, {})
    assert_tiled(sdfg, guarded_store_of_a_scalar(ordered=True))
    x, out = np.linspace(0.0, 2.0, 37), np.zeros(37)
    sdfg(x=x, out=out, N=37)
    root = np.sqrt(x)
    np.testing.assert_allclose(out, 2.0 * np.where(root <= 0.5, 1.0, root), rtol=1e-14)


def test_two_guarded_stores_in_a_row_tile_and_match_numpy():
    """The second blend reads what the first one wrote. The second guard reads ``x``, so no reader but that blend asks
    the first write for a value on every lane."""
    sdfg = guarded_store_of_a_scalar(ordered=True)
    (state,) = sdfg.states()
    double = next(node for node in state.nodes() if isinstance(node, nd.Tasklet) and node.label == "double")
    entry = state.entry_node(double)
    (read,) = state.in_edges(double)
    sdfg.add_scalar("large", dace.bool_, transient=True)
    test = state.add_tasklet("test_large", {"a"}, {"r"}, "r = a >= 1.5")
    guarded = state.add_tasklet("guarded_large", {"c"}, {"r"}, "if c:\n    r = 3.0")
    large, last = state.add_access("large"), state.add_access("value")
    state.add_edge(entry, "OUT_x", test, "a", dace.Memlet("x[i]"))
    state.add_edge(test, "r", large, None, dace.Memlet("large[0]"))
    state.add_edge(large, None, guarded, "c", dace.Memlet("large[0]"))
    state.add_nedge(read.src, guarded, dace.Memlet())
    state.add_edge(guarded, "r", last, None, dace.Memlet("value[0]", dynamic=True))
    state.add_edge(last, None, double, "a", dace.Memlet("value[0]"))
    state.remove_edge(read)
    sdfg.validate()
    scalar = copy.deepcopy(sdfg)
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=HOST_ISA, validate=True)).apply_pass(sdfg, {})
    assert_tiled(sdfg, scalar)
    x, out = np.linspace(0.0, 2.0, 37), np.zeros(37)
    sdfg(x=x, out=out, N=37)
    root = np.sqrt(x)
    np.testing.assert_allclose(out, 2.0 * np.where(x >= 1.5, 3.0, np.where(root <= 0.5, 1.0, root)), rtol=1e-14)


def test_a_guarded_store_without_its_old_value_is_refused_before_the_graph_changes():
    """No edge says which value the lanes keep, so the entry gate names the tasklet."""
    sdfg = guarded_store_of_a_scalar(ordered=False)
    ((reason, refused),) = unlowerable_tasklet_violations(sdfg, (8,))
    assert "'guarded'" in reason and refused.label == "m"


def guarded_store_after_a_store_to_the_exit() -> dace.SDFG:
    """``low = v[i] <= 0.5; v[i] = x[i]; if low: v[i] = 1; out[i] = 2 v[i]``, the body of one map. The first store of
    ``v[i]`` goes straight to the exit, and empty memlets order it after the read and before the guarded store. The
    nodes are added last one first, so that a node without an order runs early."""
    sdfg = dace.SDFG("guarded_store_after_a_store_to_the_exit")
    for name in ("x", "v", "out"):
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_scalar("low", dace.bool_, transient=True)
    state = sdfg.add_state()
    written, last, low = state.add_write("v"), state.add_access("v"), state.add_access("low")
    double = state.add_tasklet("double", {"a"}, {"r"}, "r = 2.0 * a")
    guarded = state.add_tasklet("guarded", {"c"}, {"r"}, "if c:\n    r = 1.0")
    store = state.add_tasklet("store", {"a"}, {"r"}, "r = a + 0.0")
    test = state.add_tasklet("test", {"a"}, {"r"}, "r = a <= 0.5")
    entry, exit_ = state.add_map("m", dict(i="0:N"))
    state.add_memlet_path(state.add_read("x"), entry, store, dst_conn="a", memlet=dace.Memlet("x[i]"))
    state.add_memlet_path(state.add_read("v"), entry, test, dst_conn="a", memlet=dace.Memlet("v[i]"))
    state.add_edge(guarded, "r", last, None, dace.Memlet("v[i]", dynamic=True))
    state.add_edge(low, None, guarded, "c", dace.Memlet("low[0]"))
    state.add_nedge(store, guarded, dace.Memlet())
    state.add_nedge(low, store, dace.Memlet())
    state.add_edge(test, "r", low, None, dace.Memlet("low[0]"))
    state.add_edge(last, None, double, "a", dace.Memlet("v[i]"))
    state.add_memlet_path(last, exit_, written, memlet=dace.Memlet("v[i]"))
    state.add_memlet_path(store, exit_, written, src_conn="r", memlet=dace.Memlet("v[i]"))
    state.add_memlet_path(double, exit_, state.add_write("out"), src_conn="r", memlet=dace.Memlet("out[i]"))
    sdfg.validate()
    return sdfg


def test_a_guarded_store_after_a_store_to_the_exit_keeps_what_that_one_wrote():
    """The blend took ``v[i]`` as it came into the map for the old value, and stored it over ``x[i]``."""
    sdfg = guarded_store_after_a_store_to_the_exit()
    ((reason, refused),) = unlowerable_tasklet_violations(sdfg, (8,))
    assert "'guarded'" in reason and refused.label == "m"
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=HOST_ISA, validate=True)).apply_pass(sdfg, {})
    rng = np.random.default_rng(0)
    x, v, out = rng.random(37) + 5.0, rng.random(37), np.zeros(37)
    expected = np.where(v <= 0.5, 1.0, x)
    sdfg(x=x, v=v, out=out, N=37)
    np.testing.assert_array_equal(v, expected)
    np.testing.assert_array_equal(out, 2.0 * expected)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
