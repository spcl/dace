# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for the length-1-array <-> scalar conversion passes.

``ConvertLengthOneArraysToScalars`` rewrites every TRANSIENT length-1 ``Array`` (shape ``(1,)``) to a
true ``Scalar`` in place and strips the redundant ``[0]`` accessors; with ``preserve_abi`` it
additionally converts each non-transient length-1 array WITHOUT touching the signature, by STAGING it
into a fresh transient scalar (copy-in in a new start state, copy-out in a new sink state).
``ConvertScalarsToLengthOneArrays`` is the inverse. These are pure-SDFG (no Fortran) tests of the Pass
classes, covering the staging, ``preserve_abi``, ``filter`` gating and ``opaque``/View exemptions.
"""

import warnings

import numpy as np
import pytest

import dace
import dace.data as dd
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, ReturnBlock
from dace.transformation.passes import (
    ConvertLengthOneArraysToScalars,
    ConvertScalarsToLengthOneArrays,
)


def _io_sdfg() -> dace.SDFG:
    """SDFG with a non-transient length-1 input ``alpha`` and output ``beta``; ``beta = alpha * 2``."""
    sdfg = dace.SDFG("io")
    sdfg.add_array("alpha", [1], dace.float64, transient=False)
    sdfg.add_array("beta", [1], dace.float64, transient=False)
    st = sdfg.add_state("main")
    ra, wb = st.add_read("alpha"), st.add_write("beta")
    t = st.add_tasklet("t", {"a"}, {"b"}, "b = a * 2.0")
    st.add_edge(ra, None, t, "a", dace.Memlet("alpha[0]"))
    st.add_edge(t, "b", wb, None, dace.Memlet("beta[0]"))
    return sdfg


def _run(sdfg: dace.SDFG, alpha_val: float) -> float:
    a = np.array([alpha_val], dtype=np.float64)
    b = np.array([0.0], dtype=np.float64)
    sdfg(alpha=a, beta=b)
    return float(b[0])


# --- default: transient in place, non-transient untouched -------------------


def test_default_scalarizes_transient_length_one_array():
    sdfg = dace.SDFG("tr")
    sdfg.add_state("s")
    sdfg.add_array("a", [1], dace.float64, transient=True)
    sdfg.add_array("b", [10], dace.float64, transient=False)
    rewritten = ConvertLengthOneArraysToScalars().apply_pass(sdfg, {})
    assert rewritten == {"a"}
    assert isinstance(sdfg.arrays["a"], dd.Scalar)
    assert isinstance(sdfg.arrays["b"], dd.Array)  # multi-element array left alone


def test_default_skips_signature_arrays():
    """A non-transient (signature) length-1 array is NOT touched by default -- only staging does."""
    sdfg = dace.SDFG("sig")
    sdfg.add_state("s")
    sdfg.add_array("a", [1], dace.float64, transient=False)
    assert ConvertLengthOneArraysToScalars().apply_pass(sdfg, {}) is None
    assert isinstance(sdfg.arrays["a"], dd.Array)


def test_interstate_accessor_is_stripped():
    sdfg = dace.SDFG("istrip")
    s0, s1 = sdfg.add_state("s0"), sdfg.add_state("s1")
    sdfg.add_array("a", [1], dace.int64, transient=True)
    sdfg.add_edge(s0, s1, dace.InterstateEdge(assignments={"k": "a[0] + 1"}))
    ConvertLengthOneArraysToScalars().apply_pass(sdfg, {})
    assert isinstance(sdfg.arrays["a"], dd.Scalar)
    assert list(sdfg.all_interstate_edges())[0].data.assignments["k"] == "a + 1"


def test_interstate_accessor_of_a_single_element_array_is_stripped():
    """``a[i - i, j - j]`` on a ``(1, 1)`` array names its one element just as ``a[0]`` does on a ``(1,)`` one: the
    index tuple collapses too, or the new scalar is read with two indices (mandelbrot_escape_stamp on GPU)."""
    sdfg = dace.SDFG("istrip_single_element")
    s0, s1 = sdfg.add_state("s0"), sdfg.add_state("s1")
    sdfg.add_array("a", [1, 1], dace.int64, transient=True)
    for name in "ij":
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_edge(s0, s1, dace.InterstateEdge(assignments={"k": "a[i - i, j - j] + 1"}))
    ConvertLengthOneArraysToScalars(single_element=True).apply_pass(sdfg, {})
    assert isinstance(sdfg.arrays["a"], dd.Scalar)
    assert list(sdfg.all_interstate_edges())[0].data.assignments["k"] == "a + 1"
    sdfg.validate()


@pytest.mark.parametrize("preserve_abi", [False, True], ids=["transient", "staged-argument"])
def test_interstate_accessor_with_a_computed_index_is_stripped(preserve_abi):
    """``a[j - 1]`` on a length-one array still names element 0 and must collapse like ``a[0]``.

    Only a literal ``0`` used to collapse, so a computed index was left subscripting the new
    scalar. npbench ``vexx_k`` reads a one-element k-point table this way at the fuzzed preset and
    the host code failed to compile: ``scal_index_xk[dace::int64(index_xkq_index)]``.
    """
    sdfg = dace.SDFG(f"istrip_computed_{preserve_abi}")
    s0, s1 = sdfg.add_state("s0"), sdfg.add_state("s1")
    sdfg.add_array("a", [1], dace.int64, transient=not preserve_abi)
    sdfg.add_symbol("j", dace.int64)
    sdfg.add_edge(s0, s1, dace.InterstateEdge(assignments={"k": "a[j - 1] + 1"}))
    ConvertLengthOneArraysToScalars(preserve_abi=preserve_abi).apply_pass(sdfg, {})

    for edge in sdfg.all_interstate_edges():
        if "k" in edge.data.assignments:
            value = edge.data.assignments["k"]
            assert "[" not in value, f"the scalar is still subscripted: {value}"
            break
    else:
        pytest.fail("the assignment of k vanished")


def test_scalarize_keeps_overlapping_name_subscript():
    """A scalarized name that is a suffix of another array must not eat that array's literal ``[0]``
    (scalarized ``ar`` vs multi-element ``bar``)."""
    sdfg = dace.SDFG("overlap")
    sdfg.add_array("ar", (1,), dace.float64, transient=True)
    sdfg.add_array("bar", (4,), dace.float64)
    s0, s1 = sdfg.add_state("s0"), sdfg.add_state("s1")
    sdfg.add_edge(s0, s1, dace.InterstateEdge(assignments={"k": "ar[0] + bar[0]"}))
    ConvertLengthOneArraysToScalars().apply_pass(sdfg, {})
    assert isinstance(sdfg.arrays["ar"], dd.Scalar)
    assert isinstance(sdfg.arrays["bar"], dd.Array)
    assert list(sdfg.all_interstate_edges())[0].data.assignments["k"] == "ar + bar[0]"


def test_collapsed_memlet_preserves_dynamic():
    sdfg = dace.SDFG("dynmem")
    sdfg.add_array("a", (1,), dace.float64, transient=True)
    sdfg.add_array("b", (1,), dace.float64, transient=True)
    state = sdfg.add_state("s")
    an_a, an_b = state.add_access("a"), state.add_access("b")
    state.add_nedge(an_a, an_b, dace.Memlet(data="a", subset="0", dynamic=True))
    ConvertLengthOneArraysToScalars().apply_pass(sdfg, {})
    assert isinstance(sdfg.arrays["a"], dd.Scalar)
    assert state.edges()[0].data.dynamic is True


def test_recursive_descends_into_nested_sdfg():
    sdfg = dace.SDFG("outer")
    st = sdfg.add_state("s")
    nested = dace.SDFG("inner")
    nested.add_state("ns")
    nested.add_array("z", [1], dace.float64, transient=True)
    st.add_nested_sdfg(nested, {}, {})
    ConvertLengthOneArraysToScalars(recursive=True).apply_pass(sdfg, {})
    assert isinstance(nested.arrays["z"], dd.Scalar)


# --- staging non-transients -------------------------------------------------


def test_stage_keeps_signature_arrays_and_adds_scalars():
    sdfg = _io_sdfg()
    rewritten = ConvertLengthOneArraysToScalars(preserve_abi=True).apply_pass(sdfg, {})
    assert rewritten == {"alpha", "beta"}
    # Signature descriptors stay non-transient Arrays.
    assert isinstance(sdfg.arrays["alpha"], dd.Array) and not sdfg.arrays["alpha"].transient
    assert isinstance(sdfg.arrays["beta"], dd.Array)
    # A fresh transient scalar was staged for each.
    assert isinstance(sdfg.arrays["scal_alpha"], dd.Scalar) and sdfg.arrays["scal_alpha"].transient
    assert isinstance(sdfg.arrays["scal_beta"], dd.Scalar)
    labels = {s.label for s in sdfg.states()}
    assert "stage_copyin" in labels and "stage_copyout" in labels
    sdfg.validate()


def _signature(sdfg):
    """The caller-visible contract: each non-transient descriptor's kind, shape and dtype."""
    return {nm: (type(d), tuple(d.shape), d.dtype) for nm, d in sdfg.arrays.items() if not d.transient}


def test_preserve_abi_leaves_the_signature_byte_identical():
    """The guarantee the flag is named for, in both directions: staging routes the conversion through
    copy states, so no descriptor a caller binds to changes kind, shape or dtype."""
    sdfg = _io_sdfg()
    before = _signature(sdfg)
    ConvertLengthOneArraysToScalars(preserve_abi=True).apply_pass(sdfg, {})
    assert _signature(sdfg) == before, "forward pass moved the signature"
    ConvertScalarsToLengthOneArrays(preserve_abi=True).apply_pass(sdfg, {})
    assert _signature(sdfg) == before, "inverse pass moved the signature"


def test_preserve_abi_stages_a_signature_scalar_into_a_length_one_array():
    """The inverse direction end to end: a non-transient ``Scalar`` on the signature stays a Scalar and
    the body is repointed at a staged length-1 array, wired through the copy states."""
    sdfg = dace.SDFG("scal_sig")
    sdfg.add_scalar("alpha", dace.float64, transient=False)
    sdfg.add_array("beta", [1], dace.float64, transient=False)
    st = sdfg.add_state("main")
    t = st.add_tasklet("t", {"a"}, {"b"}, "b = a * 3.0")
    st.add_edge(st.add_read("alpha"), None, t, "a", dace.Memlet("alpha[0]"))
    st.add_edge(t, "b", st.add_write("beta"), None, dace.Memlet("beta[0]"))

    rewritten = ConvertScalarsToLengthOneArrays(preserve_abi=True).apply_pass(sdfg, {})
    assert rewritten == {"alpha"}
    assert isinstance(sdfg.arrays["alpha"], dd.Scalar) and not sdfg.arrays["alpha"].transient
    staged = sdfg.arrays["arr_alpha"]
    assert isinstance(staged, dd.Array) and staged.transient and tuple(staged.shape) == (1,)
    labels = {s.label for s in sdfg.states()}
    assert "stage_copyin" in labels, "a read signature scalar needs a copy-in"
    assert "stage_copyout" not in labels, "alpha is never written -- no copy-out"
    sdfg.validate()

    beta = np.array([0.0], dtype=np.float64)
    sdfg(alpha=2.0, beta=beta)
    assert beta[0] == pytest.approx(6.0)


def test_stage_is_numerically_correct():
    sdfg = _io_sdfg()
    ConvertLengthOneArraysToScalars(preserve_abi=True).apply_pass(sdfg, {})
    assert _run(sdfg, 3.0) == pytest.approx(6.0)


def test_stage_read_only_input_gets_copyin_not_copyout():
    """A read-only non-transient input is staged with a copy-IN only (no spurious write-back)."""
    sdfg = dace.SDFG("ro")
    sdfg.add_array("inp", [1], dace.float64, transient=False)
    sdfg.add_array("out", [4], dace.float64, transient=False)
    st = sdfg.add_state("s")
    ri = st.add_read("inp")
    wo = st.add_write("out")
    me, mx = st.add_map("m", dict(i="0:4"))
    t = st.add_tasklet("t", {"a"}, {"o"}, "o = a")
    st.add_memlet_path(ri, me, t, dst_conn="a", memlet=dace.Memlet("inp[0]"))
    st.add_memlet_path(t, mx, wo, src_conn="o", memlet=dace.Memlet("out[i]"))
    ConvertLengthOneArraysToScalars(preserve_abi=True).apply_pass(sdfg, {})
    labels = {s.label for s in sdfg.states()}
    assert "stage_copyin" in labels  # inp is read
    assert "stage_copyout" not in labels  # inp is never written -> no copy-out
    sdfg.validate()


def test_forward_then_inverse_stays_correct():
    """X then X^-1 (both staging) leaves a valid, numerically-correct SDFG."""
    sdfg = _io_sdfg()
    ConvertLengthOneArraysToScalars(preserve_abi=True).apply_pass(sdfg, {})
    ConvertScalarsToLengthOneArrays(preserve_abi=True).apply_pass(sdfg, {})
    sdfg.validate()
    assert _run(sdfg, 3.0) == pytest.approx(6.0)


def test_repeated_forward_is_idempotent_and_stays_correct():
    """Applying the forward pass twice must be a no-op the second time and stay numerically
    correct. Staging KEEPS the signature array, so without an already-staged check the array
    stays eligible forever and each re-run chains another copy hop onto the last."""
    sdfg = _io_sdfg()
    ConvertLengthOneArraysToScalars(preserve_abi=True).apply_pass(sdfg, {})
    before, before_states = set(sdfg.arrays), len(list(sdfg.states()))
    ConvertLengthOneArraysToScalars(preserve_abi=True).apply_pass(sdfg, {})
    assert set(sdfg.arrays) == before, "second application re-staged an already-staged array"
    assert len(list(sdfg.states())) == before_states, "second application added copy states"
    sdfg.validate()
    assert _run(sdfg, 3.0) == pytest.approx(6.0)


# --- inverse round-trip + opaque exemptions ---------------------------------


def test_inverse_roundtrip_transient():
    sdfg = dace.SDFG("rt")
    sdfg.add_state("s")
    sdfg.add_array("a", [1], dace.float64, transient=True)
    ConvertLengthOneArraysToScalars().apply_pass(sdfg, {})
    assert isinstance(sdfg.arrays["a"], dd.Scalar)
    rewritten = ConvertScalarsToLengthOneArrays().apply_pass(sdfg, {})
    assert rewritten == {"a"}
    assert isinstance(sdfg.arrays["a"], dd.Array)
    assert tuple(sdfg.arrays["a"].shape) == (1,)


def test_opaque_length_one_array_is_not_scalarized():
    sdfg = dace.SDFG("opaque_len1")
    sdfg.add_state("s")
    sdfg.add_array("req", [1], dace.dtypes.opaque("MPI_Request"), transient=True)
    sdfg.add_array("a", [1], dace.float64, transient=True)
    rewritten = ConvertLengthOneArraysToScalars().apply_pass(sdfg, {})
    assert rewritten == {"a"}
    assert isinstance(sdfg.arrays["req"], dd.Array)
    assert isinstance(sdfg.arrays["a"], dd.Scalar)


def test_opaque_scalar_is_not_arrayized():
    sdfg = dace.SDFG("opaque_scalar")
    sdfg.add_state("s")
    sdfg.add_scalar("comm", dace.dtypes.opaque("MPI_Comm"), transient=True)
    sdfg.add_scalar("k", dace.int64, transient=True)
    rewritten = ConvertScalarsToLengthOneArrays().apply_pass(sdfg, {})
    assert rewritten == {"k"}
    assert isinstance(sdfg.arrays["comm"], dd.Scalar)
    assert isinstance(sdfg.arrays["k"], dd.Array)


def test_passes_expose_property_options():
    assert set(ConvertLengthOneArraysToScalars.__properties__) == {
        "recursive",
        "preserve_abi",
        "filter",
        "single_element",
        "skip_gpu_outputs",
    }
    assert set(ConvertScalarsToLengthOneArrays.__properties__) == {"recursive", "preserve_abi", "filter"}
    for cls in (ConvertLengthOneArraysToScalars, ConvertScalarsToLengthOneArrays):
        inst = cls(recursive=False, preserve_abi=True)
        assert inst.recursive is False
        assert inst.preserve_abi is True


# --- filter knob ------------------------------------------------------------


def _three_transient_len1() -> dace.SDFG:
    """Three transient length-1 arrays referenced from one interstate edge."""
    sdfg = dace.SDFG("flt")
    for nm in ("keep_me", "skip_me", "local"):
        sdfg.add_array(nm, (1,), dace.float64, transient=True)
    s0, s1 = sdfg.add_state("s0"), sdfg.add_state("s1")
    sdfg.add_edge(s0, s1, dace.InterstateEdge(assignments={"k": "keep_me[0] + skip_me[0] + local[0]"}))
    return sdfg


def test_filter_none_scalarizes_every_eligible():
    sdfg = _three_transient_len1()
    ConvertLengthOneArraysToScalars(recursive=False).apply_pass(sdfg, {})
    for name in ("keep_me", "skip_me", "local"):
        assert isinstance(sdfg.arrays[name], dd.Scalar), name


def test_filter_set_restricts_to_listed_names():
    sdfg = _three_transient_len1()
    ConvertLengthOneArraysToScalars(recursive=False, filter={"keep_me"}).apply_pass(sdfg, {})
    assert isinstance(sdfg.arrays["keep_me"], dd.Scalar)
    assert isinstance(sdfg.arrays["skip_me"], dd.Array)
    assert isinstance(sdfg.arrays["local"], dd.Array)
    assigns = list(sdfg.all_interstate_edges())[0].data.assignments["k"]
    assert assigns == "keep_me + skip_me[0] + local[0]", assigns


def test_filter_with_unknown_name_does_nothing():
    sdfg = _three_transient_len1()
    assert ConvertLengthOneArraysToScalars(recursive=False, filter={"no_such_array"}).apply_pass(sdfg, {}) is None
    for name in ("keep_me", "skip_me", "local"):
        assert isinstance(sdfg.arrays[name], dd.Array), name


def test_filter_empty_set_converts_nothing_both_directions():
    """An EMPTY filter restricts eligibility to nothing (distinct from ``None`` = no restriction)."""
    fwd = _three_transient_len1()
    assert ConvertLengthOneArraysToScalars(recursive=False, filter=set()).apply_pass(fwd, {}) is None
    assert all(isinstance(fwd.arrays[n], dd.Array) for n in ("keep_me", "skip_me", "local"))
    inv = dace.SDFG("empty_inv")
    inv.add_state("s")
    inv.add_scalar("c", dace.float64, transient=True)
    inv.add_scalar("d", dace.float64, transient=True)
    assert ConvertScalarsToLengthOneArrays(recursive=False, filter=set()).apply_pass(inv, {}) is None
    assert isinstance(inv.arrays["c"], dd.Scalar) and isinstance(inv.arrays["d"], dd.Scalar)


def test_filter_only_gates_root_level_nested_recursion_unaffected():
    inner = dace.SDFG("inner")
    inner.add_array("inner_local", (1,), dace.float64, transient=True)
    inner.add_state("s")
    outer = dace.SDFG("outer")
    outer.add_array("outer_arr", (1,), dace.float64, transient=True)
    outer.add_array("outer_unrelated", (1,), dace.float64, transient=True)
    ostate = outer.add_state()
    ostate.add_nested_sdfg(sdfg=inner, inputs=set(), outputs=set())
    ConvertLengthOneArraysToScalars(recursive=True, filter={"outer_arr"}).apply_pass(outer, {})
    assert isinstance(outer.arrays["outer_arr"], dd.Scalar)
    assert isinstance(outer.arrays["outer_unrelated"], dd.Array)  # not in filter
    assert isinstance(inner.arrays["inner_local"], dd.Scalar)  # recursion is not filter-gated


def test_filter_restricts_scalars_to_length_one_arrays():
    sdfg = dace.SDFG("inv_flt")
    sdfg.add_state("s")
    sdfg.add_scalar("keep_me", dace.float64, transient=True)
    sdfg.add_scalar("skip_me", dace.float64, transient=True)
    rewritten = ConvertScalarsToLengthOneArrays(recursive=False, filter={"keep_me"}).apply_pass(sdfg, {})
    assert rewritten == {"keep_me"}
    assert isinstance(sdfg.arrays["keep_me"], dd.Array)
    assert isinstance(sdfg.arrays["skip_me"], dd.Scalar)


# --- View / opaque / other_subset guards ------------------------------------


def test_length_one_view_is_not_scalarized():
    sdfg = dace.SDFG("len1_view")
    sdfg.add_state("s")
    sdfg.add_array("src", [4], dace.float64, transient=True)
    sdfg.add_view("vw", [1], dace.float64)
    sdfg.add_array("a", [1], dace.float64, transient=True)
    assert sdfg.arrays["vw"].transient
    rewritten = ConvertLengthOneArraysToScalars().apply_pass(sdfg, {})
    assert "vw" not in rewritten
    assert isinstance(sdfg.arrays["vw"], dd.View)
    assert isinstance(sdfg.arrays["a"], dd.Scalar)


def test_length_one_view_source_is_not_scalarized():
    sdfg = dace.SDFG("len1_view_src")
    st = sdfg.add_state("s")
    sdfg.add_array("src", [1], dace.float64, transient=True)
    sdfg.add_view("vw", [1], dace.float64)
    sdfg.add_array("a", [1], dace.float64, transient=True)
    sn, vn = st.add_access("src"), st.add_access("vw")
    st.add_edge(sn, None, vn, "views", dace.Memlet(data="src", subset="0"))
    rewritten = ConvertLengthOneArraysToScalars().apply_pass(sdfg, {})
    assert "src" not in rewritten
    assert isinstance(sdfg.arrays["src"], dd.Array) and not isinstance(sdfg.arrays["src"], dd.View)
    assert isinstance(sdfg.arrays["vw"], dd.View)
    assert isinstance(sdfg.arrays["a"], dd.Scalar)


def test_other_subset_of_scalarized_side_collapses():
    """A copy edge names one side in ``Memlet.data``; the opposite side is addressed by
    ``other_subset``. Scalarizing THAT side must collapse its ``other_subset`` too, else validation
    rejects the stale rank. Reproduces the npbench ``vadv`` ``(1, 1)`` MapFusion scratch case."""
    sdfg = dace.SDFG("len1_other_subset")
    st = sdfg.add_state("s")
    sdfg.add_array("big", [4, 4], dace.float64)
    sdfg.add_array("scratch", [1, 1], dace.float64, transient=True)
    rb, ws = st.add_access("big"), st.add_access("scratch")
    st.add_nedge(rb, ws, dace.Memlet(data="big", subset="1, 1", other_subset="0, 0"))
    sdfg.validate()
    rewritten = ConvertLengthOneArraysToScalars(single_element=True).apply_pass(sdfg, {})
    assert "scratch" in rewritten
    assert isinstance(sdfg.arrays["scratch"], dd.Scalar)
    assert next(iter(st.edges())).data.other_subset.dims() == 1
    sdfg.validate()


def test_control_flow_only_gate_gets_a_copyin():
    """A signature length-1 array read ONLY from control flow (an interstate assignment gating the
    kernel, QE's ``IF (.NOT.okvan) RETURN``). Staging repoints that reference to the scalar, so the
    scalar needs a copy-in: without one it is declared, read and never written, and an uninitialized
    stack value decides whether the kernel runs."""
    sdfg = dace.SDFG("gate_len1")
    sdfg.add_array("flag", (1,), dace.bool_)
    sdfg.add_array("y", (4,), dace.float64)
    sdfg.add_symbol("if_cond", dace.int64)
    s0 = sdfg.add_state("s0", is_start_block=True)
    sg = sdfg.add_state("gate")
    s1 = sdfg.add_state("compute")
    s2 = sdfg.add_state("end")
    sdfg.add_edge(s0, sg, dace.InterstateEdge(assignments={"if_cond": "flag[0]"}))
    sdfg.add_edge(sg, s1, dace.InterstateEdge(condition="if_cond"))
    sdfg.add_edge(sg, s2, dace.InterstateEdge(condition="not if_cond"))
    sdfg.add_edge(s1, s2, dace.InterstateEdge())
    tasklet = s1.add_tasklet("set1", {}, {"out": None}, "out = 1.0")
    s1.add_edge(tasklet, "out", s1.add_write("y"), None, dace.Memlet("y[0]"))
    sdfg.validate()

    ConvertLengthOneArraysToScalars(preserve_abi=True).apply_pass(sdfg, {})

    # preserve_abi keeps the signature array itself.
    assert "flag" in sdfg.arrays and not sdfg.arrays["flag"].transient
    staged = [n for n in sdfg.arrays if n.startswith("scal_flag")]
    assert len(staged) == 1, f"expected the gate to be staged once, got {staged}"
    scal = staged[0]
    assert any(scal in e.data.assignments.get("if_cond", "") for e in sdfg.all_interstate_edges()), (
        "the gate assignment was not repointed at the staged scalar"
    )
    writers = sum(
        st.in_degree(nd)
        for st in sdfg.states()
        for nd in st.nodes()
        if isinstance(nd, dace.nodes.AccessNode) and nd.data == scal
    )
    assert writers > 0, f"{scal} is read from control flow but has no writer: the copy-in was dropped"
    sdfg.validate()


def test_control_flow_only_signature_scalar_gets_a_copyin():
    """Inverse direction of the gate case: a signature ``Scalar`` read only by an interstate assignment is
    staged into a length-1 array, and that array needs a copy-in or the gate reads uninitialized memory."""
    sdfg = dace.SDFG("gate_scalar")
    sdfg.add_scalar("flag", dace.int64)
    sdfg.add_array("y", (4,), dace.float64)
    sdfg.add_symbol("if_cond", dace.int64)
    s0 = sdfg.add_state("s0", is_start_block=True)
    sg = sdfg.add_state("gate")
    s1 = sdfg.add_state("compute")
    sdfg.add_edge(s0, sg, dace.InterstateEdge(assignments={"if_cond": "flag"}))
    sdfg.add_edge(sg, s1, dace.InterstateEdge(condition="if_cond > 0"))
    tasklet = s1.add_tasklet("set1", {}, {"out": None}, "out = 1.0")
    s1.add_edge(tasklet, "out", s1.add_write("y"), None, dace.Memlet("y[0]"))
    sdfg.validate()

    ConvertScalarsToLengthOneArrays(preserve_abi=True).apply_pass(sdfg, {})

    assert isinstance(sdfg.arrays["flag"], dd.Scalar) and not sdfg.arrays["flag"].transient
    staged = [n for n in sdfg.arrays if n.startswith("arr_flag")]
    assert len(staged) == 1, f"expected the gate to be staged once, got {staged}"
    arr = staged[0]
    assert any(f"{arr}[0]" in e.data.assignments.get("if_cond", "") for e in sdfg.all_interstate_edges()), (
        "the gate assignment was not repointed at the staged array"
    )
    copyins = [
        (st.label, e.src.data)
        for st in sdfg.states()
        for e in st.edges()
        if isinstance(e.dst, dace.nodes.AccessNode) and e.dst.data == arr
    ]
    assert copyins == [("stage_copyin", "flag")], f"{arr} is read from control flow; copy-ins found: {copyins}"
    sdfg.validate()


def _scatter_sdfg(tmp_is_scalar: bool) -> dace.SDFG:
    """``for i: A[(i+1) % 2] = B[i]`` staged through a single-value transient. The copy edge names the
    TRANSIENT, so the destination index lives in ``other_subset``."""
    sdfg = dace.SDFG("len1_other_subset_survives")
    st = sdfg.add_state("s")
    sdfg.add_array("A", [2], dace.int32)
    sdfg.add_array("B", [2], dace.int32)
    if tmp_is_scalar:
        sdfg.add_scalar("tmp", dace.int32, transient=True)
    else:
        sdfg.add_array("tmp", [1], dace.int32, transient=True)
    me, mx = st.add_map("m", {"i": "0:2"}, schedule=dace.dtypes.ScheduleType.Sequential)
    me.add_in_connector("IN_B")
    me.add_out_connector("OUT_B")
    mx.add_in_connector("IN_A")
    mx.add_out_connector("OUT_A")
    st.add_edge(st.add_read("B"), None, me, "IN_B", dace.Memlet("B[0:2]"))
    tmp = st.add_access("tmp")
    st.add_edge(me, "OUT_B", tmp, None, dace.Memlet("B[i]"))
    wa = st.add_access("A")
    st.add_edge(tmp, None, wa, None, dace.Memlet("tmp[0] -> [((i+1)%2)]"))
    st.add_edge(wa, None, mx, "IN_A", dace.Memlet("A[0:2]"))
    st.add_edge(mx, "OUT_A", st.add_access("A"), None, dace.Memlet("A[0:2]"))
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("inverse", [False, True])
def test_other_subset_of_untouched_side_survives(inverse):
    """The rewritten side of a copy edge says NOTHING about the other side. Dropping the untouched
    side's ``other_subset`` silently redirects every write to element 0 -- a scatter turns into a
    single overwrite, with no validation error to catch it."""
    sdfg = _scatter_sdfg(tmp_is_scalar=inverse)
    if inverse:
        ConvertScalarsToLengthOneArrays().apply_pass(sdfg, {})
    else:
        ConvertLengthOneArraysToScalars().apply_pass(sdfg, {})
    st = next(iter(sdfg.states()))
    copy = next(e for e in st.edges() if e.data.data == "tmp" and e.data.other_subset is not None)
    assert str(copy.data.other_subset) != "0"
    sdfg.validate()

    a = np.zeros(2, np.int32)
    b = np.array([11, 22], np.int32)
    sdfg(A=a, B=b)
    assert a[0] == b[1] and a[1] == b[0]


def conditional_write(sdfg: dace.SDFG, subset: str) -> None:
    """``if c > 0: x = 1``: the write does not dominate the copy-out."""
    guard = ConditionalBlock("guard")
    sdfg.add_node(guard, is_start_block=True)
    branch = ControlFlowRegion("write", sdfg=sdfg)
    guard.add_branch(CodeBlock("c > 0.0"), branch)
    state = branch.add_state("write", is_start_block=True)
    tasklet = state.add_tasklet("t", {}, {"o"}, "o = 1.0")
    state.add_edge(tasklet, "o", state.add_write("x"), None, dace.Memlet(subset))


def assert_copied_in(sdfg: dace.SDFG, source: str) -> None:
    copyin = next(s for s in sdfg.states() if s.label.startswith("stage_copyin"))
    assert source in [n.data for n in copyin.source_nodes()]


def test_conditional_write_keeps_the_value_on_the_path_that_does_not_write():
    sdfg = dace.SDFG("staged_conditional_write")
    sdfg.add_scalar("c", dace.float64)
    sdfg.add_array("x", [1], dace.float64)
    conditional_write(sdfg, "x[0]")

    ConvertLengthOneArraysToScalars(preserve_abi=True).apply_pass(sdfg, {})
    assert_copied_in(sdfg, "x")

    x = np.array([5.0])
    sdfg(c=-1.0, x=x)
    assert x[0] == 5.0
    sdfg(c=1.0, x=x)
    assert x[0] == 1.0


def test_arrayized_conditional_write_keeps_the_value_on_the_path_that_does_not_write():
    inner = dace.SDFG("arrayized_conditional_write_inner")
    inner.add_scalar("c", dace.float64)
    inner.add_scalar("x", dace.float64)
    conditional_write(inner, "x")

    ConvertScalarsToLengthOneArrays(preserve_abi=True).apply_pass(inner, {})
    assert_copied_in(inner, "x")

    sdfg = dace.SDFG("arrayized_conditional_write")
    sdfg.add_scalar("c", dace.float64)
    sdfg.add_array("x", [1], dace.float64)
    state = sdfg.add_state("call")
    call = state.add_nested_sdfg(inner, {"c": None}, {"x": None})
    state.add_edge(state.add_read("c"), None, call, "c", dace.Memlet("c"))
    state.add_edge(call, "x", state.add_write("x"), None, dace.Memlet("x[0]"))

    x = np.array([5.0])
    sdfg(c=-1.0, x=x)
    assert x[0] == 5.0


def test_folded_zero_index_on_interstate_edge_is_stripped():
    """``p[1 - 1]`` (an offset-specialized Fortran index) on an interstate edge collapses to the staged
    scalar; a leftover ``scal_p[1 - 1]`` subscripts a scalar and fails to compile."""
    sdfg = dace.SDFG("folded_zero_index")
    sdfg.add_array("p", [1], dace.int64)
    sdfg.add_array("out", [1], dace.int64)
    sdfg.add_symbol("s", dace.int64)
    s0 = sdfg.add_state("s0", is_start_block=True)
    s1 = sdfg.add_state("s1")
    sdfg.add_edge(s0, s1, dace.InterstateEdge(assignments={"s": "p[1 - 1]"}))
    t = s1.add_tasklet("w", {}, {"o"}, "o = s + 1")
    s1.add_edge(t, "o", s1.add_write("out"), None, dace.Memlet("out[0]"))

    ConvertLengthOneArraysToScalars(preserve_abi=True).apply_pass(sdfg, {})

    exprs = [e.data.assignments["s"] for e in sdfg.all_interstate_edges() if "s" in e.data.assignments]
    assert len(exprs) == 1 and exprs[0].startswith("scal_p") and "[" not in exprs[0], exprs
    p = np.array([41], dtype=np.int64)
    out = np.zeros(1, dtype=np.int64)
    sdfg(p=p, out=out)
    assert out[0] == 42


def test_arrayize_rewrites_interstate_edge_assignment():
    """A scalar named on an interstate-edge assignment becomes ``name[0]`` once it is a length-1 array.

    Leaving the bare name there reads the array itself where a value is expected -- a silent
    miscompile rather than a validation error.
    """
    sdfg = dace.SDFG("arrayize_iedge")
    sdfg.add_scalar("arr", dace.float64, transient=True)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_symbol("a", dace.float64)

    s0 = sdfg.add_state("s0", is_start_block=True)
    t = s0.add_tasklet("w", {}, {"o"}, "o = 3.0")
    s0.add_edge(t, "o", s0.add_write("arr"), None, dace.Memlet("arr"))
    s1 = sdfg.add_state("s1")
    sdfg.add_edge(s0, s1, dace.InterstateEdge(assignments={"a": "arr"}))
    t2 = s1.add_tasklet("r", {}, {"o"}, "o = a")
    s1.add_edge(t2, "o", s1.add_write("out"), None, dace.Memlet("out[0]"))

    ConvertScalarsToLengthOneArrays().apply_pass(sdfg, {})

    assert isinstance(sdfg.arrays["arr"], dace.data.Array)
    assignments = [dict(e.data.assignments) for e in sdfg.all_interstate_edges()]
    assert assignments == [{"a": "arr[0]"}], assignments
    sdfg.validate()


def test_arrayize_rewrites_conditional_guard_after_branch_removal():
    """A ConditionalBlock guard is rewritten even once its branch entries have become tuples.

    ``add_branch`` appends a list but ``remove_branch`` rebuilds the entries as tuples, so a pass
    that reassigns ``branch[0]`` crashes on any conditional a branch was ever removed from.
    """
    from dace.properties import CodeBlock
    from dace.sdfg.state import ConditionalBlock, ControlFlowRegion

    sdfg = dace.SDFG("cond_after_removal")
    sdfg.add_scalar("arr", dace.float64, transient=True)
    sdfg.add_array("out", [1], dace.float64)
    s0 = sdfg.add_state("s0", is_start_block=True)
    t = s0.add_tasklet("w", {}, {"o"}, "o = 3.0")
    s0.add_edge(t, "o", s0.add_write("arr"), None, dace.Memlet("arr"))

    cond = ConditionalBlock("cb")
    sdfg.add_node(cond)
    sdfg.add_edge(s0, cond, dace.InterstateEdge())
    keep = ControlFlowRegion("keep", sdfg=sdfg)
    drop = ControlFlowRegion("drop", sdfg=sdfg)
    cond.add_branch(CodeBlock("arr > 0"), keep)
    cond.add_branch(CodeBlock("arr < 0"), drop)
    bs = keep.add_state("bs", is_start_block=True)
    t2 = bs.add_tasklet("r", {}, {"o"}, "o = 1.0")
    bs.add_edge(t2, "o", bs.add_write("out"), None, dace.Memlet("out[0]"))
    cond.remove_branch(drop)

    ConvertScalarsToLengthOneArrays().apply_pass(sdfg, {})

    assert isinstance(sdfg.arrays["arr"], dace.data.Array)
    assert "arr[0]" in cond.branches[0][0].as_string, cond.branches[0][0].as_string


def test_staged_scalar_of_a_host_written_device_array_stays_on_the_host():
    """A staged scalar host code writes must not inherit the array's device storage.

    A fully sequential program (npbench crc16) has no map to offload, so the GPU offload leaves every
    tasklet on the host while its signature arrays sit in ``GPU_Global``. Staging then produced a
    ``GPU_Global`` scalar that a host tasklet writes, which validation rejects.
    """
    sdfg = dace.SDFG("host_written_device_output")
    sdfg.add_array("crc", [1], dace.int64, transient=False, storage=dace.StorageType.GPU_Global)
    st = sdfg.add_state("main")
    t = st.add_tasklet("w", {}, {"o"}, "o = 7")
    st.add_edge(t, "o", st.add_write("crc"), None, dace.Memlet("crc[0]"))

    ConvertLengthOneArraysToScalars(preserve_abi=True).apply_pass(sdfg, {})

    assert isinstance(sdfg.arrays["scal_crc"], dd.Scalar)
    assert sdfg.arrays["scal_crc"].storage is not dace.StorageType.GPU_Global
    assert sdfg.arrays["crc"].storage is dace.StorageType.GPU_Global
    sdfg.validate()


def test_staged_scalar_of_a_kernel_written_array_keeps_device_storage():
    """The other side of the rule: a GPU map writing the array keeps its staged scalar on the device."""
    sdfg = dace.SDFG("kernel_written_output")
    sdfg.add_array("res", [1], dace.float64, transient=False, storage=dace.StorageType.GPU_Global)
    st = sdfg.add_state("main")
    entry, exit_ = st.add_map("k", {"i": "0:1"}, schedule=dace.ScheduleType.GPU_Device)
    t = st.add_tasklet("w", {}, {"o"}, "o = 1.0")
    st.add_nedge(entry, t, dace.Memlet())
    st.add_memlet_path(t, exit_, st.add_write("res"), src_conn="o", memlet=dace.Memlet("res[0]"))

    ConvertLengthOneArraysToScalars(preserve_abi=True).apply_pass(sdfg, {})

    assert sdfg.arrays["scal_res"].storage is dace.StorageType.GPU_Global


def test_a_rewritten_symbol_mapping_stays_symbolic():
    """A nest's symbol mapping must come out of the rewrite as a symbolic expression.

    ``rewrite_code_slots`` reprints every mapping value through an AST round trip, so even a value
    it renames nothing in comes back as a string. Readers check whether that value is symbolic, and
    a raw string is not: ``ConstantPropagation`` took ``'nat * nh'`` for a constant, substituted
    the caller's names into the nest and left it naming symbols nothing binds. npbench ``vexx_k``
    failed the GPU canonicalize column that way, with ``Missing symbols on nested SDFG``.
    """
    import sympy

    from dace.transformation.passes.length_one_array_scalar_conversion import (
        rewrite_code_slots,
        rewrite_refs_to_element,
    )

    rows, cols = (dace.symbol(name, dtype=dace.int64) for name in ("rows", "cols"))
    stride = dace.symbol("stride", dtype=dace.int64)

    inner = dace.SDFG("view_a_row")
    inner.add_array("src", [4], dace.float64, strides=[stride])
    inner.add_array("dst", [4], dace.float64)
    body = inner.add_state("copy", is_start_block=True)
    body.add_nedge(body.add_read("src"), body.add_write("dst"), dace.Memlet("src[0:4]"))

    sdfg = dace.SDFG("mapping_stays_symbolic")
    sdfg.add_array("a", [4], dace.float64)
    sdfg.add_array("out", [4], dace.float64)
    state = sdfg.add_state("call", is_start_block=True)
    nest = state.add_nested_sdfg(inner, {"src": None}, {"dst": None}, symbol_mapping={"stride": rows * cols})
    state.add_edge(state.add_read("a"), None, nest, "src", dace.Memlet("a[0:4]"))
    state.add_edge(nest, "dst", state.add_write("out"), None, dace.Memlet("out[0:4]"))

    # The pass's own rewrite, renaming a name this SDFG does not use: nothing is substituted,
    # and the value still comes back reprinted because the rewrite parses and unparses it.
    rewrite_code_slots(sdfg, lambda text: rewrite_refs_to_element(text, {"unrelated": "scal_unrelated"}))

    value = nest.symbol_mapping["stride"]
    assert isinstance(value, sympy.Basic), f"the mapping came back as {type(value).__name__}: {value!r}"
    assert {str(sym) for sym in value.free_symbols} == {"rows", "cols"}, value
    assert int(value.subs({sympy.Symbol("rows"): 3, sympy.Symbol("cols"): 5})) == 15, value
    test_control_flow_only_gate_gets_a_copyin()


def _single_element_scratch_sdfg(nested: bool) -> dace.SDFG:
    """``tmp[0, 0] = alpha[0] * 2; beta[0] = tmp[0, 0] + 1`` through a ``(1, 1)`` transient, read in a nested SDFG if
    ``nested``."""
    sdfg = dace.SDFG(f"single_element_scratch_{nested}")
    sdfg.add_array("alpha", [1], dace.float64)
    sdfg.add_array("beta", [1], dace.float64)
    sdfg.add_transient("tmp", [1, 1], dace.float64)
    st = sdfg.add_state()
    tmp = st.add_access("tmp")
    t = st.add_tasklet("double", {"x"}, {"y"}, "y = x * 2.0")
    st.add_edge(st.add_read("alpha"), None, t, "x", dace.Memlet("alpha[0]"))
    st.add_edge(t, "y", tmp, None, dace.Memlet("tmp[0, 0]"))
    if nested:
        inner = dace.SDFG("inc")
        inner.add_array("s", [1, 1], dace.float64)
        inner.add_array("o", [1], dace.float64)
        ist = inner.add_state()
        it = ist.add_tasklet("inc", {"x"}, {"y"}, "y = x + 1.0")
        ist.add_edge(ist.add_read("s"), None, it, "x", dace.Memlet("s[0, 0]"))
        ist.add_edge(it, "y", ist.add_write("o"), None, dace.Memlet("o[0]"))
        consumer = st.add_nested_sdfg(inner, {"s"}, {"o"})
        st.add_edge(tmp, None, consumer, "s", dace.Memlet("tmp[0:1, 0:1]"))
        st.add_edge(consumer, "o", st.add_write("beta"), None, dace.Memlet("beta[0]"))
    else:
        consumer = st.add_tasklet("inc", {"x"}, {"y"}, "y = x + 1.0")
        st.add_edge(tmp, None, consumer, "x", dace.Memlet("tmp[0, 0]"))
        st.add_edge(consumer, "y", st.add_write("beta"), None, dace.Memlet("beta[0]"))
    return sdfg


def test_single_element_scratch_becomes_a_scalar():
    sdfg = _single_element_scratch_sdfg(nested=False)
    assert ConvertLengthOneArraysToScalars(single_element=True).apply_pass(sdfg, {}) >= {"tmp"}
    assert isinstance(sdfg.arrays["tmp"], dd.Scalar)
    sdfg.validate()
    assert _run(sdfg, 3.0) == 7.0


def test_single_element_scratch_a_nested_sdfg_reads_becomes_a_scalar_on_both_sides():
    sdfg = _single_element_scratch_sdfg(nested=True)
    assert ConvertLengthOneArraysToScalars(single_element=True).apply_pass(sdfg, {}) >= {"tmp"}
    assert isinstance(sdfg.arrays["tmp"], dd.Scalar)
    inner = next(n.sdfg for n in sdfg.start_block.nodes() if isinstance(n, dace.nodes.NestedSDFG))
    assert isinstance(inner.arrays["s"], dd.Scalar)
    sdfg.validate()
    assert _run(sdfg, 3.0) == 7.0


def test_a_nested_sdfg_fed_by_a_scalar_takes_a_scalar():
    """A callee's length-1 argument fed by a value that already is a transient ``Scalar`` becomes a ``Scalar`` too: the
    callee takes the value (or a reference it writes), never a pointer indexed at ``[0]``. The outer signature array
    ``beta`` keeps its shape."""
    sdfg = dace.SDFG("scalar_into_nest")
    sdfg.add_array("alpha", [1], dace.float64)
    sdfg.add_array("beta", [1], dace.float64)
    sdfg.add_scalar("val", dace.float64, transient=True)
    st = sdfg.add_state()
    seed = st.add_tasklet("seed", {"x"}, {"y"}, "y = 2.0 * x")
    st.add_edge(st.add_read("alpha"), None, seed, "x", dace.Memlet("alpha[0]"))
    val = st.add_access("val")
    st.add_edge(seed, "y", val, None, dace.Memlet("val"))
    inner = dace.SDFG("callee")
    inner.add_array("s", [1], dace.float64)
    inner.add_array("o", [1], dace.float64)
    ist = inner.add_state()
    it = ist.add_tasklet("inc", {"x"}, {"y"}, "y = x + 1.0")
    ist.add_edge(ist.add_read("s"), None, it, "x", dace.Memlet("s[0]"))
    ist.add_edge(it, "y", ist.add_write("o"), None, dace.Memlet("o[0]"))
    nest = st.add_nested_sdfg(inner, {"s"}, {"o"})
    st.add_edge(val, None, nest, "s", dace.Memlet("val"))
    st.add_edge(nest, "o", st.add_write("beta"), None, dace.Memlet("beta[0]"))

    ConvertLengthOneArraysToScalars().apply_pass(sdfg, {})
    assert isinstance(inner.arrays["s"], dd.Scalar), inner.arrays["s"]
    assert isinstance(inner.arrays["o"], dd.Array), inner.arrays["o"]
    assert isinstance(sdfg.arrays["beta"], dd.Array), sdfg.arrays["beta"]
    sdfg.validate()
    assert _run(sdfg, 3.0) == 7.0


def test_a_heap_length_one_array_becomes_a_stack_scalar():
    """A ``CPU_Heap`` transient must not become a heap scalar: that is a new/delete per allocation (warpx_field_gather)."""
    sdfg = _single_element_scratch_sdfg(nested=False)
    sdfg.arrays["tmp"].storage = dace.StorageType.CPU_Heap
    ConvertLengthOneArraysToScalars(single_element=True).apply_pass(sdfg, {})
    assert isinstance(sdfg.arrays["tmp"], dd.Scalar)
    assert sdfg.arrays["tmp"].storage == dace.StorageType.Default
    assert _run(sdfg, 3.0) == 7.0


# Reproducer: Length-one staging: a written signature array is copied in too; the copy-out stores the st... (abbd5b9325)
def test_a_conditionally_written_output_keeps_its_value_when_the_branch_is_skipped():
    """``if (x != x) y(1) = 0`` (dace-fortran's ieee_is_nan guard): the copy-out writes the staged scalar back on
    every path, so a write-only output needs the copy-in too, or a skipped branch stores an uninitialized value."""

    @dace.program
    def guard(x: dace.float64, y: dace.float64[1]):
        if x > 2.0:
            y[0] = 0.0

    sdfg = guard.to_sdfg(simplify=True)
    ConvertLengthOneArraysToScalars(preserve_abi=True).apply_pass(sdfg, {})
    sdfg.validate()
    for x, expected in ((1.0, 7.0), (3.0, 0.0)):
        y = np.array([7.0])
        sdfg(x=x, y=y)
        assert y[0] == expected


def test_a_kernel_local_buffer_tied_to_its_map_by_empty_memlets_becomes_a_scalar():
    """A length-1 transient inside a GPU map that MapFusion ties to the map's entry and exit by empty memlets is one
    value per thread, no kernel input or output: it becomes a Scalar (left an array, it was a host stack array passed
    to the kernel; SC40 HIP icon_velocity_tendencies: an illegal memory access)."""
    sdfg = dace.SDFG("kernel_local")
    sdfg.add_array("inp", [8], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("out", [8], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("tmp", [1], dace.float64, transient=True)
    st = sdfg.add_state()
    entry, exit_ = st.add_map("kernel", {"i": "0:8"}, schedule=dace.ScheduleType.GPU_Device)
    first = st.add_tasklet("first", {"x"}, {"y"}, "y = 2.0 * x")
    second = st.add_tasklet("second", {"x"}, {"y"}, "y = x + 1.0")
    tmp = st.add_access("tmp")
    st.add_memlet_path(st.add_read("inp"), entry, first, dst_conn="x", memlet=dace.Memlet("inp[i]"))
    st.add_nedge(entry, tmp, dace.Memlet())
    st.add_edge(first, "y", tmp, None, dace.Memlet("tmp[0]"))
    st.add_edge(tmp, None, second, "x", dace.Memlet("tmp[0]"))
    st.add_nedge(tmp, exit_, dace.Memlet())
    st.add_memlet_path(second, exit_, st.add_write("out"), src_conn="y", memlet=dace.Memlet("out[i]"))

    assert "tmp" in ConvertLengthOneArraysToScalars().apply_pass(sdfg, {})
    assert isinstance(sdfg.arrays["tmp"], dd.Scalar), sdfg.arrays["tmp"]


@pytest.mark.parametrize("may_alias", [False, True])
def test_a_device_array_that_may_alias_stays_an_array(may_alias: bool):
    """A device Scalar reaches a kernel as a restrict-qualified pointer: the conversion dropped ``may_alias``."""
    sdfg = dace.SDFG("device_cell")
    sdfg.add_transient("cell", [1], dace.int32, storage=dace.StorageType.GPU_Global, may_alias=may_alias)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("one", {}, {"o"}, "o = 1")
    state.add_edge(tasklet, "o", state.add_write("cell"), None, dace.Memlet("cell[0]"))

    ConvertLengthOneArraysToScalars().apply_pass(sdfg, {})

    assert isinstance(sdfg.arrays["cell"], dd.Array) == may_alias


def test_a_symbol_only_a_dropped_accessor_read_leaves_the_mapping_of_its_nest():
    """Reproducer (never remove): the nest kept mapping the symbol, which validation warns about (cloudsc_monolith)."""
    body = dace.SDFG("body")
    for name in ("i", "k"):
        body.add_symbol(name, dace.int64)
    body.add_array("a", [8], dace.float64)
    body.add_transient("t", [1, 1], dace.float64)
    state = body.add_state()
    double = state.add_tasklet("double", {"x"}, {"y"}, "y = x * 2.0")
    store = state.add_tasklet("store", {"x"}, {"y"}, "y = x + 1.0")
    scratch = state.add_access("t")
    state.add_edge(state.add_read("a"), None, double, "x", dace.Memlet("a[i]"))
    state.add_edge(double, "y", scratch, None, dace.Memlet("t[k, 0]"))
    state.add_edge(scratch, None, store, "x", dace.Memlet("t[k, 0]"))
    state.add_edge(store, "y", state.add_write("a"), None, dace.Memlet("a[i]"))
    sdfg = dace.SDFG("dropped_accessor")
    sdfg.add_array("a", [8], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("cells", {"i": "0:8", "k": "0:1"})
    nest = state.add_nested_sdfg(body, {"a"}, {"a"}, {"i": "i", "k": "k"})
    state.add_memlet_path(state.add_read("a"), entry, nest, dst_conn="a", memlet=dace.Memlet("a[0:8]"))
    state.add_memlet_path(nest, exit_node, state.add_write("a"), src_conn="a", memlet=dace.Memlet("a[0:8]"))

    ConvertLengthOneArraysToScalars(single_element=True).apply_pass(sdfg, {})

    assert isinstance(body.arrays["t"], dd.Scalar)
    assert set(nest.symbol_mapping) == {"i"}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sdfg.validate()


def program_that_returns_early(optional: bool) -> dace.SDFG:
    """``out[0] = 1; if c > 0: return; out[0] = 2``; with ``optional``, all of it only ``if c > 0``."""
    sdfg = dace.SDFG(f"returns_early_{optional}")
    sdfg.add_array("out", [1], dace.float64)
    sdfg.arrays["out"].optional = optional
    sdfg.add_symbol("c", dace.int64)

    def store(state: dace.SDFGState, value: float) -> None:
        tasklet = state.add_tasklet("store", {}, {"o"}, f"o = {value}")
        state.add_edge(tasklet, "o", state.add_write("out"), None, dace.Memlet("out[0]"))

    first = sdfg.add_state("first", is_start_block=True)
    branch = ConditionalBlock("branch")
    sdfg.add_node(branch)
    sdfg.add_edge(first, branch, dace.InterstateEdge())
    arm = ControlFlowRegion("arm", sdfg=sdfg)
    branch.add_branch(CodeBlock("c > 0"), arm)
    if optional:
        store(arm.add_state(is_start_block=True), 1.0)
    else:
        store(first, 1.0)
        arm.add_node(ReturnBlock("leave"), is_start_block=True)
        store(sdfg.add_state_after(branch), 2.0)
    sdfg.validate()
    return sdfg


# Reproducer (never remove): the copy back to a length-1 argument stood at the end only, so a return lost what the program
# had written (review of #2553, H2)
@pytest.mark.parametrize("c, expected", [(0, 2.0), (1, 1.0)])
def test_a_return_hands_back_a_staged_argument(c: int, expected: float):
    sdfg = program_that_returns_early(optional=False)
    ConvertLengthOneArraysToScalars(preserve_abi=True).apply_pass(sdfg, {})
    sdfg.validate()
    out = np.zeros(1)
    sdfg(out=out, c=c)
    assert out[0] == expected


# Reproducer (never remove): an optional length-1 argument was read at the start, ahead of the branch that asks whether it is
# there: None crashed the program (review of #2553, M2)
def test_an_optional_argument_is_not_staged():
    sdfg = program_that_returns_early(optional=True)
    ConvertLengthOneArraysToScalars(preserve_abi=True).apply_pass(sdfg, {})
    assert [block.label for block in sdfg.nodes()] == ["first", "branch"]


if __name__ == "__main__":
    test_a_return_hands_back_a_staged_argument(0, 2.0)
    test_a_return_hands_back_a_staged_argument(1, 1.0)
    test_an_optional_argument_is_not_staged()
    test_default_scalarizes_transient_length_one_array()
    test_default_skips_signature_arrays()
    test_interstate_accessor_is_stripped()
    test_interstate_accessor_of_a_single_element_array_is_stripped()
    for preserve_abi in (False, True):
        test_interstate_accessor_with_a_computed_index_is_stripped(preserve_abi)
    test_scalarize_keeps_overlapping_name_subscript()
    test_collapsed_memlet_preserves_dynamic()
    test_recursive_descends_into_nested_sdfg()
    test_stage_keeps_signature_arrays_and_adds_scalars()
    test_preserve_abi_leaves_the_signature_byte_identical()
    test_preserve_abi_stages_a_signature_scalar_into_a_length_one_array()
    test_stage_is_numerically_correct()
    test_stage_read_only_input_gets_copyin_not_copyout()
    test_forward_then_inverse_stays_correct()
    test_repeated_forward_is_idempotent_and_stays_correct()
    test_inverse_roundtrip_transient()
    test_opaque_length_one_array_is_not_scalarized()
    test_opaque_scalar_is_not_arrayized()
    test_passes_expose_property_options()
    test_filter_none_scalarizes_every_eligible()
    test_filter_set_restricts_to_listed_names()
    test_filter_with_unknown_name_does_nothing()
    test_filter_empty_set_converts_nothing_both_directions()
    test_filter_only_gates_root_level_nested_recursion_unaffected()
    test_filter_restricts_scalars_to_length_one_arrays()
    test_length_one_view_is_not_scalarized()
    test_length_one_view_source_is_not_scalarized()
    test_other_subset_of_scalarized_side_collapses()
    test_control_flow_only_gate_gets_a_copyin()
    test_control_flow_only_signature_scalar_gets_a_copyin()
    for inverse in (False, True):
        test_other_subset_of_untouched_side_survives(inverse)
    test_folded_zero_index_on_interstate_edge_is_stripped()
    test_arrayize_rewrites_interstate_edge_assignment()
    test_arrayize_rewrites_conditional_guard_after_branch_removal()
    test_staged_scalar_of_a_host_written_device_array_stays_on_the_host()
    test_staged_scalar_of_a_kernel_written_array_keeps_device_storage()
    test_a_rewritten_symbol_mapping_stays_symbolic()
    test_single_element_scratch_becomes_a_scalar()
    test_single_element_scratch_a_nested_sdfg_reads_becomes_a_scalar_on_both_sides()
    test_a_nested_sdfg_fed_by_a_scalar_takes_a_scalar()
    test_a_heap_length_one_array_becomes_a_stack_scalar()
    test_a_conditionally_written_output_keeps_its_value_when_the_branch_is_skipped()
    test_a_kernel_local_buffer_tied_to_its_map_by_empty_memlets_becomes_a_scalar()
    test_conditional_write_keeps_the_value_on_the_path_that_does_not_write()
    test_arrayized_conditional_write_keeps_the_value_on_the_path_that_does_not_write()
    for may_alias in (False, True):
        test_a_device_array_that_may_alias_stays_an_array(may_alias)
    test_a_symbol_only_a_dropped_accessor_read_leaves_the_mapping_of_its_nest()
