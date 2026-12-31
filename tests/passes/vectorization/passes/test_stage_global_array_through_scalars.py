# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for ``StageGlobalArrayThroughScalars``.

The pass rewrites ``Tasklet1 -> A(global) -> Tasklet2`` hops — where ``A`` is a
non-transient (global / argument) array access node that bridges a producer
tasklet and a consumer tasklet — so the producer→consumer value is staged
through fresh **transient scalars** instead of round-tripping through global
memory (which blocks vectorization / tiling).

Two rewrite shapes are exercised:

- **Case A** (``s1`` / ``s2`` PROVABLY DISJOINT): the ``T1 -> T2`` dependency
  through ``A`` is false. The producer writes a fresh scalar ``A1`` which is
  then stored to ``global[s1]``; the consumer reads ``global[s2]`` through a
  fresh scalar ``A2``.
- **Case B** (NOT provably disjoint — a real RMW): the value flows
  ``T1 -> A1 -> T2`` through one transient and is ALSO stored to ``global[s1]``
  via an assignment tasklet.

Refusal cases (intervening write to ``A``, ``wcr`` edges, transient ``A``,
multi-element hops) must leave the SDFG unchanged.

Every transformable case is checked both structurally (transient scalars
inserted, global store preserved) AND numerically: the original SDFG is
compiled + run as the reference, the pass is applied to a deep copy, that is
compiled + run, and the outputs are compared with ``numpy.allclose`` (the
e2e-numerical convention).

The pass module does not exist yet — the implementation agent creates it. Until
then this file raises an ``ImportError`` for the pass *only*; everything else
imports cleanly.
"""

import copy

import numpy
import pytest

import dace
from dace import data as dt
from dace.libraries.tileops.dispatch import detect_host_isa
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.stage_global_array_through_scalars import (
    StageGlobalArrayThroughScalars,
)
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim

#: Symbolic map size used by the no-pattern (``add_mapped_tasklet``) fixture.
N_SYM = dace.symbol("N")

#: Number of species in the cloudsc-style ``[i, j, 5]`` global arrays.
NSPECIES = 5

#: Tolerances for the value-preserving numerical equivalence check.
RTOL = 1e-12
ATOL = 1e-12


# Structural helpers
def _transient_scalars(sdfg: dace.SDFG):
    """Collect every transient scalar descriptor name in ``sdfg`` (recursively).

    :param sdfg: The SDFG to scan.
    :returns: A set of descriptor names that are transient scalars.
    """
    names = set()
    for sd in sdfg.all_sdfgs_recursive():
        for name, desc in sd.arrays.items():
            if isinstance(desc, dt.Scalar) and desc.transient:
                names.add(name)
    return names


def _global_write_edges(sdfg: dace.SDFG, array_name: str):
    """Collect every edge that writes the global array ``array_name``.

    A write edge is an in-edge of an access node whose ``data`` is
    ``array_name``. Recurses into nested SDFGs (the cloudsc pattern lives in
    body NSDFGs).

    :param sdfg: The SDFG to scan.
    :param array_name: The global array descriptor name.
    :returns: A list of ``(edge, state)`` tuples for every write.
    """
    writes = []
    for sd in sdfg.all_sdfgs_recursive():
        for state in sd.states():
            for node in state.data_nodes():
                if node.data != array_name:
                    continue
                writes.extend((edge, state) for edge in state.in_edges(node))
    return writes


def _count_tasklets(sdfg: dace.SDFG) -> int:
    """Count tasklets across the whole SDFG (recursively).

    :param sdfg: The SDFG to scan.
    :returns: The number of ``Tasklet`` nodes.
    """
    return sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet))


def _has_global_to_tasklet_edge(sdfg: dace.SDFG, array_name: str) -> bool:
    """Whether any access node of ``array_name`` feeds a tasklet directly.

    After the pass this must be ``False`` for the staged chains — the consumer
    reads a transient scalar, not the global node.

    :param sdfg: The SDFG to scan.
    :param array_name: The global array descriptor name.
    :returns: ``True`` iff a ``A(global) -> Tasklet`` edge survives.
    """
    for sd in sdfg.all_sdfgs_recursive():
        for state in sd.states():
            for node in state.data_nodes():
                if node.data != array_name:
                    continue
                for edge in state.out_edges(node):
                    if isinstance(edge.dst, dace.nodes.Tasklet):
                        return True
    return False


# Input SDFG builders (construction API)
def _build_single_global_array_chain(name: str, *, s1: str, s2: str, shape, strides) -> dace.SDFG:
    """Build ``T1 -> A(global) -> T2`` inside a single-iteration Map.

    The Map body holds only tasklets and access nodes (the no-NSDFG
    restriction the staging pass enforces). For ``s1 != s2`` the read
    subset is sourced from an outer ``A`` access node via the Map's
    entry; ``s1 == s2`` is RMW (the in-iteration write satisfies the
    read directly).

    :param name: SDFG name.
    :param s1: Subset string written by ``T1`` (e.g. ``"0"`` or ``"0, 0"``).
    :param s2: Subset string read by ``T2``.
    :param shape: Shape of the global array ``A``.
    :param strides: Strides for ``A``.
    :returns: The constructed SDFG.
    """
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", shape, dace.float64, strides=strides, transient=False)
    sdfg.add_array("src", (1,), dace.float64, transient=False)
    sdfg.add_array("dst", (1,), dace.float64, transient=False)
    state = sdfg.add_state("main", is_start_block=True)

    src = state.add_access("src")
    dst = state.add_access("dst")
    outer_a_in = state.add_access("A")
    outer_a_out = state.add_access("A")
    me, mx = state.add_map("stage_map", dict(_i="0:1"))
    bridge = state.add_access("A")
    t1 = state.add_tasklet("t1", {"_in"}, {"_out"}, "_out = _in + 1.0")
    t2 = state.add_tasklet("t2", {"_in"}, {"_out"}, "_out = _in * 2.0")

    state.add_memlet_path(src, me, t1, dst_conn="_in", memlet=dace.Memlet("src[0]"))
    state.add_edge(t1, "_out", bridge, None, dace.Memlet(f"A[{s1}]"))
    state.add_edge(bridge, None, t2, "_in", dace.Memlet(f"A[{s2}]"))
    state.add_memlet_path(t2, mx, dst, src_conn="_out", memlet=dace.Memlet("dst[0]"))
    # Always source the bridge from the outer-A-in side so the writes
    # to ``A[s1]`` are not aliased away by the codegen when ``s1 == s2``.
    # The full-array read keeps the inner bridge in sync with the outer
    # array on entry, the write at ``s1`` then takes effect via the
    # drain on exit.
    full = ",".join(f"0:{s}" for s in shape)
    state.add_memlet_path(outer_a_in, me, bridge, memlet=dace.Memlet(f"A[{full}]"))
    state.add_memlet_path(bridge, mx, outer_a_out, memlet=dace.Memlet(f"A[{full}]"))

    sdfg.validate()
    return sdfg


def _build_intervening_write_chain(name: str) -> dace.SDFG:
    """Build a Case-B-shaped chain that ALSO has a second write to ``A[0]``.

    A single state computes:

    - ``T1``: ``A[0] = src[0] + 1.0``
    - ``Tx``: ``A[0] = src[0] * 3.0``   (a SECOND, intervening write to ``A[0]``)
    - ``T2``: ``dst[0] = A[0] * 2.0``    (RMW: reads the same element)

    The two writes to the same global element ``A[0]`` mean the value the
    transient would carry is not the sole authority for ``A[0]`` — the pass must
    REFUSE this occurrence and leave the SDFG unchanged. The second write ``Tx``
    is sequenced after ``T1`` (``a1 -dep-> a2``) so the SDFG is well-formed.

    :param name: SDFG name.
    :returns: The constructed SDFG.
    """
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", (1,), dace.float64, transient=False)
    sdfg.add_array("src", (1,), dace.float64, transient=False)
    sdfg.add_array("dst", (1,), dace.float64, transient=False)
    state = sdfg.add_state("main", is_start_block=True)

    src = state.add_access("src")
    dst = state.add_access("dst")
    # Two access nodes for the SAME global array; both are written.
    a1 = state.add_access("A")
    a2 = state.add_access("A")

    t1 = state.add_tasklet("t1", {"_in"}, {"_out"}, "_out = _in + 1.0")
    tx = state.add_tasklet("tx", {"_in"}, {"_out"}, "_out = _in * 3.0")
    t2 = state.add_tasklet("t2", {"_in"}, {"_out"}, "_out = _in * 2.0")

    state.add_edge(src, None, t1, "_in", dace.memlet.Memlet("src[0]"))
    state.add_edge(src, None, tx, "_in", dace.memlet.Memlet("src[0]"))

    # First write, then an intervening second write to A[0], then the read.
    state.add_edge(t1, "_out", a1, None, dace.memlet.Memlet("A[0]"))
    # Sequence the second write after the first (write-after-write ordering).
    state.add_edge(a1, None, tx, None, dace.memlet.Memlet())
    state.add_edge(tx, "_out", a2, None, dace.memlet.Memlet("A[0]"))
    state.add_edge(a2, None, t2, "_in", dace.memlet.Memlet("A[0]"))

    state.add_edge(t2, "_out", dst, None, dace.memlet.Memlet("dst[0]"))

    sdfg.validate()
    return sdfg


def _build_transient_bridge_chain(name: str) -> dace.SDFG:
    """Build ``T1 -> A(TRANSIENT) -> T2`` — must be refused (A not global).

    The bridging array ``A`` is a transient. The pass only stages *global*
    arrays, so this occurrence must be left unchanged.

    :param name: SDFG name.
    :returns: The constructed SDFG.
    """
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", (1,), dace.float64, transient=True)
    sdfg.add_array("src", (1,), dace.float64, transient=False)
    sdfg.add_array("dst", (1,), dace.float64, transient=False)
    state = sdfg.add_state("main", is_start_block=True)

    src = state.add_access("src")
    dst = state.add_access("dst")
    a_node = state.add_access("A")

    t1 = state.add_tasklet("t1", {"_in"}, {"_out"}, "_out = _in + 1.0")
    t2 = state.add_tasklet("t2", {"_in"}, {"_out"}, "_out = _in * 2.0")

    state.add_edge(src, None, t1, "_in", dace.memlet.Memlet("src[0]"))
    state.add_edge(t1, "_out", a_node, None, dace.memlet.Memlet("A[0]"))
    state.add_edge(a_node, None, t2, "_in", dace.memlet.Memlet("A[0]"))
    state.add_edge(t2, "_out", dst, None, dace.memlet.Memlet("dst[0]"))

    sdfg.validate()
    return sdfg


def _build_wcr_chain(name: str) -> dace.SDFG:
    """Build a ``T1 -> A(global) -> T2`` chain whose store edge carries a wcr.

    Staging a reduction edge through a plain scalar copy would drop the
    accumulation, so the pass must refuse this occurrence.

    :param name: SDFG name.
    :returns: The constructed SDFG.
    """
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", (1,), dace.float64, transient=False)
    sdfg.add_array("src", (1,), dace.float64, transient=False)
    sdfg.add_array("dst", (1,), dace.float64, transient=False)
    state = sdfg.add_state("main", is_start_block=True)

    src = state.add_access("src")
    dst = state.add_access("dst")
    a_node = state.add_access("A")

    t1 = state.add_tasklet("t1", {"_in"}, {"_out"}, "_out = _in + 1.0")
    t2 = state.add_tasklet("t2", {"_in"}, {"_out"}, "_out = _in * 2.0")

    state.add_edge(src, None, t1, "_in", dace.memlet.Memlet("src[0]"))

    wcr_memlet = dace.memlet.Memlet("A[0]")
    wcr_memlet.wcr = "lambda a, b: a + b"
    state.add_edge(t1, "_out", a_node, None, wcr_memlet)
    state.add_edge(a_node, None, t2, "_in", dace.memlet.Memlet("A[0]"))
    state.add_edge(t2, "_out", dst, None, dace.memlet.Memlet("dst[0]"))

    sdfg.validate()
    return sdfg


# Numerical-equivalence runner
def _run_and_compare(build_fn, name: str, arrays, params):
    """Compile + run the original SDFG, then a pass-applied deep copy, compare.

    :param build_fn: Zero-arg builder returning a fresh input SDFG.
    :param name: Base SDFG name (suffixed for each variant's build dir).
    :param arrays: Mapping of array-arg name -> numpy array (deep-copied per run).
    :param params: Mapping of scalar/symbol arg name -> value.
    :returns: The pass-applied SDFG (for additional structural assertions).
    """
    ref = build_fn(name + "_ref")
    vec = build_fn(name + "_vec")
    StageGlobalArrayThroughScalars().apply_pass(vec, {})
    vec.validate()

    ref_arrays = {k: copy.deepcopy(v) for k, v in arrays.items()}
    vec_arrays = {k: copy.deepcopy(v) for k, v in arrays.items()}
    ref.compile()(**ref_arrays, **params)
    vec.compile()(**vec_arrays, **params)
    for key in arrays:
        numpy.testing.assert_allclose(
            vec_arrays[key],
            ref_arrays[key],
            rtol=RTOL,
            atol=ATOL,
            err_msg=f"{name}: array {key!r} diverged after staging",
        )
    return vec


def _run_and_compare_python(build_fn, name: str, arrays, params, python_ref):
    """Compile + run the pass-applied SDFG, then compare against a pure-Python reference.

    This is the StageGlobalArrayThroughScalars-only second arm of every
    fixture's correctness check: the pass-applied SDFG must produce the
    same output as a NumPy-only model of the kernel, NOT just the same
    output as its un-transformed twin. The SDFG-vs-SDFG check in
    :func:`_run_and_compare` catches "the pass changed the SDFG's
    output"; this check catches "the pass and the fixture are both
    consistently wrong".

    :param build_fn: Zero-arg builder returning a fresh input SDFG.
    :param name: Base SDFG name (suffixed for the build dir).
    :param arrays: Mapping of array-arg name -> numpy array.
    :param params: Mapping of scalar / symbol arg name -> value.
    :param python_ref: Callable ``(arrays_copy, params) -> arrays_copy``
        that mutates an array dict in place to the expected post-kernel
        state. The fixture's plain-Python model.
    """
    vec = build_fn(name + "_pyvec")
    StageGlobalArrayThroughScalars().apply_pass(vec, {})
    vec.validate()

    sdfg_arrays = {k: copy.deepcopy(v) for k, v in arrays.items()}
    vec.compile()(**sdfg_arrays, **params)

    expected = {k: copy.deepcopy(v) for k, v in arrays.items()}
    python_ref(expected, params)

    for key in arrays:
        numpy.testing.assert_allclose(
            sdfg_arrays[key],
            expected[key],
            rtol=RTOL,
            atol=ATOL,
            err_msg=f"{name}: array {key!r} drifted from the pure-Python reference",
        )


# Case A — provably disjoint subsets
def test_disjoint_constant_dim_is_case_a_structure():
    """A 1-D global array written at ``A[0]`` and read at ``A[1]`` is a Case-A
    occurrence: the pass inserts TWO transient scalars and the global array
    keeps its store but loses the direct ``A -> T2`` feed."""
    sdfg = _build_single_global_array_chain("stage_disjoint_struct", s1="0", s2="1", shape=(4,), strides=(1,))
    n_before = len(_transient_scalars(sdfg))
    applied = StageGlobalArrayThroughScalars().apply_pass(sdfg, {})
    sdfg.validate()

    assert applied, "expected the disjoint chain to be staged"
    # Case A introduces two fresh transient scalars (A1 store-staging, A2 load).
    assert len(_transient_scalars(sdfg)) >= n_before + 2, "Case A must add two transient scalars"
    # The real global store survives.
    assert _global_write_edges(sdfg, "A"), "global store to A must be preserved"
    # The consumer no longer reads the global node directly.
    assert not _has_global_to_tasklet_edge(sdfg, "A"), "T2 must read a transient, not the global node"


def _python_ref_single_global_array_chain(s1, s2):
    """Build the pure-Python model of :func:`_build_single_global_array_chain`.

    The fixture's kernel:
        A[s1] = src[0] + 1.0
        dst[0] = A[s2] * 2.0  # reads the post-write A at s2 when s1 == s2

    Returns a closure mutating its first argument's ``A`` / ``dst`` in place.
    """

    def _ref(arrays, params):
        A = arrays["A"]
        src = arrays["src"]
        dst = arrays["dst"]
        # Honour single-element subset semantics: ``s1`` / ``s2`` are
        # whitespace-tolerant comma-separated index expressions.
        idx1 = tuple(int(t.strip()) for t in s1.split(","))
        idx2 = tuple(int(t.strip()) for t in s2.split(","))
        A[idx1] = src[0] + 1.0
        dst[0] = A[idx2] * 2.0

    return _ref


def test_disjoint_constant_dim_is_case_a_numerics():
    """Case-A staging is value-preserving for the disjoint 1-D kernel."""
    rng = numpy.random.default_rng(seed=0)
    arrays = {
        "A": rng.random(4),
        "src": rng.random(1),
        "dst": numpy.zeros(1),
    }
    _run_and_compare(
        lambda nm: _build_single_global_array_chain(nm, s1="0", s2="1", shape=(4,), strides=(1,)),
        "stage_disjoint_num",
        arrays,
        {},
    )
    _run_and_compare_python(
        lambda nm: _build_single_global_array_chain(nm, s1="0", s2="1", shape=(4,), strides=(1,)),
        "stage_disjoint_num",
        arrays,
        {},
        _python_ref_single_global_array_chain("0", "1"),
    )


def test_disjoint_multidim_offsets_is_case_a_numerics():
    """Two disjoint constant offsets on a 2-D ``[NSPECIES, NSPECIES]`` global
    array (``A[1, 0]`` write, ``A[3, 0]`` read) stage as Case A and stay
    numerically equivalent."""
    rng = numpy.random.default_rng(seed=1)
    arrays = {
        "A": rng.random((NSPECIES, NSPECIES)),
        "src": rng.random(1),
        "dst": numpy.zeros(1),
    }
    _run_and_compare(
        lambda nm: _build_single_global_array_chain(
            nm, s1="1, 0", s2="3, 0", shape=(NSPECIES, NSPECIES), strides=(NSPECIES, 1)
        ),
        "stage_disjoint_offset",
        arrays,
        {},
    )
    _run_and_compare_python(
        lambda nm: _build_single_global_array_chain(
            nm, s1="1, 0", s2="3, 0", shape=(NSPECIES, NSPECIES), strides=(NSPECIES, 1)
        ),
        "stage_disjoint_offset",
        arrays,
        {},
        _python_ref_single_global_array_chain("1, 0", "3, 0"),
    )


# Case B — not provably disjoint (RMW)
def test_identical_subset_is_case_b_structure():
    """A global element written and then read at the SAME subset ``A[0]`` is a
    Case-B RMW: the pass inserts ONE transient scalar that serves both producer
    and consumer, drains to the global through the enclosing ``MapExit`` chain
    (no extra assignment tasklet needed), and the consumer no longer reads
    the global node directly."""
    sdfg = _build_single_global_array_chain("stage_rmw_struct", s1="0", s2="0", shape=(1,), strides=(1,))
    n_scalars_before = len(_transient_scalars(sdfg))
    applied = StageGlobalArrayThroughScalars().apply_pass(sdfg, {})
    sdfg.validate()

    assert applied, "expected the RMW chain to be staged"
    # Case B introduces one fresh transient scalar (shared by producer / consumer).
    assert len(_transient_scalars(sdfg)) >= n_scalars_before + 1, "Case B must add a transient scalar"
    # The global array still receives the stored value via the MapExit drain.
    assert _global_write_edges(sdfg, "A"), "global store to A must be preserved"
    # The consumer reads the transient, not the global node.
    assert not _has_global_to_tasklet_edge(sdfg, "A"), "T2 must read the transient, not the global node"


def test_identical_subset_is_case_b_numerics():
    """Case-B (RMW) staging is value-preserving for the same-element kernel."""
    rng = numpy.random.default_rng(seed=2)
    arrays = {
        "A": rng.random(1),
        "src": rng.random(1),
        "dst": numpy.zeros(1),
    }
    _run_and_compare(
        lambda nm: _build_single_global_array_chain(nm, s1="0", s2="0", shape=(1,), strides=(1,)),
        "stage_rmw_num",
        arrays,
        {},
    )
    _run_and_compare_python(
        lambda nm: _build_single_global_array_chain(nm, s1="0", s2="0", shape=(1,), strides=(1,)),
        "stage_rmw_num",
        arrays,
        {},
        _python_ref_single_global_array_chain("0", "0"),
    )


def test_overlapping_multidim_subset_is_case_b_numerics():
    """A 2-D same-element read/write (``A[2, 0]`` write, ``A[2, 0]`` read —
    proven overlap, the conservative non-disjoint path) stays value-preserving
    under Case-B staging."""
    rng = numpy.random.default_rng(seed=3)
    arrays = {
        "A": rng.random((NSPECIES, NSPECIES)),
        "src": rng.random(1),
        "dst": numpy.zeros(1),
    }
    _run_and_compare(
        lambda nm: _build_single_global_array_chain(
            nm, s1="2, 0", s2="2, 0", shape=(NSPECIES, NSPECIES), strides=(NSPECIES, 1)
        ),
        "stage_rmw_2d",
        arrays,
        {},
    )
    _run_and_compare_python(
        lambda nm: _build_single_global_array_chain(
            nm, s1="2, 0", s2="2, 0", shape=(NSPECIES, NSPECIES), strides=(NSPECIES, 1)
        ),
        "stage_rmw_2d",
        arrays,
        {},
        _python_ref_single_global_array_chain("2, 0", "2, 0"),
    )


# Multi-dim global array (zqx[i, j, 4]-style)
def test_multidim_global_disjoint_species_numerics():
    """A 3-D ``[NSPECIES, NSPECIES, NSPECIES]`` (zqx-style) global array written
    at species 4 and read at species 2 along the last dim is disjoint (Case A)
    and value-preserving; the staged transient scalars are present."""
    rng = numpy.random.default_rng(seed=4)
    arrays = {
        "A": rng.random((NSPECIES, NSPECIES, NSPECIES)),
        "src": rng.random(1),
        "dst": numpy.zeros(1),
    }
    vec = _run_and_compare(
        lambda nm: _build_single_global_array_chain(
            nm,
            s1="1, 1, 4",
            s2="1, 1, 2",
            shape=(NSPECIES, NSPECIES, NSPECIES),
            strides=(NSPECIES * NSPECIES, NSPECIES, 1),
        ),
        "stage_multidim",
        arrays,
        {},
    )
    # Two transient scalars for the disjoint species hop.
    assert len(_transient_scalars(vec)) >= 2, "multi-dim disjoint hop must stage through two scalars"
    _run_and_compare_python(
        lambda nm: _build_single_global_array_chain(
            nm,
            s1="1, 1, 4",
            s2="1, 1, 2",
            shape=(NSPECIES, NSPECIES, NSPECIES),
            strides=(NSPECIES * NSPECIES, NSPECIES, 1),
        ),
        "stage_multidim",
        arrays,
        {},
        _python_ref_single_global_array_chain("1, 1, 4", "1, 1, 2"),
    )


# Refusal / skip cases — SDFG must be unchanged
def test_intervening_global_write_is_refused():
    """A second write to the same global element ``A[0]`` on the chain violates
    the Case-B no-other-write invariant; the pass must refuse (no-op)."""
    sdfg = _build_intervening_write_chain("stage_intervening")
    before = sdfg.to_json()
    applied = StageGlobalArrayThroughScalars().apply_pass(sdfg, {})
    sdfg.validate()
    assert not applied, "intervening-write chain must be refused"
    assert sdfg.to_json() == before, "refused SDFG must be unchanged"


def test_transient_bridge_is_refused():
    """A transient bridging array is not a global; the pass must leave it."""
    sdfg = _build_transient_bridge_chain("stage_transient_bridge")
    before = sdfg.to_json()
    applied = StageGlobalArrayThroughScalars().apply_pass(sdfg, {})
    sdfg.validate()
    assert not applied, "transient-bridge chain must be refused"
    assert sdfg.to_json() == before, "refused SDFG must be unchanged"


def test_wcr_store_edge_is_refused():
    """A wcr (reduction) store edge must not be staged (would drop the
    accumulation); the pass must leave the SDFG unchanged."""
    sdfg = _build_wcr_chain("stage_wcr")
    before = sdfg.to_json()
    applied = StageGlobalArrayThroughScalars().apply_pass(sdfg, {})
    sdfg.validate()
    assert not applied, "wcr store edge must be refused"
    assert sdfg.to_json() == before, "refused SDFG must be unchanged"


def test_no_pattern_is_noop():
    """A kernel with no ``T1 -> A(global) -> T2`` hop is a no-op."""
    sdfg = dace.SDFG("stage_nopattern")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("src", (N_SYM,), dace.float64)
    sdfg.add_array("dst", (N_SYM,), dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    t, _, _ = state.add_mapped_tasklet(
        "m",
        {"i": "0:N:1"},
        inputs={"_in": dace.memlet.Memlet("src[i]")},
        code="_out = _in * 2.0",
        outputs={"_out": dace.memlet.Memlet("dst[i]")},
        external_edges=True,
    )
    sdfg.validate()
    before = sdfg.to_json()
    applied = StageGlobalArrayThroughScalars().apply_pass(sdfg, {})
    assert not applied, "no-pattern SDFG must be a no-op"
    assert sdfg.to_json() == before, "no-op SDFG must be unchanged"


# Idempotency
def test_pass_is_idempotent_case_a():
    """A second application of the pass on the already-staged Case-A kernel is
    a no-op (the global node no longer bridges two tasklets)."""
    sdfg = _build_single_global_array_chain("stage_idem", s1="0", s2="1", shape=(4,), strides=(1,))
    first = StageGlobalArrayThroughScalars().apply_pass(sdfg, {})
    sdfg.validate()
    assert first, "first application should stage the chain"
    second = StageGlobalArrayThroughScalars().apply_pass(sdfg, {})
    assert not second, "second application must be a no-op"


def _rmw_chain_in_map_sdfg(name: str, n: int, k: int) -> dace.SDFG:
    """``A[i] = B[i] + 1`` then ``A[i] += C[i, j]`` for each ``j``, every hop bridging through a
    fresh GLOBAL ``A`` access node inside one Map body (all at the same element).

    Each hop is a stageable bridge, but only the last holds ``A[i]``'s final value; the pass must
    drain that one alone. Draining every hop makes them unordered writers of one element, and
    last-writer-wins silently truncates the accumulation.
    """
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", (n,), dace.float64)
    sdfg.add_array("B", (n,), dace.float64)
    sdfg.add_array("C", (n, k), dace.float64)
    state = sdfg.add_state("main", is_start_block=True)

    entry, exit_node = state.add_map("m", {"i": f"0:{n}"})
    for arr in ("B", "C"):
        state.add_edge(state.add_access(arr), None, entry, f"IN_{arr}", dace.Memlet.from_array(arr, sdfg.arrays[arr]))
        entry.add_in_connector(f"IN_{arr}")
        entry.add_out_connector(f"OUT_{arr}", force=True)

    seed = state.add_tasklet("seed", {"_in"}, {"_out"}, "_out = _in + 1.0")
    state.add_edge(entry, "OUT_B", seed, "_in", dace.Memlet("B[i]"))
    prev = state.add_access("A")
    state.add_edge(seed, "_out", prev, None, dace.Memlet("A[i]"))

    for j in range(k):
        acc = state.add_tasklet(f"acc{j}", {"_in1", "_in2"}, {"_out"}, "_out = _in1 + _in2")
        state.add_edge(prev, None, acc, "_in1", dace.Memlet("A[i]"))
        state.add_edge(entry, "OUT_C", acc, "_in2", dace.Memlet(f"C[i, {j}]"))
        nxt = state.add_access("A")
        state.add_edge(acc, "_out", nxt, None, dace.Memlet("A[i]"))
        prev = nxt

    state.add_edge(prev, None, exit_node, "IN_A", dace.Memlet("A[i]"))
    exit_node.add_in_connector("IN_A")
    exit_node.add_out_connector("OUT_A", force=True)
    state.add_edge(exit_node, "OUT_A", state.add_access("A"), None, dace.Memlet.from_array("A", sdfg.arrays["A"]))
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("k", [1, 3])
def test_rmw_chain_in_map_body_drains_only_the_final_hop(k: int):
    """Staging an in-Map RMW chain keeps the whole accumulation (drain-path counterpart of the
    cloudsc_four out-connector chain)."""
    n = 16
    rng = numpy.random.default_rng(3)
    B = rng.random(n)
    C = rng.random((n, k))
    expected = B + 1.0 + C.sum(axis=1)

    ref = _rmw_chain_in_map_sdfg(f"rmw_chain_ref_{k}", n, k)
    a_ref = numpy.zeros(n)
    ref.compile()(A=a_ref, B=B, C=C)
    numpy.testing.assert_allclose(a_ref, expected, rtol=RTOL, atol=ATOL)

    staged = _rmw_chain_in_map_sdfg(f"rmw_chain_staged_{k}", n, k)
    assert StageGlobalArrayThroughScalars().apply_pass(staged, {}), "the chain hosts stageable hops"
    staged.validate()
    a_vec = numpy.zeros(n)
    staged.compile()(A=a_vec, B=B, C=C)
    numpy.testing.assert_allclose(a_vec, a_ref, rtol=RTOL, atol=ATOL, err_msg="staging dropped part of the RMW chain")


def nested_map_bridge_sdfg(name: str, n: int) -> dace.SDFG:
    """``A[i] = B[i] + 1`` then ``D[i] = A[i] * 2`` through a GLOBAL ``A`` node, inside a map over ``i`` that an outer
    one-iteration map encloses: the old ``A`` drain crosses both exits (the anti-dependence prologue of s1244)."""
    sdfg = dace.SDFG(name)
    for arr in "ABD":
        sdfg.add_array(arr, (n,), dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    outer_entry, outer_exit = state.add_map("outer", {"o": "0:1"})
    inner_entry, inner_exit = state.add_map("inner", {"i": f"0:{n}"})
    b_in = state.add_access("B")
    state.add_edge(b_in, None, outer_entry, "IN_B", dace.Memlet(f"B[0:{n}]"))
    state.add_edge(outer_entry, "OUT_B", inner_entry, "IN_B", dace.Memlet(f"B[0:{n}]"))
    for node in (outer_entry, inner_entry):
        node.add_in_connector("IN_B")
        node.add_out_connector("OUT_B")
    seed = state.add_tasklet("seed", {"_in"}, {"_out"}, "_out = _in + 1.0")
    state.add_edge(inner_entry, "OUT_B", seed, "_in", dace.Memlet("B[i]"))
    bridge = state.add_access("A")
    state.add_edge(seed, "_out", bridge, None, dace.Memlet("A[i]"))
    twice = state.add_tasklet("twice", {"_in"}, {"_out"}, "_out = _in * 2.0")
    state.add_edge(bridge, None, twice, "_in", dace.Memlet("A[i]"))
    for arr, src, conn in (("A", bridge, None), ("D", twice, "_out")):
        state.add_edge(src, conn, inner_exit, f"IN_{arr}", dace.Memlet(f"{arr}[i]"))
        state.add_edge(inner_exit, f"OUT_{arr}", outer_exit, f"IN_{arr}", dace.Memlet(f"{arr}[0:{n}]"))
        state.add_edge(outer_exit, f"OUT_{arr}", state.add_access(arr), None, dace.Memlet(f"{arr}[0:{n}]"))
        for node in (inner_exit, outer_exit):
            node.add_in_connector(f"IN_{arr}")
            node.add_out_connector(f"OUT_{arr}")
    sdfg.validate()
    return sdfg


def test_a_bridge_drained_through_nested_maps_leaves_no_stale_path():
    """Restaging a bridge whose drain crosses two map exits removes the old path through BOTH, not the inner hop
    alone: the outer exit kept a dangling ``IN_`` connector and a stale write of ``A``."""
    n = 8
    B = numpy.arange(n, dtype=numpy.float64)
    staged = nested_map_bridge_sdfg("nested_map_bridge_staged", n)
    assert StageGlobalArrayThroughScalars().apply_pass(staged, {}), "the bridge is stageable"
    staged.validate()
    A, D = numpy.zeros(n), numpy.zeros(n)
    staged(A=A, B=B, D=D)
    numpy.testing.assert_allclose(A, B + 1.0, rtol=RTOL, atol=ATOL)
    numpy.testing.assert_allclose(D, 2.0 * (B + 1.0), rtol=RTOL, atol=ATOL)


# The cloudsc-pattern (zqlhs / zsolqb reuse) tests live separately in
# ``test_stage_global_array_cloudsc.py``.


def _bridge_copied_to_a_scalar() -> dace.SDFG:
    """``A[i] = b[i] + 1``, then a tasklet and a copy into the scalar ``s`` both read ``A[i]`` off the same node."""
    sdfg = dace.SDFG("bridge_copied_to_a_scalar")
    for name in "AbCD":
        sdfg.add_array(name, [8], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", {"i": "0:8"})
    write = state.add_tasklet("write", {"x"}, {"y"}, "y = x + 1")
    read = state.add_tasklet("read", {"x"}, {"y"}, "y = x * 2")
    use = state.add_tasklet("use", {"x"}, {"y"}, "y = x * 3")
    bridge, scalar = state.add_access("A"), state.add_access("s")
    state.add_memlet_path(state.add_read("b"), entry, write, dst_conn="x", memlet=dace.Memlet("b[i]"))
    state.add_edge(write, "y", bridge, None, dace.Memlet("A[i]"))
    state.add_edge(bridge, None, read, "x", dace.Memlet("A[i]"))
    state.add_edge(bridge, None, scalar, None, dace.Memlet("A[i]"))
    state.add_edge(scalar, None, use, "x", dace.Memlet("s[0]"))
    state.add_memlet_path(read, exit_node, state.add_write("C"), src_conn="y", memlet=dace.Memlet("C[i]"))
    state.add_memlet_path(use, exit_node, state.add_write("D"), src_conn="y", memlet=dace.Memlet("D[i]"))
    state.add_memlet_path(bridge, exit_node, state.add_write("A"), memlet=dace.Memlet("A[i]"))
    return sdfg


def test_a_copy_out_of_the_bridge_reads_the_staged_value():
    """The write moves to a scalar, so a copy left on the bridge would read ``A`` before the write reached it
    (CloudSC ``ztp1``, whose copies into index scalars read the temperature of the previous step)."""
    sdfg = _bridge_copied_to_a_scalar()
    assert StageGlobalArrayThroughScalars().apply_pass(sdfg, {})
    sdfg.validate()
    b = numpy.arange(8, dtype=numpy.float64)
    A, C, D = numpy.zeros(8), numpy.zeros(8), numpy.zeros(8)
    sdfg(A=A, b=b, C=C, D=D)
    assert numpy.array_equal(A, b + 1)
    assert numpy.array_equal(C, 2 * (b + 1))
    assert numpy.array_equal(D, 3 * (b + 1))


def read_again_behind_an_order_tasklet(between: bool) -> dace.SDFG:
    """``A[i] = b[i] + 1; C[i] = 2 A[i]; D[i] = 3 A[i]``, the second read off a node of its own, which only an empty
    tasklet holds behind the first. With ``between``, ``A[i] = A[i] + 5`` comes before that second read."""
    sdfg = dace.SDFG(f"read_again_behind_an_order_tasklet_{between}")
    for name in "AbCD":
        sdfg.add_array(name, [8], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", {"i": "0:8"})
    write = state.add_tasklet("write", {"x"}, {"y"}, "y = x + 1")
    first = state.add_tasklet("first", {"x"}, {"y"}, "y = x * 2")
    order = state.add_tasklet("A_order", {}, {}, "")
    second = state.add_tasklet("second", {"x"}, {"y"}, "y = x * 3")
    bridge, again, scalar = state.add_access("A"), state.add_access("A"), state.add_access("s")
    state.add_memlet_path(state.add_read("b"), entry, write, dst_conn="x", memlet=dace.Memlet("b[i]"))
    state.add_edge(write, "y", bridge, None, dace.Memlet("A[i]"))
    state.add_edge(bridge, None, first, "x", dace.Memlet("A[i]"))
    state.add_nedge(first, order, dace.Memlet())
    state.add_nedge(order, again, dace.Memlet())
    state.add_edge(again, None, scalar, None, dace.Memlet("A[i]"))
    state.add_edge(scalar, None, second, "x", dace.Memlet("s[0]"))
    last = bridge
    if between:
        add = state.add_tasklet("add", {"x"}, {"y"}, "y = x + 5")
        last = state.add_access("A")
        state.add_edge(bridge, None, add, "x", dace.Memlet("A[i]"))
        state.add_edge(add, "y", last, None, dace.Memlet("A[i]"))
        state.add_nedge(first, add, dace.Memlet())
        state.add_nedge(last, order, dace.Memlet())
    state.add_memlet_path(first, exit_node, state.add_write("C"), src_conn="y", memlet=dace.Memlet("C[i]"))
    state.add_memlet_path(second, exit_node, state.add_write("D"), src_conn="y", memlet=dace.Memlet("D[i]"))
    state.add_memlet_path(last, exit_node, state.add_write("A"), memlet=dace.Memlet("A[i]"))
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("between", [False, True])
def test_a_read_off_a_later_node_of_its_own_reads_the_staged_value(between: bool):
    """Reproducer (12-25): CloudSC reads ``ztp1`` again behind an empty tasklet. The staged write reaches the array at
    the end of the body, so that read got the temperature from before the update."""
    sdfg = read_again_behind_an_order_tasklet(between)
    assert StageGlobalArrayThroughScalars().apply_pass(sdfg, {})
    sdfg.validate()
    b = numpy.arange(8, dtype=numpy.float64)
    A, C, D = numpy.zeros(8), numpy.zeros(8), numpy.zeros(8)
    sdfg(A=A, b=b, C=C, D=D)
    final = b + 6 if between else b + 1
    assert numpy.array_equal(A, final)
    assert numpy.array_equal(C, 2 * (b + 1))
    assert numpy.array_equal(D, 3 * final)


def read_behind_a_write(case: str) -> dace.SDFG:
    """``A[i] = b[i] + 1; C[i] = 2 A[i]; D[i] = 3 A[i]``, where only the tasklet of ``D`` is held behind an earlier one.

    ``later_node``: it reads off an access node of its own, that nothing comes before. ``rewritten``: it reads off the
    node ``A[i] = b[i] + 1`` writes and is held behind ``A[i] = A[i] + 5``."""
    sdfg = dace.SDFG(f"read_behind_a_write_{case}")
    for name in "AbCD":
        sdfg.add_array(name, [8], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", {"i": "0:8"})
    write = state.add_tasklet("write", {"x"}, {"y"}, "y = x + 1")
    first = state.add_tasklet("first", {"x"}, {"y"}, "y = x * 2")
    second = state.add_tasklet("second", {"x"}, {"y"}, "y = x * 3")
    bridge = last = state.add_access("A")
    state.add_memlet_path(state.add_read("b"), entry, write, dst_conn="x", memlet=dace.Memlet("b[i]"))
    state.add_edge(write, "y", bridge, None, dace.Memlet("A[i]"))
    state.add_edge(bridge, None, first, "x", dace.Memlet("A[i]"))
    if case == "later_node":
        again = state.add_access("A")
        state.add_nedge(entry, again, dace.Memlet())
        state.add_edge(again, None, second, "x", dace.Memlet("A[i]"))
        state.add_nedge(first, second, dace.Memlet())
    else:
        add = state.add_tasklet("add", {"x"}, {"y"}, "y = x + 5")
        last = state.add_access("A")
        state.add_edge(bridge, None, add, "x", dace.Memlet("A[i]"))
        state.add_edge(add, "y", last, None, dace.Memlet("A[i]"))
        state.add_nedge(first, add, dace.Memlet())
        state.add_edge(bridge, None, second, "x", dace.Memlet("A[i]"))
        state.add_nedge(last, second, dace.Memlet())
    state.add_memlet_path(first, exit_node, state.add_write("C"), src_conn="y", memlet=dace.Memlet("C[i]"))
    state.add_memlet_path(second, exit_node, state.add_write("D"), src_conn="y", memlet=dace.Memlet("D[i]"))
    state.add_memlet_path(last, exit_node, state.add_write("A"), memlet=dace.Memlet("A[i]"))
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("case, added", [("later_node", 1), ("rewritten", 6)])
def test_a_tasklet_held_behind_a_write_reads_what_it_wrote(case: str, added: int):
    """Reproducer (12-25): vectorized cloudsc_sedimentation compares ``zqxn`` in a tasklet that only an ordering edge
    holds behind the write, and got the value from before the update."""
    sdfg = read_behind_a_write(case)
    staged = StageGlobalArrayThroughScalars().apply_pass(sdfg, {})
    sdfg.validate()
    (state,) = sdfg.states()
    (second,) = (n for n in state.nodes() if isinstance(n, dace.nodes.Tasklet) and n.label == "second")
    (read,) = (e for e in state.in_edges(second) if not e.data.is_empty())
    assert (read.src.data == "A") == (staged is None), "a staged write reaches the array at the end of the body"
    b = numpy.arange(8, dtype=numpy.float64)
    A, C, D = numpy.zeros(8), numpy.zeros(8), numpy.zeros(8)
    sdfg(A=A, b=b, C=C, D=D)
    assert numpy.array_equal(A, b + added)
    assert numpy.array_equal(C, 2 * (b + 1))
    assert numpy.array_equal(D, 3 * (b + added))


def write_then(access: str) -> dace.SDFG:
    """``A[i] = b[i] + 1; C[i] = 2 A[i]`` and after that, for ``j = k`` with ``k`` a symbol, one more access of ``A``:
    ``write``: ``A[j] = 7``; ``add``: ``A[i] += 7``; ``read``: ``D[i] = 3 A[j]``; ``read_beside_write``: ``A[i + 8] = 7``
    and off the same node ``D[i] = 3 A[i]``."""
    sdfg = dace.SDFG(f"write_then_{access}")
    for name in "bCD":
        sdfg.add_array(name, [8], dace.float64)
    sdfg.add_array("A", [16], dace.float64)
    sdfg.add_symbol("k", dace.int64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", {"i": "0:8"})
    write = state.add_tasklet("write", {"x"}, {"y"}, "y = x + 1")
    first = state.add_tasklet("first", {"x"}, {"y"}, "y = x * 2")
    bridge, again = state.add_access("A"), state.add_access("A")
    state.add_memlet_path(state.add_read("b"), entry, write, dst_conn="x", memlet=dace.Memlet("b[i]"))
    state.add_edge(write, "y", bridge, None, dace.Memlet("A[i]"))
    state.add_edge(bridge, None, first, "x", dace.Memlet("A[i]"))
    state.add_memlet_path(first, exit_node, state.add_write("C"), src_conn="y", memlet=dace.Memlet("C[i]"))
    out = state.add_write("A")
    if access != "read":
        store = state.add_tasklet("store", {}, {"y"}, "y = 7.0")
        state.add_nedge(first, store, dace.Memlet())
        stored = {"write": "A[k]", "add": "A[i]", "read_beside_write": "A[i + 8]"}[access]
        wcr = "lambda a, b: a + b" if access == "add" else None
        state.add_edge(store, "y", again, None, dace.Memlet(stored, wcr=wcr))
        state.add_memlet_path(again, exit_node, out, memlet=dace.Memlet(stored))
    else:
        state.add_nedge(first, again, dace.Memlet())
        state.add_memlet_path(bridge, exit_node, out, memlet=dace.Memlet("A[i]"))
    if access.startswith("read"):
        second = state.add_tasklet("second", {"x"}, {"y"}, "y = x * 3")
        state.add_edge(again, None, second, "x", dace.Memlet("A[k]" if access == "read" else "A[i]"))
        state.add_memlet_path(second, exit_node, state.add_write("D"), src_conn="y", memlet=dace.Memlet("D[i]"))
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("access", ["write", "add", "read", "read_beside_write"])
def test_a_container_the_scalar_cannot_serve_stays_in_memory(access: str):
    """The staged store comes at the end of the body: it would overwrite a later write that may hit the element, an
    addition would miss the value, and a read that may name the element otherwise would get the old one."""
    sdfg = write_then(access)
    assert StageGlobalArrayThroughScalars().apply_pass(sdfg, {}) is None
    assert not _transient_scalars(sdfg)


@pytest.mark.parametrize("through_exit", [False, True])
def test_an_addition_behind_a_write_of_the_same_body_vectorizes(through_exit: bool):
    """Reproducer (12-25): ``A[i] = b[i] + 1; C[i] = 2 A[i]; A[i] += 7``. The addition read ``A`` back from a node
    outside of the map, which was no valid graph, or through the map entry, where nothing orders it with the write."""
    sdfg = write_then("add")
    if through_exit:
        (state,) = sdfg.states()
        store = next(n for n in state.nodes() if isinstance(n, dace.nodes.Tasklet) and n.label == "store")
        (inner,) = state.out_edges(store)
        (outer,) = state.out_edges(inner.dst)
        state.add_edge(store, "y", outer.dst, outer.dst_conn, copy.deepcopy(inner.data))
        state.remove_node(inner.dst)
        state.out_edges(outer.dst)[0].data.wcr = inner.data.wcr
        sdfg.validate()
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=detect_host_isa(), validate=True)).apply_pass(sdfg, {})
    A, b, C, D = numpy.full(16, 100.0), numpy.arange(8, dtype=numpy.float64), numpy.zeros(8), numpy.zeros(8)
    sdfg(A=A, b=b, C=C, D=D, k=0)
    assert numpy.array_equal(A[:8], b + 8)
    assert numpy.array_equal(C, 2 * (b + 1))


def test_a_later_write_of_the_same_element_is_the_one_that_reaches_the_array():
    """``A[i] = b[i] + 1; C[i] = 2 A[i]; A[i] = 7``, the second write behind the read by an ordering edge alone."""
    sdfg = write_then("write")
    (state,) = sdfg.states()
    for edge in state.edges():
        if edge.data.data == "A" and "k" in edge.data.free_symbols:
            edge.data.subset.replace({"k": dace.symbolic.pystr_to_symbolic("i")})
    sdfg.remove_symbol("k")
    sdfg.validate()
    assert StageGlobalArrayThroughScalars().apply_pass(sdfg, {})
    sdfg.validate()
    A, b, C, D = numpy.zeros(16), numpy.arange(8, dtype=numpy.float64), numpy.zeros(8), numpy.zeros(8)
    sdfg(A=A, b=b, C=C, D=D)
    assert numpy.array_equal(A[:8], numpy.full(8, 7.0))
    assert numpy.array_equal(C, 2 * (b + 1))


# Reproducer: CloudSC ``zfluxq``, 'Memlet other_subset does not match node dimension (expected 2, got 1)'
def test_a_copy_named_after_its_destination_keeps_the_element_it_writes():
    """``A[i] = b[i] + 1`` and ``pair[1, 2] = A[i]``, the copy's memlet naming ``pair``: the staged copy still writes
    ``pair[1, 2]``, where the element of ``A`` has one index."""
    sdfg = dace.SDFG("copy_named_after_its_destination")
    for name in "AbD":
        sdfg.add_array(name, [8], dace.float64)
    sdfg.add_transient("pair", [2, 3], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", {"i": "0:8"})
    write = state.add_tasklet("write", {"x"}, {"y"}, "y = x + 1")
    use = state.add_tasklet("use", {"x"}, {"y"}, "y = x * 3")
    bridge, pair = state.add_access("A"), state.add_access("pair")
    state.add_memlet_path(state.add_read("b"), entry, write, dst_conn="x", memlet=dace.Memlet("b[i]"))
    state.add_edge(write, "y", bridge, None, dace.Memlet("A[i]"))
    copied = state.add_edge(bridge, None, pair, None, dace.Memlet("pair[1, 2]"))
    # Set after the edge, as passes do, a memlet does not know yet which end it names
    copied.data = dace.Memlet(data="pair", subset="1, 2", other_subset="i")
    state.add_edge(pair, None, use, "x", dace.Memlet("pair[1, 2]"))
    state.add_memlet_path(use, exit_node, state.add_write("D"), src_conn="y", memlet=dace.Memlet("D[i]"))
    state.add_memlet_path(bridge, exit_node, state.add_write("A"), memlet=dace.Memlet("A[i]"))
    assert StageGlobalArrayThroughScalars().apply_pass(sdfg, {})
    sdfg.validate()
    b = numpy.arange(8, dtype=numpy.float64)
    A, D = numpy.zeros(8), numpy.zeros(8)
    sdfg(A=A, b=b, D=D)
    assert numpy.array_equal(A, b + 1) and numpy.array_equal(D, 3 * (b + 1))


def _build_flat_nsdfg_offset_chain(name: str) -> dace.SDFG:
    """``a[0] = a[0] + 1; a[1] = a[1] * 2`` inside a NESTED SDFG under a parent Map.

    The shape a hand-unrolled group canonicalizes to (TSVC s353): one access node of ``a``
    carries statement 0's WRITE and statement 1's READ, and the two name DIFFERENT elements. The
    nesting is what matters -- the bridge's state has no enclosing Map chain of its own, so the
    pass takes its flat NSDFG-internal path.
    """
    inner = dace.SDFG(name + "_inner")
    inner.add_array("a", (4,), dace.float64, transient=False)
    istate = inner.add_state("body", is_start_block=True)

    a_in = istate.add_access("a")
    bridge = istate.add_access("a")
    a_out = istate.add_access("a")
    t0 = istate.add_tasklet("t0", {"_in"}, {"_out"}, "_out = _in + 1.0")
    t1 = istate.add_tasklet("t1", {"_in"}, {"_out"}, "_out = _in * 2.0")
    istate.add_edge(a_in, None, t0, "_in", dace.Memlet("a[0]"))
    istate.add_edge(t0, "_out", bridge, None, dace.Memlet("a[0]"))
    istate.add_edge(bridge, None, t1, "_in", dace.Memlet("a[1]"))
    istate.add_edge(t1, "_out", a_out, None, dace.Memlet("a[1]"))

    sdfg = dace.SDFG(name)
    sdfg.add_array("a", (4,), dace.float64, transient=False)
    state = sdfg.add_state("main", is_start_block=True)
    me, mx = state.add_map("outer", dict(_i="0:1"))
    nested = state.add_nested_sdfg(inner, {"a"}, {"a"})
    state.add_memlet_path(state.add_access("a"), me, nested, dst_conn="a", memlet=dace.Memlet("a[0:4]"))
    state.add_memlet_path(nested, mx, state.add_access("a"), src_conn="a", memlet=dace.Memlet("a[0:4]"))
    sdfg.validate()
    return sdfg


def _unsourced_staged_scalars(sdfg: dace.SDFG):
    """Staged transient scalars that a tasklet READS but nothing ever WRITES."""
    unsourced = []
    for sd in sdfg.all_sdfgs_recursive():
        for st in sd.states():
            for node in st.nodes():
                if not isinstance(node, dace.nodes.AccessNode):
                    continue
                desc = sd.arrays.get(node.data)
                if desc is None or not desc.transient or not isinstance(desc, dt.Scalar):
                    continue
                reads = [e for e in st.out_edges(node) if not e.data.is_empty()]
                writes = [e for e in st.in_edges(node) if not e.data.is_empty()]
                if reads and not writes:
                    unsourced.append(f"{sd.label}/{st.label}:{node.data}")
    return unsourced


def test_a_flat_nsdfg_read_only_subset_keeps_a_source():
    """A read subset the bridge does not also write must still be sourced.

    The enclosing-Map branch sources it from the outer access node; the flat NSDFG-internal path
    published the writes and gave the reads nothing, so the staged scalar reached the compiler
    DECLARED AND NEVER ASSIGNED -- every statement after the first in a hand-unrolled group read
    uninitialized storage. TSVC s353 and reroll_gather both got exactly six of every seven
    elements wrong that way, silently.
    """
    sdfg = _build_flat_nsdfg_offset_chain("flat_nsdfg_offset")
    StageGlobalArrayThroughScalars().apply_pass(sdfg, {})
    sdfg.validate()

    assert not _unsourced_staged_scalars(sdfg), (
        f"staged scalars are read but never written: {_unsourced_staged_scalars(sdfg)}"
    )

    a = numpy.array([1.0, 2.0, 3.0, 4.0])
    sdfg(a=a)
    numpy.testing.assert_allclose(a, [2.0, 4.0, 3.0, 4.0], rtol=RTOL, atol=ATOL)


if __name__ == "__main__":
    test_disjoint_constant_dim_is_case_a_structure()
    test_disjoint_constant_dim_is_case_a_numerics()
    test_disjoint_multidim_offsets_is_case_a_numerics()
    test_identical_subset_is_case_b_structure()
    test_identical_subset_is_case_b_numerics()
    test_overlapping_multidim_subset_is_case_b_numerics()
    test_multidim_global_disjoint_species_numerics()
    test_intervening_global_write_is_refused()
    test_transient_bridge_is_refused()
    test_wcr_store_edge_is_refused()
    test_no_pattern_is_noop()
    test_pass_is_idempotent_case_a()
    test_rmw_chain_in_map_body_drains_only_the_final_hop(1)
    test_rmw_chain_in_map_body_drains_only_the_final_hop(3)
    test_a_bridge_drained_through_nested_maps_leaves_no_stale_path()
    test_a_copy_out_of_the_bridge_reads_the_staged_value()
    test_a_copy_named_after_its_destination_keeps_the_element_it_writes()
    test_a_flat_nsdfg_read_only_subset_keeps_a_source()
