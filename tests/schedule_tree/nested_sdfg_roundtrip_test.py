# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Regression tests: the SDFG -> schedule tree -> SDFG roundtrip must preserve the allocation lifetime of transient
containers that are only accessed within a single scope that the backward conversion re-wraps into a nested SDFG.

Bug: nested SDFGs are flattened into the parent tree, their internal transient arrays are merged into the
top-level repository, and the backward conversion re-wraps the parent scope into a new nested SDFG, promoting
those arrays to connectors (transient=False). Promotion changes the allocation lifetime: an internal transient of
a nested SDFG is allocated per call of that SDFG, whereas a promoted container is allocated once in the parent and
shared between all calls. Containers that are read before being written within a call then observe stale values
written by other calls instead of fresh storage, which changes numerical results.

The backward conversion therefore keeps such containers as internal transients of the re-wrapped nested SDFG, but
only when their allocation lifetime is ``Scope``: containers with a broader lifetime (SDFG, Global, ...) are
allocated once by design and may deliberately carry values between calls of the scope, so they must keep the
regular connector behavior.

The tests below run the original and the roundtripped SDFG and compare numerical results. Each test additionally
runs the roundtrip with the respective mechanism disabled and asserts that the results then differ, i.e., that the
test catches the expected failure.

Pseudocode of the test SDFG (N = 4), built by ``_make_sdfg`` (see its docstring for the annotated version)::

    parent(X[N], Y[N], sums[N], xin[1], zout[1]):
        w[N]    transient, lifetime=Scope
        acc[1]  transient, lifetime=SDFG, zeroed where allocated

        state init -> state main:
            sequential map i in [0, N):
                call inner(x=xin[0], y=zout[0])  # nested SDFG with internal transient s, see _make_inner
                w[i] = X[i]                      # T1: first write of w[i]
                w[i] = 2.0                       # T2: second write of w[i] -> WAW hazard, forces a state
                Y[i] = 3.0                       # T2   boundary in the tree, so the map body is re-wrapped
                acc[0] = acc[0] + X[i]           # T3   into a nested SDFG called once per iteration
                sums[i] = acc[0]                 # T3
"""

from collections.abc import Callable
from unittest import mock

import numpy as np

import dace
from dace.sdfg import nodes
from dace.sdfg.analysis.schedule_tree import tree_to_sdfg

N = 4
X_VALUES = np.arange(N, dtype=np.float64) + 10.0
XIN_VALUE = 5.0


def _make_inner() -> dace.SDFG:
    """Nested SDFG with an internal, zero-initialized, scope-lifetime transient ``s`` that is read before written.

    Pseudocode::

        inner(x[1], y[1]):                  # x, y are connectors to the parent
            s[1] transient, lifetime=Scope, zeroed where allocated (setzero)
            y[0] = x[0] + s[0]              # tasklet comp: reads s before writing it
            s[0] = s[0] + 1

    Because ``s`` is zeroed where it is allocated, every call observes a fresh ``s == 0`` as long as ``s`` keeps
    its per-call allocation; an ``s`` shared between calls instead accumulates ``+1`` per call.
    """
    inner = dace.SDFG("inner")
    inner.add_array("x", [1], dace.float64, transient=False)
    inner.add_array("y", [1], dace.float64, transient=False)
    inner.add_array("s", [1], dace.float64, transient=True)  # lifetime=Scope (default)
    st = inner.add_state("compute")
    ax = st.add_access("x")
    ay = st.add_access("y")
    as_read = st.add_access("s")
    as_write = st.add_access("s")
    as_read.setzero = True
    as_write.setzero = True
    t = st.add_tasklet("comp", {"xv": None, "sv": None}, {"yv": None, "sn": None}, "yv = xv + sv\nsn = sv + 1.0")
    st.add_edge(ax, None, t, "xv", dace.Memlet("x[0]"))
    st.add_edge(as_read, None, t, "sv", dace.Memlet("s[0]"))
    st.add_edge(t, "yv", ay, None, dace.Memlet("y[0]"))
    st.add_edge(t, "sn", as_write, None, dace.Memlet("s[0]"))
    return inner


def _make_sdfg() -> dace.SDFG:
    """Parent SDFG with a sequential map whose body the backward conversion re-wraps into a nested SDFG.

    Pseudocode (N = 4)::

        parent(X[N], Y[N], sums[N], xin[1], zout[1]):
            w[N]    transient, lifetime=Scope
            acc[1]  transient, lifetime=SDFG, zeroed where allocated (setzero)

            state init -> state main:
                sequential map i in [0, N):
                    call inner(x=xin[0], y=zout[0])  # original nested SDFG, see _make_inner
                    w[i] = X[i]                      # T1: first write of w[i]
                    w[i] = 2.0                       # T2: second write of w[i] -> WAW hazard between T1 and
                    Y[i] = 3.0                       # T2   T2, forces a state boundary in the tree, so the
                    acc[0] = acc[0] + X[i]           # T3   backward conversion re-wraps the map body into a
                    sums[i] = acc[0]                 # T3   nested SDFG that is called once per iteration

    The map body contains two transient scenarios next to the WAW hazard on ``w`` (T1/T2):

    * ``s``: internal transient of the original nested SDFG, lifetime ``Scope`` (scenario of
      ``test_scope_lifetime_transient_stays_internal``).
    * ``acc``: top-level transient with lifetime ``SDFG``, only accessed inside the map, read-modify-written by T3
      so that it carries the running sum between iterations (scenario of
      ``test_non_scope_lifetime_transient_stays_shared``).
    """
    sdfg = dace.SDFG("parent")
    sdfg.add_array("X", [N], dace.float64)
    sdfg.add_array("Y", [N], dace.float64)
    sdfg.add_array("sums", [N], dace.float64)
    sdfg.add_array("w", [N], dace.float64, transient=True)
    sdfg.add_array("acc", [1], dace.float64, transient=True, lifetime=dace.AllocationLifetime.SDFG)
    sdfg.add_array("xin", [1], dace.float64)
    sdfg.add_array("zout", [1], dace.float64)

    st0 = sdfg.add_state("init")
    st = sdfg.add_state("main")
    # Sequential schedule: the scenarios below rely on the program order of iterations for deterministic results
    me, mx = st.add_map("map", {"i": f"0:{N}"}, schedule=dace.ScheduleType.Sequential)
    x_node = st.add_access("X")
    w_node = st.add_access("w")
    y_node = st.add_access("Y")
    sums_node = st.add_access("sums")
    xin_node = st.add_access("xin")
    zout_node = st.add_access("zout")
    acc_read = st.add_access("acc")
    acc_write = st.add_access("acc")
    acc_read.setzero = True
    acc_write.setzero = True

    # Original nested SDFG inside the map, with its internal transient 's'
    inner = _make_inner()
    node = st.add_nested_sdfg(inner, ["x"], ["y"])
    st.add_nedge(me, node, dace.Memlet())
    st.add_memlet_path(xin_node, me, node, dst_conn="x", memlet=dace.Memlet("xin[0]"))
    st.add_memlet_path(node, mx, zout_node, src_conn="y", memlet=dace.Memlet("zout[0]"))
    st.add_nedge(node, mx, dace.Memlet())

    # T1/T2: WAW hazard on w inside the map body (forces a StateBoundaryNode)
    t1 = st.add_tasklet("T1", {"xv": None}, {"wv": None}, "wv = xv")
    st.add_nedge(me, t1, dace.Memlet())
    st.add_memlet_path(x_node, me, t1, dst_conn="xv", memlet=dace.Memlet("X[i]"))
    st.add_memlet_path(t1, mx, w_node, src_conn="wv", memlet=dace.Memlet("w[i]"))

    t2 = st.add_tasklet("T2", {}, {"wv2": None, "yv": None}, "wv2 = 2.0\nyv = 3.0")
    st.add_nedge(me, t2, dace.Memlet())
    st.add_memlet_path(t2, mx, w_node, src_conn="wv2", memlet=dace.Memlet("w[i]"))
    st.add_memlet_path(t2, mx, y_node, src_conn="yv", memlet=dace.Memlet("Y[i]"))

    # T3: read-modify-write on acc, carrying the running sum of X between iterations
    t3 = st.add_tasklet(
        "T3", {"xv": None, "acc_in": None}, {"acc_out": None, "sv": None}, "acc_out = acc_in + xv\nsv = acc_out"
    )
    st.add_nedge(me, t3, dace.Memlet())
    st.add_memlet_path(x_node, me, t3, dst_conn="xv", memlet=dace.Memlet("X[i]"))
    st.add_memlet_path(acc_read, me, t3, dst_conn="acc_in", memlet=dace.Memlet("acc[0]"))
    st.add_memlet_path(t3, mx, acc_write, src_conn="acc_out", memlet=dace.Memlet("acc[0]"))
    st.add_memlet_path(t3, mx, sums_node, src_conn="sv", memlet=dace.Memlet("sums[i]"))

    sdfg.add_edge(st0, st, dace.InterstateEdge())
    return sdfg


def _run(sdfg: dace.SDFG) -> dict[str, np.ndarray]:
    """Runs the SDFG on fixed inputs and returns its outputs."""
    outputs = {
        "Y": np.zeros(N, dtype=np.float64),
        "sums": np.zeros(N, dtype=np.float64),
        "zout": np.zeros(1, dtype=np.float64),
    }
    sdfg(X=X_VALUES.copy(), xin=np.array([XIN_VALUE]), **outputs)
    return outputs


def _roundtrip(sdfg: dace.SDFG) -> dace.SDFG:
    """Converts the SDFG to a schedule tree and back."""
    stree = sdfg.as_schedule_tree()
    # AccessNode.setzero does not survive the SDFG -> schedule tree conversion, so re-declare the zero-initialized
    # containers in the tree domain (the channel the transient_reuse pass uses). The backward conversion then zeroes
    # them where it allocates them, like the original SDFG does at its setzero access nodes.
    stree.zero_initialized.update(
        node.data for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.AccessNode) and node.setzero
    )
    return stree.as_sdfg(validate=False, simplify=False)


def _make_overbroad_find(real_find: Callable) -> Callable:
    """Returns a variant of the internalization analysis ``real_find`` with the lifetime restriction bypassed,
    i.e., the overly broad application of the pass: every container looks scope-lifetime to the analysis, while the
    descriptors keep their real lifetime for the conversion itself."""

    def overbroad_find(stree):
        saved = {name: desc.lifetime for name, desc in stree.containers.items()}
        try:
            for desc in stree.containers.values():
                desc.lifetime = dace.AllocationLifetime.Scope
            return real_find(stree)
        finally:
            for name, lifetime in saved.items():
                stree.containers[name].lifetime = lifetime

    return overbroad_find


def _nested_sdfgs(sdfg: dace.SDFG) -> list[dace.SDFG]:
    return [ns for ns in sdfg.all_sdfgs_recursive() if ns is not sdfg]


def _expected_outputs() -> dict[str, np.ndarray]:
    return {
        "Y": np.full(N, 3.0),
        # Every call of the nested SDFG observes a fresh, zeroed 's': zout = xin + 0
        "zout": np.array([XIN_VALUE]),
        # 'acc' is zeroed once and carries the running sum between iterations
        "sums": np.cumsum(X_VALUES),
    }


def _assert_outputs_equal(
    actual: dict[str, np.ndarray], expected: dict[str, np.ndarray], names: tuple[str, ...]
) -> None:
    for name in names:
        np.testing.assert_array_equal(actual[name], expected[name], err_msg=f"Output {name!r} differs")


def test_scope_lifetime_transient_stays_internal() -> None:
    """A scope-lifetime transient only accessed within the re-wrapped scope must stay an internal transient of the
    nested SDFG, preserving its per-call allocation, and the roundtripped SDFG must produce the same results.

    Expected: every call of the nested SDFG observes a fresh, zeroed ``s``, so ``zout = xin + 0 = 5``.
    Expected failure (internalization disabled): the promoted ``s`` is shared between calls and zeroed once, so the
    calls observe ``s = 0, 1, 2, 3`` and write ``zout = 5, 6, 7, 8``; the last write wins and ``zout`` changes.
    """
    expected = _expected_outputs()
    _assert_outputs_equal(_run(_make_sdfg()), expected, tuple(expected))  # Sanity: the scenario is what we think

    rebuilt = _roundtrip(_make_sdfg())
    # 'zout' is this scenario's output; 'Y' is a control output that no transient scenario touches
    _assert_outputs_equal(_run(rebuilt), expected, ("zout", "Y"))

    nested = _nested_sdfgs(rebuilt)
    assert len(nested) == 1, f"Expected one re-wrapped nested SDFG, got {len(nested)}"
    assert "s" in nested[0].arrays and nested[0].arrays["s"].transient, "Internal transient 's' must stay internal"
    assert "s" not in rebuilt.arrays, "Internal transient 's' must not be duplicated at the top level"

    # Expected failure: with the internalization disabled (the behavior before the fix), 's' is promoted to a
    # container of the parent SDFG that is shared between all calls. Zeroed once, it accumulates +1 per call, so
    # the calls write xin + 0, xin + 1, ... to zout and the results change.
    with mock.patch.object(tree_to_sdfg, "_find_internalizable_transients", lambda stree: {}):
        broken = _roundtrip(_make_sdfg())
    assert not np.array_equal(_run(broken)["zout"], expected["zout"]), (
        "Test does not catch the expected failure: promoting 's' must change the results"
    )


def test_non_scope_lifetime_transient_stays_shared() -> None:
    """A transient with a lifetime broader than ``Scope`` that is only accessed within the re-wrapped scope must
    NOT be internalized: it is allocated once by design and carries values between calls of the scope, so it must
    keep the regular connector behavior and the roundtripped SDFG must produce the same results.

    Expected: ``acc`` is zeroed once and carries the running sum between iterations, so ``sums = cumsum(X)``.
    Expected failure (lifetime restriction bypassed): ``acc`` is internalized and re-allocated (and re-zeroed) at
    every call, so the running sum is lost and ``sums`` degenerates to ``X`` itself.
    """
    expected = _expected_outputs()
    _assert_outputs_equal(_run(_make_sdfg()), expected, tuple(expected))  # Sanity: the scenario is what we think

    rebuilt = _roundtrip(_make_sdfg())
    # 'sums' is this scenario's output; 'Y' is a control output that no transient scenario touches
    _assert_outputs_equal(_run(rebuilt), expected, ("sums", "Y"))

    assert "acc" in rebuilt.arrays and rebuilt.arrays["acc"].transient, (
        "'acc' must stay a transient of the top-level SDFG, not become an internal transient of the nested SDFG"
    )
    assert rebuilt.arrays["acc"].lifetime == dace.AllocationLifetime.SDFG, "'acc' must keep its allocation lifetime"
    nested = _nested_sdfgs(rebuilt)
    assert len(nested) == 1, f"Expected one re-wrapped nested SDFG, got {len(nested)}"
    assert "acc" in nested[0].arrays and not nested[0].arrays["acc"].transient, (
        "'acc' must be passed to the nested SDFG as a connector"
    )

    # Expected failure: with the lifetime restriction bypassed (the overly broad application of the pass), 'acc'
    # is internalized into the nested SDFG and allocated per call. Zeroed at every call, it loses the running sum
    # between iterations and sums degenerates to X itself.
    real_find = tree_to_sdfg._find_internalizable_transients
    with mock.patch.object(tree_to_sdfg, "_find_internalizable_transients", _make_overbroad_find(real_find)):
        broken = _roundtrip(_make_sdfg())
    assert not np.array_equal(_run(broken)["sums"], expected["sums"]), (
        "Test does not catch the expected failure: internalizing 'acc' must change the results"
    )


if __name__ == "__main__":
    test_scope_lifetime_transient_stays_internal()
    test_non_scope_lifetime_transient_stays_shared()
