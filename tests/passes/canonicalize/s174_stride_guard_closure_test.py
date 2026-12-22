# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression: ``LoopToScan`` must close the ``stride >= 1`` guard on TSVC ``s174`` by
lifting to a bare ``Map`` -- never by lifting to an unconditional ``Scan``.

``s174`` is ``a[i + M] = a[i] + b[i]`` over ``i in [0, M)``. ``LoopToScan``'s matcher reads
that as a residue-class scan of symbolic stride ``M`` and, unable to prove ``M >= 1``,
specializes it into ``if (M >= 1) { scan } else { pinned sequential loop }``.

The guard is redundant: a recurrence step needs two in-range iterations ``M`` apart, and the
span ``[0, M)`` is only ``M`` wide, so no such pair exists -- the write region ``a[M..2M)`` is
disjoint from the read region ``a[0..M)`` and the loop is DOALL for every ``M``.
``stride_guard_is_statically_dischargeable`` proves exactly that (``iter_end <= iter_start +
stride - 1``), so the fallback can go.

But the proof discharges ``stride <= 0`` via "then the span is ``<= 0``, so the loop is
empty". That is vacuous for a ``Map`` and FALSE for a ``Scan``:
``dace::scan::strided_inclusive_sum`` opens with ``if (s <= 0) std::abort();``, before it
ever looks at the element count. Dropping the guard while keeping the scan form therefore
turns the legal, reference-is-a-no-op input ``M == 0`` into a SIGABRT. Hence the closed form
must be a bare ``Map``, which is simply empty at ``M == 0``.

``test_s174_zero_trip_count_does_not_abort`` is the load-bearing one: it pins the ``M == 0``
boundary the guard used to cover, and fails (SIGABRT) on an unconditional-``Scan`` closure.
``test_an_unprovable_stride_guard_is_kept`` pins the other direction -- a stride guard whose
predicate is NOT provable must survive untouched.
"""

import copy

import numpy as np

import dace
from dace.libraries.standard.nodes.reduce import Reduce
from dace.libraries.standard.nodes.scan import Scan
from dace.sdfg import nodes as nd
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target
from tests.corpus.parallelism import cpu_params, guarded_fallback_loops
from tests.corpus.tsvc import tsvc
from tests.helpers.isolation import MISMATCH, exit_code

ZERO_TRIP_LEN = 64


def _canonicalized(name: str, tag: str, **options):
    """The CPU-canonicalized SDFG for one TSVC kernel, plus its ``(arrays, call_kwargs)``."""
    kernel = tsvc.collect(name=name)[0]
    sdfg = tsvc.to_sdfg(kernel, tag=tag, simplify=True)
    canonicalize(sdfg, validate=True, validate_all=False, **cpu_params(4), **options)
    return sdfg, tsvc.make_inputs(kernel, seed=1234)


def _structure(sdfg):
    """``(loops, maps, scans)`` -- the counts that decide whether the guard is closed."""
    loops = sum(1 for cfr in sdfg.all_control_flow_regions() if isinstance(cfr, LoopRegion))
    maps = sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nd.MapEntry))
    scans = sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Scan))
    return loops, maps, scans


def test_s174_stride_guard_closes_to_bare_map():
    """The provable ``M >= 1`` guard is discharged: no conditional, no pinned fallback, and the
    parallel form is a plain Map rather than an (abort-on-``stride <= 0``) Scan."""
    sdfg, _ = _canonicalized("s174_d_single", "guardclose_struct")
    loops, maps, scans = _structure(sdfg)
    assert guarded_fallback_loops(sdfg) == 0, "guarded sequential fallback survived"
    assert loops == 0, "a sequential LoopRegion survived the closure"
    assert maps == 1, "the loop did not become a Map"
    assert scans == 0, "closed form must be a Map, not an unconditional (abort-prone) Scan"


def test_s174_zero_trip_count_does_not_abort():
    """``M == 0`` -- the value the dropped guard used to divert to the sequential fallback.

    The reference is a no-op there. An unconditional residue-class ``Scan`` would instead hit
    ``if (s <= 0) std::abort();`` in ``dace::scan::strided_inclusive_sum`` and die on SIGABRT,
    so this asserts the closure is the Map form. Run in a spawned child: a regression aborts the
    process, which must not take the test session down with it. Spawn rather than fork -- this
    process has already run compiled kernels, and a fork child deadlocks on the OpenMP team it
    inherits without owning.
    """
    sdfg, _ = _canonicalized("s174_d_single", "guardclose_zero")
    fin = finalize_for_target(copy.deepcopy(sdfg), "cpu")
    fin.name = f"{fin.name}_gc_zero"

    a = np.arange(ZERO_TRIP_LEN, dtype=np.float64)
    b = np.ones(ZERO_TRIP_LEN, dtype=np.float64)
    work = a.copy()

    # M == 0 must leave `a` untouched, so `work` is compared against the pristine `a`.
    code = exit_code(fin, {"a": work, "b": b, "M": 0, "LEN_1D": ZERO_TRIP_LEN}, [(work, a)], exact=True)

    assert code >= 0, (
        f"zero-trip M=0 killed by signal {-code} "
        "(SIGABRT=6 means the guard was dropped onto an unconditional strided Scan)"
    )
    assert code != MISMATCH, "M=0 must be a no-op, but the kernel wrote to `a`"
    assert code == 0, f"zero-trip M=0 run failed (exit {code})"


N = dace.symbol("N")
INC = dace.symbol("INC")


@dace.program
def scaled_strided_update(a: dace.float64[4 * N], b: dace.float64[N]):
    for i in range(N):
        a[i * INC] = 0.5 * a[i * INC] + b[i]


def test_an_unprovable_stride_guard_is_kept():
    """The counterpart soundness bound: ``INC != 0`` is NOT statically provable and the update is no reduction, so the
    guarded fallback must SURVIVE. Closing it would be a miscompile at ``INC == 0``."""
    sdfg = scaled_strided_update.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True, validate_all=False, **cpu_params(4), lift=False)
    assert guarded_fallback_loops(sdfg) == 1, "unprovable stride guard was wrongly dropped"
    for inc in (0, 3):
        a, b = np.arange(32.0), np.arange(1.0, 9.0)
        expected = a.copy()
        for i in range(8):
            expected[i * inc] = 0.5 * expected[i * inc] + b[i]
        sdfg(a=a, b=b, N=8, INC=inc)
        assert np.array_equal(a, expected), inc


def test_s171_symbolic_stride_guard_is_kept():
    """``s171`` (``a[i * inc] += b[i]``) has a stride guard whose predicate is NOT statically provable, so the guard
    survives: ``inc != 0`` keeps the plain map free of atomics, and at ``inc == 0`` the update is a Reduce."""
    sdfg, _ = _canonicalized("s171_d_single", "guardclose_kept")
    (guard,) = [b for b in sdfg.all_control_flow_blocks() if isinstance(b, ConditionalBlock)]
    (condition, plain), (otherwise, fallback) = guard.branches
    assert condition.as_string == "(inc != 0)" and otherwise is None, "s171 unprovable stride guard was wrongly dropped"
    assert any(isinstance(n, nd.MapEntry) for n, _ in plain.all_nodes_recursive())
    assert not any(e.data.wcr for state in plain.states() for e in state.edges()), "the guarded map needs atomics"
    assert any(isinstance(n, Reduce) for n, _ in fallback.all_nodes_recursive())
