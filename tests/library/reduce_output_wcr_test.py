# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A WCR on a Reduce output edge folds the old destination value in.

``Reduce(buf) -> acc`` with ``wcr`` on the out edge means
``acc = wcr(acc_old, identity (+) fold(inputs))``. The expansions used to
overwrite the slot with the identity-seeded fold and emit a plain final write,
silently dropping the old value. A same-storage staged transient now carries
the node result while the original WCR memlet combines it into the
destination; without an out-edge WCR nothing changes.
"""

import numpy as np
import pytest

import dace
from dace import Memlet
from dace.libraries.standard.nodes.reduce import Reduce


def build_isolated(name, wcr, identity, shape_in=(10,), implementation=None):
    """One top-level Reduce with an out-edge WCR over a pre-initialized output."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", shape_in, dace.float64, transient=False)
    sdfg.add_array("arr", (1,), dace.float64, transient=False)
    state = sdfg.add_state("s")
    a = state.add_access("A")
    arr = state.add_access("arr")
    red = Reduce("red", wcr=wcr, axes=list(range(len(shape_in))), identity=identity)
    if implementation is not None:
        red.implementation = implementation
    state.add_edge(a, None, red, "_in", Memlet(f"A[0:{shape_in[0]}]"))
    state.add_edge(red, "_out", arr, None, Memlet("arr[0]", wcr=wcr))
    sdfg.validate()
    return sdfg


def run_case(sdfg, inputs):
    """Compile and run ``sdfg`` on copies of ``inputs``; return the outputs."""
    args = {k: v.copy() for k, v in inputs.items()}
    sdfg.compile()(**args)
    return args


@pytest.mark.parametrize("implementation", [None, "pure", "sequential", "pure-seq", "CPU"])
def test_scalar_sum_wcr_accumulates_old_value(implementation):
    """Isolated scalar sum: 100 + sum(10 ones) is 110, not 10, in every CPU lowering."""
    sdfg = build_isolated(
        f"reduce_out_wcr_sum_{str(implementation).replace('-', '_')}",
        "lambda a, b: a + b",
        0,
        implementation=implementation,
    )
    got = run_case(sdfg, {"A": np.ones(10), "arr": np.full(1, 100.0)})
    assert got["arr"][0] == 110.0


def test_vector_sum_wcr_accumulates_per_element():
    """Batched output: each slot combines its own old value."""
    sdfg = dace.SDFG("reduce_out_wcr_vec")
    sdfg.add_array("A", (4, 3), dace.float64, transient=False)
    sdfg.add_array("arr", (4,), dace.float64, transient=False)
    state = sdfg.add_state("s")
    red = Reduce("sum", wcr="lambda a, b: a + b", axes=[1], identity=0)
    state.add_edge(state.add_access("A"), None, red, "_in", Memlet("A[0:4, 0:3]"))
    state.add_edge(red, "_out", state.add_access("arr"), None, Memlet("arr[0:4]", wcr="lambda a, b: a + b"))
    sdfg.validate()
    got = run_case(sdfg, {"A": np.ones((4, 3)), "arr": np.array([10.0, 20.0, 30.0, 40.0])})
    assert list(got["arr"]) == [13.0, 23.0, 33.0, 43.0]


def test_min_wcr_keeps_smaller_old_or_new():
    """Min folds the old value in: min(100, {5, 3, 8}) is 3."""
    sdfg = build_isolated("reduce_out_wcr_min", "lambda a, b: min(a, b)", 1e30, shape_in=(3,))
    got = run_case(sdfg, {"A": np.array([5.0, 3.0, 8.0]), "arr": np.full(1, 100.0)})
    assert got["arr"][0] == 3.0


def test_max_wcr_keeps_larger_old_or_new():
    """Max folds the old value in: max(-1, {5, 3}) is 5."""
    sdfg = build_isolated("reduce_out_wcr_max", "lambda a, b: max(a, b)", -1e30, shape_in=(2,))
    got = run_case(sdfg, {"A": np.array([5.0, 3.0]), "arr": np.full(1, -1.0)})
    assert got["arr"][0] == 5.0


def test_product_wcr_multiplies_old_value():
    """Product folds the old value in: 2 * (3 * 4) is 24."""
    sdfg = build_isolated("reduce_out_wcr_mul", "lambda a, b: a * b", 1, shape_in=(2,))
    got = run_case(sdfg, {"A": np.array([3.0, 4.0]), "arr": np.full(1, 2.0)})
    assert got["arr"][0] == 24.0


def test_zero_size_reduction_preserves_old_value():
    """An empty fold leaves the accumulator at the WCR-combined identity: still old."""
    sdfg = dace.SDFG("reduce_out_wcr_empty")
    sdfg.add_array("A", (10,), dace.float64, transient=False)
    sdfg.add_array("arr", (1,), dace.float64, transient=False)
    state = sdfg.add_state("s")
    red = Reduce("sum", wcr="lambda a, b: a + b", axes=[0], identity=0)
    state.add_edge(state.add_access("A"), None, red, "_in", Memlet("A[5:5]"))
    state.add_edge(red, "_out", state.add_access("arr"), None, Memlet("arr[0]", wcr="lambda a, b: a + b"))
    sdfg.validate()
    got = run_case(sdfg, {"A": np.ones(10), "arr": np.full(1, 100.0)})
    assert got["arr"][0] == 100.0


def test_no_wcr_output_still_overwrites():
    """Without an out-edge WCR the old value is clobbered, as before."""
    sdfg = build_isolated("reduce_out_wcr_nowcr", "lambda a, b: a + b", 0)
    state = next(s for s in sdfg.states())
    for e in list(state.edges()):
        if e.data is not None and e.data.wcr is not None:
            e.data = Memlet(f"{e.data.data}[{e.data.subset}]")
    sdfg.validate()
    got = run_case(sdfg, {"A": np.ones(10), "arr": np.full(1, 100.0)})
    assert got["arr"][0] == 10.0


def test_dtype_preserved_across_widening_reduce():
    """An int8 mask summed into an int64 accumulator keeps both dtypes and the seed."""
    sdfg = dace.SDFG("reduce_out_wcr_dtype")
    sdfg.add_array("A", (4,), dace.int8, transient=False)
    sdfg.add_array("arr", (1,), dace.int64, transient=False)
    state = sdfg.add_state("s")
    red = Reduce("sum", wcr="lambda a, b: a + b", axes=[0], identity=0)
    state.add_edge(state.add_access("A"), None, red, "_in", Memlet("A[0:4]"))
    state.add_edge(red, "_out", state.add_access("arr"), None, Memlet("arr[0]", wcr="lambda a, b: a + b"))
    sdfg.validate()
    got = run_case(sdfg, {"A": np.array([1, 1, 0, 1], dtype=np.int8), "arr": np.full(1, 5, dtype=np.int64)})
    assert got["arr"][0] == 8
    assert got["arr"].dtype == np.int64


def sequential_reference(a, seed):
    """Plain-python fold over ``a`` starting from ``seed``."""
    total = seed
    for value in a:
        total += value
    return total


def test_matches_sequential_oracle():
    """A seeded vector reduction matches a plain sequential fold."""
    rng = np.random.default_rng(0)
    data = rng.random(16)
    seed = 3.5
    sdfg = build_isolated("reduce_out_wcr_oracle", "lambda a, b: a + b", 0, shape_in=(16,))
    got = run_case(sdfg, {"A": data, "arr": np.full(1, seed)})
    assert got["arr"][0] == pytest.approx(sequential_reference(data, seed))


N = dace.symbol("N")


@dace.program
def lift_driver(A: dace.float64[N], acc: dace.float64[1]):
    acc[0] = 100.0

    @dace.map
    def comp(k: _[0:N]):
        inp << A[k]
        out >> acc(1, lambda x, y: x + y, 0)[0]
        out = inp


def test_lift_pure_wcr_nonzero_seed_folds_correctly():
    """Read-only lift driver: map-exit WCR lifted to Reduce keeps a nonzero seed."""
    from dace.transformation.passes.vectorization.lift_map_reduction import LiftMapReductionToReduce

    sdfg = lift_driver.to_sdfg(simplify=True)
    sdfg.name = "lift_pure_wcr_nonzero"
    assert LiftMapReductionToReduce(vectorized=False).apply_pass(sdfg, {}) is not None
    assert LiftMapReductionToReduce(vectorized=False).apply_pass(sdfg, {}) is None
    sdfg.validate()
    sdfg.expand_library_nodes()
    got = run_case(sdfg, {"A": np.full(4, 7.0), "acc": np.full(1, 100.0)})
    assert got["acc"][0] == 128.0


# Reproducer (never remove): a Reduce nested in a map with an out-edge WCR overwrote the seeded output, [3, 3]
# instead of [103, 203], because the staging declined every nested node (v1.2.0 RC handoff P0-3)
@pytest.mark.parametrize("schedule", [dace.ScheduleType.Sequential, dace.ScheduleType.CPU_Multicore])
def test_map_nested_output_wcr_accumulates_old_value(schedule):
    sdfg = dace.SDFG(f"reduce_out_wcr_nested_{schedule.name.lower()}")
    sdfg.add_array("A", (2, 3), dace.float64, transient=False)
    sdfg.add_array("arr", (2,), dace.float64, transient=False)
    state = sdfg.add_state("s")
    me, mx = state.add_map("outer", {"i": "0:2"}, schedule=schedule)
    red = Reduce("sum", wcr="lambda a, b: a + b", axes=[1], identity=0)
    state.add_memlet_path(state.add_access("A"), me, red, dst_conn="_in", memlet=Memlet("A[i, 0:3]"))
    state.add_memlet_path(
        red, mx, state.add_access("arr"), src_conn="_out", memlet=Memlet("arr[i]", wcr="lambda a, b: a + b")
    )
    sdfg.validate()
    got = run_case(sdfg, {"A": np.ones((2, 3)), "arr": np.array([100.0, 200.0])})
    assert np.array_equal(got["arr"], [103.0, 203.0])


def test_vectorized_out_wcr_accumulates_old_value():
    """Vectorized 1-D full-reduce with an out-edge WCR folds the old value in."""
    import dace.transformation.passes.vectorization.reduce_expansion  # noqa: F401 (registers "vectorized")

    sdfg = build_isolated("reduce_out_wcr_vecimpl", "lambda a, b: a + b", 0, shape_in=(16,))
    for node, parent in sdfg.all_nodes_recursive():
        if isinstance(node, Reduce):
            node.implementation = "vectorized"
            node.schedule = dace.dtypes.ScheduleType.Sequential
    sdfg.validate()
    got = run_case(sdfg, {"A": np.ones(16), "arr": np.full(1, 100.0)})
    assert got["arr"][0] == 116.0


def test_vectorized_noncontiguous_refuses():
    """A strided input has no contiguous SIMD load: the vectorized expansion refuses and names the pure one, rather
    than silently expanding something else."""
    import dace.transformation.passes.vectorization.reduce_expansion  # noqa: F401 (registers "vectorized")

    sdfg = dace.SDFG("reduce_out_wcr_vecstrided")
    sdfg.add_array("A", (16,), dace.float64, transient=False)
    sdfg.add_array("arr", (1,), dace.float64, transient=False)
    state = sdfg.add_state("s")
    red = Reduce("sum", wcr="lambda a, b: a + b", axes=[0], identity=0)
    red.implementation = "vectorized"
    red.schedule = dace.dtypes.ScheduleType.Sequential
    state.add_edge(state.add_access("A"), None, red, "_in", Memlet("A[0:16:2]"))
    state.add_edge(red, "_out", state.add_access("arr"), None, Memlet("arr[0]", wcr="lambda a, b: a + b"))
    sdfg.validate()
    with pytest.raises(NotImplementedError, match="Select the 'pure' implementation"):
        sdfg.expand_library_nodes()


def test_vectorized_no_identity_folds_onto_output():
    """Without an identity the vectorized fold seeds from the old value (legacy preserved)."""
    import dace.transformation.passes.vectorization.reduce_expansion  # noqa: F401 (registers "vectorized")

    sdfg = dace.SDFG("reduce_out_wcr_vecnoid")
    sdfg.add_array("A", (16,), dace.float64, transient=False)
    sdfg.add_array("arr", (1,), dace.float64, transient=False)
    state = sdfg.add_state("s")
    red = Reduce("sum", wcr="lambda a, b: a + b", axes=[0], identity=None)
    red.implementation = "vectorized"
    red.schedule = dace.dtypes.ScheduleType.Sequential
    state.add_edge(state.add_access("A"), None, red, "_in", Memlet("A[0:16]"))
    state.add_edge(red, "_out", state.add_access("arr"), None, Memlet("arr[0]"))
    sdfg.validate()
    got = run_case(sdfg, {"A": np.ones(16), "arr": np.full(1, 100.0)})
    assert got["arr"][0] == 116.0


def test_vectorized_no_wcr_output_still_overwrites():
    """Without an out-edge WCR the vectorized path overwrites, as before."""
    import dace.transformation.passes.vectorization.reduce_expansion  # noqa: F401 (registers "vectorized")

    sdfg = build_isolated("reduce_out_wcr_vecnoid", "lambda a, b: a + b", 0, shape_in=(16,))
    for node, parent in sdfg.all_nodes_recursive():
        if isinstance(node, Reduce):
            node.implementation = "vectorized"
            node.schedule = dace.dtypes.ScheduleType.Sequential
    for st in sdfg.states():
        for e in list(st.edges()):
            if e.data is not None and e.data.wcr is not None:
                e.data = Memlet(f"{e.data.data}[{e.data.subset}]")
    sdfg.validate()
    got = run_case(sdfg, {"A": np.ones(16), "arr": np.full(1, 100.0)})
    assert got["arr"][0] == 16.0


def test_staging_helper_is_idempotent():
    """A second staging pass over an already-staged output is a no-op."""
    from dace.libraries.standard.nodes.reduce import stage_reduce_output_wcr

    sdfg = build_isolated("reduce_out_wcr_idem", "lambda a, b: a + b", 0)
    state = next(s for s in sdfg.states())
    node = next(n for n in state.nodes() if isinstance(n, Reduce))
    stage_reduce_output_wcr(node, state)
    after_first = dict(sdfg.arrays)
    assert any("wcr_out" in k for k in after_first)
    stage_reduce_output_wcr(node, state)
    assert dict(sdfg.arrays) == after_first
    sdfg.validate()


if __name__ == "__main__":
    test_scalar_sum_wcr_accumulates_old_value(None)
    test_scalar_sum_wcr_accumulates_old_value("pure")
    test_scalar_sum_wcr_accumulates_old_value("sequential")
    test_scalar_sum_wcr_accumulates_old_value("pure-seq")
    test_scalar_sum_wcr_accumulates_old_value("CPU")
    test_vector_sum_wcr_accumulates_per_element()
    test_min_wcr_keeps_smaller_old_or_new()
    test_max_wcr_keeps_larger_old_or_new()
    test_product_wcr_multiplies_old_value()
    test_zero_size_reduction_preserves_old_value()
    test_no_wcr_output_still_overwrites()
    test_dtype_preserved_across_widening_reduce()
    test_matches_sequential_oracle()
    test_lift_pure_wcr_nonzero_seed_folds_correctly()
    test_map_nested_output_wcr_accumulates_old_value(dace.ScheduleType.Sequential)
    test_map_nested_output_wcr_accumulates_old_value(dace.ScheduleType.CPU_Multicore)
    test_vectorized_out_wcr_accumulates_old_value()
    test_vectorized_noncontiguous_refuses()
    test_vectorized_no_identity_folds_onto_output()
    test_vectorized_no_wcr_output_still_overwrites()
    test_staging_helper_is_idempotent()
