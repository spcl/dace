# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``DistributeLoops`` at NEST granularity.

The corpus half covers the seven TSVC-2 kernels whose outer loop body holds more than one
top-level child, found by an AST sweep:

* SIBLING inner loops -- ``s2233``, ``s233``. The two children carry in OPPOSITE directions, so
  under one parent neither level is parallel for the body as a whole: ``i`` is blocked by the
  second child and ``j`` by the first. Distributed, each child gets its own level back.
* IMPERFECT nest, a loop beside a bare statement -- ``s2275``, ``s235``, ``s2102``, ``s141``,
  ``s126``. Four of these distribute into ``for i { s1 }`` beside a PERFECT ``for i { for j { s2 } }``
  (two directly, two once the pipeline's IV passes close their counter); ``s2102``'s children both
  write ``aa``, and only in the same column of one iteration, which the exact dependence test proves.

The synthetic half covers what TSVC-2 does not contain: an adversarial cross-child dependence, a
footprint the analysis cannot pin, more than two children, and a component that straddles an
independent sibling.

The pass takes the finest LEGAL partition unconditionally -- there is no profitability gate, and
the downstream fusion stages recombine what the split did not pay for. What is asserted here is
STRUCTURE -- how many nests, which of their levels are parallel -- plus the values. Never a
speedup.
"""

import weakref

import numpy as np
import pytest
import sympy as sp

import dace
from dace import symbolic
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.state import LoopRegion, SDFGState
from dace.transformation.interstate import LoopToMap
from dace.transformation.interstate.trivial_loop_elimination import TrivialLoopElimination
from dace.transformation.passes.canonicalize import loop_distribution
from dace.transformation.passes.canonicalize.dependences import (
    Dependence,
    DepKind,
    Statement,
    components,
    splits_cleanly,
)
from dace.transformation.passes.canonicalize.induction_variable_substitution import ClosedFormSubstitution
from dace.transformation.passes.canonicalize.loop_distribution import (
    DistributeLoops,
    dependence_component_groups,
    distribute_loops,
    eliminate_trivial_loops,
)
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.loop_fission import LoopFission, linear_blocks
from dace.transformation.passes.pattern_matching import PatternMatchAndApplyRepeated
from dace.transformation.passes.simplify import SimplifyPass
from dace.transformation.passes.unique_loop_iterators import UniqueLoopIterators
from tests.cfg_tree import assert_tree_matches_a_reset, spy_on_resets
from tests.corpus.tsvc import tsvc
from tests.corpus.tsvc.tsvc_numpy import REFERENCES

N_RAVEL = dace.symbol("N_RAVEL")
M_RAVEL = dace.symbol("M_RAVEL")

#: The two kernels whose outer loop body holds sibling inner loops carrying in opposite directions.
SIBLING_NESTS = ["s2233", "s233"]

#: Imperfect nests whose two children ARE separable, though the parent level was already parallel
#: for both -- legal, so they distribute; the fusion stages are what may put them back.
SEPARABLE_IMPERFECT = ["s2275", "s235"]

#: Imperfect nests whose body edge carries a cross-loop induction variable. Whether they
#: distribute is decided by whether the pipeline's IV passes have closed that counter yet, which is
#: read off the SDFG rather than assumed -- see :func:`test_induction_variable_decides_the_verdict`.
INDUCTION_VARIABLE_NESTS = ["s126", "s141"]


#: ``kernel -> ((parallel, total), (parallel, total))`` loop-nest levels of the WHOLE kernel,
#: fused against distributed, once every liftable loop has become a Map. The two induction-variable
#: kernels are absent because their answer depends on the IV passes, not on this one.
WHOLE_KERNEL_LEVELS = {
    "s2233": ((1, 3), (2, 4)),
    "s233": ((1, 3), (2, 4)),
    "s2275": ((2, 2), (3, 3)),
    "s235": ((1, 2), (2, 3)),
    "s2102": ((2, 2), (3, 3)),
}

N = dace.symbol("N")


def build(name, tag):
    """The corpus kernel ``name`` as a fresh, uniquely-named SDFG."""
    kernel = [k for k in tsvc.collect() if k.name == name + "_d_single"][0]
    return kernel, tsvc.to_sdfg(kernel, tag, simplify=True)


def nest_levels(sdfg):
    """``(parallel, total)`` loop-nest levels: a Map parameter is a parallel level, a
    ``LoopRegion`` counter a sequential one."""
    parallel = sum(len(n.map.params) for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))
    sequential = sum(
        1 for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion) and r.loop_variable
    )
    return parallel, parallel + sequential


def outer_kinds(sdfg):
    """``'map'`` / ``'loop'`` for the OUTERMOST level of every top-level nest, in block order."""
    kinds = []
    for block in sdfg.nodes():
        if isinstance(block, LoopRegion):
            kinds.append("loop")
        elif isinstance(block, SDFGState) and any(
            isinstance(n, nodes.MapEntry) and block.entry_node(n) is None for n in block.nodes()
        ):
            kinds.append("map")
    return kinds


def top_level_nests(sdfg):
    """How many separate nests the SDFG's top level holds."""
    return len(outer_kinds(sdfg))


def parallelize(sdfg):
    """Lift every loop the dependence analysis clears into a Map, and return ``sdfg``."""
    PatternMatchAndApplyRepeated([LoopToMap()]).apply_pass(sdfg, {})
    return sdfg


def only_loop(sdfg):
    """The SDFG's single top-level ``LoopRegion``."""
    return next(r for r in sdfg.nodes() if isinstance(r, LoopRegion))


def body_blocks(loop):
    """``loop``'s body blocks as a plain chain -- the granularity the distribution works at."""
    blocks = linear_blocks(loop)
    assert blocks is not None, "the body is not a plain chain, so nothing here applies"
    return blocks


def is_perfect_nest(loop):
    """Whether ``loop``'s body is exactly one block -- the perfect nest the later phases need, and
    the only shape whose two levels collapse into one 2-D map."""
    return len(loop.nodes()) == 1


def has_open_induction_variable(sdfg):
    """Whether any loop body edge still steps a counter (``k = k + 1``) -- an induction variable the IV passes have
    not closed. A symbol derived from the iterators (``k_minus_1 = i + j - 1``) is no counter. Observable, so a test
    never has to assume which state the tree is in."""
    return any(
        name in {str(sym) for sym in symbolic.pystr_to_symbolic(value).free_symbols}
        for region in sdfg.all_control_flow_regions(recursive=True)
        if isinstance(region, LoopRegion)
        for edge in region.edges()
        for name, value in edge.data.assignments.items()
    )


def close_induction_variables(sdfg):
    """Run the pipeline's IV-closing passes ahead of the distribution, exactly as the 'reduce' stage
    does before 'fission'."""
    SimplifyPass().apply_pass(sdfg, {})
    ClosedFormSubstitution().apply_pass(sdfg, {})
    return sdfg


def written_arrays(block):
    """The non-transient containers ``block`` writes, in first-seen order."""
    states = list(block.states()) if isinstance(block, LoopRegion) else [block]
    names = []
    for state in states:
        for node in state.data_nodes():
            if state.in_degree(node) > 0 and not state.sdfg.arrays[node.data].transient and node.data not in names:
                names.append(node.data)
    return names


def emitted_write_order(sdfg):
    """What each distributed nest writes, in EXECUTION order -- the emitted component order."""
    return [
        written_arrays(block)
        for block in sdutil.dfs_topological_sort(sdfg, [sdfg.start_block])
        if isinstance(block, LoopRegion)
    ]


def run_matches_reference(kernel, sdfg):
    """Whether ``sdfg`` reproduces the kernel's NumPy reference on one seeded input set."""
    arrays, call_kwargs = tsvc.make_inputs(kernel)
    expected = {name: arr.copy() for name, arr in arrays.items()}
    REFERENCES[kernel.name](**expected, **call_kwargs)
    got = {name: arr.copy() for name, arr in arrays.items()}
    sdfg.compile()(**got, **call_kwargs)
    return all(np.allclose(expected[name], got[name], equal_nan=True) for name in arrays)


def run_matches_untransformed(program, transformed, size=6, seed=11):
    """Whether ``transformed`` still computes what the untransformed program computes."""
    rng = np.random.default_rng(seed)
    names = [
        name for name, desc in program.to_sdfg(simplify=True).arglist().items() if isinstance(desc, dace.data.Array)
    ]
    inputs = {name: rng.random((size, size)) for name in names}

    reference = program.to_sdfg(simplify=True)
    expected = {name: arr.copy() for name, arr in inputs.items()}
    reference(**expected, N=size)
    got = {name: arr.copy() for name, arr in inputs.items()}
    transformed(**got, N=size)
    return all(np.allclose(expected[name], got[name]) for name in names)


# The sibling-nest shape: distribution is the only way to a second parallel level.


@pytest.mark.parametrize("name", SIBLING_NESTS)
def test_fused_sibling_nests_have_one_parallel_level_of_three(name):
    """Undistributed, the shared parent is blocked by the second child and the first child's own
    inner level by its own recurrence: of the three levels only one parallelizes."""
    kernel, sdfg = build(name, f"fused_{name}")
    assert nest_levels(parallelize(sdfg)) == (1, 3)
    assert top_level_nests(sdfg) == 1, "the fused form is one nest"


@pytest.mark.parametrize("name", SIBLING_NESTS)
def test_sibling_nests_distribute_into_two_nests(name):
    """``DistributeLoops`` splits the parent into one loop per dependence component, in program
    order: the two inner loops become two separate nests.

    This kernel says little about LEGALITY -- the children share only ``cc``, which both READ, so
    there is no cross-child dependence for any rule to get wrong. The adversarial nests further
    down are what decide the legality question."""
    kernel, sdfg = build(name, f"split_{name}")
    assert DistributeLoops().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    assert top_level_nests(sdfg) == 2
    assert nest_levels(sdfg) == (0, 4), "four sequential levels before any lift"


@pytest.mark.parametrize("name", SIBLING_NESTS)
def test_distribution_frees_a_second_parallel_level(name):
    """After the split each child parallelizes on the level the other one blocked: one nest becomes
    ``map i { loop j }``, the other ``loop i { map j }`` -- two parallel levels of four, against
    the one of three the fused nest reaches."""
    kernel, sdfg = build(name, f"levels_{name}")
    DistributeLoops().apply_pass(sdfg, {})
    parallelize(sdfg)
    sdfg.validate()
    assert nest_levels(sdfg) == (2, 4)
    assert sorted(outer_kinds(sdfg)) == ["loop", "map"], (
        "one nest must be outer-parallel and the other outer-sequential"
    )


@pytest.mark.parametrize("name", SIBLING_NESTS + SEPARABLE_IMPERFECT)
def test_distributed_kernels_preserve_values(name):
    """The split is only worth having if it is also correct."""
    kernel, sdfg = build(name, f"values_{name}")
    assert DistributeLoops().apply_pass(sdfg, {}) is not None
    parallelize(sdfg)
    sdfg.validate()
    assert run_matches_reference(kernel, sdfg)


# Legality alone decides: a separable pair splits even where it frees no parent level.


@pytest.mark.parametrize("name", SEPARABLE_IMPERFECT)
def test_separable_imperfect_nests_distribute_though_they_free_no_level(name):
    """``s2275`` / ``s235`` separate legally, and the parent level was already parallel for BOTH
    children, so the split frees nothing at that level. It happens anyway: canonicalization takes
    the finest legal partition and leaves the recombining to the fusion stages, because a
    "distribute only when it pays" rule is a cost decision and there is no cost model here."""
    kernel, sdfg = build(name, f"separable_{name}")
    assert DistributeLoops().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    assert top_level_nests(sdfg) == 2
    assert all(is_perfect_nest(r) for r in sdfg.nodes() if isinstance(r, LoopRegion)), (
        "each product must be a PERFECT nest -- that is the shape the later phases collapse"
    )


@pytest.mark.parametrize("name", sorted(WHOLE_KERNEL_LEVELS))
def test_whole_kernel_levels_fused_against_distributed(name):
    """The corpus scorecard: parallel and total loop-nest levels before and after the pass, for the
    five kernels whose answer this pass alone decides. Structure only -- no timing claim is made or
    implied."""
    fused_expected, split_expected = WHOLE_KERNEL_LEVELS[name]
    kernel, fused = build(name, f"wkfused_{name}")
    assert nest_levels(parallelize(fused)) == fused_expected

    kernel, split = build(name, f"wksplit_{name}")
    DistributeLoops().apply_pass(split, {})
    parallelize(split)
    split.validate()
    assert nest_levels(split) == split_expected


@pytest.mark.parametrize("name", sorted(WHOLE_KERNEL_LEVELS))
def test_pass_is_idempotent(name):
    """The finest legal partition is a fixpoint: a second application changes nothing."""
    kernel, sdfg = build(name, f"idem_{name}")
    DistributeLoops().apply_pass(sdfg, {})
    once = sdfg.to_json()
    DistributeLoops().apply_pass(sdfg, {})
    assert sdfg.to_json() == once


# A refused nest: a pass that refuses changes nothing.


def test_a_refused_nest_is_byte_identical():
    """A refusal must leave the SDFG exactly as it was: a child reads what the next one writes an iteration later."""
    sdfg = backward_carried.to_sdfg(simplify=True)
    before = sdfg.to_json()
    assert DistributeLoops().apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before, "a refusal mutated the SDFG"


def add_loop_writing(region, label, condition, var, init, update, index):
    loop = LoopRegion(label, condition, var, init, update)
    region.add_node(loop, is_start_block=region.number_of_nodes() == 0)
    body = loop.add_state(f"{label}_body", is_start_block=True)
    write = body.add_tasklet(f"{label}_write", {}, {"o": None}, "o = 1.0")
    body.add_edge(write, "o", body.add_write("a"), None, dace.Memlet(f"a[{index}]"))
    return loop


def trivial_loop_fixture():
    sdfg = dace.SDFG("trivial_loops")
    sdfg.add_array("a", [8], dace.float64)
    outer = add_loop_writing(sdfg, "outer", "i < 4", "i", "i = 0", "i = i + 1", "i")
    add_loop_writing(outer, "single", "j < 1", "j", "j = 0", "j = j + 1", "j")
    zero = add_loop_writing(sdfg, "zero", "k < 0", "k", "k = 0", "k = k + 1", "k")
    sdfg.add_edge(outer, zero, dace.InterstateEdge())
    wrapper = add_loop_writing(sdfg, "wrapper", "m < 3", "m", "m = 2", "m = m + 1", "m")
    add_loop_writing(wrapper, "inner", "n < 6", "n", "n = 5", "n = n + 1", "n - m")
    sdfg.add_edge(zero, wrapper, dace.InterstateEdge())
    sdfg.validate()
    return sdfg


def region_layout(sdfg):
    return [
        (region.label, [block.label for block in region.nodes()])
        for region in sdfg.all_control_flow_regions(recursive=True)
    ]


def test_trivial_loop_driver_eliminates_what_the_pattern_matcher_does_in_its_order():
    matched, driven = trivial_loop_fixture(), trivial_loop_fixture()
    applied = PatternMatchAndApplyRepeated([TrivialLoopElimination()]).apply_pass(matched, {})

    count = eliminate_trivial_loops(driven, {})

    driven.validate()
    assert count == len(applied["TrivialLoopElimination"]) == 4
    assert region_layout(driven) == region_layout(matched)
    assert [r.label for r in driven.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)] == ["outer"]


# Reproducer: canon kept LLR s2102 one imperfect nest (slow on the GPU, one thread per column): both children write
# ``aa``, which merged them without asking where
def test_a_shared_written_array_splits_when_every_conflict_is_in_one_iteration():
    """``s2102`` zeroes a column and then writes the diagonal element of that same column. Both children write
    ``aa``, but iteration ``i`` touches column ``i`` only, so every conflict is within one iteration and the zeros
    may all run first: the exact dependence test splits the nest, and the values do not change."""
    kernel, sdfg = build("s2102", "component_s2102")
    loop = only_loop(sdfg)
    assert linear_blocks(loop) is not None, "the body IS a plain two-block chain"
    groups = dependence_component_groups(loop)
    assert groups is not None and len(groups) == 2
    assert DistributeLoops().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    assert top_level_nests(sdfg) == 2
    assert run_matches_untransformed(kernel.program, sdfg)


@pytest.mark.parametrize("name", INDUCTION_VARIABLE_NESTS)
def test_induction_variable_decides_the_verdict(name):
    """``s126``'s ``k`` is incremented once per inner iteration AND once per outer iteration;
    ``s141`` reseeds ``k`` from ``i`` at the top of the body. While that counter sits on an
    interstate edge inside the body, ``flat_2d_array[k - 1]`` is not an affine function of the
    iteration and cloning the loop would run the increment once per clone -- so the body is refused
    for carrying an assignment at all, before any dependence question is asked. Once
    ``ClosedFormSubstitution`` closes ``k`` the blocker is gone and the nest distributes like
    any other.

    Which of the two states the tree is in is READ OFF THE SDFG rather than assumed: the IV passes
    are another module's, and this expectation must not depend on the order two people finished in.
    Values are checked in either state."""
    kernel, raw = build(name, f"ivraw_{name}")
    assert has_open_induction_variable(raw), "the counter starts on a body edge"
    before = raw.to_json()
    assert DistributeLoops().apply_pass(raw, {}) is None, "an open counter blocks the split"
    assert raw.to_json() == before

    kernel, sdfg = build(name, f"ivclosed_{name}")
    close_induction_variables(sdfg)
    still_open = has_open_induction_variable(sdfg)
    applied = DistributeLoops().apply_pass(sdfg, {})
    sdfg.validate()
    if still_open:
        assert applied is None, "the counter survived, so the body still carries an assignment"
    else:
        assert applied is not None, "the counter is closed, so the nest must distribute"
        assert all(is_perfect_nest(r) for r in sdfg.nodes() if isinstance(r, LoopRegion))
    assert run_matches_reference(kernel, sdfg)


# Synthetic nests: a child is a whole footprint per parent iteration, not a point.


@dace.program
def backward_carried(x: dace.float64[N, N], t: dace.float64[N, N], b: dace.float64[N, N]):
    """Child A READS ``x`` one PARENT iteration behind what child B WRITES.

    Fused, ``A(i)`` sees the column ``B(i - 1)`` just updated. Distributed, A runs to completion
    first and sees the ORIGINAL ``x`` throughout -- a dependence that runs BACKWARDS in the emitted
    order, so the two children may not be separated."""
    for i in range(1, N):
        for j in range(N):
            t[j, i] = x[j, i - 1] * 2.0
        for j in range(N):
            x[j, i] = b[j, i] + 1.0


@dace.program
def range_footprint(x: dace.float64[N, N], t: dace.float64[N], b: dace.float64[N, N]):
    """Child A writes a whole column SLICE per parent iteration. The footprint is a range, not an
    element pinned to ``i``, so nothing separates one parent iteration's writes from another's and
    the pair must stay together."""
    for i in range(N):
        x[:, i] = b[:, i] * 2.0
        for j in range(N):
            t[i] = t[i] + x[j, i]


@dace.program
def per_iteration_producer(x: dace.float64[N, N], t: dace.float64[N, N], b: dace.float64[N, N]):
    """Child A writes ``x[j, i]`` and child B reads exactly ``x[j, i]``: both pinned to the parent
    index, so each parent iteration owns its own column and A(i) is still the only writer B(i) can
    see after the split."""
    for i in range(N):
        for j in range(N):
            x[j, i] = b[j, i] + 1.0
        for j in range(N):
            t[j, i] = x[j, i] * 2.0


@dace.program
def chain_plus_independent(
    p: dace.float64[N, N], q: dace.float64[N, N], r: dace.float64[N, N], s: dace.float64[N, N], a: dace.float64[N, N]
):
    """FOUR children: an independent one FIRST, then a producer chain ``p -> q -> r``. Every
    dependence points forward and is per-iteration aligned, so all four separate."""
    for i in range(N):
        for j in range(N):
            s[j, i] = a[j, i] * 4.0
        for j in range(N):
            p[j, i] = a[j, i] + 1.0
        for j in range(N):
            q[j, i] = p[j, i] * 2.0
        for j in range(N):
            r[j, i] = q[j, i] + 3.0


@dace.program
def straddled_component(x: dace.float64[N, N], t: dace.float64[N, N], s: dace.float64[N, N], a: dace.float64[N, N]):
    """A component that STRADDLES an independent sibling: the first child reads ``x`` one parent
    iteration behind, the THIRD writes it, and the second is independent of both."""
    for i in range(1, N):
        for j in range(N):
            t[j, i] = x[j, i - 1] * 2.0
        for j in range(N):
            s[j, i] = a[j, i] * 4.0
        for j in range(N):
            x[j, i] = a[j, i] + 1.0


def test_parent_carried_cross_child_read_is_refused():
    """The adversarial case, and the one TSVC-2 does not contain.

    Child B writes an array child A reads one parent iteration behind, so the dependence runs
    backwards in the emitted order. A rule that merged only on a shared WRITTEN container would
    separate these two and be wrong -- a shared READ of what a sibling WRITES is a real
    dependence."""
    sdfg = backward_carried.to_sdfg(simplify=True)
    loop = only_loop(sdfg)
    blocks = body_blocks(loop)
    assert len(blocks) == 2
    assert dependence_component_groups(loop) is None, "but the cross-child dependence runs backwards"

    before = sdfg.to_json()
    assert DistributeLoops().apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before


def test_refused_split_would_have_changed_the_values():
    """The refusal is load-bearing, not incidental: performing it anyway changes ``t``.

    Distribution is applied here by hand, past the legality check, purely to show what the check is
    buying. ``x`` still comes out right -- only the reader diverges, which is what a backward
    cross-child dependence looks like when it is ignored."""
    size = 6
    rng = np.random.default_rng(3)
    x0, b0 = rng.random((size, size)), rng.random((size, size))

    reference = backward_carried.to_sdfg(simplify=True)
    ref_x, ref_t, ref_b = x0.copy(), np.zeros((size, size)), b0.copy()
    reference(x=ref_x, t=ref_t, b=ref_b, N=size)

    forced = backward_carried.to_sdfg(simplify=True)
    loop = only_loop(forced)
    LoopFission._fission_blocks(loop, [[block] for block in body_blocks(loop)])
    forced.validate()
    got_x, got_t, got_b = x0.copy(), np.zeros((size, size)), b0.copy()
    forced(x=got_x, t=got_t, b=got_b, N=size)

    assert np.allclose(got_x, ref_x), "the writer is unaffected either way"
    assert not np.allclose(got_t, ref_t), "the reader MUST diverge -- otherwise this pins nothing"


def test_a_split_keeps_the_symbols_an_edge_assigns_to_the_block_it_enters():
    """An edge's assignments feed the block it enters, so they travel with that block: here ``s`` enters ``b``,
    which starts its own loop, and ``t`` enters ``c``, whose predecessor in its group is no longer ``b``."""
    sdfg = dace.SDFG("split_keeps_edge_assignments")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("s", dace.float64)
    sdfg.add_symbol("t", dace.float64)
    for name in ("x", "y", "z", "w"):
        sdfg.add_array(name, ["N"], dace.float64)
    loop = LoopRegion("body_loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    blocks = []
    for label, out, value in (("a", "y", "1.0"), ("b", "z", "s"), ("c", "w", "t")):
        state = loop.add_state(label, is_start_block=not blocks)
        tasklet = state.add_tasklet(label, {}, {"o"}, f"o = {value}")
        state.add_edge(tasklet, "o", state.add_write(out), None, dace.Memlet(f"{out}[i]"))
        blocks.append(state)
    a, b, c = blocks
    loop.add_edge(a, b, dace.InterstateEdge(assignments={"s": "x[0]"}))
    loop.add_edge(b, c, dace.InterstateEdge(assignments={"t": "x[1]"}))

    LoopFission._fission_blocks(loop, [[a, c], [b]])
    sdfg.validate()
    assigned = {name for edge in sdfg.all_interstate_edges() for name in edge.data.assignments}
    assert {"s", "t"} <= assigned, "a split dropped the edge that assigns a symbol"

    size = 5
    x = np.arange(1.0, size + 1)
    y, z, w = np.zeros(size), np.zeros(size), np.zeros(size)
    sdfg(x=x, y=y, z=z, w=w, N=size)
    assert np.allclose(y, 1.0) and np.allclose(z, x[0]) and np.allclose(w, x[1])


def test_over_approximated_footprint_is_refused():
    """A child whose per-parent-iteration footprint is a RANGE cannot be shown disjoint from the
    next iteration's, so the pair stays together. The over-approximation refuses; it never assumes
    disjointness."""
    sdfg = range_footprint.to_sdfg(simplify=True)
    loop = only_loop(sdfg)
    assert linear_blocks(loop) is not None, "the body IS a plain two-block chain"
    assert dependence_component_groups(loop) is None

    before = sdfg.to_json()
    assert DistributeLoops().apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before


def test_per_iteration_producer_consumer_distributes_and_preserves_values():
    """A child READS what the other WRITES and the split is still legal, because both accesses are
    pinned to the parent index: each parent iteration owns its own column, so the consumer sees the
    producer's finished values either way."""
    sdfg = per_iteration_producer.to_sdfg(simplify=True)
    loop = only_loop(sdfg)
    groups = dependence_component_groups(loop)
    assert groups is not None and len(groups) == 2

    assert DistributeLoops().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    assert top_level_nests(sdfg) == 2
    assert run_matches_untransformed(per_iteration_producer, sdfg)


def test_four_children_split_in_program_order():
    """More than two children, which the corpus does not have. All four components separate, and
    the emitted order is the ORIGINAL block order -- pinned, because an unpinned choice among
    mutually incomparable components would only show up later as a seed-dependent difference."""
    sdfg = chain_plus_independent.to_sdfg(simplify=True)
    loop = only_loop(sdfg)
    groups = dependence_component_groups(loop)
    assert groups is not None and [len(g) for g in groups] == [1, 1, 1, 1]
    assert [written_arrays(block) for group in groups for block in group] == [["s"], ["p"], ["q"], ["r"]]

    assert DistributeLoops().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    assert emitted_write_order(sdfg) == [["s"], ["p"], ["q"], ["r"]]
    assert run_matches_untransformed(chain_plus_independent, sdfg)


def test_component_straddling_an_independent_sibling():
    """The first and THIRD children are one component -- the third writes what the first reads a
    parent iteration behind -- while the second is independent of both. The partition is over
    components, not over adjacent pairs, so the independent middle child is emitted AFTER the
    component that straddles it. Nothing depended on it being in between; the values prove it."""
    sdfg = straddled_component.to_sdfg(simplify=True)
    loop = only_loop(sdfg)
    groups = dependence_component_groups(loop)
    assert groups is not None
    assert [[written_arrays(block) for block in group] for group in groups] == [[["t"], ["x"]], [["s"]]]

    assert DistributeLoops().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    assert emitted_write_order(sdfg) == [["t", "x"], ["s"]]
    assert run_matches_untransformed(straddled_component, sdfg)


def test_distribution_order_is_stable_across_runs():
    """Determinism: the same input gives the same emitted component order every time. Ties among
    incomparable components resolve to program order, never to a set's iteration order."""
    orders = []
    for _ in range(3):
        sdfg = chain_plus_independent.to_sdfg(simplify=True)
        distribute_loops(sdfg)
        UniqueLoopIterators().apply_pass(sdfg, {})
        orders.append(emitted_write_order(sdfg))
    assert orders[0] == orders[1] == orders[2] == [["s"], ["p"], ["q"], ["r"]]


@dace.program
def row_max_and_sum(x: dace.float64[N, N], shifted: dace.float64[N, N], scaled: dace.float64[N, N]):
    mx = np.empty((N,), np.float64)
    for i in range(N):
        mx[i] = x[i, 0]
        for j in range(N):
            if x[i, j] > mx[i]:
                mx[i] = x[i, j]
    sm = np.empty((N,), np.float64)
    for i in range(N):
        sm[i] = 0
        for j in range(N):
            sm[i] = sm[i] + x[i, j]
    for i in range(N):
        for j in range(N):
            shifted[i, j] = x[i, j] - mx[i]
            scaled[i, j] = x[i, j] / sm[i]


def folded_containers(sdfg):
    """The containers each Reduce without an identity folds onto, at the end of its write's memlet path."""
    found = []
    for node, state in sdfg.all_nodes_recursive():
        if isinstance(node, dace.libraries.standard.Reduce) and node.folds_onto_output():
            found += [state.memlet_path(e)[-1].dst.data for e in state.out_edges(node)]
    return sorted(found)


def writers_of(sdfg, name):
    return [
        e.src
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.AccessNode) and node.data == name
        for e in state.in_edges(node)
        if not e.data.is_empty()
    ]


# Reproducer: tactics sdpa read uninitialized row max and row sum once distribution split their seeds off the
# reductions (2cc31c5efb): fusion folded each Reduce onto a fresh map-local copy, and the zero fill died as dead
def test_seeds_split_off_a_row_max_and_a_row_sum_reach_their_reductions():
    """Distribution splits ``mx[i] = x[i, 0]`` and ``sm[i] = 0`` off their reduction loops. Each lifts to a Reduce
    without an identity that folds onto the seeded container; fusion and dead-fill elimination must keep the seed
    in front of the fold. Negative data makes an unseeded max visible."""
    sdfg = row_max_and_sum.to_sdfg()
    canonicalize(sdfg)
    sdfg.validate()

    assert folded_containers(sdfg) == ["mx", "sm"]
    assert len(writers_of(sdfg, "sm")) >= 2, "the zero fill of sm is gone"
    n = 7
    x = np.random.default_rng(3).random((n, n)) - 2.0
    shifted, scaled = np.zeros((n, n)), np.zeros((n, n))
    sdfg(x=x, shifted=shifted, scaled=scaled, N=n)
    np.testing.assert_allclose(shifted, x - x.max(axis=1, keepdims=True), rtol=1e-12)
    np.testing.assert_allclose(scaled, x / x.sum(axis=1, keepdims=True), rtol=1e-12)


@pytest.mark.parametrize("name", SIBLING_NESTS)
# Reproducer: Passes that move blocks through add_node no longer run set_nested_sdfg_parent_references (bdf3ecd50e)
def test_distribution_keeps_the_cfg_list_of_a_fresh_reset(name, monkeypatch):
    """Each distribution clones the parent loop per group; ``add_node`` lists and re-homes every clone."""
    kernel, sdfg = build(name, f"cfg_{name}")
    resets = spy_on_resets(monkeypatch)
    assert DistributeLoops().apply_pass(sdfg, {}) is not None
    monkeypatch.undo()
    assert resets == []
    assert top_level_nests(sdfg) == 2
    assert_tree_matches_a_reset(sdfg)
    sdfg.validate()


# The partition rule on hand-built dependence lists: forward dependences order, backward flow orders its
# destination first, unknown ones couple, output dependences only order, cycles merge, ties break by least index.


def statements(count: int) -> list[Statement]:
    """Bare schedulable units: the partition only reads indices, never the nodes."""
    return [Statement(node=nodes.Tasklet(f"t{index}"), reads=(), writes=()) for index in range(count)]


def flow(src: int, dst: int, distance: tuple[sp.Basic, ...] | None) -> Dependence:
    """A flow dependence with a hand-picked distance."""
    return Dependence(src, dst, DepKind.FLOW, distance)


def anti(src: int, dst: int, distance: tuple[sp.Basic, ...] | None) -> Dependence:
    """An anti dependence with a hand-picked distance."""
    return Dependence(src, dst, DepKind.ANTI, distance)


def test_clean_split_needs_a_known_forward_distance():
    """The split rule, one case per row: unknown and backward couple, the rest order. Anti
    distances arrive ``(src - dst)``-signed (against the ``dependences`` docstring), so a backward
    anti dependence reports positive and a read-ahead one negative."""
    assert not splits_cleanly(DepKind.FLOW, None)
    assert splits_cleanly(DepKind.FLOW, (sp.Integer(0),))
    assert splits_cleanly(DepKind.FLOW, (sp.Integer(2),))
    assert not splits_cleanly(DepKind.FLOW, (sp.Integer(-1),))
    assert not splits_cleanly(DepKind.FLOW, (N - 1,))
    assert not splits_cleanly(DepKind.ANTI, None)
    assert splits_cleanly(DepKind.ANTI, (sp.Integer(0),))
    assert splits_cleanly(DepKind.ANTI, (sp.Integer(-2),))
    assert not splits_cleanly(DepKind.ANTI, (sp.Integer(1),))


def test_no_dependences_gives_singletons_in_order():
    """Independent statements each get their own loop, in program order."""
    assert components(statements(3), []) == [[0], [1], [2]]


def test_zero_flow_orders():
    """A same-iteration hand-off runs the producer loop before the consumer loop."""
    assert components(statements(2), [flow(0, 1, (sp.Integer(0),))]) == [[0], [1]]


def test_forward_carried_flow_orders():
    """A consumer reading an earlier iteration's write still runs after the producer loop."""
    assert components(statements(2), [flow(0, 1, (sp.Integer(1),))]) == [[0], [1]]


def test_unknown_flow_couples():
    """An unpinned footprint may read a later iteration's write, so the pair stays fused."""
    assert components(statements(2), [flow(0, 1, None)]) == [[0, 1]]


def test_backward_flow_orders_destination_first():
    """A consumer reading a LATER iteration's write runs BEFORE its producer: in the fused loop
    it reads the pre-loop value, so the consumer-first order reproduces it (read-ahead)."""
    assert components(statements(2), [flow(0, 1, (sp.Integer(-1),))]) == [[1], [0]]


def test_zero_anti_orders():
    """A same-iteration read-then-write keeps its order across two loops."""
    assert components(statements(2), [anti(0, 1, (sp.Integer(0),))]) == [[0], [1]]


def test_backward_anti_couples():
    """A reader of a write from an earlier iteration stays fused with its writer. The dependence
    reports ``(src - dst)``, so the backward carry arrives positive."""
    assert components(statements(2), [anti(0, 1, (sp.Integer(1),))]) == [[0, 1]]


def test_forward_anti_orders():
    """A read-ahead anti dependence reports negative and keeps its order across two loops."""
    assert components(statements(2), [anti(0, 1, (sp.Integer(-1),))]) == [[0], [1]]


def test_unknown_anti_couples():
    """An unpinned read-then-write may read across iterations, so the pair stays fused."""
    assert components(statements(2), [anti(0, 1, None)]) == [[0, 1]]


def test_output_only_orders():
    """Two writes to one container only order: the later write wins either way."""
    assert components(statements(2), [Dependence(0, 1, DepKind.OUTPUT, None)]) == [[0], [1]]


def test_self_dependences_do_not_couple():
    """A statement's dependence on itself never fuses it with another statement."""
    assert components(statements(2), [flow(0, 0, None), flow(1, 1, None)]) == [[0], [1]]


def test_cycle_merges():
    """Mutually dependent statements are one component, whichever way each edge points."""
    assert components(statements(2), [flow(0, 1, (sp.Integer(0),)), flow(1, 0, (sp.Integer(0),))]) == [[0, 1]]


def test_straddle_keeps_the_tie_after_the_component():
    """The coupled pair straddling an independent statement emits first: the tie breaks by least
    member index, so the independent middle statement never interleaves the component."""
    assert components(statements(3), [anti(0, 2, (sp.Integer(1),))]) == [[0, 2], [1]]


# Corpus nests, copied from tests/passes/canonicalize/dependences_test.py.


@dace.program
def forward_carried(x: dace.float64[N, N], y: dace.float64[N, N], b: dace.float64[N, N]):
    for i in range(1, N):
        for j in range(N):
            x[j, i] = b[j, i] + 1.0
        for j in range(N):
            y[j, i] = x[j, i - 1] * 2.0


def test_distributes_forward_carried():
    """The forward-carried hand-off splits: the consumer reads finished values either way."""
    sdfg = forward_carried.to_sdfg(simplify=True)
    assert DistributeLoops().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    assert top_level_nests(sdfg) == 2
    assert emitted_write_order(sdfg) == [["x"], ["y"]]
    assert run_matches_untransformed(forward_carried, sdfg)


@dace.program
def guarded_recurrence(x: dace.float64[N, N], y: dace.float64[N, N], b: dace.float64[N, N]):
    for i in range(N):
        if i == 0:
            for j in range(N):
                x[i, j] = b[i, j]
        else:
            for k in range(N):
                x[i, k] = 0.5 * x[i - 1, k] + b[i, k]
        for m in range(N):
            y[i, m] = x[i, m] * 2.0


def test_distributes_a_reader_of_a_guarded_recurrence():
    """The loops inside a conditional bind their own iterators: ``x[i, k]`` written there and ``x[i, m]`` read after it
    meet in the same ``i``, so the reader leaves the recurrence."""
    sdfg = guarded_recurrence.to_sdfg(simplify=True)
    groups = dependence_component_groups(only_loop(sdfg))
    assert groups is not None and [len(group) for group in groups] == [1, 1]
    assert DistributeLoops().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    assert top_level_nests(sdfg) == 2
    assert run_matches_untransformed(guarded_recurrence, sdfg)


@dace.program
def raveled_row_table(a: dace.float64[N_RAVEL, 2, M_RAVEL], out: dace.float64[2 * M_RAVEL]):
    for j in range(N_RAVEL):
        table = np.empty((2, M_RAVEL), dtype=np.float64)
        for r in range(2):
            for k in range(M_RAVEL):
                table[r, k] = a[j, r, k] * 2.0
        flat = table.ravel().copy()
        for k in range(2 * M_RAVEL):
            out[k] = out[k] * 0.5 + flat[k]


# Reproducer: the copy names ``flat`` alone, so the read of ``table`` was no dependence: QE vexx's band-pair loop split
# into one loop that read ``__inl3_contrib`` and a later one that filled it
def test_a_copy_that_names_only_its_target_still_reads_its_source():
    sdfg = raveled_row_table.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True)
    a = np.random.default_rng(6).random((4, 2, 5))
    out, expected = np.ones(10), np.ones(10)
    for row in a:
        expected = expected * 0.5 + 2.0 * row.ravel()
    sdfg(a=a, out=out, N_RAVEL=4, M_RAVEL=5)
    np.testing.assert_allclose(out, expected)


def test_a_loop_that_stays_whole_is_analysed_once(monkeypatch):
    """The first round repeats neither the split nor the guard motion that just left the graph as it was."""

    @dace.program
    def recurrence(x: dace.float64[20]):
        for i in range(1, 20):
            x[i] = x[i - 1] * 0.5 + x[i]

    sdfg = recurrence.to_sdfg(simplify=True)
    asked = []
    judge = loop_distribution.dependence_component_groups

    def counted(loop, *args, **kwargs):
        asked.append(loop)
        return judge(loop, *args, **kwargs)

    monkeypatch.setattr(loop_distribution, "dependence_component_groups", counted)
    DistributeLoops().distribution_fixpoint(sdfg, weakref.WeakSet(), {})
    assert len(asked) == 1


@dace.program
def range_handoff(
    a: dace.float64[8, 5],
    b: dace.float64[8, 5],
    c: dace.float64[8, 5],
    x: dace.float64[8],
    y: dace.float64[8],
    f: dace.int64,
):
    for i in range(1, 8):
        x[i] = y[i - 1] + 1
        if f > 0:
            a[i, :] = b[i, :]
        if f > 1:
            c[i, :] = a[i, :]
            y[i] = x[i] * 2


# Reproducer (never remove): the solver's "apart across iterations" dropped the hand-off of ``a[i, :]`` within one
# iteration, and the loop reading ``a`` ran before the loop writing it.
def test_ranges_handed_over_within_an_iteration_stay_ordered():
    reference = range_handoff.to_sdfg(simplify=True)
    reference.name = "range_handoff_ref"
    sdfg = range_handoff.to_sdfg(simplify=True)
    canonicalize(sdfg)
    b = np.arange(40.0).reshape(8, 5) + 1
    want = {name: np.zeros((8, 5)) for name in "ac"} | {name: np.zeros(8) for name in "xy"}
    have = {name: value.copy() for name, value in want.items()}
    reference(**want, b=b, f=2)
    sdfg(**have, b=b, f=2)
    for name, value in want.items():
        np.testing.assert_array_equal(have[name], value)


def descending_handoff(offset: int) -> dace.SDFG:
    """``for i = 10 .. 1: {a[i, :] = b[i, :] + 1}; {c[i, :] = a[i + offset, :] * 2}`` and ``last[0] = i`` behind it."""
    sdfg = dace.SDFG("descending_handoff")
    for name in "abc":
        sdfg.add_array(name, [12, 6], dace.float64)
    sdfg.add_array("last", [1], dace.int64)
    outer = LoopRegion("outer", "i > 0", "i", "i = 10", "i = i - 1")
    sdfg.add_node(outer, is_start_block=True)
    blocks = []
    for label, source, index, target, code in (
        ("p", "b", "i", "a", "v + 1"),
        ("q", "a", f"i + {offset}", "c", "v * 2"),
    ):
        inner = LoopRegion(label, "j < 6", "j", "j = 0", "j = j + 1")
        outer.add_node(inner, is_start_block=not blocks)
        state = inner.add_state(f"{label}s", is_start_block=True)
        tasklet = state.add_tasklet(label, {"v"}, {"o"}, f"o = {code}")
        state.add_edge(state.add_read(source), None, tasklet, "v", dace.Memlet(f"{source}[{index}, j]"))
        state.add_edge(tasklet, "o", state.add_write(target), None, dace.Memlet(f"{target}[i, j]"))
        blocks.append(inner)
    outer.add_edge(*blocks, dace.InterstateEdge())
    tail = sdfg.add_state_after(outer, "tail")
    tasklet = tail.add_tasklet("keep", {}, {"o"}, "o = i")
    tail.add_edge(tasklet, "o", tail.add_write("last"), None, dace.Memlet("last[0]"))
    return sdfg


# Reproducer (never remove): a distance in the iterator's values was read as one in iterations, so on a descending loop
# the reader ran first.
@pytest.mark.parametrize("offset", [1, -1])
def test_a_descending_loop_orders_by_iterations(offset):
    reference, sdfg = descending_handoff(offset), descending_handoff(offset)
    reference.name = "descending_handoff_ref"
    distribute_loops(sdfg)
    b = np.arange(72.0).reshape(12, 6)
    want = {"a": np.zeros((12, 6)), "c": np.zeros((12, 6)), "last": np.zeros(1, np.int64)}
    have = {name: value.copy() for name, value in want.items()}
    reference(**want, b=b)
    sdfg(**have, b=b)
    for name, value in want.items():
        np.testing.assert_array_equal(have[name], value)


@dace.program
def overwritten_later(z: dace.float64[20, 4], x: dace.float64[20, 4], y: dace.float64[20, 4]):
    for i in range(1, 19):
        for j in range(4):
            z[i - 1, j] = x[i, j]
        for j in range(4):
            z[i, j] = y[i, j]


@dace.program
def overwrites_earlier(z: dace.float64[20, 4], x: dace.float64[20, 4], y: dace.float64[20, 4]):
    for i in range(1, 19):
        for j in range(4):
            z[i, j] = x[i, j]
        for j in range(2):
            z[i - 1, j] = y[i, j]


# Reproducer (never remove): two writers of one array were ordered as written whatever their distance, so the loop
# whose writes come first ran last and its values survived.
@pytest.mark.parametrize("program", [overwritten_later, overwrites_earlier])
def test_two_writers_keep_the_last_value(program):
    reference = program.to_sdfg(simplify=True)
    reference.name = f"{reference.name}_ref"
    sdfg = program.to_sdfg(simplify=True)
    assert distribute_loops(sdfg) >= 1
    rng = np.random.default_rng(3)
    x, y = rng.random((20, 4)), rng.random((20, 4))
    want, have = np.zeros((20, 4)), np.zeros((20, 4))
    reference(z=want, x=x, y=y)
    sdfg(z=have, x=x, y=y)
    np.testing.assert_array_equal(have, want)


@dace.program
def conditional_later_writer(z: dace.float64[20], x: dace.float64[20], y: dace.float64[20]):
    for i in range(1, 19):
        z[9] = x[i]
        if i < 9:
            z[9] = y[i]


# Reproducer (never remove): a later writer of a fixed element was taken to write it in every iteration, so its loop
# ran last and its value survived although the branch was not taken at the end.
def test_a_conditional_later_writer_does_not_overtake():
    reference = conditional_later_writer.to_sdfg(simplify=True)
    reference.name = "conditional_later_writer_ref"
    sdfg = conditional_later_writer.to_sdfg(simplify=True)
    distribute_loops(sdfg)
    rng = np.random.default_rng(3)
    x, y = rng.random(20), rng.random(20)
    want, have = np.zeros(20), np.zeros(20)
    reference(z=want, x=x, y=y)
    sdfg(z=have, x=x, y=y)
    np.testing.assert_array_equal(have, want)


@dace.program
def read_beside_a_diagonal(x: dace.float64[14, 14], y: dace.float64[6, 6], h: dace.float64[14]):
    for i in range(6):
        for j in range(1, i + 1):
            x[j + i, j + i] = h[j]
        for j in range(1, 6):
            y[i, j] = x[j, j + i]


# Reproducer (never remove): the two inner loops of one name were taken to be at one value where their points meet, so
# the read of ``x[j, j + i]`` looked like one of the same iteration and ran after every write of the diagonal.
def test_two_inner_iterators_of_one_name_run_apart():
    sdfg = read_beside_a_diagonal.to_sdfg(simplify=True)
    distribute_loops(sdfg)
    h = np.random.default_rng(3).random(14)
    x = np.ones((14, 14))
    want_x, want_y = x.copy(), np.zeros((6, 6))
    for i in range(6):
        for j in range(1, i + 1):
            want_x[j + i, j + i] = h[j]
        for j in range(1, 6):
            want_y[i, j] = want_x[j, j + i]
    have_y = np.zeros((6, 6))
    sdfg(x=x, y=have_y, h=h)
    np.testing.assert_array_equal(x, want_x)
    np.testing.assert_array_equal(have_y, want_y)


@dace.program
def mirrored_fill(a: dace.float64[12, 12], h: dace.float64[12, 12]):
    for i in range(12):
        for j in range(i, 12):
            a[i, j] = h[j, i]
        for j in range(i, 12):
            a[j, i] = h[j, i]


# Reproducer (never remove): a triangle and its mirror meet on the diagonal alone, in one iteration of ``i``, which the
# points ``a[i, j]`` and ``a[j, i]`` do not show: the order of the two writes was unknown and the loop stayed whole.
def test_a_triangle_and_its_mirror_split():
    sdfg = mirrored_fill.to_sdfg(simplify=True)
    assert distribute_loops(sdfg) >= 1
    assert sum(isinstance(r, LoopRegion) and r.loop_variable == "i" for r in sdfg.all_control_flow_regions()) == 2
    h = np.random.default_rng(3).random((12, 12))
    want = np.zeros((12, 12))
    for i in range(12):
        for j in range(i, 12):
            want[i, j] = want[j, i] = h[j, i]
    have = np.zeros((12, 12))
    sdfg(a=have, h=h)
    np.testing.assert_array_equal(have, want)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
