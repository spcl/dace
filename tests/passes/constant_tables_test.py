# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``ConstantTables``: a table filled once with literals becomes an SDFG constant (any other write keeps it a container),
and a constant lookup table reads as its values, so no index is read from data."""

import ast

import numpy as np
import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.graph import SubgraphView
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation import helpers as xfh
from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.canonicalize.pipeline import canonicalize, run_structural_cleanup
from dace.transformation.passes.constant_tables import (
    ConstantTables,
    DecidedConditions,
    affine_table,
    constant_assignment,
    fold_literal_fills,
    read_constant_tables,
)
from dace.transformation.passes.finalize.finalize import unroll_short_loops

N = 8
TABLE = (1, 2, 1, 2, 0)


def lookup(sdfg: dace.SDFG, state: dace.SDFGState) -> None:
    """``out[i] = iphase[i % 5]`` in ``state``."""
    state.add_mapped_tasklet(
        "lookup",
        {"i": f"0:{N}"},
        {"t": dace.Memlet("iphase[i % 5]")},
        "o = t",
        {"o": dace.Memlet("out[i]")},
        external_edges=True,
    )


def table_then_lookup(overwrite: bool = False, nested: bool = False, looped: bool = False) -> dace.SDFG:
    """``iphase[0:5] = 1, 2, 1, 2, 0`` by input-less tasklets, then ``out[i] = iphase[i % 5]``, in a nested SDFG
    that receives the table when ``nested``; ``overwrite`` writes ``iphase[0]`` again in the second state, and
    ``looped`` fills the table in a loop of two iterations."""
    options = {"overwritten": overwrite, "nested": nested, "looped": looped}
    sdfg = dace.SDFG("_".join(["table_then_lookup", *(name for name, is_set in options.items() if is_set)]))
    sdfg.add_array("iphase", [5], dace.int32, transient=True)
    sdfg.add_array("out", [N], dace.int32)
    if looped:
        filled = LoopRegion("twice", "r < 2", "r", "r = 0", "r = r + 1")
        sdfg.add_node(filled, is_start_block=True)
        fill = filled.add_state("fill", is_start_block=True)
    else:
        filled = fill = sdfg.add_state("fill", is_start_block=True)
    table = fill.add_write("iphase")
    for index, value in enumerate(TABLE):
        tasklet = fill.add_tasklet(f"set_{index}", {}, {"o"}, f"o = {value}")
        fill.add_edge(tasklet, "o", table, None, dace.Memlet(f"iphase[{index}]"))
    use = sdfg.add_state("use")
    sdfg.add_edge(filled, use, dace.InterstateEdge())
    if overwrite:
        tasklet = use.add_tasklet("reset", {}, {"o"}, "o = 7")
        use.add_edge(tasklet, "o", use.add_write("iphase"), None, dace.Memlet("iphase[0]"))
        use = sdfg.add_state_after(use, "lookup")
    if nested:
        body = dace.SDFG("body")
        body.add_array("iphase", [5], dace.int32)
        body.add_array("out", [N], dace.int32)
        lookup(body, body.add_state())
        node = use.add_nested_sdfg(body, {"iphase"}, {"out"})
        use.add_edge(use.add_read("iphase"), None, node, "iphase", dace.Memlet("iphase[0:5]"))
        use.add_edge(node, "out", use.add_write("out"), None, dace.Memlet(f"out[0:{N}]"))
    else:
        lookup(sdfg, use)
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("nested", [False, True])
def test_a_literal_table_becomes_a_constant_and_computes_the_same(nested: bool):
    sdfg = table_then_lookup(nested=nested)

    assert Pipeline([ConstantTables(expand=False)]).apply_pass(sdfg, {})

    assert "iphase" in sdfg.constants
    assert np.array_equal(sdfg.constants["iphase"], np.array(TABLE, dtype=np.int32))
    assert not any(n.label.startswith("set_") for n, _ in sdfg.all_nodes_recursive())
    out = np.zeros(N, dtype=np.int32)
    sdfg(out=out)
    assert np.array_equal(out, np.array([TABLE[i % 5] for i in range(N)], dtype=np.int32))


def test_an_outlined_reader_of_the_constant_still_compiles_and_computes_the_same():
    """Outlining the lookup into a nested SDFG reads the constant there, not through a connector of its name, while
    a later state still reads it outside."""
    sdfg = table_then_lookup()
    outlined = list(sdfg.states())
    sdfg.add_array("first", [1], dace.int32)
    after = sdfg.add_state_after(outlined[-1], "after")
    tasklet = after.add_tasklet("first", {"t"}, {"o"}, "o = t")
    after.add_edge(after.add_read("iphase"), None, tasklet, "t", dace.Memlet("iphase[1]"))
    after.add_edge(tasklet, "o", after.add_write("first"), None, dace.Memlet("first[0]"))
    assert Pipeline([ConstantTables(expand=False)]).apply_pass(sdfg, {})

    nested = xfh.nest_sdfg_subgraph(sdfg, SubgraphView(sdfg, outlined))

    node = next(n for n in nested.nodes() if isinstance(n, dace.nodes.NestedSDFG))
    assert "iphase" not in node.in_connectors
    out, first = np.zeros(N, dtype=np.int32), np.zeros(1, dtype=np.int32)
    sdfg(out=out, first=first)
    assert np.array_equal(out, np.array([TABLE[i % 5] for i in range(N)], dtype=np.int32))
    assert first[0] == TABLE[1]


def lookup_in_a_kernel_scheduled_by_hand() -> dace.SDFG:
    """The lookup of the folded table as a kernel, without the offloading, which gives a constant a device copy."""
    sdfg = table_then_lookup()
    fold_literal_fills(sdfg)
    for name in ("iphase", "out"):
        sdfg.arrays[name].storage = dace.StorageType.GPU_Global
    entry = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))
    entry.map.schedule = dace.ScheduleType.GPU_Device
    return sdfg


@pytest.mark.parametrize("implementation", ["legacy", "experimental"])
def test_a_folded_table_read_in_a_kernel_is_declared_there_and_not_passed(implementation: str):
    sdfg = lookup_in_a_kernel_scheduled_by_hand()
    with (
        dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation),
        dace.config.set_temporary("compiler", "cuda", "backend", value="cuda"),
    ):
        device = next(obj.clean_code for obj in sdfg.generate_code() if obj.title == "CUDA")
    kernel = device[device.index("__global__") :]
    assert "int iphase[5] = {" in kernel, kernel
    signature = kernel[: kernel.index("{")]
    assert "iphase" not in signature, signature


@pytest.mark.gpu
@pytest.mark.parametrize("implementation", ["legacy", "experimental"])
def test_a_kernel_scheduled_by_hand_reads_the_folded_table(implementation: str):
    import cupy  # Only present on GPU runners.

    out = cupy.zeros(N, dtype=cupy.int32)
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        lookup_in_a_kernel_scheduled_by_hand()(out=out)
    assert cupy.asnumpy(out).tolist() == [TABLE[i % 5] for i in range(N)]


def test_a_table_filled_in_a_loop_becomes_a_constant_and_computes_the_same():
    """Every iteration writes the same literals and nothing else writes the table."""
    sdfg = table_then_lookup(looped=True)
    assert fold_literal_fills(sdfg) == ["iphase"]
    sdfg.validate()
    assert sdfg.constants["iphase"].tolist() == list(TABLE)
    out = np.zeros(N, dtype=np.int32)
    sdfg(out=out)
    assert out.tolist() == [TABLE[i % 5] for i in range(N)]


def test_a_table_filled_in_a_loop_and_written_again_stays_a_container():
    sdfg = table_then_lookup(looped=True, overwrite=True)
    assert fold_literal_fills(sdfg) == []
    assert "iphase" not in sdfg.constants
    out = np.zeros(N, dtype=np.int32)
    sdfg(out=out)
    assert out.tolist() == [(7, *TABLE[1:])[i % 5] for i in range(N)]


def test_a_table_written_again_stays_a_container():
    sdfg = table_then_lookup(overwrite=True)

    assert Pipeline([ConstantTables(expand=False)]).apply_pass(sdfg, {}) is None

    assert "iphase" not in sdfg.constants


def test_a_literal_read_of_a_table_on_an_edge_becomes_its_value():
    sdfg = dace.SDFG("table_read_on_edge")
    sdfg.add_constant("table", np.array(TABLE, dtype=np.int32))
    first = sdfg.add_state(is_start_block=True)
    edge = sdfg.add_edge(first, sdfg.add_state(), dace.InterstateEdge(assignments={"k": "(table[3])", "n": "table[i]"}))

    assert read_constant_tables(sdfg) == 1

    assert edge.data.assignments == {"k": str(TABLE[3]), "n": "table[i]"}


# Reproducer: an unrolled copy read a table at a literal expression and kept the table (CloudSC iphase, ault 926828)
def test_a_read_at_a_literal_expression_becomes_its_value():
    """An unrolled CloudSC species loop reads ``iphase[4 - 1]`` in its branch conditions: the index is a literal, so
    the read is the element; ``iphase`` and ``imelt`` stayed tables read in every copy."""
    sdfg = dace.SDFG("table_read_at_expression")
    sdfg.add_constant("table", np.array(TABLE, dtype=np.int32))
    first = sdfg.add_state(is_start_block=True)
    edge = sdfg.add_edge(
        first, sdfg.add_state(), dace.InterstateEdge(assignments={"k": "table[4 - 1]", "n": "table[i - 1]"})
    )

    assert read_constant_tables(sdfg) == 1

    assert edge.data.assignments == {"k": str(TABLE[3]), "n": "table[i - 1]"}


def test_a_two_dimensional_literal_table_becomes_a_constant_of_its_shape():
    sdfg = dace.SDFG("table_2d")
    sdfg.add_array("grid", [2, 3], dace.int32, transient=True)
    sdfg.add_array("out", [2, 3], dace.int32)
    fill = sdfg.add_state("fill", is_start_block=True)
    table = fill.add_write("grid")
    for i in range(2):
        for j in range(3):
            tasklet = fill.add_tasklet(f"set_{i}_{j}", {}, {"o"}, f"o = {10 * i + j}")
            fill.add_edge(tasklet, "o", table, None, dace.Memlet(f"grid[{i}, {j}]"))
    use = sdfg.add_state_after(fill, "use")
    use.add_mapped_tasklet(
        "copy",
        {"i": "0:2", "j": "0:3"},
        {"t": dace.Memlet("grid[i, j]")},
        "o = t",
        {"o": dace.Memlet("out[i, j]")},
        external_edges=True,
    )

    assert Pipeline([ConstantTables(expand=False)]).apply_pass(sdfg, {})

    expected = np.array([[0, 1, 2], [10, 11, 12]], dtype=np.int32)
    assert np.array_equal(sdfg.constants["grid"], expected)
    out = np.zeros((2, 3), dtype=np.int32)
    sdfg(out=out)
    assert np.array_equal(out, expected)


def melt_species_loop(named_by_destination: bool, as_tasklet: bool = False, compared: bool = False) -> dace.SDFG:
    """CloudSC's melt loop: ``for jm in range(5): if iphase[jm] == 2: q[imelt[jm]] += 1``, the guard read through a
    copy into a scalar, its memlet naming the table or the scalar; ``imelt`` names vapour's partner ``-99``, which only
    a dead branch reads. ``compared`` computes the guard in a tasklet, ``phase = iphase[jm] == 2``."""
    sdfg = dace.SDFG("melt_species")
    sdfg.add_array("q", [5], dace.float64)
    for name, values in (("iphase", TABLE), ("imelt", (1, 2, 3, 2, -99))):
        sdfg.add_array(name, [5], dace.int32, transient=True)
        sdfg.add_constant(name, np.array(values, dtype=np.int32), sdfg.arrays[name])
    sdfg.add_scalar("phase", dace.bool_ if compared else dace.int32, transient=True)
    sdfg.add_symbol("jmelt", dace.int32)
    loop = LoopRegion("species", "jm < 5", "jm", "jm = 0", "jm = jm + 1")
    sdfg.add_node(loop, is_start_block=True)
    read = loop.add_state("read_phase", is_start_block=True)
    copy = (
        dace.Memlet(data="phase", subset="0", other_subset="jm") if named_by_destination else dace.Memlet("iphase[jm]")
    )
    if as_tasklet or compared:
        load = read.add_tasklet(
            "copy_iphase", {"__in"}, {"__out"}, "__out = (__in == 2)" if compared else "__out = __in"
        )
        read.add_edge(read.add_read("iphase"), None, load, "__in", dace.Memlet("iphase[jm]"))
        read.add_edge(load, "__out", read.add_write("phase"), None, dace.Memlet("phase[0]"))
    else:
        read.add_nedge(read.add_read("iphase"), read.add_write("phase"), copy)
    melts = ConditionalBlock("melts")
    loop.add_node(melts)
    loop.add_edge(read, melts, dace.InterstateEdge())
    body = ControlFlowRegion("melt_body", sdfg=sdfg)
    melts.add_branch(CodeBlock("phase" if compared else "phase == 2"), body)
    pick = body.add_state("pick", is_start_block=True)
    add = body.add_state("add")
    body.add_edge(pick, add, dace.InterstateEdge(assignments={"jmelt": "imelt[jm]"}))
    tasklet = add.add_tasklet("add", {"a"}, {"b"}, "b = a + 1.0")
    add.add_edge(add.add_read("q"), None, tasklet, "a", dace.Memlet("q[jmelt]"))
    add.add_edge(tasklet, "b", add.add_write("q"), None, dace.Memlet("q[jmelt]"))
    return sdfg


# Reproducer: cloudsc_monolith's CPU canon failed to compile, ``Memlet subset negative out-of-bounds`` at
# ``zqxfg[__i0_lane, -99, __i1_lane]``: the unrolled melt copy of vapour read ``imelt[4] = -99`` under a guard
# ``iphase[4] == 2`` read through a scalar, which nothing folded, so the dead copy stayed
@pytest.mark.parametrize("named_by_destination", [False, True])
def test_an_unrolled_copy_whose_table_guard_is_false_goes_with_its_out_of_bounds_index(named_by_destination: bool):
    sdfg = melt_species_loop(named_by_destination)
    unroll_short_loops(sdfg)
    run_structural_cleanup(sdfg)
    sdfg.validate()
    q = np.zeros(5)
    sdfg(q=q)
    assert np.array_equal(q, [0.0, 0.0, 2.0, 0.0, 0.0])


# Reproducer: since one-element copies are canonical tasklets, the guard's scalar came from ``__out = __in`` and
# nothing folded it; cloudsc_monolith's CPU finalize failed again at ``zsolqa[__i0_lane, -99, 4, __i1_lane]``
def test_a_table_guard_read_through_a_copy_tasklet_folds():
    sdfg = melt_species_loop(False, as_tasklet=True)
    unroll_short_loops(sdfg)
    run_structural_cleanup(sdfg)
    sdfg.validate()
    q = np.zeros(5)
    sdfg(q=q)
    assert np.array_equal(q, [0.0, 0.0, 2.0, 0.0, 0.0])


# Reproducer: data guards are scalars, so the guard ``iphase[4] == 2`` is a tasklet ``__out = (0 == 2)`` once the table
# read folds, and nothing read it: the dead copy of vapour kept ``imelt[4] = -99`` and the SDFG did not validate
def test_a_table_guard_compared_in_a_tasklet_folds():
    sdfg = melt_species_loop(False, compared=True)
    ConstantTables().apply_pass(sdfg, {})
    run_structural_cleanup(sdfg)
    sdfg.validate()
    q = np.zeros(5)
    sdfg(q=q)
    assert np.array_equal(q, [0.0, 0.0, 2.0, 0.0, 0.0])


def test_a_table_guard_read_into_a_symbol_folds():
    """The frontend reads ``iphase[jm]`` into a symbol on the edge into the branch; its literal was not looked up."""
    sdfg = melt_species_loop(False)
    sdfg.replace("phase", "phase_symbol")
    (read,) = [s for s in sdfg.states() if s.label == "read_phase"]
    read.remove_nodes_from(read.nodes())
    sdfg.remove_data("phase_symbol")
    sdfg.add_symbol("phase_symbol", dace.int32)
    (into_branch,) = read.parent_graph.out_edges(read)
    into_branch.data.assignments["phase_symbol"] = "iphase[jm]"
    ConstantTables().apply_pass(sdfg, {})
    blocks = [b for b in sdfg.all_control_flow_blocks() if isinstance(b, ConditionalBlock)]
    guards = [condition.as_string for block in blocks for condition, _ in block.branches]
    assert guards == [f"({phase} == 2)" for phase in TABLE]
    run_structural_cleanup(sdfg)
    sdfg.validate()
    q = np.zeros(5)
    sdfg(q=q)
    assert np.array_equal(q, [0.0, 0.0, 2.0, 0.0, 0.0])


def masked_species_loop() -> dace.SDFG:
    """``for jm in range(5): if not fall[jm] and iphase[jm] > 0: q[jm] += 1`` (CloudSC's subsidence over species)."""
    sdfg = dace.SDFG("masked_species")
    sdfg.add_array("q", [5], dace.float64)
    sdfg.add_array("fall", [5], dace.int32)
    sdfg.add_array("iphase", [5], dace.int32, transient=True)
    sdfg.add_constant("iphase", np.array(TABLE, dtype=np.int32), sdfg.arrays["iphase"])
    sdfg.add_scalar("sinks", dace.bool_, transient=True)
    loop = LoopRegion("species", "jm < 5", "jm", "jm = 0", "jm = jm + 1")
    sdfg.add_node(loop, is_start_block=True)
    test = loop.add_state("test", is_start_block=True)
    guard = test.add_tasklet("guard", {"f", "p"}, {"o"}, "o = ((not (f != 0)) and (p > 0))")
    test.add_edge(test.add_read("fall"), None, guard, "f", dace.Memlet("fall[jm]"))
    test.add_edge(test.add_read("iphase"), None, guard, "p", dace.Memlet("iphase[jm]"))
    test.add_edge(guard, "o", test.add_write("sinks"), None, dace.Memlet("sinks[0]"))
    block = ConditionalBlock("if_sinks")
    loop.add_node(block)
    loop.add_edge(test, block, dace.InterstateEdge())
    body = ControlFlowRegion("sink_body", sdfg=sdfg)
    block.add_branch(CodeBlock("sinks"), body)
    add = body.add_state("add", is_start_block=True)
    tasklet = add.add_tasklet("add", {"a"}, {"b"}, "b = a + 1.0")
    add.add_edge(add.add_read("q"), None, tasklet, "a", dace.Memlet("q[jm]"))
    add.add_edge(tasklet, "b", add.add_write("q"), None, dace.Memlet("q[jm]"))
    return sdfg


# Reproducer: CloudSC's fifth species (vapour, ``iphase = 0``) kept its maps under ``not llfall[4] and (0 > 0)``
def test_a_table_value_decides_a_conjunction_with_a_run_time_term():
    sdfg = masked_species_loop()
    ConstantTables().apply_pass(sdfg, {})
    run_structural_cleanup(sdfg)
    sdfg.validate()
    codes = [n.code.as_string for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet)]
    assert sum(" > 0" in code or "and" in code for code in codes) == 0, codes
    assert sum(isinstance(r, ConditionalBlock) for r in sdfg.all_control_flow_regions(recursive=True)) == 4
    q = np.zeros(5)
    sdfg(q=q, fall=np.array([0, 1, 0, 0, 0], dtype=np.int32))
    assert np.array_equal(q, [1.0, 0.0, 1.0, 1.0, 0.0])


@pytest.mark.parametrize(
    "code, folded",
    [
        ("x < 1 and 0 > 1", "False"),
        ("x < 1 or 2 > 1", "True"),
        ("x < 1 and 2 > 1", "x < 1"),
        ("x < 1 or 0 > 1 or y > 2", "x < 1 or y > 2"),
        ("1 > 0 and 2 > 0", "True"),
        ("x and 2 > 1", "x and True"),  # ``x`` is no truth value: the ``and`` makes it one
        ("not x and 2 > 1", "not x"),
    ],
)
def test_a_condition_folds_what_its_literals_decide(code, folded):
    assert ast.unparse(DecidedConditions().visit(ast.parse(code))) == folded


@pytest.mark.parametrize(
    "code, dtype, value",
    [
        ("__out = (0 == 2)", dace.bool_, False),
        ("__out = 5 / 2", dace.int32, 2),
        ("__out = 1 // 0", dace.int32, None),
        ("__out = x == 2", dace.bool_, None),
    ],
)
def test_a_tasklet_of_literals_folds_to_the_value_its_scalar_holds(code, dtype, value):
    assert constant_assignment(code, dtype) == value


@dace.program
def nested_melt(q: dace.float64[5, N]):
    iphase = np.empty((5,), dtype=np.int32)
    imelt = np.empty((5,), dtype=np.int32)
    iphase[0] = 1
    iphase[1] = 2
    iphase[2] = 1
    iphase[3] = 2
    iphase[4] = 0
    imelt[0] = 1
    imelt[1] = 2
    imelt[2] = 3
    imelt[3] = 2
    imelt[4] = -99
    for i in dace.map[0:N]:
        for jm in range(5):
            if iphase[jm] == 2:
                jmelt = imelt[jm]
                q[jmelt, i] = q[jmelt, i] + 1.0


# Reproducer: the structural cleanup folded the guards of a nested SDFG (``0 == 2``) and the indices under them
# (``q[-99, i]``) but pruned dead branches of the outermost SDFG only
def test_a_nested_copy_whose_guard_folds_false_is_pruned_with_its_out_of_bounds_index():
    sdfg = nested_melt.to_sdfg(simplify=True)
    ConstantTables(expand=False).apply_pass(sdfg, {})
    unroll_short_loops(sdfg)
    run_structural_cleanup(sdfg)
    sdfg.validate()
    q = np.zeros((5, N))
    sdfg(q=q)
    want = np.zeros((5, N))
    want[2] = 2.0
    assert np.array_equal(q, want)


@pytest.mark.parametrize("options", [{}, {"as_tasklet": True}, {"compared": True}])
def test_no_access_at_the_index_of_a_species_that_never_melts_is_left(options: dict[str, bool]):
    """Validation accepts the constant index ``-99`` inside a branch, so the pruning is asserted on its own."""
    sdfg = melt_species_loop(False, **options)
    ConstantTables().apply_pass(sdfg, {})
    run_structural_cleanup(sdfg)
    lows = [e.data.subset.min_element()[0] for state in sdfg.states() for e in state.edges() if e.data.data == "q"]
    assert lows and all(low >= 0 for low in lows)


NE = dace.symbol("N", dace.int64, positive=True)


@dace.program
def face_normal(x: dace.float64[NE, 8], pf: dace.float64[NE, 8]):
    area = 0.5 * (x[:, 1] + x[:, 5] - x[:, 4] - x[:, 0])
    corners = np.empty((4,), dtype=np.int64)
    corners[0] = 0
    corners[1] = 4
    corners[2] = 5
    corners[3] = 1
    for i in range(4):
        pf[:, corners[i]] = pf[:, corners[i]] + area


@dace.program
def strided_gather(x: dace.float64[NE, 24], out: dace.float64[NE, 12]):
    lanes = np.empty((12,), dtype=np.int64)
    lanes[0] = 1
    lanes[1] = 3
    lanes[2] = 5
    lanes[3] = 7
    lanes[4] = 9
    lanes[5] = 11
    lanes[6] = 13
    lanes[7] = 15
    lanes[8] = 17
    lanes[9] = 19
    lanes[10] = 21
    lanes[11] = 23
    for e in range(NE):
        for j in range(12):
            out[e, j] = 2.0 * x[e, lanes[j]]


@dace.program
def long_table(x: dace.float64[NE, 12], out: dace.float64[NE]):
    order = np.empty((12,), dtype=np.int64)
    order[0] = 3
    order[1] = 0
    order[2] = 7
    order[3] = 1
    order[4] = 11
    order[5] = 2
    order[6] = 9
    order[7] = 4
    order[8] = 10
    order[9] = 5
    order[10] = 8
    order[11] = 6
    for k in range(12):
        out[:] = out[:] * 0.5 + x[:, order[k]]


OFFSETS = np.array([0, 4, 5], dtype=np.int64)


@dace.program
def offsets_broadcast(idx: dace.int64[NE], out: dace.int64[NE, 3]):
    out[:] = idx[:, None] + OFFSETS[None, :]


def table_reads(sdfg: dace.SDFG, name: str) -> int:
    """Reads of ``name`` left anywhere: memlets of it, and interstate assignments naming it."""
    memlets = sum(1 for n, owner in sdfg.all_nodes_recursive() if isinstance(n, nodes.AccessNode) and n.data == name)
    edges = sum(
        1
        for sd in sdfg.all_sdfgs_recursive()
        for e in sd.all_interstate_edges()
        for v in e.data.assignments.values()
        if f"{name}[" in v
    )
    return memlets + edges


def test_a_face_scatter_through_a_corner_table_is_one_element_map():
    """lulesh's face normals: the 4-trip loop over ``corners = {0, 4, 5, 1}`` read the corner from a table, so it
    stayed a sequential loop around a nested SDFG with one map over the elements per corner, and the face area went
    through an array. Unrolled, each corner is a literal: one map over the elements holds the area and all four
    updates."""
    sdfg = canonicalize(face_normal.to_sdfg(simplify=True), target="cpu")
    assert table_reads(sdfg, "corners") == 0
    assert "corners" not in sdfg.constants, "a table nothing reads is no constant left to declare"
    assert not any(isinstance(n, nodes.NestedSDFG) for n, owner in sdfg.all_nodes_recursive())
    maps = [n for n, s in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry) and s.entry_node(n) is None]
    assert len(maps) == 1 and str(maps[0].map.range) == "0:N", maps
    rng = np.random.default_rng(0)
    x, pf = rng.random((9, 8)), rng.random((9, 8))
    want = pf.copy()
    area = 0.5 * (x[:, 1] + x[:, 5] - x[:, 4] - x[:, 0])
    for c in (0, 4, 5, 1):
        want[:, c] += area
    sdfg(x=x, pf=pf, N=9)
    assert np.allclose(pf, want)


# Reproducer: lulesh kept its six corner tables as arrays, and each corner update became a scatter
@dace.program
def corners_in_a_time_loop(area: dace.float64[NE], pf: dace.float64[NE, 8], steps: dace.int64):
    for step in range(steps):
        corners = np.empty((4,), dtype=np.int64)
        corners[0] = 0
        corners[1] = 4
        corners[2] = 5
        corners[3] = 1
        for i in range(4):
            pf[:, corners[i]] = pf[:, corners[i]] + area


def test_a_table_created_empty_in_a_loop_body_becomes_a_constant():
    """Simplify leaves the literals in two states, which canonicalize joins ahead of the pass."""
    sdfg = corners_in_a_time_loop.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    nested = list(sdfg.all_sdfgs_recursive())
    assert not any(node.data == "corners" for sd in nested for state in sd.states() for node in state.data_nodes())
    assert all(table_reads(sd, "corners") == 0 for sd in nested)
    area, pf = np.random.default_rng(0).random(6), np.zeros((6, 8))
    sdfg(area=area, pf=pf, steps=3, NE=6)
    expected = np.zeros((6, 8))
    expected[:, [0, 4, 5, 1]] = 3 * area[:, None]
    assert np.allclose(pf, expected)


def test_an_affine_table_reads_as_its_index_and_the_loop_stays_rolled():
    """cp2k's ``np.arange`` tables: ``lanes[j] = 2 * j + 1`` reads as that line, so a loop of 12 trips, past the unroll
    limit, keeps its form and reads ``x[e, 2 * j + 1]``."""
    sdfg = canonicalize(strided_gather.to_sdfg(simplify=True), target="cpu")
    assert table_reads(sdfg, "lanes") == 0
    x, out = np.random.default_rng(1).random((5, 24)), np.zeros((5, 12))
    sdfg(x=x, out=out, N=5)
    assert np.allclose(out, 2.0 * x[:, 1::2])


def test_a_table_longer_than_the_unroll_limit_stays_read():
    """Twelve trips exceed the unroll limit (10): the loop stays rolled and keeps reading its table."""
    sdfg = canonicalize(long_table.to_sdfg(simplify=True), target="cpu")
    assert table_reads(sdfg, "order") > 0
    x, out = np.random.default_rng(2).random((4, 12)), np.ones(4)
    want = out.copy()
    for k in (3, 0, 7, 1, 11, 2, 9, 4, 10, 5, 8, 6):
        want = want * 0.5 + x[:, k]
    sdfg(x=x, out=out, N=4)
    assert np.allclose(out, want)


def test_a_map_reading_a_short_table_at_its_parameter_unrolls_that_dimension():
    """A broadcast against ``{0, 4, 5}`` is a map over ``0:N`` times ``0:3`` reading the table at its second parameter.
    The three-trip dimension splits off and unrolls: each copy adds its literal, and no table is left to declare
    (a kernel then needs no device copy of it)."""
    sdfg = offsets_broadcast.to_sdfg(simplify=True)
    (name,) = [k for k in sdfg.arrays if k.startswith("__g_")]
    # As HB's CPF cache stores a closure array: a transient whose value lives in ``constants_prop``
    sdfg.arrays[name].transient = True
    sdfg.add_constant(name, OFFSETS, sdfg.arrays[name])
    sdfg = canonicalize(sdfg, target="cpu")
    tables = [k for k, v in sdfg.constants.items() if np.ndim(v) == 1]
    assert not tables, tables
    assert table_reads(sdfg, name) == 0
    idx, out = np.arange(7, dtype=np.int64) * 10, np.zeros((7, 3), dtype=np.int64)
    sdfg(idx=idx, out=out, N=7)
    assert np.array_equal(out, idx[:, None] + OFFSETS[None, :])


def test_an_affine_table_is_its_line():
    assert affine_table(np.array([0, 1, 2])) == (1, 0)
    assert affine_table(np.array([5, 3, 1])) == (-2, 5)
    assert affine_table(np.array([7])) == (0, 7)
    assert affine_table(np.array([0, 4, 5, 1])) is None
    assert affine_table(np.array([0.0, 1.0])) is None


# Reproducer (never remove): an int64 table element became an ``int`` literal and its square wrapped (canonicalize review)
def test_arithmetic_on_a_read_element_of_an_int64_table_stays_int64():
    sdfg = dace.SDFG("int64_table_square")
    sdfg.add_array("res", [1], dace.int64)
    sdfg.add_array("tab", [3], dace.int64, transient=True)
    sdfg.add_constant("tab", np.array([1, 100000, 7], np.int64), sdfg.arrays["tab"])
    state = sdfg.add_state()
    task = state.add_tasklet("square", {"q"}, {"o"}, "o = q * q")
    state.add_edge(state.add_read("tab"), None, task, "q", dace.Memlet("tab[1]"))
    state.add_edge(task, "o", state.add_write("res"), None, dace.Memlet("res[0]"))
    ConstantTables().apply_pass(sdfg, {})
    res = np.zeros(1, np.int64)
    sdfg(res=res)
    np.testing.assert_array_equal(res, [10**10])


# Reproducer (never remove): a symbolic extent beside a constant total size stopped canonicalization with TypeError
# (ICON solve_nh)
def test_a_table_with_a_symbolic_extent_and_a_constant_size_stays_a_container():
    sdfg = dace.SDFG("table_of_symbolic_extent")
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_transient("table", ["K"], dace.float64, total_size=4)
    state = sdfg.add_state()
    literal = state.add_tasklet("literal", {}, {"o"}, "o = 1.0")
    state.add_edge(literal, "o", state.add_write("table"), None, dace.Memlet("table[0]"))
    assert not fold_literal_fills(sdfg)


# Reproducer (never remove): OverflowError, a negative literal in an unsigned table (spcl/dace #2553)
def test_a_negative_literal_in_an_unsigned_table_wraps_around():
    sdfg = dace.SDFG("unsigned_table")
    sdfg.add_transient("table", [2], dace.uint64)
    state = sdfg.add_state()
    table = state.add_write("table")
    for index, value in enumerate((-1, 3)):
        literal = state.add_tasklet(f"literal_{index}", {}, {"o"}, f"o = {value}")
        state.add_edge(literal, "o", table, None, dace.Memlet(f"table[{index}]"))
    assert fold_literal_fills(sdfg) == ["table"]
    assert sdfg.constants["table"].tolist() == [2**64 - 1, 3]


if __name__ == "__main__":
    test_a_literal_table_becomes_a_constant_and_computes_the_same(False)
    test_a_literal_table_becomes_a_constant_and_computes_the_same(True)
    test_an_outlined_reader_of_the_constant_still_compiles_and_computes_the_same()
    test_a_folded_table_read_in_a_kernel_is_declared_there_and_not_passed("legacy")
    test_a_folded_table_read_in_a_kernel_is_declared_there_and_not_passed("experimental")
    # GPU: test_a_kernel_scheduled_by_hand_reads_the_folded_table("legacy" and "experimental")
    test_a_table_filled_in_a_loop_becomes_a_constant_and_computes_the_same()
    test_a_table_filled_in_a_loop_and_written_again_stays_a_container()
    test_a_table_written_again_stays_a_container()
    test_a_literal_read_of_a_table_on_an_edge_becomes_its_value()
    test_a_read_at_a_literal_expression_becomes_its_value()
    test_a_two_dimensional_literal_table_becomes_a_constant_of_its_shape()
    test_an_unrolled_copy_whose_table_guard_is_false_goes_with_its_out_of_bounds_index(False)
    test_an_unrolled_copy_whose_table_guard_is_false_goes_with_its_out_of_bounds_index(True)
    test_a_nested_copy_whose_guard_folds_false_is_pruned_with_its_out_of_bounds_index()
    test_a_table_guard_read_through_a_copy_tasklet_folds()
    test_a_table_guard_compared_in_a_tasklet_folds()
    test_a_table_guard_read_into_a_symbol_folds()
    test_a_table_value_decides_a_conjunction_with_a_run_time_term()
    test_a_condition_folds_what_its_literals_decide("x < 1 and 0 > 1", "False")
    test_a_condition_folds_what_its_literals_decide("x < 1 or 2 > 1", "True")
    test_a_condition_folds_what_its_literals_decide("x < 1 and 2 > 1", "x < 1")
    test_a_condition_folds_what_its_literals_decide("x < 1 or 0 > 1 or y > 2", "x < 1 or y > 2")
    test_a_condition_folds_what_its_literals_decide("1 > 0 and 2 > 0", "True")
    test_a_condition_folds_what_its_literals_decide("x and 2 > 1", "x and True")
    test_a_condition_folds_what_its_literals_decide("not x and 2 > 1", "not x")
    test_a_tasklet_of_literals_folds_to_the_value_its_scalar_holds("__out = (0 == 2)", dace.bool_, False)
    test_a_tasklet_of_literals_folds_to_the_value_its_scalar_holds("__out = 5 / 2", dace.int32, 2)
    test_a_tasklet_of_literals_folds_to_the_value_its_scalar_holds("__out = 1 // 0", dace.int32, None)
    test_a_tasklet_of_literals_folds_to_the_value_its_scalar_holds("__out = x == 2", dace.bool_, None)
    test_no_access_at_the_index_of_a_species_that_never_melts_is_left({})
    test_no_access_at_the_index_of_a_species_that_never_melts_is_left({"as_tasklet": True})
    test_no_access_at_the_index_of_a_species_that_never_melts_is_left({"compared": True})
    test_a_face_scatter_through_a_corner_table_is_one_element_map()
    test_an_affine_table_reads_as_its_index_and_the_loop_stays_rolled()
    test_a_table_longer_than_the_unroll_limit_stays_read()
    test_a_map_reading_a_short_table_at_its_parameter_unrolls_that_dimension()
    test_an_affine_table_is_its_line()
    test_arithmetic_on_a_read_element_of_an_int64_table_stays_int64()
    test_a_table_with_a_symbolic_extent_and_a_constant_size_stays_a_container()
    test_a_negative_literal_in_an_unsigned_table_wraps_around()
