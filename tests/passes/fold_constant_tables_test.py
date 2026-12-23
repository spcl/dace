# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""FoldConstantTables on its own: which fills become constants, and that the program still computes the same."""

import numpy as np
import pytest

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.passes import FoldConstantTables

TABLE = (2.0, 3.0, 4.0, -99.0)


def table_then_use(skip: int = -1, looped: bool = False, rewrite: bool = False) -> dace.SDFG:
    """``table[k] = TABLE[k]`` by one tasklet per element, then ``out[i] = table[i] * 2``.

    ``skip`` leaves one element unfilled, ``looped`` fills inside a loop, ``rewrite`` writes ``table[0]`` again in
    the second state.
    """
    sdfg = dace.SDFG(f"table_then_use_{skip + 1}_{looped}_{rewrite}")
    sdfg.add_array("out", [len(TABLE)], dace.float64)
    sdfg.add_array("table", [len(TABLE)], dace.float64, transient=True)
    if looped:
        region = LoopRegion("twice", "r < 2", "r", "r = 0", "r = r + 1")
        sdfg.add_node(region, is_start_block=True)
        fill = region.add_state("fill", is_start_block=True)
    else:
        region = fill = sdfg.add_state("fill", is_start_block=True)
    table = fill.add_write("table")
    for index, value in enumerate(TABLE):
        if index != skip:
            tasklet = fill.add_tasklet(f"fill_{index}", {}, {"o"}, f"o = {value}")
            fill.add_edge(tasklet, "o", table, None, dace.Memlet(f"table[{index}]"))
    use = sdfg.add_state("use")
    sdfg.add_edge(region, use, dace.InterstateEdge())
    if rewrite:
        tasklet = use.add_tasklet("rewrite", {}, {"o"}, "o = 7.0")
        use.add_edge(tasklet, "o", use.add_write("table"), None, dace.Memlet("table[0]"))
    use.add_mapped_tasklet(
        "double",
        {"i": f"0:{len(TABLE)}"},
        {"t": dace.Memlet("table[i]")},
        "o = t * 2.0",
        {"o": dace.Memlet("out[i]")},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


def test_a_table_filled_once_with_literals_becomes_a_constant():
    sdfg = table_then_use()
    folded = FoldConstantTables().apply_pass(sdfg, {})
    sdfg.validate()
    assert list(folded) == ["table"]
    assert list(sdfg.constants["table"]) == list(TABLE)
    fill = next(state for state in sdfg.states() if state.label == "fill")
    assert fill.number_of_nodes() == 0, fill.nodes()
    out = np.zeros(len(TABLE))
    sdfg(out=out)
    np.testing.assert_array_equal(out, np.array(TABLE) * 2.0)


UNFOLDED_OPTIONS = [{"skip": 1}, {"looped": True}, {"rewrite": True}]


@pytest.mark.parametrize("options", UNFOLDED_OPTIONS)
def test_a_table_not_filled_once_with_literals_is_left_alone(options):
    """A partial fill, a fill that runs more than once, and a table written again are not compile-time constants."""
    sdfg = table_then_use(**options)
    assert FoldConstantTables().apply_pass(sdfg, {}) is None
    assert "table" not in sdfg.constants


def test_a_folded_table_read_in_a_kernel_is_declared_there_and_not_passed():
    sdfg = table_then_use()
    FoldConstantTables().apply_pass(sdfg, {})
    sdfg.apply_gpu_transformations()
    device = next(obj.clean_code for obj in sdfg.generate_code() if obj.title == "CUDA")
    kernel = device[device.index("__global__") :]
    assert "double table[4] = {" in kernel, kernel
    signature = kernel[: kernel.index("{")]
    assert "table" not in signature, signature


def fill_with_literals(state: dace.SDFGState, name: str, values: np.ndarray) -> None:
    """One input-less Python tasklet per element, ``name[index] = value``, as a Fortran ``DATA`` statement gives."""
    table = state.add_write(name)
    for index, value in np.ndenumerate(values):
        label = "_".join(map(str, index))
        tasklet = state.add_tasklet(f"fill_{name}_{label}", {}, {"o"}, f"o = {value.item()!r}")
        state.add_edge(tasklet, "o", table, None, dace.Memlet(f"{name}[{', '.join(map(str, index))}]"))


@pytest.mark.parametrize("fortran", [False, True])
def test_a_two_dimensional_table_folds_in_its_layout(fortran: bool):
    """A 2x3 table, C- or Fortran-ordered, read back element by element after folding."""
    values = np.arange(6, dtype=np.float64).reshape(2, 3) + 0.5
    sdfg = dace.SDFG(f"fold_2d_table_{'f' if fortran else 'c'}")
    sdfg.add_array("out", [2, 3], dace.float64)
    strides = (1, 2) if fortran else (3, 1)
    sdfg.add_array("table", [2, 3], dace.float64, transient=True, strides=strides)
    fill = sdfg.add_state("fill", is_start_block=True)
    fill_with_literals(fill, "table", values)
    use = sdfg.add_state_after(fill, "use")
    use.add_mapped_tasklet(
        "copy",
        {"i": "0:2", "j": "0:3"},
        {"t": dace.Memlet("table[i, j]")},
        "o = t",
        {"o": dace.Memlet("out[i, j]")},
        external_edges=True,
    )

    assert list(FoldConstantTables().apply_pass(sdfg, {})) == ["table"]
    sdfg.validate()
    np.testing.assert_array_equal(sdfg.constants["table"], values)
    out = np.zeros((2, 3))
    sdfg(out=out)
    np.testing.assert_array_equal(out, values)


def test_a_folded_table_read_in_a_loop_fills_a_row():
    """``for i in range(5): arr[j, i] = table[i]``: the loop reads the constant, whether or not it is unrolled."""
    values = np.array([2, 3, 4, 3, -99], dtype=np.int32)
    sdfg = dace.SDFG("fold_table_loop_read")
    sdfg.add_symbol("j", dace.int64)
    sdfg.add_array("arr", [3, 5], dace.int32)
    sdfg.add_array("table", [5], dace.int32, transient=True)
    fill = sdfg.add_state("fill", is_start_block=True)
    fill_with_literals(fill, "table", values)
    loop = LoopRegion("row", "i < 5", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(fill, loop, dace.InterstateEdge())
    body = loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("copy", {"t"}, {"o"}, "o = t")
    body.add_edge(body.add_read("table"), None, tasklet, "t", dace.Memlet("table[i]"))
    body.add_edge(tasklet, "o", body.add_write("arr"), None, dace.Memlet("arr[j, i]"))

    assert list(FoldConstantTables().apply_pass(sdfg, {})) == ["table"]
    sdfg.validate()
    arr = np.zeros((3, 5), dtype=np.int32)
    sdfg(arr=arr, j=1)
    np.testing.assert_array_equal(arr[1], values)
    assert not arr[0].any() and not arr[2].any()


def test_a_folded_table_used_as_an_index_reads_through_it():
    """``out[i] = data[table[i]]``, the indirect read of CloudSC's ``imelt`` table into ``zqx``."""
    values = np.array([1, 2, 3, 2, 0], dtype=np.int64)
    sdfg = dace.SDFG("fold_table_indirect_read")
    sdfg.add_array("data", [4], dace.float64)
    sdfg.add_array("out", [5], dace.float64)
    sdfg.add_array("table", [5], dace.int64, transient=True)
    fill = sdfg.add_state("fill", is_start_block=True)
    fill_with_literals(fill, "table", values)
    use = sdfg.add_state_after(fill, "use")
    use.add_mapped_tasklet(
        "gather",
        {"i": "0:5"},
        {"t": dace.Memlet("table[i]"), "d": dace.Memlet("data[0:4]")},
        "o = d[t]",
        {"o": dace.Memlet("out[i]")},
        external_edges=True,
    )

    assert list(FoldConstantTables().apply_pass(sdfg, {})) == ["table"]
    sdfg.validate()
    data = np.array([10.0, 20.0, 30.0, 40.0])
    out = np.zeros(5)
    sdfg(data=data, out=out)
    np.testing.assert_array_equal(out, data[values])


if __name__ == "__main__":
    test_a_table_filled_once_with_literals_becomes_a_constant()
    for options in UNFOLDED_OPTIONS:
        test_a_table_not_filled_once_with_literals_is_left_alone(options)
    test_a_folded_table_read_in_a_kernel_is_declared_there_and_not_passed()
    for fortran in [False, True]:
        test_a_two_dimensional_table_folds_in_its_layout(fortran)
    test_a_folded_table_read_in_a_loop_fills_a_row()
    test_a_folded_table_used_as_an_index_reads_through_it()
