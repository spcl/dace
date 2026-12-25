# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests reads after writes that do not run in every execution, or only write some of the elements. The value from before the
scope is then still an input of the scope.
"""

import types

import numpy as np
import pytest

import dace
from dace.sdfg import nodes
from dace.sdfg.analysis.schedule_tree import treenodes as tn


def write_in_branch(a, b, c):
    for i in dace.map[0:4]:
        if c[i] > 0:
            a[i] = 10.0
        b[i] = a[i] + 1


def write_in_else_branch(a, b, c):
    for i in dace.map[0:4]:
        if c[i] > 0:
            b[i] = 1
        else:
            a[i] = 10.0
        b[i] = b[i] + a[i] + 1


def write_in_all_branches(a, b, c):
    for i in dace.map[0:4]:
        if c[i] > 1:
            a[i] = 10.0
        elif c[i] > 0:
            a[i] = 20.0
        else:
            a[i] = 30.0
        b[i] = a[i] + 1


def write_in_two_of_three_branches(a, b, c):
    for i in dace.map[0:4]:
        if c[i] > 1:
            a[i] = 10.0
        elif c[i] > 0:
            b[i] = 20.0
        else:
            a[i] = 30.0
        b[i] = a[i] + 1


def write_in_for_loop(a, b, c):
    for i in dace.map[0:4]:
        for k in range(c[i]):
            a[i] = k
        b[i] = a[i] + 1


def write_in_while_loop(a, b, c):
    for i in dace.map[0:4]:
        k = 0
        while k < c[i]:
            a[i] = 7
            k += 1
        b[i] = a[i] + 1


def write_other_element(a, b, c):
    for i in dace.map[0:2]:
        a[2 * i] = 10.0
        if c[i] > 0:
            a[2 * i] = 20.0
        b[i] = a[2 * i] + a[2 * i + 1]


def read_in_condition(a, b, c):
    for i in dace.map[0:4]:
        if c[i] > 0:
            a[i] = 10.0
        if a[i] > 5:
            b[i] = 3


def write_without_read(a, b, c):
    for i in dace.map[0:4]:
        if c[i] > 0:
            a[i] = 10.0


PROGRAMS = (
    (write_in_branch, "ac"),
    (write_in_else_branch, "abc"),  # Also reads the elements of b that the first branch does not write
    (write_in_all_branches, "c"),
    (write_in_two_of_three_branches, "ac"),
    (write_in_for_loop, "ac"),
    (write_in_while_loop, "ac"),
    (write_other_element, "ac"),
    (read_in_condition, "ac"),
    (write_without_read, "c"),
)


class _PythonDace:
    """Stands in for ``dace`` to run the programs in Python."""

    class map:
        def __class_getitem__(cls, item: slice) -> range:
            return range(item.start, item.stop)


def _arguments() -> dict[str, np.ndarray]:
    return dict(a=np.array([1.0, 2.0, 3.0, 4.0]), b=np.array([5.0, 6.0, 7.0, 8.0]), c=np.array([0, 1, 0, 2]))


def _check_results(program, sdfg: dace.SDFG) -> None:
    expected, result = _arguments(), _arguments()
    types.FunctionType(program.__code__, {"dace": _PythonDace, "range": range})(**expected)
    sdfg(**result)
    for name in expected:
        assert np.array_equal(result[name], expected[name]), name


@pytest.mark.parametrize("program, inputs", PROGRAMS, ids=[program.__name__ for program, _ in PROGRAMS])
def test_inputs_of_nested_sdfg(program, inputs):
    original = dace.program(program).to_sdfg(**_arguments(), simplify=False)
    sdfg = original.as_schedule_tree().as_sdfg(simplify=False)
    (node,) = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.NestedSDFG)]
    assert "".join(sorted(node.in_connectors)) == inputs
    sdfg.name = f"inputs_{program.__name__}"
    _check_results(program, sdfg)


def test_push_is_not_an_input():
    """A consume scope that pushes to its stream in a branch only passes the consumed element to the nested SDFG."""

    @dace.program
    def program(a: dace.int64[4], total: dace.int64[1]):
        stream = dace.define_stream(dace.int64, 16)
        for i in dace.map[0:4]:
            stream.append(a[i])
        for element, _ in dace.consume(stream, 2):
            total[0] += element
            if element > 1:
                stream.append(element - 1)

    sdfg = program.to_sdfg(simplify=False)
    nested = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.NestedSDFG)]
    assert any("stream" in node.out_connectors for node in nested)
    assert not any("stream" in node.in_connectors for node in nested)
    total = np.zeros(1, np.int64)
    sdfg(a=np.arange(1, 5), total=total)
    assert total[0] == 1 + 3 + 6 + 10


@pytest.mark.gpu
def test_input_is_copied_to_gpu():
    """If the array is not an input of the nested SDFG, the GPU transformations do not copy it to the GPU."""
    sdfg = dace.program(write_in_while_loop).to_sdfg(**_arguments(), simplify=True)
    sdfg.name = "input_is_copied_to_gpu"
    sdfg.apply_gpu_transformations()
    _check_results(write_in_while_loop, sdfg)


def test_accesses_in_branch_are_ordered():
    """A map that overwrites what a branch in another map reads must run after it."""

    @dace.program
    def program(a, b, c):
        for i in dace.map[0:4]:
            if c[i] > 0:
                b[i] = a[i] + 1
        for i in dace.map[0:4]:
            a[i] = 100.0

    sdfg = program.to_sdfg(**_arguments(), simplify=False)
    reads = [
        state for state in sdfg.states() for node in state.data_nodes() if node.data == "a" and state.out_degree(node)
    ]
    writes = [
        state for state in sdfg.states() for node in state.data_nodes() if node.data == "a" and state.in_degree(node)
    ]
    assert len(reads) == 1 and len(writes) == 1
    assert reads[0] is not writes[0]
    arguments = _arguments()
    sdfg(**arguments)
    assert arguments["b"].tolist() == [5, 3, 7, 5]
    assert arguments["a"].tolist() == [100] * 4


def _scope(program, kind: type[tn.ScheduleTreeScope], **arguments) -> tn.ScheduleTreeScope:
    """The first scope of a kind in the schedule tree of a program."""
    tree = dace.program(program).to_sdfg(**arguments, simplify=False).as_schedule_tree()
    return next(node for node in tree.preorder_traversal() if isinstance(node, kind))


def _names(memlets) -> set[str]:
    return {memlet.data for memlet in memlets}


def test_accesses_of_scopes_without_range():
    """Branches and while loops do not have a range to propagate memlets with."""

    def program(a, b, c):
        for i in range(4):
            if c[i] > 0:
                b[i] = a[i]

    branch = _scope(program, tn.IfScope, **_arguments())
    assert _names(branch.input_memlets()) >= {"a", "c"}
    assert _names(branch.output_memlets()) == {"b"}
    assert not branch.definite_output_memlets()
    loop = _scope(program, tn.ForScope, **_arguments())
    (written,) = [memlet for memlet in loop.output_memlets() if memlet.data == "b"]
    assert written.subset == dace.subsets.Range([(0, 3, 1)])


def test_definite_writes_of_loops():
    """Loops write all elements in their range, unless they may end early or have no iterations."""
    size = dace.symbol("size", nonnegative=True)

    def all_elements(a, c):
        for i in range(size):
            a[i] = 1

    def same_element(a, c):
        for i in range(size):
            a[0] = 1

    def same_element_runs(a, c):
        for i in range(3):
            a[0] = 1

    def strided(a, c):
        for i in range(0, 8, 2):
            a[i + 1] = 1

    def reversed_order(a, c):
        for i in range(7, -1, -1):
            a[i] = 1

    def early_end(a, c):
        for i in range(8):
            a[i] = 1
            if c[i] > 0:
                break

    def skipped(a, c):
        for i in range(8):
            if c[i] > 0:
                continue
            a[i] = 1

    for program, expected in (
        (all_elements, dace.subsets.Range([(0, size - 1, 1)])),
        (same_element, None),
        (same_element_runs, dace.subsets.Range([(0, 0, 1)])),
        (strided, dace.subsets.Range([(1, 8, 2)])),
        (reversed_order, dace.subsets.Range([(0, 7, 1)])),
        (early_end, None),
        (skipped, None),
    ):
        loop = _scope(program, tn.ForScope, a=dace.float64[size + 8], c=dace.int64[8])
        assert "a" in _names(loop.output_memlets()), program.__name__
        subsets = [memlet.subset for memlet in loop.definite_output_memlets() if memlet.data == "a"]
        # By name, as the symbols have different types
        assert list(map(str, subsets)) == ([] if expected is None else [str(expected)]), program.__name__


def _tasklet(reads: str | None = None, writes: str | None = None) -> tn.TaskletNode:
    return tn.TaskletNode(
        nodes.Tasklet("tasklet", {"inp"} if reads else {}, {"out"} if writes else {}, "pass"),
        {"inp": dace.Memlet(reads)} if reads else {},
        {"out": dace.Memlet(writes)} if writes else {},
    )


def _inputs(*children: tn.ScheduleTreeNode) -> set[str]:
    """The names of the inputs of a scope with the given children."""
    region = tn.NamedRegionScope(label="region", children=list(children))
    containers = {"a": dace.data.Array(dace.float64, [20]), "view": dace.data.ArrayView(dace.float64, [10])}
    tree = tn.ScheduleTreeRoot(name="tester", containers=containers, children=[region])
    return _names(region.input_memlets(tree))


def _view(subset: str) -> tn.ViewNode:
    descriptor = dace.data.ArrayView(dace.float64, [10])
    memlet = dace.Memlet(f"a[{subset}]")
    return tn.ViewNode(
        target="view", source="a", memlet=memlet, src_desc=dace.data.Array(dace.float64, [20]), view_desc=descriptor
    )


def _assign(name: str, value: str) -> tn.AssignNode:
    edge = dace.InterstateEdge(assignments={name: value})
    return tn.AssignNode(name, dace.properties.CodeBlock(value), edge)


def test_read_after_write():
    assert _inputs(_tasklet(writes="a[j]"), _tasklet(reads="a[j]")) == set()
    assert _inputs(_tasklet(writes="a[0:20]"), _tasklet(reads="a[3]")) == set()
    assert _inputs(_tasklet(writes="a[j]"), _tasklet(reads="a[k]")) == {"a"}  # May be another element
    assert _inputs(_tasklet(writes="a[0:20:2]"), _tasklet(reads="a[3]")) == {"a"}
    # The index changes between the write and the read
    assert _inputs(_tasklet(writes="a[j]"), _assign("j", "j + 1"), _tasklet(reads="a[j]")) == {"a"}
    # Other nodes may jump to a label, without the write
    assert _inputs(_tasklet(writes="a[j]"), tn.StateLabel(None), _tasklet(reads="a[j]")) == {"a"}


def test_read_after_write_of_view():
    assert _inputs(_view("0:10"), _tasklet(writes="view[2]")) == set()  # Defining a view does not read
    assert _inputs(_view("0:10"), _tasklet(reads="view[2]")) == {"a"}
    assert _inputs(_view("0:10"), _tasklet(writes="view[2]"), _tasklet(reads="view[2]")) == set()
    assert _inputs(_view("0:10"), _tasklet(writes="view[2]"), _view("10:20"), _tasklet(reads="view[2]")) == {"a"}
    assert _inputs(_tasklet(writes="a[0:10]"), _view("0:10"), _tasklet(reads="view[2]")) == set()


if __name__ == "__main__":
    for tested_program, expected_inputs in PROGRAMS:
        test_inputs_of_nested_sdfg(tested_program, expected_inputs)
    test_push_is_not_an_input()
    test_input_is_copied_to_gpu()
    test_accesses_in_branch_are_ordered()
    test_accesses_of_scopes_without_range()
    test_definite_writes_of_loops()
    test_read_after_write()
    test_read_after_write_of_view()
