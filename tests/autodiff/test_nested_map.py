# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests automatic differentiation when a nested SDFG inside a map needs an output for its backward pass."""

import numpy as np
import pytest

import dace
from dace.autodiff import AutoDiffException, add_backward_pass
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion


def _nested_squares(size, *, overwrite_b=False, reuse_slot=False, b_read_index=None):
    b_size = 1 if reuse_slot else size
    inner = dace.SDFG("inner_squares")
    inner.add_symbol("i", dace.int64)
    for name in ("a", "b", "c"):
        inner.add_array(name, [b_size if name == "b" else size], dace.float64)

    if reuse_slot:
        b_write_memlet = dace.Memlet(data="b", subset=dace.subsets.Range([(0, 0, 1)]))
        b_read_memlet = dace.Memlet(data="b", subset=dace.subsets.Range([(0, 0, 1)]))
    else:
        b_write_memlet = dace.Memlet("b[i]")
        b_read_memlet = dace.Memlet(f"b[{b_read_index or 'i'}]")

    first = inner.add_state("square_a")
    sq_a = first.add_tasklet("square", {"x"}, {"y"}, "y = x * x")
    first.add_edge(first.add_read("a"), None, sq_a, "x", dace.Memlet("a[i]"))
    first.add_edge(sq_a, "y", first.add_write("b"), None, b_write_memlet)

    second = inner.add_state_after(first, "square_b")
    sq_b = second.add_tasklet("square", {"x"}, {"y"}, "y = x * x")
    second.add_edge(second.add_read("b"), None, sq_b, "x", b_read_memlet)
    second.add_edge(sq_b, "y", second.add_write("c"), None, dace.Memlet("c[i]"))

    sdfg = dace.SDFG("nested_output_in_map")
    for name in ("A", "B", "C"):
        sdfg.add_array(name, [b_size if name == "B" else size], dace.float64)
    sdfg.add_array("loss", [1], dace.float64)

    body = sdfg.add_state("forward")
    map_entry, map_exit = body.add_map("elements", {"i": f"0:{size}"})
    if reuse_slot:
        map_entry.map.schedule = dace.ScheduleType.Sequential
    nested = body.add_nested_sdfg(inner, ["a"], ["b", "c"], symbol_mapping={"i": "i"})
    body.add_memlet_path(body.add_read("A"), map_entry, nested, dst_conn="a", memlet=sdfg.make_array_memlet("A"))
    for connector, name in (("b", "B"), ("c", "C")):
        body.add_memlet_path(
            nested, map_exit, body.add_write(name), src_conn=connector, memlet=sdfg.make_array_memlet(name)
        )

    total = sdfg.add_state_after(body, "sum_c")
    reduce = total.add_reduce("lambda x, y: x + y", axes=None, identity=0.0)
    total.add_edge(total.add_read("C"), None, reduce, "_in", sdfg.make_array_memlet("C"))
    total.add_edge(reduce, "_out", total.add_write("loss"), None, dace.Memlet("loss[0]"))
    if overwrite_b:
        overwrite = sdfg.add_state_after(total, "overwrite_b")
        overwrite.add_edge(overwrite.add_read("C"), None, overwrite.add_write("B"), None, sdfg.make_array_memlet("C"))
    sdfg.validate()
    return sdfg


@pytest.mark.autodiff
@pytest.mark.parametrize("overwrite_b", [False, True])
@pytest.mark.parametrize("separate_sdfgs", [False, True])
def test_nested_output_used_in_map_backward(overwrite_b, separate_sdfgs):
    """Each map iteration writes b[i] = a[i]^2, then reads that output to compute c[i] = b[i]^2."""
    size = 8
    sdfg = _nested_squares(size, overwrite_b=overwrite_b)
    backward = add_backward_pass(sdfg, inputs=["A"], outputs=["loss"], simplify=False, separate_sdfgs=separate_sdfgs)
    sdfg.validate()
    if separate_sdfgs:
        backward.validate()

    a = np.arange(size, dtype=np.float64) - size // 2
    args = dict(A=a, B=np.zeros_like(a), C=np.zeros_like(a), loss=np.zeros(1))
    gradients = dict(gradient_loss=np.ones(1), gradient_A=np.zeros_like(a))
    if separate_sdfgs:
        if overwrite_b:
            (saved_b,) = sdfg.arglist().keys() - args.keys()
            args[saved_b] = np.empty_like(a)
        sdfg(**args)
        args.update(gradients)
        backward(**{name: args[name] for name in backward.arglist()})
    else:
        sdfg(**args, **gradients)
    np.testing.assert_allclose(args["B"], a**4 if overwrite_b else a**2)
    np.testing.assert_allclose(args["loss"], np.sum(a**4))
    np.testing.assert_allclose(gradients["gradient_A"], 4 * a**3)


@pytest.mark.autodiff
def test_nested_output_in_2d_nested_map():
    """Nested maps route a forwarded 2D nested SDFG output through every enclosing reversed map entry."""
    rows, cols = 4, 3
    inner = dace.SDFG("inner_2d_squares")
    inner.add_symbol("i", dace.int64)
    inner.add_symbol("j", dace.int64)
    for name in ("a", "b", "c"):
        inner.add_array(name, [rows, cols], dace.float64)

    first = inner.add_state("square_a")
    second = inner.add_state_after(first, "square_b")
    for state, source, target in ((first, "a", "b"), (second, "b", "c")):
        square = state.add_tasklet("square", {"x"}, {"y"}, "y = x * x")
        state.add_edge(state.add_read(source), None, square, "x", dace.Memlet(f"{source}[i, j]"))
        state.add_edge(square, "y", state.add_write(target), None, dace.Memlet(f"{target}[i, j]"))

    sdfg = dace.SDFG("nested_output_in_2d_map")
    for name in ("A", "B", "C"):
        sdfg.add_array(name, [rows, cols], dace.float64)
    sdfg.add_array("loss", [1], dace.float64)

    body = sdfg.add_state("forward")
    outer_entry, outer_exit = body.add_map("rows", {"i": f"0:{rows}"})
    inner_entry, inner_exit = body.add_map("cols", {"j": f"0:{cols}"})
    nested = body.add_nested_sdfg(inner, ["a"], ["b", "c"], symbol_mapping={"i": "i", "j": "j"})
    body.add_memlet_path(
        body.add_read("A"), outer_entry, inner_entry, nested, dst_conn="a", memlet=sdfg.make_array_memlet("A")
    )
    for connector, name in (("b", "B"), ("c", "C")):
        body.add_memlet_path(
            nested,
            inner_exit,
            outer_exit,
            body.add_write(name),
            src_conn=connector,
            memlet=sdfg.make_array_memlet(name),
        )

    total = sdfg.add_state_after(body, "sum_c")
    reduce = total.add_reduce("lambda x, y: x + y", axes=None, identity=0.0)
    total.add_edge(total.add_read("C"), None, reduce, "_in", sdfg.make_array_memlet("C"))
    total.add_edge(reduce, "_out", total.add_write("loss"), None, dace.Memlet("loss[0]"))
    sdfg.validate()

    add_backward_pass(sdfg, inputs=["A"], outputs=["loss"], simplify=False)
    sdfg.validate()

    a = np.arange(rows * cols, dtype=np.float64).reshape(rows, cols) - 5.0
    b = np.zeros_like(a)
    c = np.zeros_like(a)
    loss = np.zeros(1)
    grad_a = np.zeros_like(a)
    sdfg(A=a, B=b, C=c, loss=loss, gradient_loss=np.ones(1), gradient_A=grad_a)
    np.testing.assert_allclose(b, a**2)
    np.testing.assert_allclose(loss, np.sum(a**4))
    np.testing.assert_allclose(grad_a, 4 * a**3)


@pytest.mark.autodiff
def test_nested_output_with_symbolic_affine_index():
    """An affine index using an invariant symbol (N - 1 - i) distinguishes map iterations."""
    N = dace.symbol("N", dace.int64)
    inner = dace.SDFG("inner_reversed_squares")
    inner.add_symbol("N", dace.int64)
    inner.add_symbol("i", dace.int64)
    for name in ("a", "b", "c"):
        inner.add_array(name, [N], dace.float64)

    first = inner.add_state("square_a")
    second = inner.add_state_after(first, "square_b")
    for state, source, src_index, target, dst_index in (
        (first, "a", "i", "b", "N - 1 - i"),
        (second, "b", "N - 1 - i", "c", "i"),
    ):
        square = state.add_tasklet("square", {"x"}, {"y"}, "y = x * x")
        state.add_edge(state.add_read(source), None, square, "x", dace.Memlet(f"{source}[{src_index}]"))
        state.add_edge(square, "y", state.add_write(target), None, dace.Memlet(f"{target}[{dst_index}]"))

    sdfg = dace.SDFG("nested_output_symbolic_affine")
    sdfg.add_symbol("N", dace.int64)
    for name in ("A", "B", "C"):
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_array("loss", [1], dace.float64)

    body = sdfg.add_state("forward")
    map_entry, map_exit = body.add_map("elements", {"i": "0:N"})
    nested = body.add_nested_sdfg(inner, ["a"], ["b", "c"], symbol_mapping={"i": "i", "N": "N"})
    body.add_memlet_path(body.add_read("A"), map_entry, nested, dst_conn="a", memlet=sdfg.make_array_memlet("A"))
    for connector, name in (("b", "B"), ("c", "C")):
        body.add_memlet_path(
            nested, map_exit, body.add_write(name), src_conn=connector, memlet=sdfg.make_array_memlet(name)
        )

    total = sdfg.add_state_after(body, "sum_c")
    reduce = total.add_reduce("lambda x, y: x + y", axes=None, identity=0.0)
    total.add_edge(total.add_read("C"), None, reduce, "_in", sdfg.make_array_memlet("C"))
    total.add_edge(reduce, "_out", total.add_write("loss"), None, dace.Memlet("loss[0]"))
    sdfg.validate()

    add_backward_pass(sdfg, inputs=["A"], outputs=["loss"], simplify=False)
    sdfg.validate()

    size = 6
    a = np.arange(size, dtype=np.float64) - 2.5
    b = np.zeros_like(a)
    c = np.zeros_like(a)
    loss = np.zeros(1)
    grad_a = np.zeros_like(a)
    sdfg(A=a, B=b, C=c, loss=loss, gradient_loss=np.ones(1), gradient_A=grad_a, N=size)
    np.testing.assert_allclose(b, (a**2)[::-1])
    np.testing.assert_allclose(loss, np.sum(a**4))
    np.testing.assert_allclose(grad_a, 4 * a**3)


@pytest.mark.autodiff
def test_nested_output_in_loop_stored():
    """A mapped nested SDFG output inside a LoopRegion is stored per loop step with leading loop dimensions."""
    size = 4
    steps = 3
    inner = dace.SDFG("inner_loop_squares")
    inner.add_symbol("i", dace.int64)
    for name in ("a", "b", "c"):
        inner.add_array(name, [size], dace.float64)

    first = inner.add_state("square_a")
    second = inner.add_state_after(first, "square_b")
    for state, source, target in ((first, "a", "b"), (second, "b", "c")):
        square = state.add_tasklet("square", {"x"}, {"y"}, "y = x * x")
        state.add_edge(state.add_read(source), None, square, "x", dace.Memlet(f"{source}[i]"))
        state.add_edge(square, "y", state.add_write(target), None, dace.Memlet(f"{target}[i]"))

    sdfg = dace.SDFG("nested_output_in_loop")
    for name in ("A", "B", "C"):
        sdfg.add_array(name, [size], dace.float64)
    sdfg.add_array("step_loss", [steps], dace.float64, transient=True)
    sdfg.add_array("loss", [1], dace.float64)

    loop = LoopRegion("steps", f"t < {steps}", "t", "t = 0", "t = t + 1")
    sdfg.add_node(loop, is_start_block=True)

    body = loop.add_state("forward", is_start_block=True)
    map_entry, map_exit = body.add_map("elements", {"i": f"0:{size}"})
    nested = body.add_nested_sdfg(inner, ["a"], ["b", "c"], symbol_mapping={"i": "i"})
    body.add_memlet_path(body.add_read("A"), map_entry, nested, dst_conn="a", memlet=sdfg.make_array_memlet("A"))
    for connector, name in (("b", "B"), ("c", "C")):
        body.add_memlet_path(
            nested, map_exit, body.add_write(name), src_conn=connector, memlet=sdfg.make_array_memlet(name)
        )

    accum = loop.add_state_after(body, "accum_step")
    reduce_step = accum.add_reduce("lambda x, y: x + y", axes=None, identity=0.0)
    accum.add_edge(accum.add_read("C"), None, reduce_step, "_in", sdfg.make_array_memlet("C"))
    accum.add_edge(reduce_step, "_out", accum.add_write("step_loss"), None, dace.Memlet("step_loss[t]"))

    bump = loop.add_state_after(accum, "bump_a")
    bump.add_mapped_tasklet(
        "inc",
        {"i": f"0:{size}"},
        {"x": dace.Memlet("A[i]")},
        "y = x + 1.0",
        {"y": dace.Memlet("A[i]")},
        external_edges=True,
    )

    total = sdfg.add_state_after(loop, "sum_steps")
    reduce_all = total.add_reduce("lambda x, y: x + y", axes=None, identity=0.0)
    total.add_edge(total.add_read("step_loss"), None, reduce_all, "_in", sdfg.make_array_memlet("step_loss"))
    total.add_edge(reduce_all, "_out", total.add_write("loss"), None, dace.Memlet("loss[0]"))
    sdfg.validate()

    add_backward_pass(sdfg, inputs=["A"], outputs=["loss"], simplify=False)
    sdfg.validate()

    a0 = np.array([-1.5, 0.5, 1.0, 2.0], dtype=np.float64)
    a = a0.copy()
    b = np.zeros_like(a)
    c = np.zeros_like(a)
    loss = np.zeros(1)
    grad_a = np.zeros_like(a)
    sdfg(A=a, B=b, C=c, loss=loss, gradient_loss=np.ones(1), gradient_A=grad_a)

    expected_loss = sum(np.sum((a0 + t) ** 4) for t in range(steps))
    expected_grad = sum(4 * (a0 + t) ** 3 for t in range(steps))
    np.testing.assert_allclose(loss, expected_loss)
    np.testing.assert_allclose(grad_a, expected_grad)


@pytest.mark.autodiff
def test_nested_inout_output_used_in_map_backward():
    """For an inout connector on a nested SDFG, the backward pass reads the post-update output, not the input."""
    size = 8
    inner = dace.SDFG("inner_inout_square")
    inner.add_symbol("i", dace.int64)
    for name in ("a", "b", "c"):
        inner.add_array(name, [size], dace.float64)

    first = inner.add_state("add_to_b")
    add_task = first.add_tasklet("add", {"x": None, "y": None}, {"z": None}, "z = x + y")
    first.add_edge(first.add_read("a"), None, add_task, "x", dace.Memlet("a[i]"))
    first.add_edge(first.add_read("b"), None, add_task, "y", dace.Memlet("b[i]"))
    first.add_edge(add_task, "z", first.add_write("b"), None, dace.Memlet("b[i]"))

    second = inner.add_state_after(first, "square_b")
    sq_task = second.add_tasklet("square", {"x"}, {"y"}, "y = x * x")
    second.add_edge(second.add_read("b"), None, sq_task, "x", dace.Memlet("b[i]"))
    second.add_edge(sq_task, "y", second.add_write("c"), None, dace.Memlet("c[i]"))

    sdfg = dace.SDFG("nested_inout_output_in_map")
    for name in ("A", "B", "C"):
        sdfg.add_array(name, [size], dace.float64)
    sdfg.add_array("loss", [1], dace.float64)

    body = sdfg.add_state("forward")
    map_entry, map_exit = body.add_map("elements", {"i": f"0:{size}"})
    nested = body.add_nested_sdfg(inner, ["a", "b"], ["b", "c"], symbol_mapping={"i": "i"})
    body.add_memlet_path(body.add_read("A"), map_entry, nested, dst_conn="a", memlet=sdfg.make_array_memlet("A"))
    body.add_memlet_path(body.add_read("B"), map_entry, nested, dst_conn="b", memlet=sdfg.make_array_memlet("B"))
    for connector, name in (("b", "B"), ("c", "C")):
        body.add_memlet_path(
            nested, map_exit, body.add_write(name), src_conn=connector, memlet=sdfg.make_array_memlet(name)
        )

    total = sdfg.add_state_after(body, "sum_c")
    reduce = total.add_reduce("lambda x, y: x + y", axes=None, identity=0.0)
    total.add_edge(total.add_read("C"), None, reduce, "_in", sdfg.make_array_memlet("C"))
    total.add_edge(reduce, "_out", total.add_write("loss"), None, dace.Memlet("loss[0]"))
    sdfg.validate()

    add_backward_pass(sdfg, inputs=["A"], outputs=["loss"], simplify=False)
    sdfg.validate()

    a = np.arange(size, dtype=np.float64) - 3.0
    b_init = np.linspace(1.0, 2.0, size)
    b = b_init.copy()
    c = np.zeros_like(a)
    loss = np.zeros(1)
    grad_a = np.zeros_like(a)
    sdfg(A=a, B=b, C=c, loss=loss, gradient_loss=np.ones(1), gradient_A=grad_a)

    expected_b = b_init + a
    np.testing.assert_allclose(b, expected_b)
    np.testing.assert_allclose(loss, np.sum(expected_b**2))
    np.testing.assert_allclose(grad_a, 2 * expected_b)


@pytest.mark.autodiff
def test_reused_nested_output_in_sequential_map():
    """Writing to a constant slot b[0] across map iterations must be rejected."""
    sdfg = _nested_squares(8, reuse_slot=True)
    with pytest.raises(AutoDiffException, match="map iterations may overwrite"):
        add_backward_pass(sdfg, inputs=["A"], outputs=["loss"], simplify=False)


@pytest.mark.autodiff
def test_coupled_2d_nested_output_in_map_rejected():
    """Indexing a 1D output with i + j across a 2D map (i, j) aliases iterations and must be rejected."""
    rows, cols = 3, 3
    inner = dace.SDFG("inner_coupled")
    inner.add_symbol("i", dace.int64)
    inner.add_symbol("j", dace.int64)
    inner.add_array("a", [rows, cols], dace.float64)
    inner.add_array("b", [rows + cols], dace.float64)
    inner.add_array("c", [rows, cols], dace.float64)

    first = inner.add_state("square_a")
    t1 = first.add_tasklet("square", {"x"}, {"y"}, "y = x * x")
    first.add_edge(first.add_read("a"), None, t1, "x", dace.Memlet("a[i, j]"))
    first.add_edge(t1, "y", first.add_write("b"), None, dace.Memlet("b[i + j]"))

    second = inner.add_state_after(first, "square_b")
    t2 = second.add_tasklet("square", {"x"}, {"y"}, "y = x * x")
    second.add_edge(second.add_read("b"), None, t2, "x", dace.Memlet("b[i + j]"))
    second.add_edge(t2, "y", second.add_write("c"), None, dace.Memlet("c[i, j]"))

    sdfg = dace.SDFG("coupled_nested_output")
    sdfg.add_array("A", [rows, cols], dace.float64)
    sdfg.add_array("B", [rows + cols], dace.float64)
    sdfg.add_array("C", [rows, cols], dace.float64)
    sdfg.add_array("loss", [1], dace.float64)

    body = sdfg.add_state("forward")
    map_entry, map_exit = body.add_map("grid", {"i": f"0:{rows}", "j": f"0:{cols}"})
    map_entry.map.schedule = dace.ScheduleType.Sequential
    nested = body.add_nested_sdfg(inner, ["a"], ["b", "c"], symbol_mapping={"i": "i", "j": "j"})
    body.add_memlet_path(body.add_read("A"), map_entry, nested, dst_conn="a", memlet=sdfg.make_array_memlet("A"))
    for connector, name in (("b", "B"), ("c", "C")):
        body.add_memlet_path(
            nested, map_exit, body.add_write(name), src_conn=connector, memlet=sdfg.make_array_memlet(name)
        )

    total = sdfg.add_state_after(body, "sum_c")
    reduce = total.add_reduce("lambda x, y: x + y", axes=None, identity=0.0)
    total.add_edge(total.add_read("C"), None, reduce, "_in", sdfg.make_array_memlet("C"))
    total.add_edge(reduce, "_out", total.add_write("loss"), None, dace.Memlet("loss[0]"))
    sdfg.validate()

    with pytest.raises(AutoDiffException, match="map iterations may overwrite"):
        add_backward_pass(sdfg, inputs=["A"], outputs=["loss"], simplify=False)


@pytest.mark.autodiff
def test_cross_iteration_read_nested_output_rejected():
    """Writing b[i] while reading a different index b[0] must be rejected."""
    sdfg = _nested_squares(8, b_read_index="0")
    with pytest.raises(AutoDiffException, match="map iterations may overwrite"):
        add_backward_pass(sdfg, inputs=["A"], outputs=["loss"], simplify=False)


@pytest.mark.autodiff
def test_wcr_nested_output_in_map_rejected():
    """A nested SDFG output with write-conflict resolution cannot be forwarded as a per-iteration value."""
    sdfg = _nested_squares(8)
    body = sdfg.start_state
    nested = next(n for n in body.nodes() if isinstance(n, nodes.NestedSDFG))
    b_edge = next(body.out_edges_by_connector(nested, "b"))
    for edge in body.memlet_path(b_edge):
        edge.data.wcr = "lambda x, y: x + y"
    sdfg.validate()

    with pytest.raises(AutoDiffException, match="Cannot forward nested SDFG output .* with write-conflict resolution"):
        add_backward_pass(sdfg, inputs=["A"], outputs=["loss"], simplify=False)


@pytest.mark.autodiff
def test_scope_local_nested_output_rejected():
    """A scope-local access node inside the map cannot be forwarded out of the scope."""
    sdfg = _nested_squares(8)
    sdfg.arrays["B"].transient = True
    body = sdfg.start_state
    nested = next(n for n in body.nodes() if isinstance(n, nodes.NestedSDFG))
    b_edge = next(body.out_edges_by_connector(nested, "b"))
    body.remove_memlet_path(b_edge)
    nested.add_out_connector("b")
    body.add_edge(nested, "b", body.add_write("B"), None, sdfg.make_array_memlet("B"))
    sdfg.validate()

    with pytest.raises(AutoDiffException, match="scope-local access node"):
        add_backward_pass(sdfg, inputs=["A"], outputs=["loss"], simplify=False)


if __name__ == "__main__":
    for overwrite_b in (False, True):
        for separate_sdfgs in (False, True):
            test_nested_output_used_in_map_backward(overwrite_b, separate_sdfgs)
    test_nested_output_in_2d_nested_map()
    test_nested_output_with_symbolic_affine_index()
    test_nested_output_in_loop_stored()
    test_nested_inout_output_used_in_map_backward()
    test_reused_nested_output_in_sequential_map()
    test_coupled_2d_nested_output_in_map_rejected()
    test_cross_iteration_read_nested_output_rejected()
    test_wcr_nested_output_in_map_rejected()
    test_scope_local_nested_output_rejected()
