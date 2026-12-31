# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Contains replacements for filtering functions. This module includes functions from both
NumPy's Indexing Routines and Sorting, Searching, and Counting Functions.
"""

from numbers import Number

from dace import SDFG, Memlet, SDFGState, data, dtypes, nodes, subsets, symbolic
from dace.frontend.common import op_repository as oprepo
from dace.frontend.python.replacements.operators import typing_operand
from dace.frontend.python.replacements.utils import ProgramVisitor, broadcast_together


def branch_argument(
    visitor: ProgramVisitor, sdfg: SDFG, operand, arr: data.Data | None
) -> data.Data | Number | dtypes.typeclass:
    """One ``numpy.where`` branch as ``result_type`` weighs it: the array, or a Python number of its kind when the
    container holds a Python value; a Python number as itself, a weak operand (NEP 50: ``where(c, x, 1.0)`` keeps
    ``x``'s float type); else the scalar's dtype.

    A symbolic scalar (``2 * N``) reaches here as a sympy expression, whose Python ``type()`` --
    ``sympy.Mul`` and friends -- is in no dtype map.
    """
    if arr is not None:
        return typing_operand(visitor, sdfg, operand)
    if isinstance(operand, Number):
        return operand
    if symbolic.issymbolic(operand):
        return symbolic.symtype(operand, visitor.symbol_types())
    return dtypes.dtype_to_typeclass(type(operand))


def branch_code(operand) -> str:
    """The branch spelled for the tasklet: sympy prints ``**`` and ``/``, C++ needs neither."""
    return symbolic.symstr(operand) if symbolic.issymbolic(operand) else operand


def merge_node_expresses_where(arrays: dict, cond: str, left: str, right: str, out: str) -> bool:
    """Whether ``out = where(cond, left, right)`` is exactly a MergeLibraryNode: three arrays of one type (so no
    cast), and a condition that does not widen the result."""
    if left not in arrays or right not in arrays or arrays[left].dtype != arrays[right].dtype:
        return False
    return list(broadcast_together(arrays[cond].shape, arrays[out].shape)[0]) == list(arrays[out].shape)


def where_as_merge_node(
    state: SDFGState,
    cond: str,
    left: str,
    right: str,
    out: str,
    left_node: nodes.AccessNode | None,
    right_node: nodes.AccessNode | None,
    generated_nodes: set[nodes.Node] | None,
) -> None:
    """Wire ``out = where(cond, left, right)`` as a MergeLibraryNode, reusing the given access nodes."""
    from dace.libraries.standard.nodes import MergeLibraryNode  # Avoid import loop

    arrays = state.sdfg.arrays
    node = MergeLibraryNode("_where_")
    new_nodes = [node, state.add_write(out)]
    state.add_edge(node, node.OUTPUT_CONNECTOR_NAME, new_nodes[1], None, Memlet.from_array(out, arrays[out]))
    for conn, name, given in (
        (node.TRUE_CONNECTOR_NAME, left, left_node),
        (node.FALSE_CONNECTOR_NAME, right, right_node),
        (node.MASK_CONNECTOR_NAME, cond, None),
    ):
        src = given or state.add_read(name)
        new_nodes += [] if given else [src]
        state.add_edge(src, None, node, conn, Memlet.from_array(name, arrays[name]))
    if generated_nodes is not None:
        generated_nodes.update(new_nodes)


@oprepo.replaces("numpy.where")
def _array_array_where(
    visitor: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    cond_operand: str,
    left_operand: str = None,
    right_operand: str = None,
    generated_nodes: set[nodes.Node] | None = None,
    left_operand_node: nodes.AccessNode | None = None,
    right_operand_node: nodes.AccessNode | None = None,
):
    from dace.frontend.python.replacements.operators import result_type

    if left_operand is None or right_operand is None:
        raise ValueError("numpy.where is only supported for the case where x and y are given")

    # A condition on symbols alone (``b == 0`` with a loop variable) is no container: it is written into the tasklet
    cond_arr = sdfg.arrays[cond_operand] if isinstance(cond_operand, str) else None
    try:
        left_arr = sdfg.arrays[left_operand]
    except KeyError:
        left_arr = None
    try:
        right_arr = sdfg.arrays[right_operand]
    except KeyError:
        right_arr = None

    # Implicit Python coversion implemented as casting
    arguments = [
        cond_arr,
        branch_argument(visitor, sdfg, left_operand, left_arr),
        branch_argument(visitor, sdfg, right_operand, right_arr),
    ]
    tasklet_args = [
        "__incond" if cond_arr else branch_code(cond_operand),
        "__in1" if left_arr else branch_code(left_operand),
        "__in2" if right_arr else branch_code(right_operand),
    ]
    result_type, casting = result_type(arguments[1:], symbols=visitor.symbol_types())
    left_cast = casting[0]
    right_cast = casting[1]

    if left_cast is not None:
        tasklet_args[1] = f"{str(left_cast).replace('::', '.')}({tasklet_args[1]})"
    if right_cast is not None:
        tasklet_args[2] = f"{str(right_cast).replace('::', '.')}({tasklet_args[2]})"

    left_shape = left_arr.shape if left_arr else [1]
    right_shape = right_arr.shape if right_arr else [1]
    cond_shape = cond_arr.shape if cond_arr else [1]

    # The result has the broadcast shape of all three arguments: a condition wider than both operands widens it
    facts = sdfg.facts()
    full_shape = broadcast_together(
        broadcast_together(left_shape, right_shape, facts=facts)[0], cond_shape, facts=facts
    )[0]
    (out_shape, all_idx_dict, out_idx, left_idx, _) = broadcast_together(left_shape, full_shape, facts=facts)
    right_idx = broadcast_together(right_shape, full_shape, facts=facts)[3]
    cond_idx = broadcast_together(cond_shape, full_shape, facts=facts)[3]

    # Fix for Scalars
    if isinstance(left_arr, data.Scalar):
        left_idx = subsets.Range([(0, 0, 1)])
    if isinstance(right_arr, data.Scalar):
        right_idx = subsets.Range([(0, 0, 1)])
    if isinstance(cond_arr, data.Scalar):
        cond_idx = subsets.Range([(0, 0, 1)])

    if left_arr is None and right_arr is None:
        # Both x and y are constants: the result -- and the iteration space -- is shaped like `cond`.
        if cond_arr is None or isinstance(cond_arr, data.Scalar):
            raise ValueError(
                "numpy.where with scalar x, y and a scalar condition returns a 0-dimensional array, "
                "which DaCe cannot represent"
            )
        storage = cond_arr.storage
    else:
        storage = left_arr.storage if left_arr else right_arr.storage

    out_operand, out_arr = sdfg.add_transient(
        visitor.get_target_name(), out_shape, result_type, storage, find_new_name=True
    )

    if list(out_shape) == [1]:
        # Constant operands are inlined in the tasklet code, so they get no connector
        in_connectors = {"__incond": None} if cond_arr else {}
        if left_arr:
            in_connectors["__in1"] = None
        if right_arr:
            in_connectors["__in2"] = None
        tasklet = state.add_tasklet(
            "_where_",
            in_connectors,
            {"__out": None},
            f"__out = {tasklet_args[1]} if {tasklet_args[0]} else {tasklet_args[2]}",
        )
        n0 = state.add_read(cond_operand) if cond_arr else None
        n3 = state.add_write(out_operand)
        if generated_nodes is not None:
            generated_nodes.add(tasklet)
            if n0:
                generated_nodes.add(n0)
            generated_nodes.add(n3)
        if n0:
            state.add_edge(n0, None, tasklet, "__incond", Memlet.from_array(cond_operand, cond_arr))
        if left_arr:
            if left_operand_node:
                n1 = left_operand_node
            else:
                n1 = state.add_read(left_operand)
                if generated_nodes is not None:
                    generated_nodes.add(n1)
            state.add_edge(n1, None, tasklet, "__in1", Memlet.from_array(left_operand, left_arr))
        if right_arr:
            if right_operand_node:
                n2 = right_operand_node
            else:
                n2 = state.add_read(right_operand)
                if generated_nodes is not None:
                    generated_nodes.add(n2)
            state.add_edge(n2, None, tasklet, "__in2", Memlet.from_array(right_operand, right_arr))
        state.add_edge(tasklet, "__out", n3, None, Memlet.from_array(out_operand, out_arr))
    elif cond_arr and merge_node_expresses_where(sdfg.arrays, cond_operand, left_operand, right_operand, out_operand):
        where_as_merge_node(
            state,
            cond_operand,
            left_operand,
            right_operand,
            out_operand,
            left_operand_node,
            right_operand_node,
            generated_nodes,
        )
    else:
        inputs = {}
        if cond_arr:
            inputs["__incond"] = Memlet.simple(cond_operand, cond_idx)
        if left_arr:
            inputs["__in1"] = Memlet.simple(left_operand, left_idx)
        if right_arr:
            inputs["__in2"] = Memlet.simple(right_operand, right_idx)

        input_nodes = {}
        if left_operand_node:
            input_nodes[left_operand] = left_operand_node
        if right_operand_node:
            input_nodes[right_operand] = right_operand_node
        tasklet, me, mx = state.add_mapped_tasklet(
            "_where_",
            all_idx_dict,
            inputs,
            f"__out = {tasklet_args[1]} if {tasklet_args[0]} else {tasklet_args[2]}",
            {"__out": Memlet.simple(out_operand, out_idx)},
            external_edges=True,
            input_nodes=input_nodes,
        )
        if generated_nodes is not None:
            generated_nodes.add(tasklet)
            generated_nodes.add(me)
            for ie in state.in_edges(me):
                if ie.src is not left_operand_node and ie.src is not right_operand_node:
                    generated_nodes.add(ie.src)
            generated_nodes.add(mx)
            for oe in state.out_edges(mx):
                generated_nodes.add(oe.dst)

    return out_operand


@oprepo.replaces("numpy.select")
def _array_array_select(
    visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, cond_list: list[str], choice_list: list[str], default=None
):
    if len(cond_list) != len(choice_list):
        raise ValueError("numpy.select is only valid with same-length condition and choice lists")

    default_operand = default if default is not None else 0

    i = len(cond_list) - 1
    cond_operand = cond_list[i]
    left_operand = choice_list[i]
    right_operand = default_operand
    right_operand_node = None
    out_operand = None
    while i >= 0:
        generated_nodes = set()
        out_operand = _array_array_where(
            visitor,
            sdfg,
            state,
            cond_operand,
            left_operand,
            right_operand,
            generated_nodes=generated_nodes,
            right_operand_node=right_operand_node,
        )
        i -= 1
        cond_operand = cond_list[i]
        left_operand = choice_list[i]
        right_operand = out_operand
        right_operand_node = None
        for nd in generated_nodes:
            if isinstance(nd, nodes.AccessNode) and nd.data == out_operand:
                right_operand_node = nd

    return out_operand


def sort_along(
    pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, axis: int | None, order: object, argsort: bool
) -> str:
    """``numpy.sort`` / ``numpy.argsort`` of ``a`` along ``axis`` as one Sort library node, stable (``kind`` only
    picks NumPy's algorithm; the sorted keys are the same, and ties keep their order). ``axis=None`` sorts a 1-D
    array; NumPy flattens a wider one first, which is refused."""
    from dace.libraries.sort.nodes import Sort  # Avoid import loop

    if order is not None:
        raise ValueError("numpy.sort and numpy.argsort with order= (structured fields) are not supported")
    desc = sdfg.arrays[a]
    ndim = len(desc.shape)
    if axis is None:
        if ndim != 1:
            raise ValueError("numpy.sort/argsort with axis=None flattens the array first, which is not supported")
        axis = 0
    if not -ndim <= axis < ndim:
        raise ValueError(f"axis {axis} is out of bounds for an array of dimension {ndim}")
    out, out_desc = pv.add_temp_transient(desc.shape, dtypes.int64 if argsort else desc.dtype, desc.storage)
    node = Sort("argsort" if argsort else "sort", axis=axis % ndim, argsort=argsort)
    state.add_edge(state.add_read(a), None, node, "_keys_in", Memlet.from_array(a, desc))
    state.add_edge(node, "_out", state.add_write(out), None, Memlet.from_array(out, out_desc))
    return out


@oprepo.replaces("numpy.sort")
def _numpy_sort(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, axis=-1, kind=None, order=None) -> str:
    return sort_along(pv, sdfg, state, a, axis, order, argsort=False)


@oprepo.replaces("numpy.argsort")
def _numpy_argsort(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, axis=-1, kind=None, order=None) -> str:
    return sort_along(pv, sdfg, state, a, axis, order, argsort=True)
