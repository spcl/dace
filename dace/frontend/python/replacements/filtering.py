# Copyright 2019-2025 ETH Zurich and the DaCe authors. All rights reserved.
"""
Contains replacements for filtering functions. This module includes functions from both
NumPy's Indexing Routines and Sorting, Searching, and Counting Functions.
"""

from dace import SDFG, Memlet, SDFGState, data, dtypes, nodes, subsets
from dace.frontend.common import op_repository as oprepo
from dace.frontend.python.replacements.utils import ProgramVisitor, broadcast_together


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

    cond_arr = sdfg.arrays[cond_operand]
    try:
        left_arr = sdfg.arrays[left_operand]
    except KeyError:
        left_arr = None
    try:
        right_arr = sdfg.arrays[right_operand]
    except KeyError:
        right_arr = None

    left_type = left_arr.dtype if left_arr else dtypes.dtype_to_typeclass(type(left_operand))
    right_type = right_arr.dtype if right_arr else dtypes.dtype_to_typeclass(type(right_operand))

    # Implicit Python coversion implemented as casting
    arguments = [cond_arr, left_arr or left_type, right_arr or right_type]
    tasklet_args = ["__incond", "__in1" if left_arr else left_operand, "__in2" if right_arr else right_operand]
    result_type, casting = result_type(arguments[1:])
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
    full_shape = broadcast_together(broadcast_together(left_shape, right_shape)[0], cond_shape)[0]
    (out_shape, all_idx_dict, out_idx, left_idx, _) = broadcast_together(left_shape, full_shape)
    right_idx = broadcast_together(right_shape, full_shape)[3]
    cond_idx = broadcast_together(cond_shape, full_shape)[3]

    # Fix for Scalars
    if isinstance(left_arr, data.Scalar):
        left_idx = subsets.Range([(0, 0, 1)])
    if isinstance(right_arr, data.Scalar):
        right_idx = subsets.Range([(0, 0, 1)])
    if isinstance(cond_arr, data.Scalar):
        cond_idx = subsets.Range([(0, 0, 1)])

    if left_arr is None and right_arr is None:
        raise ValueError("Both x and y cannot be scalars in numpy.where")
    storage = left_arr.storage if left_arr else right_arr.storage

    out_operand, out_arr = sdfg.add_transient(
        visitor.get_target_name(), out_shape, result_type, storage, find_new_name=True
    )

    if list(out_shape) == [1]:
        tasklet = state.add_tasklet(
            "_where_",
            {"__incond", "__in1", "__in2"},
            {"__out"},
            f"__out = {tasklet_args[1]} if __incond else {tasklet_args[2]}",
        )
        n0 = state.add_read(cond_operand)
        n3 = state.add_write(out_operand)
        if generated_nodes is not None:
            generated_nodes.add(tasklet)
            generated_nodes.add(n0)
            generated_nodes.add(n3)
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
    elif merge_node_expresses_where(sdfg.arrays, cond_operand, left_operand, right_operand, out_operand):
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
            f"__out = {tasklet_args[1]} if __incond else {tasklet_args[2]}",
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


# -------------------------------------------------------------------- #
#  Descriptor inference for filtering (schedule-tree frontend)         #
# -------------------------------------------------------------------- #

from dace.frontend.common.op_repository import infers_descriptor
from dace.frontend.python.replacements.operators import result_type
from dace.frontend.python.replacements.type_inference import _get_desc


def _where_operand_value(input_descs, operand):
    desc = _get_desc(input_descs, operand)
    if desc is not None:
        return desc
    return operand


def _where_operand_shape(operand) -> list[int]:
    if isinstance(operand, data.Data):
        return list(operand.shape)
    return [1]


@infers_descriptor("numpy.where")
def _infer_where(input_descs, cond_operand, left_operand=None, right_operand=None, **_kw):
    if left_operand is None or right_operand is None:
        return None

    cond_desc = _get_desc(input_descs, cond_operand)
    if cond_desc is None:
        return None

    left_value = _where_operand_value(input_descs, left_operand)
    right_value = _where_operand_value(input_descs, right_operand)

    if not isinstance(left_value, data.Data) and not isinstance(right_value, data.Data):
        return None

    try:
        result_dtype, _casting = result_type([left_value, right_value])
    except Exception:
        return None

    if not isinstance(result_dtype, dtypes.typeclass):
        return None

    try:
        out_shape, _all_idx, _out_idx, _left_idx, _right_idx = broadcast_together(
            _where_operand_shape(left_value), _where_operand_shape(right_value)
        )
        # A condition wider than both operands widens the result
        out_shape = broadcast_together(list(cond_desc.shape), out_shape)[0]
    except Exception:
        return None

    return data.Array(result_dtype, list(out_shape), transient=True)


@infers_descriptor("numpy.select")
def _infer_select(input_descs, cond_list, choice_list, default=None, **_kw):
    if not isinstance(cond_list, (tuple, list)) or not isinstance(choice_list, (tuple, list)):
        return None
    if len(cond_list) != len(choice_list) or len(cond_list) == 0:
        return None

    current = 0 if default is None else default
    for cond_operand, left_operand in reversed(list(zip(cond_list, choice_list))):
        current = _infer_where(input_descs, cond_operand, left_operand, current)
        if current is None:
            return None
    return current
