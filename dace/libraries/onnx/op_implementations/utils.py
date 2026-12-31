# Copyright 2019-2025 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import copy
import inspect
import textwrap
from collections.abc import Callable
from typing import Any

import dace
from dace import SDFG, SDFGState, nodes
from dace.frontend.python.parser import DaceProgram
from dace.libraries.onnx.forward_implementation_abc import ONNXForward
from dace.libraries.onnx.nodes import onnx_op
from dace.libraries.onnx.nodes.node_utils import parse_variadic_param
from dace.libraries.standard.helper import adopt_descriptors
from dace.registry import autoregister
from dace.sdfg.utils import in_desc_with_name, out_desc_with_name


def op_implementation(op, name):
    """A decorator that registers an op implementation.

    It should be used on classes that extend :class:`~dace.libraries.onnx.forward_implementation_abc.ONNXForward`.

    :param op: The ONNX name of the op to register for.
    :param name: The name of the implementation.
    """

    def dec(cls):
        if cls.__doc__ is not None:
            cls.__doc__ += f"""
                :Implementation name: ``"{name}"``
                """
        else:
            cls.__doc__ = f"""
                :Implementation name: ``"{name}"``
                """

        return autoregister(cls, op=op, name=name)

    return dec


def program_for_node(
    program, sdfg: SDFG, state: SDFGState, node: onnx_op.ONNXOp, extra_vars: dict[str, Any] | None = None
) -> SDFG:
    """Expand a function to a DaCe program.

    The dtypes for the arguments will be extracted by matching the parameter names to edges.

    All inputs that are not specified as parameters will be removed using
    constant_folding.remove_node_and_computation.

    :param program: The function to expand into a DaCe program.
    :param sdfg: The parent SDFG.
    :param state: The SDFG state containing the node.
    :param node: The ONNX node to create a program for.
    :param extra_vars: Optional extra variables to add to the program.
    :return: A new SDFG implementing the program.
    """

    from dace.transformation.onnx import constant_folding  # avoid import loop

    input_names = node.schema.non_variadic_inputs()
    variadic_input_names = node.schema.variadic_inputs()

    output_names = node.schema.non_variadic_outputs()
    variadic_output_names = node.schema.variadic_outputs()

    if set(input_names).intersection(output_names):
        # This is currently the case for only one ONNX op
        raise ValueError(
            f"program_for_node cannot be applied on nodes of this type; '{set(input_names).intersection(output_names)}' are both an input and an output"
        )

    params = inspect.signature(program).parameters
    connectors_to_remove = set(input_names).difference(params)

    annotations = {}
    for name in params.keys():
        if name in input_names or ("__" in name and parse_variadic_param(name)[0] in variadic_input_names):
            annotations[name] = in_desc_with_name(node, state, sdfg, name)
        elif name in output_names or ("__" in name and parse_variadic_param(name)[0] in variadic_output_names):
            annotations[name] = out_desc_with_name(node, state, sdfg, name)
        else:
            raise ValueError(f"'{name}' was not found as an input or output for {node.schema.name}")

    # The program is parsed over packed arrays; the operands' own strides may name one of its loops
    strided = {
        name: desc
        for name, desc in annotations.items()
        if isinstance(desc, dace.data.Array) and not desc.is_packed_c_strides()
    }
    for name, desc in strided.items():
        annotations[name] = copy.deepcopy(desc)
        annotations[name].set_shape(desc.shape)
    program.__annotations__ = annotations

    program.__name__ = node.label + "_expansion"
    result = DaceProgram(program, (), {}, False, dace.DeviceType.CPU)
    if extra_vars is not None:
        result.global_vars.update(extra_vars)

    for conn in connectors_to_remove:
        constant_folding.remove_node_and_computation(sdfg, state, node, conn)

    nsdfg = result.to_sdfg()
    for name, desc in strided.items():
        strided[name] = copy.deepcopy(desc)
        strided[name].transient = nsdfg.arrays[name].transient
    adopt_descriptors(nsdfg, strided)
    return nsdfg


def empty_sdfg_for_node(
    sdfg: SDFG, state: SDFGState, node: onnx_op.ONNXOp, add_access_nodes=True
) -> tuple[SDFG, SDFGState, dict[str, nodes.AccessNode], dict[str, nodes.AccessNode]]:
    """Given a node, return an SDFG that can be used as a nested SDFG expansion for that node.

    The dtypes for the arguments will be extracted by matching the parameter names to edges.

    :param sdfg: The parent SDFG.
    :param state: The SDFG state containing the node.
    :param node: The ONNX node to create an SDFG for.
    :param add_access_nodes: Whether to add access nodes to the SDFG.
    :return: A tuple containing (nested SDFG, nested state, input nodes dict, output nodes dict).
    """
    nsdfg = SDFG(node.label + "_expansion")
    nstate = nsdfg.add_state()

    input_nodes = {}
    output_nodes = {}
    for edge, is_input in node.iter_edges(state, ignore_unknown=True):
        if is_input:
            conn_name = edge.dst_conn
            nsdfg.add_datadesc(conn_name, copy.deepcopy(in_desc_with_name(node, state, sdfg, conn_name)))
            if add_access_nodes:
                input_nodes[conn_name] = nstate.add_read(conn_name)
        else:
            conn_name = edge.src_conn
            nsdfg.add_datadesc(conn_name, copy.deepcopy(out_desc_with_name(node, state, sdfg, conn_name)))
            if add_access_nodes:
                output_nodes[conn_name] = nstate.add_write(conn_name)
        nsdfg.arrays[conn_name].transient = False

    return nsdfg, nstate, input_nodes, output_nodes


@dace.dtypes.paramdec
def python_pure_op_implementation(func, **compute: dict[str, Callable]):
    """A decorator that registers a Python op implementation.

    The name of the function will be the name of the op that is being replaced.

    The compute parameter enables you to compute a variable given the node and
    its inputs/outputs. This variable will be namespaced when parsing the function.

    To use this, the argument names of the functions can be either:

    * ``node``, in which case the argument will be passed the node we are expanding,
    * or, the name of any connector of the node, in which case the argument will be
      the data descriptor for that connector

    For example, the following compute argument instantiation will make
    variables ``axis`` and ``shape`` available when the function is parsed.


    .. highlight:: python
    .. code-block:: python

        compute=dict(
            # Grabs the axis of a node
            axis=lambda node: node.axis
            # Grabs the shape of the connector with name 'data'
            shape=lambda data: data.shape
        )

    :param func: The function to register as an implementation
    :param compute: A dictionary of functions that compute variables.
    """

    @op_implementation(op=func.__name__, name="pure")
    class PureImpl(ONNXForward):
        @staticmethod
        def forward(node: onnx_op.ONNXOp, state: SDFGState, sdfg: SDFG) -> nodes.Node | SDFG:

            def compute_argument_resolver(arg: str):
                if arg == "node":
                    return node
                elif arg in node.in_connectors:
                    return in_desc_with_name(node, state, sdfg, arg)
                elif arg in node.out_connectors:
                    return out_desc_with_name(node, state, sdfg, arg)
                else:
                    raise ValueError(
                        f"Got unknown compute argument {arg}."
                        " Arguments to compute can be either 'node',"
                        " or the name of a connector of the node"
                    )

            extra_vars = {}
            if compute is not None:
                for var_name, function in compute.items():
                    # Get the names of the lambda
                    argument_names = list(inspect.signature(function).parameters)

                    args = map(compute_argument_resolver, argument_names)
                    var_value = function(*args)

                    extra_vars[var_name] = var_value

            return program_for_node(func, sdfg, state, node, extra_vars=extra_vars)

    doc = """
Pure implementation parsed with
:func:`~dace.libraries.onnx.op_implementations.utils.python_pure_op_implementation`.

.. code :: python

"""
    doc += textwrap.indent(inspect.getsource(func), prefix="    ")

    PureImpl.__module__ = func.__module__
    PureImpl.__name__ = func.__name__
    PureImpl.__qualname__ = func.__qualname__
    PureImpl.__doc__ = doc

    return PureImpl
