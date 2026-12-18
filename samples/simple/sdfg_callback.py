# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Apply a scalar callback to an array with a library-node replacement.

The replacement accepts a Python function, lambda, SDFG or SDFGConvertible.
Use a compile-time argument to supply a callback from outside the program.
Inline callbacks can also capture runtime data from the enclosing program.
This sample expects a read-only callback with one scalar input and one scalar
result of the array's dtype. A hand-built SDFG names its output ``__return``.
"""

import numpy as np

import dace
import dace.library
from dace.data import Scalar
from dace.frontend.common import op_repository
from dace.frontend.python.common import DaceSyntaxError
from dace.properties import SDFGReferenceProperty
from dace.sdfg.nodes import LibraryNode
from dace.sdfg.replace import replace_datadesc_names
from dace.transformation.transformation import ExpandTransformation


def apply_callback(callback, array):
    """Apply a unary callback with the same input and output dtype."""
    result = np.empty_like(array)
    for index in np.ndindex(array.shape):
        result[index] = callback(array[index])
    return result


@dace.library.expansion
class ExpandScalarCallback(ExpandTransformation):
    environments = []

    @staticmethod
    def expansion(node, state, sdfg):
        return node.callback


@dace.library.node
class ScalarCallback(LibraryNode):
    implementations = {"SDFG": ExpandScalarCallback}
    default_implementation = "SDFG"

    callback = SDFGReferenceProperty(
        dtype=dace.SDFG, allow_none=True, desc="The typed graph implementing the scalar callback"
    )

    def __init__(self, callback, inputs, output):
        super().__init__("scalar_callback", inputs=dict.fromkeys(inputs), outputs={output: None})
        self.callback = callback


@op_repository.replaces("apply_callback" if __name__ == "__main__" else f"{__name__}.apply_callback")
def _replace_apply_callback(visitor, sdfg, state, callback, array):
    desc = sdfg.arrays[array]
    graph, captures = visitor.parse_sdfg_callback(callback, Scalar(desc.dtype))
    inputs = set(graph.arglist()) - graph.symbols.keys() - {"__return"}
    scalar_args = inputs - captures.keys()
    if len(scalar_args) != 1 or not captures.keys() <= inputs:
        raise DaceSyntaxError(visitor, None, "Expected a unary scalar callback")
    (scalar_arg,) = scalar_args
    result_desc = graph.arrays.get("__return")
    if (
        not isinstance(graph.arrays[scalar_arg], Scalar)
        or graph.arrays[scalar_arg].dtype != desc.dtype
        or result_desc is None
        or tuple(result_desc.shape) != (1,)
        or result_desc.dtype != desc.dtype
        or graph.read_and_write_sets()[1] & inputs
    ):
        raise DaceSyntaxError(visitor, None, "Expected a unary scalar callback with a matching return dtype")
    if any(name not in sdfg.arrays for name in captures.values()):
        raise DaceSyntaxError(visitor, None, "Expected callback captures backed by data containers")

    output = dace.utils.find_new_name("result", graph.arrays)
    replace_datadesc_names(graph, {"__return": output})
    result, _ = visitor.add_temp_transient(desc.shape, desc.dtype, desc.storage)
    ranges = {f"__i{i}": f"0:{size}" for i, size in enumerate(desc.shape)}
    index = ",".join(ranges)
    entry, exit_node = state.add_map("apply_callback", ranges)
    node = ScalarCallback(graph, [scalar_arg, *captures], output)
    state.add_node(node)
    state.add_memlet_path(
        state.add_read(array), entry, node, dst_conn=scalar_arg, memlet=dace.Memlet(f"{array}[{index}]")
    )
    for connector, name in captures.items():
        memlet = dace.Memlet.from_array(name, sdfg.arrays[name])
        state.add_memlet_path(state.add_read(name), entry, node, dst_conn=connector, memlet=memlet)
    state.add_memlet_path(
        node, exit_node, state.add_write(result), src_conn=output, memlet=dace.Memlet(f"{result}[{index}]")
    )
    return result


N = dace.symbol("N")


@dace.program
def square_shifted(array: dace.float64[N], shift: dace.float64):
    def square(x):
        shifted = x + shift
        return shifted * shifted

    return apply_callback(square, array)


if __name__ == "__main__":
    values = np.arange(8, dtype=np.float64)
    shift = 0.5
    result = square_shifted(values, shift)
    np.testing.assert_allclose(result, (values + shift) ** 2)
    print(result)
