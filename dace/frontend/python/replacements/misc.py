# Copyright 2019-2025 ETH Zurich and the DaCe authors. All rights reserved.
"""
Contains replacements for miscellaneous functions and convenience utility functions, such as a function that
calls element-wise operations on data containers.
"""

import ast
import functools

from dace.frontend.python.replacements.type_inference import _get_desc
from dace.frontend.python.replacements.utils import ProgramVisitor

from dace import SDFG, Memlet, SDFGState, data, dtypes
from dace.frontend.common import op_repository as oprepo
from dace.frontend.python import astutils
from dace.frontend.python.common import StringLiteral
from dace.frontend.python.replacements.utils import ProgramVisitor
from dace import Memlet, SDFG, SDFGState, dtypes, symbolic
from dace.frontend.python.common import DaceSyntaxError

import ast
import copy
import functools
from collections.abc import Callable
from numbers import Number


@oprepo.replaces("slice")
def _slice(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, *args, **kwargs):
    return (slice(*args, **kwargs),)


@oprepo.infers_descriptor("slice")
def _infer_slice(input_descs, *args, **kwargs):
    return (data.Scalar(dtypes.pyobject(), transient=True),)


@oprepo.replaces_operator("Array", "MatMult", otherclass="StorageType")
def _cast_storage(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, arr: str, stype: dtypes.StorageType) -> str:
    desc = sdfg.arrays[arr]
    desc.storage = stype
    return arr


@oprepo.infers_operator_descriptor("MatMult", "Array", "StorageType")
def _infer_cast_storage(arr_desc, stype: dtypes.StorageType):
    if not isinstance(stype, dtypes.StorageType):
        return None
    result = arr_desc.clone()
    result.storage = stype
    result.transient = True
    return result


@oprepo.replaces("dace.elementwise")
def elementwise(
    pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, func: StringLiteral | str, in_array: str, out_array=None
):
    """
    Apply a lambda function to each element in the input.
    """

    inparr = sdfg.arrays[in_array]
    restype = sdfg.arrays[in_array].dtype

    if out_array is None:
        out_array, outarr = pv.add_temp_transient(inparr.shape, restype, inparr.storage)
    else:
        outarr = sdfg.arrays[out_array]

    func_ast = ast.parse(func.value if isinstance(func, StringLiteral) else func)
    try:
        lambda_ast = func_ast.body[0].value
        if len(lambda_ast.args.args) != 1:
            raise SyntaxError(f"Expected lambda with one arg, but {func} has {len(lambda_ast.args.arrgs)}")
        arg = lambda_ast.args.args[0].arg
        replaced_ast = astutils.ASTFindReplace({arg: "__inp"}).visit(lambda_ast.body)
        body = astutils.unparse(replaced_ast)
    except AttributeError:
        raise SyntaxError(f"Could not parse func {func}")

    code = f"__out = {body}"

    num_elements = functools.reduce(lambda x, y: x * y, inparr.shape)
    if num_elements == 1:
        inp = state.add_read(in_array)
        out = state.add_write(out_array)
        tasklet = state.add_tasklet("_elementwise_", {"__inp"}, {"__out"}, code)
        state.add_edge(inp, None, tasklet, "__inp", Memlet.from_array(in_array, inparr))
        state.add_edge(tasklet, "__out", out, None, Memlet.from_array(out_array, outarr))
    else:
        state.add_mapped_tasklet(
            name="_elementwise_",
            map_ranges={f"__i{dim}": f"0:{N}" for dim, N in enumerate(inparr.shape)},
            inputs={"__inp": Memlet.simple(in_array, ",".join([f"__i{dim}" for dim in range(len(inparr.shape))]))},
            code=code,
            outputs={"__out": Memlet.simple(out_array, ",".join([f"__i{dim}" for dim in range(len(inparr.shape))]))},
            external_edges=True,
        )

    return out_array


@oprepo.infers_descriptor("dace.elementwise")
def _infer_elementwise(input_descs, func: StringLiteral | str, in_array: str, out_array=None, **_kw):
    if out_array is not None:
        # Writing into a caller-provided output: a pure side-effect call with
        # nothing to bind, the same convention ``dace.reduce``'s inference
        # uses for its own ``out_array`` form.
        return ()
    desc = _get_desc(input_descs, in_array)
    if not isinstance(desc, data.Data):
        return None
    result = desc.clone()
    result.transient = True
    return result
