# Copyright 2019-2025 ETH Zurich and the DaCe authors. All rights reserved.
"""
Contains replacements of reduction operations, which cover both NumPy's Mathematical Functions (e.g., ``numpy.sum``)
and Sorting, Searching, and Counting Functions (e.g., ``numpy.argmax``).
"""

import dace  # noqa
from dace.frontend.common import op_repository as oprepo
from dace.frontend.python import astutils, parser
from dace.frontend.python.common import DaceSyntaxError
from dace.frontend.python.nested_call import NestedCall
from dace.frontend.python.replacements.ufunc import _binary_ufunc_reduction, implement_ufunc_reduce
from dace.frontend.python.replacements.utils import ProgramVisitor, normalize_axes
from dace import data, dtypes, nodes, subsets, symbolic, Memlet, SDFG, SDFGState

import ast
import copy
import functools
import inspect
from numbers import Integral, Number
from typing import Any
from collections.abc import Callable

import numpy as np


def _reduction_expression(
    visitor: ProgramVisitor, reducer: str | ast.Lambda | ast.FunctionDef | Callable
) -> str | ast.Lambda:
    """Lower a named binary function to the scalar lambda stored by Reduce.

    For example, the reducer::

        def add_modulo(a, b):
            total = a + b
            return total % 7

    becomes ``lambda a, b: (a + b) % 7``.
    """
    if isinstance(reducer, (str, ast.Lambda)):
        return reducer
    if inspect.isbuiltin(reducer) or isinstance(reducer, np.ufunc):
        expression = _binary_ufunc_reduction(reducer)
        if expression is None:
            raise DaceSyntaxError(
                visitor, None, "The native reduction callable must implement a binary scalar operation"
            )
        return expression

    if not isinstance(reducer, ast.FunctionDef):
        program = parser.DaceProgram._as_callback(reducer)
        if not isinstance(program, parser.DaceProgram):
            raise DaceSyntaxError(visitor, None, "Expected a binary function as the reduction operator")
        source, closure = program._preprocess({}, set(program.argnames))
        reducer = source.preprocessed_ast.body[0]
        if closure.closure_arrays or closure.callbacks:
            raise DaceSyntaxError(visitor, reducer, "A reduction expression cannot capture runtime data or call Python")

    params = reducer.args
    args = [a.arg for a in (*params.posonlyargs, *params.args)]
    if len(args) != 2 or params.vararg or params.kwarg or params.kwonlyargs:
        raise DaceSyntaxError(visitor, reducer, "A reduction requires two positional parameters")
    body = reducer.body[1:] if ast.get_docstring(reducer) is not None else reducer.body
    if not body or not isinstance(body[-1], ast.Return) or body[-1].value is None:
        raise DaceSyntaxError(visitor, reducer, "A reduction must return a scalar expression")

    # Inline local intermediates in statement order, preserving parentheses and operand order.
    bindings = {}
    for stmt in body[:-1]:
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)):
            raise DaceSyntaxError(visitor, stmt, "Expected local assignments followed by a return in the reduction")
        bindings[stmt.targets[0].id] = astutils.ASTFindReplace(bindings).visit(astutils.copy_tree(stmt.value))
    expr = astutils.ASTFindReplace(bindings).visit(astutils.copy_tree(body[-1].value))
    if any(isinstance(n, ast.Name) and n.id not in args and n.id in visitor.defined for n in ast.walk(expr)):
        raise DaceSyntaxError(visitor, reducer, "A reduction expression cannot capture runtime data")
    # GlobalResolver stores the resolved Python object (e.g. a @dace.program) in Constant.value.
    if any(isinstance(n, ast.Constant) and visitor._has_sdfg(n.value) for n in ast.walk(expr)):
        raise DaceSyntaxError(visitor, reducer, "A reduction expression cannot call a nested SDFG")
    return f"lambda {args[0]}, {args[1]}: {astutils.unparse(expr)}"


@oprepo.replaces("dace.reduce")
def reduce(
    pv: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    redfunction: str | ast.Lambda | ast.FunctionDef | Callable[[Any, Any], Any],
    in_array: str,
    out_array=None,
    axis=None,
    identity=None,
):
    redfunction = _reduction_expression(pv, redfunction)
    if out_array is None:
        inarr = in_array
        # Convert axes to tuple
        if axis is not None and not isinstance(axis, (tuple, list)):
            axis = (axis,)
        if axis is not None:
            axis = tuple(symbolic.pystr_to_symbolic(a) for a in axis)
            axis = tuple(normalize_axes(axis, len(sdfg.arrays[inarr].shape)))

        input_subset = subsets.Range.from_array(sdfg.arrays[inarr])
        input_memlet = Memlet.simple(inarr, input_subset)
        output_shape = None

        # check if we are reducing along all axes
        if axis is not None and len(axis) == len(input_subset.size()):
            reduce_all = all(x == y for x, y in zip(axis, range(len(input_subset.size()))))
        else:
            reduce_all = False

        if axis is None or reduce_all:
            output_shape = [1]
        else:
            output_subset = copy.deepcopy(input_subset)
            output_subset.pop(axis)
            output_shape = output_subset.size()
        if len(output_shape) == 1 and output_shape[0] == 1:
            outarr = pv.get_target_name()
            outarr, arr = sdfg.add_scalar(
                outarr, sdfg.arrays[inarr].dtype, sdfg.arrays[inarr].storage, transient=True, find_new_name=True
            )
        else:
            outarr, arr = pv.add_temp_transient(output_shape, sdfg.arrays[inarr].dtype, sdfg.arrays[inarr].storage)
        output_memlet = Memlet.from_array(outarr, arr)
    else:
        inarr = in_array
        outarr = out_array

        # Convert axes to tuple
        if axis is not None and not isinstance(axis, (tuple, list)):
            axis = (axis,)
        if axis is not None:
            axis = tuple(symbolic.pystr_to_symbolic(a) for a in axis)
            axis = tuple(normalize_axes(axis, len(sdfg.arrays[inarr].shape)))

        # Compute memlets
        input_subset = subsets.Range.from_array(sdfg.arrays[inarr])
        input_memlet = Memlet.simple(inarr, input_subset)
        output_subset = subsets.Range.from_array(sdfg.arrays[outarr])
        output_memlet = Memlet.simple(outarr, output_subset)

    # Create reduce subgraph
    inpnode = state.add_read(inarr)
    rednode = state.add_reduce(redfunction, axis, identity)
    outnode = state.add_write(outarr)
    state.add_nedge(inpnode, rednode, input_memlet)
    state.add_nedge(rednode, outnode, output_memlet)

    if out_array is None:
        return outarr
    else:
        return []


@oprepo.infers_descriptor("dace.reduce")
def _infer_reduce(input_descs, redfunction, in_array, out_array=None, axis=None, identity=None, **_kw):
    if out_array is not None:
        return ()
    return _reduction_descriptor(input_descs, in_array, axis)


@oprepo.replaces("numpy.sum")
def _sum(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, axis=None):
    return reduce(pv, sdfg, state, "lambda x, y: x + y", a, axis=axis, identity=0)


@oprepo.replaces("sum")
def _sum_array(pv: "ProgramVisitor", sdfg: SDFG, state: SDFGState, a: str):
    # sum(numpy_array) is equivalent to np.sum(numpy_array, axis=0)
    return reduce(pv, sdfg, state, "lambda x, y: x + y", a, axis=0, identity=0)


@oprepo.replaces("numpy.any")
def _any(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, axis=None):
    return reduce(pv, sdfg, state, "lambda x, y: x or y", a, axis=axis, identity=0)


@oprepo.replaces("numpy.all")
def _all(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, axis=None):
    return reduce(pv, sdfg, state, "lambda x, y: x and y", a, axis=axis, identity=1)


@oprepo.replaces("numpy.mean")
def _mean(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, axis=None):
    from dace.frontend.python.replacements.misc import elementwise  # Avoid import loop

    nest = NestedCall(pv, sdfg, state)

    sum = nest(_sum)(a, axis=axis)

    if axis is None:
        div_amount = functools.reduce(lambda x, y: x * y, (d for d in sdfg.arrays[a].shape))
    elif isinstance(axis, (tuple, list)):
        axis = normalize_axes(axis, len(sdfg.arrays[a].shape))
        # each entry needs to be divided by the size of the reduction
        div_amount = functools.reduce(lambda x, y: x * y, (d for i, d in enumerate(sdfg.arrays[a].shape) if i in axis))
    else:
        div_amount = sdfg.arrays[a].shape[axis]

    return nest, nest(elementwise)(f"lambda x: x / ({div_amount})", sum)


@oprepo.replaces("numpy.max")
@oprepo.replaces("numpy.amax")
def _max(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, axis=None, initial=None):
    initial = initial if initial is not None else dtypes.min_value(sdfg.arrays[a].dtype)
    return reduce(pv, sdfg, state, "lambda x, y: max(x, y)", a, axis=axis, identity=initial)


@oprepo.replaces("numpy.min")
@oprepo.replaces("numpy.amin")
def _min(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, axis=None, initial=None):
    initial = initial if initial is not None else dtypes.max_value(sdfg.arrays[a].dtype)
    return reduce(pv, sdfg, state, "lambda x, y: min(x, y)", a, axis=axis, identity=initial)


@oprepo.replaces_method("Array", "max")
@oprepo.replaces_method("Scalar", "max")
@oprepo.replaces_method("View", "max")
def _ndarray_max(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, arr: str, axis=None, **kwargs) -> str:
    return implement_ufunc_reduce(pv, None, sdfg, state, "maximum", [arr], dict(axis=axis, **kwargs))[0]


@oprepo.replaces_method("Array", "min")
@oprepo.replaces_method("Scalar", "min")
@oprepo.replaces_method("View", "min")
def _ndarray_min(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, arr: str, axis=None, **kwargs) -> str:
    return implement_ufunc_reduce(pv, None, sdfg, state, "minimum", [arr], dict(axis=axis, **kwargs))[0]


def _minmax2(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, b: str, ismin=True):
    """Implements the min or max function with 2 scalar arguments."""
    from dace.frontend.python.replacements.array_creation_dace import _define_local_scalar
    from dace.frontend.python.replacements.operators import result_type

    in_conn = set()
    out_conn = {"__out"}

    if isinstance(a, str) and a in sdfg.arrays.keys():
        desc_a = sdfg.arrays[a]
        read_a = state.add_read(a)
        conn_a = "__in_a"
        in_conn.add(conn_a)
    else:
        desc_a = a
        read_a = None
        conn_a = symbolic.symstr(a)

    if isinstance(b, str) and b in sdfg.arrays.keys():
        desc_b = sdfg.arrays[b]
        read_b = state.add_read(b)
        conn_b = "__in_b"
        in_conn.add(conn_b)
    else:
        desc_b = b
        read_b = None
        conn_b = symbolic.symstr(b)

    dtype_c, [cast_a, cast_b] = result_type([desc_a, desc_b])
    arg_a, arg_b = f"{conn_a}", f"{conn_b}"
    if cast_a:
        arg_a = "{ca}({in1})".format(ca=str(cast_a).replace("::", "."), in1=conn_a)
    if cast_b:
        arg_b = "{cb}({in2})".format(cb=str(cast_b).replace("::", "."), in2=conn_b)

    func = "min" if ismin else "max"
    tasklet = nodes.Tasklet(f"__{func}2", in_conn, out_conn, f"__out = {func}({arg_a}, {arg_b})")

    c = _define_local_scalar(pv, sdfg, state, dtype_c)
    desc_c = sdfg.arrays[c]
    write_c = state.add_write(c)
    if read_a:
        state.add_edge(read_a, None, tasklet, "__in_a", Memlet.from_array(a, desc_a))
    if read_b:
        state.add_edge(read_b, None, tasklet, "__in_b", Memlet.from_array(b, desc_b))
    state.add_edge(tasklet, "__out", write_c, None, Memlet.from_array(c, desc_c))

    return c


# NOTE: We support only the version of Python max that takes scalar arguments.
# For iterable arguments one must use the equivalent NumPy methods.
@oprepo.replaces("max")
def _pymax(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str | Number | symbolic.symbol, *args):
    left_arg = a
    current_state = state
    for i, b in enumerate(args):
        if i > 0:
            pv._add_state("__min2_%d" % i)
            pv.last_block.set_default_lineinfo(pv.current_lineinfo)
            current_state = pv.last_block
        left_arg = _minmax2(pv, sdfg, current_state, left_arg, b, ismin=False)
    return left_arg


# NOTE: We support only the version of Python min that takes scalar arguments.
# For iterable arguments one must use the equivalent NumPy methods.
@oprepo.replaces("min")
def _pymin(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str | Number | symbolic.symbol, *args):
    left_arg = a
    current_state = state
    for i, b in enumerate(args):
        if i > 0:
            pv._add_state("__min2_%d" % i)
            pv.last_block.set_default_lineinfo(pv.current_lineinfo)
            current_state = pv.last_block
        left_arg = _minmax2(pv, sdfg, current_state, left_arg, b)
    return left_arg


@oprepo.replaces("numpy.argmax")
def _argmax(
    pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, axis: int | None = None, result_type=dtypes.int32
):
    return _argminmax(pv, sdfg, state, a, axis, func="max", result_type=result_type)


@oprepo.replaces("numpy.argmin")
def _argmin(
    pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, axis: int | None = None, result_type=dtypes.int32
):
    return _argminmax(pv, sdfg, state, a, axis, func="min", result_type=result_type)


def _argminmax(
    pv: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    a: str,
    axis: int | None,
    func: str,
    result_type: dtypes.typeclass = dtypes.int32,
    return_both: bool = False,
):
    from dace.frontend.python.replacements.array_manipulation import flat  # Avoid import loop
    from dace.frontend.python.replacements.misc import elementwise  # Avoid import loop

    nest = NestedCall(pv, sdfg, state)

    assert func in ["min", "max"]

    # Flatten the array if axis is not given
    if axis is None:
        axis = 0
        a = flat(pv, sdfg, state, a)

    if not isinstance(axis, Integral):
        raise SyntaxError("Axis must be an int")

    a_arr = sdfg.arrays[a]

    if not 0 <= axis < len(a_arr.shape):
        raise SyntaxError(f"Expected 0 <= axis < len({a}.shape), got {axis}")

    reduced_shape = list(copy.deepcopy(a_arr.shape))
    reduced_shape.pop(axis)
    if not reduced_shape:
        reduced_shape = [1]

    val_and_idx = dtypes.struct("_val_and_idx", idx=result_type, val=a_arr.dtype)

    # HACK: since identity cannot be specified for structs, we have to init the output array
    reduced_structs, reduced_struct_arr = pv.add_temp_transient(reduced_shape, val_and_idx)

    code = "__init = _val_and_idx(val={}, idx=-1)".format(
        dtypes.min_value(a_arr.dtype) if func == "max" else dtypes.max_value(a_arr.dtype)
    )

    reduced_expr = ",".join("__i%d" % i for i in range(len(a_arr.shape)) if i != axis)
    reduced_maprange = {"__i%d" % i: f"0:{n}" for i, n in enumerate(a_arr.shape) if i != axis}
    if not reduced_expr:
        reduced_expr = "0"
        reduced_maprange = {"__i0": "0:1"}
    nest.add_state().add_mapped_tasklet(
        name=f"_arg{func}_convert_",
        map_ranges=reduced_maprange,
        inputs={},
        code=code,
        outputs={"__init": Memlet.simple(reduced_structs, reduced_expr)},
        external_edges=True,
    )

    nest.add_state().add_mapped_tasklet(
        name=f"_arg{func}_reduce_",
        map_ranges={"__i%d" % i: f"0:{n}" for i, n in enumerate(a_arr.shape)},
        inputs={"__in": Memlet.simple(a, ",".join("__i%d" % i for i in range(len(a_arr.shape))))},
        code="__out = _val_and_idx(idx={}, val=__in)".format("__i%d" % axis),
        outputs={
            "__out": Memlet.simple(
                reduced_structs,
                reduced_expr,
                wcr_str=(
                    "lambda x, y:_val_and_idx(val={}(x.val, y.val), idx=(y.idx if x.val {} y.val else x.idx))"
                ).format(func, "<" if func == "max" else ">"),
            )
        },
        external_edges=True,
    )

    if return_both:
        outidx, outidxarr = pv.add_temp_transient(sdfg.arrays[reduced_structs].shape, result_type, output_index=0)
        outval, outvalarr = pv.add_temp_transient(sdfg.arrays[reduced_structs].shape, a_arr.dtype, output_index=1)

        nest.add_state().add_mapped_tasklet(
            name=f"_arg{func}_extract_",
            map_ranges=reduced_maprange,
            inputs={"__in": Memlet.simple(reduced_structs, reduced_expr)},
            code="__out_val = __in.val\n__out_idx = __in.idx",
            outputs={
                "__out_val": Memlet.simple(outval, reduced_expr),
                "__out_idx": Memlet.simple(outidx, reduced_expr),
            },
            external_edges=True,
        )

        return nest, (outval, outidx)

    else:
        # map to result_type
        out, outarr = pv.add_temp_transient(sdfg.arrays[reduced_structs].shape, result_type)
        nest(elementwise)("lambda x: x.idx", reduced_structs, out_array=out)
        return nest, out


@oprepo.replaces_method("Array", "argmax")
@oprepo.replaces_method("Scalar", "argmax")
@oprepo.replaces_method("View", "argmax")
def _ndarray_argmax(
    pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, arr: str, axis: int = None, out: str = None
) -> str:
    nest, newarr = _argmax(pv, sdfg, state, arr, axis)
    if out:
        r = state.add_read(newarr)
        w = state.add_write(out)
        state.add_nedge(r, w, Memlet.from_array(newarr, sdfg.arrays[newarr]))
        newarr = out
    return newarr


@oprepo.replaces_method("Array", "argmin")
@oprepo.replaces_method("Scalar", "argmin")
@oprepo.replaces_method("View", "argmin")
def _ndarray_argmin(
    pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, arr: str, axis: int = None, out: str = None
) -> str:
    nest, newarr = _argmin(pv, sdfg, state, arr, axis)
    if out:
        r = state.add_read(newarr)
        w = state.add_write(out)
        state.add_nedge(r, w, Memlet.from_array(newarr, sdfg.arrays[newarr]))
        newarr = out
    return newarr


# -------------------------------------------------------------------- #
#  Descriptor inference for reductions (schedule-tree frontend)          #
# -------------------------------------------------------------------- #

from dace.frontend.common.op_repository import infers_descriptor, infers_method_descriptor
from dace.frontend.python.replacements.type_inference import (
    _get_desc,
    _method_reduction_descriptor,
    _reduction_descriptor,
)


def _infer_basic_reduction(input_descs, arr, axis=None, **_kw):
    return _reduction_descriptor(input_descs, arr, axis)


for _name in (
    "numpy.sum",
    "numpy.prod",
    "numpy.max",
    "numpy.amax",
    "numpy.min",
    "numpy.amin",
    "numpy.any",
    "numpy.all",
):
    infers_descriptor(_name)(_infer_basic_reduction)


@infers_descriptor("sum")
def _infer_builtin_sum(input_descs, arr, **_kw):
    return _reduction_descriptor(input_descs, arr, axis=0)


def _holds_single_element(desc: data.Data) -> bool:
    """Whether a descriptor holds exactly one element: a Scalar, or a
    degenerate array such as the shape-``(1,)`` container a returning callee's
    result materializes into."""
    if isinstance(desc, data.Scalar):
        return True
    shape = getattr(desc, "shape", None)
    return bool(shape) and all(str(dimension) == "1" for dimension in shape)


def _infer_builtin_minmax(input_descs, first_arg, *args, **_kw):
    from dace.frontend.python.replacements.operators import result_type

    operands = []
    for arg in (first_arg,) + args:
        desc = _get_desc(input_descs, arg)
        if isinstance(desc, data.Data) and not _holds_single_element(desc):
            # Python's builtin min/max take scalar arguments only (an iterable
            # argument is NumPy's job); the implementation is a chain of
            # two-scalar comparisons.
            return None
        if desc is not None:
            operands.append(desc)
            continue
        if isinstance(arg, Number) or symbolic.issymbolic(arg):
            # Any symbolic EXPRESSION, not just a bare symbol: ``min(x, bins - 1)``
            # is as compile-time-typed as ``min(x, bins)``.
            operands.append(arg)
            continue
        return None

    try:
        out_dtype, _casts = result_type(operands)
    except Exception:
        return None

    if not isinstance(out_dtype, dtypes.typeclass):
        return None
    return data.Scalar(out_dtype, transient=True)


for _name in ("max", "min"):
    infers_descriptor(_name)(_infer_builtin_minmax)


@infers_descriptor("numpy.mean")
def _infer_mean(input_descs, arr, axis=None, **_kw):
    desc = _get_desc(input_descs, arr)
    if desc is None:
        return None
    out_dtype = desc.dtype
    if out_dtype.type in (
        int,
        np.int32,
        np.int64,
        np.int16,
        np.int8,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        bool,
        np.bool_,
    ):
        out_dtype = dtypes.float64
    return _reduction_descriptor(input_descs, arr, axis, dtype_override=out_dtype)


#: Index dtype the arg-reduction IMPLEMENTATIONS produce (``_argmax``/
#: ``_argmin``'s ``result_type`` default). NumPy returns ``intp`` (int64)
#: instead, but inference must describe what the implementation actually
#: allocates: a frontend that sizes the result from inference and then copies
#: the implementation's output into it (the nextgen frontend's deferred
#: replacement expansion) emits a mismatched copy otherwise.
_ARG_REDUCTION_INDEX_DTYPE = dtypes.int32


@infers_descriptor("numpy.argmax")
@infers_descriptor("numpy.argmin")
def _infer_argminmax(input_descs, arr, axis=None, result_type=_ARG_REDUCTION_INDEX_DTYPE, **_kw):
    return _reduction_descriptor(input_descs, arr, axis, dtype_override=result_type)


# Method inference for .max(), .min(), .argmax(), .argmin()
def _infer_method_basic_reduction(self_desc, axis=None, **_kw):
    return _method_reduction_descriptor(self_desc, axis)


for _cls in ("Array", "View", "Scalar"):
    for _method in ("max", "min"):
        infers_method_descriptor(_cls, _method)(_infer_method_basic_reduction)


def _infer_method_argminmax(self_desc, axis=None, result_type=_ARG_REDUCTION_INDEX_DTYPE, **_kw):
    return _method_reduction_descriptor(self_desc, axis, dtype_override=result_type)


for _cls in ("Array", "View", "Scalar"):
    for _method in ("argmax", "argmin"):
        infers_method_descriptor(_cls, _method)(_infer_method_argminmax)
