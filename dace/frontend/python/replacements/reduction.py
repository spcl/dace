# Copyright 2019-2025 ETH Zurich and the DaCe authors. All rights reserved.
"""
Contains replacements of reduction operations, which cover both NumPy's Mathematical Functions (e.g., ``numpy.sum``)
and Sorting, Searching, and Counting Functions (e.g., ``numpy.argmax``).
"""

import dace  # noqa
from dace.frontend.common import op_repository as oprepo
from dace.frontend.python import astutils, parser
from dace.frontend.python.common import DaceUsageError
from dace.frontend.python.nested_call import NestedCall
from dace.frontend.python.replacements.ufunc import _binary_ufunc_reduction, implement_ufunc_reduce, reduction_type
from dace.frontend.python.replacements.utils import ProgramVisitor, complex_to_scalar, normalize_axes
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
        try:
            function = ast.parse(reducer.strip(), mode="eval").body if isinstance(reducer, str) else reducer
        except SyntaxError:  # Not Python code
            return reducer
        if isinstance(function, ast.Lambda) and len(function.args.posonlyargs) + len(function.args.args) != 2:
            raise DaceUsageError(visitor, None, "A reduction requires two positional parameters")
        return reducer
    if inspect.isbuiltin(reducer) or isinstance(reducer, np.ufunc):
        expression = _binary_ufunc_reduction(reducer)
        if expression is None:
            raise DaceUsageError(
                visitor, None, "The native reduction callable must implement a binary scalar operation"
            )
        return expression

    if not isinstance(reducer, ast.FunctionDef):
        program = parser.DaceProgram._as_callback(reducer)
        if not isinstance(program, parser.DaceProgram):
            raise DaceUsageError(visitor, None, "Expected a binary function as the reduction operator")
        source, closure = program._preprocess({}, set(program.argnames))
        reducer = source.preprocessed_ast.body[0]
        if closure.closure_arrays or closure.callbacks:
            raise DaceUsageError(visitor, reducer, "A reduction expression cannot capture runtime data or call Python")

    params = reducer.args
    args = [a.arg for a in (*params.posonlyargs, *params.args)]
    if len(args) != 2 or params.vararg or params.kwarg or params.kwonlyargs:
        raise DaceUsageError(visitor, reducer, "A reduction requires two positional parameters")
    body = reducer.body[1:] if ast.get_docstring(reducer) is not None else reducer.body
    if not body or not isinstance(body[-1], ast.Return) or body[-1].value is None:
        raise DaceUsageError(visitor, reducer, "A reduction must return a scalar expression")

    # Inline local intermediates in statement order, preserving parentheses and operand order.
    bindings = {}
    for stmt in body[:-1]:
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)):
            raise DaceUsageError(visitor, stmt, "Expected local assignments followed by a return in the reduction")
        bindings[stmt.targets[0].id] = astutils.ASTFindReplace(bindings).visit(astutils.copy_tree(stmt.value))
    expr = astutils.ASTFindReplace(bindings).visit(astutils.copy_tree(body[-1].value))
    if any(isinstance(n, ast.Name) and n.id not in args and n.id in visitor.defined for n in ast.walk(expr)):
        raise DaceUsageError(visitor, reducer, "A reduction expression cannot capture runtime data")
    # GlobalResolver stores the resolved Python object (e.g. a @dace.program) in Constant.value.
    if any(isinstance(n, ast.Constant) and visitor._has_sdfg(n.value) for n in ast.walk(expr)):
        raise DaceUsageError(visitor, reducer, "A reduction expression cannot call a nested SDFG")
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
    result_type: dtypes.typeclass = None,
):
    redfunction = _reduction_expression(pv, redfunction)
    if out_array is None:
        inarr = in_array
        result_type = result_type or sdfg.arrays[inarr].dtype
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
                outarr, result_type, sdfg.arrays[inarr].storage, transient=True, find_new_name=True
            )
        else:
            outarr, arr = pv.add_temp_transient(output_shape, result_type, sdfg.arrays[inarr].storage)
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


def _reduce_with_ufunc(
    pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, ufunc_name: str, a: str, axis: Any, initial: Any = None
) -> str:
    """Reduces an array as ``ufunc.reduce`` does, and keeps the reduced dimensions with size 1."""
    options = dict(axis=axis, keepdims=True)
    if initial is not None:
        options["initial"] = initial
    return implement_ufunc_reduce(pv, None, sdfg, state, ufunc_name, [a], options)[0]


@oprepo.replaces("numpy.sum")
def _sum(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, axis=None, keepdims=False):
    if keepdims:
        return _reduce_with_ufunc(pv, sdfg, state, "add", a, axis)
    result_type = reduction_type("add", sdfg.arrays[a].dtype)
    return reduce(pv, sdfg, state, "lambda x, y: x + y", a, axis=axis, identity=0, result_type=result_type)


@oprepo.replaces("sum")
def _sum_array(pv: "ProgramVisitor", sdfg: SDFG, state: SDFGState, a: str):
    # sum(numpy_array) is equivalent to np.sum(numpy_array, axis=0),
    # but adding Python's 0 only changes the type of boolean values
    dtype = sdfg.arrays[a].dtype
    result_type = reduction_type("add", dtype) if dtype in (dtypes.bool, dtypes.bool_) else dtype
    return reduce(pv, sdfg, state, "lambda x, y: x + y", a, axis=0, identity=0, result_type=result_type)


@oprepo.replaces("numpy.any")
def _any(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, axis=None, keepdims=False):
    if keepdims:
        return _reduce_with_ufunc(pv, sdfg, state, "logical_or", a, axis)
    result_type = reduction_type("logical_or", sdfg.arrays[a].dtype)
    return reduce(pv, sdfg, state, "lambda x, y: x or y", a, axis=axis, identity=0, result_type=result_type)


@oprepo.replaces("numpy.all")
def _all(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, axis=None, keepdims=False):
    if keepdims:
        return _reduce_with_ufunc(pv, sdfg, state, "logical_and", a, axis)
    result_type = reduction_type("logical_and", sdfg.arrays[a].dtype)
    return reduce(pv, sdfg, state, "lambda x, y: x and y", a, axis=axis, identity=1, result_type=result_type)


@oprepo.replaces("numpy.mean")
def mean(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, axis=None, **kwargs):
    from dace.frontend.python.replacements.misc import elementwise  # Avoid import loop

    nest = NestedCall(pv, sdfg, state)

    dtype = sdfg.arrays[a].dtype
    sum = implement_ufunc_reduce(pv, None, sdfg, nest.add_state(), "add", [a], dict(axis=axis, **kwargs))[0]

    if axis is None:
        div_amount = functools.reduce(lambda x, y: x * y, (d for d in sdfg.arrays[a].shape))
    elif isinstance(axis, (tuple, list)):
        axis = normalize_axes(axis, len(sdfg.arrays[a].shape))
        # each entry needs to be divided by the size of the reduction
        div_amount = functools.reduce(lambda x, y: x * y, (d for i, d in enumerate(sdfg.arrays[a].shape) if i in axis))
    else:
        div_amount = sdfg.arrays[a].shape[axis]

    if dtype.is_complex():  # C++ cannot divide complex numbers by integers
        divisor = f"dace.{complex_to_scalar(dtype).to_string()}({div_amount})"
        return nest, nest(elementwise)(f"lambda x: x / {divisor}", sum)
    if np.issubdtype(dtype.type, np.inexact):
        return nest, nest(elementwise)(f"lambda x: x / ({div_amount})", sum)
    result, _ = sdfg.add_temp_transient_like(sdfg.arrays[sum], dtype=dtypes.float64, name=pv.get_target_name())
    return nest, nest(elementwise)(f"lambda x: dace.float64(x) / ({div_amount})", sum, result)


@oprepo.replaces("numpy.var")
@oprepo.replaces_method("Array", "var")
@oprepo.replaces_method("View", "var")
def _var(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, axis=None, ddof=0, keepdims=False):
    """The mean of the squared distances to the mean. With ``ddof``, the sum is divided by ``n - ddof`` instead."""
    from dace.frontend.python.replacements.misc import elementwise  # Avoid import loop

    descriptor = sdfg.arrays[a]
    nest = NestedCall(pv, sdfg, state)
    average = nest(mean)(a, axis=axis, keepdims=True)

    dimensions = len(descriptor.shape)
    axes = (
        range(dimensions) if axis is None else normalize_axes(axis if isinstance(axis, tuple) else (axis,), dimensions)
    )
    result_type = complex_to_scalar(sdfg.arrays[average].dtype)
    squares, _ = pv.add_temp_transient(descriptor.shape, result_type, descriptor.storage)
    indices = [f"__i{i}" for i in range(dimensions)]
    average_indices = ["0" if i in axes else index for i, index in enumerate(indices)]
    if isinstance(sdfg.arrays[average], data.Scalar):
        average_indices = ["0"]
    distance = "abs(__value - __mean)" if descriptor.dtype.is_complex() else "(__value - __mean)"
    nest.add_state("squared_distances").add_mapped_tasklet(
        "squared_distance",
        {index: f"0:{symbolic.symstr(size)}" for index, size in zip(indices, descriptor.shape)},
        {"__value": Memlet(f"{a}[{', '.join(indices)}]"), "__mean": Memlet(f"{average}[{', '.join(average_indices)}]")},
        f"__out = {distance} * {distance}",
        {"__out": Memlet(f"{squares}[{', '.join(indices)}]")},
        external_edges=True,
    )
    total = nest(_sum)(squares, axis=axis, keepdims=keepdims)
    count = data._prod([descriptor.shape[i] for i in axes])
    return nest, nest(elementwise)(f"lambda x: x / ({symbolic.symstr(count)} - {ddof})", total)


@oprepo.replaces("numpy.std")
@oprepo.replaces_method("Array", "std")
@oprepo.replaces_method("View", "std")
def _std(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, axis=None, ddof=0, keepdims=False):
    from dace.frontend.python.replacements.misc import elementwise  # Avoid import loop

    nest = NestedCall(pv, sdfg, state)
    variance = nest(_var)(a, axis=axis, ddof=ddof, keepdims=keepdims)
    return nest, nest(elementwise)("lambda x: sqrt(x)", variance)


@oprepo.replaces("numpy.max")
@oprepo.replaces("numpy.amax")
def _max(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, axis=None, initial=None, keepdims=False):
    if keepdims:
        return _reduce_with_ufunc(pv, sdfg, state, "maximum", a, axis, initial)
    initial = initial if initial is not None else dtypes.min_value(sdfg.arrays[a].dtype)
    return reduce(pv, sdfg, state, "lambda x, y: max(x, y)", a, axis=axis, identity=initial)


@oprepo.replaces("numpy.min")
@oprepo.replaces("numpy.amin")
def _min(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, axis=None, initial=None, keepdims=False):
    if keepdims:
        return _reduce_with_ufunc(pv, sdfg, state, "minimum", a, axis, initial)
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


def _reduce_vector(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, reduction: Callable) -> str:
    """Implements Python's ``min`` and ``max`` of a single argument, which must be a sequence of numbers."""
    if not isinstance(a, str) or a not in sdfg.arrays or len(sdfg.arrays[a].shape) != 1:
        raise TypeError("The minimum or maximum of a single argument is only supported for one-dimensional arrays")
    return reduction(pv, sdfg, state, a)


@oprepo.replaces("max")
def _pymax(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str | Number | symbolic.symbol, *args):
    if not args:
        return _reduce_vector(pv, sdfg, state, a, _max)
    left_arg = a
    current_state = state
    for i, b in enumerate(args):
        if i > 0:
            pv._add_state("__min2_%d" % i)
            pv.last_block.set_default_lineinfo(pv.current_lineinfo)
            current_state = pv.last_block
        left_arg = _minmax2(pv, sdfg, current_state, left_arg, b, ismin=False)
    return left_arg


@oprepo.replaces("min")
def _pymin(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str | Number | symbolic.symbol, *args):
    if not args:
        return _reduce_vector(pv, sdfg, state, a, _min)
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
    pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, axis: int | None = None, result_type=dtypes.int64
):
    return _argminmax(pv, sdfg, state, a, axis, func="max", result_type=result_type)


@oprepo.replaces("numpy.argmin")
def _argmin(
    pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, axis: int | None = None, result_type=dtypes.int64
):
    return _argminmax(pv, sdfg, state, a, axis, func="min", result_type=result_type)


def _argminmax(
    pv: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    a: str,
    axis: int | None,
    func: str,
    result_type: dtypes.typeclass = dtypes.int64,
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

    reduced_expr = ",".join("__i%d" % i for i in range(len(a_arr.shape)) if i != axis)
    reduced_maprange = {"__i%d" % i: f"0:{n}" for i, n in enumerate(a_arr.shape) if i != axis}
    if not reduced_expr:
        reduced_expr = "0"
        reduced_maprange = {"__i0": "0:1"}
    nest.add_state().add_mapped_tasklet(
        name=f"_arg{func}_convert_",
        map_ranges=reduced_maprange,
        inputs={"__in": Memlet.simple(a, ",".join("0" if i == axis else f"__i{i}" for i in range(len(a_arr.shape))))},
        code="__init = _val_and_idx(val=__in, idx=0)",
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
                # The first of several equal values, independently of the order in which a parallel map finds them
                wcr_str=(
                    "lambda x, y: _val_and_idx(val={}(x.val, y.val), idx=(y.idx if x.val {} y.val or "
                    "(x.val == y.val and y.idx < x.idx) else x.idx))"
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
        if len(a_arr.shape) == 1:
            out, _ = sdfg.add_scalar(pv.get_target_name(), result_type, transient=True, find_new_name=True)
        else:
            out, _ = pv.add_temp_transient(reduced_shape, result_type)
        nest(elementwise)("lambda x: x.idx", reduced_structs, out_array=out)
        return nest, out


def _store_result(nest: NestedCall, result: str, out: str) -> str:
    """Copies the result of a function to the array in its ``out`` argument, which can have another type."""
    from dace.frontend.python.replacements.misc import elementwise  # Avoid import loop

    return nest(elementwise)("lambda x: x", result, out_array=out)


@oprepo.replaces_method("Array", "argmax")
@oprepo.replaces_method("Scalar", "argmax")
@oprepo.replaces_method("View", "argmax")
def _ndarray_argmax(
    pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, arr: str, axis: int = None, out: str = None
) -> tuple[NestedCall, str]:
    nest, newarr = _argmax(pv, sdfg, state, arr, axis)
    return nest, newarr if out is None else _store_result(nest, newarr, out)


@oprepo.replaces_method("Array", "argmin")
@oprepo.replaces_method("Scalar", "argmin")
@oprepo.replaces_method("View", "argmin")
def _ndarray_argmin(
    pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, arr: str, axis: int = None, out: str = None
) -> tuple[NestedCall, str]:
    nest, newarr = _argmin(pv, sdfg, state, arr, axis)
    return nest, newarr if out is None else _store_result(nest, newarr, out)
