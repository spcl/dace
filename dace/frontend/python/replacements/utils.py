# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Contains utility functions and types for replacements in the DaCe Python frontend.
"""

import copy
import itertools
import math
from collections.abc import Mapping, Sequence
from numbers import Integral, Number
from types import MappingProxyType
from typing import TYPE_CHECKING

import ml_dtypes
import numpy as np
import sympy as sp

from dace import SDFG, Memlet, SDFGState, data, dtypes, symbolic
from dace.frontend.python import astutils
from dace.sdfg import nodes

########################################################################
# Type hint definitions
########################################################################

if TYPE_CHECKING:
    from dace.frontend.python.newast import ProgramVisitor
else:
    ProgramVisitor = "dace.frontend.python.newast.ProgramVisitor"

Size = int | symbolic.symbol
Shape = Sequence[Size]
UfuncInput = str | Number | sp.Basic
UfuncOutput = str | None

########################################################################
# Helper functions
########################################################################


def simple_call(
    pv: "ProgramVisitor",
    sdfg: SDFG,
    state: SDFGState,
    inpname: str,
    func: str,
    restype: dtypes.typeclass = None,
    expr: str | None = None,
):
    """
    Implements a simple call of the form `out = func(inp)`.

    :param pv: The Python frontend program visitor.
    :param sdfg: The SDFG to add the call to.
    :param state: The SDFG state to add the call to.
    :param inpname: Input data name, symbolic expression, or constant value.
    :param func: Name of the function (used for the tasklet/map label and default expression).
    :param restype: Output element type, defaulting to the input's dtype.
    :param expr: Python expression template for the result with ``{}`` for the input, if not ``func({})``.
    :return: Name of the output transient container.
    """
    if expr is None:
        expr = func + "({})"
    create_input = True
    if isinstance(inpname, (list, tuple)):  # TODO investigate this
        inpname = inpname[0]
    if not isinstance(inpname, str) and not symbolic.issymbolic(inpname):
        # Constant parameter
        cst = inpname
        inparr = data.create_datadescriptor(cst)
        inpname = sdfg._find_new_name("constant")
        inparr.transient = True
        sdfg.add_constant(inpname, cst, inparr)
        sdfg.add_datadesc(inpname, inparr)
    elif symbolic.issymbolic(inpname):
        dtype = symbolic.symtype(inpname, pv.symbol_types())
        inparr = data.Scalar(dtype)
        create_input = False
    else:
        inparr = sdfg.arrays[inpname]

    if restype is None:
        restype = inparr.dtype
    # A floating-point result of an integer or boolean computes in floating point (``sqrt(N)``); in C++ the
    # integer argument would pick dace::math's integer overload and truncate.
    cast = restype in dtypes.FLOAT_TYPES and (inparr.dtype == dtypes.bool_ or inparr.dtype in dtypes.INTEGER_TYPES)
    convert = f"dace.{restype.to_string()}" if cast else ""
    outname, outarr = sdfg.add_temp_transient_like(inparr, name=pv.get_target_name())
    outarr.dtype = restype
    num_elements = data._prod(inparr.shape)
    if num_elements == 1:
        if create_input:
            inp = state.add_read(inpname)
            inconn_name = "__inp"
        else:
            inconn_name = symbolic.symstr(inpname)

        out = state.add_write(outname)
        tasklet = state.add_tasklet(
            func, {"__inp"} if create_input else {}, {"__out"}, "__out = " + expr.format(f"{convert}({inconn_name})")
        )
        if create_input:
            state.add_edge(inp, None, tasklet, "__inp", Memlet.from_array(inpname, inparr))
        state.add_edge(tasklet, "__out", out, None, Memlet.from_array(outname, outarr))
    else:
        state.add_mapped_tasklet(
            name=func,
            map_ranges={"__i%d" % i: f"0:{n}" for i, n in enumerate(inparr.shape)},
            inputs={"__inp": Memlet.simple(inpname, ",".join(["__i%d" % i for i in range(len(inparr.shape))]))},
            code="__out = " + expr.format(f"{convert}(__inp)"),
            outputs={"__out": Memlet.simple(outname, ",".join(["__i%d" % i for i in range(len(inparr.shape))]))},
            external_edges=True,
        )

    return outname


def step_state(pv: "ProgramVisitor", state: SDFGState) -> SDFGState:
    """The state that the next step of a lowering built from several maps has to be emitted into.

    Two maps dropped into one state carry no ordering between them, so a step reading what the
    previous step wrote gets a second, unconnected access node for that transient. Nothing then
    stops map fusion from joining the two maps and leaving the read pointed at a transient the
    fused map has not written yet. A state boundary is the dependency; simplification fuses the
    states back together once it has linked the access nodes.
    """
    if pv is None:
        return state
    return pv._add_state(f"{state.label}_step")


def operand_read(
    pv: "ProgramVisitor", sdfg: SDFG, state: SDFGState, name: str, node: nodes.LibraryNode, connector: str
) -> tuple[nodes.AccessNode, Memlet]:
    """A read of all of ``name`` for ``connector`` of ``node``. A View of a slice is read as that slice of the array
    it views: the node finds the leading dimension, offset and step in the memlet, and a View left in front of it
    blocks fusion and widens the memlets around it to the whole array.

    A View is kept where ``node.operand_dims`` refuses the slice: a reshape, or a unit dimension the node would not
    squeeze away. A name bound to a container (``b = a[i]``) is a View of all of it, read as that container.
    """
    views = pv.views if pv is not None else {}
    source = name
    while source in views and views[source][0] in sdfg.arrays:
        viewed, memlet = views[source]
        if memlet != Memlet.from_array(viewed, sdfg.arrays[viewed]):
            break
        source = viewed
    desc = sdfg.arrays[source]
    array, memlet = views.get(source, (None, None))
    parent = sdfg.arrays.get(array)
    if isinstance(parent, data.Array) and not isinstance(parent, data.View) and memlet.wcr is None:
        dims = node.operand_dims(connector, memlet.subset, parent, desc, state=state)
        if dims is not None:
            node.rebind_operand(connector, dims)
            return state.add_read(array), Memlet(data=array, subset=copy.deepcopy(memlet.subset))
    return state.add_read(source), Memlet.from_array(source, desc)


########################################################################
# Shape utilities
########################################################################


def normalize_axes(axes: tuple[int], max_dim: int) -> list[int]:
    """Normalize a list of axes by converting negative dimensions to positive.

    :param dims: the list of dimensions, possibly containing negative ints.
    :param max_dim: the total amount of dimensions.
    :return: a list of dimensions containing only positive ints.
    """

    return [ax if ax >= 0 else max_dim + ax for ax in axes]


def broadcast_to(target_shape, operand_shape, facts: symbolic.Facts | None = None):
    # the difference to normal broadcasting is that the broadcasted shape is the same as the target
    # I was unable to find documentation for this in numpy, so we follow the description from ONNX
    results = broadcast_together(target_shape, operand_shape, unidirectional=True, facts=facts)

    # the output_shape should be equal to the target_shape
    assert all(i == o for i, o in zip(target_shape, results[0]))

    return results


def extents_need_facts(shape1, shape2, sdfg: SDFG, equal_under: Mapping = MappingProxyType({})) -> bool:
    """Whether comparing two shapes of ``sdfg`` extent by extent, from the last, may depend on facts: an extent names a
    symbol and is not the very one it is compared with. ``equal_under`` is that of :func:`broadcast_together`."""

    def is_no_one(dim) -> bool:
        """Whether nothing can prove ``dim`` to be 1: a symbol of which at most a sign is known."""
        return (
            isinstance(dim, symbolic.symbol)
            and dim not in equal_under
            and not any(dim.name in symbolic.relation_names(rel) for rel in sdfg.symbol_repo.params.relations)
        )

    return any(
        dim1 != dim2
        and (symbolic.issymbolic(dim1) or symbolic.issymbolic(dim2))
        and not (dim1 == 1 and is_no_one(dim2))
        and not (dim2 == 1 and is_no_one(dim1))
        for dim1, dim2 in itertools.zip_longest(reversed(shape1), reversed(shape2))
    )


def broadcast_together(
    arr1_shape,
    arr2_shape,
    unidirectional=False,
    facts: symbolic.Facts | None = None,
    equal_under: dict | None = None,
):
    """numpy broadcasting of two shapes. ``facts`` are those of the SDFG the shapes belong to: two extents are the
    same dimension when they are equal under them (:func:`~dace.symbolic.inequal_extents`). ``equal_under`` maps
    symbols to values they provably hold (the frontend's proven promotions); extents are compared through them and
    kept as written."""

    def proven(dim):
        return dim.subs(equal_under) if equal_under and isinstance(dim, sp.Basic) else dim

    all_idx_dict, all_idx, a1_idx, a2_idx = {}, [], [], []

    max_i = max(len(arr1_shape), len(arr2_shape))

    def get_idx(i):
        return "__i" + str(max_i - i - 1)

    for i, (dim1, dim2) in enumerate(itertools.zip_longest(reversed(arr1_shape), reversed(arr2_shape))):
        all_idx.append(get_idx(i))

        if not symbolic.inequal_extents(proven(dim1), proven(dim2), facts):
            a1_idx.append(get_idx(i))
            a2_idx.append(get_idx(i))

            all_idx_dict[get_idx(i)] = dim1

        # if unidirectional, dim2 must also be 1
        elif dim1 == 1 and dim2 is not None and not unidirectional:
            a1_idx.append("0")
            # dim2 != 1 must hold here
            a2_idx.append(get_idx(i))

            all_idx_dict[get_idx(i)] = dim2

        elif dim2 == 1 and dim1 is not None:
            # dim1 != 1 must hold here
            a1_idx.append(get_idx(i))
            a2_idx.append("0")

            all_idx_dict[get_idx(i)] = dim1

        # if unidirectional, this is not allowed
        elif dim1 is None and not unidirectional:
            # dim2 != None must hold here
            a2_idx.append(get_idx(i))

            all_idx_dict[get_idx(i)] = dim2

        elif dim2 is None:
            # dim1 != None must hold here
            a1_idx.append(get_idx(i))

            all_idx_dict[get_idx(i)] = dim1
        elif unidirectional:
            raise IndexError(f"could not broadcast input array from shape {arr2_shape} into shape {arr1_shape}")
        else:
            raise IndexError(f"operands could not be broadcast together with shapes {arr1_shape}, {arr2_shape}")

    def to_string(idx):
        return ", ".join(reversed(idx))

    out_shape = tuple(reversed([all_idx_dict[idx] for idx in all_idx]))

    all_idx_tup = [(k, "0:" + str(all_idx_dict[k])) for k in reversed(all_idx)]

    return out_shape, all_idx_tup, to_string(all_idx), to_string(a1_idx), to_string(a2_idx)


########################################################################
# Type utilities
########################################################################


def complex_to_scalar(complex_type: dtypes.typeclass):
    if complex_type == dtypes.complex64:
        return dtypes.float32
    elif complex_type == dtypes.complex128:
        return dtypes.float64
    else:
        return complex_type


def representative_num(dtype: dtypes.typeclass | Number) -> Number:
    if isinstance(dtype, dtypes.typeclass):
        nptype = dtype.type
    else:
        nptype = dtype
    if isinstance(nptype, type):
        nptype_class = nptype
    else:
        nptype_class = type(nptype)
    if issubclass(nptype_class, bool):
        return True
    elif issubclass(nptype_class, np.bool_):
        return np.bool_(True)
    elif issubclass(nptype_class, Integral):
        # NOTE: Returning the max representable integer seems a better choice
        # than 1, however it was causing issues with some programs. This should
        # be revisited in the future.
        # return nptype(np.iinfo(nptype).max)
        return nptype(1)
    else:
        # ml_dtypes' finfo, not numpy's: bfloat16 and the two fp8 types are registered
        # outside numpy's float hierarchy, so np.finfo raises "not inexact" on them. It
        # answers for every numpy float and complex type identically.
        return nptype(ml_dtypes.finfo(nptype_class).resolution)


def operand_dtype(operand) -> np.dtype | None:
    """The numpy dtype of a :func:`np_result_type` operand, or ``None`` for a weak Python scalar."""
    if isinstance(operand, (type, np.dtype)):
        return np.dtype(operand)
    if isinstance(operand, np.generic):
        return operand.dtype
    return None


def np_result_type(nptypes):
    # ml_dtypes' bfloat16 is numpy kind ``V``, so numpy promotes it with no integer (``bfloat16 * int64`` raises) and
    # widens it against a weak Python float (``1.0 + bfloat16`` is float64). It promotes as float16, the other
    # 16-bit float, does (NEP 50 keeps ``float16 + 1.0`` float16), and stays bfloat16 where float16 would stay
    # float16. Next to a real float16 the substitute would hide a promotion, so it is not made there.
    bf16 = np.dtype(ml_dtypes.bfloat16)
    kinds = [operand_dtype(t) for t in nptypes]
    if bf16 in kinds and np.dtype(np.float16) not in kinds:
        restype = np.result_type(*(np.float16 if kind == bf16 else t for t, kind in zip(nptypes, kinds)))
        if restype == np.float16:
            restype = bf16
    else:
        # Fix for np.result_type returning platform-dependent types,
        # e.g. np.longlong
        restype = np.result_type(*nptypes)
    if restype.type not in dtypes.dtype_to_typeclass().keys():
        for k in dtypes.dtype_to_typeclass().keys():
            if k == restype.type:
                return dtypes.dtype_to_typeclass(k)
    return dtypes.dtype_to_typeclass(restype.type)


#: The namespace :func:`sym_type` evaluates a representative value in. ``astutils.unparse`` renders
#: sympy's infinities as ``inf``/``nan``; the eval below used to be given no globals at all, so names from
#: sympy's own Python printer (``zoo`` came out as ``math.nan``) resolved against whatever this module
#: happened to import. ``h = 1.0 / (N - 1)`` refused with "name 'math' is not defined" for exactly
#: that reason, in a frontend that has no business needing the caller to import math.
def c_division(numerator: int, denominator: int) -> int:
    """C's ``/`` on integers (``int_floor``): truncation toward zero. A zero divisor raises ``ZeroDivisionError``."""
    quotient = abs(numerator) // abs(denominator)
    return quotient if (numerator < 0) == (denominator < 0) else -quotient


#: ``py_floor`` and ``int_floor`` stay unevaluated over a zero divisor, where Python's ``//`` raises.
SYM_TYPE_NAMESPACE = {
    "math": math,
    "np": np,
    "numpy": np,
    "nan": math.nan,
    "inf": math.inf,
    "py_floor": lambda numerator, denominator: numerator // denominator,
    "int_floor": c_division,
}


def representative_value(expr: sp.Basic, symbols: Mapping[str, dtypes.typeclass]):
    """``expr`` evaluated at one representative point, for the sole purpose of reading its TYPE.

    TWO points are tried, because the first is degenerate for an ordinary expression: the integer
    representative is 1, so every ``N - 1`` denominator is zero and sympy folds the whole expression
    to ``zoo``. A grid spacing ``1.0 / (N - 1)`` is not an error, and the type it infers should come
    from the arithmetic rather than from a division by zero, so the second point moves the integers
    off 1. The first point is kept where it evaluates, since it is the one the rest of the frontend
    has always agreed with. The degeneracy shows up two ways and both are handled: a float division
    folds to ``zoo``, while an integer one (``N // (N - 1)``) raises out of sympy's substitution
    before there is any value to inspect.
    """
    points = (0, 1)
    for offset in points:
        substitutions = [(s, representative_num(symbols[s.name]) + offset) for s in expr.free_symbols]
        try:
            # A zero denominator folds the point to ``zoo``, which no Python scope defines: treat it as the
            # NaN the point evaluates to, so a non-finite value moves on to the next point as before.
            substituted = expr.subs(substitutions).xreplace({sp.zoo: sp.nan})
            value = eval(astutils.unparse(substituted), dict(SYM_TYPE_NAMESPACE))
        except ZeroDivisionError:
            if offset != points[-1]:
                continue
            # Every point divides by zero (``N // 4 // (N // 4 // G)`` is ``x // 0`` while ``N < 4 * G``). Integer
            # symbols and integer literals make an integer at any point that evaluates, so that is the type.
            if all(isinstance(representative_num(symbols[s.name]), Integral) for s in expr.free_symbols) and all(
                number.is_integer for number in expr.atoms(sp.Number)
            ):
                return 0
            raise
        if not isinstance(value, float) or math.isfinite(value):
            return value
    return value


def sym_type(expr: symbolic.symbol | sp.Basic, symbols: Mapping[str, dtypes.typeclass]) -> dtypes.typeclass:
    """The type of a symbolic expression whose symbols have the types ``symbols`` gives by name.

    :raise KeyError: If ``symbols`` does not type a symbol of the expression.
    """
    if isinstance(expr, symbolic.symbol):
        return symbols[expr.name]
    pyval = representative_value(expr, symbols)
    # Overflow check
    if isinstance(pyval, int) and (pyval > np.iinfo(np.int64).max or pyval < np.iinfo(np.int64).min):
        nptype = np.int64
    else:
        nptype = np.result_type(pyval)
    return np_result_type([nptype])


def cast_str(dtype: dtypes.typeclass) -> str:
    return dtypes.TYPECLASS_TO_STRING[dtype].replace("::", ".")
