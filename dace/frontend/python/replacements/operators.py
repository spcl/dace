# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Contains operator replacements (e.g., NumPy Mathematical Functions) for supported objects.
"""

import warnings
from collections.abc import Callable, Mapping, Sequence
from numbers import Number
from typing import Any

import numpy as np
import sympy as sp

import dace  # noqa: F401 (used during evaluation of data types, e.g. casting in replaced op)
from dace import SDFG, Memlet, SDFGState, data, dtypes, subsets, symbolic
from dace.frontend.common import op_repository as oprepo
from dace.frontend.python import astutils
from dace.frontend.python.common import StringLiteral
from dace.frontend.python.replacements.utils import (
    ProgramVisitor,
    broadcast_together,
    cast_str,
    extents_need_facts,
    np_result_type,
    representative_num,
    sym_type,
)

numpy_version = np.lib.NumpyVersion(np.__version__)

# Modulo and floor-division functions a program calls like builtins (semantics in ``symbolic.MODULO_FUNCTIONS``)
MODULO_CALLS = ("PyMod", "PyFloor", "FtnMod", "FtnModulo")


def python_number_like(dtype: dtypes.typeclass) -> bool | int | float | complex:
    """A Python number of ``dtype``'s kind, which ``result_type`` weighs as a weak operand (NEP 50)."""
    if dtype == dtypes.bool_:
        return True
    if dtype in dtypes.INTEGER_TYPES:
        return 1
    if dtype in (dtypes.complex64, dtypes.complex128):
        return 1j
    return 1.0


def typing_operand(visitor: ProgramVisitor, sdfg: SDFG, operand: Any) -> Any:
    """What ``result_type`` weighs for one operand: a scalar holding a Python value
    (:meth:`~dace.frontend.python.newast.ProgramVisitor.holds_python_value`) as a Python number of its kind, any
    other container as its descriptor, a constant or a symbol as itself."""
    if not (isinstance(operand, str) and operand in sdfg.arrays):
        return operand
    if visitor.holds_python_value(operand):
        return python_number_like(sdfg.arrays[operand].dtype)
    return sdfg.arrays[operand]


def typing_operands(visitor: ProgramVisitor, sdfg: SDFG, operands: Sequence[Any]) -> list[Any]:
    """:func:`typing_operand` of each operand; when every operand is a Python value, each is a Python number of its
    kind, symbols included, so the result is Python's (``idx % stride`` is ``int64``, not the loop symbol's dtype)."""
    if not all(visitor.holds_python_value(operand) for operand in operands):
        return [typing_operand(visitor, sdfg, operand) for operand in operands]
    symbols = visitor.symbol_types()
    numbers = []
    for operand in operands:
        if isinstance(operand, str) and operand in sdfg.arrays:
            numbers.append(python_number_like(sdfg.arrays[operand].dtype))
        elif symbolic.issymbolic(operand):
            numbers.append(python_number_like(sym_type(operand, symbols)))
        else:
            numbers.append(operand)
    return numbers


def mark_python_value(visitor: ProgramVisitor, result: str, *operands: Any) -> str:
    """Records ``result`` as holding a Python value when every operand does: arithmetic over Python values is one."""
    if all(visitor.holds_python_value(operand) for operand in operands):
        visitor.weak_scalars.add(result)
    return result


def _unop(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, opcode: str, opname: str):
    """Implements a general element-wise array unary operator."""
    arr1 = sdfg.arrays[op1]

    restype, cast = result_type([arr1], opname, symbols=pv.symbol_types())
    tasklet_code = f"__out = {opcode} __in1"
    if cast:
        tasklet_code = tasklet_code.replace("__in1", f"{cast}(__in1)")

    # NOTE: This is a fix for np.bool_, which is a true boolean.
    # In this case, the invert operator must become a not operator.
    if opcode == "~" and arr1.dtype == dtypes.bool_:
        opcode = "not"

    name, _ = pv.add_temp_transient(arr1.shape, restype, arr1.storage)
    state.add_mapped_tasklet(
        f"_{opname}_",
        {"__i%d" % i: f"0:{s}" for i, s in enumerate(arr1.shape)},
        {"__in1": Memlet.simple(op1, ",".join(["__i%d" % i for i in range(len(arr1.shape))]))},
        f"__out = {opcode} __in1",
        {"__out": Memlet.simple(name, ",".join(["__i%d" % i for i in range(len(arr1.shape))]))},
        external_edges=True,
    )
    return name


# Defined as a function in order to include the op and the opcode in the closure
def _makeunop(op, opcode):

    @oprepo.replaces_operator("Array", op)
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2=None):
        return _unop(visitor, sdfg, state, op1, opcode, op)

    @oprepo.replaces_operator("View", op)
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2=None):
        return _unop(visitor, sdfg, state, op1, opcode, op)

    @oprepo.replaces_operator("Scalar", op)
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2=None):
        scalar1 = sdfg.arrays[op1]
        restype, _ = result_type(typing_operands(visitor, sdfg, [op1]), op, symbols=visitor.symbol_types())
        if visitor.holds_python_value(op1):
            restype = scalar1.dtype
        op2 = visitor.get_target_name()
        op2, scalar2 = sdfg.add_scalar(op2, restype, transient=True, find_new_name=True)
        tasklet = state.add_tasklet(f"_{op}_", {"__in"}, {"__out"}, f"__out = {opcode} __in")
        node1 = state.add_read(op1)
        node2 = state.add_write(op2)
        state.add_edge(node1, None, tasklet, "__in", Memlet.from_array(op1, scalar1))
        state.add_edge(tasklet, "__out", node2, None, Memlet.from_array(op2, scalar2))
        return mark_python_value(visitor, op2, op1)

    @oprepo.replaces_operator("NumConstant", op)
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: Number, op2=None):
        expr = f"{opcode}(op1)"
        vars = {"op1": op1}
        return eval(expr, vars)

    @oprepo.replaces_operator("BoolConstant", op)
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: Number, op2=None):
        expr = f"{opcode}(op1)"
        vars = {"op1": op1}
        return eval(expr, vars)

    @oprepo.replaces_operator("symbol", op)
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: symbolic.symbol, op2=None):
        # ``~`` must fold here: sympy's ``Symbol`` derives from ``Boolean``, so the ``eval('~(op1)')``
        # fallback below silently returns the LOGICAL ``Not(N)`` instead of a bitwise complement.
        folded = fold_symbolic_operator(op, (op1,))
        if folded is not None:
            return folded
        if opcode in _pyop2symtype.keys():
            try:
                return _pyop2symtype[opcode](op1)
            except TypeError:
                pass
        expr = f"{opcode}(op1)"
        vars = {"op1": op1}
        return eval(expr, vars)


def _is_op_arithmetic(op: str):
    if op in {"Add", "Sub", "Mult", "Div", "FloorDiv", "Pow", "Mod", "FloatPow", "Heaviside", "Arctan2", "Hypot"}:
        return True
    if op in MODULO_CALLS:
        return True
    return False


def _is_op_bitwise(op: str):
    if op in {"LShift", "RShift", "BitOr", "BitXor", "BitAnd", "Invert"}:
        return True
    return False


def _is_op_boolean(op: str):
    if op in {
        "And",
        "Or",
        "Not",
        "Eq",
        "NotEq",
        "Lt",
        "LtE",
        "Gt",
        "GtE",
        "Is",
        "NotIs",
        "Xor",
        "FpBoolean",
        "SignBit",
    }:
        return True
    return False


def result_type(
    arguments: Sequence[str | Number | symbolic.symbol | sp.Basic],
    operator: str = None,
    *,
    symbols: Mapping[str, dtypes.typeclass],
) -> tuple[list[dtypes.typeclass] | dtypes.typeclass | str, ...]:
    """The type of the result of ``operator`` on ``arguments``, and the casts of the arguments to it. A Python integer
    adopts the type of the other operands (as in NumPy), unless it does not fit it: it is then a 64-bit operand (as a
    C++ literal), rather than a value cast to a narrower type.

    :param symbols: The type of every symbol name a symbolic argument may read (``ProgramVisitor.symbol_types``).
    """
    restype, casting = _result_type(arguments, operator, symbols=symbols)
    if isinstance(restype, dtypes.typeclass) and np.issubdtype(restype.type, np.integer):
        limits = np.iinfo(restype.type)
        widened = [
            np.int64(arg)
            if isinstance(arg, int) and not isinstance(arg, bool) and not limits.min <= arg <= limits.max
            else arg
            for arg in arguments
        ]
        if any(w is not a for w, a in zip(widened, arguments)):
            return _result_type(widened, operator, symbols=symbols)
    return restype, casting


def _result_type(
    arguments: Sequence[str | Number | symbolic.symbol | sp.Basic],
    operator: str = None,
    *,
    symbols: Mapping[str, dtypes.typeclass],
) -> tuple[list[dtypes.typeclass] | dtypes.typeclass | str, ...]:
    """:param symbols: The type of every symbol name a symbolic argument may read (``ProgramVisitor.symbol_types``)."""

    datatypes = []
    dtypes_for_result = []
    dtypes_for_result_np2 = []
    weak_integer_symbols = {}
    for arg in arguments:
        if isinstance(arg, sp.logic.boolalg.BooleanAtom):  # a comparison the symbols decide, folded to sympy.true
            arg = bool(arg)
        if isinstance(arg, (data.Array, data.Stream)):
            datatypes.append(arg.dtype)
            dtypes_for_result.append(arg.dtype.type)
            dtypes_for_result_np2.append(arg.dtype.type)
        elif isinstance(arg, data.Scalar):
            datatypes.append(arg.dtype)
            dtypes_for_result.append(representative_num(arg.dtype))
            dtypes_for_result_np2.append(arg.dtype.type)
        elif isinstance(arg, (Number, np.bool_)):
            datatypes.append(dtypes.dtype_to_typeclass(type(arg)))
            dtypes_for_result.append(arg)
            dtypes_for_result_np2.append(arg)
        elif symbolic.issymbolic(arg):
            arg_type = sym_type(arg, symbols)
            datatypes.append(arg_type)
            dtypes_for_result.append(representative_num(arg_type))
            # NEP 50: an INTEGER symbol is a *weak* operand -- a scalar index / size,
            # like a Python ``int`` -- so combined with a float it must take the
            # FLOAT's type (``float32 * i -> float32``), NOT width-promote it (a
            # strong ``np.int64`` forces ``np.result_type(float32, int64) == float64``).
            # Appending the strong type here injected a float64 intermediate into an
            # otherwise-float32 kernel (azimint's ``r1 = rmax * i / npt``), which then
            # produced a mixed-dtype ``r1 <= radius`` comparison the K-dim tiler can't
            # lower. A Python ``int`` makes ``np.result_type`` apply weak (kind-based)
            # promotion, matching the NumPy reference (where ``i`` is a Python int).
            # Non-integer symbols keep their strong type, and so does an integer symbol among integers only
            # (restored below): weakening it there narrows ``j * N`` to a narrower integer operand's type.
            # A floating-point symbol is a Python float, weak the same way (``x * (1.0 / N)`` keeps ``x``'s type).
            sym_dtype = arg_type
            if np.issubdtype(sym_dtype.type, np.integer):
                weak_integer_symbols[len(dtypes_for_result_np2)] = sym_dtype.type
                dtypes_for_result_np2.append(1)
            elif np.issubdtype(sym_dtype.type, np.floating):
                dtypes_for_result_np2.append(1.0)
            else:
                dtypes_for_result_np2.append(sym_dtype.type)
        elif isinstance(arg, dtypes.typeclass):
            datatypes.append(arg)
            dtypes_for_result.append(representative_num(arg))
            dtypes_for_result_np2.append(arg.type)
        else:
            raise TypeError(f"Type {type(arg)} of argument {arg} is not supported")
    # ``ml_dtypes``' floats (bfloat16, fp8) are numpy kind ``V``, not inexact, but they are floats.
    if not any(np.issubdtype(dtype.type, np.inexact) or dtype in dtypes.FLOAT_TYPES for dtype in datatypes):
        for index, strong_type in weak_integer_symbols.items():
            dtypes_for_result_np2[index] = strong_type

    complex_types = {dtypes.complex64, dtypes.complex128, np.complex64, np.complex128}
    float_types = {*dtypes.FLOAT_TYPES, np.float16, np.float32, np.float64}
    signed_types = {dtypes.int8, dtypes.int16, dtypes.int32, dtypes.int64, np.int8, np.int16, np.int32, np.int64}
    # unsigned_types = {np.uint8, np.uint16, np.uint32, np.uint64}

    coarse_types = []
    for dtype in datatypes:
        if dtype in complex_types:
            coarse_types.append(3)  # complex
        elif dtype in float_types:
            coarse_types.append(2)  # float
        elif dtype in signed_types:
            coarse_types.append(1)  # signed integer, bool
        else:
            coarse_types.append(0)  # unsigned integer

    casting = [None] * len(arguments)

    if len(arguments) == 1:  # Unary operators
        if not operator:
            restype = datatypes[0]
        elif operator == "USub" and coarse_types[0] == 0:
            restype = eval(f"dtypes.int{8 * datatypes[0].bytes}")
        elif operator == "Abs" and coarse_types[0] == 3:
            restype = eval(f"dtypes.float{4 * datatypes[0].bytes}")
        elif (
            operator in ("Fabs", "Cbrt", "Angles", "SignBit", "Spacing", "Modf", "Floor", "Ceil", "Trunc")
            and coarse_types[0] == 3
        ):
            raise TypeError(f"ufunc '{operator}' not supported for complex input")
        elif operator in ("Ceil", "Floor", "Trunc") and coarse_types[0] < 2 and numpy_version < "2.1.0":
            restype = dtypes.float64
            casting[0] = cast_str(restype)
        elif (
            operator
            in ("Fabs", "Rint", "Exp", "Log", "Sqrt", "Cbrt", "Trigonometric", "Angles", "FpBoolean", "Spacing", "Modf")
            and coarse_types[0] < 2
        ):
            restype = dtypes.float64
            casting[0] = cast_str(restype)
        elif operator in ("Frexp"):
            if coarse_types[0] == 3:
                raise TypeError(f"ufunc '{operator}' not supported for complex input")
            restype = [None, dtypes.int32]
            if coarse_types[0] < 2:
                restype[0] = dtypes.float64
                casting[0] = cast_str(restype[0])
            else:
                restype[0] = datatypes[0]
        elif _is_op_bitwise(operator) and coarse_types[0] > 1:
            raise TypeError(f"unsupported operand type for {operator}: '{datatypes[0]}'")
        elif _is_op_boolean(operator):
            restype = dtypes.bool_
            if operator == "SignBit" and coarse_types[0] < 2:
                casting[0] = cast_str(dtypes.float64)
        else:
            restype = datatypes[0]

    elif len(arguments) == 2:  # Binary operators
        type1 = coarse_types[0]
        type2 = coarse_types[1]
        dtype1 = datatypes[0]
        dtype2 = datatypes[1]
        max_bytes = max(dtype1.bytes, dtype2.bytes)
        left_cast = None
        right_cast = None

        if _is_op_arithmetic(operator):
            # Float/True division between integers
            if operator == "Div" and max(type1, type2) < 2:
                # NOTE: Leaving this here in case we implement a C/C++ flag
                # if type1 == type2 and type1 == 0:  # Unsigned integers
                #     restype = eval('dtypes.uint{}'.format(8 * max_bytes))
                # else:
                #     restype = eval('dtypes.int{}'.format(8 * max_bytes))
                restype = dtypes.float64
            # Floor division with at least one complex argument
            # NOTE: NumPy allows this operation
            # elif operator == 'FloorDiv' and max(type1, type2) == 3:
            #     raise TypeError("can't take floor of complex number")
            # Floor division with at least one float argument
            elif operator == "FloorDiv" and max(type1, type2) == 2:
                if type1 == type2:
                    restype = eval(f"dtypes.float{8 * max_bytes}")
                else:
                    restype = dtypes.float64
            # Floor division between integers
            elif operator == "FloorDiv" and max(type1, type2) < 2:
                if type1 == type2 and type1 == 0:  # Unsigned integers
                    restype = eval(f"dtypes.uint{8 * max_bytes}")
                else:
                    restype = eval(f"dtypes.int{8 * max_bytes}")
            # Multiplication between integers
            elif operator == "Mult" and max(type1, type2) < 2:
                if type1 == 0 or type2 == 0:  # Unsigned integers
                    restype = eval(f"dtypes.uint{8 * max_bytes}")
                else:
                    restype = eval(f"dtypes.int{8 * max_bytes}")
            # Power with base integer and exponent signed integer
            elif operator == "Pow" and max(type1, type2) < 2 and dtype2 in signed_types:
                restype = dtypes.float64
            elif operator == "FloatPow":
                # Float power with integers or floats
                if max(type1, type2) < 3:
                    restype = dtypes.float64
                # Float power with complex numbers
                else:
                    restype = dtypes.complex128
            elif operator in ("Heaviside", "Arctan2", "Hypot") and max(type1, type2) == 3:
                raise TypeError(f"ufunc '{operator}' not supported for complex input")
            elif operator in ("Heaviside", "Arctan2", "Hypot") and max(type1, type2) < 2:
                restype = dtypes.float64
            # All other arithmetic operators and cases of the above operators
            elif numpy_version >= "2.0.0":
                restype = np_result_type(dtypes_for_result_np2)
            else:
                restype = np_result_type(dtypes_for_result)

            if dtype1 != restype:
                left_cast = cast_str(restype)
            # For ``**`` keep an integer exponent integral: ``base ** int`` is an exact integer power in
            # both numpy and C++ (each special-cases it), whereas casting the exponent up to a float/complex
            # base forces the exp/log power path and loses bit-exactness (e.g. ``Z ** 2`` on complex ``Z``
            # became ``Z ** complex128(2)``).
            if dtype2 != restype and not (operator == "Pow" and coarse_types[1] < 2):
                right_cast = cast_str(restype)

        elif _is_op_bitwise(operator):
            type1 = coarse_types[0]
            type2 = coarse_types[1]
            dtype1 = datatypes[0]
            dtype2 = datatypes[1]

            # Only integers may be arguments of bitwise and shifting operations
            if max(type1, type2) > 1:
                raise TypeError(f"unsupported operand type(s) for {operator}: '{dtype1}' and '{dtype2}'")
            restype = np_result_type(dtypes_for_result)
            # numpy shifts bools into int8 (``True << True == 2``); the other bitwise ops keep bool.
            if operator in ("LShift", "RShift") and restype == dtypes.bool_:
                restype = dtypes.int8
            # A signed/unsigned mix with no common integer type (e.g. int32 & uint64) promotes to
            # float64 here, which numpy's bitwise ufuncs reject and C++ cannot express at all.
            if restype != dtypes.bool_ and not np.issubdtype(restype.type, np.integer):
                raise TypeError(f"unsupported operand type(s) for {operator}: '{dtype1}' and '{dtype2}'")
            if dtype1 != restype:
                left_cast = cast_str(restype)
            if dtype2 != restype:
                right_cast = cast_str(restype)

        elif _is_op_boolean(operator):
            restype = dtypes.bool_

        elif operator in ("Gcd", "Lcm"):
            if max(type1, type2) > 1:
                raise TypeError(f"unsupported operand type(s) for {operator}: '{dtype1}' and '{dtype2}'")
            restype = np_result_type(dtypes_for_result)
            if dtype1 != restype:
                left_cast = cast_str(restype)
            if dtype2 != restype:
                right_cast = cast_str(restype)

        elif operator and operator in ("CopySign", "NextAfter"):
            if max(type1, type2) > 2:
                raise TypeError(f"unsupported operand type(s) for {operator}: '{dtype1}' and '{dtype2}'")
            if max(type1, type2) < 2:
                restype = dtypes.float64
            else:
                restype = np_result_type(dtypes_for_result)
            if dtype1 != restype:
                left_cast = cast_str(restype)
            if dtype2 != restype:
                right_cast = cast_str(restype)

        elif operator and operator in ("Ldexp"):
            if max(type1, type2) > 2 or type2 > 1:
                raise TypeError(f"unsupported operand type(s) for {operator}: '{dtype1}' and '{dtype2}'")
            if type1 < 2:
                restype = dtypes.float64
                left_cast = cast_str(restype)
            else:
                restype = dtype1
            if dtype2 != dtypes.int32:
                right_cast = cast_str(dtypes.int32)
                if not np.can_cast(dtype2.type, np.int32):
                    warnings.warn(
                        f"Second input to {operator} is of type {dtype2}, which cannot be safely cast to {dtypes.int32}"
                    )

        else:  # Other binary operators
            restype = np_result_type(dtypes_for_result)
            if dtype1 != restype:
                left_cast = cast_str(restype)
            if dtype2 != restype:
                right_cast = cast_str(restype)

        casting = [left_cast, right_cast]

    else:  # Operators with 3 or more arguments
        restype = np_result_type(dtypes_for_result)
        coarse_result_type = None
        # ``restype``, not ``result_type``: the latter is this module's own function, so every test
        # below compared a function object against a set of dtypes, never matched, and left
        # coarse_result_type at 0 (unsigned). Every operand of every 3-or-more-argument ufunc was
        # therefore cast, even when all of them already had the result's dtype.
        if restype in complex_types:
            coarse_result_type = 3  # complex
        elif restype in float_types:
            coarse_result_type = 2  # float
        elif restype in signed_types:
            coarse_result_type = 1  # signed integer, bool
        else:
            coarse_result_type = 0  # unsigned integer
        for i, t in enumerate(coarse_types):
            if t != coarse_result_type:
                casting[i] = cast_str(restype)

    return restype, casting


def _array_array_binop(
    visitor: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    left_operand: str,
    right_operand: str,
    operator: str,
    opcode: str,
):
    """
    Both operands are Arrays (or Data in general)
    """

    left_arr = sdfg.arrays[left_operand]
    right_arr = sdfg.arrays[right_operand]

    left_type = left_arr.dtype
    right_type = right_arr.dtype

    # Implicit Python coversion implemented as casting
    arguments = typing_operands(visitor, sdfg, [left_operand, right_operand])
    tasklet_args = ["__in1", "__in2"]
    restype, casting = result_type(arguments, operator, symbols=visitor.symbol_types())
    left_cast = casting[0]
    right_cast = casting[1]

    if left_cast is not None:
        tasklet_args[0] = "{}(__in1)".format(str(left_cast).replace("::", "."))
    if right_cast is not None:
        tasklet_args[1] = "{}(__in2)".format(str(right_cast).replace("::", "."))

    left_shape = left_arr.shape
    right_shape = right_arr.shape

    proven = visitor.proven_symbol_values(stand_ins=True)
    (out_shape, all_idx_dict, out_idx, left_idx, right_idx) = broadcast_together(
        left_shape,
        right_shape,
        facts=visitor.proof_facts() if extents_need_facts(left_shape, right_shape, sdfg, proven) else None,
        equal_under=proven,
    )

    # Fix for Scalars
    if isinstance(left_arr, data.Scalar):
        left_idx = subsets.Range([(0, 0, 1)])
    if isinstance(right_arr, data.Scalar):
        right_idx = subsets.Range([(0, 0, 1)])

    out_operand, out_arr = visitor.add_temp_transient(out_shape, restype, left_arr.storage)

    if list(out_shape) == [1]:
        tasklet = state.add_tasklet(
            f"_{operator}_",
            {"__in1": None, "__in2": None},
            {"__out"},
            binop_tasklet_code(tasklet_args[0], opcode, tasklet_args[1]),
        )
        n1 = state.add_read(left_operand)
        n2 = state.add_read(right_operand)
        n3 = state.add_write(out_operand)
        state.add_edge(n1, None, tasklet, "__in1", Memlet.from_array(left_operand, left_arr))
        state.add_edge(n2, None, tasklet, "__in2", Memlet.from_array(right_operand, right_arr))
        state.add_edge(tasklet, "__out", n3, None, Memlet.from_array(out_operand, out_arr))
    else:
        state.add_mapped_tasklet(
            f"_{operator}_",
            all_idx_dict,
            {"__in1": Memlet.simple(left_operand, left_idx), "__in2": Memlet.simple(right_operand, right_idx)},
            binop_tasklet_code(tasklet_args[0], opcode, tasklet_args[1]),
            {"__out": Memlet.simple(out_operand, out_idx)},
            external_edges=True,
        )

    # arithmetic over two Python values (``float(a) / float(b)``, each a length-1 array) is a Python value
    return mark_python_value(visitor, out_operand, left_operand, right_operand)


def _constant_code(value) -> str:
    """
    The code of a constant operand in a tasklet. A NumPy floating-point scalar narrower than double precision keeps its
    type: a bare literal is a double in C++, which would compute the operation in double precision.
    """
    if isinstance(value, (np.float16, np.float32)) and np.isfinite(value):
        return f"dace.{np.dtype(type(value)).name}({float(value)!r})"
    return str(value)


def _array_const_binop(
    visitor: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    left_operand: str,
    right_operand: str,
    operator: str,
    opcode: str,
):
    """
    Operands are an Array and a Constant
    """

    if left_operand in sdfg.arrays:
        left_arr = sdfg.arrays[left_operand]
        left_type = left_arr.dtype
        left_shape = left_arr.shape
        storage = left_arr.storage
        right_arr = None
        right_type = dtypes.dtype_to_typeclass(type(right_operand))
        right_shape = [1]
        arguments = [left_arr, right_operand]
        tasklet_args = ["__in1", f"({_constant_code(right_operand)})"]
    else:
        left_arr = None
        left_type = dtypes.dtype_to_typeclass(type(left_operand))
        left_shape = [1]
        right_arr = sdfg.arrays[right_operand]
        right_type = right_arr.dtype
        right_shape = right_arr.shape
        storage = right_arr.storage
        arguments = [left_operand, right_arr]
        tasklet_args = [f"({_constant_code(left_operand)})", "__in2"]

    restype, casting = result_type(arguments, operator, symbols=visitor.symbol_types())
    left_cast = casting[0]
    right_cast = casting[1]

    if left_cast is not None:
        tasklet_args[0] = "{c}({o})".format(c=str(left_cast).replace("::", "."), o=tasklet_args[0])
    if right_cast is not None:
        tasklet_args[1] = "{c}({o})".format(c=str(right_cast).replace("::", "."), o=tasklet_args[1])

    (out_shape, all_idx_dict, out_idx, left_idx, right_idx) = broadcast_together(
        left_shape, right_shape, facts=sdfg.facts() if extents_need_facts(left_shape, right_shape, sdfg) else None
    )

    out_operand, out_arr = visitor.add_temp_transient(out_shape, restype, storage)

    if list(out_shape) == [1]:
        if left_arr:
            inp_conn = {"__in1"}
            n1 = state.add_read(left_operand)
        else:
            inp_conn = {"__in2"}
            n2 = state.add_read(right_operand)
        tasklet = state.add_tasklet(
            f"_{operator}_",
            inp_conn,
            {"__out"},
            binop_tasklet_code(tasklet_args[0], opcode, tasklet_args[1]),
        )
        n3 = state.add_write(out_operand)
        if left_arr:
            state.add_edge(n1, None, tasklet, "__in1", Memlet.from_array(left_operand, left_arr))
        else:
            state.add_edge(n2, None, tasklet, "__in2", Memlet.from_array(right_operand, right_arr))
        state.add_edge(tasklet, "__out", n3, None, Memlet.from_array(out_operand, out_arr))
    else:
        if left_arr:
            inp_memlets = {"__in1": Memlet.simple(left_operand, left_idx)}
        else:
            inp_memlets = {"__in2": Memlet.simple(right_operand, right_idx)}
        state.add_mapped_tasklet(
            f"_{operator}_",
            all_idx_dict,
            inp_memlets,
            binop_tasklet_code(tasklet_args[0], opcode, tasklet_args[1]),
            {"__out": Memlet.simple(out_operand, out_idx)},
            external_edges=True,
        )

    return mark_python_value(visitor, out_operand, left_operand, right_operand)


def _array_sym_binop(
    visitor: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    left_operand: str,
    right_operand: str,
    operator: str,
    opcode: str,
):
    """
    Operands are an Array and a Symbol
    """

    if left_operand in sdfg.arrays:
        left_arr = sdfg.arrays[left_operand]
        left_type = left_arr.dtype
        left_shape = left_arr.shape
        storage = left_arr.storage
        right_arr = None
        right_type = sym_type(right_operand, visitor.symbol_types())
        right_shape = [1]
        arguments = [left_arr, right_operand]
        tasklet_args = ["__in1", f"({astutils.unparse(right_operand)})"]
    else:
        left_arr = None
        left_type = sym_type(left_operand, visitor.symbol_types())
        left_shape = [1]
        right_arr = sdfg.arrays[right_operand]
        right_type = right_arr.dtype
        right_shape = right_arr.shape
        storage = right_arr.storage
        arguments = [left_operand, right_arr]
        tasklet_args = [f"({astutils.unparse(left_operand)})", "__in2"]

    restype, casting = result_type(arguments, operator, symbols=visitor.symbol_types())
    left_cast = casting[0]
    right_cast = casting[1]

    if left_cast is not None:
        tasklet_args[0] = "{c}({o})".format(c=str(left_cast).replace("::", "."), o=tasklet_args[0])
    if right_cast is not None:
        tasklet_args[1] = "{c}({o})".format(c=str(right_cast).replace("::", "."), o=tasklet_args[1])

    (out_shape, all_idx_dict, out_idx, left_idx, right_idx) = broadcast_together(
        left_shape, right_shape, facts=sdfg.facts() if extents_need_facts(left_shape, right_shape, sdfg) else None
    )

    out_operand, out_arr = visitor.add_temp_transient(out_shape, restype, storage)

    if list(out_shape) == [1]:
        if left_arr:
            inp_conn = {"__in1"}
            n1 = state.add_read(left_operand)
        else:
            inp_conn = {"__in2"}
            n2 = state.add_read(right_operand)
        tasklet = state.add_tasklet(
            f"_{operator}_",
            inp_conn,
            {"__out"},
            binop_tasklet_code(tasklet_args[0], opcode, tasklet_args[1]),
        )
        n3 = state.add_write(out_operand)
        if left_arr:
            state.add_edge(n1, None, tasklet, "__in1", Memlet.from_array(left_operand, left_arr))
        else:
            state.add_edge(n2, None, tasklet, "__in2", Memlet.from_array(right_operand, right_arr))
        state.add_edge(tasklet, "__out", n3, None, Memlet.from_array(out_operand, out_arr))
    else:
        if left_arr:
            inp_memlets = {"__in1": Memlet.simple(left_operand, left_idx)}
        else:
            inp_memlets = {"__in2": Memlet.simple(right_operand, right_idx)}
        state.add_mapped_tasklet(
            f"_{operator}_",
            all_idx_dict,
            inp_memlets,
            binop_tasklet_code(tasklet_args[0], opcode, tasklet_args[1]),
            {"__out": Memlet.simple(out_operand, out_idx)},
            external_edges=True,
        )

    return mark_python_value(visitor, out_operand, left_operand, right_operand)


def _scalar_scalar_binop(
    visitor: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    left_operand: str,
    right_operand: str,
    operator: str,
    opcode: str,
):
    """
    Both operands are Scalars
    """

    left_scal = sdfg.arrays[left_operand]
    right_scal = sdfg.arrays[right_operand]

    left_type = left_scal.dtype
    right_type = right_scal.dtype

    # Implicit Python coversion implemented as casting
    arguments = typing_operands(visitor, sdfg, [left_operand, right_operand])
    tasklet_args = ["__in1", "__in2"]
    restype, casting = result_type(arguments, operator, symbols=visitor.symbol_types())
    left_cast = casting[0]
    right_cast = casting[1]

    if left_cast is not None:
        tasklet_args[0] = "{}(__in1)".format(str(left_cast).replace("::", "."))
    if right_cast is not None:
        tasklet_args[1] = "{}(__in2)".format(str(right_cast).replace("::", "."))

    out_operand = visitor.get_target_name()
    out_operand, out_scal = sdfg.add_scalar(
        out_operand, restype, transient=True, storage=left_scal.storage, find_new_name=True
    )

    tasklet = state.add_tasklet(
        f"_{operator}_",
        {"__in1": None, "__in2": None},
        {"__out"},
        binop_tasklet_code(tasklet_args[0], opcode, tasklet_args[1]),
    )
    n1 = state.add_read(left_operand)
    n2 = state.add_read(right_operand)
    n3 = state.add_write(out_operand)
    state.add_edge(n1, None, tasklet, "__in1", Memlet.from_array(left_operand, left_scal))
    state.add_edge(n2, None, tasklet, "__in2", Memlet.from_array(right_operand, right_scal))
    state.add_edge(tasklet, "__out", n3, None, Memlet.from_array(out_operand, out_scal))

    return mark_python_value(visitor, out_operand, left_operand, right_operand)


def _scalar_const_binop(
    visitor: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    left_operand: str,
    right_operand: str,
    operator: str,
    opcode: str,
):
    """
    Operands are a Scalar and a Constant
    """
    return _scalar_value_binop(visitor, sdfg, state, left_operand, right_operand, operator, opcode, _constant_code)


def _scalar_sym_binop(
    visitor: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    left_operand: str,
    right_operand: str,
    operator: str,
    opcode: str,
):
    """
    Operands are a Scalar and a Symbol
    """
    return _scalar_value_binop(visitor, sdfg, state, left_operand, right_operand, operator, opcode, astutils.unparse)


def _scalar_value_binop(
    visitor: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    left_operand: Any,
    right_operand: Any,
    operator: str,
    opcode: str,
    spell: Callable[[Any], str],
) -> str:
    """A Scalar and a value (a constant or a symbol, which ``spell`` writes into the tasklet), one of each side."""
    scalar_on_left = isinstance(left_operand, str) and left_operand in sdfg.arrays
    scalar = left_operand if scalar_on_left else right_operand
    scal = sdfg.arrays[scalar]
    connector = "__in1" if scalar_on_left else "__in2"
    value = right_operand if scalar_on_left else left_operand
    tasklet_args = [connector, f"({spell(value)})"] if scalar_on_left else [f"({spell(value)})", connector]
    arguments = typing_operands(visitor, sdfg, [left_operand, right_operand])
    restype, casting = result_type(arguments, operator, symbols=visitor.symbol_types())
    for position, cast in enumerate(casting[:2]):
        if cast is not None:
            tasklet_args[position] = "{c}({o})".format(c=str(cast).replace("::", "."), o=tasklet_args[position])

    out_operand = visitor.get_target_name()
    out_operand, out_scal = sdfg.add_scalar(
        out_operand, restype, transient=True, storage=scal.storage, find_new_name=True
    )
    tasklet = state.add_tasklet(
        f"_{operator}_", {connector}, {"__out"}, binop_tasklet_code(tasklet_args[0], opcode, tasklet_args[1])
    )
    state.add_edge(state.add_read(scalar), None, tasklet, connector, Memlet.from_array(scalar, scal))
    state.add_edge(tasklet, "__out", state.add_write(out_operand), None, Memlet.from_array(out_operand, out_scal))
    return mark_python_value(visitor, out_operand, left_operand, right_operand)


def binop_tasklet_code(left: str, opcode: str, right: str) -> str:
    """Tasklet code for ``left <opcode> right``; Python's ``%`` becomes ``PyMod``."""
    if opcode == "%":
        opcode = "PyMod"
    if opcode in MODULO_CALLS:
        return f"__out = {opcode}({left}, {right})"
    return f"__out = {left} {opcode} {right}"


_pyop2symtype = {
    # Boolean ops
    "and": sp.And,
    "or": sp.Or,
    "not": sp.Not,
    # Comparsion ops
    "==": sp.Equality,
    "!=": sp.Unequality,
    ">=": sp.GreaterThan,
    "<=": sp.LessThan,
    ">": sp.StrictGreaterThan,
    "<": sp.StrictLessThan,
}

#: Operators whose DaCe symbolic counterpart is an explicit function rather than the plain Python
#: operator, keyed by the DaCe operator name -- the same key ``result_type`` and the ``ufuncs`` table
#: use, so the operator spelling (``a & b``) and the NumPy spelling (``np.bitwise_and(a, b)``) fold
#: through one table and cannot drift.
#:
#: ``//`` has always needed an entry because sympy's ``/`` is exact division. The bitwise and shift
#: operators need one for a blunter reason: a sympy ``Symbol`` has no ``__and__``/``__lshift__``
#: against an ``int``, so the generic ``eval('l & r')`` fallback raises
#: ``TypeError: unsupported operand type(s) for &: 'symbol' and 'int'``.
#:
#: The BARE classes (not the ``__``-prefixed variants) on purpose. ``symstr(..., cpp_mode=True)``
#: prints both families as C++ operators, so map ranges and subsets lower to ``(N & 3)`` either way.
#: But when a symbolic operand is inlined into a tasklet body it goes through ``astutils.unparse``,
#: which prints the function name -- and only the bare names have a ``dace::math`` helper of the same
#: name (``dace/runtime/include/dace/math.h``). ``__left_shift`` would fail to compile.
SYMBOLIC_OPERATORS: dict[str, Callable[..., sp.Basic]] = {
    "FloorDiv": symbolic.py_floor,
    "BitAnd": symbolic.bitwise_and,
    "BitOr": symbolic.bitwise_or,
    "BitXor": symbolic.bitwise_xor,
    "Invert": symbolic.bitwise_invert,
    "LShift": symbolic.left_shift,
    "RShift": symbolic.right_shift,
}


def is_symbolic_operand(operand: Any) -> bool:
    """
    Checks whether an operand carries no data container, i.e. it is a symbol, a symbolic expression
    or a compile-time constant. Only such operands may be folded into a symbolic expression; anything
    backed by an array or a scalar has to keep the element-wise data path.

    :param operand: Operand to check.
    :return: True if the operand is symbolic or constant.
    """
    return isinstance(operand, (Number, np.bool_, sp.Basic))


def fold_symbolic_operator(operator: str, operands: Sequence[Any]) -> sp.Basic | None:
    """
    Folds an operator applied to symbolic or constant operands into a DaCe symbolic expression.

    This is the single junction shared by the Python operator route (``a & b``) and the NumPy ufunc
    route (``np.bitwise_and(a, b)``), so both spellings produce the same symbolic expression.

    :param operator: DaCe operator name, e.g. ``'BitAnd'``.
    :param operands: Operands of the operator.
    :return: The folded symbolic expression, or None if the operator has no symbolic counterpart or
             any operand is backed by a data container.
    """
    func = SYMBOLIC_OPERATORS.get(operator)
    if func is None:
        return None
    if not all(is_symbolic_operand(operand) for operand in operands):
        return None
    return func(*operands)


def _demote_constant_sympy(value):
    """A SymPy number carrying no free symbols, as the Python scalar it stands for; anything else unchanged.

    Folding a symbolic expression whose symbols CANCEL (``2.0 / N * N``) leaves a ``sympy.Float`` that is not
    symbolic -- ``free_symbols`` is empty -- but is also not a key ``dtype_to_typeclass`` holds. The two later
    gates then disagree about what it is: ``result_type`` takes the ``numbers.Number`` branch, because SymPy
    registers its numeric atoms in that ABC tower, and asks for a typeclass that does not exist, while
    ``_visit_assign`` refuses the same value as neither data, constant, nor symbol. Demoting at the site that
    PRODUCES the value keeps both gates seeing a plain Python number.
    """
    if isinstance(value, sp.Basic) and value.is_number and not value.free_symbols:
        if value.is_Integer:
            return int(value)
        if value.is_Boolean:
            return bool(value)
        if value.is_real:
            return float(value)
    return value


def _const_const_binop(
    visitor: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    left_operand: str,
    right_operand: str,
    operator: str,
    opcode: str,
):
    """
    Both operands are Constants or Symbols
    """

    _, casting = result_type([left_operand, right_operand], operator, symbols=visitor.symbol_types())
    left_cast = casting[0]
    right_cast = casting[1]

    if isinstance(left_operand, (Number, np.bool_)) and left_cast is not None:
        left = eval(left_cast)(left_operand)
    else:
        left = left_operand
    if isinstance(right_operand, (Number, np.bool_)) and right_cast is not None:
        right = eval(right_cast)(right_operand)
    else:
        right = right_operand

    if opcode in MODULO_CALLS:
        value = symbolic.MODULO_FUNCTIONS[opcode](left, right)
        return int(value) if value.is_Integer else float(value) if value.is_Number else value

    # Support for SymPy expressions
    if isinstance(left, sp.Basic) or isinstance(right, sp.Basic):
        folded = fold_symbolic_operator(operator, (left, right))
        if folded is not None:
            return _demote_constant_sympy(folded)
        if opcode in _pyop2symtype.keys():
            try:
                return _pyop2symtype[opcode](left, right)
            except TypeError:
                # This may happen in cases such as `False or (N + 1)`.
                # (N + 1) is a symbolic expressions, but because it is not
                # boolean, SymPy returns TypeError when trying to create
                # `sympy.Or(False, N + 1)`. In such a case, we try again with
                # the normal Python operator.
                pass

    expr = f"l {opcode} r"
    vars = {"l": left, "r": right}
    return _demote_constant_sympy(eval(expr, vars))


def _makebinop(op, opcode):

    @oprepo.replaces_operator("Array", op, otherclass="Array")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_array_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("Array", op, otherclass="View")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_array_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("Array", op, otherclass="Scalar")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_array_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("Array", op, otherclass="NumConstant")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("Array", op, otherclass="BoolConstant")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("Array", op, otherclass="symbol")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_sym_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("View", op, otherclass="View")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_array_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("View", op, otherclass="Array")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_array_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("View", op, otherclass="Scalar")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_array_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("View", op, otherclass="NumConstant")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("View", op, otherclass="BoolConstant")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("View", op, otherclass="symbol")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_sym_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("Scalar", op, otherclass="Array")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_array_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("Scalar", op, otherclass="View")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_array_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("Scalar", op, otherclass="Scalar")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _scalar_scalar_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("Scalar", op, otherclass="NumConstant")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _scalar_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("Scalar", op, otherclass="BoolConstant")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _scalar_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("Scalar", op, otherclass="symbol")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _scalar_sym_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("NumConstant", op, otherclass="Array")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("NumConstant", op, otherclass="View")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("NumConstant", op, otherclass="Scalar")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _scalar_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("NumConstant", op, otherclass="NumConstant")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _const_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("NumConstant", op, otherclass="BoolConstant")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _const_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("NumConstant", op, otherclass="symbol")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _const_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("BoolConstant", op, otherclass="Array")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("BoolConstant", op, otherclass="View")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("BoolConstant", op, otherclass="Scalar")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _scalar_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("BoolConstant", op, otherclass="NumConstant")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _const_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("BoolConstant", op, otherclass="BoolConstant")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _const_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("BoolConstant", op, otherclass="symbol")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _const_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("symbol", op, otherclass="Array")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_sym_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("symbol", op, otherclass="View")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_sym_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("symbol", op, otherclass="Scalar")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _scalar_sym_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("symbol", op, otherclass="NumConstant")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _const_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("symbol", op, otherclass="BoolConstant")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _const_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("symbol", op, otherclass="symbol")
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _const_const_binop(visitor, sdfg, state, op1, op2, op, opcode)


def _makeboolop(op: str, method: str):

    @oprepo.replaces_operator("StringLiteral", op, otherclass="StringLiteral")
    def _op(visitor: "ProgramVisitor", sdfg: SDFG, state: SDFGState, op1: StringLiteral, op2: StringLiteral):
        return getattr(op1, method)(op2)


# Define all standard Python unary operators
for op, opcode in [("UAdd", "+"), ("USub", "-"), ("Not", "not"), ("Invert", "~")]:
    _makeunop(op, opcode)

# Define all standard Python binary operators
# NOTE: ('MatMult', '@') is defined separately
for op, opcode in [
    ("Add", "+"),
    ("Sub", "-"),
    ("Mult", "*"),
    ("Div", "/"),
    ("FloorDiv", "//"),
    ("Mod", "%"),
    ("Pow", "**"),
    ("LShift", "<<"),
    ("RShift", ">>"),
    ("BitOr", "|"),
    ("BitXor", "^"),
    ("BitAnd", "&"),
    ("And", "and"),
    ("Or", "or"),
    ("Eq", "=="),
    ("NotEq", "!="),
    ("Lt", "<"),
    ("LtE", "<="),
    ("Gt", ">"),
    ("GtE", ">="),
    ("Is", "is"),
    ("IsNot", "is not"),
]:
    _makebinop(op, opcode)

# Define all boolean operators
_boolop_to_method = {
    "Eq": "__eq__",
    "NotEq": "__ne__",
    "Lt": "__lt__",
    "LtE": "__le__",
    "Gt": "__gt__",
    "GtE": "__ge__",
}
for op, method in _boolop_to_method.items():
    _makeboolop(op, method)


def make_modulo_call(name: str):
    """Registers ``name(left, right)`` as a call that dispatches to the ``name`` operator, like ``%``."""

    @oprepo.replaces(name)
    def modulo_call(
        pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, left: str | Number | sp.Basic, right: str | Number | sp.Basic
    ):
        ((left, left_type),) = pv._gettype(left)
        ((right, right_type),) = pv._gettype(right)
        func = oprepo.Replacements.getop(left_type, name, otherclass=right_type)
        if func is None:
            raise SyntaxError(f"{name} is not defined for types {left_type} and {right_type}")
        return func(pv, sdfg, state, left, right)


for name in MODULO_CALLS:
    _makebinop(name, name)
    make_modulo_call(name)
