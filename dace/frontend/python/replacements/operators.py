# Copyright 2019-2025 ETH Zurich and the DaCe authors. All rights reserved.
"""
Contains operator replacements (e.g., NumPy Mathematical Functions) for supported objects.
"""

import itertools
import warnings
from collections.abc import Sequence
from numbers import Number

import numpy as np
import sympy as sp

import dace  # noqa: F401 (used during evaluation of data types, e.g. casting in replaced op)
from dace import SDFG, Memlet, SDFGState, data, dtypes, subsets, symbolic
from dace.frontend.common import op_repository as oprepo
from dace.frontend.python import astutils
from dace.frontend.python.common import InvalidOperandTypes, ListLiteral, StringLiteral, TupleLiteral
from dace.frontend.python.replacements.utils import (
    ProgramVisitor,
    broadcast_together,
    cast_str,
    np_result_type,
    sym_type,
)

# Modulo functions a program calls like builtins (semantics in ``symbolic.MODULO_FUNCTIONS``)
MODULO_CALLS = ("PyMod", "FtnMod", "FtnModulo")


def _materialize_sequence_literal(
    visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, literal: ListLiteral | TupleLiteral
) -> str:
    from dace.frontend.python.replacements.array_creation_dace import (
        infer_dynamic_literal_descriptor,
        populate_dynamic_literal_array,
    )

    value = literal.value
    desc = infer_dynamic_literal_descriptor(value, sdfg.arrays, sdfg.symbols)
    if desc is None:
        raise SyntaxError("Operand cannot be materialized as an array literal")

    name = sdfg.temp_data_name()
    name = sdfg.add_datadesc(name, desc, find_new_name=True)
    init_states = getattr(visitor, "_literal_init_states", None)
    if init_states is None:
        init_states = {}
        setattr(visitor, "_literal_init_states", init_states)
    init_state = init_states.get(state)
    if init_state is None:
        init_state = visitor.cfg_target.add_state_before(state)
        init_states[state] = init_state
    populate_dynamic_literal_array(init_state, sdfg, name, value)
    return name


def _unop(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, opcode: str, opname: str):
    """Implements a general element-wise array unary operator."""
    arr1 = sdfg.arrays[op1]

    restype, cast = result_type([arr1], opname)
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
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2=None):
        return _unop(visitor, sdfg, state, op1, opcode, op)

    @oprepo.replaces_operator("View", op)
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2=None):
        return _unop(visitor, sdfg, state, op1, opcode, op)

    @oprepo.replaces_operator("Scalar", op)
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2=None):
        scalar1 = sdfg.arrays[op1]
        restype, _ = result_type([scalar1], op)
        op2 = visitor.get_target_name()
        op2, scalar2 = sdfg.add_scalar(op2, restype, transient=True, find_new_name=True)
        tasklet = state.add_tasklet(f"_{op}_", {"__in"}, {"__out"}, f"__out = {opcode} __in")
        node1 = state.add_read(op1)
        node2 = state.add_write(op2)
        state.add_edge(node1, None, tasklet, "__in", Memlet.from_array(op1, scalar1))
        state.add_edge(tasklet, "__out", node2, None, Memlet.from_array(op2, scalar2))
        return op2

    @oprepo.replaces_operator("NumConstant", op)
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: Number, op2=None):
        expr = f"{opcode}(op1)"
        vars = {"op1": op1}
        return eval(expr, vars)

    @oprepo.replaces_operator("BoolConstant", op)
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: Number, op2=None):
        expr = f"{opcode}(op1)"
        vars = {"op1": op1}
        return eval(expr, vars)

    @oprepo.replaces_operator("symbol", op)
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: symbolic.symbol, op2=None):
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


def _is_op_bitwise_logic(op: str):
    return op in {"BitOr", "BitXor", "BitAnd"}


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


def _is_nonnegative(argument: data.Data | dtypes.typeclass | Number | sp.Basic) -> bool:
    """Whether an operand is known to be nonnegative, from its value, its type, or the assumptions of its symbols."""
    if isinstance(argument, (Number, np.bool_)):
        return bool(argument >= 0)
    if symbolic.issymbolic(argument):
        if getattr(argument, "is_nonnegative", False):
            return True
        dtype = sym_type(argument)
    else:
        dtype = argument.dtype if isinstance(argument, data.Data) else argument
    return np.dtype(dtype.type).kind in "bu"


def result_type(
    arguments: Sequence[str | Number | symbolic.symbol | sp.Basic],
    operator: str = None,
    nonnegative_exponent: bool | None = None,
) -> tuple[list[dtypes.typeclass] | dtypes.typeclass | str, ...]:
    """The type of the result of ``operator`` on ``arguments``, and the casts of the arguments to it. The type is the one
    in NumPy 2, regardless of the installed version: a Python number adopts the type of the other operands, unless it does not fit it: it is then a 64-bit operand (as a
    C++ literal), rather than a value cast to a narrower type.

    As opposed to NumPy, powers of integers are floating-point numbers as in Python, unless the exponent is known to be
    nonnegative.

    :param nonnegative_exponent: Whether the caller knows that the exponent of a power is nonnegative. If None, only the
        argument itself is considered.
    """
    restype, casting = _result_type(arguments, operator, nonnegative_exponent)
    if isinstance(restype, dtypes.typeclass) and np.issubdtype(restype.type, np.integer):
        limits = np.iinfo(restype.type)
        widened = [
            np.int64(arg)
            if isinstance(arg, int) and not isinstance(arg, bool) and not limits.min <= arg <= limits.max
            else arg
            for arg in arguments
        ]
        if any(w is not a for w, a in zip(widened, arguments)):
            return _result_type(widened, operator, nonnegative_exponent)
    return restype, casting


def _floating_type(dtype: dtypes.typeclass) -> dtypes.typeclass:
    """The smallest floating-point type that represents all values of an integer type, as in functions of NumPy."""
    return {1: dtypes.float16, 2: dtypes.float32}.get(dtype.bytes, dtypes.float64)


def _computation_type(dtype: dtypes.typeclass) -> str:
    """The cast of operands to compute a result of the given type. Functions do not compute in half precision."""
    return cast_str(dtypes.float32 if dtype == dtypes.float16 else dtype)


def _result_type(
    arguments: Sequence[str | Number | symbolic.symbol | sp.Basic],
    operator: str = None,
    nonnegative_exponent: bool | None = None,
) -> tuple[list[dtypes.typeclass] | dtypes.typeclass | str, ...]:

    datatypes = []
    operand_types = []  # Python numbers are passed to NumPy as they are, because they adopt the type of other operands
    for arg in arguments:
        if isinstance(arg, data.Data):
            datatypes.append(arg.dtype)
            operand_types.append(arg.dtype.type)
        elif isinstance(arg, (Number, np.bool_)):
            datatypes.append(dtypes.dtype_to_typeclass(type(arg)))
            operand_types.append(arg)
        elif symbolic.issymbolic(arg):
            datatypes.append(sym_type(arg))
            operand_types.append(sym_type(arg).type)
        elif isinstance(arg, dtypes.typeclass):
            datatypes.append(arg)
            operand_types.append(arg.type)
        else:
            raise TypeError(f"Type {type(arg)} of argument {arg} is not supported")

    complex_types = {dtypes.complex64, dtypes.complex128, np.complex64, np.complex128}
    float_types = {dtypes.float16, dtypes.float32, dtypes.float64, np.float16, np.float32, np.float64}

    coarse_types = []
    for dtype in datatypes:
        if dtype in complex_types:
            coarse_types.append(3)  # complex
        elif dtype in float_types:
            coarse_types.append(2)  # float
        else:
            coarse_types.append(1)  # integer, bool

    casting = [None] * len(arguments)

    if len(arguments) == 1:  # Unary operators
        if not operator:
            restype = datatypes[0]
        elif operator == "Abs" and coarse_types[0] == 3:
            restype = eval(f"dtypes.float{4 * datatypes[0].bytes}")
        elif (
            operator in ("Fabs", "Cbrt", "Angles", "SignBit", "Spacing", "Modf", "Floor", "Ceil", "Trunc")
            and coarse_types[0] == 3
        ):
            raise InvalidOperandTypes(f"ufunc '{operator}' not supported for complex input")
        elif (
            operator in ("Fabs", "Rint", "Exp", "Log", "Sqrt", "Cbrt", "Trigonometric", "Angles", "Spacing", "Modf")
            and coarse_types[0] < 2
        ):
            restype = _floating_type(datatypes[0])
            casting[0] = _computation_type(restype)
        elif operator in ("Frexp"):
            if coarse_types[0] == 3:
                raise InvalidOperandTypes(f"ufunc '{operator}' not supported for complex input")
            restype = [None, dtypes.int32]
            if coarse_types[0] < 2:
                restype[0] = _floating_type(datatypes[0])
                casting[0] = _computation_type(restype[0])
            else:
                restype[0] = datatypes[0]
        elif _is_op_bitwise(operator) and coarse_types[0] > 1:
            raise InvalidOperandTypes(f"unsupported operand type for {operator}: '{datatypes[0]}'")
        elif _is_op_boolean(operator):
            restype = dtypes.bool_
            if operator in ("SignBit", "FpBoolean") and coarse_types[0] < 2:
                casting[0] = cast_str(dtypes.float64)
        else:
            restype = datatypes[0]

    elif len(arguments) == 2:  # Binary operators
        type1 = coarse_types[0]
        type2 = coarse_types[1]
        dtype1 = datatypes[0]
        dtype2 = datatypes[1]
        is_integer = max(type1, type2) < 2
        left_cast = None
        right_cast = None

        if _is_op_boolean(operator):
            restype = dtypes.bool_

        elif operator != "Ldexp":
            if operator in ("Heaviside", "Arctan2", "Hypot") and max(type1, type2) == 3:
                raise InvalidOperandTypes(f"ufunc '{operator}' not supported for complex input")
            if operator in ("CopySign", "NextAfter") and max(type1, type2) > 2:
                raise InvalidOperandTypes(f"unsupported operand type(s) for {operator}: '{dtype1}' and '{dtype2}'")
            if (_is_op_bitwise(operator) or operator in ("Gcd", "Lcm")) and not is_integer:
                raise InvalidOperandTypes(f"unsupported operand type(s) for {operator}: '{dtype1}' and '{dtype2}'")

            restype = np_result_type(operand_types)
            if operator == "FloatPow":
                restype = dtypes.complex128 if max(type1, type2) == 3 else dtypes.float64
            elif operator == "Div" and is_integer:
                restype = dtypes.float64
            elif operator in ("Heaviside", "Arctan2", "Hypot", "CopySign", "NextAfter", "LogAddExp") and is_integer:
                restype = _floating_type(max(dtype1, dtype2, key=lambda dtype: dtype.bytes))
            elif operator in ("FloorDiv", "Mod", "Pow", "LShift", "RShift", *MODULO_CALLS) and restype == dtypes.bool_:
                restype = dtypes.int8
            if restype in (dtypes.bool_, dtypes.int8) and not _is_op_bitwise_logic(operator):
                if all(type(argument) is bool for argument in arguments):  # Integers in Python, unlike NumPy booleans
                    restype = dtypes.int64

            exponent = arguments[1] if operator == "Pow" and is_integer else None
            if exponent is not None:
                if nonnegative_exponent is None:
                    nonnegative_exponent = _is_nonnegative(exponent)
                if not nonnegative_exponent:
                    restype = dtypes.float64

            if dtype1 != restype:
                left_cast = _computation_type(restype)
            if dtype2 != restype:
                right_cast = _computation_type(restype)
            if exponent is not None and restype != dtypes.float64:
                # The runtime computes a power with an unsigned exponent in the type of the base
                right_cast = None if isinstance(exponent, Number) else cast_str(dtypes.uint32)
                if isinstance(arguments[0], Number):
                    left_cast = cast_str(restype)  # Literals of a tasklet have another type in C++

        else:  # Ldexp
            if max(type1, type2) > 2 or type2 > 1:
                raise InvalidOperandTypes(f"unsupported operand type(s) for {operator}: '{dtype1}' and '{dtype2}'")
            if type1 < 2:
                restype = _floating_type(dtype1)
                left_cast = _computation_type(restype)
            else:
                restype = dtype1
            if dtype2 != dtypes.int32:
                right_cast = cast_str(dtypes.int32)
                if not np.can_cast(dtype2.type, np.int32):
                    warnings.warn(
                        f"Second input to {operator} is of type {dtype2}, which cannot be safely cast to {dtypes.int32}"
                    )

        casting = [left_cast, right_cast]

    else:  # Operators with 3 or more arguments
        restype = np_result_type(operand_types)
        casting = [cast_str(restype) if dtype != restype else None for dtype in datatypes]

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
    arguments = [left_arr, right_arr]
    tasklet_args = ["__in1", "__in2"]
    restype, casting = result_type(arguments, operator)
    left_cast = casting[0]
    right_cast = casting[1]

    if left_cast is not None:
        tasklet_args[0] = "{}(__in1)".format(str(left_cast).replace("::", "."))
    if right_cast is not None:
        tasklet_args[1] = "{}(__in2)".format(str(right_cast).replace("::", "."))

    left_shape = left_arr.shape
    right_shape = right_arr.shape

    (out_shape, all_idx_dict, out_idx, left_idx, right_idx) = broadcast_together(left_shape, right_shape)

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

    return out_operand


def constant_code(value) -> str:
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
        tasklet_args = ["__in1", f"({constant_code(right_operand)})"]
    else:
        left_arr = None
        left_type = dtypes.dtype_to_typeclass(type(left_operand))
        left_shape = [1]
        right_arr = sdfg.arrays[right_operand]
        right_type = right_arr.dtype
        right_shape = right_arr.shape
        storage = right_arr.storage
        arguments = [left_operand, right_arr]
        tasklet_args = [f"({constant_code(left_operand)})", "__in2"]

    restype, casting = result_type(arguments, operator)
    left_cast = casting[0]
    right_cast = casting[1]

    if left_cast is not None:
        tasklet_args[0] = "{c}({o})".format(c=str(left_cast).replace("::", "."), o=tasklet_args[0])
    if right_cast is not None:
        tasklet_args[1] = "{c}({o})".format(c=str(right_cast).replace("::", "."), o=tasklet_args[1])

    (out_shape, all_idx_dict, out_idx, left_idx, right_idx) = broadcast_together(left_shape, right_shape)

    out_operand, out_arr = visitor.add_temp_transient(out_shape, restype, storage)

    if list(out_shape) == [1]:
        if left_arr:
            inp_conn = {"__in1"}
            n1 = state.add_read(left_operand)
        else:
            inp_conn = {"__in2"}
            n2 = state.add_read(right_operand)
        tasklet = state.add_tasklet(
            f"_{operator}_", inp_conn, {"__out"}, binop_tasklet_code(tasklet_args[0], opcode, tasklet_args[1])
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

    return out_operand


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
        right_type = sym_type(right_operand)
        right_shape = [1]
        arguments = [left_arr, right_operand]
        tasklet_args = ["__in1", f"({astutils.unparse(right_operand)})"]
    else:
        left_arr = None
        left_type = sym_type(left_operand)
        left_shape = [1]
        right_arr = sdfg.arrays[right_operand]
        right_type = right_arr.dtype
        right_shape = right_arr.shape
        storage = right_arr.storage
        arguments = [left_operand, right_arr]
        tasklet_args = [f"({astutils.unparse(left_operand)})", "__in2"]

    restype, casting = result_type(arguments, operator)
    left_cast = casting[0]
    right_cast = casting[1]

    if left_cast is not None:
        tasklet_args[0] = "{c}({o})".format(c=str(left_cast).replace("::", "."), o=tasklet_args[0])
    if right_cast is not None:
        tasklet_args[1] = "{c}({o})".format(c=str(right_cast).replace("::", "."), o=tasklet_args[1])

    (out_shape, all_idx_dict, out_idx, left_idx, right_idx) = broadcast_together(left_shape, right_shape)

    out_operand, out_arr = visitor.add_temp_transient(out_shape, restype, storage)

    if list(out_shape) == [1]:
        if left_arr:
            inp_conn = {"__in1"}
            n1 = state.add_read(left_operand)
        else:
            inp_conn = {"__in2"}
            n2 = state.add_read(right_operand)
        tasklet = state.add_tasklet(
            f"_{operator}_", inp_conn, {"__out"}, binop_tasklet_code(tasklet_args[0], opcode, tasklet_args[1])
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

    return out_operand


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
    arguments = [left_scal, right_scal]
    tasklet_args = ["__in1", "__in2"]
    restype, casting = result_type(arguments, operator)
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

    return out_operand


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

    if left_operand in sdfg.arrays:
        left_scal = sdfg.arrays[left_operand]
        storage = left_scal.storage
        right_scal = None
        arguments = [left_scal, right_operand]
        tasklet_args = ["__in1", f"({constant_code(right_operand)})"]
    else:
        left_scal = None
        right_scal = sdfg.arrays[right_operand]
        storage = right_scal.storage
        arguments = [left_operand, right_scal]
        tasklet_args = [f"({constant_code(left_operand)})", "__in2"]

    restype, casting = result_type(arguments, operator)
    left_cast = casting[0]
    right_cast = casting[1]

    if left_cast is not None:
        tasklet_args[0] = "{c}({o})".format(c=str(left_cast).replace("::", "."), o=tasklet_args[0])
    if right_cast is not None:
        tasklet_args[1] = "{c}({o})".format(c=str(right_cast).replace("::", "."), o=tasklet_args[1])

    out_operand = visitor.get_target_name()
    out_operand, out_scal = sdfg.add_scalar(out_operand, restype, transient=True, storage=storage, find_new_name=True)

    if left_scal:
        inp_conn = {"__in1"}
        n1 = state.add_read(left_operand)
    else:
        inp_conn = {"__in2"}
        n2 = state.add_read(right_operand)
    tasklet = state.add_tasklet(
        f"_{operator}_", inp_conn, {"__out"}, binop_tasklet_code(tasklet_args[0], opcode, tasklet_args[1])
    )
    n3 = state.add_write(out_operand)
    if left_scal:
        state.add_edge(n1, None, tasklet, "__in1", Memlet.from_array(left_operand, left_scal))
    else:
        state.add_edge(n2, None, tasklet, "__in2", Memlet.from_array(right_operand, right_scal))
    state.add_edge(tasklet, "__out", n3, None, Memlet.from_array(out_operand, out_scal))

    return out_operand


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

    if left_operand in sdfg.arrays:
        left_scal = sdfg.arrays[left_operand]
        left_type = left_scal.dtype
        storage = left_scal.storage
        right_scal = None
        right_type = sym_type(right_operand)
        arguments = [left_scal, right_operand]
        tasklet_args = ["__in1", f"({astutils.unparse(right_operand)})"]
    else:
        left_scal = None
        left_type = sym_type(left_operand)
        right_scal = sdfg.arrays[right_operand]
        right_type = right_scal.dtype
        storage = right_scal.storage
        arguments = [left_operand, right_scal]
        tasklet_args = [f"({astutils.unparse(left_operand)})", "__in2"]

    restype, casting = result_type(arguments, operator)
    left_cast = casting[0]
    right_cast = casting[1]

    if left_cast is not None:
        tasklet_args[0] = "{c}({o})".format(c=str(left_cast).replace("::", "."), o=tasklet_args[0])
    if right_cast is not None:
        tasklet_args[1] = "{c}({o})".format(c=str(right_cast).replace("::", "."), o=tasklet_args[1])

    out_operand = visitor.get_target_name()
    out_operand, out_scal = sdfg.add_scalar(out_operand, restype, transient=True, storage=storage, find_new_name=True)

    if left_scal:
        inp_conn = {"__in1"}
        n1 = state.add_read(left_operand)
    else:
        inp_conn = {"__in2"}
        n2 = state.add_read(right_operand)
    tasklet = state.add_tasklet(
        f"_{operator}_", inp_conn, {"__out"}, binop_tasklet_code(tasklet_args[0], opcode, tasklet_args[1])
    )
    n3 = state.add_write(out_operand)
    if left_scal:
        state.add_edge(n1, None, tasklet, "__in1", Memlet.from_array(left_operand, left_scal))
    else:
        state.add_edge(n2, None, tasklet, "__in2", Memlet.from_array(right_operand, right_scal))
    state.add_edge(tasklet, "__out", n3, None, Memlet.from_array(out_operand, out_scal))

    return out_operand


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
    # Binary ops
    "//": symbolic.py_floor,
    # Bitwise ops (the variants that print as the operators, as parsed from strings)
    "<<": symbolic._SERIALIZED_OPERATOR_FUNCTIONS["__left_shift"],
    ">>": symbolic._SERIALIZED_OPERATOR_FUNCTIONS["__right_shift"],
    "&": symbolic._SERIALIZED_OPERATOR_FUNCTIONS["__bitwise_and"],
    "|": symbolic._SERIALIZED_OPERATOR_FUNCTIONS["__bitwise_or"],
    "^": symbolic._SERIALIZED_OPERATOR_FUNCTIONS["__bitwise_xor"],
    "~": symbolic._SERIALIZED_OPERATOR_FUNCTIONS["__bitwise_invert"],
}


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

    _, casting = result_type([left_operand, right_operand], operator)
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
    return eval(expr, vars)


def _makebinop(op, opcode):

    @oprepo.replaces_operator("Array", op, otherclass="Array")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_array_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("Array", op, otherclass="View")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_array_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("Array", op, otherclass="Scalar")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_array_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("Array", op, otherclass="NumConstant")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("Array", op, otherclass="BoolConstant")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("Array", op, otherclass="symbol")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_sym_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("View", op, otherclass="View")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_array_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("View", op, otherclass="Array")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_array_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("View", op, otherclass="Scalar")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_array_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("View", op, otherclass="NumConstant")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("View", op, otherclass="BoolConstant")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("View", op, otherclass="symbol")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_sym_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("Scalar", op, otherclass="Array")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_array_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("Scalar", op, otherclass="View")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_array_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("Scalar", op, otherclass="Scalar")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _scalar_scalar_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("Scalar", op, otherclass="NumConstant")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _scalar_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("Scalar", op, otherclass="BoolConstant")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _scalar_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("Scalar", op, otherclass="symbol")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _scalar_sym_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("NumConstant", op, otherclass="Array")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("NumConstant", op, otherclass="View")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("NumConstant", op, otherclass="Scalar")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _scalar_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("NumConstant", op, otherclass="NumConstant")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _const_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("NumConstant", op, otherclass="BoolConstant")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _const_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("NumConstant", op, otherclass="symbol")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _const_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("BoolConstant", op, otherclass="Array")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("BoolConstant", op, otherclass="View")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("BoolConstant", op, otherclass="Scalar")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _scalar_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("BoolConstant", op, otherclass="NumConstant")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _const_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("BoolConstant", op, otherclass="BoolConstant")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _const_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("BoolConstant", op, otherclass="symbol")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _const_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("symbol", op, otherclass="Array")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_sym_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("symbol", op, otherclass="View")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _array_sym_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("symbol", op, otherclass="Scalar")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _scalar_sym_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("symbol", op, otherclass="NumConstant")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _const_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("symbol", op, otherclass="BoolConstant")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _const_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    @oprepo.replaces_operator("symbol", op, otherclass="symbol")
    @oprepo.elementwise_operator
    def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: str):
        return _const_const_binop(visitor, sdfg, state, op1, op2, op, opcode)

    for sequence, array in itertools.product(("ListLiteral", "TupleLiteral"), ("Array", "View")):

        @oprepo.replaces_operator(array, op, otherclass=sequence)
        @oprepo.elementwise_operator
        def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: str, op2: ListLiteral | TupleLiteral):
            return _array_array_binop(
                visitor, sdfg, state, op1, _materialize_sequence_literal(visitor, sdfg, state, op2), op, opcode
            )

        @oprepo.replaces_operator(sequence, op, otherclass=array)
        @oprepo.elementwise_operator
        def _op(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, op1: ListLiteral | TupleLiteral, op2: str):
            return _array_array_binop(
                visitor, sdfg, state, _materialize_sequence_literal(visitor, sdfg, state, op1), op2, op, opcode
            )


def _makeboolop(op: str, method: str):

    @oprepo.replaces_operator("StringLiteral", op, otherclass="StringLiteral")
    @oprepo.elementwise_operator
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
        operands = [
            sdfg.arrays.get(operand, operand) if isinstance(operand, str) else operand for operand in (left, right)
        ]
        func = oprepo.Replacements.getop(*oprepo.operator_lookup_arguments(name, operands))
        if func is None:
            raise SyntaxError(f"{name} is not defined for operands {left} and {right}")
        return func(pv, sdfg, state, left, right)


for name in MODULO_CALLS:
    _makebinop(name, name)
    make_modulo_call(name)
