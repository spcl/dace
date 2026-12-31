# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Ctypes interoperability for data descriptors.

This module contains functions for converting data descriptors to ctypes.
"""

import ctypes
import warnings
from typing import TYPE_CHECKING, Any

import ml_dtypes
import numpy as np
import sympy as sp

from dace import config, dtypes, symbolic

if TYPE_CHECKING:
    from dace.data import Data


class ComplexFloat(ctypes.Structure):
    _fields_ = [("real", ctypes.c_float), ("imag", ctypes.c_float)]


class ComplexDouble(ctypes.Structure):
    _fields_ = [("real", ctypes.c_double), ("imag", ctypes.c_double)]


# A complex number is passed by value in floating-point registers, as a struct of its two parts is
COMPLEX_CTYPES = {np.complex64: ComplexFloat, np.complex128: ComplexDouble}
# Scalars that their ctypes type takes as raw bytes, not as a number
RAW_SCALAR_TYPES = (np.float16, ml_dtypes.bfloat16, ml_dtypes.float8_e4m3fn, ml_dtypes.float8_e5m2, *COMPLEX_CTYPES)


def _owns_its_buffer_through_a_proxy(arg: np.ndarray, argtype: "Data") -> bool:
    """Whether ``arg`` is the sole occupant of the buffer it reports as its base, laid out the way
    ``argtype`` declares.

    Reporting a base is not the same thing as being a view DaCe cannot analyze. numpy 2.4 rebuilds
    a pickled array on top of a shared buffer, so every array that crossed a process boundary --
    every argument to a test's isolated child, for one -- reports one while covering that buffer
    whole, in the declared stride pattern, exactly as an owning array would. A sub-array or a
    transpose fails one of the two: it is smaller than what it looks into, or its strides are not
    the descriptor's.

    Conservative on anything it cannot settle -- a symbolic stride, a base with no buffer to size
    -- so the ownership test keeps its answer wherever the layout is not concrete.
    """
    try:
        # ``memoryview``, not ``.nbytes``: the base is an ndarray on numpy 2.4 and a bytes object
        # on 2.2, and only the buffer protocol sizes both.
        if arg.nbytes != memoryview(arg.base).nbytes:
            return False
        return all(int(declared) == stride // arg.itemsize for declared, stride in zip(argtype.strides, arg.strides))
    except (TypeError, ValueError, AttributeError):
        return False


def contradicts_packed_order(arg: np.ndarray, argtype: "Data") -> bool:
    """Whether ``arg`` is packed in the other memory order than the packed order ``argtype`` declares.

    The call hands the SDFG only the data pointer, and the SDFG walks it with the DESCRIPTOR's
    strides. A Fortran-ordered array bound to a C-strided descriptor is therefore read transposed,
    and ``np.asfortranarray`` or ``np.copy`` of a transposed view both own their buffer, so the view
    check does not see them. Only the two packed orders are compared: the array flags and the
    descriptor's cached packed strides settle that without evaluating a symbol.
    """
    if arg.ndim != len(argtype.shape):
        return False
    # A C array of shape (5, n) bound to a Fortran-strided (n, 5) descriptor is the same memory, the
    # usual Fortran-interop spelling: only an array of the descriptor's own shape is read transposed.
    # A concrete extent that differs says the caller already transposed the shape.
    if any(
        not symbolic.issymbolic(declared) and int(declared) != extent
        for extent, declared in zip(arg.shape, argtype.shape)
    ):
        return False
    only_fortran = arg.flags.f_contiguous and not arg.flags.c_contiguous
    only_c = arg.flags.c_contiguous and not arg.flags.f_contiguous
    if only_fortran:
        return argtype.is_packed_c_strides() and not argtype.is_packed_fortran_strides()
    if only_c:
        return argtype.is_packed_fortran_strides() and not argtype.is_packed_c_strides()
    return False


def make_ctypes_argument(
    arg: Any,
    argtype: "Data",
    name: str | None = None,
    allow_views: bool | None = None,
    symbols: dict[str, Any] | None = None,
    callback_retval_references: list[Any] | None = None,
    argument_to_pyobject: dict[Any, Any] | None = None,
) -> Any:
    """
    Converts a given argument to the expected ``ctypes`` type for passing to compiled SDFG functions.

    :param arg: The argument to convert.
    :param argtype: The expected data descriptor type of the argument.
    :param name: The name of the argument (for error messages).
    :param allow_views: Whether to allow views and references as input. If False, raises an error if a view or
                        reference is passed. If None (default), uses the global configuration setting
                        ``compiler.allow_view_arguments``.
    :param symbols: An optional symbol mapping between symbol names and their values. Used for evaluating symbolic
                    sizes in callback arguments.
    :param callback_retval_references: A list to store references to callback return values (to avoid garbage
                                       collection of said return values). This object must be kept alive until the
                                       SDFG call is complete.
    :param argument_to_pyobject: A dictionary to map ctypes arguments back to their original Python objects.
                                 If given, this function will update the dictionary with the mapping for the current argument.
    :return: The argument converted to the appropriate ctypes type.
    """
    # Import here to avoid circular imports
    from dace.data.core import Array, ContainerArray, Scalar, Structure

    if allow_views is None:
        no_view_arguments = not config.Config.get_bool("compiler", "allow_view_arguments")
    else:
        no_view_arguments = not allow_views
    a = name or "<unknown>"

    result = arg
    is_array = dtypes.is_array(arg)
    is_ndarray = isinstance(arg, np.ndarray)
    is_dtArray = isinstance(argtype, Array)
    if not is_array and is_dtArray:
        if isinstance(arg, list):
            print(f'WARNING: Casting list argument "{a}" to ndarray')
        elif arg is None:
            if argtype.optional is False:  # If array cannot be None
                raise TypeError(f'Passing a None value to a non-optional array in argument "{a}"')
            # Otherwise, None values are passed as null pointers below
        elif isinstance(arg, ctypes._Pointer):
            pass
        elif isinstance(arg, str):
            # Cast to bytes
            result = ctypes.c_char_p(arg.encode("utf-8"))
        else:
            raise TypeError(f'Passing an object (type {type(arg).__name__}) to an array in argument "{a}"')
    elif is_array and not is_dtArray:
        # GPU scalars and return values are pointers, so this is fine
        if argtype.storage != dtypes.StorageType.GPU_Global and not a.startswith("__return"):
            if isinstance(argtype, Scalar) and getattr(arg, "ndim", None) == 0 and hasattr(arg, "item"):
                result = argtype.dtype.type(arg.item())
            else:
                raise TypeError(f'Passing an array to a scalar (type {argtype.dtype.ctype}) in argument "{a}"')
    elif (
        is_dtArray
        and is_ndarray
        and not isinstance(argtype, ContainerArray)
        and argtype.dtype.as_numpy_dtype() != arg.dtype
    ):
        # Make exception for vector types
        if isinstance(argtype.dtype, dtypes.vector) and argtype.dtype.vtype.as_numpy_dtype() == arg.dtype:
            pass
        else:
            raise TypeError(f'Passing {arg.dtype} array argument "{a}" to a {argtype.dtype.type.__name__} array')
    elif (
        is_dtArray
        and is_ndarray
        and arg.base is not None
        and not "__return" in a
        and no_view_arguments
        and not _owns_its_buffer_through_a_proxy(arg, argtype)
    ):
        raise TypeError(
            f'Passing a numpy view (e.g., sub-array or "A.T") "{a}" to DaCe '
            "programs is not allowed in order to retain analyzability. "
            'Please make a copy with "numpy.copy(...)". If you know what '
            "you are doing, you can override this error in the "
            "configuration by setting compiler.allow_view_arguments "
            "to True."
        )
    elif (
        not isinstance(argtype, (Array, Structure))
        and not isinstance(argtype.dtype, dtypes.callback)
        and not isinstance(arg, (argtype.dtype.type, sp.Basic))
    ):
        is_int = isinstance(arg, int)
        if is_int and argtype.dtype.type == np.int64:
            pass
        elif is_int and argtype.dtype.type == np.int32 and abs(arg) <= (1 << 31) - 1:
            pass
        elif is_int and argtype.dtype.type == np.uint32 and arg >= 0 and arg <= (1 << 32) - 1:
            pass
        elif isinstance(arg, float) and argtype.dtype.type == np.float64:
            pass
        elif isinstance(arg, bool) and argtype.dtype.type == np.bool_:
            pass
        elif (isinstance(arg, str) or arg is None) and argtype.dtype == dtypes.string:
            if arg is None:
                result = ctypes.c_char_p(None)
            else:
                # Cast to bytes
                result = ctypes.c_char_p(arg.encode("utf-8"))
        else:
            warnings.warn(f'Casting scalar argument "{a}" from {type(arg).__name__} to {argtype.dtype.type}')
            result = argtype.dtype.type(arg)

    if is_dtArray and is_ndarray and contradicts_packed_order(arg, argtype):
        order = "Fortran" if arg.flags.f_contiguous else "C"
        raise TypeError(
            f'Passing a {order}-ordered array to argument "{a}", whose descriptor declares the '
            f"other memory order (strides {tuple(argtype.strides)}): the SDFG would read it "
            'with the wrong strides. Convert it with "numpy.ascontiguousarray(...)" or '
            '"numpy.asfortranarray(...)" to match the descriptor.'
        )

    # Call a wrapper function to make NumPy arrays from pointers.
    if isinstance(argtype.dtype, dtypes.callback):
        result = argtype.dtype.get_trampoline(result, symbols or {}, callback_retval_references, argument_to_pyobject)
    # List to array
    elif isinstance(result, list) and isinstance(argtype, Array):
        result = np.array(result, dtype=argtype.dtype.type)
    # Null pointer
    elif result is None and isinstance(argtype, Array):
        result = ctypes.c_void_p(0)

    # Retain only the element datatype for upcoming checks and casts
    actype = argtype.dtype.as_ctypes()

    try:
        if dtypes.is_array(result):  # `c_void_p` is subclass of `ctypes._SimpleCData`.
            result = ctypes.c_void_p(dtypes.array_interface_ptr(result, argtype.storage))
        elif not isinstance(result, (ctypes._SimpleCData, ctypes._Pointer)):
            if argtype.dtype.type in RAW_SCALAR_TYPES:
                raw = np.asarray(result, dtype=argtype.dtype.type).tobytes()
                result = COMPLEX_CTYPES.get(argtype.dtype.type, actype).from_buffer_copy(raw)
            else:
                result = actype(result)
        else:
            pass
    except TypeError as ex:
        raise TypeError(f'Invalid type for scalar argument "{a}": {ex}')

    # Map the ctypes argument back to the original Python object
    if argument_to_pyobject is not None:
        try:
            addr = result.value
        except AttributeError:
            addr = ctypes.addressof(result)
        argument_to_pyobject[addr] = (arg, argtype)

    return result
