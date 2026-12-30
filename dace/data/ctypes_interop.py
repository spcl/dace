# Copyright 2019-2025 ETH Zurich and the DaCe authors. All rights reserved.
"""
Ctypes interoperability for data descriptors.

This module contains functions for converting data descriptors to ctypes.
"""

import ctypes
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import sympy as sp

from dace import config, dtypes, symbolic

if TYPE_CHECKING:
    from dace.data import Data


def make_ctypes_argument(
    arg: Any,
    argtype: "Data",
    name: str | None = None,
    allow_views: bool | None = None,
    symbols: dict[str, Any] | None = None,
    callback_retval_references: list[Any] | None = None,
    argument_to_pyobject: dict[Any, Any] | None = None,
    callback_errors: list[BaseException] | None = None,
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
    :param callback_errors: A list that receives the exception that a callback raises, which the caller has to raise
                            when the SDFG call is complete. If not given, such exceptions are only printed.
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
    # Callbacks receive the array itself, whose elements can be anything. Return values are pointers to objects
    is_object = isinstance(argtype, Scalar) and isinstance(argtype.dtype, dtypes.pyobject) and "__return" not in a
    is_array = dtypes.is_array(arg) and not is_object
    is_ndarray = isinstance(arg, np.ndarray)
    is_dtArray = isinstance(argtype, Array)
    if not is_array and is_dtArray:
        if isinstance(arg, (list, tuple)):
            print(f'WARNING: Casting {type(arg).__name__} argument "{a}" to ndarray')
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
            print(f'WARNING: Passing {arg.dtype} array argument "{a}" to a {argtype.dtype.type.__name__} array')
    elif is_dtArray and is_ndarray and arg.base is not None and not "__return" in a and no_view_arguments:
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
        and not isinstance(argtype.dtype, (dtypes.callback, dtypes.pyobject))
        and not isinstance(arg, (argtype.dtype.type, sp.Basic))
        and not (isinstance(arg, symbolic.symbol) and arg.dtype == argtype.dtype)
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

    # Call a wrapper function to make NumPy arrays from pointers.
    if isinstance(argtype.dtype, dtypes.callback):
        result = argtype.dtype.get_trampoline(
            result, symbols or {}, callback_retval_references, argument_to_pyobject, callback_errors
        )
    # List to array
    elif isinstance(result, (list, tuple)) and isinstance(argtype, Array):
        result = np.array(result, dtype=argtype.dtype.type)
    # Null pointer
    elif result is None and isinstance(argtype, Array):
        result = ctypes.c_void_p(0)

    # Retain only the element datatype for upcoming checks and casts
    actype = argtype.dtype.as_ctypes()

    try:
        if dtypes.is_array(result) and not is_object:  # `c_void_p` is subclass of `ctypes._SimpleCData`.
            array = result
            result = ctypes.c_void_p(dtypes.array_interface_ptr(array, argtype.storage))
            if array is not arg:
                result.array = array  # The argument has to keep the memory of the converted list
        elif not isinstance(result, (ctypes._SimpleCData, ctypes._Pointer)):
            result = actype(result)
        else:
            pass
    except TypeError as ex:
        raise TypeError(f'Invalid type for scalar argument "{a}": {ex}')

    # Map the ctypes argument back to the original Python object. Handles of objects refer to the object themselves
    if argument_to_pyobject is not None and not isinstance(result, ctypes.py_object):
        try:
            addr = result.value
        except AttributeError:
            addr = ctypes.addressof(result)
        argument_to_pyobject[addr] = (arg, argtype)

    return result
