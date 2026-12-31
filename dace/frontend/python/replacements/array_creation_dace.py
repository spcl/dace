# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Contains definitions of new data containers (arrays, locals, streams) as per DaCe's API, as well as several
array creation functions for NumPy that reuse the same functionality.
"""

from collections.abc import Mapping
from copy import deepcopy as dcpy
from numbers import Integral
from typing import Any

import numpy as np
import sympy

from dace import SDFG, Memlet, SDFGState, data, dtypes, symbolic
from dace.frontend.common import op_repository as oprepo
from dace.frontend.python.common import DaceSyntaxError, StringLiteral
from dace.frontend.python.replacements.utils import ProgramVisitor, Shape, Size, sym_type


def infer_array_creation_descriptor(
    obj: Any,
    *,
    dtype: dtypes.typeclass = None,
    copy: bool = True,
    order: StringLiteral = StringLiteral("K"),
    subok: bool = False,
    ndmin: int = 0,
    like: Any = None,
) -> data.Data | None:
    if like is not None:
        return None

    if dtype is not None and not isinstance(dtype, dtypes.typeclass):
        try:
            dtype = dtypes.typeclass(dtype)
        except TypeError:
            return None

    if isinstance(obj, data.Data):
        descriptor = dcpy(obj)
        if dtype is not None:
            descriptor.dtype = dtype

        shape = list(getattr(descriptor, "shape", ()))
        if isinstance(descriptor, data.Scalar):
            if ndmin <= 0:
                descriptor.transient = True
                return descriptor
            return data.Array(descriptor.dtype, [1] * ndmin, transient=True)

        if len(shape) < ndmin and hasattr(descriptor, "set_shape"):
            descriptor.set_shape([1] * (ndmin - len(shape)) + shape)
        descriptor.transient = True
        return descriptor

    try:
        if dtype is None:
            arr = np.array(obj, copy=copy, order=str(order), subok=subok, ndmin=ndmin)
        else:
            arr = np.array(obj, dtype.as_numpy_dtype(), copy=copy, order=str(order), subok=subok, ndmin=ndmin)
    except Exception:
        return None

    try:
        descriptor = data.create_datadescriptor(arr)
    except TypeError:
        scalar_dtype = dtypes.typeclass(np.asarray(arr).dtype.type)
        if getattr(arr, "shape", tuple()) == tuple():
            descriptor = data.Scalar(scalar_dtype, transient=True)
        else:
            return None
    descriptor.transient = True
    return descriptor


def _dynamic_literal_scalar_dtype(
    obj: Any, arrays: Mapping[str, data.Data], symbols: Mapping[str, Any]
) -> dtypes.typeclass | None:
    if isinstance(obj, np.generic):
        return dtypes.typeclass(obj.dtype.type)
    if isinstance(obj, bool):
        return dtypes.bool
    if isinstance(obj, (int, float, complex)):
        return dtypes.typeclass(type(obj))
    if symbolic.issymbolic(obj):
        return sym_type(obj)
    if isinstance(obj, str):
        if obj in arrays:
            desc = arrays[obj]
            if isinstance(desc, data.Scalar):
                return desc.dtype
            if isinstance(desc, data.Array) and tuple(desc.shape) == (1,):
                return desc.dtype
            return None
        if obj in symbols:
            return symbols[obj]
        try:
            parsed = symbolic.pystr_to_symbolic(obj)
        except Exception:
            return None
        if symbolic.issymbolic(parsed):
            return sym_type(parsed)
    return None


def _infer_dynamic_literal_shape_dtype(
    obj: Any, arrays: Mapping[str, data.Data], symbols: Mapping[str, Any]
) -> tuple[tuple[int, ...], dtypes.typeclass] | None:
    if isinstance(obj, (list, tuple)):
        child_shapes: list[tuple[int, ...]] = []
        child_dtype: dtypes.typeclass | None = None
        for element in obj:
            shape_dtype = _infer_dynamic_literal_shape_dtype(element, arrays, symbols)
            if shape_dtype is None:
                return None
            element_shape, element_dtype = shape_dtype
            child_shapes.append(element_shape)
            child_dtype = element_dtype if child_dtype is None else dtypes.result_type_of(child_dtype, element_dtype)

        if not child_shapes:
            return ((0,), dtypes.float64)

        first_shape = child_shapes[0]
        if any(shape != first_shape for shape in child_shapes[1:]):
            return None
        return ((len(obj),) + first_shape, child_dtype)

    dtype = _dynamic_literal_scalar_dtype(obj, arrays, symbols)
    if dtype is None:
        return None
    return (tuple(), dtype)


def infer_dynamic_literal_descriptor(
    obj: Any,
    arrays: Mapping[str, data.Data],
    symbols: Mapping[str, Any] | None = None,
    *,
    dtype: dtypes.typeclass = None,
    ndmin: int = 0,
) -> data.Array | None:
    """
    The descriptor of an array literal whose ELEMENTS are runtime values
    (``numpy.array([A[0], B[i]])``), whose shape and dtype therefore come from
    the elements' own descriptors rather than from evaluating the literal.

    :param arrays: Data descriptors by container name. Data operands reach
        both the replacement (from an SDFG) and the descriptor-inference hook
        (from the caller's input descriptors) as container NAMES, so this is
        the only lookup either needs.
    :param symbols: Symbol types by name, when available.
    """
    if dtype is not None and not isinstance(dtype, dtypes.typeclass):
        # The caller may pass a NumPy type (``numpy.array(..., dtype=np.float64)``)
        try:
            dtype = dtypes.typeclass(dtype)
        except TypeError:
            return None
    shape_dtype = _infer_dynamic_literal_shape_dtype(obj, arrays, symbols or {})
    if shape_dtype is None:
        return None

    shape, inferred_dtype = shape_dtype
    result_dtype = dtype or inferred_dtype
    if result_dtype is None:
        return None

    out_shape = list(shape)
    if len(out_shape) < ndmin:
        out_shape = [1] * (ndmin - len(out_shape)) + out_shape
    return data.Array(result_dtype, out_shape, transient=True)


def populate_dynamic_literal_array(state: SDFGState, sdfg: SDFG, outname: str, obj: Any) -> None:
    outdesc = sdfg.arrays[outname]
    constant_array = _entire_constant_literal_array(obj, outdesc)
    if constant_array is not None:
        const_name = sdfg.find_new_constant(f"{outname}_literal")
        sdfg.add_constant(const_name, constant_array)
        sdfg.arrays[const_name] = sdfg.constants_prop[const_name][0]
        sdfg.arrays[const_name].transient = True
        read = state.add_read(const_name)
        write = state.add_write(outname)
        subset = ", ".join(f"0:{dim}" for dim in constant_array.shape)
        state.add_edge(read, None, write, None, Memlet.simple(const_name, subset, other_subset_str=subset))
        return

    write = state.add_write(outname)
    counter = 0

    def emit(value: Any, index: tuple[int, ...]) -> None:
        nonlocal counter
        if isinstance(value, (list, tuple)):
            for child_idx, child in enumerate(value):
                emit(child, index + (child_idx,))
            return

        tasklet_name = f"{outname}_literal_{counter}"
        counter += 1
        subset = ", ".join(str(i) for i in index)
        if isinstance(value, str) and value in sdfg.arrays:
            desc = sdfg.arrays[value]
            read = state.add_read(value)
            tasklet = state.add_tasklet(tasklet_name, {"__inp"}, {"__out"}, "__out = __inp")
            state.add_edge(read, None, tasklet, "__inp", Memlet.from_array(value, desc))
            state.add_edge(tasklet, "__out", write, None, Memlet.simple(outname, subset))
            return

        tasklet = state.add_tasklet(tasklet_name, set(), {"__out"}, f"__out = {_literal_code(value)}")
        state.add_edge(tasklet, "__out", write, None, Memlet.simple(outname, subset))

    emit(obj, tuple())


def _entire_constant_literal_array(obj: Any, outdesc: data.Array) -> np.ndarray | None:
    if not _is_entire_literal_constant(obj):
        return None
    npdtype = outdesc.dtype.as_numpy_dtype()
    result = np.array(obj, dtype=npdtype)
    if tuple(result.shape) != tuple(outdesc.shape):
        try:
            result = result.reshape(tuple(outdesc.shape))
        except ValueError:
            return None
    return result


def _is_entire_literal_constant(obj: Any) -> bool:
    if isinstance(obj, (list, tuple)):
        return all(_is_entire_literal_constant(v) for v in obj)
    return isinstance(obj, (np.generic, bool, int, float, complex))


def _literal_code(value: Any) -> str:
    if isinstance(value, np.generic):
        return repr(value.item())
    if isinstance(value, str):
        return value
    if symbolic.issymbolic(value):
        return symbolic.symstr(value)
    return repr(value)


def promote_size_scalars_in_shape(pv: ProgramVisitor, sdfg: SDFG, shape: Shape) -> Shape:
    """Reads each size-1 descriptor an extent names (``nt = Nt + 1; np.empty(nt)``) into a symbol.

    :return: The shape with those extents replaced by symbols.
    """
    resolved = [symbolic.pystr_to_symbolic(e) if isinstance(e, str) else e for e in shape]
    names = [
        n
        for n in symbolic.symlist(resolved)
        if n in sdfg.arrays and n not in sdfg.symbols and sdfg.arrays[n].total_size == 1
    ]
    if not names:
        return shape

    # sorted(): deterministic promotion states
    replacements = {symbolic.pystr_to_symbolic(n): pv.promote_scalar_to_symbol(n) for n in sorted(names)}
    return [e.subs(replacements) if isinstance(e, sympy.Basic) else e for e in resolved]


@oprepo.replaces("dace.define_local")
@oprepo.replaces("dace.ndarray")
def _define_local_ex(
    pv: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    shape: Shape,
    dtype: dtypes.typeclass,
    strides: Shape | None = None,
    storage: dtypes.StorageType = dtypes.StorageType.Default,
    lifetime: dtypes.AllocationLifetime = dtypes.AllocationLifetime.Automatic,
):
    """Defines a local array in a DaCe program."""
    if not isinstance(shape, (list, tuple)):
        shape = [shape]
    if strides is not None:
        if not isinstance(strides, (list, tuple)):
            strides = [strides]
        strides = [int(s) if isinstance(s, Integral) else s for s in strides]
    shape = promote_size_scalars_in_shape(pv, sdfg, shape)
    name = pv.get_target_name()
    name, _ = sdfg.add_transient(
        name, shape, dtype, strides=strides, storage=storage, lifetime=lifetime, find_new_name=True
    )
    return name


@oprepo.replaces("numpy.ndarray")
def _define_local(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, shape: Shape, dtype: dtypes.typeclass):
    """Defines a local array in a DaCe program."""
    return _define_local_ex(pv, sdfg, state, shape, dtype)


@oprepo.replaces("dace.define_local_scalar")
def _define_local_scalar(
    pv: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    dtype: dtypes.typeclass,
    storage: dtypes.StorageType = dtypes.StorageType.Default,
    lifetime: dtypes.AllocationLifetime = dtypes.AllocationLifetime.Automatic,
):
    """Defines a local scalar in a DaCe program."""
    name = pv.get_target_name()
    name, desc = sdfg.add_scalar(name, dtype, transient=True, storage=storage, lifetime=lifetime, find_new_name=True)
    pv.variables[name] = name
    return name


@oprepo.replaces("dace.define_local_structure")
def _define_local_structure(
    pv: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    dtype: data.Structure,
    storage: dtypes.StorageType = dtypes.StorageType.Default,
    lifetime: dtypes.AllocationLifetime = dtypes.AllocationLifetime.Automatic,
):
    """Defines a local structure in a DaCe program."""
    name = pv.get_target_name()
    desc = dcpy(dtype)
    desc.transient = True
    desc.storage = storage
    desc.lifetime = lifetime
    name = sdfg.add_datadesc(name, desc, find_new_name=True)
    pv.variables[name] = name
    return name


@oprepo.replaces("dace.define_stream")
def _define_stream(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, dtype: dtypes.typeclass, buffer_size: Size = 1):
    """Defines a local stream array in a DaCe program."""
    name = pv.get_target_name()
    name, _ = sdfg.add_stream(name, dtype, buffer_size=buffer_size, transient=True, find_new_name=True)
    return name


@oprepo.replaces("dace.define_streamarray")
@oprepo.replaces("dace.stream")
def _define_streamarray(
    pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, shape: Shape, dtype: dtypes.typeclass, buffer_size: Size = 1
):
    """Defines a local stream array in a DaCe program."""
    name = pv.get_target_name()
    name, _ = sdfg.add_stream(name, dtype, shape=shape, buffer_size=buffer_size, transient=True, find_new_name=True)
    return name


@oprepo.replaces("numpy.asarray")
def _asarray(
    pv: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    a: Any,
    dtype: dtypes.typeclass = None,
    order: StringLiteral = StringLiteral("K"),
    copy: bool | None = None,
    like: Any = None,
):
    """Returns the array itself, as in NumPy, unless its type or memory layout has to change."""
    order = StringLiteral("K") if order is None else order
    if isinstance(a, str) and not copy and like is None and isinstance(sdfg.arrays[a], data.Array):
        desc = sdfg.arrays[a]
        same_type = (
            dtype is None or (dtype if isinstance(dtype, dtypes.typeclass) else dtypes.typeclass(dtype)) == desc.dtype
        )
        contiguous = {"C": "is_packed_c_strides", "F": "is_packed_fortran_strides"}.get(str(order).upper())
        if same_type and (contiguous is None or getattr(desc, contiguous)()):
            return a
        if copy is False:
            raise ValueError("Unable to avoid a copy while creating an array as requested")
    return _define_literal_ex(pv, sdfg, state, a, dtype=dtype, order=order, like=like)


@oprepo.replaces("numpy.array")
@oprepo.replaces("dace.array")
def _define_literal_ex(
    pv: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    obj: Any,
    dtype: dtypes.typeclass = None,
    copy: bool = True,
    order: StringLiteral = StringLiteral("K"),
    subok: bool = False,
    ndmin: int = 0,
    like: Any = None,
    storage: dtypes.StorageType | None = None,
    lifetime: dtypes.AllocationLifetime | None = None,
):
    """Defines a literal array in a DaCe program."""
    if like is not None:
        raise NotImplementedError('"like" argument unsupported for numpy.array')

    name = pv.get_target_name()
    if dtype is not None and not isinstance(dtype, dtypes.typeclass):
        dtype = dtypes.typeclass(dtype)

    # From existing data descriptor
    if isinstance(obj, str):
        desc = dcpy(sdfg.arrays[obj])
        if dtype is not None:
            desc.dtype = dtype
        dynamic_literal = False
    else:  # From literal / constant
        desc = infer_array_creation_descriptor(
            obj, dtype=dtype, copy=copy, order=order, subok=subok, ndmin=ndmin, like=like
        )
        dynamic_literal = desc is None
        if dynamic_literal:
            desc = infer_dynamic_literal_descriptor(obj, sdfg.arrays, sdfg.symbols, dtype=dtype, ndmin=ndmin)
            if desc is None:
                raise DaceSyntaxError(pv, None, "Could not infer numpy.array descriptor from literal input")
        else:
            if dtype is None:
                arr = np.array(obj, copy=copy, order=str(order), subok=subok, ndmin=ndmin)
            else:
                npdtype = dtype.as_numpy_dtype()
                arr = np.array(obj, npdtype, copy=copy, order=str(order), subok=subok, ndmin=ndmin)

    # Set extra properties
    desc.transient = True
    if storage is not None:
        desc.storage = storage
    if lifetime is not None:
        desc.lifetime = lifetime

    name = sdfg.add_datadesc(name, desc, find_new_name=True)

    # If using existing array, make copy. Otherwise, make constant
    if isinstance(obj, str):
        # Make copy
        rnode = state.add_read(obj)
        wnode = state.add_write(name)
        if not isinstance(desc, data.Array) or sdfg.arrays[obj].dtype == desc.dtype:
            state.add_nedge(rnode, wnode, Memlet.from_array(name, desc))
        else:  # A copy between two arrays does not convert the elements to another type
            indices = ", ".join(f"__i{dimension}" for dimension in range(len(desc.shape)))
            state.add_mapped_tasklet(
                f"_convert_to_{desc.dtype.to_string()}_",
                {f"__i{dimension}": f"0:{size}" for dimension, size in enumerate(desc.shape)},
                {"__inp": Memlet(f"{obj}[{indices}]")},
                f"__out = dace.{desc.dtype.to_string()}(__inp)",
                {"__out": Memlet(f"{name}[{indices}]")},
                external_edges=True,
                input_nodes={obj: rnode},
                output_nodes={name: wnode},
            )
    elif dynamic_literal:
        populate_dynamic_literal_array(state, sdfg, name, obj)
    else:
        # Make constant
        sdfg.add_constant(name, arr, desc)

    return name


@oprepo.replaces("numpy.empty")
def _numpy_empty(
    pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, shape: Shape, dtype: dtypes.typeclass = dtypes.float64
):
    """Creates an unitialized array of the specificied shape and dtype."""
    return _define_local(pv, sdfg, state, shape, dtype)


@oprepo.replaces("numpy.empty_like")
def _numpy_empty_like(
    pv: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    prototype: str,
    dtype: dtypes.typeclass = None,
    shape: Shape = None,
):
    """Creates an unitialized array of the same shape and dtype as prototype.
    The optional dtype and shape inputs allow overriding the corresponding
    attributes of prototype.
    """
    if prototype not in sdfg.arrays.keys():
        raise DaceSyntaxError(pv, None, f"Prototype argument {prototype} is not SDFG data!")
    desc = sdfg.arrays[prototype]
    dtype = dtype or desc.dtype
    shape = shape or desc.shape
    return _define_local(pv, sdfg, state, shape, dtype)
