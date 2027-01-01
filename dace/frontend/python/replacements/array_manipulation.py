# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Contains replacements for N-dimensional array transformations.
"""

import dace  # noqa
from dace.frontend.common import op_repository as oprepo
from dace.frontend.python.common import InvalidArgumentValues, InvalidProgram, StringLiteral
from dace.frontend.python.replacements.array_creation_dace import promote_size_scalars_in_shape
from dace.frontend.python.replacements.utils import ProgramVisitor, UfuncInput, UfuncOutput
import dace.frontend.python.memlet_parser as mem_parser
from dace import data, dtypes, subsets, symbolic
from dace import Memlet, SDFG, SDFGState

import copy
from numbers import Integral
from typing import Any
from collections.abc import Sequence

import numpy as np


@oprepo.replaces("dace.roll")
@oprepo.replaces("numpy.roll")
def _numpy_roll(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, arr: str, shift, axis=None) -> str:
    """Circular shift, lowered onto the ``CShift`` library node.

    ``CShift`` rotates in either direction and the node says which: Fortran ``CSHIFT(x, s)(i)``
    reads ``x(mod(i + s, n))`` where ``numpy.roll(x, s)[i]`` reads ``x[(i - s) % n]``. Passing
    :attr:`ShiftDirection.NUMPY` keeps the sign flip inside the expansion instead of open-coding a
    negation here -- a node rotated the wrong way has the right shape, dtype and even the right
    multiset of values, so nothing downstream can catch it.

    numpy takes a TUPLE of shifts and axes and applies them in order; each one becomes its own
    node, and the write node of one is reused as the read node of the next so the chain is ordered
    by dataflow rather than by two access nodes for the same array sitting unordered in one state.
    """
    from dace.libraries.standard.nodes.cshift import CShift, ShiftDirection  # Avoid import loop

    if arr not in sdfg.arrays:
        raise mem_parser.DaceSyntaxError(pv, None, f"numpy.roll argument {arr} is not SDFG data")
    desc = sdfg.arrays[arr]
    if isinstance(desc, data.Scalar):
        return arr
    ndim = len(desc.shape)
    shifts = list(shift) if isinstance(shift, (list, tuple)) else [shift]
    if axis is None:
        # numpy FLATTENS an axis-less roll, which is a reshape only when the operand is contiguous.
        # Rolling the last axis instead would return the right shape holding the wrong numbers.
        if ndim != 1:
            raise NotImplementedError(f"numpy.roll without an axis flattens a {ndim}-D operand; pass an axis instead")
        axes = [0]
    else:
        axes = list(axis) if isinstance(axis, (list, tuple)) else [axis]
    if len(shifts) == 1 and len(axes) > 1:
        shifts = shifts * len(axes)
    if len(shifts) != len(axes):
        raise mem_parser.DaceSyntaxError(
            pv, None, f"numpy.roll got {len(shifts)} shifts for {len(axes)} axes; they must agree"
        )
    axes = [ax if ax >= 0 else ax + ndim for ax in axes]
    if any(not 0 <= ax < ndim for ax in axes):
        raise mem_parser.DaceSyntaxError(pv, None, f"numpy.roll axis out of range for a {ndim}-D operand")

    source, node = arr, state.add_read(arr)
    for amount, ax in zip(shifts, axes):
        out, out_desc = pv.add_temp_transient(desc.shape, desc.dtype, storage=desc.storage)
        write = state.add_write(out)
        cshift = CShift(
            f"roll_{ax}", dim=ax + 1, shift=symbolic.pystr_to_symbolic(str(amount)), direction=ShiftDirection.NUMPY
        )
        state.add_edge(node, None, cshift, "_x", Memlet.from_array(source, sdfg.arrays[source]))
        state.add_edge(cshift, "_out", write, None, Memlet.from_array(out, out_desc))
        source, node = out, write
    return source


@oprepo.replaces("numpy.flip")
def _numpy_flip(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, arr: str, axis=None):
    """Reverse the order of elements in an array along the given axis.
    The shape of the array is preserved, but the elements are reordered.
    """

    if arr not in sdfg.arrays.keys():
        raise mem_parser.DaceSyntaxError(pv, None, f"Prototype argument {arr} is not SDFG data!")
    desc = sdfg.arrays[arr]
    if isinstance(desc, data.Stream):
        raise mem_parser.DaceSyntaxError(pv, None, "Streams are not supported!")
    if isinstance(desc, data.Scalar):
        return arr

    ndim = len(desc.shape)
    if axis is None:
        axis = [True] * ndim
    else:
        if not isinstance(axis, (list, tuple)):
            axis = [axis]
        axis = [a if a >= 0 else a + ndim for a in axis]
        axis = [True if i in axis else False for i in range(ndim)]

    # TODO: The following code assumes that code generation resolves an inverted copy.
    # sset = ','.join([f'{s}-1:-1:-1' if a else f'0:{s}:1'
    #                  for a, s in zip(axis, desc.shape)])
    # dset = ','.join([f'0:{s}:1' for s in desc.shape])

    arr_copy_name = pv.get_target_name()
    # view = _ndarray_reshape(pv, sdfg, state, arr, desc.shape)
    # acpy, _ = sdfg.add_transient(arr_copy_name, desc.shape, desc.dtype, desc.storage, find_new_name=True)
    # vnode = state.add_read(view)
    # anode = state.add_read(acpy)
    # state.add_edge(vnode, None, anode, None, Memlet(f'{view}[{sset}] -> [{dset}]'))

    arr_copy, _ = sdfg.add_temp_transient_like(desc, name=arr_copy_name)
    inpidx = ",".join([f"__i{i}" for i in range(ndim)])
    outidx = ",".join([f"{s} - __i{i} - 1" if a else f"__i{i}" for i, (a, s) in enumerate(zip(axis, desc.shape))])
    state.add_mapped_tasklet(
        name="_numpy_flip_",
        map_ranges={f"__i{i}": f"0:{s}:1" for i, s in enumerate(desc.shape)},
        inputs={"__inp": Memlet(f"{arr}[{inpidx}]")},
        code="__out = __inp",
        outputs={"__out": Memlet(f"{arr_copy}[{outidx}]")},
        external_edges=True,
    )

    return arr_copy


@oprepo.replaces("numpy.rot90")
def _numpy_rot90(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, arr: str, k=1, axes=(0, 1)):
    """Rotate an array by 90 degrees in the plane specified by axes.
    Rotation direction is from the first towards the second axis.
    """

    if arr not in sdfg.arrays.keys():
        raise mem_parser.DaceSyntaxError(pv, None, f"Prototype argument {arr} is not SDFG data!")
    desc = sdfg.arrays[arr]
    if not isinstance(desc, (data.Array, data.View)):
        raise mem_parser.DaceSyntaxError(pv, None, "Only Arrays and Views supported!")

    ndim = len(desc.shape)
    axes = tuple(axes)
    if len(axes) != 2:
        raise InvalidArgumentValues("len(axes) must be 2.")

    if axes[0] == axes[1] or abs(axes[0] - axes[1]) == ndim:
        raise InvalidArgumentValues("Axes must be different.")

    if axes[0] >= ndim or axes[0] < -ndim or axes[1] >= ndim or axes[1] < -ndim:
        raise InvalidArgumentValues(f"Axes={axes} out of range for array of ndim={ndim}.")

    k %= 4

    to_flip = []
    transpose = False

    axes_list = list(range(ndim))
    (axes_list[axes[0]], axes_list[axes[1]]) = (axes_list[axes[1]], axes_list[axes[0]])
    inpidx = ",".join([f"__i{i}" for i in range(ndim)])

    if k == 0:
        return arr
    if k == 2:
        to_flip = [axes[0], axes[1]]
    elif k == 1:
        to_flip = [axes[1]]
        transpose = True
    else:  # k == 3
        to_flip = [axes[0]]
        transpose = True

    arr_copy, narr = sdfg.add_temp_transient_like(desc, name=pv.get_target_name())

    shape_list = list(narr.shape)
    if transpose:
        shape_list[axes[0]], shape_list[axes[1]] = shape_list[axes[1]], shape_list[axes[0]]

        # Make C-contiguous array shape
        narr.shape = shape_list
        narr.strides = [data._prod(shape_list[i + 1 :]) for i in range(len(shape_list))]
        narr.total_size = sum(((shp - 1) * s for shp, s in zip(narr.shape, narr.strides))) + 1
        narr.alignment_offset = 0

    out_indices = [f"{s} - __i{i} - 1" if i in to_flip else f"__i{i}" for i, s in enumerate(desc.shape)]
    if transpose:
        out_indices[axes[0]], out_indices[axes[1]] = out_indices[axes[1]], out_indices[axes[0]]

    outidx = ",".join(out_indices)
    state.add_mapped_tasklet(
        name="_rot90_",
        map_ranges={f"__i{i}": f"0:{s}:1" for i, s in enumerate(desc.shape)},
        inputs={"__inp": Memlet(f"{arr}[{inpidx}]")},
        code="__out = __inp",
        outputs={"__out": Memlet(f"{arr_copy}[{outidx}]")},
        external_edges=True,
    )

    return arr_copy


@oprepo.replaces("transpose")
@oprepo.replaces("dace.transpose")
@oprepo.replaces("numpy.transpose")
def _transpose(
    pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, inpname: str, axes=None, outname: str | None = None
) -> str:

    arr1 = sdfg.arrays[inpname]

    # Reversed list
    if axes is None:
        axes = tuple(range(len(arr1.shape) - 1, -1, -1))
    else:
        if len(axes) != len(arr1.shape) or sorted(axes) != list(range(len(arr1.shape))):
            raise InvalidArgumentValues("axes don't match array")
        axes = tuple(axes)

    if axes == (0,):  # Special (degenerate) case for 1D "transposition"
        return inpname

    restype = arr1.dtype
    new_shape = [arr1.shape[i] for i in axes]
    if outname is None:
        outname = pv.get_target_name()
    outname, arr2 = sdfg.add_transient(outname, new_shape, restype, arr1.storage, find_new_name=True)

    if axes == (1, 0):  # Special case for 2D transposition
        acc1 = state.add_read(inpname)
        acc2 = state.add_write(outname)
        import dace.libraries.linalg  # Avoid import loop

        tasklet = dace.libraries.linalg.Transpose("_Transpose_", restype)
        state.add_node(tasklet)
        state.add_edge(acc1, None, tasklet, "_inp", Memlet.from_array(inpname, arr1))
        state.add_edge(tasklet, "_out", acc2, None, Memlet.from_array(outname, arr2))
    else:  # Tensor transpose
        modes = len(arr1.shape)
        idx = axes.index(0)
        # Special case of tensor transposition: matrix transpose + reshape
        if axes[idx:] == list(range(modes - idx)) and axes[:idx] == list(range(axes[-1] + 1, modes)):
            rows = data._prod([arr1.shape[axes[i]] for i in range(idx, len(arr1.shape))])
            cols = data._prod([arr1.shape[axes[i]] for i in range(idx)])
            matrix = _ndarray_reshape(pv, sdfg, state, inpname, [rows, cols])
            trans_matrix = _transpose(pv, sdfg, state, matrix)
            return _ndarray_reshape(pv, sdfg, state, trans_matrix, [arr1.shape[i] for i in axes])

        read = state.add_read(inpname)
        write = state.add_write(outname)
        from dace.libraries.linalg import TensorTranspose  # Avoid import loop

        tasklet = TensorTranspose("_TensorTranspose", axes or list(range(len(arr1.shape))))
        state.add_node(tasklet)
        state.add_edge(read, None, tasklet, "_inp_tensor", Memlet.from_array(inpname, arr1))
        state.add_edge(tasklet, "_out_tensor", write, None, Memlet.from_array(outname, arr2))

    return outname


@oprepo.replaces_method("Array", "transpose")
@oprepo.replaces_method("View", "transpose")
def _ndarray_transpose(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, arr: str, *axes) -> str:
    if len(axes) == 0:
        axes = None
    elif len(axes) == 1:
        axes = axes[0]
    return _transpose(pv, sdfg, state, arr, axes)


@oprepo.replaces("numpy.broadcast_to")
def broadcast_to(
    pv: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    arr: str,
    shape: str | symbolic.SymbolicType | Sequence[str | symbolic.SymbolicType],
) -> str:
    """Replicate ``arr`` across ``shape`` by the NumPy broadcasting rule, into a new transient rather than
    NumPy's zero-stride view, whose writes would all alias."""
    from dace.libraries.standard.nodes import Broadcast  # Avoid import loop

    desc = sdfg.arrays[arr]
    if isinstance(shape, (str, symbolic.symbol, Integral)):
        shape = [shape]
    newshape = [symbolic.pystr_to_symbolic(s) for s in shape]
    out, out_desc = sdfg.add_transient(pv.get_target_name(), newshape, desc.dtype, desc.storage, find_new_name=True)
    node = Broadcast("broadcast_to", dim=None)
    state.add_node(node)
    state.add_edge(state.add_read(arr), None, node, "_src", Memlet.from_array(arr, desc))
    state.add_edge(node, "_dst", state.add_write(out), None, Memlet.from_array(out, out_desc))
    node.validate(sdfg, state)  # Refuse a shape that does not broadcast here, not at expansion
    return out


def _reshaped_strides(
    desc: data.Data, shape: Sequence[symbolic.SymbolicType], fortran_order: bool
) -> list[symbolic.SymbolicType] | None:
    """
    Computes the strides with which another shape refers to the same elements of a container.

    :param desc: The descriptor of the container.
    :param shape: The new shape, which has the same number of elements.
    :param fortran_order: Whether the first dimension of both shapes changes fastest, instead of the last one.
    :return: The strides, or None if there are none, or if they are not known because of symbolic sizes.
    """
    if not isinstance(desc, data.Array):
        return [1] * len(shape)
    old = [(size, stride) for size, stride in zip(desc.shape, desc.strides) if size != 1]
    new = list(shape)
    if fortran_order:
        old.reverse()
        new.reverse()

    strides = []
    if not old or all(
        _equal(stride, data._prod(size for size, _ in old[i + 1 :])) for i, (_, stride) in enumerate(old)
    ):
        strides = [data._prod(new[i + 1 :]) for i in range(len(new))]
    else:
        # Each group of dimensions that has as many elements as a group of new ones must be contiguous
        while len(strides) < len(new):
            begin = len(strides)
            end = begin + 1
            group, old = old[:1], old[1:]
            while not _equal(data._prod(new[begin:end]), data._prod(size for size, _ in group)):
                difference = symbolic.simplify(data._prod(size for size, _ in group) - data._prod(new[begin:end]))
                if (difference > 0) == True and end < len(new):
                    end += 1
                elif (difference < 0) == True and old:
                    group, old = [*group, old[0]], old[1:]
                else:
                    return None
            if any(not _equal(outer[1], inner[0] * inner[1]) for outer, inner in zip(group, group[1:])):
                return None
            stride = group[-1][1] if group else 1
            strides.extend(stride * data._prod(new[i + 1 : end]) for i in range(begin, end))
    if fortran_order:
        strides.reverse()
    return strides


def _equal(first: symbolic.SymbolicType, second: symbolic.SymbolicType) -> bool:
    return symbolic.simplify(first - second) == 0


@oprepo.replaces("numpy.reshape")
def reshape(
    pv: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    arr: str,
    newshape: str | symbolic.SymbolicType | tuple[str | symbolic.SymbolicType],
    order: StringLiteral = StringLiteral("C"),
    strides: Any | None = None,
) -> str:
    if isinstance(arr, (list, tuple)) and len(arr) == 1:
        arr = arr[0]
    source = arr
    desc = sdfg.arrays[arr]

    # "order" determines stride orders
    order = str(order)
    fortran_strides = False
    if order == "F" or (order == "A" and desc.strides[0] == 1):
        # FORTRAN strides
        fortran_strides = True

    # New shape and strides as symbolic expressions
    if not isinstance(newshape, (list, tuple)):
        newshape = [newshape]
    newshape = promote_size_scalars_in_shape(pv, sdfg, newshape)
    newshape = [symbolic.pystr_to_symbolic(s) for s in newshape]
    known_size, total_size = data._prod(s for s in newshape if s != -1), data._prod(desc.shape)
    if -1 in newshape:
        if newshape.count(-1) > 1 or known_size == 0:
            raise ValueError(f"Cannot infer the missing dimension of shape {newshape}")
        newshape[newshape.index(-1)] = symbolic.int_floor(total_size, known_size)
        known_size = data._prod(newshape)
    difference = symbolic.simplify(known_size - total_size)
    if difference.is_number and difference != 0:
        raise InvalidProgram(f"Cannot reshape an array of shape {desc.shape} to {newshape}")
    if strides is None:
        strides = _reshaped_strides(desc, newshape, fortran_strides)
    if strides is None:
        # The elements are not in the order of the new shape, so that NumPy returns a copy as well
        arr, packed = sdfg.add_transient(
            f"{arr}_packed",
            desc.shape,
            desc.dtype,
            storage=desc.storage,
            strides=desc._get_packed_fortran_strides() if fortran_strides else None,
            find_new_name=True,
        )
        whole = subsets.Range.from_array(desc)
        state.add_edge(
            state.add_read(source),
            None,
            state.add_write(arr),
            None,
            Memlet(data=source, subset=whole, other_subset=copy.deepcopy(whole)),
        )
        desc = packed
        strides = _reshaped_strides(desc, newshape, fortran_strides)

    newarr, newdesc = sdfg.add_view(
        arr,
        newshape,
        desc.dtype,
        storage=desc.storage,
        strides=strides,
        allow_conflicts=desc.allow_conflicts,
        total_size=desc.total_size,
        may_alias=desc.may_alias,
        alignment=desc.alignment,
        find_new_name=True,
    )

    # Register view with DaCe program visitor
    aset = subsets.Range.from_array(desc)
    vset = subsets.Range.from_array(newdesc)
    pv.views[newarr] = (arr, Memlet(data=arr, subset=aset, other_subset=vset))

    return newarr


@oprepo.replaces_method("Array", "reshape")
@oprepo.replaces_method("View", "reshape")
def _ndarray_reshape(
    pv: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    arr: str,
    *newshape: str | symbolic.SymbolicType | tuple[str | symbolic.SymbolicType],
    order: StringLiteral = StringLiteral("C"),
) -> str:
    if len(newshape) == 0:
        raise TypeError("reshape() takes at least 1 argument (0 given)")
    if len(newshape) == 1 and isinstance(newshape, (list, tuple)):
        newshape = newshape[0]
    return reshape(pv, sdfg, state, arr, newshape, order)


@oprepo.replaces_method("Array", "flatten")
@oprepo.replaces_method("Scalar", "flatten")
@oprepo.replaces_method("View", "flatten")
def _ndarray_flatten(
    pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, arr: str, order: StringLiteral = StringLiteral("C")
) -> str:
    new_arr = flat(pv, sdfg, state, arr, order)
    # `flatten` always returns a copy. ``flat`` returns a NAME, so the
    # view-ness test has to go through the descriptor: testing the name itself
    # against ``data.View`` never matched, which made ``flatten()`` alias its
    # source whenever ``flat`` took its view branch (a contiguous input).
    if isinstance(sdfg.arrays[new_arr], data.View):
        from dace.frontend.python.replacements.array_creation import _ndarray_copy  # Avoid circular import

        return _ndarray_copy(pv, sdfg, state, new_arr)
    return new_arr


@oprepo.replaces_method("Array", "ravel")
@oprepo.replaces_method("Scalar", "ravel")
@oprepo.replaces_method("View", "ravel")
def _ndarray_ravel(
    pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, arr: str, order: StringLiteral = StringLiteral("C")
) -> str:
    # `ravel` returns a copy only when necessary (sounds like ndarray.flat)
    return flat(pv, sdfg, state, arr, order)


@oprepo.replaces_method("Array", "view")
@oprepo.replaces_method("Scalar", "view")
@oprepo.replaces_method("View", "view")
def view(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, arr: str, dtype, type=None) -> str:
    if type is not None:
        raise ValueError("View to numpy types is not supported")

    desc = sdfg.arrays[arr]

    orig_bytes = desc.dtype.bytes
    view_bytes = dtype.bytes

    if view_bytes < orig_bytes and orig_bytes % view_bytes != 0:
        raise InvalidArgumentValues(
            "When changing to a smaller dtype, its size must be a divisor of the size of original dtype"
        )

    contigdim = next(i for i, s in enumerate(desc.strides) if s == 1)

    # For cases that can be recognized, if contiguous dimension is too small
    # raise an exception similar to numpy
    if (
        not symbolic.issymbolic(desc.shape[contigdim], sdfg.constants)
        and orig_bytes < view_bytes
        and not symbolic.is_multiple(desc.shape[contigdim] * orig_bytes, view_bytes)
    ):
        raise InvalidArgumentValues(
            "When changing to a larger dtype, its size must be a divisor of "
            "the total size in bytes of the last axis of the array."
        )

    # Create new shape and strides for view
    # NOTE: we change sizes by using `(old_size * orig_bytes) // view_bytes`
    # Thus, the changed size will be an integer due to integer division.
    # If the division created a fraction, the view wouldn't be valid in the first place.
    # So, we assume the division will always yield an integer, and, hence,
    # the integer division is correct.
    # Also, keep in mind that `old_size * (orig_bytes // view_bytes)` is different.
    # E.g., if `orig_bytes == 1 and view_bytes == 2`: `old_size * (1 // 2) == old_size * 0`.
    newshape = list(desc.shape)
    # int_floor (C `/`), not `//`: `//` prints as the slower py_floor, and strides are nonnegative.
    newstrides = [
        symbolic.int_floor(s * orig_bytes, view_bytes) if i != contigdim else s for i, s in enumerate(desc.strides)
    ]
    # don't use `*=`, because it will break the bracket
    newshape[contigdim] = symbolic.int_floor(newshape[contigdim] * orig_bytes, view_bytes)

    newarr, _ = sdfg.add_view(
        arr,
        newshape,
        dtype,
        storage=desc.storage,
        strides=newstrides,
        allow_conflicts=desc.allow_conflicts,
        total_size=symbolic.int_floor(desc.total_size_in_bytes, view_bytes),
        may_alias=desc.may_alias,
        alignment=desc.alignment,
        find_new_name=True,
    )

    # Register view with DaCe program visitor
    # NOTE: We do not create here a Memlet of the form `A[subset] -> [osubset]`
    # because the View can be of a different dtype. Adding `other_subset` in
    # such cases will trigger validation error.
    pv.views[newarr] = (arr, Memlet.from_array(arr, desc))

    return newarr


@oprepo.replaces_attribute("Array", "flat")
@oprepo.replaces_attribute("Scalar", "flat")
@oprepo.replaces_attribute("View", "flat")
def flat(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, arr: str, order: StringLiteral = StringLiteral("C")) -> str:
    desc = sdfg.arrays[arr]
    order = str(order)
    totalsize = data._prod(desc.shape)
    if order not in ("C", "F"):
        raise NotImplementedError(f'Order "{order}" not yet supported for flattening')

    if order == "C":
        contig_strides = tuple(data._prod(desc.shape[i + 1 :]) for i in range(len(desc.shape)))
    elif order == "F":
        contig_strides = tuple(data._prod(desc.shape[:i]) for i in range(len(desc.shape)))

    if desc.total_size != totalsize or desc.strides != contig_strides:
        # If data is not contiguous (numpy standard), create copy as explicit map
        # warnings.warn(f'Generating explicit copy for non-contiguous array "{arr}"')
        newarr, _ = sdfg.add_array(
            arr,
            [totalsize],
            desc.dtype,
            storage=desc.storage,
            strides=[1],
            allow_conflicts=desc.allow_conflicts,
            total_size=totalsize,
            may_alias=desc.may_alias,
            alignment=desc.alignment,
            transient=True,
            find_new_name=True,
        )
        maprange = {f"__i{i}": (0, s - 1, 1) for i, s in enumerate(desc.shape)}
        out_index = sum(symbolic.pystr_to_symbolic(f"__i{i}") * s for i, s in enumerate(contig_strides))
        state.add_mapped_tasklet(
            "flat",
            maprange,
            dict(__inp=Memlet(data=arr, subset=",".join(maprange.keys()))),
            "__out = __inp",
            dict(__out=Memlet(data=newarr, subset=subsets.Range([(out_index, out_index, 1)]))),
            external_edges=True,
        )
    else:
        newarr, newdesc = sdfg.add_view(
            arr,
            [totalsize],
            desc.dtype,
            storage=desc.storage,
            strides=[1],
            allow_conflicts=desc.allow_conflicts,
            total_size=totalsize,
            may_alias=desc.may_alias,
            alignment=desc.alignment,
            find_new_name=True,
        )
        # Register view with DaCe program visitor
        aset = subsets.Range.from_array(desc)
        vset = subsets.Range.from_array(newdesc)
        pv.views[newarr] = (arr, Memlet(data=arr, subset=aset, other_subset=vset))

    return newarr


@oprepo.replaces_attribute("Array", "T")
@oprepo.replaces_attribute("View", "T")
def _ndarray_T(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, arr: str) -> str:
    return _transpose(pv, sdfg, state, arr)


###############################################################################
# Type conversion
###############################################################################


def _resolve_converter_dtype(typeclass: str) -> dtypes.typeclass:
    if typeclass == "bool":
        return dtypes.bool
    if typeclass in {"int", "float", "complex"}:
        return dtypes.dtype_to_typeclass(eval(typeclass))
    # np.dtype resolves numpy names and the ml_dtypes-registered low-precision
    # names (bfloat16 / float8_e4m3fn / float8_e5m2) alike.
    return dtypes.dtype_to_typeclass(np.dtype(typeclass).type)


def _make_datatype_converter(typeclass: str):
    dtype = _resolve_converter_dtype(typeclass)

    @oprepo.replaces(typeclass)
    @oprepo.replaces(f"dace.{typeclass}")
    @oprepo.replaces(f"numpy.{typeclass}")
    def _converter(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, arg: UfuncInput):
        return _datatype_converter(sdfg, state, arg, dtype=dtype, name_hint=pv.get_target_name())


for typeclass in dtypes.TYPECLASS_STRINGS:
    _make_datatype_converter(typeclass)


def _datatype_converter(
    sdfg: SDFG, state: SDFGState, arg: UfuncInput, dtype: dtypes.typeclass, name_hint: str
) -> UfuncOutput:
    """Out-of-place datatype conversion of the input argument.

    :param sdfg: SDFG object
    :param state: SDFG State object
    :param arg: Input argument
    :param dtype: Datatype to convert input argument into
    :param name_hint: Name hint for the output array

    :return: ``dace.data.Array`` of same size as input or ``dace.data.Scalar``
    """
    from dace.frontend.python.replacements import ufunc

    # Get shape and indices
    (out_shape, map_indices, out_indices, inp_indices) = ufunc._validate_shapes(None, None, sdfg, None, [arg], [None])

    # Create output data
    outputs = ufunc._create_output(sdfg, [arg], [None], out_shape, dtype, name_hint=name_hint)

    # Set tasklet parameters
    impl = {
        "name": f"_convert_to_{dtype.to_string()}_",
        "inputs": ["__inp"],
        "outputs": ["__out"],
        "code": "__out = {}(__inp)".format(
            f"dace.{dtype.to_string()}" if dtype not in (dtypes.bool, dtypes.bool_) else dtype.to_string()
        ),
    }
    if dtype in (dtypes.bool, dtypes.bool_):
        impl["code"] = "__out = dace.bool_(__inp)"
    tasklet_params = ufunc._set_tasklet_params(impl, [arg])

    # Visitor input only needed when `has_where == True`.
    ufunc._create_subgraph(
        None,
        sdfg,
        state,
        [arg],
        outputs,
        map_indices,
        inp_indices,
        out_indices,
        out_shape,
        tasklet_params,
        has_where=False,
        where=None,
    )

    return outputs


@oprepo.replaces_method("Array", "astype")
@oprepo.replaces_method("Scalar", "astype")
@oprepo.replaces_method("View", "astype")
def _ndarray_astype(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, arr: str, dtype: dtypes.typeclass) -> str:
    if isinstance(dtype, type) and dtype in dtypes._CONSTANT_TYPES[:-1]:
        dtype = dtypes.typeclass(dtype)
    return _datatype_converter(sdfg, state, arr, dtype, pv.get_target_name())[0]


@oprepo.replaces("numpy.concatenate")
def _concat(
    visitor: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    arrays: tuple[Any],
    axis: int | None = 0,
    out: Any | None = None,
    *,
    dtype=None,
    casting: str = "same_kind",
):
    if dtype is not None and out is not None:
        raise InvalidArgumentValues("Arguments dtype and out cannot be given together")
    if casting != "same_kind":
        raise NotImplementedError("The casting argument is currently unsupported")
    if not isinstance(arrays, (tuple, list)):
        raise ValueError("List of arrays is not iterable, cannot compile concatenation")
    if axis is not None and not isinstance(axis, Integral):
        raise ValueError("Axis is not a compile-time evaluatable integer, cannot compile concatenation")
    if len(arrays) == 1:
        return arrays[0]
    for i in range(len(arrays)):
        if arrays[i] not in sdfg.arrays:
            raise TypeError(f"Index {i} is not an array")
    if out is not None:
        if out not in sdfg.arrays:
            raise TypeError("Output is not an array")
        dtype = sdfg.arrays[out].dtype

    descs = [sdfg.arrays[arr] for arr in arrays]
    shape = list(descs[0].shape)

    if axis is None:  # Flatten arrays, then concatenate
        arrays = [flat(visitor, sdfg, state, arr) for arr in arrays]
        descs = [sdfg.arrays[arr] for arr in arrays]
        shape = list(descs[0].shape)
        axis = 0
    else:
        # Check shapes for validity
        first_shape = copy.copy(shape)
        first_shape[axis] = 0
        for i, d in enumerate(descs[1:]):
            other_shape = list(d.shape)
            other_shape[axis] = 0
            if other_shape != first_shape:
                raise InvalidArgumentValues(f"Array shapes do not match at index {i}")

    shape[axis] = sum(desc.shape[axis] for desc in descs)
    if out is None:
        if dtype is None:
            dtype = descs[0].dtype
        name, odesc = sdfg.add_transient(
            visitor.get_target_name(),
            shape,
            dtype,
            storage=descs[0].storage,
            lifetime=descs[0].lifetime,
            find_new_name=True,
        )
    else:
        name = out
        odesc = sdfg.arrays[out]

    # Make copies
    w = state.add_write(name)
    offset = 0
    subset = subsets.Range.from_array(odesc)
    for arr, desc in zip(arrays, descs):
        r = state.add_read(arr)
        subset = copy.deepcopy(subset)
        subset[axis] = (offset, offset + desc.shape[axis] - 1, 1)
        state.add_edge(r, None, w, None, Memlet(data=name, subset=subset))
        offset += desc.shape[axis]

    return name


@oprepo.replaces("numpy.stack")
def _stack(
    visitor: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    arrays: tuple[Any],
    axis: int = 0,
    out: Any = None,
    *,
    dtype=None,
    casting: str = "same_kind",
):
    if dtype is not None and out is not None:
        raise InvalidArgumentValues("Arguments dtype and out cannot be given together")
    if casting != "same_kind":
        raise NotImplementedError("The casting argument is currently unsupported")
    if not isinstance(arrays, (tuple, list)):
        raise ValueError("List of arrays is not iterable, cannot compile stack call")
    if not isinstance(axis, Integral):
        raise ValueError("Axis is not a compile-time evaluatable integer, cannot compile stack call")

    for i in range(len(arrays)):
        if arrays[i] not in sdfg.arrays:
            raise TypeError(f"Index {i} is not an array")

    descs = [sdfg.arrays[a] for a in arrays]
    shape = descs[0].shape
    for i, d in enumerate(descs[1:]):
        if d.shape != shape:
            raise InvalidArgumentValues(f"Array shapes are not equal ({shape} != {d.shape} at index {i})")

    if axis > len(shape):
        raise InvalidArgumentValues(f"axis {axis} is out of bounds for array of dimension {len(shape)}")
    if axis < 0:
        naxis = len(shape) + 1 + axis
        if naxis < 0 or naxis > len(shape):
            raise InvalidArgumentValues(f"axis {axis} is out of bounds for array of dimension {len(shape)}")
        axis = naxis

    # Stacking is implemented as a reshape followed by concatenation
    reshaped = []
    for arr, desc in zip(arrays, descs):
        # Make a reshaped view with the inserted dimension
        new_shape = [0] * (len(shape) + 1)
        new_strides = [0] * (len(shape) + 1)
        for i in range(len(shape) + 1):
            if i == axis:
                new_shape[i] = 1
                new_strides[i] = desc.strides[i - 1] if i != 0 else desc.strides[i]
            elif i < axis:
                new_shape[i] = shape[i]
                new_strides[i] = desc.strides[i]
            else:
                new_shape[i] = shape[i - 1]
                new_strides[i] = desc.strides[i - 1]

        rname = reshape(visitor, sdfg, state, arr, new_shape, strides=new_strides)
        reshaped.append(rname)

    return _concat(visitor, sdfg, state, reshaped, axis, out, dtype=dtype, casting=casting)


@oprepo.replaces("numpy.vstack")
@oprepo.replaces("numpy.row_stack")
def _vstack(
    visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, tup: tuple[Any], *, dtype=None, casting: str = "same_kind"
):
    if not isinstance(tup, (tuple, list)):
        raise ValueError("List of arrays is not iterable, cannot compile stack call")
    if tup[0] not in sdfg.arrays:
        raise TypeError("Index 0 is not an array")

    # In the 1-D case, stacking is performed along the first axis
    if len(sdfg.arrays[tup[0]].shape) == 1:
        return _stack(visitor, sdfg, state, tup, axis=0, out=None, dtype=dtype, casting=casting)
    # Otherwise, concatenation is performed
    return _concat(visitor, sdfg, state, tup, axis=0, out=None, dtype=dtype, casting=casting)


@oprepo.replaces("numpy.column_stack")
def _column_stack(visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, tup: tuple[Any]):
    if not isinstance(tup, (tuple, list)):
        raise ValueError("List of arrays is not iterable, cannot compile stack call")
    for i, array in enumerate(tup):
        if array not in sdfg.arrays:
            raise TypeError(f"Index {i} is not an array")
    # One-dimensional arrays are columns
    columns = [
        reshape(visitor, sdfg, state, array, [sdfg.arrays[array].shape[0], 1])
        if len(sdfg.arrays[array].shape) == 1
        else array
        for array in tup
    ]
    return _concat(visitor, sdfg, state, columns, axis=1)


@oprepo.replaces("numpy.hstack")
def _hstack(
    visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, tup: tuple[Any], *, dtype=None, casting: str = "same_kind"
):
    if not isinstance(tup, (tuple, list)):
        raise ValueError("List of arrays is not iterable, cannot compile stack call")
    if tup[0] not in sdfg.arrays:
        raise TypeError("Index 0 is not an array")

    # In the 1-D case, concatenation is performed along the first axis
    if len(sdfg.arrays[tup[0]].shape) == 1:
        return _concat(visitor, sdfg, state, tup, axis=0, out=None, dtype=dtype, casting=casting)

    return _concat(visitor, sdfg, state, tup, axis=1, out=None, dtype=dtype, casting=casting)


@oprepo.replaces("numpy.dstack")
def _dstack(
    visitor: ProgramVisitor, sdfg: SDFG, state: SDFGState, tup: tuple[Any], *, dtype=None, casting: str = "same_kind"
):
    if not isinstance(tup, (tuple, list)):
        raise ValueError("List of arrays is not iterable, cannot compile a stack call")
    if tup[0] not in sdfg.arrays:
        raise TypeError("Index 0 is not an array")
    if len(sdfg.arrays[tup[0]].shape) < 3:
        raise NotImplementedError("dstack is not implemented for arrays that are smaller than 3D")

    return _concat(visitor, sdfg, state, tup, axis=2, out=None, dtype=dtype, casting=casting)


def _split_core(
    visitor: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    ary: str,
    indices_or_sections: int | Sequence[symbolic.SymbolicType] | str,
    axis: int,
    allow_uneven: bool,
):
    # Argument checks
    if not isinstance(ary, str) or ary not in sdfg.arrays:
        raise TypeError("Split object must be an array")
    if not isinstance(axis, Integral):
        raise ValueError("Cannot determine split dimension, axis is not a compile-time evaluatable integer")

    desc = sdfg.arrays[ary]

    # Test validity of axis
    orig_axis = axis
    if axis < 0:
        axis = len(desc.shape) + axis
    if axis < 0 or axis >= len(desc.shape):
        raise InvalidArgumentValues(f"axis {orig_axis} is out of bounds for array of dimension {len(desc.shape)}")

    # indices_or_sections may only be an integer (not symbolic), list of integers, list of symbols, or an array
    if isinstance(indices_or_sections, str):
        raise ValueError(
            "Array-indexed split cannot be compiled due to data-dependent sizes. Consider using numpy.reshape instead."
        )
    elif isinstance(indices_or_sections, (list, tuple)):
        if any(isinstance(i, str) for i in indices_or_sections):
            raise ValueError(
                "Array-indexed split cannot be compiled due to data-dependent sizes. "
                "Use symbolic values as an argument instead."
            )
        # Sequence is given
        sections = indices_or_sections
    elif isinstance(indices_or_sections, Integral):  # Constant integer given
        if indices_or_sections <= 0:
            raise ValueError("Number of sections must be larger than zero.")

        # If uneven sizes are not allowed and ary shape is numeric, check evenness
        if not allow_uneven and not symbolic.issymbolic(desc.shape[axis]):
            if desc.shape[axis] % indices_or_sections != 0:
                raise ValueError(
                    "Array split does not result in an equal division. Consider using numpy.array_split instead."
                )
        if indices_or_sections > desc.shape[axis]:
            raise ValueError("Cannot compile array split as it will result in empty arrays.")

        # Sequence is not given, compute sections
        # Mimic behavior of array_split in numpy: Sections are [s+1 x N%s], s, ..., s
        size = desc.shape[axis] // indices_or_sections
        remainder = desc.shape[axis] % indices_or_sections
        sections = []
        offset = 0
        for _ in range(min(remainder, indices_or_sections)):
            offset += size + 1
            sections.append(offset)
        for _ in range(remainder, indices_or_sections - 1):
            offset += size
            sections.append(offset)

    elif symbolic.issymbolic(indices_or_sections):
        raise ValueError(
            "Symbolic split cannot be compiled due to output tuple size being unknown. "
            "Consider using numpy.reshape instead."
        )
    else:
        raise TypeError(f"Unsupported type {type(indices_or_sections)} for indices_or_sections in numpy.split")

    # Split according to sections
    r = state.add_read(ary)
    result = []
    offset = 0
    outname = visitor.get_target_name()
    for i, section in enumerate(sections):
        shape = list(desc.shape)
        shape[axis] = section - offset
        name, _ = sdfg.add_transient(
            f"{outname}_{i}", shape, desc.dtype, storage=desc.storage, lifetime=desc.lifetime, find_new_name=True
        )
        # Add copy
        w = state.add_write(name)
        subset = subsets.Range.from_array(desc)
        subset[axis] = (offset, offset + shape[axis] - 1, 1)
        offset += shape[axis]
        state.add_nedge(r, w, Memlet(data=ary, subset=subset))
        result.append(name)

    # Add final section
    shape = list(desc.shape)
    shape[axis] -= offset
    name, _ = sdfg.add_transient(
        f"{outname}_{len(sections)}",
        shape,
        desc.dtype,
        storage=desc.storage,
        lifetime=desc.lifetime,
        find_new_name=True,
    )
    w = state.add_write(name)
    subset = subsets.Range.from_array(desc)
    subset[axis] = (offset, offset + shape[axis] - 1, 1)
    state.add_nedge(r, w, Memlet(data=ary, subset=subset))
    result.append(name)

    # Always return a list of results, even if the size is 1
    return result


@oprepo.replaces("numpy.split")
def _split(
    visitor: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    ary: str,
    indices_or_sections: symbolic.SymbolicType | list[symbolic.SymbolicType] | str,
    axis: int = 0,
):
    return _split_core(visitor, sdfg, state, ary, indices_or_sections, axis, allow_uneven=False)


@oprepo.replaces("numpy.array_split")
def _array_split(
    visitor: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    ary: str,
    indices_or_sections: symbolic.SymbolicType | list[symbolic.SymbolicType] | str,
    axis: int = 0,
):
    return _split_core(visitor, sdfg, state, ary, indices_or_sections, axis, allow_uneven=True)


@oprepo.replaces("numpy.dsplit")
def _dsplit(
    visitor: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    ary: str,
    indices_or_sections: symbolic.SymbolicType | list[symbolic.SymbolicType] | str,
):
    if isinstance(ary, str) and ary in sdfg.arrays:
        if len(sdfg.arrays[ary].shape) < 3:
            raise ValueError("Array dimensionality must be 3 or above for dsplit")
    return _split_core(visitor, sdfg, state, ary, indices_or_sections, axis=2, allow_uneven=False)


@oprepo.replaces("numpy.hsplit")
def _hsplit(
    visitor: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    ary: str,
    indices_or_sections: symbolic.SymbolicType | list[symbolic.SymbolicType] | str,
):
    if isinstance(ary, str) and ary in sdfg.arrays:
        # In case of a 1D array, split with axis=0
        if len(sdfg.arrays[ary].shape) <= 1:
            return _split_core(visitor, sdfg, state, ary, indices_or_sections, axis=0, allow_uneven=False)
    return _split_core(visitor, sdfg, state, ary, indices_or_sections, axis=1, allow_uneven=False)


@oprepo.replaces("numpy.vsplit")
def _vsplit(
    visitor: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    ary: str,
    indices_or_sections: symbolic.SymbolicType | list[symbolic.SymbolicType] | str,
):
    return _split_core(visitor, sdfg, state, ary, indices_or_sections, axis=0, allow_uneven=False)


def _keep_triangle(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, m: str, condition: str) -> str:
    """
    Copies the elements of matrices that fulfill a condition, and sets all others to zero.

    :param m: The array, whose last two dimensions contain the matrices.
    :param condition: The condition, in terms of the indices ``__row`` and ``__column``.
    """
    descriptor = sdfg.arrays[m]
    if len(descriptor.shape) < 2:
        raise NotImplementedError("Triangles of arrays with less than two dimensions are not supported")
    indices = [f"__i{i}" for i in range(len(descriptor.shape) - 2)] + ["__row", "__column"]
    result, _ = sdfg.add_transient(
        pv.get_target_name(), descriptor.shape, descriptor.dtype, storage=descriptor.storage, find_new_name=True
    )
    element = ", ".join(indices)
    state.add_mapped_tasklet(
        "triangle",
        {index: f"0:{symbolic.symstr(size)}" for index, size in zip(indices, descriptor.shape)},
        {"__in": Memlet(f"{m}[{element}]")},
        f"__out = __in if {condition} else 0",
        {"__out": Memlet(f"{result}[{element}]")},
        external_edges=True,
    )
    return result


@oprepo.replaces("numpy.triu")
def _triu(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, m: str, k=0) -> str:
    return _keep_triangle(pv, sdfg, state, m, f"__column >= __row + ({k})")


@oprepo.replaces("numpy.tril")
def _tril(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, m: str, k=0) -> str:
    return _keep_triangle(pv, sdfg, state, m, f"__column <= __row + ({k})")


@oprepo.replaces("numpy.repeat")
@oprepo.replaces_method("Array", "repeat")
@oprepo.replaces_method("View", "repeat")
def _repeat(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, repeats, axis=None) -> str:
    """Repeats each element ``repeats`` times along an axis, or in the flattened array."""
    if not isinstance(repeats, Integral) and not symbolic.issymbolic(repeats):
        raise NotImplementedError("numpy.repeat requires the same number of repetitions for all elements")
    descriptor = sdfg.arrays[a]
    shape = descriptor.shape
    indices = [symbolic.symbol(f"__i{i}") for i in range(len(shape))]
    copy_index = symbolic.symbol("__copy")
    if axis is None:
        position = indices[0]
        for index, size in zip(indices[1:], shape[1:]):
            position = position * size + index
        result_shape, element = [data._prod(shape) * repeats], [position * repeats + copy_index]
    else:
        axis = axis + len(shape) if axis < 0 else axis
        result_shape, element = list(shape), list(indices)
        result_shape[axis] = shape[axis] * repeats
        element[axis] = indices[axis] * repeats + copy_index
    result, _ = sdfg.add_transient(
        pv.get_target_name(), result_shape, descriptor.dtype, storage=descriptor.storage, find_new_name=True
    )
    ranges = {str(index): f"0:{symbolic.symstr(size)}" for index, size in zip(indices, shape)}
    state.add_mapped_tasklet(
        "repeat",
        {**ranges, str(copy_index): f"0:{symbolic.symstr(repeats)}"},
        {"__in": Memlet(data=a, subset=subsets.Range([(index, index, 1) for index in indices]))},
        "__out = __in",
        {"__out": Memlet(data=result, subset=subsets.Range([(index, index, 1) for index in element]))},
        external_edges=True,
    )
    return result
