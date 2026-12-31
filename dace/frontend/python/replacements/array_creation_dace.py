# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Contains definitions of new data containers (arrays, locals, streams) as per DaCe's API, as well as several
array creation functions for NumPy that reuse the same functionality.
"""

import ast
from copy import deepcopy as dcpy
from numbers import Integral
from typing import Any

import numpy as np
import sympy

from dace import SDFG, Memlet, SDFGState, data, dtypes, symbolic
from dace.frontend.common import op_repository as oprepo
from dace.frontend.python.common import DaceSyntaxError, StringLiteral
from dace.frontend.python.replacements.utils import ProgramVisitor, Shape, Size
from dace.sdfg.state import ControlFlowRegion, LoopRegion


def promote_size_scalars_in_shape(pv: ProgramVisitor, sdfg: SDFG, shape: Shape) -> Shape:
    """Reads each size-1 descriptor an extent names (``nt = Nt + 1; np.empty(nt)``) into a symbol.

    :return: The shape with those extents replaced by symbols.
    :raise DaceSyntaxError: If an extent uses a loop iterator after its loop.
    """
    resolved = [symbolic.pystr_to_symbolic(e) if isinstance(e, str) else e for e in shape]
    # A later loop over the same name would change the size
    for name in symbolic.symlist(resolved):
        if name in pv.ended_iterators and name not in pv.globals and name not in sdfg.arrays:
            raise DaceSyntaxError(
                pv,
                None,
                f'Data-dependent shape {shape} uses the iterator "{name}" after its loop. Assign it to a variable first, '
                f'such as "n = {name}", and use the variable.',
            )
    names = [
        n
        for n in symbolic.symlist(resolved)
        if n in sdfg.arrays and n not in sdfg.symbols and sdfg.arrays[n].total_size == 1
    ]
    if not names:
        return shape

    # sorted(): deterministic promotion states
    replacements = {symbolic.pystr_to_symbolic(n): pv.promote_scalar_to_symbol(n) for n in sorted(names)}
    # The cache of ``subs`` may hold an equal symbol of another program, with another declaration
    return [e.xreplace(replacements) if isinstance(e, sympy.Basic) else e for e in resolved]


def in_a_loop_body(region: ControlFlowRegion | None) -> bool:
    """Whether ``region`` is, or lies in, the body of a loop of its SDFG."""
    while region is not None and not isinstance(region, SDFG):
        if isinstance(region, LoopRegion):
            return True
        region = region.parent_graph
    return False


def store_undefined(pv: ProgramVisitor, sdfg: SDFG, name: str) -> None:
    """Stores undefined contents into the whole array ``name`` with a tasklet that has no code: the program creates it here,
    in every iteration anew, so nothing from an earlier one may be read."""
    # Behind the state that assigned a symbol its size uses
    state = pv.last_block
    tasklet = state.add_tasklet(
        f"create_{name}", set(), {"_undefined"}, "", language=dtypes.Language.CPP, side_effects=False
    )
    state.add_edge(tasklet, "_undefined", state.add_write(name), None, Memlet.from_array(name, sdfg.arrays[name]))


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
    if in_a_loop_body(pv.cfg_target):
        store_undefined(pv, sdfg, name)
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
    node: ast.AST | None = None,
):
    """Defines a local scalar in a DaCe program."""
    name = pv.get_target_name(node=node)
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
        src = sdfg.arrays[obj]
        if isinstance(src, (data.ArrayView, data.ArrayReference)):
            # ``numpy.array`` COPIES; only slicing, ``asarray`` and ``.view()`` alias. Deep-copying the
            # operand's descriptor made ``np.array(a[:, :, k])`` a VIEW of ``a``, so vadv's later
            # ``data_col *= ...`` wrote straight back into ``dcol`` -- and the copy edge left a View
            # access node with no viewed-data edge, which simplify rejects as ambiguous. A copy is a
            # fresh contiguous array: its strides and total size come from its own shape, not from the
            # parent it was sliced out of.
            desc = data.Array(src.dtype, src.shape, storage=src.storage)
        else:
            desc = dcpy(src)
        if dtype is not None:
            desc.dtype = dtype
    else:  # From literal / constant
        if dtype is None:
            arr = np.array(obj, copy=copy, order=str(order), subok=subok, ndmin=ndmin)
        else:
            npdtype = dtype.as_numpy_dtype()
            arr = np.array(obj, npdtype, copy=copy, order=str(order), subok=subok, ndmin=ndmin)
        desc = data.create_datadescriptor(arr)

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
        state.add_nedge(rnode, wnode, Memlet.from_array(name, desc))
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
