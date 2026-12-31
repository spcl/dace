# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Helper functions for C++ code generation.
NOTE: The C++ code generator is currently located in cpu.py.
"""

import ast
import copy
import functools
import itertools
import math
import numbers
import re
import warnings
from collections.abc import Iterable, Sequence
from io import StringIO
from typing import IO, TYPE_CHECKING, Optional

import sympy as sp
from ordered_set import OrderedSet

import dace
from dace import cpf_lowering, data, dtypes, nodes, subsets, symbolic
from dace import memlet as mmlt
from dace.codegen import common, cppunparse
from dace.codegen.common import codeblock_to_cpp, find_incoming_edges, sym2cpp
from dace.codegen.dispatcher import DefinedType, VariableType
from dace.codegen.prettycode import CodeIOStream
from dace.config import Config
from dace.frontend.python import astutils
from dace.frontend.python.astutils import ExtNodeTransformer, rname, unparse
from dace.properties import LambdaProperty
from dace.sdfg import SDFG, SDFGState, is_devicelevel_gpu, propagation
from dace.sdfg import graph as gr
from dace.sdfg import utils as sdutil
from dace.sdfg.state import ControlFlowRegion, LoopRegion, StateSubgraphView, SymbolResolver

if TYPE_CHECKING:
    from dace.codegen.dispatcher import TargetDispatcher
    from dace.codegen.target import TargetCodeGenerator
    from dace.codegen.targets.framecode import DaCeCodeGenerator


def mangle_dace_state_struct_name(sdfg: SDFG | str) -> str:
    """This function creates a unique type name for the `SDFG`'s state `struct`.

    The function uses the `compiler.codegen_state_struct_suffix`
    configuration entry for deriving the type name of the state `struct`.

    :param sdfg:    The SDFG for which the name should be generated.
    """
    name = sdfg if isinstance(sdfg, str) else sdfg.name
    state_suffix = Config.get("compiler", "codegen_state_struct_suffix")
    type_name = f"{name}{state_suffix}"
    if not dtypes.validate_name(type_name):
        raise ValueError(f"The mangled type name `{type_name}` of the state struct of SDFG '{name}' is invalid.")
    return type_name


def const_scalar_by_value(dtype: dtypes.typeclass) -> bool:
    """Whether a read-only scalar of ``dtype`` binds by const value (``const T x``) instead of by const reference. True
    in standalone C, which has no references, and for an integer: read through a reference, tsvc s272's ``threshold``
    was loaded and converted to double in every iteration of a parallel loop, which AVX2 cannot vectorize."""
    return cpf_lowering.standalone_c() or dtype in dtypes.INTEGER_TYPES


def copy_expr(
    dispatcher,
    sdfg,
    data_name,
    memlet,
    is_write=None,  # Otherwise it's a read
    offset=None,
    relative_offset=True,
    name_override=None,
):
    data_desc = sdfg.arrays[data_name]
    ptrname = ptr(data_name, data_desc, sdfg, dispatcher.frame)
    if name_override is not None:
        ptrname = name_override
    if relative_offset:
        s = memlet.subset
        o = offset
    else:
        if offset is None:
            s = None
        elif not isinstance(offset, subsets.Subset):
            s = subsets.Range.from_indices(offset)
        else:
            s = offset
        o = None
    if s is not None:
        offset_cppstr = cpp_offset_expr(data_desc, subscripts_by_pointer(sdfg, s, framecode=dispatcher.frame), o)
    else:
        offset_cppstr = "0"
    dt = ""

    is_global = data_desc.lifetime.outlives_sdfg
    defined_types = None
    # Non-free symbol dependent Arrays due to their shape
    dependent_shape = (
        isinstance(data_desc, data.Array)
        and not isinstance(data_desc, data.View)
        and any(
            str(s) not in dispatcher.frame.symbols_and_constants(sdfg) for s in dispatcher.frame.free_symbols(data_desc)
        )
    )
    try:
        # NOTE: It is hard to get access to the view-edge here, so always check
        # the declared-arrays dictionary for Views.
        if dependent_shape or isinstance(data_desc, data.View):
            defined_types = dispatcher.declared_arrays.get(ptrname, is_global=is_global)
    except KeyError:
        pass
    if not defined_types:
        defined_types = dispatcher.defined_vars.get(ptrname, is_global=is_global)
    def_type, _ = defined_types
    if name_override is not None:
        expr = name_override
    else:
        expr = ptr(data_name, data_desc, sdfg, dispatcher.frame)

    add_offset = offset_cppstr != "0"

    if def_type in [DefinedType.Pointer, DefinedType.Object]:
        return "{}{}{}".format(dt, expr, f" + {offset_cppstr}" if add_offset else "")
    elif def_type == DefinedType.StreamArray:
        return f"{expr}[{offset_cppstr}]"
    elif def_type in [DefinedType.Scalar, DefinedType.Stream]:
        if add_offset:
            raise TypeError(f"Tried to offset address of scalar {data_name}: {offset_cppstr}")

        if def_type == DefinedType.Scalar:
            return f"{dt}&{expr}"
        else:
            return data_name
    else:
        return expr


def memlet_copy_to_absolute_strides(
    dispatcher: "TargetDispatcher",
    sdfg: SDFG,
    state: SDFGState,
    edge: gr.MultiConnectorEdge[mmlt.Memlet],
    src_node: nodes.AccessNode,
    dst_node: nodes.AccessNode,
    src_name_override: str | None = None,
    dst_name_override: str | None = None,
):
    memlet = edge.data
    copy_shape = memlet.subset.size_exact()
    src_nodedesc = src_node.desc(sdfg)
    dst_nodedesc = dst_node.desc(sdfg)
    src_expr, dst_expr = None, None

    # Take both source and destination subset into account for computing copy shape.
    src_subset = memlet.get_src_subset(edge, state)
    dst_subset = memlet.get_dst_subset(edge, state)
    is_src_write = not memlet._is_data_src

    if dispatcher is not None:
        src_expr = copy_expr(
            dispatcher,
            sdfg,
            src_node.data,
            memlet,
            is_write=is_src_write,
            offset=src_subset,
            relative_offset=False,
            name_override=src_name_override,
        )
        dst_expr = copy_expr(
            dispatcher,
            sdfg,
            dst_node.data,
            memlet,
            is_write=(not is_src_write),
            offset=dst_subset,
            relative_offset=False,
            name_override=dst_name_override,
        )
    if src_subset is None:
        src_subset = subsets.Range.from_array(src_nodedesc)
    if dst_subset is None:
        dst_subset = subsets.Range.from_array(dst_nodedesc)

    src_strides = src_subset.absolute_strides(src_nodedesc.strides)
    dst_strides = dst_subset.absolute_strides(dst_nodedesc.strides)

    # Try to turn into degenerate/strided ND copies
    result = ndcopy_to_strided_copy(
        copy_shape,
        src_nodedesc.shape,
        src_strides,
        dst_nodedesc.shape,
        dst_strides,
        memlet.subset,
        src_subset,
        dst_subset,
    )
    if result is not None:
        copy_shape, src_strides, dst_strides = result
    else:
        # If other_subset is defined, reduce its dimensionality by
        # removing the "empty" dimensions (size = 1) and filter the
        # corresponding strides out
        src_strides = [stride for stride, s in zip(src_strides, src_subset.size()) if s != 1] + src_strides[
            len(src_subset) :
        ]  # Include tiles
        if not src_strides:
            src_strides = [1]
        dst_strides = [stride for stride, s in zip(dst_strides, dst_subset.size()) if s != 1] + dst_strides[
            len(dst_subset) :
        ]  # Include tiles
        if not dst_strides:
            dst_strides = [1]
        copy_shape = [s for s in copy_shape if s != 1]
        if not copy_shape:
            copy_shape = [1]

    # Extend copy shape to the largest among the data dimensions,
    # and extend other array with the appropriate strides
    if len(dst_strides) != len(copy_shape) or len(src_strides) != len(copy_shape):
        if memlet.data == src_node.data:
            copy_shape, dst_strides = reshape_strides(src_subset, src_strides, dst_strides, copy_shape)
        elif memlet.data == dst_node.data:
            copy_shape, src_strides = reshape_strides(dst_subset, dst_strides, src_strides, copy_shape)

    return copy_shape, src_strides, dst_strides, src_expr, dst_expr


def is_cuda_codegen_in_device(framecode) -> bool:
    """
    Check the state of the (Experimental) CUDA code generator, whether it is inside device code.
    """
    from dace.codegen.targets.cuda import CUDACodeGen
    from dace.codegen.targets.experimental_cuda import ExperimentalCUDACodeGen

    if framecode is None:
        cuda_codegen_in_device = False
    else:
        for codegen in framecode.targets:
            if isinstance(codegen, (CUDACodeGen, ExperimentalCUDACodeGen)):
                cuda_codegen_in_device = codegen._in_device_code
                break
        else:
            cuda_codegen_in_device = False
    return cuda_codegen_in_device


def allocated_for_another_sdfg(name: str, desc: data.Data, sdfg: SDFG | None, framecode) -> bool:
    """Whether a transient is allocated by an SDFG other than ``sdfg``, so its name needs the SDFG prefix.

    GPU_Shared and Register data are kernel- resp. thread-scoped, so they cannot collide across nested SDFGs.
    """
    return (
        desc.transient
        and sdfg is not None
        and framecode is not None
        and (sdfg, name) in framecode.where_allocated
        and framecode.where_allocated[(sdfg, name)] is not sdfg
        and desc.storage not in (dtypes.StorageType.GPU_Shared, dtypes.StorageType.Register)
    )


def member_access(expr: str, struct: data.Structure, member: str) -> str:
    """
    Returns a C++ expression that accesses a member of a structure.

    :param expr: The C++ expression of the structure.
    :param struct: The data descriptor of the structure.
    :param member: The name of the member.
    :return: A C++ expression of the member.
    """
    operator = "->" if isinstance(struct.dtype, dtypes.pointer) else "."
    return f"{expr}{operator}{member}"


def ptr(name: str, desc: data.Data, sdfg: SDFG = None, framecode: "DaCeCodeGenerator" = None) -> str:
    """
    Returns a string that points to the data based on its name and descriptor. This is also the name with which the
    data is registered in the code generator (see ``DefinedMemlets``).

    :param name: Data name. Members of structures are separated by dots.
    :param desc: Data descriptor.
    :param sdfg: SDFG in which the data resides.
    :param framecode: Frame-code generator object.
    :return: C++ expression that can be used to access the data.
    """
    root, *members = name.split(".")
    if members and root in sdfg.arrays and isinstance(sdfg.arrays[root], data.Structure):
        struct = sdfg.arrays[root]
        expr = ptr(root, struct, sdfg, framecode)
        for member in members:
            expr = member_access(expr, struct, member)
            struct = struct.members[member]
        return expr

    if isinstance(desc, data.DistributedDescriptor):  # Skip CFG ID mangling for distributed descriptors
        name = desc.name
        if desc.transient and desc.lifetime.outlives_call and not is_cuda_codegen_in_device(framecode):
            return f"__state->{name}"
        return name

    # A reduction accumulator a map names through a local pointer (``ExperimentalCPUCodeGen.bind_reduction_aliases``)
    if framecode is not None and sdfg is not None and (sdfg.cfg_id, name) in framecode.reduction_aliases:
        return framecode.reduction_aliases[(sdfg.cfg_id, name)]

    # Special case: If memory is persistent and defined in this SDFG, add state
    # struct to name
    if desc.transient and desc.lifetime.outlives_call:
        if desc.storage == dtypes.StorageType.CPU_ThreadLocal:  # Use unambiguous name for thread-local arrays
            return f"__{sdfg.cfg_id}_{name}"
        elif not is_cuda_codegen_in_device(framecode):  # GPU kernels cannot access state
            # The program function may hold the pointer in a local constant
            pointer = framecode.function_pointers.get((sdfg, name)) if framecode is not None else None
            if pointer is not None:
                return pointer
            return f"__state->__{sdfg.cfg_id}_{name}"
        elif (sdfg, name) in framecode.where_allocated and framecode.where_allocated[(sdfg, name)] is not sdfg:
            return f"__{sdfg.cfg_id}_{name}"
    elif allocated_for_another_sdfg(name, desc, sdfg, framecode):
        # Array allocated for another SDFG, use unambiguous name
        return f"__{sdfg.cfg_id}_{name}"

    return name


def emit_memlet_reference(
    dispatcher: "TargetDispatcher",
    sdfg: SDFG,
    memlet: mmlt.Memlet,
    pointer_name: str,
    conntype: dtypes.typeclass,
    codegen: "TargetCodeGenerator",
    ancestor: int = 1,
    is_write: bool = None,
    use_offset: bool = False,
    const_read_only_array: bool = False,
) -> tuple[VariableType, str, str]:
    """
    Defines a reference to an existing memlet. Used in nested SDFG arguments and views.

    :return: A tuple of the form (type, name, value), where the value is a C++ expression.
    """
    desc = sdfg.arrays[memlet.data]
    dtype = conntype
    offset = cpp_offset_expr(desc, memlet.subset) if use_offset else "0"
    offset_expr = "[" + offset + "]"
    is_scalar = not isinstance(conntype, dtypes.pointer)
    ptrname = codegen.ptr(memlet.data, desc, sdfg, subset=memlet.subset, ancestor=ancestor, is_write=is_write)
    reference = False
    restrict = False

    # Get defined type (pointer, stream etc.) and change the type definition
    # accordingly.
    definitions = dispatcher.defined_vars
    if (
        isinstance(desc, data.Array)
        and not isinstance(desc, data.View)
        and any(str(s) not in dispatcher.frame.symbols_and_constants(sdfg) for s in dispatcher.frame.free_symbols(desc))
        and dispatcher.declared_arrays.has(ptrname, ancestor)
    ):
        definitions = dispatcher.declared_arrays
    defined_type, defined_dtype = definitions.get(ptrname, ancestor)
    # Data that cannot be written through the original variable cannot be written through the reference either
    read_only = definitions.is_read_only(ptrname, ancestor)

    datadef = ptrname
    expr_dtype = desc.dtype  # The type of the referenced expression

    if defined_type == DefinedType.Pointer:
        expr_dtype = defined_dtype.base_type
        if is_scalar:
            defined_type = DefinedType.Scalar
            read_only = read_only or is_write is False
            reference = not (is_write is False and const_scalar_by_value(conntype))
        else:
            # A scalar bound as a pointer further out is ``__restrict__``, and so is what takes its type
            restrict = desc.dtype == conntype.base_type and definitions.is_restrict(ptrname, ancestor)
            # constexpr arrays
            if memlet.data in dispatcher.frame.symbols_and_constants(sdfg):
                read_only = True
            elif is_write is False and const_read_only_array:
                # ``is_write`` is a direction at one node, not "never written in the callee".
                read_only = True
    elif defined_type == DefinedType.Scalar:
        dtype = defined_dtype if is_scalar else dtypes.pointer(defined_dtype)
        restrict = not is_scalar
        # A read-only scalar binds per const_scalar_by_value(); a written scalar keeps its reference
        by_value = (
            is_scalar and is_write is False and not isinstance(desc, data.Structure) and const_scalar_by_value(conntype)
        )
        if is_write is False and not isinstance(desc, data.Structure):
            read_only = True
        reference = is_scalar and not by_value
        defined_type = DefinedType.Scalar if is_scalar else DefinedType.Pointer
        offset_expr = ""
    elif defined_type in (DefinedType.Stream, DefinedType.Object):
        dtype = defined_dtype
        reference = True
        offset_expr = ""
        if not is_scalar:
            conntype = conntype.base_type
            is_scalar = True
    elif defined_type == DefinedType.StreamArray:
        # Stream array to stream (reference)
        if use_offset and memlet.subset.num_elements() == 1:
            reference = True
            dtype = defined_dtype
            is_scalar = True  # Avoid "&" in expression below
            conntype = conntype.base_type  # Avoid vector-esque casts
            defined_type = DefinedType.Stream
        else:
            # Stream array to stream array (pointer)
            dtype = defined_dtype
            defined_type = DefinedType.StreamArray
    else:
        raise TypeError(f'Unsupported memlet type "{defined_type.name}"')

    # Cast as necessary
    expr = codegen.make_ptr_vector_cast(datadef + offset_expr, expr_dtype, conntype, is_scalar, defined_type)

    # Register defined variable
    dispatcher.defined_vars.add(
        pointer_name, defined_type, dtype, allow_shadowing=True, read_only=read_only, restrict=restrict
    )

    return VariableType(dtype, read_only, reference, restrict), pointer_name, expr


def reshape_strides(subset, strides, original_strides, copy_shape):
    """Helper function that reshapes a shape to the given strides."""
    # TODO(later): Address original strides in the computation of the
    #              result strides.
    original_copy_shape = subset.size()
    dims = len(copy_shape)

    reduced_tile_sizes = [ts for ts, s in zip(subset.tile_sizes, original_copy_shape) if s != 1]
    reduced_tile_sizes += [1] * (dims - len(reduced_tile_sizes))  # Pad the remainder with 1s to maintain dimensions.

    reshaped_copy = copy_shape + [ts for ts in subset.tile_sizes if ts != 1]
    reshaped_copy[: len(copy_shape)] = [symbolic.py_floor(s, ts) for s, ts in zip(copy_shape, reduced_tile_sizes)]

    new_strides = [0] * len(reshaped_copy)
    elements_remaining = functools.reduce(sp.Mul, copy_shape, 1)
    tiledim = 0
    for i in range(len(copy_shape)):
        new_strides[i] = elements_remaining / reshaped_copy[i]
        elements_remaining = new_strides[i]
        if reduced_tile_sizes[i] != 1:
            new_strides[dims + tiledim] = elements_remaining / reshaped_copy[dims + tiledim]
            elements_remaining = new_strides[dims + tiledim]
            tiledim += 1

    return reshaped_copy, new_strides


def _is_c_contiguous(shape, strides):
    """
    Returns True if the strides represent a non-padded, C-contiguous (last
    dimension contiguous) array.
    """
    computed_strides = tuple(data._prod(shape[i + 1 :]) for i in range(len(shape)))
    return tuple(strides) == computed_strides


def _is_contiguous_run(subset: subsets.Subset, strides: list[symbolic.SymbolicType]) -> bool:
    """Whether ``subset``, addressed with the given absolute (step-including) strides, is one uninterrupted run of
    memory (see :func:`dace.subsets.contiguous_run_length`)."""
    if not isinstance(subset, subsets.Range) or any((ts == 1) != True for ts in subset.tile_sizes):
        return False
    return subsets.contiguous_run_length(subset.size(), strides[: subset.dims()]) is not None


def ndcopy_to_strided_copy(
    copy_shape,
    src_shape,
    src_strides,
    dst_shape,
    dst_strides,
    subset,
    src_subset,
    dst_subset,
):
    """Detects situations where an N-dimensional copy can be degenerated into
    a (faster) 1D copy or 2D strided copy. Returns new copy
    dimensions and offsets to emulate the requested copy.

    :return: a 3-tuple: copy_shape, src_strides, dst_strides
    """

    # Cannot degenerate tiled copies
    if isinstance(subset, subsets.Range) and any(ts != 1 for ts in subset.tile_sizes):
        return None

    # If the copy is contiguous, the difference between the first and last
    # pointers should be the shape of the copy
    first_src_index = src_subset.at([0] * src_subset.dims(), src_strides)
    first_dst_index = dst_subset.at([0] * dst_subset.dims(), dst_strides)
    last_src_index = src_subset.at([d - 1 for d in src_subset.size()], src_strides)
    last_dst_index = dst_subset.at([d - 1 for d in dst_subset.size()], dst_strides)
    copy_length = functools.reduce(lambda x, y: x * y, copy_shape)
    src_copylen = last_src_index - first_src_index + 1
    dst_copylen = last_dst_index - first_dst_index + 1

    # Make expressions symbolic and simplify
    copy_length = symbolic.pystr_to_symbolic(copy_length).simplify()
    src_copylen = symbolic.pystr_to_symbolic(src_copylen).simplify()
    dst_copylen = symbolic.pystr_to_symbolic(dst_copylen).simplify()

    # Whether each side is one run of memory (then its span is the run). Comparing the span with the volume is not
    # enough: overlapping strides can match the volume without being contiguous; nor is contiguity: a broadcast
    # source is one run of fewer elements than the copy.
    src_contiguous = _is_contiguous_run(src_subset, src_strides)
    dst_contiguous = _is_contiguous_run(dst_subset, dst_strides)

    # Detect 1D copies. The first condition is the general one, whereas the
    # second one applies when the arrays are completely equivalent in strides
    # and shapes to the copy. The second condition is there because sometimes
    # the symbolic math engine fails to produce the same expressions for both
    # arrays.
    if tuple(src_strides) == tuple(dst_strides) and (
        (src_contiguous and dst_contiguous and src_copylen == copy_length and dst_copylen == copy_length)
        or (tuple(src_shape) == tuple(copy_shape) and tuple(dst_shape) == tuple(copy_shape))
    ):
        # Emit 1D copy of the whole array
        return [src_copylen], [1], [1]
    # Another case of non-strided 1D copy: all indices match and the source is
    # one run, as well as match in contiguity and padding
    elif (
        first_src_index == first_dst_index
        and last_src_index == last_dst_index
        and src_contiguous
        and copy_length == src_copylen
        and _is_c_contiguous(src_shape, src_strides)
        and _is_c_contiguous(dst_shape, dst_strides)
    ):
        # Emit 1D copy of the whole array
        return [src_copylen], [1], [1]
    # 1D strided copy
    elif sum([0 if c == 1 else 1 for c in copy_shape]) == 1 and len(src_subset) == len(dst_subset):
        # Find the copied dimension:
        # In copy shape
        copydim = next(i for i, c in enumerate(copy_shape) if c != 1)

        # In source strides
        src_copy_shape = src_subset.size_exact()
        if copy_shape == src_copy_shape:
            srcdim = copydim
        else:
            # A broadcast source (all-ones shape -- e.g. a Scalar splat into a
            # width-W tile) has no single strided dimension this 1D fast path can
            # name. Decline (return None) so the caller falls back to the general
            # ND-copy emitter, which handles the degenerate/zero source stride.
            # (Guards the bare ``next``, which otherwise raises StopIteration.)
            srcdim = next((i for i, c in enumerate(src_copy_shape) if c != 1), None)
            if srcdim is None:
                return None

        # In destination strides
        dst_copy_shape = dst_subset.size_exact()
        if copy_shape == dst_copy_shape:
            dstdim = copydim
        else:
            dstdim = next((i for i, c in enumerate(dst_copy_shape) if c != 1), None)
            if dstdim is None:
                return None

        # Return new copy
        return [copy_shape[copydim]], [src_strides[srcdim]], [dst_strides[dstdim]]
    else:
        return None


def cpp_offset_expr(d: data.Data, subset_in: subsets.Subset, offset=None, packed_veclen=1, indices=None) -> str:
    """Creates a C++ expression that can be added to a pointer in order
    to offset it to the beginning of the given subset and offset.

    :param d: The data structure to use for sizes/strides.
    :param subset_in: The subset to offset by.
    :param offset: An additional list of offsets or a Subset object
    :param packed_veclen: If packed types are targeted, specifies the
                          vector length that the final offset should be
                          divided by.
    :param indices: A tuple of indices to use for expression.
    :param codegen: Optional code generator to adjust subset.
    :return: A string in C++ syntax with the correct offset
    """
    # Offset according to parameters, then offset according to array
    if offset is not None:
        subset = subset_in.offset_new(offset, False)
        subset.offset(d.offset, False)
    else:
        subset = subset_in.offset_new(d.offset, False)

    # Obtain start range from offsetted subset
    indices = indices or ([0] * len(d.strides))

    index = subset.at(indices, d.strides)
    if packed_veclen > 1:
        index /= packed_veclen

    printed = sym2cpp(index)
    return f"(int64_t)({printed})" if prints_floating(index) else printed


def prints_floating(index: symbolic.SymbolicType) -> bool:
    """Whether ``index`` may be a ``double`` in C++: it holds a floating number (``ipow(2.0, i)``), or a power with a
    non-constant exponent that was not lowered to ``ipow``, which prints as ``pow``."""
    if not isinstance(index, sp.Basic):
        return False
    return index.has(sp.Float) or any(not power.exp.is_Integer for power in index.atoms(sp.Pow))


def containers_by_pointer(
    sdfg: SDFG,
    expr,
    codegen: Optional["TargetCodeGenerator"] = None,
    framecode: Optional["DaCeCodeGenerator"] = None,
):
    """``expr`` with each container it reads (``i + off[0]``) spelled as the generated code names it.

    An index is printed by name, so a persistent container (``__state->__0_off``) came out as a bare ``off`` that
    nothing declares: QE ``vexx_bp_k_gpu``'s host-staged ``ofsbeta_host`` inside ``deexx[.. + ofsbeta_host[k]]``.
    """
    if not isinstance(expr, sp.Basic):
        return expr
    accesses = {}
    for atom in expr.atoms(symbolic.Subscript):
        name = str(atom.args[0])
        desc = sdfg.arrays.get(name)
        if desc is None or isinstance(desc, data.Scalar):
            continue
        if codegen is not None:
            pointer = codegen.ptr(name, desc, sdfg)
        else:
            pointer = ptr(name, desc, sdfg, framecode=framecode)
        indices = [containers_by_pointer(sdfg, ix, codegen, framecode) for ix in atom.args[1:]]
        # The generated array is one-dimensional: ``off[i, j]`` would index with C++'s comma operator
        if len(indices) > 1:
            element = subsets.Range.from_indices(indices).offset_new(desc.offset, False)
            indices = [element.at([0] * len(indices), desc.strides)]
        if pointer != name or len(atom.args) > 2:
            accesses[atom] = symbolic.Subscript(sp.Symbol(pointer), *indices)
    return expr.xreplace(accesses) if accesses else expr


def subscripts_by_pointer(
    sdfg: SDFG,
    subset,
    codegen: Optional["TargetCodeGenerator"] = None,
    framecode: Optional["DaCeCodeGenerator"] = None,
):
    """``subset`` with every bound passed through :func:`containers_by_pointer`."""
    if not isinstance(subset, subsets.Range):
        return subset
    ranges = [tuple(containers_by_pointer(sdfg, b, codegen, framecode) for b in dim) for dim in subset.ranges]
    return subset if ranges == subset.ranges else subsets.Range(ranges)


def cpp_array_expr(
    sdfg,
    memlet,
    with_brackets=True,
    offset=None,
    relative_offset=True,
    packed_veclen=1,
    use_other_subset=False,
    indices=None,
    referenced_array=None,
    codegen: Optional["TargetCodeGenerator"] = None,
    framecode: Optional["DaCeCodeGenerator"] = None,
):
    """Converts a Range object to a C++ array access string."""
    subset = memlet.subset if not use_other_subset else memlet.other_subset
    subset = subscripts_by_pointer(sdfg, subset, codegen, framecode)
    s = subset if relative_offset else subsets.Range.from_indices(offset)
    o = offset if relative_offset else None
    desc = sdfg.arrays[memlet.data] if referenced_array is None else referenced_array
    offset_cppstr = cpp_offset_expr(desc, s, o, packed_veclen, indices=indices)

    if with_brackets:
        if codegen is not None:
            ptrname = codegen.ptr(memlet.data, desc, sdfg, memlet.subset)
        else:
            ptrname = ptr(memlet.data, desc, sdfg, framecode=framecode)
        if offset_cppstr == "0" and cpf_lowering.dereferenced_out_parameter(sdfg, desc):
            return f"*{ptrname}"
        return f"{ptrname}[{offset_cppstr}]"
    else:
        return offset_cppstr


def make_ptr_vector_cast(dst_expr, dst_dtype, src_dtype, is_scalar, defined_type):
    """
    Converts an expression to another type, by taking its address if a pointer to it is requested, or by casting the
    pointer otherwise. Casts are used mostly in vector types.

    :param dst_expr: The C++ expression to convert, which must have an address.
    :param dst_dtype: The type of ``dst_expr``.
    :param src_dtype: The requested type.
    :param is_scalar: True if a value is requested, False if a pointer is.
    :param defined_type: How the data in ``dst_expr`` is defined.
    :return: The converted C++ expression.
    """
    if src_dtype == dst_dtype:
        return dst_expr
    if is_scalar:
        return f"*({dtypes.pointer(src_dtype).ctype})(&{dst_expr})"
    if src_dtype.base_type != dst_dtype:
        return f"({src_dtype.ctype})(&{dst_expr})"
    if defined_type == DefinedType.Pointer:
        return f"&{dst_expr}"
    return dst_expr


def cpp_ptr_expr(
    sdfg,
    memlet,
    defined_type,
    offset=None,
    relative_offset=True,
    use_other_subset=False,
    indices=None,
    codegen: "TargetCodeGenerator" = None,
):
    """Converts a memlet to a C++ pointer expression."""
    subset = memlet.subset if not use_other_subset else memlet.other_subset
    s = subset if relative_offset else subsets.Range.from_indices(offset)
    o = offset if relative_offset else None
    desc = sdfg.arrays[memlet.data]
    if isinstance(indices, str):
        offset_cppstr = indices
    else:
        offset_cppstr = cpp_offset_expr(desc, subscripts_by_pointer(sdfg, s, codegen), o, indices=indices)
    dname = codegen.ptr(memlet.data, desc, sdfg, memlet.subset)

    if defined_type == DefinedType.Scalar:
        dname = "&" + dname

    if offset_cppstr == "0":
        return dname
    else:
        return f"{dname} + {offset_cppstr}"


def nested_writes(node: nodes.NestedSDFG, connector: str) -> Iterable[tuple[nodes.Node, mmlt.Memlet]]:
    """The producer and innermost memlet of every write of output ``connector`` inside ``node``."""
    for state in node.sdfg.states():
        for written in state.data_nodes():
            if written.data == connector:
                yield from writes_into(state, written)


def writes_into(state: SDFGState, written: nodes.AccessNode) -> Iterable[tuple[nodes.Node, mmlt.Memlet]]:
    """:func:`nested_writes` of one access node, followed through views and nested SDFGs."""
    for edge in state.in_edges(written):
        if edge.data.is_empty():
            continue
        for leaf in state.memlet_tree(edge).leaves():
            source = leaf.src
            if leaf.data.wcr is None and isinstance(source, nodes.NestedSDFG):
                yield from nested_writes(source, leaf.src_conn)
            elif (
                leaf.data.wcr is None
                and isinstance(source, nodes.AccessNode)
                and isinstance(state.sdfg.arrays[source.data], data.View)
                and sdutil.get_view_edge(state, source) is leaf
            ):
                yield from writes_into(state, source)
            else:
                yield source, leaf.data


def lost_output_wcr(state: SDFGState, node: nodes.NestedSDFG) -> list[gr.MultiConnectorEdge]:
    """The output edges of ``node`` with a write-conflict resolution that no write inside has: conflicts are resolved
    at the write, so the nested SDFG would overwrite the target. Accepted are a connector that a C++ tasklet writes, a
    target that the nested SDFG also reads, and, where no other write can meet this one, a connector whose old value
    the nested SDFG reads first: in each, the body may update the target itself."""
    read = {edge.data.data for edge in state.in_edges(node) if not edge.data.is_empty()}
    lost = []
    for edge in state.out_edges(node):
        if edge.data.is_empty() or edge.data.wcr is None or edge.data.data in read:
            continue
        writes = list(nested_writes(node, edge.src_conn))
        if (
            writes
            and all(
                memlet.wcr is None
                and not (isinstance(source, nodes.Tasklet) and source.language == dtypes.Language.CPP)
                for source, memlet in writes
            )
            and (is_write_conflicted(state, edge) or not reads_old_value(node.sdfg, edge.src_conn))
        ):
            lost.append(edge)
    return lost


def reads_old_value(body: SDFG, name: str) -> bool:
    """Whether ``body`` reads ``name`` before it has written it."""
    # Avoid import loop
    from dace.transformation.passes.scalar_fission import Accesses, AccessIndex, CarriedDefinition

    # By container, not by element: a copy that names only its destination has no source subset to compare
    return CarriedDefinition(Accesses(name), AccessIndex(body)).exposed(body)


def _check_range_conflicts(subset, a, itersym, b, step):
    found = False
    if isinstance(step, symbolic.SymExpr):
        step = step.approx
    for rb, rend, _ in subset.ndrange():
        m = rb.match(a * itersym + b)
        if m is None:
            continue
        if (m[a] >= 1) != True:
            continue
        if rend != rb:
            if isinstance(rb, symbolic.SymExpr):
                rb = rb.approx
            if isinstance(rend, symbolic.SymExpr):
                rend = rend.approx

            # If False or indeterminate, the range may
            # overlap across iterations
            if ((rend - rb) >= m[a] * step) != False:
                continue

            m = rend.match(a * itersym + b)
            if m is None:
                continue
            if (m[a] >= 1) != True:
                continue
        found = True
        break
    return found


def _check_map_conflicts(map, edge, subset: subsets.Subset | None = None):
    return not write_conflicted_map_params(map, edge, subset)


def _check_neighbor_conflicts(dfg, edge):
    """
    Checks for other memlets writing to edges that may overlap in subsets.

    Returns True if there are no conflicts, False if there may be.
    """
    outer = propagation.propagate_memlet(dfg, edge.data, edge.dst, False)
    # Facts outside the map
    facts = SymbolResolver().facts_at(dfg, dfg.entry_node(edge.dst))
    siblings = dfg.in_edges(edge.dst)
    for sibling in siblings:
        if sibling is edge:
            continue
        if sibling.data.data != edge.data.data:
            continue
        # The same elements in every iteration, owned by that iteration: the two writes meet only inside it, in the
        # order its dataflow gives them (an inlined body that seeds a row, then accumulates into it)
        if sibling.data.subset == edge.data.subset and _check_map_conflicts(edge.dst.map, sibling):
            continue
        # Check if there is definitely no overlap in the propagated memlet
        sibling_outer = propagation.propagate_memlet(dfg, sibling.data, edge.dst, False)
        if subsets.intersects(outer.subset, sibling_outer.subset, facts) is symbolic.Truth.FALSE:
            # In that case, continue
            continue

        # Other cases are indeterminate and will be atomic
        return False
    # No overlaps in current scope
    return True


def write_conflicted_map_params(map, edge, subset: subsets.Subset | None = None):
    """The parameters of ``map`` whose iterations may write the same element through ``edge``.

    :param map: the map whose iterations are checked against each other.
    :param edge: the write edge entering the map's exit.
    :param subset: what the edge writes per iteration, when that is tighter than its own subset (see
                   :func:`nested_write_target`); ``None`` reads the edge's subset.
    """
    result = []
    written = edge.data.subset if subset is None else subset
    # Symbol identity includes the dtype, so the iterator must be the instance the subset carries.
    itersyms = symbolic.symbols_in([written])
    for itervar, (_, _, mapskip) in zip(map.params, map.range):
        itersym = symbolic.resolve_symbol(itervar, itersyms)
        a = sp.Wild("a", exclude=[itersym])
        b = sp.Wild("b", exclude=[itersym])
        if not _check_range_conflicts(written, a, itersym, b, mapskip):
            result.append(itervar)

    return result


def nested_write_target(
    inner_sdfg: SDFG,
    nsdfg: nodes.NestedSDFG,
    name: str,
    inner_subset: subsets.Subset,
    outer_edge: gr.MultiConnectorEdge,
) -> subsets.Range | None:
    """What a nested SDFG writes through its connector ``name``, in the index space of the outer array.

    The memlet on the connector's outer edge is the WINDOW the body may touch, and propagation only
    ever keeps its minima (``unsqueeze_memlet(..., preserve_minima=True)``): the window is where the
    body's index 0 sits, so it cannot move without re-offsetting every access inside. A body that
    writes one element per iteration of the map around it therefore still shows a prefix window --
    lavamd's per-row reduction writes ``__rdo0[_loop_it_1]`` and its edge reads
    ``__rdo0[0:_loop_it_1 + 1]`` -- and checked against the map, that window overlaps between
    iterations, so every accumulation became a compare-and-swap loop. Translating the body's own
    write to outer indices asks the question about the element the body actually writes.

    Only when the translation is exact:

    * every write to ``name`` anywhere in the body (a nested SDFG's write included) targets the
      same ``inner_subset``, so no other write in the body can meet another iteration's;
    * the inner array steps through memory like the outer one (same rank, strides and offset after the
      symbol mapping), so inner index ``i`` is outer ``i``;
    * every symbol in ``inner_subset`` is handed in through the symbol mapping and is not
      reassigned inside the body, so it holds the value the outer map sees.

    :param inner_sdfg: the nested SDFG's graph.
    :param nsdfg: the nested SDFG node.
    :param name: the connector (the inner array) the write goes through.
    :param inner_subset: the subset the write reaches inside the body.
    :param outer_edge: the connector's edge in the parent state.
    :returns: the written subset in outer indices, or ``None`` when it cannot be shown exact.
    """
    window = outer_edge.data.subset
    if not isinstance(inner_subset, subsets.Range) or not isinstance(window, subsets.Range):
        return None
    if len(inner_subset) != len(window) or any(step != 1 for _, _, step in window):
        return None
    parent_sdfg = nsdfg.sdfg.parent_sdfg if nsdfg.sdfg is not None else None
    if parent_sdfg is None or outer_edge.data.data not in parent_sdfg.arrays:
        return None
    inner_strides = inner_sdfg.arrays[name].strides
    outer_strides = parent_sdfg.arrays[outer_edge.data.data].strides
    if len(inner_strides) != len(outer_strides):
        return None
    mapping = {symbolic.pystr_to_symbolic(k): symbolic.pystr_to_symbolic(v) for k, v in nsdfg.symbol_mapping.items()}
    for inner_stride, outer_stride in zip(inner_strides, outer_strides):
        renamed = sp.sympify(symbolic.pystr_to_symbolic(inner_stride)).subs(mapping, simultaneous=True)
        if renamed != outer_stride and symbolic.equal(renamed, outer_stride) is not True:
            return None
    free = {str(s) for s in inner_subset.free_symbols}
    if not free <= set(nsdfg.symbol_mapping.keys()):
        return None
    if any(free & set(ie.data.assignments.keys()) for ie in inner_sdfg.all_interstate_edges()):
        return None
    for region in inner_sdfg.all_control_flow_regions():
        if isinstance(region, LoopRegion) and region.loop_variable in free:
            return None
    for state in inner_sdfg.states():
        for node in state.data_nodes():
            if node.data != name:
                continue
            for wedge in state.in_edges(node):
                if wedge.data.is_empty():
                    continue
                if wedge.data.get_dst_subset(wedge, state) != inner_subset:
                    return None
    # The connector is the outer container (nested SDFG contract), so inner indices are outer ones; a connector
    # keeping an offset of its own addresses another index space, which is not translated here.
    if list(inner_sdfg.arrays[name].offset) != list(parent_sdfg.arrays[outer_edge.data.data].offset):
        return None
    translated = mmlt.Memlet(data=outer_edge.data.data, subset=copy.deepcopy(inner_subset))
    translated.replace(nsdfg.symbol_mapping)
    return translated.subset


def lanes_sharing(state, node, written):
    """The thread-block map around ``node``, nested SDFGs included, two of whose lanes may write one element of
    ``written``, the subset that ``node`` writes, or ``None``.

    :param written: ``None`` where the memlet does not say which elements it writes: no lane has its own then.
    """
    inner: list[tuple] = []  # (parameter, begin, end, step) of the maps between the write and the lanes, inside out
    while node is not None:
        scope = state.entry_node(node)
        while scope is not None:
            if isinstance(scope, nodes.MapEntry):
                if scope.map.schedule == dtypes.ScheduleType.GPU_ThreadBlock:
                    if scope.map.range.num_elements() != 1 and not lane_owned(written, scope.map, inner):
                        return scope
                else:
                    inner.extend((param, *rng) for param, rng in zip(scope.map.params, scope.map.range))
            scope = state.entry_node(scope)
        sdfg = state.parent
        node, state = sdfg.parent_nsdfg_node, sdfg.parent
        if node is not None:
            # The names of the outer SDFG, where its lanes are
            written = renamed_subset(written, node.symbol_mapping)
            inner = [(param, *renamed_subset(subsets.Range([rng]), node.symbol_mapping)[0]) for param, *rng in inner]
    return None


def renamed_subset(subset, mapping):
    """``subset`` with the symbols of ``mapping`` replaced, ``None`` staying ``None``."""
    if subset is None:
        return None
    memlet = mmlt.Memlet(data="renamed", subset=copy.deepcopy(subset))
    memlet.replace(mapping)
    return memlet.subset


def lane_owned(written, lanes, inner: list[tuple]) -> bool:
    """Whether each lane of the map ``lanes`` writes elements of its own of ``written``.

    A parameter of an ``inner`` map counts for a parameter of the lanes where its values are the lane's own: they start
    at the lane (plus what no lane changes) and either count up and end before the next lane starts, as in a tiled map, or step by a
    multiple of the range the lanes span. A dimension that names any other inner parameter separates no lanes.
    """
    from dace.transformation.passes.analysis.owner_axes import owned_by_iteration  # imports this module

    if written is None:
        return False
    lane_steps = {param: step for param, (_, _, step) in zip(lanes.params, lanes.range.ndrange())}
    inner_params = {param for param, *_ in inner}
    # Parameter -> (the first value, how far the others reach above it, the lane parameter or ``None`` for a stride)
    homes: dict[str, tuple] = {}
    for param, begin, end, step in reversed(inner):  # outermost first
        begin, end = (symbolic.pystr_to_symbolic(symbolic.as_expr(bound)) for bound in (begin, end))
        outer = [s for s in begin.free_symbols if str(s) in lane_steps or str(s) in inner_params]
        if len(outer) != 1:
            continue
        name = str(outer[0])
        offset = symbolic.simplify(begin - outer[0])
        if any(str(s) in lane_steps or str(s) in inner_params for s in offset.free_symbols):
            continue
        if name in lane_steps:
            first, below, lane = begin, 0, name
        elif name in homes and homes[name][2] is not None:
            first, below, lane = homes[name][0] + offset, homes[name][1], homes[name][2]
        else:
            continue
        ends = end.args if isinstance(end, sp.Min) else (end,)
        widths = [width for width in (symbolic.simplify(bound - begin) for bound in ends) if width.is_Integer]
        if widths and (step > 0) == True and (below + min(widths) < lane_steps[lane]) == True:
            homes[param] = (first, below + min(widths), lane)
        elif (
            name in lane_steps
            and symbolic.equal(sp.Mod(step, lanes.range.num_elements() * lane_steps[name]), 0) is True
        ):
            homes[param] = (first, 0, None)

    dimensions = []
    for begin, end, step in written.ndrange():
        begin, end = (symbolic.pystr_to_symbolic(symbolic.as_expr(bound)) for bound in (begin, end))
        named = [s for s in begin.free_symbols | end.free_symbols if str(s) in inner_params]
        if named:
            # One value of one parameter, moved by what no lane changes
            rest = symbolic.simplify(begin - named[0])
            if (
                len(named) > 1
                or str(named[0]) not in homes
                or symbolic.equal(begin, end) is not True
                or any(str(s) in lane_steps or str(s) in inner_params for s in rest.free_symbols)
            ):
                begin = end = sp.Integer(0)  # Every lane may write here
            else:
                begin = end = homes[str(named[0])][0] + rest
        dimensions.append((begin, end, step))
    ranges = dict(zip(lanes.params, lanes.range.ndrange()))
    return owned_by_iteration(subsets.Range(dimensions), lanes.params, ranges, allow_slice=True)


def is_write_conflicted(dfg, edge, datanode=None, sdfg_schedule=None):
    """
    Detects whether a write-conflict-resolving edge can be emitted without
    using atomics or critical sections.
    """
    return is_write_conflicted_with_reason(dfg, edge, datanode, sdfg_schedule) is not None


def is_write_conflicted_with_reason(dfg, edge, datanode=None, sdfg_schedule=None):
    """
    Detects whether a write-conflict-resolving edge can be emitted without
    using atomics or critical sections, returning the node or SDFG that caused
    the decision.

    :return: None if the conflict is nonatomic, otherwise returns the scope entry
             node or SDFG that caused the decision to be made.
    """

    if edge.data.wcr_nonatomic or edge.data.wcr is None:
        return None

    # If it's an entire SDFG, it's probably write-conflicted
    if isinstance(dfg, SDFG):
        if datanode is None:
            return dfg
        in_edges = find_incoming_edges(datanode, dfg)
        if len(in_edges) != 1:
            return dfg
        if isinstance(in_edges[0].src, nodes.ExitNode) and (
            in_edges[0].src.map.schedule == dtypes.ScheduleType.Sequential
            or in_edges[0].src.map.schedule == dtypes.ScheduleType.Snitch
        ):
            return None
        return dfg
    elif isinstance(dfg, gr.SubgraphView):
        dfg = dfg.graph

    # Traverse memlet path to determine conflicts.
    # If no conflicts will occur, write without atomics
    # (e.g., if the array has been defined in a non-parallel schedule context)
    followed_view_edges = OrderedSet()
    # What the body of the nested SDFG just left writes, in this graph's indices; the edge leaving
    # that nested SDFG only carries the connector's window (see ``nested_write_target``).
    nested_target = None
    while edge is not None:
        path = dfg.memlet_path(edge)
        for e in path:
            if isinstance(e.dst, nodes.ExitNode) and (
                e.dst.map.schedule != dtypes.ScheduleType.Sequential
                and e.dst.map.schedule != dtypes.ScheduleType.Snitch
            ):
                if not _check_neighbor_conflicts(dfg, e):
                    return e.dst
                written = nested_target if isinstance(e.src, nodes.NestedSDFG) else None
                if _check_map_conflicts(e.dst.map, e, written):
                    # This map is parallel w.r.t. WCR
                    # print('PAR: Continuing from map')
                    continue
                # print('SEQ: Map is conflicted')
                return dfg.entry_node(e.dst)
            # Should never happen (no such thing as write-conflicting reads)
            if isinstance(e.src, nodes.EntryNode) and e.src.map.schedule != dtypes.ScheduleType.Sequential:
                warnings.warn("Unexpected WCR path to have write-conflicting reads")
                return e.src

        sdfg = dfg.parent
        dst = path[-1].dst
        # Unexpected case
        if not isinstance(dst, nodes.AccessNode):
            warnings.warn("Unexpected WCR path to not end in access node")
            return dst

        # A write through a view conflicts on the viewed container, through a map exit too
        viewed = sdutil.get_last_view_node(dfg, dst)
        if isinstance(sdfg.arrays[dst.data], data.View):
            # The ``views`` edge can leave through a map exit -- inlining a nested SDFG puts one
            # there. ``get_last_view_node`` resolves the container at the far end and skips that
            # exit, so the edge is followed here to let the loop above see the scopes on the way.
            view_edge = sdutil.get_view_edge(dfg, dst)
            if view_edge is not None and view_edge.src is dst and view_edge not in followed_view_edges:
                followed_view_edges.add(view_edge)
                edge = view_edge
                continue
        dst = viewed or dst

        if dfg.in_degree(dst) > 0:
            facts = SymbolResolver().facts_at(dfg, dst)
            for x, y in itertools.combinations(dfg.in_edges(dst), 2):
                # One node's writes are ordered by its own body; a map's iterations by the map check above
                if x.src is y.src:
                    continue
                x, y = x.data.subset, y.data.subset
                if subsets.intersects(x, y, facts) is not symbolic.Truth.FALSE:
                    return dst

        # If this is a nested SDFG and the access leads outside
        if not sdfg.arrays[dst.data].transient:
            if sdfg.parent_nsdfg_node is not None:
                inner_state = dfg
                last = path[-1]
                dfg = sdfg.parent
                nsdfg = sdfg.parent_nsdfg_node
                edge = next(iter(dfg.out_edges_by_connector(nsdfg, dst.data)))
                # Through a view the last edge indexes the view, not the connector.
                nested_target = None
                if last.dst is dst:
                    nested_target = nested_write_target(
                        sdfg, nsdfg, dst.data, last.data.get_dst_subset(last, inner_state), edge
                    )
            else:
                break
        else:
            # Memlet path ends here, transient. A device container is still one for all lanes of a thread block
            if sdfg.arrays[dst.data].storage in (dtypes.StorageType.GPU_Global, dtypes.StorageType.GPU_Shared):
                # What one iteration writes, in this graph's indices
                written = nested_target if isinstance(path[0].src, nodes.NestedSDFG) else None
                if written is None:
                    written = path[0].data.get_dst_subset(path[0], dfg)
                lanes = lanes_sharing(dfg, path[0].src, written)
                if lanes is not None:
                    return lanes
            edge = None
            # print('PAR: Reached transient')
            return None

    return None


class LambdaToFunction(ast.NodeTransformer):
    def visit_Lambda(self, node: ast.Lambda):
        newbody = [ast.Return(value=node.body)]
        newnode = ast.FunctionDef(name="_anonymous", args=node.args, body=newbody, decorator_list=[])
        newnode = ast.copy_location(newnode, node)
        return ast.fix_missing_locations(newnode)


def unparse_cr_split(sdfg, wcr_ast):
    """Parses various types of WCR functions, returning a 2-tuple of body (in
    C++), and a list of arguments."""
    if isinstance(wcr_ast, ast.Lambda):
        # Convert the lambda expression into a function that we can parse
        funcdef = LambdaToFunction().visit(wcr_ast)
        return unparse_cr_split(sdfg, funcdef)
    elif isinstance(wcr_ast, ast.FunctionDef):
        # Process data structure initializers
        sinit = StructInitializer(sdfg)
        body = [sinit.visit(stmt) for stmt in wcr_ast.body]

        # Construct a C++ lambda function out of a function
        args = [n.arg for n in wcr_ast.args.args]
        return cppunparse.cppunparse(body, expr_semicolon=False), args
    elif isinstance(wcr_ast, ast.Module):
        return unparse_cr_split(sdfg, wcr_ast.body[0].value)
    elif isinstance(wcr_ast, str):
        return unparse_cr_split(sdfg, LambdaProperty.from_string(wcr_ast))
    else:
        raise NotImplementedError("INVALID TYPE OF WCR: " + type(wcr_ast).__name__)


class WcrOperandSubstitution(ast.NodeTransformer):
    """Replace a WCR's parameters by the caller's operand text, printed as verbatim identifiers."""

    def __init__(self, mapping: dict[str, str]):
        self.mapping = mapping

    def visit_Name(self, node: ast.Name):
        replacement = self.mapping.get(node.id)
        return ast.Name(id=replacement, ctx=node.ctx) if replacement is not None else node


def unparse_cr_inline(sdfg, wcr_ast, operands: tuple[str, str]) -> str:
    """The WCR body as one plain C expression, its parameters replaced by ``operands``.

    :func:`unparse_cr` builds a C++ lambda, which the C dialect cannot spell. Substituting at the
    AST instead leaves an expression both dialects accept, and reproduces
    ``wcr_custom<T>::reduce`` (``*ptr = wcr(*ptr, value)``) exactly. Each operand is pasted where
    its parameter stood, so a body naming a parameter twice loads it twice -- which is what the
    functor does as well, the operands being a dereference and a local.

    :param sdfg: the SDFG owning the WCR, for struct initializers.
    :param wcr_ast: the conflict resolution, as a lambda string or AST.
    :param operands: the C text for the accumulator and the incoming value, already parenthesised.
    :returns: the substituted body, without a trailing semicolon.
    :raises NotImplementedError: if the WCR is not a single ``return`` of one expression.
    """
    node = wcr_ast
    if isinstance(node, str):
        node = LambdaProperty.from_string(node)
    if isinstance(node, ast.Module):
        node = node.body[0].value
    if isinstance(node, ast.Lambda):
        node = LambdaToFunction().visit(node)
    if not isinstance(node, ast.FunctionDef) or len(node.body) != 1 or not isinstance(node.body[0], ast.Return):
        raise NotImplementedError("a conflict resolution that is not a single expression has no inline spelling")
    args = [a.arg for a in node.args.args]
    if len(args) != len(operands):
        raise NotImplementedError(f"conflict resolution takes {len(args)} parameters, not {len(operands)}")
    body = StructInitializer(sdfg).visit(node.body[0].value)
    body = WcrOperandSubstitution(dict(zip(args, operands))).visit(body)
    return cppunparse.cppunparse(body, expr_semicolon=False)


def unparse_cr(sdfg, wcr_ast, dtype):
    """Outputs a C++ version of a conflict resolution lambda."""
    body_cpp, args = unparse_cr_split(sdfg, wcr_ast)

    ctype = "auto" if dtype is None else dtype.ctype

    # Construct a C++ lambda function out of a function
    return "[] ({}) {{ {} }}".format(", ".join(f"const {ctype}& {a}" for a in args), body_cpp)


def connected_to_gpu_memory(node: nodes.Node, state: SDFGState, sdfg: SDFG):
    # Both ends of the path count: a host tasklet that only WRITES GPU memory needs the stream just
    # as much as one that reads it. Same rule as the stream-retention walk in ``cuda.py``.
    for e in state.all_edges(node):
        path = state.memlet_path(e)
        for endpoint in (path[0].src, path[-1].dst):
            if isinstance(endpoint, nodes.AccessNode) and endpoint.desc(sdfg).storage is dtypes.StorageType.GPU_Global:
                return True
    return False


def native_site(
    sdfg: SDFG, cfg: ControlFlowRegion, state_id: int, state: SDFGState, node: nodes.Tasklet
) -> cpf_lowering.NativeSite:
    """The typed names a native tasklet body reads, for the C rewrite of the helpers it calls.

    The readable generator substitutes a container for each connector it inlines, so the body names
    containers and scope symbols as well as its own connectors. All three are typed here.
    """
    names: dict[str, tuple[str, bool]] = {}
    for name, dtype in state.symbols_defined_at(node).items():
        names[name] = (dtype.to_string(), False)
    for name, desc in sdfg.arrays.items():
        names[name] = (desc.dtype.to_string(), not isinstance(desc, data.Scalar))
    for name, dtype in itertools.chain(node.in_connectors.items(), node.out_connectors.items()):
        if isinstance(dtype, dtypes.pointer):
            names[name] = (dtype.base_type.to_string(), True)
        elif isinstance(dtype, dtypes.typeclass):
            names[name] = (dtype.to_string(), False)
    return cpf_lowering.NativeSite(names, f"{cfg.cfg_id}_{state_id}_{state.node_id(node)}")


def legacy_cuda_codegen(codegen):
    """The legacy CUDA code generator in use, or ``None`` when the experimental one is."""
    from dace.codegen.targets.cuda import CUDACodeGen  # Avoid import loop

    return next((target for target in codegen._dispatcher.used_targets if isinstance(target, CUDACodeGen)), None)


def current_stream_declaration(sdfg: SDFG, state_dfg: SDFGState, node: nodes.Tasklet, legacy_cuda: bool) -> str | None:
    """The ``__dace_current_stream`` local a host tasklet touching GPU memory declares, if any.

    The experimental codegen carries the stream in a ``gpuStream_t`` in-connector, which the legacy
    name is bound to; the legacy codegen reads the node's ``_cuda_stream``, or the null stream.
    """
    if is_devicelevel_gpu(sdfg, state_dfg, node) or not connected_to_gpu_memory(node, state_dfg, sdfg):
        return None
    backend = common.get_gpu_backend()
    stream_conn = next((cname for cname, ctype in node.in_connectors.items() if ctype == dtypes.gpuStream_t), None)
    # A whole identifier: ``__dace_current_stream_0``, a per-stream connector name, contains the legacy name.
    if stream_conn is not None and re.search(r"\b__dace_current_stream\b", node.code.as_string):
        if stream_conn == "__dace_current_stream":
            return None
        return f"{backend}Stream_t __dace_current_stream = {stream_conn};"
    if hasattr(node, "_cuda_stream"):
        max_streams = int(Config.get("compiler", "cuda", "max_concurrent_streams"))
        stream = common.gpu_stream_expr(node._cuda_stream) if max_streams >= 0 else "nullptr"
        return f"{backend}Stream_t __dace_current_stream = {stream};"
    if legacy_cuda:
        # Library code (e.g. the cuBLAS environment) names the stream even when none is assigned.
        return f"{backend}Stream_t __dace_current_stream = nullptr;"
    return None


def unparse_tasklet(
    sdfg,
    cfg,
    state_id,
    dfg,
    node,
    function_stream,
    callsite_stream,
    locals,
    ldepth,
    toplevel_schedule,
    codegen,
    readable: bool = False,
):
    """``readable``: ``codegen`` is the experimental readable generator, which rewrites C++ bodies, removes keywords
    with its own remover and writes no ``// Tasklet code`` banner."""

    if node.label is None or node.label == "":
        return ""

    state_dfg = cfg.state(state_id)

    # Not [], "" or None
    if not node.code:
        return ""

    # Not [], "" or None
    if node.code_global and node.code_global.code:
        function_stream.write(
            codeblock_to_cpp(node.code_global),
            cfg,
            state_id,
            node,
        )
        function_stream.write("\n", cfg, state_id, node)

    # add node state_fields to the statestruct
    codegen._frame.statestruct.extend(node.state_fields)

    # If raw C++ code, return the code directly
    if node.language != dtypes.Language.Python:
        # If this code runs on the host and is associated with a GPU stream,
        # set the stream to a local variable.
        stream_declaration = current_stream_declaration(sdfg, state_dfg, node, legacy_cuda_codegen(codegen) is not None)
        if stream_declaration is not None:
            callsite_stream.write(stream_declaration, cfg, state_id, node)

        if node.language != dtypes.Language.CPP and node.language != dtypes.Language.MLIR:
            raise ValueError(f"Only Python, C++ or MLIR code supported in CPU codegen, got: {node.language}")

        if node.language == dtypes.Language.MLIR:
            # Inline import because mlir.utils depends on pyMLIR which may not be installed
            # Doesn't cause crashes due to missing pyMLIR if a MLIR tasklet is not present
            from dace.codegen.targets.mlir import utils

            mlir_func_uid = "_" + str(cfg.cfg_id) + "_" + str(state_id) + "_" + str(dfg.node_id(node))

            mlir_ast = utils.get_ast(node.code.code)
            mlir_is_generic = utils.is_generic(mlir_ast)
            mlir_entry_func = utils.get_entry_func(mlir_ast, mlir_is_generic, mlir_func_uid)

            # Arguments of the MLIR must match the input connector names of the tasklet (the "%" excluded)
            mlir_in_typed = ""
            mlir_in_untyped = ""

            for mlir_arg in utils.get_entry_args(mlir_entry_func, mlir_is_generic):
                mlir_arg_name = mlir_arg[0]
                mlir_arg_type = node.in_connectors[mlir_arg_name].ctype
                mlir_in_typed = mlir_in_typed + mlir_arg_type + " " + mlir_arg_name + ", "
                mlir_in_untyped = mlir_in_untyped + mlir_arg_name + ", "

            mlir_in_typed = mlir_in_typed[:-2]
            mlir_in_untyped = mlir_in_untyped[:-2]

            mlir_out = next(iter(node.out_connectors.items()))
            mlir_out_type = mlir_out[1].ctype
            mlir_out_name = mlir_out[0]

            # MLIR tools such as mlir-opt and mlir-translate as well as the LLVM compiler "lc" will be required to compile the MLIR tasklet
            function_stream.write(
                'extern "C" ' + mlir_out_type + " mlir_entry" + mlir_func_uid + "(" + mlir_in_typed + ");\n\n"
            )
            callsite_stream.write(mlir_out_name + " = mlir_entry" + mlir_func_uid + "(" + mlir_in_untyped + ");")

        if node.language == dtypes.Language.CPP:
            # A native body is emitted verbatim, so this is the only point where CPF can re-spell the
            # ``dace::`` names a library expansion wrote by hand (see cpf_lowering.rewrite_native_code).
            # A no-op outside a standalone rendering.
            body = (
                codegen.rewrite_cpp_tasklet_body(node, sdfg, state_dfg)
                if readable
                else type(node).__properties__["code"].to_string(node.code)
            )
            if cpf_lowering.standalone():
                site = native_site(sdfg, cfg, state_id, state_dfg, node) if cpf_lowering.standalone_c() else None
                body = cpf_lowering.rewrite_native_code(body, site=site)
                # A C search over a predicate is a function of its own, and C defines functions at file scope.
                for function in site.functions if site is not None else ():
                    function_stream.write(function + "\n", cfg, state_id, node)
            callsite_stream.write(body, cfg, state_id, node)

        if not is_devicelevel_gpu(sdfg, state_dfg, node) and hasattr(node, "_cuda_stream"):
            gpu_codegen = legacy_cuda_codegen(codegen)
            if gpu_codegen is None:
                return
            # The tasklet's own code names the stream through the local defined above, so the
            # synchronization it may need must name the same expression.
            synchronize_streams(
                sdfg,
                cfg,
                state_dfg,
                state_id,
                node,
                node,
                callsite_stream,
                gpu_codegen,
                stream_expr="__dace_current_stream",
            )
        return

    body = node.code.code

    # Map local names to memlets (for WCR detection)
    memlets = {}
    for edge in state_dfg.all_edges(node):
        u, uconn, v, vconn, memlet = edge
        if u == node:
            memlet_nc = not is_write_conflicted(dfg, edge, sdfg_schedule=toplevel_schedule)
            memlet_wcr = memlet.wcr
            if uconn in u.out_connectors:
                conntype = u.out_connectors[uconn]
            else:
                conntype = None

            memlets[uconn] = (memlet, memlet_nc, memlet_wcr, conntype)
        elif v == node:
            if vconn in v.in_connectors:
                conntype = v.in_connectors[vconn]
            else:
                conntype = None

            memlets[vconn] = (memlet, False, None, conntype)

    # To prevent variables-redefinition, build dictionary with all the previously defined symbols
    frame = codegen.get_framecode_generator()
    if frame is not None:
        defined_symbols = frame.symbols_defined_at(state_dfg, node)
    else:
        defined_symbols = state_dfg.symbols_defined_at(node)

    defined_symbols.update(
        {k: v.dtype if hasattr(v, "dtype") else dtypes.typeclass(type(v)) for k, v in sdfg.constants.items()}
    )

    for connector, (memlet, _, _, conntype) in memlets.items():
        if connector is not None:
            defined_symbols.update({connector: conntype})

    if cpf_lowering.standalone():
        # A symbol an interstate edge binds ahead of this tasklet is in no scoped table, but framecode
        # declared it with its type (gromacs' ``rsq_0``), and the C dialect types every call it feeds.
        defined_vars = codegen._frame.dispatcher.defined_vars
        read = sorted({name.id for stmt in body for name in ast.walk(stmt) if isinstance(name, ast.Name)})
        for name in read:
            if name not in defined_symbols and defined_vars.has(name):
                defined_symbols[name] = defined_vars.get(name)[1]

    if not readable:
        callsite_stream.write(f"// Tasklet code ({node.label})\n", cfg, state_id, node)
    # Struct initializers only apply to calls of the SDFG's struct types or explicitly marked ones
    structs = frame.struct_types(sdfg) if frame is not None else StructInitializer.struct_types(sdfg)
    struct_initializer = None
    if structs or any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id.startswith("__DACESTRUCT_")
        for stmt in body
        for n in ast.walk(stmt)
    ):
        struct_initializer = StructInitializer(sdfg, structs)
    # The outputs with a write-conflict resolution that the tasklet reads: their old value (see DaCeKeywordRemover)
    wcr_outputs = {conn for conn, (_, _, wcr, _) in memlets.items() if conn is not None and wcr is not None}
    old_value_reads = wcr_old_value_reads(body, wcr_outputs)
    for stmt in body:
        # The visitors rewrite in place; the tasklet keeps its own AST.
        stmt = astutils.copy_tree(stmt)
        # The locals earlier statements declared keep their types for a statement the remover prints itself
        local_types = {name: dtype for name, dtype in locals.get_name_type_associations().items() if dtype is not None}
        scope_symbols = {**defined_symbols, **local_types}
        remover = (
            codegen.make_keyword_remover(sdfg, memlets, scope_symbols, old_value_reads)
            if readable
            else DaCeKeywordRemover(sdfg, memlets, sdfg.constants, codegen, scope_symbols, old_value_reads)
        )
        remover.struct_initializer = struct_initializer
        if isinstance(stmt, ast.Expr):
            rk = remover.visit_TopLevelExpr(stmt)
        else:
            rk = remover.visit(stmt)
        # A field reading an array element is lowered like any other access
        if rk is not None and struct_initializer is not None:
            struct_initializer.visit(rk)

        if rk is not None:
            # Unparse to C++ and add 'auto' declarations if locals not declared
            result = StringIO()
            # An access the remover inlined reaches the unparser as its own text, typed only there.
            symbols = {**defined_symbols, **remover.operand_dtypes}
            data_names = set(memlets) | set(sdfg.constants)
            if cpf_lowering.standalone():
                data_names |= set(remover.operand_dtypes)
            cppunparse.CPPUnparser(rk, ldepth + 1, locals, result, defined_symbols=symbols, data_names=data_names)
            callsite_stream.write(result.getvalue(), cfg, state_id, node)


def shape_to_strides(shape):
    """Constructs strides from shape (for objects with no special strides)."""
    strides = []
    curstride = 1
    for s in reversed(shape):
        strides.append(curstride)
        curstride *= s
    return list(reversed(strides))


class InterstateEdgeUnparser(cppunparse.CPPUnparser):
    """
    An extension of the Python->C++ unparser that allows including
    multidimensional array expressions from an existing SDFGs. Used in
    inter-state edge code generation.
    """

    def __init__(self, sdfg: SDFG, tree: ast.AST, file: IO[str], defined_symbols=None, framecode=None):
        self.sdfg = sdfg
        self.framecode = framecode
        # The SDFG's symbol types, so an operator can follow its operands' types (e.g. ``%`` on a ``double``)
        symbols = {**sdfg.symbols, **(defined_symbols or {})}
        super().__init__(tree, 0, cppunparse.CPPLocals(), file, expr_semicolon=False, defined_symbols=symbols)

    def c_name_dtype(self, name: str):
        """The caller's table first, then the SDFG's own symbols and scalars, which an edge reads by name."""
        dtype = super().c_name_dtype(name)
        if dtype is not None:
            return dtype
        if name in self.sdfg.symbols:
            return self.sdfg.symbols[name]
        desc = self.sdfg.arrays.get(name)
        if isinstance(desc, data.Scalar):
            return desc.dtype
        # An element read ``A[i]`` is typed through its container, as a connector pointer is.
        if isinstance(desc, data.Array):
            return dtypes.pointer(desc.dtype)
        # An enclosing loop's variable: its header declares it, the SDFG does not record it.
        if self.framecode is not None and self.framecode.dispatcher.defined_vars.has(name):
            return self.framecode.dispatcher.defined_vars.get(name)[1]
        return None

    def c_data_name(self, name: str) -> bool:
        """An edge reads data by its container's name; every other name it reads is a symbol."""
        return name in self.sdfg.arrays

    def _Name(self, t: ast.Name):
        if t.id not in self.sdfg.arrays:
            return super()._Name(t)

        # Replace values with their code-generated names (for example, persistent arrays)
        desc = self.sdfg.arrays[t.id]
        ref = "" if not isinstance(desc, data.View) else "*"
        self.write(ref + ptr(t.id, desc, self.sdfg, self.framecode))

    def _Attribute(self, t: ast.Attribute):
        from dace.frontend.python.astutils import rname

        name = rname(t)
        if name not in self.sdfg.arrays:
            return super()._Attribute(t)

        # Replace values with their code-generated names (for example, persistent arrays)
        desc = self.sdfg.arrays[name]
        self.write(ptr(name, desc, self.sdfg, self.framecode))

    def _is_pointer(self, name: str) -> bool:
        """Whether the generated code holds ``name`` as a pointer where this edge is emitted."""
        try:
            return self.framecode.dispatcher.defined_vars.get(name)[0] == DefinedType.Pointer
        except (AttributeError, KeyError):
            return False

    def _Subscript(self, t: ast.Subscript):
        from dace.frontend.python.astutils import subscript_to_slice

        target, rng = subscript_to_slice(t, self.sdfg.arrays)
        rng = subsets.Range(rng)
        if rng.num_elements() != 1:
            raise SyntaxError("Range subscripts disallowed in interstate edges")
        desc = self.sdfg.arrays.get(target)
        # A Scalar is one C variable. ``name[0]`` is the spelling of a length-1 array and does not
        # compile for a Scalar descriptor (an interstate edge may assign ``sink = __map_fusion_...___sc0_x0_3[0]``).
        # A Scalar a function takes by pointer (a kernel's or a nested SDFG's written scalar) is dereferenced below.
        if (
            isinstance(desc, data.Scalar)
            and desc.storage != dtypes.StorageType.GPU_Global
            and not self._is_pointer(ptr(target, desc, self.sdfg, self.framecode))
        ):
            if any(str(dim[0]) != "0" for dim in rng.ranges):
                raise SyntaxError(f"Scalar {target} is one value; an interstate edge cannot subscript past it")
            self.write(ptr(target, desc, self.sdfg, self.framecode))
            return

        memlet = mmlt.Memlet(data=target, subset=rng)
        self.write(cpp_array_expr(self.sdfg, memlet, framecode=self.framecode))


def is_lowered_target_code(node: ast.AST) -> bool:
    """Whether a visited tasklet subtree holds spliced C++ (an ``ast.Name`` whose id is no identifier)."""
    return any(isinstance(n, ast.Name) and not n.id.isidentifier() for n in ast.walk(node))


def wcr_old_value_reads(body: Sequence[ast.AST], wcr_outputs: Iterable[str]) -> set[str]:
    """
    The outputs with a write-conflict resolution whose old value a Python tasklet ``body`` reads: a load of the
    connector (not as the array of an indexed store), or a chained assignment through it (``old = conn = value``).
    """
    wcr_outputs = set(wcr_outputs)
    indexed_stores = {
        node.value
        for stmt in body
        for node in ast.walk(stmt)
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store)
    }
    reads = set()
    for stmt in body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node not in indexed_stores:
                reads.add(node.id)
            elif isinstance(node, ast.Assign) and len(node.targets) > 1:
                reads.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return reads & wcr_outputs


class DaCeKeywordRemover(ExtNodeTransformer):
    """Removes memlets and other DaCe keywords from a Python AST, and
    converts array accesses to C++ methods that can be generated.

    Used for unparsing Python tasklets into C++ that uses the DaCe
    runtime.

    :note: Assumes that the DaCe syntax is correct (as verified by the
           Python frontend).
    """

    def __init__(
        self,
        sdfg,
        memlets,
        constants,
        codegen,
        defined_symbols: dict[str, dtypes.typeclass] | None = None,
        old_value_reads: set[str] | None = None,
    ):
        """
        :param old_value_reads: The connectors of dynamic write-conflict resolution outputs that the tasklet reads.
                                Assigning such a connector updates the data atomically and stores the old value in
                                the connector, so reading it (or ``old = conn = value``) observes the update, which
                                is then acquire-release.
        """
        self.sdfg = sdfg
        self.memlets = memlets
        self.constants = constants
        self.codegen = codegen
        self.old_value_reads = old_value_reads or set()
        self.allow_casts = True
        #: Name -> dtype of the symbols and connectors in scope, for a statement a subclass prints itself.
        self.defined_symbols: dict[str, dtypes.typeclass] = dict(defined_symbols or {})
        #: Operand text -> dtype for each access this remover inlines; empty unless a subclass inlines.
        self.operand_dtypes: dict[str, dtypes.typeclass] = {}
        #: Translates struct initializers, set by the caller where the tasklet may hold one.
        self.struct_initializer: StructInitializer | None = None
        self._slice_depth = 0
        self._nested_subscripts: dict[str, str] = {}

    def visit_TopLevelExpr(self, node):
        # This is a DaCe shift, omit it
        if isinstance(node.value, ast.BinOp):
            if isinstance(node.value.op, ast.LShift) or isinstance(node.value.op, ast.RShift):
                return None
        return self.generic_visit(node)

    def visit_AugAssign(self, node):
        if not isinstance(node.target, ast.Subscript):
            return self.generic_visit(node)

        target = rname(node.target)
        if target not in self.memlets:
            return self.generic_visit(node)

        raise SyntaxError("Augmented assignments (e.g. +=) not allowed on " + "array memlets")

    def _replace_assignment(self, newnode: ast.Name, node: ast.Assign) -> ast.AST | list[ast.AST]:
        locfix = ast.copy_location(newnode, node.value)
        if len(node.targets) == 1:
            return locfix
        # More than one target, i.e., x = y = z: the other targets receive the value of the last assignment (the
        # old value for a write-conflict resolution)
        declarations, _, expression = newnode.id.rstrip(";").rpartition("\n")
        assign = ast.copy_location(ast.Assign(targets=node.targets[:-1], value=ast.Name(id=expression)), node)
        # The other targets may be connectors too (e.g., ``out[i, j] = conn[k] = value``)
        rest = self.visit(assign)
        rest = rest if isinstance(rest, list) else [rest]
        if not declarations:
            return rest if len(rest) > 1 else rest[0]
        return [ast.copy_location(ast.Expr(value=ast.Name(id=declarations.rstrip(";"))), node)] + rest

    @staticmethod
    def _after_declarations(declarations: str, stmt: ast.AST) -> ast.AST | list[ast.AST]:
        """Places the declarations that a write-conflict resolution needs (the lambda of a custom reduction)
        before the statement that uses it."""
        if not declarations:
            return stmt
        return [ast.copy_location(ast.Expr(value=ast.Name(id=declarations.rstrip(";"))), stmt), stmt]

    def index_offset(
        self, elts: Sequence[ast.AST], strides: Sequence[symbolic.SymbolicType]
    ) -> symbolic.SymbolicType | str:
        """Flat offset ``sum(index * stride)``: symbolic, or C++ text once an index is lowered C++."""
        if not any(is_lowered_target_code(elt) for elt in elts):
            return sum(symbolic.pystr_to_symbolic(unparse(elt)) * s for elt, s in zip(elts, strides))

        terms: list[str] = []
        for elt, stride in zip(elts, strides):
            if not is_lowered_target_code(elt):
                terms.append(sym2cpp(symbolic.pystr_to_symbolic(unparse(elt)) * stride))
            elif stride == 1:
                terms.append(unparse(elt))
            else:
                terms.append("(%s) * %s" % (unparse(elt), sym2cpp(stride)))
        return " + ".join(terms)

    def _subscript_expr(self, slicenode: ast.AST, target: str) -> symbolic.SymbolicType | str:
        self._slice_depth += 1
        try:
            visited_slice = self.visit(slicenode)
        finally:
            self._slice_depth -= 1

        if isinstance(visited_slice, ast.Index):
            visited_slice = visited_slice.value

        # Collect strides for index expressions
        if target in self.constants:
            strides = shape_to_strides(self.constants[target].shape)
        else:
            memlet = self.memlets[target][0]
            dtype = self.memlets[target][3]
            dname = memlet.data
            strides = self.sdfg.arrays[dname].strides
            # Get memlet absolute strides, including tile sizes
            strides = memlet.subset.absolute_strides(strides)
            # Filter ("squeeze") strides w.r.t. scalar dimensions
            dimlen = dtype.veclen if isinstance(dtype, dtypes.vector) else 1
            subset_size = memlet.subset.size()
            indexdims = [i for i, s in enumerate(subset_size) if s == 1]
            # Pointer to a single element can use all strides
            is_scalar = not isinstance(dtype, dtypes.pointer)
            if is_scalar or data._prod(subset_size) != 1:
                strides = [
                    s for i, s in enumerate(strides) if i not in indexdims and not (s == 1 and subset_size[i] == dimlen)
                ]

        if isinstance(visited_slice, ast.Tuple):
            # If slice is multi-dimensional and writes to array with more than 1 elements, then:
            # - Assume this is indirection (?)
            # - Soft-squeeze the slice (remove unit-modes) to match the treatment of the strides above.
            if target not in self.constants:
                desc = self.sdfg.arrays[dname]
                if sum(1 for s in desc.shape if s != 1) != len(visited_slice.elts):
                    if isinstance(desc, data.Array) and data._prod(desc.shape) != 1:
                        elts = [e for i, e in enumerate(visited_slice.elts) if desc.shape[i] != 1]
                else:
                    elts = visited_slice.elts
            else:
                elts = visited_slice.elts
            if len(strides) != len(elts):
                raise SyntaxError(
                    "Invalid number of dimensions in expression (expected %d, got %d)" % (len(strides), len(elts))
                )

            return self.index_offset(elts, strides)

        if len(strides) != 1:
            raise SyntaxError("Missing dimensions in expression (expected one, got %d)" % len(strides))

        if is_lowered_target_code(visited_slice):
            return self.index_offset([visited_slice], strides)

        try:
            return symbolic.pystr_to_symbolic(unparse(visited_slice)) * strides[0]
        except (TypeError, sp.SympifyError):
            # Fallback in case of .pop() or other C++ mannerisms
            return f"({unparse(visited_slice)}) * {strides[0]}"

    def visit_Assign(self, node):
        target = rname(node.targets[-1])
        if target not in self.memlets:
            return self.generic_visit(node)

        memlet, nc, wcr, dtype = self.memlets[target]
        value = self.visit(astutils.copy_tree(node.value))
        if self.struct_initializer is not None:
            value = self.struct_initializer.visit(value)  # printed below, ahead of the caller's own visit

        if not isinstance(node.targets[-1], ast.Subscript):
            # Dynamic accesses or streams -> every access counts
            try:
                desc = self.sdfg.arrays[memlet.data] if memlet and memlet.data else None
                if memlet and memlet.data and (memlet.dynamic or isinstance(desc, data.Stream)):
                    ptrname = ptr(memlet.data, desc, self.sdfg, self.codegen._frame)
                    if wcr is not None:
                        code = self.codegen.write_and_resolve_expr(
                            self.sdfg,
                            memlet,
                            nc,
                            target,
                            cppunparse.cppunparse(value, expr_semicolon=False),
                            dtype=dtype,
                            acq_rel=len(node.targets) > 1 or target in self.old_value_reads,
                        )
                        # The connector receives the old value (and passes it on in ``old = conn = value``)
                        declarations, _, expression = code.rpartition("\n")
                        node.value = ast.copy_location(ast.Name(id=expression), node.value)
                        return self._after_declarations(declarations, node)
                    elif isinstance(desc, data.Stream):
                        if desc.is_stream_array():
                            index = cpp_offset_expr(desc, memlet.subset)
                            target = f"{ptrname}[{index}]"
                        else:
                            target = ptrname
                        newnode = ast.Name(id=f"{target}.push({cppunparse.cppunparse(value, expr_semicolon=False)});")
                    else:
                        var_type, _ = self.codegen._dispatcher.defined_vars.get(ptrname)
                        if var_type == DefinedType.Scalar:
                            newnode = ast.Name(id=cppunparse.cpp_assignment(ptrname, value))
                        elif isinstance(desc, data.View):
                            newnode = ast.Name(
                                id=cppunparse.cpp_assignment(
                                    cpp_array_expr(self.sdfg, memlet, codegen=self.codegen), value
                                )
                            )
                        else:
                            array_interface_name = self.codegen.ptr(
                                ptrname, desc, self.sdfg, memlet.dst_subset, True, None, None, True
                            )
                            index = cpp_array_expr(self.sdfg, memlet, with_brackets=False, codegen=self.codegen._frame)
                            newnode = ast.Name(id=cppunparse.cpp_assignment(f"{array_interface_name}[{index}]", value))
                    return self._replace_assignment(newnode, node)
            except TypeError:  # cannot determine truth value of Relational
                pass

            return self.generic_visit(node)

        subscript = self._subscript_expr(node.targets[-1].slice, target)

        if wcr is not None:
            newnode = ast.Name(
                id=self.codegen.write_and_resolve_expr(
                    self.sdfg,
                    memlet,
                    nc,
                    target,
                    cppunparse.cppunparse(value, expr_semicolon=False),
                    indices=self._expand_nested(sym2cpp(subscript)),
                    dtype=dtype,
                    acq_rel=len(node.targets) > 1 or target in self.old_value_reads,
                )
                + ";"
            )
        else:
            newnode = ast.Name(
                id=cppunparse.cpp_assignment(f"{target}[{self._expand_nested(sym2cpp(subscript))}]", value)
            )

        return self._replace_assignment(newnode, node)

    def visit_Subscript(self, node):
        target = rname(node)
        if target not in self.memlets and target not in self.constants:
            return self.generic_visit(node)

        subscript = self._subscript_expr(node.slice, target)

        # New subscript is created as a name AST object (rather than a
        # subscript), as otherwise the visitor will recursively descend into
        # the new expression and modify it erroneously.
        defined = set(self.memlets.keys()) | set(self.constants.keys())
        text = f"{target}[{self._expand_nested(sym2cpp(subscript, defined))}]"
        if self._slice_depth > 0:
            text = self._hide_nested(text)
        newnode = ast.Name(id=text)

        return ast.copy_location(newnode, node)

    def _hide_nested(self, cpp_text: str) -> str:
        # Nested in another subscript's index: the text is already C++ (e.g., ``/`` is integer division), so hide
        # it behind an opaque symbol that the enclosing index expression will not re-parse as Python
        placeholder = f"__dace_nested_subscript_{len(self._nested_subscripts)}"
        self._nested_subscripts[placeholder] = cpp_text
        return placeholder

    def _expand_nested(self, cpp_text: str) -> str:
        """Replaces opaque placeholders of nested subscripts with their generated C++ text."""
        if not self._nested_subscripts:
            return cpp_text
        return re.sub(r"__dace_nested_subscript_\d+", lambda m: self._nested_subscripts[m.group(0)], cpp_text)

    def visit_Call(self, node: ast.Call):
        # A callback is a symbol, so only a bare name can be one; ``(a * b).real()`` calls a method of an expression
        funcname = node.func.id if isinstance(node.func, ast.Name) else None
        if funcname in self.sdfg.symbols and isinstance(self.sdfg.symbols[funcname], dtypes.callback):
            # Visit arguments without changing their types
            self.allow_casts = False
            result = self.generic_visit(node)
            self.allow_casts = True
            return result
        else:
            return self.generic_visit(node)

    def visit_Name(self, node: ast.Name):
        name = rname(node)
        if name not in self.memlets:
            return self.generic_visit(node)
        memlet, nc, wcr, dtype = self.memlets[name]
        if node.id in self.sdfg.arrays:
            ptrname = ptr(node.id, self.sdfg.arrays[node.id], self.sdfg, self.codegen._frame)
        else:
            ptrname = node.id
        try:
            defined_type, _ = self.codegen._dispatcher.defined_vars.get(ptrname)
        except KeyError:
            defined_type = None
        if self.allow_casts and isinstance(dtype, dtypes.pointer) and memlet.subset.num_elements() == 1:
            # Special case for pointer to pointer assignment
            if memlet.data in self.sdfg.arrays and self.sdfg.arrays[memlet.data].dtype == dtype:
                return self.generic_visit(node)
            return ast.parse(f"{name}[0]").body[0].value
        elif self.allow_casts and (defined_type in (DefinedType.Stream, DefinedType.StreamArray)) and memlet.dynamic:
            return ast.parse(f"{name}.pop()").body[0].value
        else:
            return self.generic_visit(node)

    def visit_Expr(self, node):
        # Check for DaCe function calls
        if isinstance(node.value, ast.Call):
            # Some calls should not be parsed
            if rname(node.value.func) == "define_local":
                return None
            elif rname(node.value.func) == "define_local_scalar":
                return None
            elif rname(node.value.func) == "define_stream":
                return None
            elif rname(node.value.func) == "define_streamarray":
                return None

        return self.generic_visit(node)

    def visit_FunctionDef(self, node):
        # Do not parse internal functions
        return None

    def visit_BinOp(self, node: ast.BinOp):
        # Special case for integer powers
        if isinstance(node.op, ast.Pow):
            from dace.frontend.python import astutils

            try:
                evaluated_node = astutils.evalnode(node.right, {**self.constants, "dace": dace, "math": math})
                unparsed = symbolic.pystr_to_symbolic(evaluated_node)
                evaluated_constant = symbolic.evaluate(unparsed, self.constants)
                evaluated = symbolic.symstr(evaluated_constant, cpp_mode=True)
                value = ast.parse(evaluated).body[0].value
                if isinstance(evaluated_node, numbers.Number) and evaluated_node != value.value:
                    raise TypeError
                node.right = ast.parse(evaluated).body[0].value
            except (TypeError, AttributeError, NameError, KeyError, ValueError, SyntaxError):
                return self.generic_visit(node)

        return self.generic_visit(node)

    # Replace default modules (e.g., math) with dace::math::
    def visit_Attribute(self, node):
        # Only a dotted name names a module; ``(a * b).real`` is an attribute of an expression
        base = node.value
        while isinstance(base, ast.Attribute):
            base = base.value
        if not isinstance(base, ast.Name):
            return self.generic_visit(node)
        attrname = rname(node)
        module_name = attrname[: attrname.rfind(".")]
        func_name = attrname[attrname.rfind(".") + 1 :]
        if module_name == "dace" and isinstance(getattr(dace, func_name, False), dtypes.typeclass):
            # A type definition
            dtype: dtypes.typeclass = getattr(dace, func_name)
            return ast.copy_location(ast.Name(id=dtype.ctype, ctx=ast.Load), node)
        if module_name in dtypes._ALLOWED_MODULES:
            cppmodname = dtypes._ALLOWED_MODULES[module_name]
            return ast.copy_location(ast.Name(id=(cppmodname + func_name), ctx=ast.Load), node)
        return self.generic_visit(node)


class StructInitializer(ExtNodeTransformer):
    """Replace struct creation calls with compound literal struct
    initializers in tasklets."""

    def __init__(self, sdfg: SDFG, structs: dict[str, dtypes.struct] | None = None):
        """
        :param sdfg: The SDFG containing the code.
        :param structs: The struct types of the data containers of ``sdfg`` by name (see ``struct_types``), if
                        already known. Otherwise, they are collected on first use.
        """
        self._sdfg = sdfg
        self._structs = structs

    @staticmethod
    def struct_types(sdfg: SDFG | None) -> dict[str, dtypes.struct]:
        """Returns the struct types of the data containers of an SDFG, by name."""
        structs = {}
        if sdfg is None:
            return structs
        for array in sdfg.arrays.values():
            if array is None:
                continue
            if isinstance(array.dtype, dace.dtypes.struct):
                structs[array.dtype.name] = array.dtype
        return structs

    def visit_Call(self, node):
        if isinstance(node.func, ast.Name) and not node.func.id.startswith("__DACESTRUCT_") and self._structs is None:
            self._structs = self.struct_types(self._sdfg)
        if isinstance(node.func, ast.Name) and (
            node.func.id.startswith("__DACESTRUCT_") or node.func.id in self._structs
        ):
            fields = ", ".join(
                [
                    f".{rname(arg.arg)} = {cppunparse.pyexpr2cpp(arg.value)}"
                    for arg in sorted(node.keywords, key=lambda x: x.arg)
                ]
            )

            tname = node.func.id
            if node.func.id.startswith("__DACESTRUCT_"):
                tname = node.func.id[len("__DACESTRUCT_") :]

            return ast.copy_location(ast.Name(id=f"{tname} {{ {fields} }}", ctx=ast.Load), node)

        return self.generic_visit(node)


def owning_state(dfg: SDFGState | StateSubgraphView) -> SDFGState:
    return dfg if isinstance(dfg, SDFGState) else dfg.graph


# TODO: This should be in the CUDA code generator. Add appropriate conditions to node dispatch predicate
def presynchronize_streams(
    sdfg: SDFG,
    cfg: ControlFlowRegion,
    dfg: StateSubgraphView,
    state_id: int,
    node: nodes.Node,
    callsite_stream: CodeIOStream,
):
    # With explicit control flow ``cfg.nodes()[state_id]`` may be a nested region, not the state.
    state_dfg: SDFGState = owning_state(dfg)
    if hasattr(node, "_cuda_stream") or is_devicelevel_gpu(sdfg, state_dfg, node):
        return
    # Resolve (cfg, state_id) onto the region that directly owns the state.
    enclosing_cfg = state_dfg.parent_graph
    enclosing_state_id = enclosing_cfg.node_id(state_dfg)
    for e in state_dfg.in_edges(node):
        if hasattr(e.src, "_cuda_stream"):
            cudastream = common.gpu_stream_expr(e.src._cuda_stream)
            callsite_stream.write(
                "DACE_GPU_CHECK(%sStreamSynchronize(%s));" % (common.get_gpu_backend(), cudastream),
                enclosing_cfg,
                enclosing_state_id,
                [e.src, e.dst],
            )


# TODO: This should be in the CUDA code generator. Add appropriate conditions to node dispatch predicate
def synchronize_streams(sdfg, cfg, dfg, state_id, node, scope_exit, callsite_stream, codegen, stream_expr=None):
    # Post-kernel stream synchronization (with host or other streams)
    max_streams = int(Config.get("compiler", "cuda", "max_concurrent_streams"))
    if stream_expr is not None:
        cudastream = stream_expr
    elif max_streams >= 0:
        cudastream = common.gpu_stream_expr(node._cuda_stream)
    else:  # Only default stream is used
        cudastream = "nullptr"

    ########################################################
    # Memory synchronization

    # Try to see if we are removing the last element of a pooled allocation, and if so release the memory
    to_remove = set()
    for (sd, name), (state, terminators) in codegen.pool_release.items():
        if sd is not sdfg or state is not dfg:
            continue
        if len(terminators) == 0:  # Already empty, let end-of-state handle
            continue
        if scope_exit not in terminators:
            continue

        # If we are the ones to remove the last terminator, release memory
        terminators.remove(scope_exit)
        if len(terminators) == 0:
            backend = common.get_gpu_backend()
            desc = sd.arrays[name]
            ptrname = ptr(name, desc, sd, codegen._frame)
            if isinstance(desc, data.Array) and desc.start_offset != 0:
                ptrname = f"({ptrname} - {sym2cpp(desc.start_offset)})"
            callsite_stream.write(
                f"DACE_GPU_CHECK({backend}FreeAsync({ptrname}, {cudastream}));\n", cfg, state_id, scope_exit
            )
            if Config.get_bool("compiler", "cuda", "syncdebug"):
                callsite_stream.write(f"DACE_GPU_CHECK({backend}DeviceSynchronize());")
            to_remove.add((sd, name))

    # Clear all released memory from tracking
    for sd, name in to_remove:
        del codegen.pool_release[(sd, name)]

    ########################################################
    # Stream synchronization

    # Synchronize end of kernel with output data (multiple kernels
    # lead to same data node). A scope inside a kernel (a sequential loop writing a register array) is device code,
    # where no host stream call compiles.
    if max_streams >= 0 and hasattr(node, "_cuda_stream") and not is_devicelevel_gpu(sdfg, dfg, scope_exit):
        backend = common.get_gpu_backend()

        synced_host = False
        for edge in dfg.out_edges(scope_exit):
            # A host-located destination is read by plain host code as soon as the asynchronous
            # work is issued -- a kernel launch packing a by-value argument counts -- and neither
            # events nor consumer stream stamps order the host. Wait on the issuing stream once
            # (copy-edge analog: ``_emit_copy`` in cuda.py).
            hostnode = edge.dst
            while (
                isinstance(hostnode, nodes.AccessNode)
                and hostnode.data is not None
                and isinstance(sdfg.arrays[hostnode.data], data.View)
            ):
                hostnode = dfg.out_edges(hostnode)[0].dst
            if (
                isinstance(hostnode, nodes.AccessNode)
                and hostnode.data is not None
                and sdfg.arrays[hostnode.data].storage
                not in (dtypes.StorageType.GPU_Global, dtypes.StorageType.GPU_Shared)
            ):
                if not synced_host:
                    callsite_stream.write(
                        f"DACE_GPU_CHECK({backend}StreamSynchronize({cudastream}));",
                        cfg,
                        state_id,
                        [edge.src, edge.dst],
                    )
                    synced_host = True
                continue

            if (
                isinstance(edge.dst, nodes.AccessNode)
                and hasattr(edge.dst, "_cuda_stream")
                and edge.dst._cuda_stream != node._cuda_stream
            ):
                # Stream assignment gives a cross-stream edge its own event. Event 0 belongs to some
                # other edge, so recording into it when this edge has none breaks that edge's
                # ordering instead of establishing this one -- let the host wait instead.
                if hasattr(edge, "_cuda_event"):
                    callsite_stream.write(
                        f"""DACE_GPU_CHECK({backend}EventRecord(__state->gpu_context->events[{edge._cuda_event}], {cudastream}));
DACE_GPU_CHECK({backend}StreamWaitEvent({common.gpu_stream_expr(edge.dst._cuda_stream)}, __state->gpu_context->events[{edge._cuda_event}], 0));""",
                        cfg,
                        state_id,
                        [edge.src, edge.dst],
                    )
                else:
                    callsite_stream.write(
                        f"DACE_GPU_CHECK({backend}StreamSynchronize({cudastream}));",
                        cfg,
                        state_id,
                        [edge.src, edge.dst],
                    )
                continue

            # If a view, get the relevant access node
            dstnode = edge.dst
            while (
                isinstance(dstnode, dace.nodes.AccessNode)
                and dstnode.data is not None
                and isinstance(sdfg.arrays[dstnode.data], data.View)
            ):
                dstnode = dfg.out_edges(dstnode)[0].dst

            # We need the streams leading out of the output data
            for e in dfg.out_edges(dstnode):
                if isinstance(e.dst, nodes.AccessNode):
                    continue
                # If no stream at destination: the consumer runs on the host, so wait for the stream.
                if not hasattr(e.dst, "_cuda_stream"):
                    callsite_stream.write(
                        f"DACE_GPU_CHECK({backend}StreamSynchronize({cudastream}));",
                        cfg,
                        state_id,
                        [e.src, e.dst],
                    )

                # If different stream at destination: record event and wait
                # for it in target stream.
                elif e.dst._cuda_stream != node._cuda_stream:
                    # Same as above: without an event of its own there is nothing to record into.
                    if hasattr(e, "_cuda_event"):
                        callsite_stream.write(
                            f"""DACE_GPU_CHECK({backend}EventRecord(__state->gpu_context->events[{e._cuda_event}], {cudastream}));
DACE_GPU_CHECK({backend}StreamWaitEvent({common.gpu_stream_expr(e.dst._cuda_stream)}, __state->gpu_context->events[{e._cuda_event}], 0));""",
                            cfg,
                            state_id,
                            [e.src, e.dst],
                        )
                    else:
                        callsite_stream.write(
                            f"DACE_GPU_CHECK({backend}StreamSynchronize({cudastream}));",
                            cfg,
                            state_id,
                            [e.src, e.dst],
                        )
                # Otherwise, no synchronization necessary
