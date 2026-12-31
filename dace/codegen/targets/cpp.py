# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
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
from io import StringIO
from typing import IO, TYPE_CHECKING, Optional

import sympy as sp

import dace
from dace import data, dtypes, subsets, symbolic
from dace import memlet as mmlt
from dace.codegen import common, cppunparse
from dace.codegen.common import codeblock_to_cpp, find_incoming_edges, sym2cpp
from dace.codegen.dispatcher import DefinedType, VariableType
from dace.codegen.prettycode import CodeIOStream
from dace.config import Config
from dace.frontend.python import astutils
from dace.frontend.python.astutils import ExtNodeTransformer, rname, unparse
from dace.properties import LambdaProperty
from dace.sdfg import SDFG, SDFGState, is_devicelevel_gpu, nodes, propagation
from dace.sdfg import graph as gr
from dace.sdfg import utils as sdutil
from dace.sdfg.state import ControlFlowRegion, StateSubgraphView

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
        offset_cppstr = cpp_offset_expr(data_desc, s, o)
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
    Check the state of the CUDA code generator, whether it is inside device code.
    """
    from dace.codegen.targets.cuda import CUDACodeGen

    if framecode is None:
        cuda_codegen_in_device = False
    else:
        for codegen in framecode.targets:
            if isinstance(codegen, CUDACodeGen):
                cuda_codegen_in_device = codegen._in_device_code
                break
        else:
            cuda_codegen_in_device = False
    return cuda_codegen_in_device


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
    elif (
        desc.transient
        and sdfg is not None
        and framecode is not None
        and (sdfg, name) in framecode.where_allocated
        and framecode.where_allocated[(sdfg, name)] is not sdfg
    ):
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
            reference = True
        # constexpr arrays
        elif memlet.data in dispatcher.frame.symbols_and_constants(sdfg):
            read_only = True
        elif is_write is False and const_read_only_array:
            # ``is_write`` is a direction at one node, not "never written in the callee".
            read_only = True
    elif defined_type == DefinedType.Scalar:
        dtype = defined_dtype if is_scalar else dtypes.pointer(defined_dtype)
        if is_write is False and not isinstance(desc, data.Structure):
            read_only = True
        reference = is_scalar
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
    dispatcher.defined_vars.add(pointer_name, defined_type, dtype, allow_shadowing=True, read_only=read_only)

    return VariableType(dtype, read_only, reference), pointer_name, expr


def reshape_strides(subset, strides, original_strides, copy_shape):
    """Helper function that reshapes a shape to the given strides."""
    # TODO(later): Address original strides in the computation of the
    #              result strides.
    original_copy_shape = subset.size()
    dims = len(copy_shape)

    reduced_tile_sizes = [ts for ts, s in zip(subset.tile_sizes, original_copy_shape) if s != 1]
    reduced_tile_sizes += [1] * (dims - len(reduced_tile_sizes))  # Pad the remainder with 1s to maintain dimensions.

    reshaped_copy = copy_shape + [ts for ts in subset.tile_sizes if ts != 1]
    reshaped_copy[: len(copy_shape)] = [s // ts for s, ts in zip(copy_shape, reduced_tile_sizes)]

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
    # enough: overlapping strides can match the volume without being contiguous.
    src_contiguous = _is_contiguous_run(src_subset, src_strides)
    dst_contiguous = _is_contiguous_run(dst_subset, dst_strides)

    # Detect 1D copies. The first condition is the general one, whereas the
    # second one applies when the arrays are completely equivalent in strides
    # and shapes to the copy. The second condition is there because sometimes
    # the symbolic math engine fails to produce the same expressions for both
    # arrays.
    if tuple(src_strides) == tuple(dst_strides) and (
        (src_contiguous and dst_contiguous)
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
            srcdim = next(i for i, c in enumerate(src_copy_shape) if c != 1)

        # In destination strides
        dst_copy_shape = dst_subset.size_exact()
        if copy_shape == dst_copy_shape:
            dstdim = copydim
        else:
            dstdim = next(i for i, c in enumerate(dst_copy_shape) if c != 1)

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

    return sym2cpp(index)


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
    s = subset if relative_offset else subsets.Range.from_indices(offset)
    o = offset if relative_offset else None
    desc = sdfg.arrays[memlet.data] if referenced_array is None else referenced_array
    offset_cppstr = cpp_offset_expr(desc, s, o, packed_veclen, indices=indices)

    if with_brackets:
        if codegen is not None:
            ptrname = codegen.ptr(memlet.data, desc, sdfg, memlet.subset)
        else:
            ptrname = ptr(memlet.data, desc, sdfg, framecode=framecode)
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
        offset_cppstr = cpp_offset_expr(desc, s, o, indices=indices)
    dname = codegen.ptr(memlet.data, desc, sdfg, memlet.subset)

    if defined_type == DefinedType.Scalar:
        dname = "&" + dname

    if offset_cppstr == "0":
        return dname
    else:
        return f"{dname} + {offset_cppstr}"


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


def _check_map_conflicts(map, edge):
    for itervar, (_, _, mapskip) in zip(map.params, map.range):
        itersym = symbolic.pystr_to_symbolic(itervar)
        a = sp.Wild("a", exclude=[itersym])
        b = sp.Wild("b", exclude=[itersym])
        if not _check_range_conflicts(edge.data.subset, a, itersym, b, mapskip):
            return False
    # If matches all map params, good to go
    return True


def _check_neighbor_conflicts(dfg, edge):
    """
    Checks for other memlets writing to edges that may overlap in subsets.

    Returns True if there are no conflicts, False if there may be.
    """
    outer = propagation.propagate_memlet(dfg, edge.data, edge.dst, False)
    siblings = dfg.in_edges(edge.dst)
    for sibling in siblings:
        if sibling is edge:
            continue
        if sibling.data.data != edge.data.data:
            continue
        # Check if there is definitely no overlap in the propagated memlet
        sibling_outer = propagation.propagate_memlet(dfg, sibling.data, edge.dst, False)
        if subsets.intersects(outer.subset, sibling_outer.subset) == False:
            # In that case, continue
            continue

        # Other cases are indeterminate and will be atomic
        return False
    # No overlaps in current scope
    return True


def write_conflicted_map_params(map, edge):
    result = []
    for itervar, (_, _, mapskip) in zip(map.params, map.range):
        itersym = symbolic.pystr_to_symbolic(itervar)
        a = sp.Wild("a", exclude=[itersym])
        b = sp.Wild("b", exclude=[itersym])
        if not _check_range_conflicts(edge.data.subset, a, itersym, b, mapskip):
            result.append(itervar)

    return result


def _leaves_scope(dfg, node):
    """Whether the container of an access node in a scope is also written outside of the scope."""
    return any(
        isinstance(edge.dst, nodes.ExitNode)
        and isinstance(dfg.memlet_path(edge)[-1].dst, nodes.AccessNode)
        and dfg.memlet_path(edge)[-1].dst.data == node.data
        for edge in dfg.out_edges(node)
    )


def _scopes(dfg, node):
    """The entry nodes of the scopes that contain a node, from the innermost one."""
    result = []
    scope = dfg.entry_node(node)
    while scope is not None:
        result.append(scope)
        scope = dfg.entry_node(scope)
    return result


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
    while edge is not None:
        path = dfg.memlet_path(edge)
        for e in path:
            if isinstance(e.dst, nodes.ExitNode) and (
                e.dst.map.schedule != dtypes.ScheduleType.Sequential
                and e.dst.map.schedule != dtypes.ScheduleType.Snitch
            ):
                if not _check_neighbor_conflicts(dfg, e):
                    return e.dst
                if _check_map_conflicts(e.dst.map, e):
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

        # Writes through views conflict on the viewed container
        view = dst
        dst = sdutil.get_last_view_node(dfg, dst) or dst

        if dfg.in_degree(dst) > 0:
            for x, y in itertools.combinations(dfg.in_edges(dst), 2):
                x, y = x.data.subset, y.data.subset
                if subsets.intersects(x, y):
                    return dst

        # The access node may be in a scope as well, for example if an iteration reads the element after updating it. All
        # iterations of the surrounding scopes use the same memory, unless the container is local to the scope.
        scope = dfg.entry_node(dst)
        is_shared = scope is not None and (not sdfg.arrays[dst.data].transient or _leaves_scope(dfg, dst))
        scopes = _scopes(dfg, dst) if is_shared else []
        # A view in a scope refers to the memory of a container outside of it, which all iterations of the scope use
        scopes.extend(each for each in _scopes(dfg, view) if each not in _scopes(dfg, dst))
        for scope in scopes:
            if scope.map.schedule not in (dtypes.ScheduleType.Sequential, dtypes.ScheduleType.Snitch):
                if not _check_map_conflicts(scope.map, path[0]):
                    return scope

        # If this is a nested SDFG and the access leads outside
        if not sdfg.arrays[dst.data].transient:
            if sdfg.parent_nsdfg_node is not None:
                dfg = sdfg.parent
                nsdfg = sdfg.parent_nsdfg_node
                edge = next(iter(dfg.out_edges_by_connector(nsdfg, dst.data)))
            else:
                break
        else:
            # Memlet path ends here, transient. We can thus safely write here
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


def _string_literal(text: str) -> str:
    """Returns a C++ literal for any text."""
    plain = (chr(byte) if 32 <= byte < 127 and chr(byte) not in '"\\?' else f"\\{byte:03o}" for byte in text.encode())
    return f'"{"".join(plain)}"'


def unparse_tasklet(
    sdfg, cfg, state_id, dfg, node, function_stream, callsite_stream, locals, ldepth, toplevel_schedule, codegen
):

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
        max_streams = int(Config.get("compiler", "cuda", "max_concurrent_streams"))
        if not is_devicelevel_gpu(sdfg, state_dfg, node) and (
            hasattr(node, "_cuda_stream") or connected_to_gpu_memory(node, state_dfg, sdfg)
        ):
            if max_streams >= 0:
                callsite_stream.write(
                    f"{common.get_gpu_backend()}Stream_t __dace_current_stream = {common.gpu_stream_expr(node._cuda_stream)};",
                    cfg,
                    state_id,
                    node,
                )
            else:
                callsite_stream.write(
                    f"{common.get_gpu_backend()}Stream_t __dace_current_stream = nullptr;",
                    cfg,
                    state_id,
                    node,
                )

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
            callsite_stream.write(type(node).__properties__["code"].to_string(node.code), cfg, state_id, node)

        if not is_devicelevel_gpu(sdfg, state_dfg, node) and hasattr(node, "_cuda_stream"):
            # Get GPU codegen
            from dace.codegen.targets import cuda  # Avoid import loop

            try:
                gpu_codegen = next(cg for cg in codegen._dispatcher.used_targets if isinstance(cg, cuda.CUDACodeGen))
            except StopIteration:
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
    indexed_stores = {
        node.value
        for stmt in body
        for node in ast.walk(stmt)
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store)
    }
    old_value_reads = {
        node.id
        for stmt in body
        for node in ast.walk(stmt)
        if isinstance(node, ast.Name)
        and isinstance(node.ctx, ast.Load)
        and node.id in wcr_outputs
        and node not in indexed_stores
    }
    for stmt in body:
        stmt = copy.deepcopy(stmt)
        if struct_initializer is not None:
            struct_initializer.visit(stmt)
        if isinstance(stmt, ast.Expr):
            rk = DaCeKeywordRemover(sdfg, memlets, sdfg.constants, codegen, old_value_reads).visit_TopLevelExpr(stmt)
        else:
            rk = DaCeKeywordRemover(sdfg, memlets, sdfg.constants, codegen, old_value_reads).visit(stmt)

        if rk is not None:
            # Unparse to C++ and add 'auto' declarations if locals not declared
            result = StringIO()
            cppunparse.CPPUnparser(rk, ldepth + 1, locals, result, defined_symbols=defined_symbols)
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

    def _Subscript(self, t: ast.Subscript):
        from dace.frontend.python.astutils import subscript_to_slice

        target, rng = subscript_to_slice(t, self.sdfg.arrays)
        rng = subsets.Range(rng)
        if rng.num_elements() != 1:
            raise SyntaxError("Range subscripts disallowed in interstate edges")

        memlet = mmlt.Memlet(data=target, subset=rng)
        self.write(cpp_array_expr(self.sdfg, memlet, framecode=self.framecode))


class DaCeKeywordRemover(ExtNodeTransformer):
    """Removes memlets and other DaCe keywords from a Python AST, and
    converts array accesses to C++ methods that can be generated.

    Used for unparsing Python tasklets into C++ that uses the DaCe
    runtime.

    :note: Assumes that the DaCe syntax is correct (as verified by the
           Python frontend).
    """

    def __init__(self, sdfg, memlets, constants, codegen, old_value_reads: set[str] | None = None):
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

    def _subscript_expr(self, slicenode: ast.AST, target: str) -> symbolic.SymbolicType:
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

            return sum(symbolic.pystr_to_symbolic(unparse(elt)) * s for elt, s in zip(elts, strides))

        if len(strides) != 1:
            raise SyntaxError("Missing dimensions in expression (expected one, got %d)" % len(strides))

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
                            newnode = ast.Name(id=f"{ptrname} = {cppunparse.cppunparse(value, expr_semicolon=False)};")
                        elif isinstance(desc, data.View):
                            newnode = ast.Name(
                                id=f"{cpp_array_expr(self.sdfg, memlet, codegen=self.codegen)} = {cppunparse.cppunparse(value, expr_semicolon=False)};"
                            )
                        else:
                            array_interface_name = self.codegen.ptr(
                                ptrname, desc, self.sdfg, memlet.dst_subset, True, None, None, True
                            )
                            newnode = ast.Name(
                                id=f"{array_interface_name}"
                                f"[{cpp_array_expr(self.sdfg, memlet, with_brackets=False, codegen=self.codegen._frame)}]"
                                f" = {cppunparse.cppunparse(value, expr_semicolon=False)};"
                            )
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
                id=f"{target}[{self._expand_nested(sym2cpp(subscript))}] = {cppunparse.cppunparse(value, expr_semicolon=False)};"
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
            # Nested in another subscript's index: the text is already C++ (e.g., ``/`` is integer division), so hide
            # it behind an opaque symbol that the enclosing index expression will not re-parse as Python
            placeholder = f"__dace_nested_subscript_{len(self._nested_subscripts)}"
            self._nested_subscripts[placeholder] = text
            text = placeholder
        newnode = ast.Name(id=text)

        return ast.copy_location(newnode, node)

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
            if self.sdfg.symbols[funcname].deferred:
                return self._record_exception(result)
            return result
        else:
            return self.generic_visit(node)

    def _record_exception(self, call: ast.Call) -> ast.Call:
        """Converts the call of a deferred callback, whose arguments were already visited."""
        name, sdfg = call.func.id, self.sdfg
        arguments = [
            ast.Call(func=ast.Name(id=f"static_cast<{each.dtype.ctype}>"), args=[value], keywords=[])
            for each, value in zip(sdfg.symbols[name].input_types, call.args)
        ]
        # The top-level SDFG contains the functions
        while sdfg.parent_sdfg is not None:
            name = str(sdfg.parent_nsdfg_node.symbol_mapping.get(name, name))
            sdfg = sdfg.parent_sdfg
        # The documentation of the function contains the statement that raises the exception
        source = ast.parse(sdfg.callback_sources.get(name, ""))
        description = (ast.get_docstring(source.body[0]) if source.body else None) or name
        texts = [ast.Name(id=_string_literal(each)) for each in (name, description)]
        call = ast.Call(func=ast.Name(id="__state->exception.record"), args=[*texts, *arguments], keywords=[])
        return ast.fix_missing_locations(call)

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


# TODO: This should be in the CUDA code generator. Add appropriate conditions to node dispatch predicate
def presynchronize_streams(
    sdfg: SDFG,
    cfg: ControlFlowRegion,
    dfg: StateSubgraphView,
    state_id: int,
    node: nodes.Node,
    callsite_stream: CodeIOStream,
):
    state_dfg: SDFGState = cfg.nodes()[state_id]
    if hasattr(node, "_cuda_stream") or is_devicelevel_gpu(sdfg, state_dfg, node):
        return
    for e in state_dfg.in_edges(node):
        if hasattr(e.src, "_cuda_stream"):
            cudastream = common.gpu_stream_expr(e.src._cuda_stream)
            callsite_stream.write(
                f"DACE_GPU_CHECK({common.get_gpu_backend()}StreamSynchronize({cudastream}));",
                sdfg,
                state_id,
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
    # lead to same data node)
    if max_streams >= 0 and hasattr(node, "_cuda_stream"):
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
