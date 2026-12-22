# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import ast
import copy
import operator
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import sympy
from sympy.core.relational import Relational

from dace import data, dtypes, subsets
from dace.config import Config
from dace.frontend.python import astutils
from dace.frontend.python.astutils import rname
from dace.frontend.python.common import DaceSyntaxError
from dace.memlet import Memlet
from dace.symbolic import IfExpr, SymbolicType, pyindex, pystr_to_symbolic

MemletType = ast.Call | ast.Attribute | ast.Subscript | ast.Name

#: Whether an index (the first argument) into a dimension of the given size is known to be nonnegative
SignAnalysis = Callable[[SymbolicType, SymbolicType], bool]


@dataclass
class MemletExpr:
    name: str
    accesses: SymbolicType
    wcr: ast.AST | None
    subset: subsets.Range
    new_axes: list[int]
    arrdims: dict[int, str]
    #: ``subset`` indices of dims from a slice/full-range (kept as axes) vs a scalar index (collapsed).
    #: numpy: ``A[:, 1:2]`` keeps the axis, ``A[:, 1]`` drops it. Empty = untracked (squeeze all singletons).
    slice_dims: list[int]


def inner_eval_ast(defined, node, additional_syms=None):
    if isinstance(node, ast.AST):
        code = astutils.unparse(node)
    else:
        return node

    syms = {}
    syms.update(defined)
    if additional_syms is not None:
        syms.update(additional_syms)

    # First try to evaluate normally
    try:
        return eval(code, syms)
    except:  # Literally anything can happen here
        # If doesn't work, try to evaluate as a sympy expression
        # Replace subscript expressions with function calls (sympy support)
        code = code.replace("[", "(")
        code = code.replace("]", ")")
        return pystr_to_symbolic(code)


def pyexpr_to_symbolic(defined_arrays_and_symbols: dict[str, Any], expr_ast: ast.AST):
    """Converts a Python AST expression to a DaCe symbolic expression
    with error checks (raises `SyntaxError` on failure).

    :param defined_arrays_and_symbols: Defined arrays and symbols
           in the context of this expression.
    :param expr_ast: The Python AST expression to convert.
    :return: Symbolic expression.
    """
    # TODO!
    return inner_eval_ast(defined_arrays_and_symbols, expr_ast)


def _ndslice_to_subset(ndslice):
    is_tuple = [isinstance(x, tuple) for x in ndslice]
    if not any(is_tuple):
        return subsets.Range.from_indices(ndslice)

    if not all(is_tuple):
        # If a mix of ranges and indices is found, convert to range
        for i in range(len(ndslice)):
            if not is_tuple[i]:
                ndslice[i] = (ndslice[i], ndslice[i], 1)
    return subsets.Range(ndslice)


def _parse_dim_atom(das, atom):
    result = pyexpr_to_symbolic(das, atom)
    if isinstance(result, data.Data):
        return pystr_to_symbolic(astutils.unparse(atom))
    return result


def declared_nonnegative(index_expr: SymbolicType, extent: SymbolicType) -> bool:
    """
    The sign analysis for callers that know nothing about symbols other than how they are declared.

    :param index_expr: The index.
    :param extent: The size of the indexed dimension.
    :return: True if the index is known to be nonnegative.
    """
    return index_expr.is_nonnegative is True


def wrap_scalar_index(
    index_expr: SymbolicType, extent: SymbolicType, is_nonnegative: SignAnalysis | None
) -> SymbolicType:
    """
    Converts the index of an element to the position it refers to, since negative indices count from the end.

    :param index_expr: The index.
    :param extent: The size of the indexed dimension.
    :param is_nonnegative: Decides which indices to use as they are if the sign is only known at run time. If None,
                           only indices that are always negative are converted.
    :return: The position.
    """
    # Scalar element access uses Python wraparound semantics, which codegen
    # implements via pyindex(...)->py_mod(...).
    if _always(index_expr, operator.lt):
        return index_expr + extent
    if is_nonnegative is None or not _has_unknown_sign(index_expr, extent, is_nonnegative):
        return index_expr
    return pyindex(index_expr, extent)


def _wrap_slice_bound(
    index_expr: SymbolicType, extent: SymbolicType, *, inclusive_stop: bool, is_nonnegative: SignAnalysis | None
) -> SymbolicType:
    # Slice bounds are different: positive stop=size must remain size rather
    # than wrapping to zero, so we normalize only negative values.
    if _always(index_expr, operator.lt):
        wrapped = index_expr + extent
    elif is_nonnegative is None or not _has_unknown_sign(index_expr, extent, is_nonnegative):
        wrapped = index_expr
    else:
        wrapped = IfExpr(index_expr < 0, index_expr + extent, index_expr)

    if inclusive_stop:
        return wrapped - 1
    return wrapped


def _always(index_expr: Any, comparison: Callable[[Any, Any], Any]) -> bool | None:
    """Whether the comparison of an index to zero holds for all symbol values, or None if it cannot be compared."""
    try:
        return comparison(index_expr, 0) == True
    except (TypeError, ValueError):
        return None


def _has_unknown_sign(index_expr: Any, extent: SymbolicType, is_nonnegative: SignAnalysis) -> bool:
    """Whether an index that is not always negative can be negative at run time."""
    if _always(index_expr, operator.ge) is not False:
        return False
    if isinstance(index_expr, sympy.Basic) and index_expr.is_integer is False:
        return False
    return not is_nonnegative(index_expr, extent)


def _fill_missing_slices(
    das, ast_ndslice, shape, partial_boolean_index: bool = False, is_nonnegative: SignAnalysis | None = None
):
    # Filling ndslice with default values from array dimensions
    # if ranges not specified (e.g., of the form "A[:]")
    ndslice = [None] * len(shape)
    offsets = []
    new_axes = []
    arrdims: dict[int, str] = {}
    idx = 0
    new_idx = 0
    has_ellipsis = False

    # Count new axes
    num_new_axes = sum(
        1 for dim in ast_ndslice if (dim is None or (isinstance(dim, ast.Constant) and dim.value is None))
    )

    for dim in ast_ndslice:
        if isinstance(dim, (str, list, slice)):
            dim = ast.Name(id=dim)
        elif isinstance(dim, ast.Tuple):
            # A literal tuple written directly in a dimension slot (e.g. the
            # second dimension of "A[:, (1, 2, 3)]") is unambiguously an index
            # array, never a (start, stop, step) slice range: Python's own
            # grammar makes "A[(1, 2, 3)]" and "A[1, 2, 3]" identical ASTs, so
            # a bare tuple that is the *entire* subscript is already unpacked
            # into separate per-dimension entries before this loop ever runs
            # (see astutils.subscript_to_ast_slice). The only way an
            # ast.Tuple node survives as a single `dim` here is if the source
            # had an explicit nested tuple among multiple indices/slices
            # ("A[:, (1, 2, 3)]") or a trailing comma ("A[(1, 2, 3),]"), and
            # both spellings mean advanced indexing in NumPy. The
            # (start, stop, step) sugar is represented elsewhere in this
            # module as a plain Python tuple of AST nodes (see the
            # `isinstance(dim, tuple)` branch below), never as an ast.Tuple,
            # so there is no ambiguity left to resolve. Re-encode it the way
            # the array-index path below expects (an ast.Name whose `id` is
            # the literal Python sequence).
            dim = ast.Name(id=[_parse_dim_atom(das, elt) for elt in dim.elts])

        if isinstance(dim, tuple):
            dim_extent = shape[idx]
            rb, re = _parse_dim_atom(das, dim[0] or 0), _parse_dim_atom(das, dim[1] or dim_extent)
            rb = _wrap_slice_bound(rb, dim_extent, inclusive_stop=False, is_nonnegative=is_nonnegative)
            re = _wrap_slice_bound(re, dim_extent, inclusive_stop=True, is_nonnegative=is_nonnegative)
            rs = _parse_dim_atom(das, dim[2] or 1)
            ndslice[idx] = (rb, re, rs)
            offsets.append(idx)
            idx += 1
            new_idx += 1
        elif (
            dim is Ellipsis
            or (isinstance(dim, ast.Constant) and dim.value is Ellipsis)
            or (isinstance(dim, ast.Name) and dim.id is Ellipsis)
        ):
            if has_ellipsis:
                raise IndexError('an index can only have a single ellipsis ("...")')
            has_ellipsis = True
            remaining_dims = len(ast_ndslice) - num_new_axes - idx - 1
            for j in range(idx, len(ndslice) - remaining_dims):
                ndslice[j] = (0, shape[j] - 1, 1)
                offsets.append(idx)  # ellipsis full ranges keep their axis
                idx += 1
                new_idx += 1
        elif dim is None or (isinstance(dim, ast.Constant) and dim.value is None) or inner_eval_ast(das, dim) is None:
            new_axes.append(new_idx)
            new_idx += 1
            # NOTE: Do not increment idx here
        elif isinstance(dim, ast.Name) and isinstance(dim.id, (list, tuple)):
            # List/tuple literal
            ndslice[idx] = (0, shape[idx] - 1, 1)
            arrdims[idx] = dim.id
            idx += 1
            new_idx += 1
        elif isinstance(inner_eval_ast(das, dim), slice):
            # slice literal
            resolved = inner_eval_ast(das, dim)
            rb, re, rs = resolved.start, resolved.stop, resolved.step
            if rb is None:
                rb = 0
            if re is None:
                re = shape[idx]
            if rs is None:
                rs = 1

            dim_extent = shape[idx]
            ndslice[idx] = (
                _wrap_slice_bound(rb, dim_extent, inclusive_stop=False, is_nonnegative=is_nonnegative),
                _wrap_slice_bound(re, dim_extent, inclusive_stop=True, is_nonnegative=is_nonnegative),
                rs,
            )
            idx += 1
            new_idx += 1
        elif isinstance(dim, ast.Name) and dim.id in das and isinstance(das[dim.id], slice):
            # compile-time slice object
            rb, re, rs = das[dim.id].start, das[dim.id].stop, das[dim.id].step
            if rb is None:
                rb = 0
            if re is None:
                re = shape[idx]
            if rs is None:
                rs = 1

            dim_extent = shape[idx]
            ndslice[idx] = (
                _wrap_slice_bound(rb, dim_extent, inclusive_stop=False, is_nonnegative=is_nonnegative),
                _wrap_slice_bound(re, dim_extent, inclusive_stop=True, is_nonnegative=is_nonnegative),
                rs,
            )
            offsets.append(idx)  # a slice keeps its axis, even length-1
            idx += 1
            new_idx += 1
        elif isinstance(dim, ast.Name) and dim.id in das and isinstance(das[dim.id], data.Array):
            # Accessing an array with another
            desc = das[dim.id]
            if desc.dtype == dtypes.bool:
                # Boolean array indexing. Two accepted forms: a mask covering
                # the WHOLE array, which must then be the only index; and --
                # only for callers that opt in via ``partial_boolean_index``,
                # since they must also be able to LOWER it -- a 1-D mask over a
                # SINGLE dimension (``A[0, mask]``), which may be combined with
                # other indices the way an integer index array can. Both are
                # NumPy spellings; only the first used to parse, and the second
                # failed as a dimensionality error rather than as the feature
                # gap it was.
                whole_array = tuple(desc.shape) == tuple(shape)
                one_dimension = (
                    partial_boolean_index and len(desc.shape) == 1 and idx < len(shape) and desc.shape[0] == shape[idx]
                )
                if whole_array and len(ast_ndslice) > 1:
                    raise IndexError(f'Invalid indexing into array "{dim.id}". Only one boolean array is allowed.')
                if not whole_array and not one_dimension:
                    raise IndexError(
                        f'Invalid indexing into array "{dim.id}". Shape of boolean index must match '
                        "the original array, or a single dimension of it."
                    )
            elif desc.dtype in (
                dtypes.int8,
                dtypes.int16,
                dtypes.int32,
                dtypes.int64,
                dtypes.uint8,
                dtypes.uint16,
                dtypes.uint32,
                dtypes.uint64,
            ):
                # Integer array indexing
                pass
            else:
                raise ValueError(
                    f'Unsupported indexing into array "{dim.id}". Only integer and boolean arrays are supported.'
                )

            if data._prod(desc.shape) == 1:
                # Special case: one-element array treated as scalar
                scalar_expr = wrap_scalar_index(pystr_to_symbolic(dim.id), shape[idx], is_nonnegative)
                ndslice[idx] = (scalar_expr, scalar_expr, 1)
            else:
                ndslice[idx] = (0, shape[idx] - 1, 1)
                arrdims[idx] = dim.id

            idx += 1
            new_idx += 1
        elif isinstance(dim, ast.Name) and dim.id in das and isinstance(das[dim.id], data.Scalar):
            scalar_expr = wrap_scalar_index(pystr_to_symbolic(dim.id), shape[idx], is_nonnegative)
            ndslice[idx] = (scalar_expr, scalar_expr, 1)
            idx += 1
            new_idx += 1
        else:
            r = pyexpr_to_symbolic(das, dim)
            if getattr(r, "is_Boolean", False) or getattr(r, "is_Relational", False) or isinstance(r, Relational):
                raise IndexError("Boolean expressions are not supported as scalar memlet indices")
            r = wrap_scalar_index(r, shape[idx], is_nonnegative)
            ndslice[idx] = r
            idx += 1
            new_idx += 1

    # Extend slices to unspecified dimensions
    for i in range(idx, len(shape)):
        # ndslice[i] = (0, shape[idx] - 1, 1)
        # idx += 1
        ndslice[i] = (0, shape[i] - 1, 1)
        offsets.append(i)

    return ndslice, offsets, new_axes, arrdims


def parse_memlet_subset(
    array: data.Data,
    node: ast.Name | ast.Subscript,
    das: dict[str, Any],
    parsed_slice: Any = None,
    partial_boolean_index: bool = False,
    is_nonnegative: SignAnalysis | None = None,
) -> tuple[subsets.Range, list[int], dict[int, str], list[int]]:
    """
    Parses an AST subset and returns access range, as well as new dimensions to
    add.

    :param array: Accessed data descriptor (used for filling in missing data,
                  e.g., negative indices or empty shapes).
    :param node: AST node representing whole array or subset thereof.
    :param das: Dictionary of defined arrays and symbols mapped to their values.
    :param partial_boolean_index: Accept a boolean mask that covers a single
                                  DIMENSION (``A[0, mask]``) rather than the
                                  whole array. Opt-in, because a caller that
                                  parses this form must also be able to lower
                                  it; the classic frontend cannot, and keeps
                                  rejecting it at parse time.
    :param is_nonnegative: Decides which indices to use as they are if the sign is only known at run time (see
                           ``wrap_scalar_index``). If None, no index is converted at run time.
    :return: A 4-tuple of (subset, list of new axis indices, index-to-array-dimension correspondence,
             list of subset dimensions that came from a slice/full range and must not be squeezed,
             empty when that provenance was not tracked).
    """
    # Get memlet range
    ndslice = [(0, s - 1, 1) for s in array.shape]
    extra_dims = []
    arrdims: dict[int, str] = {}
    if isinstance(node, ast.Subscript):
        # Parse and evaluate ND slice(s) (possibly nested)
        if parsed_slice:
            cnode = copy.copy(node)
            cnode.slice = parsed_slice
        else:
            cnode = node
        ast_ndslices = astutils.subscript_to_ast_slice_recursive(cnode)
        offsets = list(range(len(array.shape)))
        current_shape = list(array.shape)

        # Loop over nd-slices (A[i][j][k]...)
        subset_array = []
        for idx, ast_ndslice in enumerate(ast_ndslices):
            # Each nested slice indices into the surviving dimensions of the
            # previous slice, not the original array extents.
            current_offsets = offsets

            # Loop over the N dimensions
            ndslice, local_offsets, new_extra_dims, arrdims = _fill_missing_slices(
                das, ast_ndslice, current_shape, partial_boolean_index, is_nonnegative
            )
            local_subset = _ndslice_to_subset(ndslice)
            offsets = [current_offsets[i] for i in local_offsets]
            current_shape = [local_subset.size()[i] for i in local_offsets]
            if new_extra_dims and idx != (len(ast_ndslices) - 1):
                raise NotImplementedError("New axes only implemented for last slice")
            if arrdims and len(ast_ndslices) != 1:
                raise NotImplementedError("Array dimensions not implemented for consecutive subscripts")
            extra_dims = new_extra_dims
            subset_array.append(local_subset)

        subset = subset_array[0]

        # Compose nested indices, e.g., of the form "A[i,:,j,:][k,l]"
        for i in range(1, len(subset_array)):
            subset = subset.compose(subset_array[i])

        # 1:1 with ``subset`` only for a single subscript; nested A[i][j] narrows the space, leave untracked.
        slice_dims = list(offsets) if len(ast_ndslices) == 1 else []
    else:  # entire range -- every dim survives
        subset = _ndslice_to_subset(ndslice)
        slice_dims = list(range(len(array.shape)))

    return subset, extra_dims, arrdims, slice_dims


# Parses a memlet statement
def ParseMemlet(
    visitor,
    defined_arrays_and_symbols: dict[str, Any],
    node: MemletType,
    parsed_slice: Any = None,
    arrname: str | None = None,
    partial_boolean_index: bool = False,
    is_nonnegative: SignAnalysis = declared_nonnegative,
) -> MemletExpr:
    das = defined_arrays_and_symbols
    arrname = arrname or rname(node)
    if arrname not in das:
        raise DaceSyntaxError(visitor, node, f'Use of undefined data "{arrname}" in memlet')
    array = das[arrname]

    # Determine number of accesses to the memlet (default is the slice size)
    num_accesses = None
    write_conflict_resolution = None
    # Detects expressions of the form "A(2)[...]", "A(300)", "A(1, sum)[:]"
    if isinstance(node, ast.Call):
        if len(node.args) < 1 or len(node.args) > 3:
            raise DaceSyntaxError(
                visitor, node, "Number of accesses in memlet must be a number, symbolic expression, or -1 (dynamic)"
            )
        num_accesses = pyexpr_to_symbolic(das, node.args[0])
        if len(node.args) >= 2:
            write_conflict_resolution = node.args[1]
    elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Call):
        if len(node.value.args) < 1 or len(node.value.args) > 3:
            raise DaceSyntaxError(
                visitor, node, "Number of accesses in memlet must be a number, symbolic expression, or -1 (dynamic)"
            )
        num_accesses = pyexpr_to_symbolic(das, node.value.args[0])
        if len(node.value.args) >= 2:
            write_conflict_resolution = node.value.args[1]

    try:
        subset, new_axes, arrdims, slice_dims = parse_memlet_subset(
            array,
            node,
            das,
            parsed_slice,
            partial_boolean_index,
            is_nonnegative if Config.get_bool("frontend", "runtime_negative_indices") else None,
        )
    except IndexError:
        raise DaceSyntaxError(
            visitor,
            node,
            "Failed to parse memlet expression due to dimensionality. "
            f"Array dimensions: {array.shape}, expression in code: {astutils.unparse(node)}",
        )

    # If undefined, default number of accesses is the slice size
    if num_accesses is None:
        num_accesses = subset.num_elements()

    return MemletExpr(arrname, num_accesses, write_conflict_resolution, subset, new_axes, arrdims, slice_dims)


def parse_memlet(
    visitor,
    src: MemletType,
    dst: MemletType,
    defined_arrays_and_symbols: dict[str, data.Data],
    is_nonnegative: SignAnalysis = declared_nonnegative,
):
    srcexpr, dstexpr, localvar = None, None, None
    if isinstance(src, ast.Name) and rname(src) not in defined_arrays_and_symbols:
        localvar = rname(src)
    else:
        srcexpr = ParseMemlet(visitor, defined_arrays_and_symbols, src, is_nonnegative=is_nonnegative)
    if isinstance(dst, ast.Name) and rname(dst) not in defined_arrays_and_symbols:
        if localvar is not None:
            raise DaceSyntaxError(visitor, src, "Memlet source and destination cannot both be local variables")
        localvar = rname(dst)
    else:
        dstexpr = ParseMemlet(visitor, defined_arrays_and_symbols, dst, is_nonnegative=is_nonnegative)

    if srcexpr is not None and dstexpr is not None:
        # Create two memlets
        raise NotImplementedError
    elif srcexpr is not None:
        expr = srcexpr
    else:
        expr = dstexpr

    return localvar, Memlet.simple(expr.name, expr.subset, num_accesses=expr.accesses, wcr_str=expr.wcr)
