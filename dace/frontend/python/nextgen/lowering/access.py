# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Shared helpers for resolving canonical data accesses into repository
containers, subsets, and connector-substituted tasklet code.
"""

import ast
import copy
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy

from dace import data, dtypes, subsets, symbolic
from dace.config import Config
from dace.frontend.python import astutils
from dace.frontend.python.common import DaceSyntaxError
from dace.frontend.python.nextgen.common import UnsupportedFeatureError, symbolic_expression
from dace.frontend.python.nextgen.lowering.registry import LoweringState
from dace.frontend.python.nextgen.semantics.indexing import (
    SOURCE,
    IndexPlan,
    build_plan,
    index_slots,
    reverse_normalized,
    whole_container_plan,
)
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.sdfg.sdfg import InterstateEdge


@dataclass
class DataAccess:
    """A resolved read or write of a repository container."""

    container: str  #: Repository container name
    subset: subsets.Range  #: Accessed subset (in container index space)
    descriptor: data.Data
    #: The resolved NumPy index model of the subscript this access came from
    #: (see :mod:`~dace.frontend.python.nextgen.semantics.indexing`). Left off
    #: for a whole-container access, where :meth:`__post_init__` fills in the
    #: plan that says so -- every axis survives.
    plan: IndexPlan | None = None
    #: True when this access is a full-array pointer connector synthesized for
    #: an indirect (data-dependent-index) read: its subset must not be
    #: broadcast/indexed against an iteration space — the tasklet code indexes
    #: it directly (e.g. ``__in0[__ind1]``).
    indirect: bool = False
    #: Source axes the subscript traverses from the top down (``A[::-1]``). A
    #: memlet subset cannot express a reversal, so the subset stays forward and
    #: the direction is applied where the index is formed
    #: (:func:`indexed_subset`).
    reversed_axes: frozenset[int] = frozenset()
    #: True when the index form could not be modeled against the container's
    #: rank (more elements than axes, several ``Ellipsis``). Shape questions
    #: then fall back to squeezing every size-1 dimension, which is a guess --
    #: hence :attr:`unmodeled_new_axes`.
    unmodeled: bool = False
    #: True when the shared parser reported ``newaxis`` insertions on an
    #: :attr:`unmodeled` index. Squeezing and inserting against the same
    #: assumed shape can silently produce a wrong result, so consumers must
    #: refuse rather than guess (see ``rules.assign._lower_name_assign``).
    unmodeled_new_axes: bool = False

    def __post_init__(self) -> None:
        if self.plan is None and not self.unmodeled:
            # A whole-container access: every axis of the descriptor survives.
            self.plan = container_plan(self.descriptor)

    @property
    def is_scalar_access(self) -> bool:
        return self.subset.num_elements() == 1

    @property
    def numpy_shape(self) -> list:
        """
        The NumPy-semantic result shape of this access: slice-formed
        dimensions survive at their size **including size 1** (``a[0:1, :]``
        is ``(1, 10)``), integer-indexed dimensions are dropped (``a[0:20, 1]``
        is ``(20,)``), and ``newaxis`` positions are inserted as size-1
        dimensions. Empty for scalar element accesses with no newaxes.
        """
        if self.plan is None or self.plan.ndim != len(self.subset.ranges):
            # Unmodeled, or a subset whose rank does not line up with the plan:
            # all that can be said is which dimensions are degenerate.
            return nondegenerate_shape(self.subset)
        return self.plan.result_shape(self.subset.size())


def container_plan(descriptor: data.Data) -> IndexPlan:
    """
    The index plan of a whole-container access.

    A dace ``Scalar`` is a rank-0 value in NumPy terms even though its
    descriptor carries a ``(1,)`` shape, so it contributes no result axis --
    otherwise assigning a scalar into an element target reads as a rank-1
    operand broadcast into a rank-0 result.
    """
    return whole_container_plan(0 if isinstance(descriptor, data.Scalar) else len(descriptor.shape))


def nondegenerate_shape(subset: subsets.Range) -> list:
    """
    The shape of a subset with size-1 dimensions squeezed out.

    This is the *fallback* for an index form that could not be modeled, and
    the rank-matching helper for broadcasting — not the NumPy result shape.
    For that, use :attr:`DataAccess.numpy_shape`, which keeps a size-1
    dimension that the subscript wrote as a slice.
    """
    return [s for s in subset.size() if s != 1]


def kept_dimensions(slice_node: ast.expr, ndim: int) -> list[bool] | None:
    """
    Which subset dimensions a subscript keeps in its NumPy result shape:
    slice-formed indices keep their dimension, integer indices drop it, and
    unindexed trailing dimensions are kept.

    A thin view over :class:`~...semantics.indexing.IndexPlan` for callers that
    only need the per-dimension flags. Returns None (unknown -- caller must not
    blindly squeeze) when the index cannot be modeled against ``ndim``.
    """
    plan = build_plan(slice_node, ndim)
    return None if plan is None else plan.kept_dims


def resolve_access(node: ast.expr, state: LoweringState) -> DataAccess | None:
    """
    Resolve a canonical data reference (``Name``, structure member
    ``Attribute(Name)``, or a ``Subscript`` over either) to a repository data
    access. Returns None if the expression does not refer to a data container
    (e.g., a symbol or constant).
    """
    if isinstance(node, ast.Name):
        binding = state.context.resolve(node.id)
        if binding is None or binding.kind != "container":
            return None
        descriptor = state.context.containers[binding.container]
        return DataAccess(
            binding.container, subsets.Range.from_array(descriptor), descriptor, plan=container_plan(descriptor)
        )
    if isinstance(node, ast.Attribute):
        return _member_access(node, state)
    if isinstance(node, ast.Subscript):
        if isinstance(node.value, ast.Name):
            binding = state.context.resolve(node.value.id)
            if binding is None or binding.kind != "container":
                return None
            base_container = binding.container
            base_descriptor = state.context.containers[base_container]
        elif isinstance(node.value, ast.Attribute):
            member = _member_access(node.value, state)
            if member is None:
                return None
            base_container = member.container
            base_descriptor = member.descriptor
        else:
            return None
        node = promote_index_reads(node, state, ndim=len(base_descriptor.shape))
        node, reversed_axes = reverse_normalized(node, base_descriptor.shape, state.inference.constant_int)
        member_reads = _member_index_reads(node, state)
        if member_reads:
            # ``B[i, A.indices[idx]]``: indirection through a STRUCTURE MEMBER.
            # The plain-array spelling reaches the same conclusion below (the
            # parser renders ``indices[idx]`` as an applied function and
            # ``data_dependent_container_names`` recognizes it), but a member
            # read parses as an attribute of a symbol, which sympy then cannot
            # apply at all. Reporting it here keeps both spellings on the
            # tasklet indirection path instead of ending one of them in a
            # memlet-parse failure.
            raise state.context.unsupported(
                f"Data-dependent subscript index (reads {', '.join(sorted(member_reads))}) is not supported here",
                node,
                "data-dependent-subscript",
            )
        expr = state.inference.parse_access(node)
        subset = substitute_symbolic_scalars(expr.subset, state.context)
        if expr.arrdims:
            raise state.context.unsupported(
                "Advanced (array-valued) indexing is not supported yet", node, "data-dependent-subscript"
            )
        _, array_reads = data_dependent_container_names(subset, state.context)
        if array_reads:
            # An array element read left in an ELEMENT position of an
            # otherwise element-only subscript (x[A_col[j]]): genuine
            # indirection, lowered by the tasklet paths, not here.
            raise state.context.unsupported(
                f"Data-dependent subscript index (reads {', '.join(sorted(array_reads))}) is not supported here",
                node,
                "data-dependent-subscript",
            )
        _reject_out_of_range(node, subset, base_descriptor, state)
        plan = build_plan(node.slice, len(subset.ranges))
        return DataAccess(
            base_container,
            subset,
            base_descriptor,
            plan=plan,
            reversed_axes=reversed_axes,
            unmodeled=plan is None,
            unmodeled_new_axes=plan is None and bool(expr.new_axes),
        )
    return None


def _reject_out_of_range(
    node: ast.Subscript, subset: subsets.Range, descriptor: data.Data, state: LoweringState
) -> None:
    """
    Refuse a subscript whose bounds are known at compile time and fall outside
    the container.

    Only fully constant bounds against a fully constant dimension are judged;
    a symbolic extent could be anything at run time and is left alone. Negative
    indices have already been normalized against the shape by this point
    (``A[-1]`` on ``float64[5]`` arrives as ``A[4]``), so a negative bound here
    is genuinely below the array rather than a Python-style wrap.

    Without this the frontend emits the out-of-range memlet and the failure
    surfaces from SDFG validation as ``Memlet subset out-of-bounds``, naming a
    generated temporary instead of the user's expression -- and, when the
    program is never validated, not at all. It is what makes ``b, c, d = a``
    for a two-element leading axis a reportable error: canonicalization
    desugars it to ``d = __unpackN[2]``, which this rejects.

    :raises DaceSyntaxError: If a constant bound lies outside the container.
    """
    if isinstance(descriptor, data.Scalar) and isinstance(descriptor.dtype, dtypes.pyobject):
        raise UnsupportedFeatureError("Only Python can access the elements of a Python object", node=node)
    for axis, (bounds, size) in enumerate(zip(subset.ranges, descriptor.shape)):
        extent = _constant_bound(size)
        if extent is None:
            continue
        start, end = _constant_bound(bounds[0]), _constant_bound(bounds[1])
        # DaCe ranges are inclusive, so ``end`` addresses an element.
        if (start is not None and start < 0) or (end is not None and end >= extent):
            raise DaceSyntaxError(
                None,
                node,
                f'Index out of range in "{astutils.unparse(node)}": axis {axis} of this access spans '
                f"[{start}, {end}], but the container has {extent} element(s) along it.",
            )


def _constant_bound(value: Any) -> int | None:
    """The integer a subset bound or shape entry denotes, or None if it is
    symbolic."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _member_index_reads(node: ast.Subscript, state: LoweringState) -> list[str]:
    """
    The source texts of structure-member data reads sitting in this
    subscript's index (the ``A.indices[idx]`` in ``B[i, A.indices[idx]]``).

    Detection is AST-based and deliberately runs before the memlet parse: a
    member read reaches sympy as an attribute of a symbol, which raises rather
    than producing the applied function a plain array read would.
    """
    return [
        astutils.unparse(read)
        for read in indirect_index_reads(node, state)
        if any(isinstance(inner, ast.Attribute) for inner in ast.walk(read))
    ]


def keeps_range(node: ast.Subscript, state: LoweringState, ndim: int | None = None) -> bool:
    """
    Whether a subscript's result still spans a range in some dimension, which
    is what decides whether indirection can express it at all (indirection
    lowers a whole-ELEMENT read).

    A range need not be written as a slice: indexing fewer dimensions than the
    array has leaves the rest whole (``G[k, E, neigh[a, b]]`` on a 5-D ``G``),
    and ``Ellipsis`` stands for however many of those there are.

    :param ndim: The base container's rank, when the caller already knows it.
    """
    elements = index_elements(node.slice)
    if any(isinstance(element, ast.Slice) for element in elements):
        return True
    if any(isinstance(element, ast.Constant) and element.value is Ellipsis for element in elements):
        return True
    if ndim is None:
        base = resolve_access(node.value, state) if isinstance(node.value, (ast.Name, ast.Attribute)) else None
        if base is None:
            return False
        ndim = len(base.subset.ranges)
    # ``newaxis`` consumes no source dimension (see ``kept_dimensions``).
    indexed = [element for element in elements if not (isinstance(element, ast.Constant) and element.value is None)]
    return len(indexed) < ndim


def promote_index_reads(
    node: ast.Subscript, state: LoweringState, force_elements: bool = False, ndim: int | None = None
) -> ast.Subscript:
    """
    Rewrite the data reads inside a subscript's index that belong on the SYMBOL
    side into symbols defined from them, each by an interstate assignment
    (:class:`~...treenodes.AssignNode`) emitted just before the access -- the
    same mechanism dynamic map bounds use.

    ``doc/extensions/symbolic.rst`` puts a quantity consumed in a range on the
    symbol side, and that is decided by the index FORM, not by the extent it
    happens to produce:

    - every SLICE BOUND is a range bound, including one that spans a single
      element (``A[n:n + 1]``). Left as data, a container name in a range
      prints where the code generator expects a symbol, and lowering it as
      indirection instead is worse still: the source goes behind a pointer
      connector and the slice stays in the tasklet code
      (``__out = __in0[0:__in1] + 1.0``), from which the code generator drops
      the subscript entirely and emits pointer arithmetic;
    - an ELEMENT position too, but only when the subscript still spans a range
      somewhere (``A[col[i], 0:5]``, and equally ``G[k, E, neigh[a, b]]`` on a
      5-D ``G``, where the unindexed dimensions stay whole -- see
      :func:`keeps_range`). Indirection lowers a whole-element read, so a
      subscript that keeps a range cannot use it at all -- that shape reached
      SDFG construction as ``__in0[__in1, 0:5]`` and failed there.

    An element position in an otherwise element-only subscript (``A[n]``,
    ``x[A_col[j]]``) is left alone: that IS indirection, which the tasklet
    paths lower by reading the index as data (with the conflict resolution an
    indirect write needs).

    Symbols are cached (``LoweringState.index_symbols``), keyed by the read they
    are defined from, so a target and the operands of one statement share a
    single definition -- ``O[0:n] = A[0:n] + 1.0`` needs its two subsets to
    agree on one symbol, not on two symbols that merely hold equal values. Reuse
    is offered past the defining statement only while the value provably cannot
    have changed (``LoweringState.reusable_index_symbol``), which is what makes
    the ANF temporaries of one source expression agree as well.

    :param force_elements: Promote element positions unconditionally. Set when
        the subscript is itself becoming an interstate assignment's right-hand
        side (``O[0:ends[k]]`` defines a symbol from ``ends[k]``, so ``k`` has
        to be a symbol there too -- an interstate edge cannot read data).
    :raises UnsupportedFeatureError: If a read that has to be promoted is not
        of integer type, which is a genuine feature gap.
    """
    elements = index_elements(node.slice)
    ranged = force_elements or keeps_range(node, state, ndim)
    sources: list[ast.expr] = []
    for element in elements:
        if isinstance(element, ast.Slice):
            sources.extend(bound for bound in (element.lower, element.upper, element.step) if bound is not None)
        elif ranged or _invariant_scalar_index(element, state):
            sources.append(element)

    replacements: dict[str, str] = {}
    for source in sources:
        for read in scalar_data_reads(source, state):
            key = astutils.unparse(read)
            if key not in replacements:
                replacements[key] = _index_symbol(read, node, state)
    if not replacements:
        return node
    promoted = astutils.copy_tree(node)
    promoted.slice = substitute_index_reads(promoted.slice, replacements)
    return ast.fix_missing_locations(ast.copy_location(promoted, node))


def _invariant_scalar_read(read: ast.expr, state: LoweringState) -> bool:
    """Whether one data read in an index position is an integer scalar that holds a single value."""
    if not isinstance(read, ast.Name):
        return False
    if read.id in state.context.assigned_source_names:
        # Assigned somewhere, so invariant only if it is assigned EXACTLY once
        # with every read inside the assigning block -- what
        # ``foldable_scalar_names`` establishes -- and only if the value comes
        # straight from a container element. ``N = d[0]`` then holds one value
        # for every index that reads it, exactly like a parameter does, and has
        # nothing better to become. ``l = i + k`` is arithmetic the promotion
        # and constant-propagation passes fold into the subset themselves, and
        # defining a symbol from it first freezes that chain half-way.
        if read.id not in state.context.foldable_scalar_names:
            return False
        if read.id not in state.context.data_sourced_scalar_names:
            return False
    binding = state.context.bindings.get(read.id)
    if binding is None or binding.kind != "container" or binding.container is None:
        return False
    descriptor = state.context.containers.get(binding.container)
    if not isinstance(descriptor, data.Scalar):
        return False
    dtype = descriptor.dtype
    return isinstance(dtype, dtypes.typeclass) and dtype in dtypes.INTEGER_TYPES


def _invariant_scalar_index(element: ast.expr, state: LoweringState) -> bool:
    """
    Whether an element index reads only scalars that hold a single value for the
    whole run -- a parameter the program never assigns, or a name it assigns once
    before every use.

    ``A[i, j, l] = A[i, j, k] + A[i, j, l]`` with a scalar argument ``l`` is an
    element-only subscript, which normally lowers as indirection: the index goes
    into a tasklet connector and the array is read WHOLE, because the position is
    not known to the memlet. That whole-array read hides the access pattern from
    every analysis downstream -- ``LoopToMap`` cannot prove the iterations
    independent and refuses the loop.

    Such a scalar costs a single interstate assignment to define a symbol from,
    which makes the subset exact; that is what the classic frontend does. The
    index may be compound (``a[i - 1 + N]``) as long as EVERY data read in it
    qualifies -- one that does not really is data-dependent and belongs in
    indirection.

    :param element: One element position of a subscript's index.
    :param state: The lowering state to resolve names in.
    :return: True if the index should be promoted to a symbol.
    """
    if Config.get_bool("frontend", "runtime_negative_indices"):
        # A subset cannot wrap a negative index; ``wrap_negative_indices`` does that
        # on the indirection path, so leave the index there while wraparound is on.
        return False
    reads = scalar_data_reads(element, state)
    return bool(reads) and all(_invariant_scalar_read(read, state) for read in reads)


def _index_symbol(read: ast.expr, node: ast.AST, state: LoweringState) -> str:
    """
    The symbol defined from a single data read in an index position, reusing
    this statement's definition of the same read if there is one.

    The read becomes an interstate assignment's right-hand side, which can name
    symbols but not data, so its own indices are promoted first (``ends[k]``
    with a scalar ``k`` defines its symbol from ``ends[__idx_k_0]``).
    """
    if isinstance(read, ast.Subscript):
        read = promote_index_reads(read, state, force_elements=True)
    access = resolve_access(read, state)
    expression = scalar_read_expression(access, state) if access is not None else None
    if expression is None or data_dependent_container_names(access.subset, state.context) != (set(), set()):
        raise state.context.unsupported(
            f'Subscript index reads "{astutils.unparse(read)}", which is not a single element of known position',
            node,
            "data-dependent-subscript",
        )
    existing = state.reusable_index_symbol(expression)
    if existing is not None:
        return existing
    dtype = access.descriptor.dtype
    if not isinstance(dtype, dtypes.typeclass) or dtype not in dtypes.INTEGER_TYPES:
        raise state.context.unsupported(
            f'Subscript index depends on non-integer data "{access.container}"', node, "data-dependent-subscript"
        )
    # A structure member arrives as a dotted repository path, which is not a
    # legal symbol name.
    symbol_name = state.context.fresh_name(f"__idx_{access.container.lstrip('_').replace('.', '_')}_")
    state.context.symbols[symbol_name] = symbolic.symbol(symbol_name, dtype)
    state.emitter.emit(
        tn.AssignNode(
            name=symbol_name, value=CodeBlock(expression), edge=InterstateEdge(assignments={symbol_name: expression})
        )
    )
    state.record_index_symbol(expression, symbol_name, (access.container,))
    return symbol_name


def scalar_read_expression(access: DataAccess, state: LoweringState) -> str | None:
    """A single-element access rendered for an interstate assignment
    (``bounds[0]``), or None if the access is not one element.

    A :class:`~dace.data.Scalar` is named on its own: it generates as a value,
    not as a pointer, so subscripting it does not compile (the same
    array-versus-scalar distinction the classic frontend draws when it defines
    a symbol from a container -- see ``newast.ProgramVisitor.
    _parse_sdfg_call``). Views only exist inside of SDFG states, so their
    elements are read from the container behind them, or copied to a new scalar.
    """
    if isinstance(access.descriptor, data.Scalar):
        return access.container
    try:
        if data._prod(access.subset.size()) != 1:
            return None
    except TypeError:
        return None
    container, index = access.container, access.subset.min_element()
    while container in state.emitter.views:
        memlet = state.emitter.views[container]
        view, viewed = state.context.containers[container], state.context.containers[memlet.data]
        container, index = memlet.data, _index_behind_view(index, view, viewed, memlet.subset)
        if index is None:  # For example, a reshaped array: a state has to read the element
            element = state.context.add_container("__element", data.Scalar(access.descriptor.dtype), transient=True)
            state.emitter.emit(tn.CopyNode(target=element, memlet=Memlet(data=access.container, subset=access.subset)))
            return element
    return f"{container}[{', '.join(str(begin) for begin in index)}]"


def _index_behind_view(
    index: Sequence[Any], view: data.Data, viewed: data.Data, subset: subsets.Subset
) -> list[Any] | None:
    """
    Finds an element of a view in the container that it refers to.

    :param index: The index of the element in the view.
    :param view: The descriptor of the view.
    :param viewed: The descriptor of the container.
    :param subset: The elements of the container that the view contains.
    :return: The index in the container, or None if the view is not a slice of it, such as a reshaped array.
    """
    if not isinstance(view, data.Array) or not isinstance(viewed, data.Array) or not isinstance(subset, subsets.Range):
        return None
    result = subset.min_element()
    sizes = subset.size()
    dimensions = [i for i, size in enumerate(sizes) if size != 1]
    view_dimensions = [i for i, size in enumerate(view.shape) if size != 1]
    if len(dimensions) != len(view_dimensions):
        return None
    for i, j in zip(dimensions, view_dimensions):
        _, _, step = subset.ranges[i]
        if sizes[i] != view.shape[j] or viewed.strides[i] * step != view.strides[j]:
            return None
        result[i] += index[j] * step
    return result


def substitute_symbolic_scalars(subset, context):
    """
    Put back the symbolic VALUE of any materialized scalar a subset references.

    Canonicalization hoists a compound index expression into a temporary
    (``O[i * 96:(i + 1) * 96]`` becomes ``__anf0 = i + 1; O[i * 96:__anf0 *
    96]``), and that temporary is materialized as a scalar container. In a
    subset the container NAME is meaningless -- it reads as a data-dependent
    index, which inside a dataflow scope is refused outright, and even outside
    one it keeps sizes like ``__anf0 * 96 - i * 96`` from folding to 96.

    A source name the program indexes with (``jC = i * C2 + j`` … ``C[jC]``)
    reaches the same place from the other direction: without its value the
    subscript becomes an indirection through a scalar connector, which is both
    slower and opaque to the map transformations.

    The scalars that hold a compile-time symbolic value record it
    (``ProgramContext.symbolic_scalar_values``, written for ANF temps and for
    the source names ``foldable_scalar_names`` clears, precisely so the value
    survives materialization), so substituting it back recovers the expression
    the source wrote.
    """
    if not context.symbolic_scalar_values:
        return subset
    replacements = {symbolic.pystr_to_symbolic(name): value for name, value in context.symbolic_scalar_values.items()}
    if not replacements:
        return subset
    try:
        substituted = copy.deepcopy(subset)
        substituted.replace(replacements)
        return substituted
    except Exception:
        return subset  # A subset shape the substitution cannot rewrite: leave it alone


def data_dependent_container_names(subset: subsets.Range, context) -> tuple[set, set]:
    """
    Names referenced by a subset's index expressions that are themselves
    bound to data containers (rather than symbols), split into scalar
    containers and array reads -- e.g. the ``A_col`` in ``x[A_col[j]]``.

    The shared memlet parser (``dace.frontend.python.memlet_parser``)
    represents an inner subscript it cannot evaluate as a compile-time
    constant as an un-evaluated applied sympy function (e.g. ``A_col(j)``),
    so the true free symbols of the subset (``subsets.Range.free_symbols``,
    built from ``sympy.Expr.free_symbols``) do not include ``A_col`` -- only
    ``dace.symbolic.free_symbols_and_functions`` reports both the real
    symbols and any function heads.

    Used as a soundness guard: array reads in an index are genuine
    indirection and only the explicit-tasklet rule implements them (see
    ``lowering/rules/dataflow_explicit.py``); scalar containers are
    legitimate at control-flow level (scalar-to-symbol promotion applies)
    but not inside dataflow scopes.

    :return: A 2-tuple of (scalar container names, array read names).
    """
    names = set()
    for dim in subset.ranges:
        for component in dim:
            names |= symbolic.free_symbols_and_functions(component)
    scalar_reads = set()
    array_reads = set()
    for name in names:
        binding = context.resolve(name)
        if binding is None or binding.kind != "container":
            continue
        descriptor = context.containers[binding.container]
        if isinstance(descriptor, data.Scalar):
            scalar_reads.add(name)
        else:
            array_reads.add(name)
    return scalar_reads, array_reads


def _member_access(node: ast.Attribute, state: LoweringState) -> DataAccess | None:
    """Resolve a whole structure-member access (``tracers.data``) to its
    dotted repository data path."""
    if not isinstance(node.value, ast.Name):
        return None
    member = state.context.member_access_of(node.value.id, node.attr)
    if member is None:
        return None
    path, descriptor = member
    return DataAccess(path, subsets.Range.from_array(descriptor), descriptor, plan=container_plan(descriptor))


def wrap_negative_indices(index_node: ast.expr, extents: Sequence[Any]) -> ast.expr:
    """
    Apply Python's wraparound to the element indices of an indirect access.

    An indirect read indexes the base POINTER from tasklet code, so a negative
    index reads before the array rather than counting back from its end. On the
    subset path ``memlet_parser._wrap_scalar_index`` handles this; here the wrap
    has to go into the code, and as a conditional expression rather than ``%``,
    which is C++'s truncating modulo in tasklet code -- the same reasoning as
    :func:`...advanced_indexing.index_expressions`.

    Gated on ``frontend.runtime_negative_indices`` like every other runtime wrap,
    so the default path stays byte-identical.

    :param index_node: The index expression, a tuple for a multidimensional access.
    :param extents: The number of elements the access spans per axis.
    :return: The index expression, wrapped where it could be negative.
    """
    if not Config.get_bool("frontend", "runtime_negative_indices"):
        return index_node
    elements = index_node.elts if isinstance(index_node, ast.Tuple) else [index_node]
    if len(elements) != len(extents):
        return index_node
    wrapped = [_wrap_one_index(element, extent) for element, extent in zip(elements, extents)]
    if not isinstance(index_node, ast.Tuple):
        return wrapped[0]
    index_node.elts = wrapped
    return index_node


def _wrap_one_index(element: ast.expr, extent: Any) -> ast.expr:
    """One axis of :func:`wrap_negative_indices`, left alone if its extent will not parse."""
    try:
        size = ast.parse(symbolic.symstr(extent), mode="eval").body
    except SyntaxError:
        return element
    wrapped = ast.IfExp(
        test=ast.Compare(left=astutils.copy_tree(element), ops=[ast.Lt()], comparators=[ast.Constant(value=0)]),
        body=ast.BinOp(left=astutils.copy_tree(element), op=ast.Add(), right=size),
        orelse=astutils.copy_tree(element),
    )
    return ast.fix_missing_locations(ast.copy_location(wrapped, element))


def indirect_index_reads(array_expression: ast.expr, state: LoweringState) -> list[ast.expr]:
    """
    The outermost data-access subexpressions inside a subscript's index (e.g.
    the ``A_col[j]`` in ``x[A_col[j]]``), or an empty list when the index is
    data-independent. Detection is AST-based and must run BEFORE
    :func:`resolve_access`: the shared memlet parser silently represents an
    inner data subscript it cannot evaluate as an applied sympy function, so a
    parse would not fail — it would produce a subset that references runtime
    data as if it were symbolic.

    Used by both the explicit-tasklet memlet rule and the elementwise
    computation mechanism to detect and lower genuine indirection
    (``x[A_col[j]]``) as a full-array connector plus synthetic index
    connectors, rather than falling back to the interpreter.

    Indirection lowers a whole-ELEMENT read, so a subscript that keeps a range
    (``A[0:n]``, ``A[col[i], 0:5]``) has none: its data-dependent indices
    belong on the symbol side and are promoted there by
    :func:`promote_index_reads`. Reporting them here instead put the source
    behind a pointer connector and left the slice in the tasklet code
    (``__out = __in0[0:__in1] + 1.0``), from which the code generator drops the
    subscript entirely and emits ``__in0_0 + 1.0`` -- pointer arithmetic where
    an element was meant, caught only by the C++ compiler.

    Only *scalar* index reads count. A whole-array index (``A[indices]``) is
    NumPy advanced indexing — a different feature, with its own broadcasting
    and result-shape rules — and is left to :func:`resolve_access`, which
    rejects it as ``arrdims``. Treating it as indirection produces a tree that
    passes the callback-discrepancy check but cannot be converted to a valid
    SDFG: the index array inherits the *base* array's subset, so ``A[indices]``
    with ``A: float64[20]`` and ``indices: int32[3]`` emits ``indices[0:20]``,
    an out-of-bounds memlet. Verified for ``A[indices, 4]``,
    ``A[rows, columns]`` and ``A[indices, 2:7:2, [15, 10, 1]]`` — all three
    fail SDFG construction, two of them while scoring as successes.
    """
    if not isinstance(array_expression, ast.Subscript):
        return []
    if keeps_range(array_expression, state):
        return []
    elements = index_elements(array_expression.slice)
    reads: list[ast.expr] = []
    seen: set = set()
    for element in elements:
        # A scalar parameter the program never writes belongs on the symbol side
        # for the same reason a range bound does: it is one value for the whole
        # run, so ``promote_index_reads`` can make the subset exact instead of
        # hiding the position behind an indirection connector.
        if _invariant_scalar_index(element, state):
            continue
        for read in scalar_data_reads(element, state):
            key = astutils.unparse(read)
            if key not in seen:
                seen.add(key)
                reads.append(read)
    return reads


def scalar_data_reads(expression: ast.expr, state: LoweringState) -> list[ast.expr]:
    """
    The outermost single-element data reads inside an expression, in order of
    first appearance and deduplicated by source text. Shared by
    :func:`indirect_index_reads` (which lowers them as tasklet connectors) and
    :func:`promote_index_reads` (which defines symbols from them).
    """
    reads: list[ast.expr] = []
    seen: set = set()

    class _Collector(ast.NodeVisitor):
        def _try_collect(self, node: ast.expr) -> bool:
            if not isinstance(getattr(node, "ctx", ast.Load()), ast.Load):
                return False
            access = resolve_access(node, state)  # UnsupportedFeatureError propagates (nested indirection)
            if access is None or not access.is_scalar_access:
                return False
            if access.container in state.context.symbolic_scalar_values:
                # A scalar that also carries a compile-time symbolic value is
                # not a data read: ``substitute_symbolic_scalars`` puts the
                # value back into the subset, so the index is symbol-side and
                # needs neither an indirection connector nor a defined symbol.
                return False
            key = astutils.unparse(node)
            if key not in seen:
                seen.add(key)
                reads.append(node)
            return True

        def visit_Subscript(self, node: ast.Subscript) -> None:
            if not self._try_collect(node):
                self.generic_visit(node)

        def visit_Attribute(self, node: ast.Attribute) -> None:
            if not self._try_collect(node):
                self.generic_visit(node)

        def visit_Name(self, node: ast.Name) -> None:
            self._try_collect(node)

    _Collector().visit(expression)
    return reads


def index_elements(slice_node: ast.expr) -> list[ast.expr]:
    """The per-dimension elements of a subscript index, as a flat list.

    Kept as the lowering-side spelling of
    :func:`~dace.frontend.python.nextgen.semantics.indexing.index_slots`, which
    owns the definition."""
    return index_slots(slice_node)


def resolve_symbol_names(node: ast.expr, state: LoweringState) -> ast.expr:
    """
    Return a copy of an expression with source-level names replaced by their
    repository names or compile-time values, so emitted code blocks reference
    tree containers and symbols directly.
    """

    class _Resolver(ast.NodeTransformer):
        def visit_Name(self, name_node: ast.Name) -> ast.expr:
            binding = state.context.resolve(name_node.id)
            if binding is not None and binding.kind == "container":
                name_node.id = binding.container
                return name_node
            if binding is not None and binding.kind == "static":
                elements = [
                    self.visit(astutils.copy_tree(e)) for e in state.context.static_values[name_node.id].elements
                ]
                return ast.copy_location(ast.Tuple(elts=elements, ctx=ast.Load()), name_node)
            return state.inference.compile_time_expression(name_node) or name_node

        def visit_Attribute(self, attribute_node: ast.Attribute) -> ast.expr:
            return state.inference.compile_time_expression(attribute_node) or self.generic_visit(attribute_node)

        def visit_Subscript(self, subscript_node: ast.Subscript) -> ast.expr:
            return state.inference.compile_time_expression(subscript_node) or self.generic_visit(subscript_node)

    return ast.fix_missing_locations(_Resolver().visit(astutils.copy_tree(node)))


def resolve_condition_names(node: ast.expr, state: LoweringState) -> ast.expr:
    """
    Resolve names in a control-flow condition, reading the VALUE of a bare
    one-element container rather than naming the container itself.

    A condition is unparsed into a code block the state machine evaluates
    directly, where a container name generates its C *pointer*. ``if flag:``
    on a one-element container therefore tested an address, which is never
    null, and the branch was always taken. This is what a call in condition
    position reduces to -- ``if simple_condition(i):`` becomes a bare name once
    canonicalization has bound the call to its return container -- so
    subscript such a name to make the condition read the value.

    Containers with more than one element are left alone: truth of a whole
    array is not a condition the SDFG can evaluate, and the caller's
    :class:`~...common.UnsupportedFeatureError` fallback handles it.

    :param node: The condition expression, in canonical form.
    :param state: The lowering state holding the container repository.
    :return: A copy of the expression with repository names substituted.
    """
    result = resolve_symbol_names(node, state)
    if not any(isinstance(child, (ast.Name, ast.Call)) for child in ast.walk(result)):
        try:
            return ast.copy_location(ast.Constant(value=bool(astutils.evalnode(result, {}))), node)
        except (SyntaxError, ValueError):
            pass  # Not known at compile time

    class _Dereferencer(ast.NodeTransformer):
        def visit_Compare(self, compare: ast.Compare) -> ast.AST:
            """Replaces ``x in (a, b)`` with ``x == a or x == b``."""
            self.generic_visit(compare)
            if len(compare.ops) != 1 or not isinstance(compare.ops[0], (ast.In, ast.NotIn)):
                return compare
            elements = compare.comparators[0]
            if not isinstance(elements, ast.Tuple) or not elements.elts:
                return compare
            is_in = isinstance(compare.ops[0], ast.In)
            tests = [
                ast.Compare(left=compare.left, ops=[ast.Eq() if is_in else ast.NotEq()], comparators=[element])
                for element in elements.elts
            ]
            return tests[0] if len(tests) == 1 else ast.BoolOp(op=ast.Or() if is_in else ast.And(), values=tests)

        def visit_Subscript(self, subscript_node: ast.Subscript) -> ast.AST:
            # Only the index expression can hold a bare name to dereference;
            # the value slot is already an element access.
            subscript_node.slice = self.visit(subscript_node.slice)
            return subscript_node

        def visit_Name(self, name_node: ast.Name) -> ast.AST:
            descriptor = state.context.containers.get(name_node.id)
            # A Scalar already generates as a value, not as a pointer.
            if descriptor is None or isinstance(descriptor, data.Scalar):
                return name_node
            if data._prod(descriptor.shape) != 1:
                return name_node
            index = ast.Tuple(elts=[ast.Constant(value=0) for _ in descriptor.shape], ctx=ast.Load())
            return ast.copy_location(ast.Subscript(value=name_node, slice=index, ctx=ast.Load()), name_node)

    return ast.fix_missing_locations(_Dereferencer().visit(result))


def substitute_data_operands(
    expr: ast.expr, state: LoweringState, connector_prefix: str = "__in"
) -> tuple[str, list[tuple[str, DataAccess]]]:
    """
    Replace every data access in a canonical (flat) expression with a fresh
    tasklet connector name.

    Indirect (data-dependent-index) reads such as ``x[A_col[j]]`` lower as a
    full-array pointer connector plus synthetic index connectors, with the
    element access moved into the rewritten code (``__in0[__in1]``) — the same
    scheme as the explicit-tasklet memlet rule
    (:mod:`~dace.frontend.python.nextgen.lowering.rules.dataflow_explicit`),
    applied here to ordinary (non-tasklet-syntax) computations.

    :return: A 2-tuple of (rewritten expression source, list of
             (connector, access) pairs in order of first appearance).
    """
    operands: list[tuple[str, DataAccess]] = []
    seen: dict = {}
    rewritten = astutils.copy_tree(expr)

    class _Substituter(ast.NodeTransformer):
        def visit_Subscript(self, subscript_node: ast.Subscript) -> ast.AST:
            if isinstance(subscript_node.ctx, ast.Load):
                if isinstance(subscript_node.value, (ast.Name, ast.Attribute)):
                    reads = indirect_index_reads(subscript_node, state)
                    if reads:
                        return self._indirect_subscript(subscript_node)
                access = resolve_access(subscript_node, state)
                if access is not None:
                    return self._connector_for(subscript_node, access)
            return state.inference.compile_time_expression(subscript_node) or self.generic_visit(subscript_node)

        def visit_Attribute(self, attribute_node: ast.Attribute) -> ast.AST:
            if isinstance(attribute_node.ctx, ast.Load):
                access = resolve_access(attribute_node, state)
                if access is not None:
                    return self._connector_for(attribute_node, access)
            return state.inference.compile_time_expression(attribute_node) or self.generic_visit(attribute_node)

        def visit_Name(self, name_node: ast.Name) -> ast.AST:
            if isinstance(name_node.ctx, ast.Load):
                access = resolve_access(name_node, state)
                if access is not None:
                    return self._connector_for(name_node, access)
            value = state.inference.compile_time_expression(name_node)
            if value is None and name_node.id not in state.context.symbols:
                raise state.context.unsupported(
                    f'Generated code cannot use the value of "{name_node.id}"', name_node, "compile-time-value"
                )
            return value or name_node

        def visit_Constant(self, constant: ast.Constant) -> ast.AST:
            # The replacements import this package
            from dace.frontend.python.replacements.operators import constant_code

            if not isinstance(constant.value, numpy.floating):
                return constant
            code = ast.parse(constant_code(constant.value), mode="eval").body
            return code if isinstance(code, ast.Call) else constant

        def visit_Call(self, call: ast.Call) -> ast.AST:
            call.args = [self.visit(argument) for argument in call.args]
            call.keywords = [self.visit(keyword) for keyword in call.keywords]
            return call

        def _indirect_subscript(self, node: ast.Subscript) -> ast.AST:
            base_access = resolve_access(node.value, state)
            if base_access is None or isinstance(base_access.descriptor.dtype, dtypes.pyobject):
                raise state.context.unsupported(
                    f"Indirect access references unknown or interpreter-only container "
                    f'"{astutils.unparse(node.value)}"',
                    node,
                    "indirect-memlet",
                )
            base_key = astutils.unparse(node.value) + "\0indirect"
            if base_key not in seen:
                connector = f"{connector_prefix}{len(operands)}"
                operands.append(
                    (
                        connector,
                        DataAccess(base_access.container, base_access.subset, base_access.descriptor, indirect=True),
                    )
                )
                seen[base_key] = connector
            connector = seen[base_key]
            index_node = self.visit(astutils.copy_tree(node.slice))
            index_node = wrap_negative_indices(index_node, base_access.subset.size())
            # Built as an AST rather than round-tripped through source: an
            # unparsed index tuple carries parentheses, and ``base[(i, 1:3)]``
            # is not valid Python even though ``base[i, 1:3]`` is.
            replacement = ast.Subscript(value=ast.Name(id=connector, ctx=ast.Load()), slice=index_node, ctx=ast.Load())
            return ast.fix_missing_locations(ast.copy_location(replacement, node))

        def _connector_for(self, original: ast.expr, access: DataAccess) -> ast.Name:
            key = astutils.unparse(original)
            if key not in seen:
                connector = f"{connector_prefix}{len(operands)}"
                operands.append((connector, access))
                seen[key] = connector
            return ast.copy_location(ast.Name(id=seen[key], ctx=ast.Load()), original)

    code = astutils.unparse(ast.fix_missing_locations(_Substituter().visit(rewritten)))
    return code, operands


def substitute_index_reads(index_expression: ast.expr, index_names: dict[str, str]) -> ast.expr:
    """
    Replace collected data reads in an index expression with their synthetic
    connector names (matched by unparsed source text). Shared between the
    explicit-tasklet indirect-memlet rule
    (:mod:`~dace.frontend.python.nextgen.lowering.rules.dataflow_explicit`)
    and :func:`lower_indirect_write` below -- both move a data-dependent
    index's element access into tasklet code the same way.
    """
    result = astutils.copy_tree(index_expression)

    class _Replacer(ast.NodeTransformer):
        def visit(self, node: ast.AST) -> ast.AST:
            key = astutils.unparse(node) if isinstance(node, ast.expr) else None
            if key in index_names:
                return ast.copy_location(ast.Name(id=index_names[key], ctx=ast.Load()), node)
            return super().visit(node)

    return ast.fix_missing_locations(_Replacer().visit(result))


def lower_indirect_write(
    target: ast.Subscript, value: ast.expr, statement: ast.stmt, state: LoweringState, wcr: str | None = None
) -> bool:
    """
    Lower a write into a subscript whose index is data-dependent
    (``hist[bin] += 1``, ``hist[bin] = x``) inside a dataflow scope, as a
    genuine indirect write: the base array becomes a full-array OUTPUT
    connector, each data-dependent index subexpression becomes a synthetic
    input connector, and the element write moves into the tasklet code
    (``__arr[__ind0, ...] = <value>``) -- the mirror of this module's own
    READ-side indirection (:func:`substitute_data_operands`'s
    ``_indirect_subscript``), and the same shape
    ``rules/dataflow_explicit.py::_lower_indirect_memlet`` already implements
    for explicit-tasklet syntax (``local >> A[A_col[j]]``), ported here for
    ordinary assignment statements, which have no such syntax to hook into.

    Returns False when the target's index is not actually data-dependent (no
    indirect reads found), so the caller falls through to the ordinary
    paths -- which, for that case, correctly resolve the target directly.

    :param wcr: Conflict-resolution lambda for an accumulating write
                (``hist[bin] += 1``). An indirect write takes WCR
                UNCONDITIONALLY when accumulating -- a stronger rule than
                ``conflict.accumulation_wcr`` applies to a plain (direct)
                target: the index expression may name the same element from
                two different map iterations, and no subset inspection can
                rule that out (the same reasoning
                ``advanced_indexing.emit_scatter`` already applies to
                accumulating advanced-index writes). A plain (non-accumulating)
                overwrite needs no WCR: like NumPy's own fancy-index
                assignment, which of several colliding writes wins is
                unspecified, not a correctness hazard the frontend must guard.
    :raises UnsupportedFeatureError: If the base container or an index read is
        unknown or interpreter-only (a pyobject scalar from an earlier
        callback fallback, which cannot participate in dataflow).
    """
    if not isinstance(target.value, (ast.Name, ast.Attribute)):
        return False
    reads = indirect_index_reads(target, state)
    if not reads:
        return False
    base_access = resolve_access(target.value, state)
    if base_access is None or isinstance(base_access.descriptor.dtype, dtypes.pyobject):
        raise state.context.unsupported(
            f'Indirect write references unknown or interpreter-only container "{astutils.unparse(target.value)}"',
            target,
            "indirect-memlet",
        )

    index_names: dict[str, str] = {}
    in_memlets: dict[str, Memlet] = {}
    for read in reads:
        access = resolve_access(read, state)
        if access is None or isinstance(access.descriptor.dtype, dtypes.pyobject):
            raise state.context.unsupported(
                "Indirect write index references an unknown or interpreter-only container", target, "indirect-memlet"
            )
        connector = f"__ind{len(index_names)}"
        in_memlets[connector] = Memlet(data=access.container, subset=access.subset)
        index_names[astutils.unparse(read)] = connector

    write_subset = _indirect_write_subset(target, reads, base_access, state)
    substituted_index = substitute_index_reads(target.slice, index_names)
    substituted_index = _squeeze_index_to_memlet(substituted_index, write_subset)
    index_code = astutils.unparse(
        ast.Subscript(value=ast.Name(id="__arr", ctx=ast.Load()), slice=substituted_index, ctx=ast.Load())
    )

    code, operands = substitute_data_operands(value, state, connector_prefix="__val")
    for connector, operand in operands:
        in_memlets[connector] = Memlet(data=operand.container, subset=operand.subset)

    # One element is written, however wide the subset has to be: a
    # data-dependent index is only known to land SOMEWHERE in its dimension, so
    # the subset covers the whole extent while the volume stays 1. Leaving the
    # volume to follow the subset counted a full row per iteration, which
    # propagated outward as M*N**2 accesses to an M-by-N array.
    out_memlet = Memlet(data=base_access.container, subset=write_subset, wcr=wcr)
    out_memlet.volume = 1
    out_memlet.dynamic = True
    out_memlets = {"__arr": out_memlet}
    line = getattr(statement, "lineno", 0)
    tasklet = nodes.Tasklet(f"indirect_write_{line}", set(in_memlets), {"__arr"}, f"{index_code} = {code}")
    state.emitter.emit(tn.TaskletNode(node=tasklet, in_memlets=in_memlets, out_memlets=out_memlets))
    return True


def _indirect_write_subset(
    target: ast.Subscript, reads: list[ast.expr], base_access: DataAccess, state: LoweringState
) -> subsets.Range:
    """
    The subset an indirect write actually touches.

    Indirection only lowers whole-ELEMENT accesses -- a subscript that keeps a
    range has no indirect reads at all (see :func:`indirect_index_reads`) -- so
    every dimension here carries a scalar index, and each one is either
    data-dependent or known at compile time:

    * data-dependent (``ind``): the write may land anywhere along that
      dimension, so it takes the dimension's full extent;
    * otherwise (``0``, ``i + 1``): exactly that element.

    Taking the whole container instead, as this used to, over-approximates the
    WRITE set: ``a[0, ind, 0] = 1`` on ``a: float64[1, 2, 3]`` claimed to write
    all of ``a[0, 0:2, 0:3]`` when it only ever touches ``a[0, 0:2, 0]``. An
    over-broad write memlet is not merely imprecise -- it tells later passes
    that elements are defined which the tasklet never assigns.

    It also makes the connector's shape fall out correctly on its own:
    :meth:`~dace.subsets.Range.data_dims` then drops exactly the constant-index
    dimensions, which is NumPy's own rule that an integer index removes a
    dimension while a slice keeps it.

    :return: The precise write subset, or the base access's own subset when the
             index cannot be read dimension-by-dimension.
    """
    shape = list(base_access.descriptor.shape)
    elements = list(target.slice.elts) if isinstance(target.slice, ast.Tuple) else [target.slice]
    if len(elements) != len(shape):
        return base_access.subset  # Not one index per dimension: leave it whole

    ranges = []
    for element, extent in zip(elements, shape):
        identifiers = {id(node) for node in ast.walk(element)}
        if any(id(read) in identifiers for read in reads):
            ranges.append((0, extent - 1, 1))
            continue
        try:
            index = symbolic_expression(resolve_symbol_names(element, state))
        except Exception:
            return base_access.subset  # Not symbolizable: keep the safe over-approximation
        ranges.append((index, index, 1))
    return subsets.Range(ranges)


def _squeeze_index_to_memlet(index: ast.expr, subset: subsets.Range) -> ast.expr:
    """
    Drop index expressions for the dimensions a tasklet's memlet squeezes away.

    Inside a tasklet a connector presents only its memlet's NON-degenerate
    dimensions -- the count :meth:`~dace.subsets.Range.data_dims` reports, and
    the count ``dace.sdfg.tasklet_validation`` checks the subscript against.
    With the precise write subset from :func:`_indirect_write_subset` those are
    exactly the data-dependent dimensions, so a write to ``a[0, ind, 0]``
    indexes its connector as ``__arr[__ind0]``.

    The degeneracy test is written exactly as ``data_dims`` writes it, so the
    two cannot drift apart.
    """
    elements = list(index.elts) if isinstance(index, ast.Tuple) else [index]
    ranges = subset.ranges
    if len(elements) != len(ranges):
        return index  # Not a full per-dimension index: leave it alone
    kept = [element for element, (begin, end, _) in zip(elements, ranges) if (end - begin + 1) != 1]
    if len(kept) == len(elements) or not kept:
        return index
    return kept[0] if len(kept) == 1 else ast.Tuple(elts=kept, ctx=ast.Load())


def indexed_subset(access: DataAccess, params: list[str], result_shape: list) -> subsets.Range:
    """
    Compute the per-element subset of an access inside a map over the broadcast
    result, applying NumPy broadcasting: the access's NumPy shape is
    right-aligned against the result, a size-1 dimension is pinned (the same
    element is read across the broadcast extent), and a dimension the subscript
    dropped is pinned at its own start.

    Alignment goes through the access's :class:`~...semantics.indexing.IndexPlan`
    rather than through its subset, because the subset cannot express a
    ``newaxis``: ``A[:, None]`` and ``A[None, :]`` have the *same* rank-1
    subset over ``A`` and differ only in where their axes land in the result.
    Aligning by subset shape made both read ``A[__i1]``, which produced the
    wrong values for every outer-product-shaped expression.

    :param access: The access (its subset defines extents and offsets).
    :param params: Map parameter names, one per result dimension.
    :param result_shape: The broadcast result shape.
    """
    shape = access.numpy_shape
    excess = len(shape) - len(params)
    if excess > 0 and any(size != 1 for size in shape[:excess]):
        raise UnsupportedFeatureError(
            f"Operand shape {tuple(shape)} has higher rank than the broadcast result ({len(shape)} > {len(params)})",
            category="broadcast",
        )

    ranges: list[tuple | None] = [None] * len(access.subset.ranges)
    offset = len(params) - len(shape)  # Right-alignment against the result
    if access.plan is None:
        # Unmodeled index form: fall back to aligning nondegenerate dimensions,
        # which is what the squeezed shape supports.
        nondegenerate = [dim for dim, size in enumerate(access.subset.size()) if size != 1]
        placement = {dim: offset + position for position, dim in enumerate(nondegenerate)}
    else:
        placement = {
            entry.axis: offset + position
            for position, entry in enumerate(access.plan.result_layout())
            if entry.kind == SOURCE
        }

    sizes = access.subset.size()
    for axis, (start, end, step) in enumerate(access.subset.ranges):
        slot = placement.get(axis)
        if slot is None or slot < 0 or sizes[axis] == 1 or params[slot] is None:
            # Dropped by the subscript, a leading singleton beyond the result
            # rank, a broadcast singleton, or a result dimension that does not
            # iterate (``params`` entry is None): pinned.
            index = start
        elif axis in access.reversed_axes:
            # ``A[::-1]``: the subset is the forward range, walked from the top.
            param = symbolic.pystr_to_symbolic(params[slot])
            index = end - param * step
        else:
            param = symbolic.pystr_to_symbolic(params[slot])
            index = start + param * step
        ranges[axis] = (index, index, 1)
    return subsets.Range(ranges)
