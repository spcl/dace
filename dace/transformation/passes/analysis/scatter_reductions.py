# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The scatter reductions of a map, analyzed once for every device.

A map folding into an array with a WCR (``A[f(i, B)] (op)= v``) can give each thread, or each thread block, a private
copy of ``A`` when the fold is one built-in associative operator with an identity, applied the same way by every write,
and the map does not read ``A``. :func:`scatter_reductions` answers this for one map; each device specialization calls
it and adds its own conditions:

* :mod:`~dace.transformation.passes.cpu_specialization.range_private_scatter` renders the CPU ``range_private``
  :class:`~dace.libraries.standard.nodes.scatter_reduce.ScatterReduce` implementation,
* :class:`~dace.transformation.passes.gpu_specialization.scatter_reduce_passes.LiftScatterToScatterReduce` and
  :class:`~dace.transformation.passes.gpu_specialization.scatter_reduce_passes.LiftCPUScatterToScatterReduce` lift the
  map to a :class:`~dace.libraries.standard.nodes.scatter_reduce.ScatterReduce`.
"""

from dace import SDFG, data, dtypes
from dace.frontend import operations
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState
from dace.symbolic import as_expr
from dace.transformation.passes.analysis.scatter_privatization import map_reads_accumulator, resolve_root_data


def scatter_reductions(state: SDFGState, entry: nodes.MapEntry) -> dict[str, dtypes.ReductionType]:
    """The arrays ``entry`` folds into, each with its operator: through a WCR at the map exit, or through the
    data-dependent WCR of a nested SDFG in the map body whose outer edges are plain (the scatter of a histogram). An
    array the map also stores plain values into is none of them: a private copy that starts at the identity cannot tell
    a stored value from a folded one."""
    sdfg = state.sdfg
    exit_node = state.exit_node(entry)
    folds: dict[str, list[dtypes.ReductionType | None]] = {}
    for edge in state.out_edges(exit_node):
        name = edge.data.data
        if name is None or edge.data.wcr is None:
            continue
        # A non-atomic fold is the author's promise that no two iterations collide: nothing to privatize
        redtype = None if edge.data.wcr_nonatomic else operations.detect_reduction_type(edge.data.wcr)
        folds.setdefault(name, []).append(redtype)
    scattered: set[int] = set()
    for node in state.scope_children()[entry]:
        if not isinstance(node, nodes.NestedSDFG):
            continue
        for edge in state.out_edges(node):
            sink = data_dependent_scatter_wcr_edge(node, edge.src_conn)
            if sink is None or edge.data.wcr is not None:
                continue
            scattered.add(id(edge))
            accumulator = state.memlet_path(edge)[-1].dst
            if isinstance(accumulator, nodes.AccessNode):
                folds.setdefault(resolve_root_data(state, accumulator), []).append(
                    operations.detect_reduction_type(sink.data.wcr)
                )
    for edge in state.in_edges(exit_node):
        if edge.data.data is not None and edge.data.wcr is None and id(edge) not in scattered:
            target = state.memlet_path(edge)[-1].dst
            if isinstance(target, nodes.AccessNode):
                folds.setdefault(resolve_root_data(state, target), []).append(None)
    result: dict[str, dtypes.ReductionType] = {}
    for name, redtypes in folds.items():
        redtype = redtypes[0]
        if (
            redtype is None
            or any(other != redtype for other in redtypes)
            or redtype == dtypes.ReductionType.Custom
            or dtypes.reduction_identity(sdfg.arrays[name].dtype, redtype) is None
            or map_reads_accumulator(state, entry, name)
        ):
            continue
        result[name] = redtype
    return result


def one_element(state: SDFGState, entry: nodes.MapEntry, name: str) -> bool:
    """Whether the map ``entry`` folds into one element of ``name``, the same in every iteration: such a fold takes an
    OpenMP reduction clause on that element, as a scalar does, and no copy per thread."""
    folds = [
        edge.data.subset
        for edge in state.in_edges(state.exit_node(entry))
        if edge.data.data == name and not edge.data.is_empty()
    ]
    return len({str(subset) for subset in folds}) == 1 and folds[0].num_elements() == 1


def is_single_element(desc: data.Data) -> bool:
    """True if ``desc`` holds at most one element (a scalar accumulator -- that is
    :class:`~dace.transformation.passes.canonicalize.normalization.normalize_wcr.NormalizeWCR`'s job, not a
    scatter into a bounded buffer)."""
    if isinstance(desc, data.Scalar):
        return True
    try:
        return int(as_expr(desc.total_size)) <= 1
    except (TypeError, ValueError):
        return False  # symbolic size -> a genuine bounded array (e.g. ``bins``)


def data_dependent_scatter_wcr_edge(nsdfg: nodes.NestedSDFG, oc: str):
    """Return the inner single-element data-dependent WCR edge accumulating into a
    write-only bounded output ``oc`` of ``nsdfg`` -- the scatter-reduction signature --
    REGARDLESS of the reduction operator, or ``None``.

    This is the operator-agnostic core of the scatter detection. A match requires: ``oc``
    is a write-only output (not also an input -- an aliased live value) holding more than
    one element; and its body contains exactly one WCR edge into a pure-sink
    ``AccessNode`` named ``oc`` whose write subset is a single, *data-dependent* element
    (a runtime index read from data, not a constant slot or a map-parameter affine
    offset). The reducer is *not* consulted -- ``+`` / ``-`` / ``*`` / ``/`` / ``min`` /
    ``max`` / a custom lambda all match.

    It is the fail-safe predicate the WCR normalization
    (:class:`~dace.transformation.passes.canonicalize.normalization.normalize_wcr.NormalizeWCR`) keys its
    refusal on: the drop-WCR / whole-buffer ``_nnr_out`` / ``_wcr_priv`` rewrites are
    UNSOUND for such a sink -- only one element of a per-iteration whole-array buffer is
    written, the rest read back uninitialised -- so both refuse it (any op, any device)
    and it falls back to the correct per-element atomic.
    """
    if oc in nsdfg.in_connectors or oc not in nsdfg.out_connectors:
        return None  # in/out (aliased live value) or not an output -> not a fresh scatter accumulator
    inner = nsdfg.sdfg
    oc_desc = inner.arrays.get(oc)
    if oc_desc is None or is_single_element(oc_desc):
        return None
    in_conns = set(nsdfg.in_connectors.keys())
    found = None
    for ist in inner.states():
        for e in ist.edges():
            if (
                e.data is not None
                and e.data.wcr is not None
                and e.data.data == oc
                and e.data.subset is not None
                and e.data.subset.num_elements() == 1
                and isinstance(e.dst, nodes.AccessNode)
                and e.dst.data == oc
                and ist.out_degree(e.dst) == 0
            ):
                if not data_dependent_index(inner, e.data.subset, in_conns):
                    return None  # constant slot / affine per-element -> not a scatter reduction
                if found is not None:
                    return None  # more than one write-only reduction sink -> not this shape
                found = e
    return found


def data_dependent_index(inner: SDFG, subset, in_connectors: set[str]) -> bool:
    """True if ``subset``'s index is a runtime value derived from data -- a
    data-dependent scatter index -- rather than a constant slot or a map-parameter
    affine offset.

    The scatter index is a symbol that is computed INSIDE the map body: either a
    nested INPUT connector used directly (``oc[__idx_r]``, ``bin`` read straight from
    an array) or a symbol bound within the body from such a read (``bin :=
    min(compute_bin_ret[0], bins - 1)`` -- azimint's index). Both are distinguished
    from the two non-scatter cases by NOT being passed in from outside the body:

    * A constant slot ``oc[0]`` has no free symbol at all.
    * A loop-invariant program parameter (``bins``, ``N``) and the enclosing map
      iterator (threaded in through ``symbol_mapping``) are both *free symbols* of the
      nested SDFG -- bound by the caller, not the body. A data-derived index symbol is
      bound by the body's own dataflow / interstate edges, so it is NOT free.

    Hence the index is data-dependent iff the subset references an input connector, or
    a symbol that the nested SDFG does not receive from its caller.
    """
    subsyms = {str(s) for s in subset.free_symbols}
    if not subsyms:
        return False  # constant slot -> a same-slot fold, not a scatter
    # An input connector used directly as the scatter-index symbol.
    if subsyms & in_connectors:
        return True
    # A symbol bound INSIDE the body (not received from the caller) -> data-derived.
    inner_free = {str(s) for s in inner.free_symbols}
    return bool(subsyms - inner_free - in_connectors)


#: Operators a private copy can fold with: each has an identity and is associative and commutative.
PRIVATIZABLE_OPS = frozenset(
    {
        dtypes.ReductionType.Sum,
        dtypes.ReductionType.Product,
        dtypes.ReductionType.Min,
        dtypes.ReductionType.Max,
        dtypes.ReductionType.Min_Or_NaN,
        dtypes.ReductionType.Max_Or_NaN,
        dtypes.ReductionType.Logical_And,
        dtypes.ReductionType.Logical_Or,
        dtypes.ReductionType.Bitwise_And,
        dtypes.ReductionType.Bitwise_Or,
        dtypes.ReductionType.Bitwise_Xor,
    }
)


def is_data_dependent_scatter_sink(nsdfg: nodes.NestedSDFG, oc: str) -> bool:
    """Whether ``oc`` is a data-dependent multi-element scatter WCR sink of ``nsdfg``, for any operator: the refuse
    predicate of the WCR normalizations (:func:`data_dependent_scatter_wcr_edge`)."""
    return data_dependent_scatter_wcr_edge(nsdfg, oc) is not None
