# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Contains classes that implement a redundant array removal transformation."""

import copy
import warnings
from collections.abc import Sequence
from typing import Any

from dace import data, dtypes, subsets, symbolic
from dace import graphlib as nx
from dace import memlet as mm
from dace.graphlib import NetworkXError, NodeNotFound
from dace.sdfg import SDFG, SDFGState, dealias, graph, nodes, type_inference
from dace.sdfg import utils as sdutil
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, SymbolResolver, is_written
from dace.sdfg.utils import data_out_edges
from dace.transformation import helpers
from dace.transformation import transformation as pm

# Helper methods #############################################################


def same_extent(a: Any, b: Any) -> bool:
    """Whether two extents, bounds, shapes or ranges are one value: structurally first, then by value, so an extent
    spelled ``int_floor`` in a memlet and ``floor`` in a shape annotation (``int_ceil`` and ``ceiling``, ``ipow`` and
    ``**``, one name under two assumption sets) compares equal."""
    if isinstance(a, subsets.Range) and isinstance(b, subsets.Range):
        return a.dims() == b.dims() and all(
            same_extent(x, y) for mine, theirs in zip(a.ranges, b.ranges) for x, y in zip(mine, theirs)
        )
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same_extent(x, y) for x, y in zip(a, b))
    if isinstance(a, subsets.Subset) or isinstance(b, subsets.Subset):
        return bool(a == b)
    return bool(a == b) or symbolic.equal(a, b, is_length=False) is True


def _subset_has_shape(subset: subsets.Range, shape: Sequence[symbolic.SymbolicType]) -> bool:
    """Check if `subset` has the size given in `shape`, by value (:func:`same_extent`)."""
    return subset.dims() == len(shape) and same_extent(list(subset.size()), list(shape))


def squeezed_shape(shape: Sequence[symbolic.SymbolicType]) -> list[symbolic.SymbolicType]:
    """`shape` without its size-1 dimensions, to compare against a squeezed subset.

    `Range.squeeze` keeps one dimension rather than producing a zero-dimensional subset, so an
    all-size-1 shape (a Scalar, or an array of shape `(1, 1)`) must keep one too.
    """
    squeezed = [size for size in shape if size != 1]
    return squeezed or [1]


def aligned_dims(a_sizes: Sequence, b_sizes: Sequence) -> list[tuple[int, int]] | None:
    """The dimensions of the two sizes that a copy pairs index by index, size-1 ones left out, or ``None`` when the
    copy reshapes."""
    a_dims = [i for i, size in enumerate(a_sizes) if size != 1]
    b_dims = [i for i, size in enumerate(b_sizes) if size != 1]
    if len(a_dims) != len(b_dims):
        return None
    pairs = list(zip(a_dims, b_dims))
    if any(symbolic.equal(a_sizes[i], b_sizes[j]) is False for i, j in pairs):
        return None
    return pairs


def reshape_keeps_memory_order(packed: data.Data, desc: data.Data, subset: subsets.Range) -> bool:
    """Whether a reshaping copy of all of ``packed`` into ``subset`` of ``desc`` keeps every element's place in memory.

    Code generation moves the elements of a Fortran array in Fortran order and all others, one-dimensional arrays
    included, in the C order of the target."""
    fortran = packed.is_packed_fortran_strides() and not packed.is_packed_c_strides()
    if not fortran and not packed.is_packed_c_strides():
        return False
    sizes = subset.size_exact()
    run = 1
    for dim in range(len(sizes)) if fortran else reversed(range(len(sizes))):
        if sizes[dim] == 1:
            continue
        if symbolic.equal(desc.strides[dim] * subset.ranges[dim][2], run, is_length=False) is not True:
            return False
        run *= sizes[dim]
    return True


def view_strides_into(
    in_desc: data.Data, copied: subsets.Range, out_desc: data.Data, subset: subsets.Range
) -> list | None:
    """The strides of a view with the shape of ``in_desc`` onto the elements a copy of its ``copied`` part writes to
    ``subset`` of ``out_desc``, or ``None`` when no strides express them."""
    a_sizes, b_sizes = copied.size_exact(), subset.size_exact()
    pairs = aligned_dims(a_sizes, b_sizes)
    if pairs is None or not all(same_extent(a_sizes[i], b_sizes[j]) for i, j in pairs):
        if reshape_keeps_memory_order(in_desc, out_desc, subset):
            return list(in_desc.strides)
    if pairs is None:
        return None
    strides = list(in_desc.strides)
    for i, j in pairs:
        strides[i] = out_desc.strides[j] * subset.ranges[j][2]
    return strides


def _validate_subsets(
    edge: graph.MultiConnectorEdge, arrays: dict[str, data.Data], src_name: str = None, dst_name: str = None
) -> tuple[subsets.Subset, ...]:
    """Extracts and validates src and dst subsets from the edge."""

    # Find src and dst names
    if not src_name and isinstance(edge.src, nodes.AccessNode):
        src_name = edge.src.data
    if not dst_name and isinstance(edge.dst, nodes.AccessNode):
        dst_name = edge.dst.data
    if not src_name and not dst_name:
        raise NotImplementedError("No source or destination name given")

    # Find the src and dst subsets (deep-copy to allow manipulation)
    src_subset = copy.deepcopy(edge.data.src_subset)
    dst_subset = copy.deepcopy(edge.data.dst_subset)

    if not src_subset and not dst_subset:
        # Reached only for an empty (happens-before ordering) memlet, which carries no data and is not a
        # copy candidate -- callers must filter those out before asking for its subsets.
        raise NotImplementedError("Neither source nor destination subsets are defined")
    # NOTE: If any of the subsets is None, it means that we proceed in
    # experimental mode. The base case here is that we just copy the other
    # subset. However, if we can locate the other array, we check the
    # dimensionality of the subset and we pop or pad indices/ranges accordingly.
    # In that case, we also set the subset to start from 0 in each dimension.
    if not src_subset:
        if src_name:
            desc = arrays[src_name]
            if isinstance(desc, data.View) or edge.data.data == dst_name:
                src_subset = subsets.Range.from_array(desc)
                src_expr = src_subset.num_elements()
                src_expr_exact = src_subset.num_elements_exact()
                dst_expr = dst_subset.num_elements()
                dst_expr_exact = dst_subset.num_elements_exact()
                if src_expr != dst_expr and symbolic.inequal_symbols(src_expr_exact, dst_expr_exact):
                    raise ValueError(f"Source subset is missing (dst_subset: {dst_subset}, src_shape: {desc.shape}")
            else:
                src_subset = copy.deepcopy(dst_subset)
                padding = len(desc.shape) - len(src_subset)
                if padding != 0:
                    if padding > 0:
                        if isinstance(src_subset, subsets.Range):
                            ranges = [(0, 0, 1)] * padding + src_subset.ranges
                            src_subset = subsets.Range(ranges)
                    elif padding < 0:
                        if isinstance(src_subset, subsets.Range):
                            ranges = src_subset.ranges[-padding:]
                            src_subset = subsets.Range(ranges)
                    src_subset.offset(src_subset, True)
    elif not dst_subset:
        if dst_name:
            desc = arrays[dst_name]
            if isinstance(desc, data.View) or edge.data.data == src_name:
                dst_subset = subsets.Range.from_array(desc)
                src_expr = src_subset.num_elements()
                src_expr_exact = src_subset.num_elements_exact()
                dst_expr = dst_subset.num_elements()
                dst_expr_exact = dst_subset.num_elements_exact()
                if src_expr != dst_expr and symbolic.inequal_symbols(src_expr_exact, dst_expr_exact):
                    raise ValueError(
                        f"Destination subset is missing (src_subset: {src_subset}, dst_shape: {desc.shape}"
                    )
            else:
                dst_subset = copy.deepcopy(src_subset)
                padding = len(desc.shape) - len(dst_subset)
                if padding != 0:
                    if padding > 0:
                        if isinstance(dst_subset, subsets.Range):
                            ranges = [(0, 0, 1)] * padding + dst_subset.ranges
                            dst_subset = subsets.Range(ranges)
                    elif padding < 0:
                        if isinstance(dst_subset, subsets.Range):
                            ranges = dst_subset.ranges[-padding:]
                            dst_subset = subsets.Range(ranges)
                    dst_subset.offset(dst_subset, True)

    return src_subset, dst_subset


def find_dims_to_pop(
    a_size: Sequence[symbolic.SymbolicType],
    b_size: Sequence[symbolic.SymbolicType],
) -> list[int]:
    """Legacy dimension matching by size; prefer :func:`find_dims_to_pop2`, which rejects ambiguous matches."""
    dims_to_pop = []
    for i, sz in enumerate(reversed(a_size)):
        if sz not in b_size:
            dims_to_pop.append(len(a_size) - 1 - i)
    return dims_to_pop


def find_dims_to_pop2(
    a_size: Sequence[symbolic.SymbolicType],
    b_size: Sequence[symbolic.SymbolicType],
) -> list[int] | None:
    """Pop unit-sized dimensions from ``a_size`` to match ``b_size`` in order.

    Returns the popped dimension indices, or ``None`` when no ordered match exists.
    """
    if len(a_size) < len(b_size):
        raise ValueError(
            f"Expected that subset `A` has a larger rank ({len(a_size)} | {a_size}) than subset `B` ({len(b_size)} | {b_size})"
        )
    if len(a_size) == len(b_size):
        # NOTE: We now check if there two subsets have the same size. The original version
        #   "kind of" did that. For `a_size := [3, 4], b_size := [4, 3]` it would have returned
        #   `[]` but for `a_size := [1, 4], b_size := [2, 4]` it would have returned `[]`, which
        #   is a very questionable behaviour.
        if all((a_sz == b_sz) == True for a_sz, b_sz in zip(a_size, b_size)):  # SymPy comparison
            return []
        return None

    dims_to_pop = []
    b_dim_to_check = 0
    for dim_to_pop, a_sz in enumerate(a_size):
        if b_dim_to_check == len(b_size):
            # We have associated all dimensions of `b` thus we have to pop this dimension.
            if (a_sz == 1) == False:  # SymPy comparison.
                return None
            dims_to_pop.append(dim_to_pop)
            continue

        b_sz = b_size[b_dim_to_check]
        if (a_sz == b_sz) == True:  # SymPy comparison.
            # They are the same, thus we do not have to pop the dimension, but we have
            #  to advance the `B` pointer.
            b_dim_to_check += 1
        else:
            # They are different thus we have to pop the dimension, but we do _not_
            #  have to advance the `B` pointer, as we have to reuse it in the next
            #  iteration again.
            if (a_sz == 1) == False:  # SymPy comparison.
                return None
            dims_to_pop.append(dim_to_pop)

    if b_dim_to_check != len(b_size):
        # NOTE: It would be probably the best to generate an error here. The previous implementation
        #   returned `dims_to_pop` which does not make sense, as it is incomplete. After some inspection
        #   the best value in this case should be `None`.
        return None
    if len(a_size) - len(b_size) != len(dims_to_pop):
        raise ValueError(f"Expected to pop {len(a_size) - len(b_size)} but only popped {len(dims_to_pop)}")

    return dims_to_pop


#: A dimension removed by ``pop_dims()``: its ``(start, end, step)`` range and its tile size.
PoppedDim = tuple[tuple[symbolic.SymbolicType, symbolic.SymbolicType, symbolic.SymbolicType], symbolic.SymbolicType]


def pop_dims(subset: subsets.Range, dims: Sequence[int]) -> tuple[subsets.Range, list[PoppedDim]]:
    """
    Remove the dimensions listed in ``dims`` from ``subset``.

    Returns:
        The reduced subset and the removed ``(range, tile_size)`` pairs, in removal order. Feed both,
        together with the very same ``dims``, into ``compose_and_push_back()`` to restore them.

    :param subset: The subset to remove dimensions from.
    :param dims: Dimensions to remove, indexing ``subset`` as it is passed in.
    """
    ranges = copy.deepcopy(subset.ranges)
    tsizes = copy.deepcopy(subset.tile_sizes)
    # `dims` indexes the original subset, so removing low-to-high would shift every later index.
    popped: list[PoppedDim] = [(ranges.pop(i), tsizes.pop(i)) for i in sorted(dims, reverse=True)]
    new_subset = subsets.Range(ranges)
    new_subset.tile_sizes = tsizes
    return new_subset, popped


def compose_and_push_back(first, second, dims=None, popped=None):
    subset = first.compose(second)
    if dims and popped and len(dims) == len(popped):
        ranges = subset.ranges
        tsizes = subset.tile_sizes
        # Exact inverse of `pop_dims()`: it removed high-to-low, so re-insert low-to-high.
        for d, (r, t) in zip(sorted(dims), reversed(popped)):
            ranges.insert(d, r)
            tsizes.insert(d, t)
        subset = subsets.Range(ranges)
        subset.tile_sizes = tsizes
    return subset


##############################################################################


def nested_connectors_may_alias(sdfg: SDFG, first: str, second: str) -> bool:
    """Whether two names of a NESTED SDFG can be two pointers into one outer array.

    Distinct non-transient descriptors are distinct storages at the top level, but inside a nested
    SDFG they are connectors, and two connectors may address overlapping parts of one container.

    :param sdfg: The SDFG holding both names.
    :param first: First container name.
    :param second: Second container name.
    :returns: ``True`` when the two may alias.
    """
    nsdfg_node = sdfg.parent_nsdfg_node
    if nsdfg_node is None or first == second:
        return False
    if sdfg.arrays[first].transient or sdfg.arrays[second].transient:
        return False
    outer = sdfg.parent
    if outer is None:
        return True  # cannot inspect the call site: assume the worst

    outer_memlets: dict[str, list[mm.Memlet]] = {}
    for edge in outer.in_edges(nsdfg_node):
        if edge.dst_conn in (first, second) and edge.data.data is not None:
            outer_memlets.setdefault(edge.dst_conn, []).append(edge.data)
    for edge in outer.out_edges(nsdfg_node):
        if edge.src_conn in (first, second) and edge.data.data is not None:
            outer_memlets.setdefault(edge.src_conn, []).append(edge.data)
    if first not in outer_memlets or second not in outer_memlets:
        return True

    for one in outer_memlets[first]:
        for other in outer_memlets[second]:
            if (
                one.data == other.data
                and subsets.intersects(one.subset, other.subset, sdfg.facts()) is not symbolic.Truth.FALSE
            ):
                return True
    return False


def regions_testing(sdfg: SDFG, name: str) -> list[ControlFlowRegion | ConditionalBlock]:
    """The loops and conditionals of ``sdfg`` whose header or branch conditions read ``name``."""
    return [
        region
        for region in sdfg.all_control_flow_regions()
        if any(name in code.get_free_symbols() for code in region.get_meta_codeblocks())
    ]


def updates_in_place(
    state: SDFGState, read: nodes.AccessNode, temp: nodes.AccessNode, temp_subset: subsets.Range, target_subset
) -> bool:
    """Whether ``temp``'s only producer is a map whose tasklets read ``read`` exactly at the element they write into
    ``temp``, once ``temp_subset`` is shifted onto ``target_subset`` (``Q[k:M] = Q[k:M] - X``). Writing such a map
    straight into the container it reads keeps every iteration on its own element, so it cannot race."""
    # A copy between boxes of different rank (a reshaped view of the container) is no shift
    if temp_subset.dims() != target_subset.dims():
        return False
    # A shift only lines two subsets up when neither strides
    if any(step != 1 for subset in (temp_subset, target_subset) for _, _, step in subset):
        return False
    writes = state.in_edges(temp)
    # An empty memlet out of the map (ls3df_scf's ordering edge) carries no element the map writes
    if len(writes) != 1 or not isinstance(writes[0].src, nodes.MapExit) or writes[0].src_conn is None:
        return False
    exit_node = writes[0].src
    entry = state.entry_node(exit_node)
    inner_writes = [e for e in state.in_edges(exit_node) if e.dst_conn == writes[0].src_conn.replace("OUT_", "IN_", 1)]
    if len(inner_writes) != 1 or not isinstance(inner_writes[0].src, nodes.Tasklet):
        return False
    written = copy.deepcopy(inner_writes[0].data.subset)
    written.offset(temp_subset, True)
    written.offset(target_subset, False)
    for edge in state.out_edges(read):
        if edge.dst is not entry:
            continue
        if edge.dst_conn is None:
            return False
        for inner in state.out_edges_by_connector(entry, "OUT_" + edge.dst_conn[3:]):
            if not isinstance(inner.dst, nodes.Tasklet) or inner.data.subset != written:
                return False
    return True


def converts_element_type(first: data.Data, second: data.Data) -> bool:
    """Whether a copy between ``first`` and ``second`` converts element types. A view reinterprets on purpose and is
    not a conversion."""
    if isinstance(first, data.View) or isinstance(second, data.View):
        return False
    return first.dtype != second.dtype


def declared_type(dtype: dtypes.typeclass | None) -> dtypes.typeclass | None:
    """A connector's declared type, ``None`` for an undeclared (``void``) one."""
    return None if dtype is None or dtype.type is None else dtype


def tasklet_value_type(state: SDFGState, tasklet: nodes.Tasklet, connector: str) -> dtypes.typeclass | None:
    """The type of the value ``tasklet`` assigns to its output ``connector``: the declared type, else the type its
    Python code computes from its inputs' types. ``None`` when neither is known."""
    declared = declared_type(tasklet.out_connectors.get(connector))
    if declared is not None:
        return declared
    if tasklet.code.language != dtypes.Language.Python:
        return None

    inputs = {}
    for edge in state.in_edges(tasklet):
        dtype = declared_type(tasklet.in_connectors.get(edge.dst_conn))
        if dtype is None and edge.data.data is not None:
            dtype = state.sdfg.arrays[edge.data.data].dtype
        if edge.dst_conn is not None and dtype is not None:
            inputs[edge.dst_conn] = dtype
    try:
        return type_inference.infer_types(tasklet.code.code, inputs).get(connector)
    except Exception:  # noqa: BLE001 -- uninferable code reads as unknown, which refuses the fold
        return None


def conversion_survives_fold(state: SDFGState, node: nodes.AccessNode, dtype: dtypes.typeclass, writers: bool) -> bool:
    """Whether folding a converting copy away from ``node``, a container of ``dtype``, computes the same values.

    Writers (``writers``): every one is, through any maps, a tasklet whose value already has type ``dtype``, so
    storing it into ``node`` was exact and the fold only moves the copy's conversion into the tasklet's own store
    (``out[:] = tmp + bias``: a ``double`` sum into an ``int64`` array). A value narrowed by that store --
    mixed_precision_ir's ``rhs32 = r``, a ``float32`` rounding of ``float64`` data -- would lose its rounding.

    Readers: every one is a tasklet whose input connector is declared ``dtype``, so it converts on load as the copy
    did. A reader typed from the memlet would instead compute in the surviving container's type, and a nested SDFG
    or library node would be handed its bytes.
    """
    edges = state.in_edges(node) if writers else state.out_edges(node)
    for edge in edges:
        for leaf in state.memlet_tree(edge).leaves():
            if writers:
                value = (
                    tasklet_value_type(state, leaf.src, leaf.src_conn) if isinstance(leaf.src, nodes.Tasklet) else None
                )
            else:
                value = (
                    declared_type(leaf.dst.in_connectors.get(leaf.dst_conn))
                    if isinstance(leaf.dst, nodes.Tasklet)
                    else None
                )
            # ``is None`` first: a typeclass compares equal to ``None`` (as ``void``).
            if value is None or value != dtype:
                return False
    return True


def read_ends(graph: SDFGState, copied: nodes.AccessNode, copies: bool) -> list[nodes.Node]:
    """The nodes at which the reads of ``copied`` are done, also those through views.

    :param copies: Whether a read that is a copy itself counts. It is made when its source is visited.
    """
    pending, ends = [copied], []
    while pending:
        for edge in data_out_edges(graph, pending.pop()):
            if not isinstance(edge.dst, nodes.AccessNode):
                ends.append(graph.exit_node(edge.dst) if isinstance(edge.dst, nodes.EntryNode) else edge.dst)
            elif isinstance(edge.dst.desc(graph.sdfg), data.View):
                pending.append(edge.dst)
            elif copies:
                ends.append(edge.dst)
    return list(dict.fromkeys(ends))


def write_starts(graph: SDFGState, written: nodes.AccessNode) -> list[nodes.Node]:
    """The nodes at which the writes of ``written`` start, also those through views."""
    pending, starts = [written], []
    while pending:
        for edge in graph.in_edges(pending.pop()):
            if edge.data.is_empty():
                continue
            if isinstance(edge.src, nodes.AccessNode) and isinstance(edge.src.desc(graph.sdfg), data.View):
                pending.append(edge.src)
            else:
                starts.append(graph.entry_node(edge.src) if isinstance(edge.src, nodes.ExitNode) else edge.src)
    return list(dict.fromkeys(starts))


def order_write_guards(graph: SDFGState, in_array: nodes.AccessNode) -> None:
    """Move every ordering (empty) in-edge of ``in_array`` onto the scopes producing it.

    The edge guards the WRITE of ``in_array``, and removing ``in_array`` (or turning it into a view) makes its own
    producers write the container behind it. Left on the access node it would order that node alone and leave the
    producing scope free to run first -- a silent write-after-write inversion. The producers are what it has to order.
    """
    write_guards = []
    for e in graph.in_edges(in_array):
        if e.data.is_empty():
            continue
        guard = graph.entry_node(e.src) or e.src
        if guard not in write_guards:
            write_guards.append(guard)
    for e in graph.in_edges(in_array):
        if not e.data.is_empty():
            continue
        guards = [g for g in write_guards if g is not e.src and not nx.has_path(graph.nx, g, e.src)]
        if guards:
            graph.remove_edge(e)
            for guard in guards:
                graph.add_order(e.src, guard)


def order_read_guards(graph: SDFGState, view: nodes.AccessNode) -> None:
    """Move every ordering (empty) out-edge of the read view ``view`` onto the scopes reading through it.

    The edge holds a later access back until the view is read. Removing the view makes its readers read the viewed
    container directly, so the edge must follow those readers: left on the viewed node it would order the read of
    that node alone, and a writer it held back could overtake the readers -- a silent write-after-read inversion.
    """
    read_guards = []
    for e in graph.out_edges(view):
        if e.data.is_empty():
            continue
        guard = graph.exit_node(e.dst) if isinstance(e.dst, nodes.EntryNode) else e.dst
        if guard not in read_guards:
            read_guards.append(guard)
    for e in graph.out_edges(view):
        if not e.data.is_empty():
            continue
        guards = [g for g in read_guards if g is not e.dst and not nx.has_path(graph.nx, e.dst, g)]
        if guards:
            graph.remove_edge(e)
            for guard in guards:
                graph.add_order(guard, e.dst)


class RedundantArray(pm.SingleStateTransformation):
    """Implements the redundant array removal transformation, applied
    when a transient array is copied to and from (to another array),
    but never used anywhere else."""

    in_array = pm.PatternNode(nodes.AccessNode)
    out_array = pm.PatternNode(nodes.AccessNode)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.in_array, cls.out_array)]

    def can_be_applied(self, graph: SDFGState, expr_index, sdfg, permissive=False):
        in_array = self.in_array
        out_array = self.out_array
        # Derives facts lazily
        resolver = SymbolResolver()

        # The facts at ``in_array``, derived on first use: most candidates are refused by the structural checks.
        def facts_here() -> symbolic.Facts:
            if not resolved:
                resolved.append(SymbolResolver().facts_at(graph, in_array))
            return resolved[0]

        resolved: list[symbolic.Facts] = []

        in_desc = in_array.desc(sdfg)
        out_desc = out_array.desc(sdfg)

        # Ensure out degree is one (only one target, which is out_array); ordering edges move to out_array
        copies = data_out_edges(graph, in_array)
        if len(copies) != 1 or copies[0].dst is not out_array:
            return False
        if graph.out_degree(in_array) != 1 and not sdutil.ordering_can_move(graph, in_array, None, out_array):
            return False
        # An ordering in-edge holds in_array's producers back, and they write out_array after the removal: a producer
        # that already runs before the edge's source cannot be put after it, so its write would overtake the edge
        # source's access to out_array's container, also one through a view
        guards = {graph.entry_node(e.src) or e.src for e in graph.in_edges(in_array) if not e.data.is_empty()}
        others = [n for n in graph.data_nodes() if n.data == out_array.data and n is not out_array]
        for order in graph.in_edges(in_array):
            if (
                order.data.is_empty()
                and any(g is not order.src and nx.has_path(graph.nx, g, order.src) for g in guards)
                and any(
                    n is order.src
                    or nx.has_path(graph.nx, n, order.src)
                    or any(
                        isinstance(e.dst, nodes.AccessNode) and sdutil.get_last_view_node(graph, e.dst) is n
                        for e in graph.out_edges(order.src)
                    )
                    for n in others
                )
            ):
                return False

        # Its writers accumulate onto the zero this access gives them, which ``out_array`` does not hold
        if in_array.setzero:
            return False

        if converts_element_type(in_desc, out_desc) and not conversion_survives_fold(
            graph, in_array, in_desc.dtype, writers=True
        ):
            return False

        # Ensure it is not an isolated copy
        if graph.in_degree(in_array) == 0:
            return False

        # Make sure that the candidate is a transient variable
        if not in_desc.transient:
            return False

        # Removing in_array joins its predecessors straight to out_array; two connectors of a
        # nested SDFG may be two pointers into one outer array.
        for pred in graph.in_edges(in_array):
            if isinstance(pred.src, nodes.AccessNode) and nested_connectors_may_alias(
                sdfg, pred.src.data, out_array.data
            ):
                return False

        # Skip structure views
        if isinstance(in_desc, data.StructureView) or isinstance(out_desc, data.StructureView):
            return False

        # 1. Get edge e1 and extract subsets for arrays A and B
        e1 = graph.edges_between(in_array, out_array)[0]
        # An empty memlet is happens-before ordering, not a copy -- there is no redundancy to remove,
        # and it carries no subsets for _validate_subsets to read.
        if e1.data.is_empty():
            return False
        try:
            a1_subset, b_subset = _validate_subsets(e1, sdfg.arrays)
        except (NotImplementedError, ValueError) as ex:
            warnings.warn(f"validate_subsets failed: {ex}")
            return False

        # Find the true in desc (in case in_array is a view).
        true_in_array = in_array
        true_in_desc = in_desc
        if isinstance(in_desc, data.View):
            true_in_array = sdutil.get_last_view_node(graph, in_array)
            if not true_in_array:
                return False
            true_in_desc = sdfg.arrays[true_in_array.data]
        # Find the true out_desc (in case out_array is a view).
        true_out_array = out_array
        true_out_desc = out_desc
        true_out_subsets = [b_subset]
        if isinstance(out_desc, data.View):
            true_out_array = sdutil.get_last_view_node(graph, out_array)
            if not true_out_array:
                return False
            true_out_desc = sdfg.arrays[true_out_array.data]
            true_out_subsets = [e.data.get_dst_subset(e, graph) for e in graph.in_edges(true_out_array)]

        # Fail in the case of A -> V(A) or V(A) -> A
        is_array_to_view = isinstance(in_desc, data.View) ^ isinstance(out_desc, data.View)
        if true_in_array is true_out_array and is_array_to_view:
            return False

        if not permissive:
            # Make sure the memlet covers the removed array
            subset = copy.deepcopy(a1_subset)
            subset.squeeze()
            shape = squeezed_shape(in_desc.shape)
            if not _subset_has_shape(subset, shape):
                return False

            # NOTE: Library node check
            # The transformation must not apply in non-permissive mode if in_array is
            # not a view, is output of a library node, and an access or a view
            # of out_desc is also input to the same library node.
            # The reason is that the application of the transformation will lead
            # to out_desc being both input and output of the library node.
            # We do not know if this is safe.

            if not isinstance(in_desc, data.View):
                edges_to_check = []
                for a in graph.in_edges(in_array):
                    if isinstance(a.src, nodes.LibraryNode):
                        edges_to_check.append(a)
                    elif isinstance(a.src, nodes.AccessNode) and isinstance(sdfg.arrays[a.src.data], data.View):
                        edges_to_check.extend(graph.memlet_path(b)[0] for b in graph.in_edges(a.src))

                for a in edges_to_check:
                    if isinstance(a.src, nodes.LibraryNode):
                        for b in graph.in_edges(a.src):
                            if isinstance(b.src, nodes.AccessNode):
                                desc = sdfg.arrays[b.src.data]
                                if isinstance(desc, data.View):
                                    n = sdutil.get_last_view_node(graph, b.src)
                                    if not n:
                                        return False
                                    desc = sdfg.arrays[n.data]
                                    if desc is true_out_desc:
                                        return False

            # A second write landing on the same region of out_array is sequenced against this one
            # only by the copy: the value reaches out_array after in_array's producer completed,
            # which puts it behind anything that producer's scope already wrote. Folding the copy
            # away turns both into direct writes of out_array out of one scope, and siblings in a
            # scope have no relative order -- codegen may replay the superseded value last. Only
            # provably disjoint regions, and equal WCRs (accumulation commutes), stay safe.
            if out_array is true_out_array:
                for e in graph.in_edges(true_out_array):
                    if e is e1 or e.data.is_empty():
                        continue
                    if e.data.wcr is not None and e.data.wcr == e1.data.wcr:
                        continue
                    other_subset = e.data.get_dst_subset(e, graph)
                    if other_subset is None:
                        return False
                    if any(
                        subsets.intersects(oset, other_subset, sdfg.facts()) is not symbolic.Truth.FALSE
                        for oset in true_out_subsets
                    ):
                        return False

            # In non-permissive mode, check if the state has two or more access nodes
            # for the output array. Definitely one of them (out_array) is a
            # write access. Therefore, there might be a RW, WR, or WW dependency.
            accesses = [
                n
                for n in graph.nodes()
                if isinstance(n, nodes.AccessNode) and n.data == true_out_array.data and n is not true_out_array
            ]
            if len(accesses) > 0:
                # We need to ensure that a data race will not happen if we
                # remove in_array.
                # First, we simplify the graph
                G = helpers.simplify_state(graph, remove_views=True)
                # Loop over the accesses
                for a in accesses:
                    subsets_intersect = False
                    for e in graph.out_edges(a):
                        if e.data.is_empty():  # ordering edge, carries no subset to race with
                            continue
                        try:
                            subset, _ = _validate_subsets(e, sdfg.arrays, src_name=a.data)
                        except (NotImplementedError, ValueError) as ex:
                            warnings.warn(f"validate_subsets failed: {ex}")
                            return False
                        for oset in true_out_subsets:
                            if subsets.intersects(oset, subset, facts_here()) is not symbolic.Truth.FALSE:
                                subsets_intersect = True
                                break
                        if subsets_intersect:
                            break
                    if not subsets_intersect:
                        continue
                    try:
                        has_bward_path = nx.has_path(G, a, true_out_array)
                    except NodeNotFound:
                        has_bward_path = nx.has_path(graph.nx, a, true_out_array)
                    try:
                        has_fward_path = nx.has_path(G, true_out_array, a)
                    except NodeNotFound:
                        has_fward_path = nx.has_path(graph.nx, true_out_array, a)
                    # If there is no path between the access nodes (disconnected
                    # components), then it is definitely possible to have data
                    # races. Abort.
                    if not (has_bward_path or has_fward_path):
                        return False
                    # If there is a backward path then the (true) in_array must
                    # not be a direct successor of a.
                    try:
                        if (
                            has_bward_path
                            and true_in_array in G.successors(a)
                            and not (
                                out_array is true_out_array
                                and true_in_array is in_array
                                and updates_in_place(graph, a, in_array, a1_subset, b_subset)
                            )
                        ):
                            return False
                    except NetworkXError:
                        # The exception occurs when access a is not in G.
                        # This happens when the access is inside a (Map) scope.
                        # In such a case, it is dangerous to apply the
                        # transformation.
                        return False

        # Make sure that both arrays are using the same storage location
        # and are of the same type (e.g., Stream->Stream)
        if in_desc.storage != out_desc.storage:
            return False
        if type(in_desc) != type(out_desc):
            if isinstance(in_desc, data.View):
                # Case View -> Access
                # If the View points to the Access and has the same shape,
                # it can be removed, unless there is a reduction!
                e = sdutil.get_view_edge(graph, in_array)
                if e and e.dst is out_array and same_extent(in_desc.shape, out_desc.shape):
                    from dace.libraries.standard import Reduce

                    for e in graph.in_edges(in_array):
                        if isinstance(e.src, Reduce):
                            return False
                    return True
                return False
            elif isinstance(out_desc, data.View):
                # Case Access -> View
                # If the View points to the Access (and has a different shape?)
                # then we should (probably) not remove the Access.
                e = sdutil.get_view_edge(graph, out_array)
                if e and e.src is in_array and not same_extent(in_desc.shape, out_desc.shape):
                    return False

                # Check that the View's immediate successors are Accesses.
                # Otherwise, the application of the transformation will result
                # in an ambiguous View.
                view_successors_desc = [
                    e.dst.desc(sdfg) if isinstance(e.dst, nodes.AccessNode) else None
                    for e in graph.out_edges(out_array)
                ]
                if any(not desc or isinstance(desc, data.View) for desc in view_successors_desc):
                    return False
            else:
                # Something else, for example, Stream
                return False
        # Two views connected to each other
        elif isinstance(in_desc, data.View):
            # Merge will be ambiguous
            if "views" in in_array.in_connectors and "views" in out_array.out_connectors:
                return False
            return True

        # A copy that reshapes into scattered elements has to stay: neither a memlet nor a view expresses it
        if view_strides_into(in_desc, a1_subset, out_desc, b_subset) is None:
            return False

        # Find occurrences in this and other states
        occurrences = [n for n in sdfg.data_nodes() if n.data == in_array.data]
        occurrences.extend(
            isedge for isedge in sdfg.all_interstate_edges() if in_array.data in isedge.data.free_symbols
        )
        occurrences.extend(regions_testing(sdfg, in_array.data))

        if len(occurrences) > 1:
            return False

        # 2. Iterate over the e2 edges
        for e2 in graph.in_edges(in_array):
            # An ordering edge carries no subset to cover: it constrains order, not data, and the
            # state-level order the fold preserves already subsumes it. Left unfiltered it reaches
            # ``_validate_subsets``, which raises, and the fold is refused with a warning.
            if e2.data.is_empty():
                continue
            # 2-a. Extract/validate subsets for array A and others
            try:
                _, a2_subset = _validate_subsets(e2, sdfg.arrays)
            except (NotImplementedError, ValueError) as ex:
                warnings.warn(f"validate_subsets failed: {ex}")
                return False
            # 2-b. Check whether a2_subset covers a1_subset
            if not a2_subset.covers(a1_subset, facts_here()):
                return False
            # 2-c. Validate subsets in memlet tree
            # (should not be needed for valid SDGs)
            path = graph.memlet_tree(e2)
            for e3 in path:
                if e3 is not e2:
                    try:
                        _validate_subsets(e3, sdfg.arrays, dst_name=in_array.data)
                    except (NotImplementedError, ValueError) as ex:
                        warnings.warn(f"validate_subsets failed: {ex}")
                        return False

            # 2-d. If array is connected to a nested SDFG or view and strides are unequal, skip
            if in_desc.strides != out_desc.strides:
                sources = []
                if path.downwards:
                    sources = [path.root().edge]
                else:
                    sources = list(path.leaves())
                for source_edge in sources:
                    if isinstance(source_edge.src, nodes.AccessNode):
                        if isinstance(source_edge.src.desc(sdfg), data.View):
                            if not permissive:
                                return False
                    elif isinstance(source_edge.src, nodes.NestedSDFG):
                        if not permissive:
                            return False
                        conn = source_edge.src_conn
                        inner_desc = source_edge.src.sdfg.arrays[conn]
                        if inner_desc.strides != in_desc.strides:
                            # Cannot safely remove node without modifying strides and correctness
                            return False

        return True

    def _make_view(
        self,
        sdfg: SDFG,
        graph: SDFGState,
        in_array: nodes.AccessNode,
        out_array: nodes.AccessNode,
        e1: graph.MultiConnectorEdge[mm.Memlet],
        a1_subset: subsets.Subset,
        b_subset: subsets.Subset,
    ):
        in_desc = sdfg.arrays[in_array.data]
        out_desc = sdfg.arrays[out_array.data]
        # As a view, in_array's producers write out_array's container directly as well
        order_write_guards(graph, in_array)
        # NOTE: We do not want to create another view, if the immediate
        # ancestors of in_array are views as well. We just remove it.
        in_ancestors_desc = [
            e.src.desc(sdfg) if isinstance(e.src, nodes.AccessNode) else None for e in graph.in_edges(in_array)
        ]
        if all(desc and isinstance(desc, data.View) for desc in in_ancestors_desc):
            for e in graph.in_edges(in_array):
                a_subset, _ = _validate_subsets(e, sdfg.arrays)
                graph.add_edge(
                    e.src,
                    e.src_conn,
                    out_array,
                    None,
                    mm.Memlet(
                        out_array.data,
                        subset=b_subset,
                        other_subset=a_subset,
                        wcr=e1.data.wcr,
                        wcr_nonatomic=e1.data.wcr_nonatomic,
                    ),
                )
                graph.remove_edge(e)
            graph.remove_edge(e1)
            graph.remove_node(in_array)
            if in_array.data in sdfg.arrays:
                sdfg.remove_data(in_array.data, validate=False)
            return

        sdfg.arrays[in_array.data] = data.ArrayView(
            in_desc.dtype,
            in_desc.shape,
            True,
            in_desc.allow_conflicts,
            out_desc.storage,
            out_desc.location,
            view_strides_into(in_desc, a1_subset, out_desc, b_subset),
            in_desc.offset,
            out_desc.may_alias,
            dtypes.AllocationLifetime.Automatic,
            in_desc.alignment,
            in_desc.debuginfo,
            in_desc.total_size,
        )
        in_array.add_out_connector("views", force=True)
        e1._src_conn = "views"

    def _is_reshaping_memlet(
        self,
        graph: SDFGState,
        edge: graph.MultiConnectorEdge,
    ) -> bool:
        """Test if Memlet between `input_node` and `output_node` is reshaping.

        A "reshaping Memlet" is a Memlet that changes the shape of a data container,
        in the same way as `numpy.reshape()` does.

        :param graph: The graph (SDFGState) in which the connection is.
        :param edge: The edge between them.
        """
        # Reshaping can not be a reduction
        if edge.data.wcr or edge.data.wcr_nonatomic:
            return False

        # Reshaping needs to access nodes.
        src_node = edge.src
        dst_node = edge.dst
        if not all(isinstance(node, nodes.AccessNode) for node in (src_node, dst_node)):
            return False

        # Reshaping can only happen between arrays.
        sdfg = graph.sdfg
        src_desc = sdfg.arrays[src_node.data]
        dst_desc = sdfg.arrays[dst_node.data]
        if not all(isinstance(desc, data.Array) and not isinstance(desc, data.View) for desc in (src_desc, dst_desc)):
            return False

        # Reshaping implies that the shape is different.
        if same_extent(dst_desc.shape, src_desc.shape):
            return False

        # A reshaping Memlet must read the whole source array and write the whole destination array.
        src_subset, dst_subset = _validate_subsets(edge, sdfg.arrays)
        for subset, shape in zip([dst_subset, src_subset], [dst_desc.shape, src_desc.shape]):
            if not _subset_has_shape(subset, shape):
                return False

        return True

    def apply(self, graph, sdfg):
        in_array = self.in_array
        out_array = self.out_array
        if graph.out_degree(in_array) != 1:
            # What waited for ``in_array`` waits for ``out_array``, which its writers now write
            sdutil.move_ordering(graph, in_array, None, out_array)
        in_desc = sdfg.arrays[in_array.data]
        out_desc = sdfg.arrays[out_array.data]

        # Nested SDFGs writing the removed container write the one behind it, so their connectors follow,
        # also from inside a map scope
        to_integrate = list(
            dict.fromkeys(
                leaf.src
                for e in graph.in_edges(in_array)
                for leaf in graph.memlet_tree(e).leaves()
                if isinstance(leaf.src, nodes.NestedSDFG)
                and leaf.src_conn in leaf.src.sdfg.arrays
                and not leaf.src.sdfg.arrays[leaf.src_conn].is_equivalent(out_desc)
            )
        )

        # 1. Get edge e1 and extract subsets for arrays A and B
        e1 = graph.edges_between(in_array, out_array)[0]
        a1_subset, b_subset = _validate_subsets(e1, sdfg.arrays)

        # View connected to a view: simple case
        if isinstance(in_desc, data.View) and isinstance(out_desc, data.View):
            simple_case = True
            for e in graph.in_edges(in_array):
                if e.data.dst_subset is not None and not same_extent(a1_subset, e.data.dst_subset):
                    simple_case = False
                    break
            if simple_case:
                order_write_guards(graph, in_array)
                for e in graph.in_edges(in_array):
                    for e2 in graph.memlet_tree(e):
                        if e2 is e:
                            continue
                        if e2.data.data == in_array.data:
                            e2.data.data = out_array.data
                    new_memlet = copy.deepcopy(e.data)
                    if new_memlet.data == in_array.data:
                        new_memlet.data = out_array.data
                    new_memlet.dst_subset = b_subset
                    graph.add_edge(e.src, e.src_conn, out_array, e.dst_conn, new_memlet)
                graph.remove_node(in_array)
                try:
                    if in_array.data in sdfg.arrays:
                        sdfg.remove_data(in_array.data)
                except ValueError:  # Used somewhere else
                    pass
                return

        # Find extraneous A or B subset dimensions
        a_dims_to_pop = []
        b_dims_to_pop = []
        bset = b_subset
        popped = []
        if a1_subset and b_subset and a1_subset.dims() != b_subset.dims():
            a_size = a1_subset.size_exact()
            b_size = b_subset.size_exact()
            if a1_subset.dims() > b_subset.dims():
                a_dims_to_pop = find_dims_to_pop(a_size, b_size)
            else:
                b_dims_to_pop = find_dims_to_pop(b_size, a_size)
                bset, popped = pop_dims(b_subset, b_dims_to_pop)

        from dace.libraries.standard import Reduce

        reduction = False
        for e in graph.in_edges(in_array):
            if isinstance(e.src, Reduce) or (
                isinstance(e.src, (nodes.NestedSDFG, nodes.LibraryNode)) and len(in_desc.shape) != len(out_desc.shape)
            ):
                reduction = True

        # If:
        # 1. A reduce node is involved; or
        # 2. A NestedSDFG or Library node is involved and the arrays have different dimensionality; or
        # 3. The memlet does not cover the removed array; or
        # 4. Dimensions are mismatching (all dimensions are popped); or
        # 5. The copy reshapes, which composing memlets dimension by dimension would not;
        # create a view.
        if (
            reduction
            or len(a_dims_to_pop) == len(in_desc.shape)
            or not _subset_has_shape(a1_subset, in_desc.shape)
            or aligned_dims(a1_subset.size_exact(), b_subset.size_exact()) is None
        ):
            self._make_view(sdfg, graph, in_array, out_array, e1, a1_subset, b_subset)
            return in_array

        # TODO: Fix me.
        #  As described in [issue 1595](https://github.com/spcl/dace/issues/1595) the
        #  transformation is unable to handle certain cases of reshaping Memlets
        #  correctly and fixing this case has proven rather difficult. In a first
        #  attempt the case of reshaping Memlets was forbidden (in the
        #  `can_be_applied()` method), however, this caused other (useful) cases to
        #  fail. For that reason such Memlets are transformed to Views.
        #  This is a fix and it should be addressed.
        if self._is_reshaping_memlet(graph=graph, edge=e1):
            self._make_view(sdfg, graph, in_array, out_array, e1, a1_subset, b_subset)
            return in_array

        # Validate that subsets are composable. If not, make a view
        try:
            for e2 in graph.in_edges(in_array):
                path = graph.memlet_tree(e2)
                wcr = e1.data.wcr
                wcr_nonatomic = e1.data.wcr_nonatomic
                for e3 in path:
                    if e3.data.is_empty():
                        continue  # ordering edge: no subsets to rewrite
                    # 2-a. Extract subsets for array B and others
                    other_subset, a3_subset = _validate_subsets(e3, sdfg.arrays, dst_name=in_array.data)
                    # 2-b. Modify memlet to match array B.
                    dname = out_array.data
                    src_is_data = False
                    a3_subset.offset(a1_subset, negative=True)

                    if a3_subset and a_dims_to_pop:
                        aset, _ = pop_dims(a3_subset, a_dims_to_pop)
                    else:
                        aset = a3_subset

                    compose_and_push_back(bset, aset, b_dims_to_pop, popped)
        except (ValueError, NotImplementedError):
            self._make_view(sdfg, graph, in_array, out_array, e1, a1_subset, b_subset)
            return in_array

        # A nested SDFG's connector is its whole container (No-View), so its edge names the image of the WHOLE removed
        # array: ``integrate_nested_sdfg`` reads that edge as the window the connector becomes a view of.
        whole_image = None
        if to_integrate:
            whole = subsets.Range.from_array(in_desc)
            whole.offset(a1_subset, negative=True)
            if a_dims_to_pop:
                whole, _ = pop_dims(whole, a_dims_to_pop)
            whole_image = compose_and_push_back(bset, whole, b_dims_to_pop, popped)

        # 2. Iterate over the e2 edges and traverse the memlet tree; an ordering edge writes nothing, so it takes no WCR
        order_write_guards(graph, in_array)
        for e2 in graph.in_edges(in_array):
            path = graph.memlet_tree(e2)
            wcr = e1.data.wcr
            wcr_nonatomic = e1.data.wcr_nonatomic
            for e3 in path:
                if e3.data.is_empty():
                    continue  # ordering edge: no subsets to rewrite
                # 2-a. Extract subsets for array B and others
                other_subset, a3_subset = _validate_subsets(e3, sdfg.arrays, dst_name=in_array.data)
                # 2-b. Modify memlet to match array B.
                dname = out_array.data
                src_is_data = False
                a3_subset.offset(a1_subset, negative=True)

                if a3_subset and a_dims_to_pop:
                    aset, _ = pop_dims(a3_subset, a_dims_to_pop)
                else:
                    aset = a3_subset

                dst_subset = compose_and_push_back(bset, aset, b_dims_to_pop, popped)
                if whole_image is not None and e3.src in to_integrate:
                    dst_subset = copy.deepcopy(whole_image)
                # NOTE: This fixes the following case:
                # Tasklet ----> A[subset] ----> ... -----> A
                # Tasklet is not data, so it doesn't have an other subset.
                if isinstance(e3.src, nodes.AccessNode):
                    if e3.src.data == out_array.data:
                        dname = e3.src.data
                        src_is_data = True
                    src_subset = other_subset
                else:
                    src_subset = None

                subset = src_subset if src_is_data else dst_subset
                other_subset = dst_subset if src_is_data else src_subset
                e3.data.data = dname
                e3.data.subset = subset
                e3.data.other_subset = other_subset
                # Set explicitly: in a self-copy (``B -> A -> B``) the data name alone cannot tell the sides apart
                e3.data._is_data_src = src_is_data
                wcr = wcr or e3.data.wcr
                wcr_nonatomic = wcr_nonatomic or e3.data.wcr_nonatomic
                e3.data.wcr = wcr
                e3.data.wcr_nonatomic = wcr_nonatomic

            # 2-c. Remove edge and add new one
            graph.remove_edge(e2)
            if not e2.data.is_empty():
                e2.data.wcr = wcr
                e2.data.wcr_nonatomic = wcr_nonatomic
            graph.add_edge(e2.src, e2.src_conn, out_array, e2.dst_conn, e2.data)

            # 2-d. Fix strides in nested SDFGs
            if in_desc.strides != out_desc.strides:
                sources = []
                if path.downwards:
                    sources = [path.root().edge]
                else:
                    sources = list(path.leaves())
                for source_edge in sources:
                    if not isinstance(source_edge.src, nodes.NestedSDFG):
                        continue
                    conn = source_edge.src_conn
                    inner_desc = source_edge.src.sdfg.arrays[conn]
                    inner_desc.strides = out_desc.strides

        # Finally, remove in_array node
        graph.remove_node(in_array)
        try:
            if in_array.data in sdfg.arrays:
                sdfg.remove_data(in_array.data)
        except ValueError:  # Already in use (e.g., with Views)
            pass

        for nsdfg_node in to_integrate:
            dealias.integrate_nested_sdfg(nsdfg_node.sdfg)


class RedundantSecondArray(pm.SingleStateTransformation):
    """Implements the redundant array removal transformation, applied
    when a transient array is copied from and to (from another array),
    but never used anywhere else. This transformation removes the second
    array."""

    in_array = pm.PatternNode(nodes.AccessNode)
    out_array = pm.PatternNode(nodes.AccessNode)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.in_array, cls.out_array)]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        in_array = self.in_array
        out_array = self.out_array
        # Derives facts lazily
        resolver = SymbolResolver()

        # The facts at ``out_array``, derived on first use: most candidates are refused by the structural checks.
        def facts_here() -> symbolic.Facts:
            if not resolved:
                resolved.append(SymbolResolver().facts_at(graph, out_array))
            return resolved[0]

        resolved: list[symbolic.Facts] = []

        in_desc = in_array.desc(sdfg)
        out_desc = out_array.desc(sdfg)

        # Ensure in degree is one (only one source, which is in_array)
        if graph.in_degree(out_array) != 1:
            return False

        if converts_element_type(in_desc, out_desc) and not conversion_survives_fold(
            graph, out_array, out_desc.dtype, writers=False
        ):
            return False

        # Make sure that the candidate is a transient variable
        if not out_desc.transient:
            return False

        # Mirror of RedundantArray: removing out_array joins in_array to its successors.
        for succ in graph.out_edges(out_array):
            if isinstance(succ.dst, nodes.AccessNode) and nested_connectors_may_alias(
                sdfg, in_array.data, succ.dst.data
            ):
                return False

        # Skip structure views
        if isinstance(in_desc, data.StructureView) or isinstance(out_desc, data.StructureView):
            return False

        # 1. Get edge e1 and extract/validate subsets for arrays A and B
        e1 = graph.edges_between(in_array, out_array)[0]
        # An empty memlet is happens-before ordering, not a copy -- there is no redundancy to remove,
        # and it carries no subsets for _validate_subsets to read.
        if e1.data.is_empty():
            return False
        try:
            a_subset, b1_subset = _validate_subsets(e1, sdfg.arrays)
        except (NotImplementedError, ValueError) as ex:
            warnings.warn(f"validate_subsets failed: {ex}")
            return False

        if a_subset and b1_subset and a_subset.dims() != b1_subset.dims():
            a_size = a_subset.size_exact()
            b_size = b1_subset.size_exact()
            if a_subset.dims() > b1_subset.dims():
                if find_dims_to_pop2(a_size, b_size) is None:
                    return False
            elif find_dims_to_pop2(b_size, a_size) is None:
                return False

        # Find the true in desc (in case in_array is a view).
        true_in_array = in_array
        true_in_desc = in_desc
        true_in_subsets = [a_subset]
        if isinstance(in_desc, data.View):
            true_in_array = sdutil.get_last_view_node(graph, in_array)
            if not true_in_array:
                return False
            true_in_desc = sdfg.arrays[true_in_array.data]
            true_in_subsets = [e.data.get_src_subset(e, graph) for e in graph.out_edges(true_in_array)]
        # Find the true out_desc (in case out_array is a view).
        true_out_array = out_array
        true_out_desc = out_desc
        if isinstance(out_desc, data.View):
            true_out_array = sdutil.get_last_view_node(graph, out_array)
            if not true_out_array:
                return False
            true_out_desc = sdfg.arrays[true_out_array.data]

        # Fail in the case of A -> V(A) or V(A) -> A
        is_array_to_view = isinstance(in_desc, data.View) ^ isinstance(out_desc, data.View)
        if true_in_array is true_out_array and is_array_to_view:
            return False

        if not permissive:
            # Make sure the memlet covers the removed array
            if not b1_subset:
                return False
            subset = copy.deepcopy(b1_subset)
            subset.squeeze()
            shape = squeezed_shape(out_desc.shape)
            if not _subset_has_shape(subset, shape):
                return False

            # NOTE: Library node check
            # The transformation must not apply if out_array is
            # not a view, is input to a library node, and an access or a view
            # of in_desc is also output to the same library node.
            # The reason is that the application of the transformation will lead
            # to in_desc being both input and output of the library node.
            # We do not know if this is safe.

            if not isinstance(out_desc, data.View):
                edges_to_check = []
                for a in graph.out_edges(out_array):
                    if isinstance(a.dst, nodes.LibraryNode):
                        edges_to_check.append(a)
                    elif isinstance(a.dst, nodes.AccessNode) and isinstance(sdfg.arrays[a.dst.data], data.View):
                        edges_to_check.extend(graph.memlet_path(b)[-1] for b in graph.out_edges(a.dst))

                for a in edges_to_check:
                    if isinstance(a.dst, nodes.LibraryNode):
                        for b in graph.out_edges(a.dst):
                            if isinstance(b.dst, nodes.AccessNode):
                                desc = sdfg.arrays[b.dst.data]
                                if isinstance(desc, data.View):
                                    n = sdutil.get_last_view_node(graph, b.dst)
                                    if not n:
                                        return False
                                    desc = sdfg.arrays[n.data]
                                    if desc is true_in_desc:
                                        return False

            # Check if the state has two or more access nodes
            # for in_array and at least one of them is a write access. There
            # might be a RW, WR, or WW dependency.
            accesses = [
                n
                for n in graph.nodes()
                if isinstance(n, nodes.AccessNode) and n.data == true_in_array.data and n is not true_in_array
            ]
            if len(accesses) > 0:
                if graph.in_degree(true_in_array) > 0 or any(graph.in_degree(a) > 0 for a in accesses):
                    ends = read_ends(graph, out_array, copies=self.leaves_view(sdfg, a_subset))
                    # We need to ensure that a data race will not happen if we
                    # remove in_array.
                    # First, we simplify the graph
                    G = helpers.simplify_state(graph, remove_views=True)
                    # Loop over the accesses
                    for a in accesses:
                        subsets_intersect = False
                        for e in graph.in_edges(a):
                            if e.data.is_empty():  # ordering edge, carries no subset to race with
                                continue
                            try:
                                _, subset = _validate_subsets(e, sdfg.arrays, dst_name=a.data)
                            except (NotImplementedError, ValueError) as ex:
                                warnings.warn(f"validate_subsets failed: {ex}")
                                return False
                            for iset in true_in_subsets:
                                if subsets.intersects(iset, subset, facts_here()) is not symbolic.Truth.FALSE:
                                    subsets_intersect = True
                                    break
                            if subsets_intersect:
                                break
                        if not subsets_intersect:
                            continue
                        try:
                            has_bward_path = nx.has_path(G, a, true_in_array)
                        except NodeNotFound:
                            has_bward_path = nx.has_path(graph.nx, a, true_in_array)
                        try:
                            has_fward_path = nx.has_path(G, true_in_array, a)
                        except NodeNotFound:
                            has_fward_path = nx.has_path(graph.nx, true_in_array, a)
                        # If there is no path between the access nodes
                        # (disconnected components), then it is definitely
                        # possible to have data races. Abort.
                        if not (has_bward_path or has_fward_path):
                            return False
                        # The copy kept the old value for its readers. Without it they read in_array, so they must be
                        # done when the write starts. ``apply`` orders them, unless a path from the write to a reader
                        # or a scope boundary between them forbids the edge.
                        if has_fward_path:
                            orderable = graph.entry_node(a) is graph.entry_node(out_array)
                            for start in write_starts(graph, a):
                                if start is out_array:
                                    return False  # A copy back into the source
                                for end in ends:
                                    if nx.has_path(graph.nx, start, end):
                                        return False
                                    if not orderable and not nx.has_path(graph.nx, end, start):
                                        return False

        # Make sure that both arrays are using the same storage location
        # and are of the same type (e.g., Stream->Stream)
        if in_desc.storage != out_desc.storage:
            return False
        if type(in_desc) != type(out_desc):
            if isinstance(in_desc, data.View):
                # Case View -> Access
                # If the View points to the Access (and has a different shape?)
                # then we should (probably) not remove the Access.
                e = sdutil.get_view_edge(graph, in_array)
                if e and e.dst is out_array and not same_extent(in_desc.shape, out_desc.shape):
                    return False
                # Check that the View's immediate ancestors are Accesses.
                # Otherwise, the application of the transformation will result
                # in an ambiguous View.
                view_ancestors_desc = [
                    e.src.desc(sdfg) if isinstance(e.src, nodes.AccessNode) else None for e in graph.in_edges(in_array)
                ]
                if any(not desc or isinstance(desc, data.View) for desc in view_ancestors_desc):
                    return False
            elif isinstance(out_desc, data.View):
                # Case Access -> View
                # If the View points to the Access and has the same shape,
                # it can be removed
                e = sdutil.get_view_edge(graph, out_array)
                if e and e.src is in_array and same_extent(in_desc.shape, out_desc.shape):
                    return True
                return False
            else:
                # Something else, for example, Stream
                return False
        # Two views connected to each other
        elif isinstance(in_desc, data.View):
            return False

        # Folding a reshape out of another array is not supported
        if aligned_dims(a_subset.size_exact(), b1_subset.size_exact()) is None:
            return False

        # Find occurrences in this and other states
        occurrences = [n for n in sdfg.data_nodes() if n.data == out_array.data]
        occurrences.extend(
            isedge for isedge in sdfg.all_interstate_edges() if out_array.data in isedge.data.free_symbols
        )
        occurrences.extend(regions_testing(sdfg, out_array.data))

        if len(occurrences) > 1:
            return False

        # Check whether the data copied from the first datanode cover
        # the subsets of all the output edges of the second datanode.
        # We assume the following pattern: A -- e1 --> B -- e2 --> others

        # 2. Iterate over the e2 edges
        for e2 in graph.out_edges(out_array):
            if e2.data.is_empty():  # ordering edge: no subset to cover (see RedundantArray)
                continue
            # 2-a. Extract/validate subsets for array B and others
            try:
                b2_subset, _ = _validate_subsets(e2, sdfg.arrays)
            except (NotImplementedError, ValueError) as ex:
                warnings.warn(f"validate_subsets failed: {ex}")
                return False
            # 2-b. Check where b1_subset covers b2_subset
            if not b1_subset.covers(b2_subset, facts_here()):
                return False
            # 2-c. Validate subsets in memlet tree
            # (should not be needed for valid SDGs)
            path = graph.memlet_tree(e2)
            for e3 in path:
                if e3 is e2:
                    continue
                if not path.downwards and e3.src is not out_array:
                    # Above the scope exit the memlet is in the destination array's terms and the scope
                    # supplies the dimensions out_array lacks, so ``apply`` leaves it alone -- but only
                    # if it does not still name the array being deleted.
                    if e3.data.data == out_array.data:
                        return False
                    continue
                try:
                    _validate_subsets(e3, sdfg.arrays, src_name=out_array.data)
                except (NotImplementedError, ValueError) as ex:
                    warnings.warn(f"validate_subsets failed: {ex}")
                    return False

            # 2-d. If array is connected to a nested SDFG or view and strides are unequal, skip
            if in_desc.strides != out_desc.strides:
                sources = []
                if not path.downwards:
                    sources = [path.root().edge]
                else:
                    sources = list(path.leaves())
                for source_edge in sources:
                    if isinstance(source_edge.dst, nodes.AccessNode):
                        if isinstance(source_edge.dst.desc(sdfg), data.View):
                            if not permissive:
                                return False
                    elif isinstance(source_edge.dst, nodes.NestedSDFG):
                        if not permissive:
                            return False
                        conn = source_edge.dst_conn
                        inner_desc = source_edge.dst.sdfg.arrays[conn]
                        if inner_desc.strides != in_desc.strides:
                            # Cannot safely remove node without modifying strides and correctness
                            return False

        return True

    def leaves_view(self, sdfg: SDFG, a_subset: subsets.Range | None) -> bool:
        """Whether ``apply`` turns ``out_array`` into a view, because the copied subset has another shape."""
        return bool(a_subset) and not _subset_has_shape(a_subset, self.out_array.desc(sdfg).shape)

    def order_readers(self, graph: SDFGState, sdfg: SDFG) -> None:
        """Order the readers of ``out_array`` before each later write that may overlap what they read."""
        in_array, out_array = self.in_array, self.out_array
        a_subset, _ = _validate_subsets(graph.edges_between(in_array, out_array)[0], sdfg.arrays)
        source, read_subsets = in_array, [a_subset]
        if isinstance(in_array.desc(sdfg), data.View):
            source = sdutil.get_last_view_node(graph, in_array)
            read_subsets = [e.data.get_src_subset(e, graph) for e in data_out_edges(graph, source)]
        writes = [
            n
            for n in graph.data_nodes()
            if n.data == source.data and n is not source and nx.has_path(graph.nx, source, n)
        ]
        if not writes:
            return
        facts = SymbolResolver().facts_at(graph, out_array)
        ends = read_ends(graph, out_array, copies=self.leaves_view(sdfg, a_subset))
        for write in writes:
            written = [e.data.get_dst_subset(e, graph) for e in graph.in_edges(write) if not e.data.is_empty()]
            if all(
                w is not None and subsets.intersects(read, w, facts) is symbolic.Truth.FALSE
                for read in read_subsets
                for w in written
            ):
                continue
            for start in write_starts(graph, write):
                for end in ends:
                    if not nx.has_path(graph.nx, end, start) and not nx.has_path(graph.nx, start, end):
                        graph.add_order(end, start)

    def apply(self, graph: SDFGState, sdfg: SDFG):
        in_array = self.in_array
        out_array = self.out_array
        in_desc = sdfg.arrays[in_array.data]
        out_desc = sdfg.arrays[out_array.data]

        self.order_readers(graph, sdfg)

        # Mirror of RedundantArray: nested SDFGs reading the removed container read the one behind it
        to_widen: dict[nodes.NestedSDFG, list[str]] = {}
        for e in graph.out_edges(out_array):
            for leaf in graph.memlet_tree(e).leaves():
                if (
                    isinstance(leaf.dst, nodes.NestedSDFG)
                    and leaf.dst_conn in leaf.dst.sdfg.arrays
                    and not leaf.dst.sdfg.arrays[leaf.dst_conn].is_equivalent(in_desc)
                ):
                    to_widen.setdefault(leaf.dst, []).append(leaf.dst_conn)

        # We assume the following pattern: A -- e1 --> B -- e2 --> others

        # 1. Get edge e1 and extract subsets for arrays A and B
        e1 = graph.edges_between(in_array, out_array)[0]
        a_subset, b1_subset = _validate_subsets(e1, sdfg.arrays)

        # Find extraneous A or B subset dimensions
        a_dims_to_pop = []
        b_dims_to_pop = []
        aset = a_subset
        popped = []
        if a_subset and b1_subset and a_subset.dims() != b1_subset.dims():
            a_size = a_subset.size_exact()
            b_size = b1_subset.size_exact()
            if a_subset.dims() > b1_subset.dims():
                a_dims_to_pop = find_dims_to_pop2(a_size, b_size)
                aset, popped = pop_dims(a_subset, a_dims_to_pop)
            else:
                b_dims_to_pop = find_dims_to_pop2(b_size, a_size)

        # If the src subset does not cover the removed array, create a view.
        if a_subset and not _subset_has_shape(a_subset, out_desc.shape):
            # NOTE: We do not want to create another view, if the immediate
            # successors of out_array are views as well. We just remove it.
            out_successors_desc = [
                e.dst.desc(sdfg) if isinstance(e.dst, nodes.AccessNode) else None for e in graph.out_edges(out_array)
            ]
            if all(desc and isinstance(desc, data.View) for desc in out_successors_desc):
                for e in graph.out_edges(out_array):
                    _, b_subset = _validate_subsets(e, sdfg.arrays)
                    graph.add_edge(
                        in_array,
                        None,
                        e.dst,
                        e.dst_conn,
                        mm.Memlet(
                            in_array.data,
                            subset=a_subset,
                            other_subset=b_subset,
                            wcr=e1.data.wcr,
                            wcr_nonatomic=e1.data.wcr_nonatomic,
                        ),
                    )
                    graph.remove_edge(e)
                graph.remove_edge(e1)
                graph.remove_node(out_array)
                if out_array.data in sdfg.arrays:
                    sdfg.remove_data(out_array.data, validate=False)
                # If first node is now isolated, remove it
                if len(graph.all_edges(in_array)) == 0:
                    graph.remove_node(in_array)
                return

            sdfg.arrays[out_array.data] = data.ArrayView(
                out_desc.dtype,
                out_desc.shape,
                True,
                out_desc.allow_conflicts,
                in_desc.storage,
                in_desc.location,
                view_strides_into(out_desc, b1_subset, in_desc, a_subset),
                out_desc.offset,
                in_desc.may_alias,
                dtypes.AllocationLifetime.Automatic,
                out_desc.alignment,
                out_desc.debuginfo,
                out_desc.total_size,
            )
            out_array.add_in_connector("views", force=True)
            e1._dst_conn = "views"
            return out_array

        # The edge into a nested SDFG names the image of the WHOLE removed array: the window its connector described
        whole_image = None
        if to_widen:
            whole = subsets.Range.from_array(out_desc)
            whole.offset(b1_subset, negative=True)
            if b_dims_to_pop:
                whole = pop_dims(whole, b_dims_to_pop)[0]
            whole_image = compose_and_push_back(aset, whole, a_dims_to_pop, popped)

        # 2. Iterate over the e2 edges and traverse the memlet tree; an ordering edge writes nothing, so it takes no WCR
        for e2 in graph.out_edges(out_array):
            path = graph.memlet_tree(e2)
            wcr = e1.data.wcr
            wcr_nonatomic = e1.data.wcr_nonatomic
            for e3 in path:
                if e3.data.is_empty():
                    continue  # ordering edge: nothing to rewrite; 2-c re-attaches it
                if not path.downwards and e3.src is not out_array:
                    # Says nothing about out_array (can_be_applied refuses otherwise), so redirecting
                    # the innermost edge to A leaves it correct as it stands.
                    continue
                # 2-a. Extract subsets for array B and others
                b3_subset, other_subset = _validate_subsets(e3, sdfg.arrays, src_name=out_array.data)
                # 2-b. Modify memlet to match array A. Example:
                # A -- (0, a:b)/(c:c+b) --> B -- (c+d)/None --> others
                # A -- (0, a+d)/None --> others
                # (c+d) - (c:c+b) = (d)
                b3_subset.offset(b1_subset, negative=True)
                # (0, a:b)(d) = (0, a+d) (or offset for indices)

                if b3_subset and b_dims_to_pop:
                    bset, _ = pop_dims(b3_subset, b_dims_to_pop)
                else:
                    bset = b3_subset
                a3_subset = compose_and_push_back(aset, bset, a_dims_to_pop, popped)

                if path.downwards:
                    e3.data.data = in_array.data
                    e3.data.subset = a3_subset
                    if whole_image is not None and e3.dst in to_widen:
                        e3.data.subset = copy.deepcopy(whole_image)
                    # NOTE: This fixes the following case:
                    # A ----> A[subset] ----> ... -----> Tasklet
                    # Tasklet is not data, so it doesn't have an other subset.
                    if isinstance(e3.dst, nodes.AccessNode):
                        e3.data.other_subset = other_subset
                    else:
                        e3.data.other_subset = None
                else:
                    # out_array is a leaf of an upward tree: only the side of the memlet that reads it
                    # moves to A. The other side is the index the scope writes and must survive.
                    if e3.data.data == out_array.data:
                        e3.data.data = in_array.data
                    e3.data.src_subset = a3_subset
                wcr = wcr or e3.data.wcr
                wcr_nonatomic = wcr_nonatomic or e3.data.wcr_nonatomic
                e3.data.wcr = wcr
                e3.data.wcr_nonatomic = wcr_nonatomic

            # 2-c. Remove edge and add new one
            graph.remove_edge(e2)
            if not e2.data.is_empty():
                e2.data.wcr = wcr
                e2.data.wcr_nonatomic = wcr_nonatomic
            graph.add_edge(in_array, e2.src_conn, e2.dst, e2.dst_conn, e2.data)

            # 2-d. Fix strides in nested SDFGs
            if in_desc.strides != out_desc.strides:
                sources = []
                if not path.downwards:
                    sources = [path.root().edge]
                else:
                    sources = list(path.leaves())
                for source_edge in sources:
                    if not isinstance(source_edge.dst, nodes.NestedSDFG):
                        continue
                    conn = source_edge.dst_conn
                    inner_desc = source_edge.dst.sdfg.arrays[conn]
                    inner_desc.strides = out_desc.strides

        # Finally, remove out_array node
        graph.remove_node(out_array)
        if out_array.data in sdfg.arrays:
            try:
                sdfg.remove_data(out_array.data)
            except ValueError:  # Already in use (e.g., with Views)
                pass

        # If first node is now isolated, remove it
        if len(graph.all_edges(in_array)) == 0:
            graph.remove_node(in_array)

        # Avoid import loop
        from dace.transformation.passes.scalar_promotion import promote_scalar_to_array

        for nsdfg_node, conns in to_widen.items():
            # A Scalar has no window to widen: it becomes a length-1 array first, so no view is left behind
            for conn in conns:
                if isinstance(nsdfg_node.sdfg.arrays[conn], data.Scalar):
                    promote_scalar_to_array(nsdfg_node.sdfg, conn)
                    nsdfg_node.in_connectors[conn] = dtypes.typeclass(None)
            dealias.widen_windowed_connectors(nsdfg_node.sdfg)
            dealias.integrate_nested_sdfg(nsdfg_node.sdfg)


def _connector_describes_view(
    connector_desc: data.Data, view_desc: data.Data, viewed_desc: data.Data, symbol_mapping: dict
) -> bool:
    """
    Checks whether a nested SDFG connector describes a view but not the container behind it.

    Removing the view moves the connector onto the viewed container without moving the memlets
    inside, which are written in the view's coordinates.

    :param connector_desc: The descriptor of the connector inside the nested SDFG.
    :param view_desc: The descriptor of the view.
    :param viewed_desc: The descriptor of the container it views.
    :param symbol_mapping: The nested SDFG's symbol mapping, which binds the connector's symbols to the outer ones.
    :return: True if removing the view would leave the connector describing the wrong container.
    """
    return connector_desc.is_equivalent(view_desc, symbol_mapping=symbol_mapping) and not connector_desc.is_equivalent(
        viewed_desc, symbol_mapping=symbol_mapping
    )


def _view_carries_a_connector(
    state: SDFGState,
    edges: list[graph.MultiConnectorEdge[mm.Memlet]],
    view_desc: data.Data,
    viewed_desc: data.Data,
    from_source: bool,
) -> bool:
    """
    Checks whether a nested SDFG on the far end of ``edges`` describes the view rather than the
    container behind it (see ``_connector_describes_view``).

    :param state: The state the view lives in.
    :param edges: The edges between the view and the nested SDFGs that use it.
    :param view_desc: The descriptor of the view about to be removed.
    :param viewed_desc: The descriptor of the container it views.
    :param from_source: True if the nested SDFGs write the view, False if they read it.
    :return: True if removing the view would leave a connector describing the wrong container.
    """
    for edge in edges:
        for leaf in state.memlet_tree(edge).leaves():
            node = leaf.src if from_source else leaf.dst
            connector = leaf.src_conn if from_source else leaf.dst_conn
            if not isinstance(node, nodes.NestedSDFG) or connector not in node.sdfg.arrays:
                continue
            if _connector_describes_view(node.sdfg.arrays[connector], view_desc, viewed_desc, node.symbol_mapping):
                return True
    return False


class SqueezeViewRemove(pm.SingleStateTransformation):
    in_array = pm.PatternNode(nodes.AccessNode)
    out_array = pm.PatternNode(nodes.AccessNode)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.in_array, cls.out_array)]

    def can_be_applied(self, state: SDFGState, expr_index: int, sdfg: SDFG, permissive: bool = False):
        in_array = self.in_array
        out_array = self.out_array

        in_desc = in_array.desc(sdfg)
        out_desc = out_array.desc(sdfg)

        if state.out_degree(out_array) != 1:
            return False

        if not isinstance(out_desc, data.View):
            return False

        vedge = state.out_edges(out_array)[0]
        if vedge.data.data != out_array.data:  # Ensures subset comes from view
            return False
        view_subset = copy.deepcopy(vedge.data.subset)

        aedge = state.edges_between(in_array, out_array)[0]
        if aedge.data.data != in_array.data:
            return False
        array_subset = copy.deepcopy(aedge.data.subset)

        vsqdims = view_subset.squeeze()

        # View may modify the behavior of a library node
        if not permissive and isinstance(vedge.dst, nodes.LibraryNode):
            return False

        # Check that subsets are equivalent
        if not same_extent(array_subset, view_subset):
            return False

        # Verify strides after squeeze
        astrides = tuple(in_desc.strides)  # s for i, s in enumerate(in_desc.strides) if i not in asqdims)
        vstrides = tuple(s for i, s in enumerate(out_desc.strides) if i in vsqdims)
        if astrides != vstrides:
            return False

        # If the destination node is an nsdfg and the view connects to an inout connector, then skip
        for e in state.memlet_path(vedge):
            if isinstance(e.dst, nodes.NestedSDFG):
                dst_conn = e.dst_conn
                if dst_conn in e.dst.out_connectors:
                    return False

        if _view_carries_a_connector(state, state.out_edges(out_array), out_desc, in_desc, False):
            return False

        return True

    def apply(self, state: SDFGState, sdfg: SDFG):
        in_array = self.in_array
        out_array = self.out_array
        out_desc = out_array.desc(sdfg)

        vedge = state.out_edges(out_array)[0]
        view_subset = copy.deepcopy(vedge.data.subset)

        aedge = state.edges_between(in_array, out_array)[0]
        array_subset = copy.deepcopy(aedge.data.subset)

        vsqdims = view_subset.squeeze()

        # Modify data and subset on all outgoing edges
        for e in state.memlet_tree(vedge):
            e.data.data = in_array.data
            e.data.subset.squeeze(vsqdims)

        # Redirect original edge to point to data
        state.remove_edge(vedge)
        state.add_edge(in_array, vedge.src_conn, vedge.dst, vedge.dst_conn, vedge.data)

        # Remove node and descriptor
        state.remove_node(out_array)
        try:
            sdfg.remove_data(out_array.data)
        except ValueError:  # Already in use (e.g., with Views)
            pass


class UnsqueezeViewRemove(pm.SingleStateTransformation):
    in_array = pm.PatternNode(nodes.AccessNode)
    out_array = pm.PatternNode(nodes.AccessNode)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.in_array, cls.out_array)]

    def can_be_applied(self, state: SDFGState, expr_index: int, sdfg: SDFG, permissive: bool = False):
        in_array = self.in_array
        out_array = self.out_array

        in_desc = in_array.desc(sdfg)
        out_desc = out_array.desc(sdfg)

        if state.in_degree(in_array) != 1:
            return False

        if not isinstance(in_desc, data.View):
            return False

        vedge = state.in_edges(in_array)[0]
        if vedge.data.data != in_array.data:  # Ensures subset comes from view
            return False
        view_subset = copy.deepcopy(vedge.data.subset)

        aedge = state.edges_between(in_array, out_array)[0]
        if aedge.data.data != out_array.data:
            return False
        array_subset = copy.deepcopy(aedge.data.subset)

        asqdims = array_subset.squeeze()

        # View may modify the behavior of a library node
        if not permissive and isinstance(vedge.src, nodes.LibraryNode):
            return False

        # Check that subsets are equivalent
        if not same_extent(array_subset, view_subset):
            return False

        # Verify strides after squeeze
        vstrides = tuple(in_desc.strides)
        astrides = tuple(s for i, s in enumerate(out_desc.strides) if i in asqdims)
        if astrides != vstrides:
            return False

        # If the source node is an nsdfg and the view connects to an inout connector, then skip
        for e in state.memlet_path(vedge):
            if isinstance(e.src, nodes.NestedSDFG):
                src_conn = e.src_conn
                if src_conn in e.src.in_connectors:
                    return False

        if _view_carries_a_connector(state, state.in_edges(in_array), in_desc, out_desc, True):
            return False

        return True

    def apply(self, state: SDFGState, sdfg: SDFG):
        in_array = self.in_array
        out_array = self.out_array

        vedge = state.in_edges(in_array)[0]

        aedge = state.edges_between(in_array, out_array)[0]
        array_subset = copy.deepcopy(aedge.data.subset)

        asqdims = array_subset.squeeze()
        asqdims_mirror = [i for i in range(aedge.data.subset.dims()) if i not in asqdims]

        # Modify data and subset on all outgoing edges
        for e in state.memlet_tree(vedge):
            e.data.data = out_array.data
            # Only the SQUEEZED subset is rank-aligned with view space; the full one pairs
            # view dim 0 with array dim 0 (``A[k, 0:N]`` became ``A[k, k:k+N]``).
            e.data.subset.offset(array_subset, False)
            e.data.subset.unsqueeze(asqdims_mirror)
            for i in asqdims_mirror:
                e.data.subset.ranges[i] = aedge.data.subset.ranges[i]

        # Redirect original edge to point to data
        state.remove_edge(vedge)
        state.add_edge(vedge.src, vedge.src_conn, out_array, vedge.dst_conn, vedge.data)

        # Remove node and descriptor
        state.remove_node(in_array)
        try:
            sdfg.remove_data(in_array.data)
        except ValueError:  # Already in use (e.g., with Views)
            pass


def _is_slice(adesc: data.Array, vdesc: data.View) -> bool:
    """Checks whether a View of an Array is a slice or not."""
    # Explicitly fail in case of Views with more dimensions than the Array.
    # NOTE: We want to avoid matching slices produced with np.newaxis
    if len(vdesc.shape) > len(adesc.shape):
        return False
    try:
        # Iterate over the View's strides.
        for vi, s in enumerate(vdesc.strides):
            # All of the View's strides must exist in the Array's strides.
            # Otherwise, it is not a slice but a reintepretation.
            ai = adesc.strides.index(s)
            # If the View's length is not clearly less or equal than
            # the Array's corresponding length, then we cannot confirm that
            # the View is a slice.
            if (vdesc.shape[vi] <= adesc.shape[ai]) == True:
                continue
            else:
                return False
    except ValueError:  # list.index throws ValueError if a stride is not found
        return False

    return True


def _sliced_dims(adesc: data.Array, vdesc: data.View) -> list[int]:
    """Returns the Array dimensions viewed by a slice-View.
    NOTE: This method assumes that `_is_slice(adesc, vdesc) == True`.
    """
    return [adesc.strides.index(s) for s in vdesc.strides]


class RedundantReadSlice(pm.SingleStateTransformation):
    """Detects patterns of the form Array -> View(Array) and removes
    the View if it is a slice."""

    in_array = pm.PatternNode(nodes.AccessNode)
    out_array = pm.PatternNode(nodes.AccessNode)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.in_array, cls.out_array)]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        in_array = self.in_array
        out_array = self.out_array

        in_desc = in_array.desc(sdfg)
        out_desc = out_array.desc(sdfg)

        # Make sure that both arrays are using the same storage location.
        if in_desc.storage != out_desc.storage:
            return False

        # The match must be Array -> View
        if not (isinstance(in_desc, data.Array) and not isinstance(in_desc, data.View)):
            return False
        if not isinstance(out_desc, data.View):
            return False

        # Ensure in degree is one (only one source, which is in_array)
        if graph.in_degree(out_array) != 1:
            return False

        # The match must be Array -> View(Array), i.e.,
        # the View must point to the Array. Find the true out_desc.
        true_out_array = sdutil.get_last_view_node(graph, out_array)
        if not true_out_array:
            return False
        if true_out_array is not in_array:
            return False

        # Ensure that the View is a slice of the Array.
        if not _is_slice(in_desc, out_desc):
            return False

        # Get edge e1 and extract subsets for the Array and View
        e = graph.edges_between(in_array, out_array)[0]
        a_subset = e.data.get_src_subset(e, graph)
        v_subset = e.data.get_dst_subset(e, graph)

        # Make sure the memlet covers the removed View.
        # NOTE: Since we assume that the View is a slice of the Array, the
        # following must hold (after removing unit-sized dimensions):
        # a_subset.size() == v_subset.size() == out_desc.shape
        if not (a_subset and v_subset):
            return False
        out_shape = squeezed_shape(out_desc.shape)
        for subset in (a_subset, v_subset):
            tmp = copy.deepcopy(subset)
            tmp.squeeze()
            if not _subset_has_shape(tmp, out_shape):
                return False

        if not permissive:
            # Ensure the view is not an input to a library node, where it may change the behavior, and similarly is not
            # being used to change the strides for a nested SDFG.
            for e in graph.out_edges(out_array):
                for sink in graph.memlet_tree(e).leaves():
                    sink_node = sink.dst
                    sink_conn = sink.dst_conn
                    if isinstance(sink_node, nodes.LibraryNode):
                        return False
                    if isinstance(sink_node, nodes.NestedSDFG):
                        if sink_conn in sink_node.sdfg.arrays and isinstance(out_desc, data.ArrayView):
                            ndesc = sink_node.sdfg.arrays[sink_conn]
                            if ndesc.strides != out_desc.strides or ndesc.dtype != out_desc.dtype:
                                return False
                            if _connector_describes_view(ndesc, out_desc, in_desc, sink_node.symbol_mapping):
                                return False

        return True

    def apply(self, graph, sdfg):
        in_array = self.in_array
        out_array = self.out_array
        in_desc = sdfg.arrays[in_array.data]
        out_desc = sdfg.arrays[out_array.data]

        # We assume the following pattern: A -- e1 --> V(A) -- e2 --> others

        # Get edge e1 and extract subsets for the Array and View
        e1 = graph.edges_between(in_array, out_array)[0]
        # a_subset, v1_subset = _validate_subsets(e1, sdfg.arrays)
        a_subset = e1.data.get_src_subset(e1, graph)
        v1_subset = e1.data.get_dst_subset(e1, graph)

        # Split the dimensions of A to sliced and non-viewed
        sliced_dims = _sliced_dims(in_desc, out_desc)
        nviewed_dims = [i for i in range(len(in_desc.shape) - 1, -1, -1) if i not in sliced_dims]
        aset, popped = pop_dims(a_subset, nviewed_dims)

        # Iterate over the e2 edges and traverse the memlet tree; an ordering edge writes nothing, so it takes no WCR
        order_read_guards(graph, out_array)
        for e2 in graph.out_edges(out_array):
            path = graph.memlet_tree(e2)
            wcr = e1.data.wcr
            wcr_nonatomic = e1.data.wcr_nonatomic
            for e3 in path:
                if e3.data.is_empty():
                    continue  # ordering edge: nothing to rewrite; 2-c re-attaches it
                # Extract subsets for view V and others
                v3_subset, other_subset = _validate_subsets(e3, sdfg.arrays, src_name=out_array.data)
                # Modify memlet to match array A. Example:
                # A -- (0, a:b)/(c:c+b) --> V -- (c+d)/None --> others
                # A -- (0, a+d)/None --> others
                e3.data.data = in_array.data
                e3.data._is_data_src = True
                # (c+d) - (c:c+b) = (d)
                v3_subset.offset(v1_subset, negative=True)
                # (0, a:b)(d) = (0, a+d) (or offset for indices)

                vset = v3_subset

                e3.data.src_subset = compose_and_push_back(aset, vset, nviewed_dims, popped)
                # NOTE: This fixes the following case:
                # A ----> A[subset] ----> ... -----> Tasklet
                # Tasklet is not data, so it doesn't have an other subset.
                if isinstance(e3.dst, nodes.AccessNode):
                    e3.data.dst_subset = other_subset
                else:
                    e3.data.dst_subset = None
                wcr = wcr or e3.data.wcr
                wcr_nonatomic = wcr_nonatomic or e3.data.wcr_nonatomic
                e3.data.wcr = wcr
                e3.data.wcr_nonatomic = wcr_nonatomic

            # Remove edge and add new one
            graph.remove_edge(e2)
            if not e2.data.is_empty():
                e2.data.wcr = wcr
                e2.data.wcr_nonatomic = wcr_nonatomic
            graph.add_edge(in_array, e2.src_conn, e2.dst, e2.dst_conn, e2.data)

        # Finally, remove out_array node
        graph.remove_node(out_array)
        if out_array.data in sdfg.arrays:
            try:
                sdfg.remove_data(out_array.data)
            except ValueError:  # Already in use (e.g., with Views)
                pass


class RedundantWriteSlice(pm.SingleStateTransformation):
    """Detects patterns of the form View(Array) -> Array and removes
    the View if it is a slice."""

    in_array = pm.PatternNode(nodes.AccessNode)
    out_array = pm.PatternNode(nodes.AccessNode)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.in_array, cls.out_array)]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        in_array = self.in_array
        out_array = self.out_array

        in_desc = in_array.desc(sdfg)
        out_desc = out_array.desc(sdfg)

        # Make sure that both arrays are using the same storage location.
        if in_desc.storage != out_desc.storage:
            return False

        # The match must be View -> Array
        if not (isinstance(out_desc, data.Array) and not isinstance(out_desc, data.View)):
            return False
        if not isinstance(in_desc, data.View):
            return False

        # Ensure out degree is one (only one target, which is out_array)
        if graph.out_degree(in_array) != 1:
            return False

        # The match must be View(Array) -> Array , i.e.,
        # the View must point to the Array. Find the true in_desc.
        true_in_array = sdutil.get_last_view_node(graph, in_array)
        if not true_in_array:
            return False
        if true_in_array is not out_array:
            return False

        # If the View receives data from a reduction, fail.
        from dace.libraries.standard import Reduce

        for e in graph.in_edges(in_array):
            if isinstance(e.src, Reduce):
                return False

        # Ensure that the View is a slice of the Array.
        if not _is_slice(out_desc, in_desc):
            return False

        # Get edge e1 and extract subsets for the Array and View
        e = graph.edges_between(in_array, out_array)[0]
        v_subset = e.data.get_src_subset(e, graph)
        a_subset = e.data.get_dst_subset(e, graph)

        # Make sure the memlet covers the removed View.
        # NOTE: Since we assume that the View is a slice of the Array, the
        # following must hold:
        # a_subset.size() == v_subset.size() == in_desc.shape
        if not (a_subset and v_subset):
            return False
        in_shape = squeezed_shape(in_desc.shape)
        for subset in (a_subset, v_subset):
            tmp = copy.deepcopy(subset)
            tmp.squeeze()
            if not _subset_has_shape(tmp, in_shape):
                return False

        if not permissive:
            # Ensure the view is not an output from a library node, where it may change the behavior, and similarly is
            # not being used to change the strides for a nested SDFG.
            for e in graph.in_edges(in_array):
                for source in graph.memlet_tree(e).leaves():
                    source_node = source.src
                    source_conn = source.src_conn
                    if isinstance(source_node, nodes.LibraryNode):
                        return False
                    if isinstance(source_node, nodes.NestedSDFG):
                        if source_conn in source_node.sdfg.arrays and isinstance(in_desc, data.ArrayView):
                            ndesc = source_node.sdfg.arrays[source_conn]
                            if ndesc.strides != in_desc.strides or ndesc.dtype != in_desc.dtype:
                                return False
                            if _connector_describes_view(ndesc, in_desc, out_desc, source_node.symbol_mapping):
                                return False

        return True

    def apply(self, graph, sdfg):
        in_array = self.in_array
        out_array = self.out_array
        in_desc = sdfg.arrays[in_array.data]
        out_desc = sdfg.arrays[out_array.data]

        # We assume the following pattern: others -- e2 --> V(A) -- e1 --> A

        # Get edge e1 and extract subsets for the Array and View
        e1 = graph.edges_between(in_array, out_array)[0]
        v1_subset = e1.data.get_src_subset(e1, graph)
        a_subset = e1.data.get_dst_subset(e1, graph)

        # Split the dimensions of A to sliced and non-viewed
        sliced_dims = _sliced_dims(out_desc, in_desc)
        nviewed_dims = [i for i in range(len(out_desc.shape) - 1, -1, -1) if i not in sliced_dims]
        aset, popped = pop_dims(a_subset, nviewed_dims)

        # Iterate over the e2 edges and traverse the memlet tree; an ordering edge writes nothing, so it takes no WCR
        order_write_guards(graph, in_array)
        for e2 in graph.in_edges(in_array):
            path = graph.memlet_tree(e2)
            wcr = e1.data.wcr
            wcr_nonatomic = e1.data.wcr_nonatomic
            for e3 in path:
                if e3.data.is_empty():
                    continue  # ordering edge: nothing to rewrite; 2-c re-attaches it
                # Extract subsets for view V and others
                other_subset, v3_subset = _validate_subsets(e3, sdfg.arrays, dst_name=in_array.data)
                # Modify memlet to match array A.
                e3.data.data = out_array.data
                e3.data._is_data_src = False
                v3_subset.offset(v1_subset, negative=True)

                vset = v3_subset

                e3.data.dst_subset = compose_and_push_back(aset, vset, nviewed_dims, popped)
                # NOTE: This fixes the following case:
                # Tasklet ----> A[subset] ----> ... -----> A
                # Tasklet is not data, so it doesn't have an other subset.
                if isinstance(e3.src, nodes.AccessNode):
                    e3.data.src_subset = other_subset
                else:
                    e3.data.src_subset = None
                wcr = wcr or e3.data.wcr
                wcr_nonatomic = wcr_nonatomic or e3.data.wcr_nonatomic
                e3.data.wcr = wcr
                e3.data.wcr_nonatomic = wcr_nonatomic

            # Remove edge and add new one
            graph.remove_edge(e2)
            if not e2.data.is_empty():
                e2.data.wcr = wcr
                e2.data.wcr_nonatomic = wcr_nonatomic
            graph.add_edge(e2.src, e2.src_conn, out_array, e2.dst_conn, e2.data)

        # Finally, remove in_array node
        graph.remove_node(in_array)
        if in_array.data in sdfg.arrays:
            try:
                sdfg.remove_data(in_array.data)
            except ValueError:  # Already in use (e.g., with Views)
                pass


def _is_identity_view(view_desc: data.Data, viewed_desc: data.Data, subset: subsets.Subset) -> bool:
    """
    Says whether a view is the container it views: all of it, laid out the same way.

    Removing such a view only renames the data its memlets refer to. Their subsets stay as they are, so every node
    they reach -- a library node included -- receives exactly what it did before.

    :param view_desc: The descriptor of the view.
    :param viewed_desc: The descriptor of the container it views.
    :param subset: The part of the container the view covers.
    :return: True if the view and the container are interchangeable.
    """
    if not isinstance(view_desc, data.Array) or not isinstance(viewed_desc, data.Array):
        return False
    if view_desc.dtype != viewed_desc.dtype or len(view_desc.shape) != len(viewed_desc.shape):
        return False
    if not same_extent(
        (*view_desc.shape, *view_desc.strides, *view_desc.offset),
        (*viewed_desc.shape, *viewed_desc.strides, *viewed_desc.offset),
    ):
        return False
    return same_extent(subset, subsets.Range.from_array(viewed_desc))


class RemoveSliceView(pm.SingleStateTransformation):
    """Removes views which can be represented by slicing (e.g., A[i, :, j, None])."""

    view = pm.PatternNode(nodes.AccessNode)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.view)]

    def can_be_applied(self, state: SDFGState, _: int, sdfg: SDFG, permissive=False):
        desc = self.view.desc(sdfg)

        # Ensure view
        if not isinstance(desc, data.View):
            return False
        if isinstance(desc, data.StructureView):
            return False

        # Get viewed node and non-viewed edges
        view_edge = sdutil.get_view_edge(state, self.view)
        if view_edge is None:
            return False

        # Gather metadata
        viewed: nodes.AccessNode
        non_view_edges: list[graph.MultiConnectorEdge[mm.Memlet]]
        is_src: bool
        if view_edge.dst is self.view:
            viewed = state.memlet_path(view_edge)[0].src
            non_view_edges = state.out_edges(self.view)
            subset = view_edge.data.get_src_subset(view_edge, state)
            is_src = True
        else:
            viewed = state.memlet_path(view_edge)[-1].dst
            non_view_edges = state.in_edges(self.view)
            subset = view_edge.data.get_dst_subset(view_edge, state)
            is_src = False

        if subset is None:
            # `subset = None` means the entire viewed data container is used
            subset = subsets.Range.from_array(viewed.desc(sdfg))

        ########################################################
        # Syntactic feasibility: ensure memlets reach managable node types (access nodes, tasklets, nested SDFGs if
        # strides match) rather than library nodes, which may behave in a custom manner based on the memlet shape.
        # A view that is the whole container leaves the memlets' shapes as they are, and library nodes with them.
        if not permissive:
            identity = _is_identity_view(desc, viewed.desc(sdfg), subset)
            for e in non_view_edges:
                for sink in state.memlet_tree(e).leaves():
                    sink_node = sink.dst if is_src else sink.src
                    sink_conn = sink.dst_conn if is_src else sink.src_conn
                    if isinstance(sink_node, nodes.LibraryNode) and not identity:
                        return False
                    if isinstance(sink_node, nodes.NestedSDFG):
                        if sink_conn in sink_node.sdfg.arrays:
                            ndesc = sink_node.sdfg.arrays[sink_conn]
                            if ndesc.strides != desc.strides or ndesc.dtype != desc.dtype:
                                return False
                            if _connector_describes_view(ndesc, desc, viewed.desc(sdfg), sink_node.symbol_mapping):
                                return False

        ########################################################
        # Semantic feasibility: ensure memlets can be safely collapsed/modified to match the original access node.

        # If descriptor type changed, bail
        vdesc = viewed.desc(sdfg)
        if vdesc.dtype != desc.dtype:
            return False

        if sdutil.map_view_to_array(desc, vdesc, subset) is None:
            return False

        # Ordering edges on the untouched side are re-attached to whatever replaces the view;
        # with no data edge there is nothing to attach them to.
        ordering = state.in_edges(self.view) if is_src else state.out_edges(self.view)
        if any(e.data.is_empty() for e in ordering) and not non_view_edges:
            return False

        return True

    def apply(self, state: SDFGState, sdfg: SDFG):
        desc = self.view.desc(sdfg)

        # Get viewed node and non-viewed edges
        view_edge = sdutil.get_view_edge(state, self.view)

        # Gather metadata
        viewed: nodes.AccessNode
        non_view_edges: list[graph.MultiConnectorEdge[mm.Memlet]]
        subset: subsets.Range
        is_src: bool
        if view_edge.dst is self.view:
            viewed = state.memlet_path(view_edge)[0].src
            non_view_edges = state.out_edges(self.view)
            subset = view_edge.data.get_src_subset(view_edge, state)
            is_src = True
        else:
            viewed = state.memlet_path(view_edge)[-1].dst
            non_view_edges = state.in_edges(self.view)
            subset = view_edge.data.get_dst_subset(view_edge, state)
            is_src = False

        if subset is None:
            # `subset = None` means the entire viewed data container is used
            subset = subsets.Range.from_array(viewed.desc(sdfg))

        mapping, unsqueezed, squeezed = sdutil.map_view_to_array(desc, viewed.desc(sdfg), subset)

        # The view's readers (writers) access the viewed container directly once it is gone: an ordering edge on the
        # rewired side orders them, not the viewed node
        if is_src:
            order_read_guards(state, self.view)
            non_view_edges = state.out_edges(self.view)
        else:
            order_write_guards(state, self.view)
            non_view_edges = state.in_edges(self.view)

        # The rewiring below only touches one side of the view, so an ordering edge on the other
        # side would die with the node; it is re-attached to what takes the view's place.
        replacements = [e.dst for e in non_view_edges] if is_src else [e.src for e in non_view_edges]
        ordering_edges = [
            e for e in (state.in_edges(self.view) if is_src else state.out_edges(self.view)) if e.data.is_empty()
        ]

        # Update edges
        for edge in non_view_edges:
            # Update all memlets in tree
            for e in state.memlet_tree(edge):
                if e.data.is_empty():
                    # Empty memlets carry no data -- they exist only for node/scope
                    # ordering. Filling in a subset here would turn a legal empty
                    # ordering edge into a malformed one (subset stays None while
                    # other_subset gets set).
                    continue
                if e.data.data == self.view.data:
                    e.data.data = viewed.data

                    # Update subsets with instructions as follows:
                    #   * Dimensions in mapping are offset by view subset, size is taken from view subset
                    #   * Unsqueezed dimensions are ignored (should always be 0)
                    #   * Squeezed dimensions remain as they were in original subset
                    if e.data.subset is not None:
                        e.data.subset = sdutil.compose_view_subset(mapping, subset, e.data.subset)
                    elif subset is not None:
                        # Fill in the subset from the original memlet
                        e.data.subset = copy.deepcopy(subset)

                elif e.data.other_subset is not None:
                    e.data.other_subset = sdutil.compose_view_subset(mapping, subset, e.data.other_subset)
                elif subset is not None:
                    # Fill in the subset from the original memlet
                    e.data.other_subset = copy.deepcopy(subset)

                # NOTE: It's only necessary to modify one subset of the memlet, as the space of the other differs from
                #       the view space.

            # Remove edge directly adjacent to view and reconnect
            state.remove_edge(edge)
            if is_src:
                state.add_edge(view_edge.src, view_edge.src_conn, edge.dst, edge.dst_conn, edge.data)
            else:
                state.add_edge(edge.src, edge.src_conn, view_edge.dst, view_edge.dst_conn, edge.data)

        for edge in ordering_edges:
            for replacement in replacements:
                if is_src:
                    state.add_edge(edge.src, None, replacement, None, mm.Memlet())
                else:
                    state.add_edge(replacement, None, edge.dst, None, mm.Memlet())

        # Remove view node
        state.remove_node(self.view)
        # A view nothing reads through (or writes through) held the only edge of the node on its other side, which
        # would be left isolated.
        adjacent = view_edge.src if is_src else view_edge.dst
        if isinstance(adjacent, nodes.AccessNode) and state.degree(adjacent) == 0:
            state.remove_node(adjacent)


class RemoveIntermediateWrite(pm.SingleStateTransformation):
    """Moves intermediate writes insde a Map's subgraph outside the Map.

    Currently, the transformation supports only the case `WriteAccess -> MapExit`, where the edge has an empty Memlet.
    """

    write = pm.PatternNode(nodes.AccessNode)
    map_exit = pm.PatternNode(nodes.MapExit)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.write, cls.map_exit)]

    def can_be_applied(self, state: SDFGState, _: int, sdfg: SDFG, permissive=False):

        # The output edges must have empty Memlets
        edges = state.edges_between(self.write, self.map_exit)
        if any(not e.data.is_empty() for e in edges):
            return False

        # The input edges must either depend on all the Map parameters or have WCR.
        for edge in state.in_edges(self.write):
            if edge.data.wcr:
                continue
            fsymbols = [str(s) for s in edge.data.free_symbols]
            if any(p not in fsymbols for p in self.map_exit.map.params):
                return False

        return True

    def apply(self, state: SDFGState, sdfg: SDFG):

        entry_node = state.entry_node(self.map_exit)
        scope_dict = state.scope_dict()

        outer_write = state.add_access(self.write.data)
        for edge in state.in_edges(self.write):
            state.add_memlet_path(edge.src, self.map_exit, outer_write, memlet=edge.data, src_conn=edge.src_conn)
        state.remove_node(self.write)

        if scope_dict[entry_node] is not None:
            exit_node = state.exit_node(scope_dict[entry_node])
            state.add_nedge(outer_write, exit_node, mm.Memlet())
            # Clean-up edges with empty Memlets since they are not needed anymore.
            for edge in state.edges_between(self.map_exit, exit_node):
                if edge.data.is_empty():
                    state.remove_edge(edge)


def same_size(extent: Any, size: Any) -> bool:
    """Whether ``extent`` is ``size`` once simplified, or by value (:func:`same_extent`)."""
    return symbolic.simplify(extent - size) == 0 or same_extent(extent, size)


def staged_dims(source: subsets.Range, shape) -> list[int] | None:
    """The dimensions of ``source`` a copy of it into an array of ``shape`` keeps, in order; the rest are single
    indices the copy drops. ``None`` when ``source`` is not ``shape`` with single indices inserted."""
    kept = []
    for dim, (begin, end, step) in enumerate(source.ranges):
        extent = end - begin + 1
        if len(kept) < len(shape) and step == 1 and same_size(extent, shape[len(kept)]):
            kept.append(dim)
        elif not same_size(extent, 1):
            return None
    return kept if len(kept) == len(shape) else None


def into_source(source: subsets.Range, kept: list[int], subset: subsets.Range) -> subsets.Range:
    """``subset`` of a staging copy, as the same elements of the container it was copied from."""
    inner = iter(subset.ranges)
    ranges = []
    for dim, bounds in enumerate(source.ranges):
        begin = bounds[0]
        if dim in kept:
            b, e, s = next(inner)
            ranges.append((begin + b, begin + e, s))
        else:
            ranges.append((begin, begin, 1))
    return subsets.Range(ranges)


def index_into_source(source: subsets.Range, kept: list[int], indices: list[str]) -> list[str]:
    """Python subscripts of a staging copy, as subscripts of the container it was copied from."""
    inner = iter(indices)
    return [
        f"({symbolic.symstr(bounds[0])}) + ({next(inner)})" if dim in kept else symbolic.symstr(bounds[0])
        for dim, bounds in enumerate(source.ranges)
    ]


def reads_only_through_states_and_assignments(nested: nodes.NestedSDFG, connector: str) -> bool:
    """Whether ``nested`` only reads ``connector``: from tasklets in its own states, or in interstate assignments,
    never in a condition, a loop bound, a write, or a deeper nested SDFG."""
    inner = nested.sdfg
    for state in inner.states():
        for n in state.data_nodes():
            if n.data != connector:
                continue
            if state.in_degree(n) > 0:
                return False
            for e in state.out_edges(n):
                if not all(isinstance(leaf.dst, nodes.Tasklet) for leaf in state.memlet_tree(e).leaves()):
                    return False
    for e in inner.all_interstate_edges():
        if connector in e.data.condition.as_string:
            return False
    for region in inner.all_control_flow_regions():
        code = " ".join(c.as_string for c in region.get_meta_codeblocks())
        if connector in code:
            return False
    return True


class RedundantMapReadCopy(pm.SingleStateTransformation):
    """Fold a read-only staging copy made inside a map scope into its readers.

    ``for n: t = src[n, :, :].copy(); ... t[i, j] ...`` (icon_scatter's ``np.add.at`` lowering) copies a slice of
    ``src`` into a transient per map iteration only to read it. :class:`RedundantArray` and
    :class:`RedundantSecondArray` match an access-node to access-node copy; this one is fed from the map entry, and
    its readers sit in nested SDFGs that also read it in interstate assignments. Each reader is pointed at ``src``
    instead, its subsets and subscripts shifted by the slice, and the transient goes. On a GPU the copy sat in every
    thread of a block-tiled kernel, one full buffer per thread.

    Sound when the transient is written by that copy alone, its type is the source's, nothing in the state writes
    the source, and every reader is a tasklet, or a nested SDFG that only reads it (see
    :func:`reads_only_through_states_and_assignments`).
    """

    copy = pm.PatternNode(nodes.AccessNode)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.copy)]

    def staging(self, graph: SDFGState, sdfg: SDFG):
        """``(in edge, source container, source subset, kept dims)`` of a foldable copy, else ``None``."""
        node = self.copy
        desc = sdfg.arrays[node.data]
        if not desc.transient or not isinstance(desc, data.Array) or isinstance(desc, data.View):
            return None
        if sum(1 for state in sdfg.states() for n in state.data_nodes() if n.data == node.data) != 1:
            return None
        if any(node.data in e.data.free_symbols for e in sdfg.all_interstate_edges()):
            return None
        in_edges = graph.in_edges(node)
        if len(in_edges) != 1 or not isinstance(in_edges[0].src, nodes.MapEntry):
            return None
        edge = in_edges[0]
        memlet = edge.data
        if memlet.data is None or memlet.wcr is not None or memlet.dynamic:
            return None
        root = graph.memlet_path(edge)[0].src
        if not isinstance(root, nodes.AccessNode) or root.data == node.data:
            return None
        source_desc = sdfg.arrays[root.data]
        if source_desc.dtype != desc.dtype or isinstance(source_desc, data.View):
            return None
        # Which side names the copy is not recorded until a memlet round-trips, so read it off the data name.
        source, written = (
            (memlet.other_subset, memlet.subset) if memlet.data == node.data else (memlet.subset, memlet.other_subset)
        )
        if source is None or (written is not None and not same_extent(written, subsets.Range.from_array(desc))):
            return None
        kept = staged_dims(source, desc.shape)
        if kept is None:
            return None
        if any(n.data == root.data and is_written(graph, n) for n in graph.data_nodes()):
            return None
        # An ordering edge reads nothing: ``apply`` keeps it from the entry, whatever it orders
        for out_edge in (e for e in graph.out_edges(node) if not e.data.is_empty()):
            for leaf in graph.memlet_tree(out_edge).leaves():
                if isinstance(leaf.dst, nodes.NestedSDFG):
                    if not reads_only_through_states_and_assignments(leaf.dst, leaf.dst_conn):
                        return None
                elif not isinstance(leaf.dst, nodes.Tasklet):
                    return None
        return edge, root.data, source, kept

    def can_be_applied(self, graph: SDFGState, expr_index, sdfg, permissive=False):
        return self.staging(graph, sdfg) is not None

    def apply(self, graph: SDFGState, sdfg: SDFG):
        node = self.copy
        edge, name, source, kept = self.staging(graph, sdfg)
        for out_edge in list(graph.out_edges(node)):
            if out_edge.data.is_empty():
                # An ordering edge orders nothing behind the copy that the entry does not: keep it from there.
                graph.add_order(edge.src, out_edge.dst)
                graph.remove_edge(out_edge)
                continue
            tree = graph.memlet_tree(out_edge)
            edges = [child.edge for child in tree.traverse_children(include_self=True)]
            leaves = list(tree.leaves())
            for e in edges:
                e.data.data = name
                e.data.subset = into_source(source, kept, e.data.subset)
            graph.add_edge(edge.src, edge.src_conn, out_edge.dst, out_edge.dst_conn, out_edge.data)
            graph.remove_edge(out_edge)
            for leaf in leaves:
                if isinstance(leaf.dst, nodes.NestedSDFG):
                    rebind_nested(sdfg, leaf.dst, leaf.dst_conn, name, source, kept)
        graph.remove_edge(edge)
        graph.remove_node(node)
        sdfg.remove_data(node.data, validate=False)


def rebind_nested(sdfg: SDFG, nested: nodes.NestedSDFG, connector: str, name: str, source, kept) -> None:
    """Rebind ``connector`` of ``nested`` to the whole of ``name`` and shift every inner access by the slice."""
    import ast

    inner = nested.sdfg
    inner.arrays[connector] = copy.deepcopy(sdfg.arrays[name])
    inner.arrays[connector].transient = False
    needed = set(map(str, source.free_symbols)) | {str(sym) for sym in inner.arrays[connector].free_symbols}
    for symbol in sorted(needed):
        if symbol not in nested.symbol_mapping:
            nested.symbol_mapping[symbol] = symbolic.pystr_to_symbolic(symbol)
            if symbol not in inner.symbols:
                inner.add_symbol(symbol, sdfg.symbols.get(symbol, dtypes.int64))
    for state in inner.states():
        for e in state.edges():
            if e.data.data == connector:
                e.data.subset = into_source(source, kept, e.data.subset)

    class Shift(ast.NodeTransformer):
        def visit_Subscript(self, node):
            self.generic_visit(node)
            if isinstance(node.value, ast.Name) and node.value.id == connector:
                elts = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
                shifted = index_into_source(source, kept, [ast.unparse(x) for x in elts])
                node.slice = ast.parse(", ".join(shifted), mode="eval").body
            return node

    for e in inner.all_interstate_edges():
        for key, value in list(e.data.assignments.items()):
            if connector in value:
                e.data.assignments[key] = ast.unparse(Shift().visit(ast.parse(value, mode="eval")))
