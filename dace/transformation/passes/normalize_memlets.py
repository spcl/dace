# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Pass that ensures that memlets between two access nodes are normalized."""

import copy
from typing import Any

from dace import SDFG, SDFGState, data, nodes, subsets, symbolic
from dace.memlet import Memlet
from dace.sdfg.graph import MultiConnectorEdge
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.insert_explicit_copies import _derive_matching_dst_subset, is_byte_copy


def _moved_shape(subset: subsets.Subset) -> list[symbolic.SymbolicType]:
    return [size for size in subset.size() if size != 1]


def _omitted_region(memlet: Memlet, desc: data.Data, lifted: bool, outside_scope: bool) -> subsets.Subset | None:
    """The region of ``desc`` that ``memlet`` accesses but omits, or None if it is ambiguous.

    :param lifted: Whether ``InsertExplicitCopies`` generates the copy, which decides how the region is read.
    :param outside_scope: Whether ``desc`` is outside the scope that the memlet is in.
    """
    if not lifted:
        sizes = memlet.subset.size()
        if len(sizes) != len(desc.shape) or any(size == 1 for size in (*sizes, *desc.shape)):
            return None
        return subsets.Range([(0, size - 1, 1) for size in sizes])
    region = _derive_matching_dst_subset(memlet.subset, desc)
    if outside_scope:
        sizes = symbolic.equalize_symbols(memlet.subset.num_elements(), region.num_elements())
        if symbolic.equal(*sizes) is not True:
            region = memlet.subset
    return region if region.dims() == len(desc.shape) else None


def _other_region(memlet: Memlet, named: data.Data, other: data.Data, outside_scope: bool) -> subsets.Subset | None:
    """The region of ``other``, the end that ``memlet`` does not name, or None if the named end must not change.

    :param outside_scope: Whether ``other`` is outside the scope that the memlet is in.
    """
    lifted = memlet.wcr is None and is_byte_copy(named, other)
    region = memlet.other_subset or _omitted_region(memlet, other, lifted, outside_scope)
    # The generated code of a copy that is not lifted and changes the shape depends on the end the memlet names
    if region is not None and not lifted and _moved_shape(memlet.subset) != _moved_shape(region):
        return None
    return region


def _has_normal_form(sdfg: SDFG, memlet: Memlet, src: nodes.Node, dst: nodes.Node) -> bool:
    # An access policy describes the end that the memlet names, so it cannot move to the other end
    if memlet.is_empty() or memlet.subset is None or not memlet.access_policy.is_default:
        return False
    if not isinstance(src, nodes.AccessNode) or not isinstance(dst, nodes.AccessNode):
        return False
    if memlet.data not in (src.data, dst.data):
        return False
    unsupported = (data.View, data.Reference, data.Stream, data.Structure)
    return not any(isinstance(node.desc(sdfg), unsupported) for node in (src, dst))


def normalize_memlet(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> bool:
    """Ensures that a memlet is normalized, see ``NormalizeMemlets`` for the normal form.

    :param state: The state that contains the edge.
    :param edge: The edge of the memlet to modify in-place.
    :return: Whether the memlet changed.
    """
    memlet = edge.data
    path = state.memlet_path(edge)
    src, dst = path[0].src, path[-1].dst
    if not _has_normal_form(state.sdfg, memlet, src, dst):
        return False

    same_container = src.data == dst.data
    names_dst = memlet._is_data_src is False if same_container else memlet.data == dst.data
    should_name_dst = isinstance(path[-1].src, nodes.ExitNode)
    misnamed = names_dst != should_name_dst
    crosses_scope = len(path) > 1
    passes_through = same_container and crosses_scope and memlet.wcr is None
    named, other = (dst, src) if names_dst else (src, dst)
    subset, other_subset = memlet.subset, memlet.other_subset

    if edge is not (path[0] if should_name_dst else path[-1]):
        # Outside the innermost scope, a memlet only summarizes the region of the outer container
        if misnamed:
            subset = other_subset or subsets.Range.from_array(other.desc(state.sdfg))
        other_subset = None
    elif other_subset is not None or misnamed or not passes_through:
        outside_scope = misnamed and crosses_scope
        other_subset = _other_region(memlet, named.desc(state.sdfg), other.desc(state.sdfg), outside_scope)
        if other_subset is None:
            return False
        if misnamed:
            subset, other_subset = other_subset, subset
        if passes_through and subset == other_subset:
            other_subset = None

    if not misnamed and subset == memlet.subset and other_subset == memlet.other_subset:
        return False
    memlet.data = dst.data if should_name_dst else src.data
    memlet.subset = copy.deepcopy(subset)
    memlet.other_subset = copy.deepcopy(other_subset)
    memlet._is_data_src = not should_name_dst
    memlet.try_initialize(state.sdfg, state, edge)
    return True


@transformation.explicit_cf_compatible
class NormalizeMemlets(ppl.Pass):
    """Ensures that memlets between two access nodes are normalized:

    ======================== ======== =============== ==========================================
    Path                     ``data`` ``subset``      ``other_subset``
    ======================== ======== =============== ==========================================
    ``A -> B``               ``A``    region of ``A`` region of ``B``
    ``A -> MapEntry -> loc`` ``A``    region of ``A`` region of ``loc``, only on the inner edge
    ``loc -> MapExit -> C``  ``C``    region of ``C`` region of ``loc``, only on the inner edge
    ``A -> MapEntry -> A``   ``A``    region of ``A`` none if nothing moves
    ======================== ======== =============== ==========================================

    Memlets of views, references, streams and structures, memlets with an access policy, and memlets whose meaning
    depends on the end they name stay unchanged.
    """

    CATEGORY: str = "Simplification"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.Memlets | ppl.Modifies.Nodes | ppl.Modifies.Edges))

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Normalize the memlets of ``sdfg`` and its nested SDFGs.

        :param sdfg: The SDFG to modify in-place.
        :param pipeline_results: Results of previously applied passes (unused).
        :return: The number of modified memlets, or None if there are none.
        """
        modified = sum(
            normalize_memlet(state, edge)
            for nested in sdfg.all_sdfgs_recursive()
            for state in nested.states()
            for edge in state.edges()
        )
        return modified or None
