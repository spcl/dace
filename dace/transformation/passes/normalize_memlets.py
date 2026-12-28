# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Pass that brings the memlets between two access nodes into one normal form."""

import copy
from typing import Any

from dace import SDFG, SDFGState, data, nodes, subsets, symbolic
from dace.memlet import Memlet
from dace.sdfg.graph import MultiConnectorEdge
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.insert_explicit_copies import InsertExplicitCopies, _derive_matching_dst_subset


def _moved_shape(subset: subsets.Subset) -> list[symbolic.SymbolicType]:
    return [size for size in subset.size() if size != 1]


def _omitted_region(memlet: Memlet, desc: data.Data, lifted: bool, outside_scope: bool) -> subsets.Subset | None:
    """The region of ``desc`` that ``memlet`` accesses but omits, or None if it is ambiguous.

    :param lifted: Whether ``InsertExplicitCopies`` generates the copy, which decides how the region is read.
    :param outside_scope: Whether ``desc`` is outside the scope that the memlet is in.
    """
    whole = subsets.Range.from_array(desc)
    same_size = symbolic.equal(*symbolic.equalize_symbols(memlet.subset.num_elements(), whole.num_elements()))
    if not lifted:
        sizes = memlet.subset.size()
        if len(sizes) != len(desc.shape) or any(size == 1 for size in (*sizes, *desc.shape)):
            return None
        return subsets.Range([(0, size - 1, 1) for size in sizes])
    if same_size is True:
        return whole
    region = memlet.subset if outside_scope else _derive_matching_dst_subset(memlet.subset, desc)
    return region if region.dims() == len(desc.shape) else None


def normalize_memlet(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> bool:
    """Brings one memlet into the form that ``NormalizeMemlets`` describes.

    :param state: The state that contains the edge.
    :param edge: The edge of the memlet to modify in-place.
    :return: Whether the memlet changed.
    """
    memlet = edge.data
    # An access policy describes the end that the memlet names, so it cannot move to the other end
    if memlet.is_empty() or memlet.subset is None or not memlet.access_policy.is_default:
        return False
    path = state.memlet_path(edge)
    src, dst = path[0].src, path[-1].dst
    if not isinstance(src, nodes.AccessNode) or not isinstance(dst, nodes.AccessNode):
        return False
    if memlet.data not in (src.data, dst.data):
        return False
    descs = (src.desc(state.sdfg), dst.desc(state.sdfg))
    if any(isinstance(desc, (data.View, data.Reference, data.Stream, data.Structure)) for desc in descs):
        return False

    name_dst = isinstance(path[-1].src, nodes.ExitNode)
    same_container = src.data == dst.data
    names_dst = memlet._is_data_src is False if same_container else memlet.data == dst.data
    misnamed = names_dst != name_dst
    subset, other_subset = memlet.subset, memlet.other_subset

    if edge is not (path[0] if name_dst else path[-1]):
        # Outside the innermost scope, a memlet only summarizes the region of the outer container
        if misnamed:
            subset = other_subset or subsets.Range.from_array(descs[name_dst])
        other_subset = None
    else:
        crosses_scope = len(path) > 1
        lifted = (
            memlet.wcr is None
            and descs[0].dtype == descs[1].dtype
            and all(desc.storage in InsertExplicitCopies._STANDARD_STORAGES for desc in descs)
        )
        passes_through = same_container and crosses_scope and memlet.wcr is None
        if other_subset is None:
            if passes_through and not misnamed:
                return False
            omitted = descs[not names_dst]
            other_subset = _omitted_region(memlet, omitted, lifted, outside_scope=misnamed and crosses_scope)
            if other_subset is None:
                return False
        # The generated code of a copy that is not lifted and changes the shape depends on the end the memlet names
        if not lifted and _moved_shape(subset) != _moved_shape(other_subset):
            return False
        if misnamed:
            subset, other_subset = other_subset, subset
        if passes_through and subset == other_subset:
            other_subset = None

    if not misnamed and subset == memlet.subset and other_subset == memlet.other_subset:
        return False
    memlet.data = dst.data if name_dst else src.data
    memlet.subset = copy.deepcopy(subset)
    memlet.other_subset = copy.deepcopy(other_subset)
    memlet._is_data_src = not name_dst
    memlet.try_initialize(state.sdfg, state, edge)
    return True


@transformation.explicit_cf_compatible
class NormalizeMemlets(ppl.Pass):
    """Makes every memlet between two access nodes describe its ends in the same way:

    ======================== ======== =============== ==========================================
    Path                     ``data`` ``subset``      ``other_subset``
    ======================== ======== =============== ==========================================
    ``A -> B``               ``A``    region of ``A`` region of ``B``
    ``A -> MapEntry -> loc`` ``A``    region of ``A`` region of ``loc``, only on the inner edge
    ``loc -> MapExit -> C``  ``C``    region of ``C`` region of ``loc``, only on the inner edge
    ``A -> MapEntry -> A``   ``A``    region of ``A`` none if nothing moves
    ======================== ======== =============== ==========================================

    That is, ``data`` names the container outside the scope, or the source if the memlet crosses no scope.

    These memlets have no normal form and stay as they are: those of views, references, streams and structures, those
    with an access policy, and those whose meaning depends on the end they name.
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
