# Copyright 2019-2027 ETH Zurich and the DaCe authors. All rights reserved.
"""Implements the elimination of containers that only hold a copy, or are a view, of other data."""

from typing import Any

from dace import SDFG, SDFGState, data
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.transformation import transformation
from dace.transformation.refusal import Refusal
from dace.transformation.safe import containers as safe_containers


class CopyElimination(transformation.TransactionalSingleStateTransformation):
    """
    Eliminates one of two containers that are connected by an edge, if it only holds a copy of a region of the
    other or is a view of it: everything that used the container uses the region instead.

    This is one transformation for the cases that :class:`RedundantArray`, :class:`RedundantSecondArray`,
    :class:`RedundantReadSlice`, :class:`RedundantWriteSlice` and the transformations that remove views treat
    separately. Which of the two containers goes, and whether it was read from or written to the other, is found
    out by trying: the changes themselves are
    :func:`~dace.transformation.safe.containers.eliminate_container` and
    :func:`~dace.transformation.safe.containers.inline_view`.
    """

    certified = True

    in_array = transformation.PatternNode(nodes.AccessNode)
    out_array = transformation.PatternNode(nodes.AccessNode)

    @classmethod
    def expressions(cls) -> list[Any]:
        return [sdutil.node_path_graph(cls.in_array, cls.out_array)]

    def apply(self, graph: SDFGState, sdfg: SDFG) -> str | Refusal:
        """
        Eliminates the first of the two containers that can be eliminated.

        :param graph: The state that contains the two access nodes.
        :param sdfg: The SDFG that contains the state.
        :return: The name of the container that was eliminated, or the reason for which neither was.
        """
        refusal: Refusal | None = None
        for node in (self.in_array, self.out_array):
            descriptor = sdfg.arrays[node.data]
            if isinstance(descriptor, data.View):
                eliminated = safe_containers.inline_view(sdfg, node.data)
            elif descriptor.transient:
                eliminated = safe_containers.eliminate_container(sdfg, node.data)
            else:
                continue
            if eliminated is True:
                return node.data
            refusal = refusal or eliminated
        if refusal is None:
            return Refusal("Neither container is a transient or a view", self.in_array, self.out_array)
        return Refusal("Neither container can be eliminated", self.in_array, self.out_array, cause=refusal)
