# Copyright 2019-2027 ETH Zurich and the DaCe authors. All rights reserved.
"""State fusion transformation"""

from dace.config import Config
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.state import ControlFlowRegion
from dace.transformation import transformation
from dace.transformation.refusal import Refusal
from dace.transformation.safe import containers as safe_containers
from dace.transformation.safe import names as safe_names
from dace.transformation.safe import states as safe_states


class StateFusion(transformation.TransactionalMultiStateTransformation):
    """
    Implements the state-fusion transformation.

    State-fusion takes two states that always run one after the other, connected through a single edge, and fuses
    them into one state: every computation of the second state moves into the first, and is ordered after the uses
    of the first state that it conflicts with. Two uses of a container conflict if one of them writes and they may
    touch a common element. If one computation cannot move, the states stay as they are.

    The changes themselves are :func:`~dace.transformation.safe.states.merge_states`, for the symbols that the
    edge between the two states assigns :func:`~dace.transformation.safe.names.move_assignment_before_state`, and
    :func:`~dace.transformation.safe.containers.merge_read_access_nodes` for the containers that the fused state
    only reads.

    :see: :class:`~dace.transformation.interstate.state_fusion_with_happens_before.StateFusionExtended` for the
          transformation that fuses more states, with checks that are not certified.
    """

    certified = True

    first_state = transformation.PatternNode(SDFGState)
    second_state = transformation.PatternNode(SDFGState)

    @staticmethod
    def annotates_memlets():
        return False

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.first_state, cls.second_state)]

    def apply(self, graph: ControlFlowRegion, sdfg: SDFG) -> SDFGState | Refusal:
        """
        Fuses the second state into the first.

        :param graph: The control flow region that contains the two states.
        :param sdfg: The SDFG that contains the region.
        :return: The fused state, or the reason for which the states are not fused.
        """
        first_state, second_state = self.first_state, self.second_state
        edges = graph.edges_between(first_state, second_state)
        if len(edges) != 1:
            return Refusal("The two states are not connected by exactly one edge", first_state, second_state)
        if Config.get_bool("frontend", "dont_fuse_callbacks"):
            for node in first_state.data_nodes() + second_state.data_nodes():
                if node.data == "__pystate":
                    return Refusal(
                        "A state contains a Python callback, and the configuration does not allow fusing callbacks",
                        node,
                    )
        for name in list(edges[0].data.assignments):
            moved = safe_names.move_assignment_before_state(edges[0], name)
            if isinstance(moved, Refusal):
                return Refusal(
                    "The edge between the states assigns a symbol that cannot be assigned before the first state",
                    name,
                    cause=moved,
                )
        merged = safe_states.merge_states(first_state, second_state)
        if isinstance(merged, Refusal):
            return merged
        # The fused state reads a container through one access node, where it only reads
        read_nodes: dict[str, nodes.AccessNode] = {}
        for node in first_state.nodes():
            if safe_containers.is_state_level_read(first_state, node):
                kept = read_nodes.setdefault(node.data, node)
                if kept is not node:
                    safe_containers.merge_read_access_nodes(first_state, kept, node)
        return first_state
