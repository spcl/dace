# Copyright 2019-2027 ETH Zurich and the DaCe authors. All rights reserved.
"""
A pass that leaves a program with as few states as its order of reads and writes allows.
"""

from dataclasses import dataclass
from typing import Any

from dace import SDFG, properties
from dace.transformation import pass_pipeline as ppl
from dace.transformation.refusal import Refusal
from dace.transformation.safe import states


@dataclass(unsafe_hash=True)
@properties.make_properties
class MinimizeStates(ppl.TransactionalPass):
    """
    Runs every computation of an SDFG (and all sub-SDFGs) in the earliest state that it can run in, and removes the
    states that are left without nodes.

    Within a sequence of states that follow each other unconditionally, this leaves the fewest states that keep
    every pair of conflicting uses of a container in their order. The pass only makes safe changes
    (:func:`~dace.transformation.safe.states.minimize_states`): a computation that is not known to be movable
    stays where it is.
    """

    CATEGORY: str = "Simplification"

    certified = True

    dissolve_regions = properties.Property(
        dtype=bool,
        default=False,
        category="Applicability",
        desc="Whether to first dissolve the regions that only group a sequence of blocks (plain regions, named "
        "regions and the regions of function calls), so that the states inside of them and around them can become "
        "one. What such a region says (its label, the arguments of the call) is lost.",
    )

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.CFG | ppl.Modifies.Nodes | ppl.Modifies.Memlets))

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.Nodes | ppl.Modifies.Memlets

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        """
        Minimizes the number of states of an SDFG (and all sub-SDFGs).

        :param sdfg: The SDFG to transform.
        :return: The number of states that were removed, or None if no computation moved.
        """
        removed = 0
        changed = False
        for nested in list(sdfg.all_sdfgs_recursive()):
            if self.dissolve_regions:
                for region in list(nested.all_control_flow_regions()):
                    if region is not nested and not isinstance(states.dissolve_region(region), Refusal):
                        changed = True
            sizes = {state: state.number_of_nodes() for state in nested.states()}
            for region in list(nested.all_control_flow_regions()):
                removed += states.minimize_states(region)
            changed = changed or sizes != {state: state.number_of_nodes() for state in nested.states()}
        return removed if changed else None

    def report(self, pass_retval: int) -> str:
        return f"Removed {pass_retval} states."
