# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""One scan lift over a carried value: every loop prefix a later iteration reads becomes a scan.

A loop whose carried value is read inside the loop (each iteration needs the prefix) becomes ONE of: a `Scan` node
(associative operator, inclusive or exclusive), a `StateScan` node (finite or GF(2)-affine state), or a stream
compaction (mask, exclusive scan of the mask, guarded scatter). A counter `c = c + s(i)` is an exclusive scan of the
increments.
"""

from typing import Any

from dace import SDFG, properties
from dace.sdfg.state import LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation as xf
from dace.transformation.passes.canonicalize.idiom_recognition.carried import carried_values, classify_scan


@properties.make_properties
@xf.explicit_cf_compatible
class LiftScans(ppl.Pass):
    """Classify every loop-carried value into its scan row; the 13-S rewrites lift each row.

    No call site yet: deciding runs here, the row rewrites land in the 13-S tickets, so applying
    leaves the SDFG unchanged. The parameters mirror
    :func:`~dace.transformation.passes.canonicalize.idiom_recognition.recognize.recurrence_recognizers`.
    """

    CATEGORY: str = "Canonicalization"

    interchange_carry_with_map = properties.Property(
        dtype=bool,
        default=True,
        desc=(
            "If True, also detect the Map-wrapped carry shape (outer carry-axis "
            "``LoopRegion`` whose body holds the carry inside a Map) and lift it via "
            "loop interchange. Off in ``LoopToScan``; on here once the 13-S tickets "
            "take that member's call site."
        ),
    )

    target = properties.Property(
        dtype=str,
        default="cpu",
        choices=["cpu", "gpu"],
        desc=(
            "Target policy for the lift. Matching is target-independent; this decides "
            "only whether a match is worth taking."
        ),
    )

    def __init__(self, interchange_carry_with_map: bool = True, target: str = "cpu") -> None:
        super().__init__()
        self.interchange_carry_with_map = interchange_carry_with_map
        self.target = target

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nothing

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: ``None``: deciding only, the 13-S tickets add the rewrites."""
        for region in sdfg.all_control_flow_regions(recursive=True):
            if not isinstance(region, LoopRegion):
                continue
            for carried in carried_values(region):
                classify_scan(carried)
        return None
