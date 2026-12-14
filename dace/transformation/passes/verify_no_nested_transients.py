# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Verify that no ``NestedSDFG`` declares a multi-element transient array.

Downstream users: tactics (lift-transient move check, ICON VT recipe), noise (ICON VT stage 3).

Scalars (``shape == (1,)``) are allowed as thread-local scratch. This is the invariant ``LiftTransients``
establishes, usable as a standalone check before a pass that assumes every multi-element transient is
allocated at the root.
"""

from typing import Any

from dace import SDFG
from dace.sdfg import nodes
from dace.transformation import pass_pipeline as ppl


class VerifyNoNestedTransients(ppl.Pass):
    """Raise ``ValueError`` listing every multi-element transient array declared inside a ``NestedSDFG``."""

    CATEGORY: str = "Analysis"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nothing

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> None:
        """Return ``None`` when the invariant holds, raise ``ValueError`` naming every offender otherwise."""
        offenders = find_offenders(sdfg)
        if offenders:
            details = "\n  - ".join(
                f"nested SDFG {label!r} declares transient {name!r} (shape={shape})" for label, name, shape in offenders
            )
            raise ValueError(f"VerifyNoNestedTransients failed: {len(offenders)} offender(s):\n  - {details}")


def verify_no_nested_transients(sdfg: SDFG) -> None:
    """Raise ``ValueError`` if a nested SDFG declares a multi-element transient."""
    VerifyNoNestedTransients().apply_pass(sdfg, {})


def find_offenders(sdfg: SDFG) -> list[tuple[str, str, tuple]]:
    """``(nested SDFG label, array name, shape)`` for every multi-element transient in a nested SDFG."""
    return [
        (node.label, name, tuple(desc.shape))
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.NestedSDFG)
        for name, desc in node.sdfg.arrays.items()
        if desc.transient and tuple(desc.shape) != (1,)
    ]
