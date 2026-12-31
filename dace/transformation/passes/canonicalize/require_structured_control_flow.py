# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stop canonicalization on control flow that ``ControlFlowRaising`` could not structure."""

from typing import Any

from dace import SDFG
from dace.sdfg.utils import unstructured_control_flow
from dace.transformation import pass_pipeline as ppl


class RequireStructuredControlFlow(ppl.Pass):
    """Raise unless every region of the SDFG branches through ``ConditionalBlock`` and loops through ``LoopRegion``."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nothing

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> Any | None:
        require_structured_control_flow(sdfg, "Canonicalization")
        return None


def require_structured_control_flow(sdfg: SDFG, consumer: str) -> None:
    """Raise if ``sdfg`` or an SDFG nested in it still has unstructured control flow, which ``consumer`` does not support.

    :param sdfg: The SDFG to inspect.
    :param consumer: The pass or pipeline that relies on structured control flow, named in the error.
    :raises NotImplementedError: If any block makes the control flow unstructured; the message names every one.
    """
    offending = [block.label for block in unstructured_control_flow(sdfg, recursive=True)]
    if offending:
        raise NotImplementedError(
            f"{consumer} requires structured control flow, which ControlFlowRaising could not "
            f"produce: these blocks branch through interstate edges: {offending}"
        )
