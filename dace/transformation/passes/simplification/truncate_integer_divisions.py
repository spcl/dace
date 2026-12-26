# Copyright 2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``/`` between two integers in control flow: the generated code truncates, so the program says so."""

from typing import Any

from dace import SDFG, dtypes
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.sdfg.type_inference import truncated_code
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation


def truncated_block(code: CodeBlock | None, sdfg: SDFG) -> CodeBlock | None:
    """``code`` with its integer ``/`` spelled as truncation, ``None`` where there is nothing to respell."""
    if code is None or code.language != dtypes.Language.Python:
        return None
    text = code.as_string
    rewritten = truncated_code(text, sdfg)
    return None if rewritten == text else CodeBlock(rewritten)


def truncate_divisions(sdfg: SDFG) -> int:
    """Respell the integer ``/`` of every condition, assignment and loop header in ``sdfg`` (not nested SDFGs).

    :returns: the number of places rewritten.
    """
    count = 0
    for edge in sdfg.all_interstate_edges():
        for name, value in edge.data.assignments.items():
            rewritten = truncated_code(value, sdfg)
            if rewritten != value:
                edge.data.assignments[name] = rewritten
                count += 1
        condition = truncated_block(edge.data.condition, sdfg)
        if condition is not None:
            edge.data.condition = condition
            count += 1
    for block in sdfg.all_control_flow_blocks():
        if isinstance(block, ConditionalBlock):
            for i, (condition, branch) in enumerate(block.branches):
                rewritten = truncated_block(condition, sdfg)
                if rewritten is not None:
                    block.branches[i] = (rewritten, branch)
                    count += 1
        elif isinstance(block, LoopRegion):
            condition = truncated_block(block.loop_condition, sdfg)
            if condition is not None:
                block.loop_condition = condition
                count += 1
            init = truncated_block(block.init_statement, sdfg)
            if init is not None:
                block.init_statement = init
                count += 1
            update = truncated_block(block.update_statement, sdfg)
            if update is not None:
                block.update_statement = update
                count += 1
    return count


@transformation.explicit_cf_compatible
class TruncateIntegerDivisions(ppl.Pass):
    """Spells the ``/`` between integers of conditions, assignments and loop headers as C's truncation, before a pass
    reads them as symbolic expressions, in which ``/`` is exact."""

    CATEGORY: str = "Simplification"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.InterstateEdges | ppl.Modifies.CFG

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.InterstateEdges | ppl.Modifies.CFG))

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        return sum(truncate_divisions(sub) for sub in sdfg.all_sdfgs_recursive()) or None
