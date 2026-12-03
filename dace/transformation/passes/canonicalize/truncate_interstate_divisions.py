# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Spell an interstate assignment's ``/`` between two integers as the truncation the generated C computes."""

import ast
from typing import Any

from dace import SDFG
from dace.frontend.python import astutils
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.scalar_to_symbol import truncate_integer_divisions


@transformation.explicit_cf_compatible
class TruncateInterstateIntegerDivisions(ppl.Pass):
    """An assignment ``nb = (n + 255) / 256`` compiles to C's truncating division, but every symbolic reader parses
    ``/`` as true division and distributes it (``n/256 + 255/256``): newdxx's block loop then ran to the fraction
    ``ngm/256 + 511/256``. Rewritten, the division reads the same in both."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.InterstateEdges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        count = 0
        for nested in sdfg.all_sdfgs_recursive():
            types = {**nested.symbols, **{name: desc.dtype for name, desc in nested.arrays.items()}}
            for edge in nested.all_interstate_edges():
                for name, value in edge.data.assignments.items():
                    if "/" not in value:
                        continue
                    rewritten = truncate_integer_divisions(value, types)
                    # Against the unparsed original: unparsing alone may respell the text
                    if rewritten != astutils.unparse(ast.parse(value, mode="eval").body):
                        edge.data.assignments[name] = rewritten
                        count += 1
        return count or None
