# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Inline scalar compile-time constants as literals where the type is stable."""

import math
from typing import Any

import numpy as np

from dace import SDFG, dtypes
from dace.sdfg import nodes
from dace.transformation import pass_pipeline as ppl
from dace.transformation.transformation import explicit_cf_compatible


def scalar_literal(value: Any, dtype: dtypes.typeclass) -> str | None:
    """``value`` spelled as a literal that reads as ``dtype`` in Python, C and C++ alike, or ``None``."""
    if np.ndim(value) != 0:
        return None
    if dtype in dtypes.INTEGER_TYPES and dtype != dtypes.bool_:
        return str(int(value))
    if dtype == dtypes.float64 and math.isfinite(float(value)):
        return repr(float(value))
    return None


def shadowed(sdfg: SDFG, name: str) -> bool:
    """Whether ``sdfg`` or an SDFG nested in it names data or a symbol ``name``."""
    return any(name in sd.arrays or name in sd.symbols for sd in sdfg.all_sdfgs_recursive())


@explicit_cf_compatible
class InlineScalarConstants(ppl.Pass):
    """Replaces each read of an integer or ``float64`` scalar SDFG constant by its literal and drops the constant."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[str, str] | None:
        """:return: ``{constant: literal}`` of the root's inlined constants, or ``None`` if there were none."""
        literals: dict[str, str] = {}
        for name, (desc, value) in list(sdfg.constants_prop.items()):
            literal = scalar_literal(value, desc.dtype)
            if literal is not None and not shadowed(sdfg, name):
                literals[name] = literal
        if not literals:
            return None
        # Nested SDFGs read the root's constants by name and may carry a copy of each
        for sd in sdfg.all_sdfgs_recursive():
            for name in literals:
                sd.constants_prop.pop(name, None)
            node = sd.parent_nsdfg_node
            if node is not None:
                for name in literals:
                    node.symbol_mapping.pop(name, None)
        sdfg.replace_dict(literals, replace_keys=False)
        for node, owner in sdfg.all_nodes_recursive():
            if isinstance(node, nodes.NestedSDFG):
                node.sdfg.replace_dict(literals, replace_keys=False)
        return literals
