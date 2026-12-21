# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Inline scalar compile-time constants as literals where the type is stable."""

import math
from typing import Any

import numpy as np

from dace import SDFG, data, dtypes
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.promote_constant_transients import (
    is_candidate,
    literal_written,
    pointer_read,
    scalar_constants,
    symbolic_reads,
)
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


def literal_scalars(sdfg: SDFG) -> dict[str, str]:
    """The transient scalars control flow of ``sdfg`` reads whose every write stores one and the same literal."""
    headers = {region.loop_variable for region in sdfg.all_control_flow_regions() if isinstance(region, LoopRegion)}
    names = {
        name
        for name in symbolic_reads(sdfg) - headers
        if isinstance(sdfg.arrays[name], data.Scalar) and is_candidate(sdfg.arrays[name])
    }
    if not names:
        return {}
    constants = scalar_constants(sdfg)
    values: dict[str, set[Any]] = {}
    for state in sdfg.states():
        for node in state.data_nodes():
            if node.data not in names:
                continue
            for edge in state.all_edges(node):
                other = edge.src if edge.dst is node else edge.dst
                aliased = isinstance(other, nodes.AccessNode) and isinstance(
                    other.desc(sdfg), (data.View, data.Reference)
                )
                if aliased or (edge.src is node and pointer_read(edge)):
                    values.setdefault(node.data, set()).add(None)
                elif edge.dst is node and not edge.data.is_empty():
                    values.setdefault(node.data, set()).add(literal_written(state, edge, constants))
    found: dict[str, str] = {}
    for name in sorted(values):
        if len(values[name]) != 1 or None in values[name]:
            continue
        (value,) = values[name]
        dtype = sdfg.arrays[name].dtype
        if isinstance(value, complex) or dtype.type(value) != value:
            continue
        literal = str(bool(value)) if dtype == dtypes.bool_ else scalar_literal(value, dtype)
        if literal is not None:
            found[name] = literal
    return found


def inline_in_control_flow(sdfg: SDFG, literals: dict[str, str]) -> None:
    """Write ``literals`` for their names in the interstate edges, branch conditions and loop headers of ``sdfg``."""
    for edge in sdfg.all_interstate_edges():
        edge.data.replace_dict(literals, replace_keys=False)
    for block in sdfg.all_control_flow_blocks():
        block.replace_meta_accesses(literals)


@explicit_cf_compatible
class InlineScalarConstants(ppl.Pass):
    """Replaces each read of an integer or ``float64`` scalar SDFG constant by its literal and drops the constant.
    Control flow reads a transient scalar that only ever holds one literal (a flag an inlined call fixes) as that
    literal too, so its guards fold; the scalar stays for its dataflow reads."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[str, str] | None:
        """:return: ``{name: literal}`` of the root's inlined constants and of the scalars control flow reads as
        literals, or ``None`` if there were none."""
        scalars: dict[str, str] = {}
        for sd in sdfg.all_sdfgs_recursive():
            fixed = literal_scalars(sd)
            if fixed:
                inline_in_control_flow(sd, fixed)
                scalars |= fixed
        literals: dict[str, str] = {}
        for name, (desc, value) in list(sdfg.constants_prop.items()):
            literal = scalar_literal(value, desc.dtype)
            if literal is not None and not shadowed(sdfg, name):
                literals[name] = literal
        if not literals:
            return scalars or None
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
        return scalars | literals
