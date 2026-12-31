# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Set the allocation lifetime of transient arrays.

Downstream users: tactics (storage-lifetime move, ICON VT recipe), noise (ICON VT stage 3).

Lifetimes: ``"scope"`` (allocated per scope, DaCe's default), ``"program"`` (once per program call) and
``"persistent"`` (across calls). ``"program"`` and ``"persistent"`` allocate at program entry, so the pass
changes an array to them only when every symbol of its shape is a constant program input: a free symbol of the
root program, never assigned on an interstate edge and never a map or loop iterator. ``"scope"`` needs no
check. Setting the lifetime an array already has is refused. Every refusal comes back with its reason.
"""

import dataclasses
from collections.abc import Sequence
from typing import Any, Literal

from ordered_set import OrderedSet

from dace import SDFG, data, dtypes, symbolic
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation import pass_pipeline as ppl

LifetimeName = Literal["scope", "program", "persistent"]
LIFETIMES: dict[str, dtypes.AllocationLifetime] = {
    "scope": dtypes.AllocationLifetime.Automatic,
    "program": dtypes.AllocationLifetime.SDFG,
    "persistent": dtypes.AllocationLifetime.Persistent,
}
#: ``(label of the (nested) program that declares the array, array name)``.
ArrayRef = tuple[str, str]


@dataclasses.dataclass
class LifetimeReport:
    """Arrays whose lifetime changed, and refused arrays with the reason."""

    changed: list[ArrayRef] = dataclasses.field(default_factory=list)
    refused: dict[ArrayRef, str] = dataclasses.field(default_factory=dict)


class SetLifetime(ppl.Pass):
    """Set the lifetime of the named transient arrays, or of every transient array when none are named."""

    CATEGORY: str = "Optimization Preparation"

    def __init__(self, lifetime: LifetimeName, arrays: Sequence[str] | None = None):
        super().__init__()
        if lifetime not in LIFETIMES:
            raise ValueError(f"SetLifetime: unknown lifetime {lifetime!r}, expected one of {list(LIFETIMES)}")
        self.lifetime = lifetime
        self.arrays = arrays

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & ppl.Modifies.Descriptors)

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> LifetimeReport | None:
        """Set the lifetimes.

        :returns: the report, or ``None`` when nothing was changed or refused.
        """
        report = set_lifetime(sdfg, self.lifetime, self.arrays)
        return report if report.changed or report.refused else None


def set_lifetime(sdfg: SDFG, lifetime: LifetimeName, arrays: Sequence[str] | None = None) -> LifetimeReport:
    """Set the lifetime of transient arrays anywhere in ``sdfg`` (nested programs included).

    :param sdfg: The root program.
    :param lifetime: ``"scope"``, ``"program"`` or ``"persistent"``.
    :param arrays: Names of the arrays to change. ``None`` selects every transient array.
    :returns: the changed arrays and the refused arrays with their reasons.
    """
    target = LIFETIMES[lifetime]
    candidates = [
        (nested, name, desc)
        for nested in sdfg.all_sdfgs_recursive()
        for name, desc in nested.arrays.items()
        if (desc.transient if arrays is None else name in arrays)
    ]
    if arrays is not None:
        missing = OrderedSet(arrays) - OrderedSet(name for nested, name, desc in candidates)
        if missing:
            raise ValueError(f"set_lifetime: no array named {list(missing)} in program {sdfg.label!r}")
    # "scope" allocates inside the program, any shape is fine
    reasons = shape_symbol_reasons(sdfg) if not target.is_automatic else None

    report = LifetimeReport()
    for nested, name, desc in candidates:
        ref = (nested.label, name)
        reason = refusal_reason(desc, target, reasons)
        if reason is None:
            desc.lifetime = target
            report.changed.append(ref)
        else:
            report.refused[ref] = f"{name!r} in {nested.label!r}: {reason}"
    return report


def shape_symbol_reasons(sdfg: SDFG) -> dict[str, str]:
    """Why a symbol may not size an array allocated at program entry, for every symbol of the program that may
    not. A free symbol of the root program absent from the result is a constant input."""
    reasons: dict[str, str] = {}
    for edge in sdfg.all_interstate_edges(recursive=True):
        for sym in edge.data.assignments:
            reasons[sym] = "is assigned on an interstate edge"
    for region in sdfg.all_control_flow_regions(recursive=True):
        if isinstance(region, LoopRegion) and region.loop_variable:
            reasons[region.loop_variable] = "is a loop iterator"
    for node, parent in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.MapEntry):
            reasons.update((param, "is a map iterator") for param in node.map.params)
    root_free = sdfg.free_symbols
    # shortcut: a nested symbol counts as the root symbol of the same name, so rename-mapped symbols are refused
    for nested in sdfg.all_sdfgs_recursive():
        for desc in nested.arrays.values():
            for dim in desc.shape:
                reasons.update(
                    (str(sym), "is not a free symbol of the root program")
                    for sym in symbolic.symlist(dim)
                    if str(sym) not in reasons and str(sym) not in root_free
                )
    return reasons


def refusal_reason(desc: data.Data, target: dtypes.AllocationLifetime, reasons: dict[str, str] | None) -> str | None:
    if not desc.transient:
        return "is not transient, its caller allocates it"
    if isinstance(desc, data.View):
        return "is a view, it allocates nothing"
    if desc.lifetime == target:
        return f"already has lifetime {target}"
    if reasons is None:
        return None
    for dim in desc.shape:
        for sym in symbolic.symlist(dim):
            if str(sym) in reasons:
                return f"shape {tuple(desc.shape)} uses symbol {str(sym)!r}, which {reasons[str(sym)]}"
    return None
