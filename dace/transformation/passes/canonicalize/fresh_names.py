# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fresh ``<prefix><N>`` name suffixes shared by the canonicalization passes."""

from ordered_set import OrderedSet

from dace import SDFG
from dace.libraries.standard.nodes.external_call import kernel_bodies
from dace.sdfg.state import LoopRegion

__all__ = ["lowest_free_suffix"]


def lowest_free_suffix(sdfg: SDFG, prefixes: tuple[str, ...], with_free_symbols: bool = False) -> int:
    """Lowest ``N`` such that no ``<prefix><N>`` for any of ``prefixes`` is used in the SDFG tree."""
    used: OrderedSet[int] = OrderedSet()
    for sd in (owner for root in (sdfg, *kernel_bodies(sdfg)) for owner in root.all_sdfgs_recursive()):
        names = list(sd.symbols.keys())
        if with_free_symbols:
            names += list(sd.free_symbols)
        names += [cfg.loop_variable for cfg in sd.all_control_flow_regions() if isinstance(cfg, LoopRegion)]
        for name in names:
            for pre in prefixes:
                if name and name.startswith(pre) and name[len(pre) :].isdigit():
                    used.add(int(name[len(pre) :]))
    n = 0
    while n in used:
        n += 1
    return n
