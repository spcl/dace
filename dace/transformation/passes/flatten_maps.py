# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A pass that merges contiguously traversed dimensions in all maps of an SDFG."""

from typing import Any

from dace import SDFG, properties
from dace.sdfg import dealias, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.state import SymbolResolver
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow.map_flattening import MapFlattening


@properties.make_properties
class FlattenMaps(ppl.Pass):
    """
    Applies :class:`~dace.transformation.dataflow.map_flattening.MapFlattening` to each map once.

    Outer maps are visited before the maps in their scope: a view inside of a scope moves entire dimensions of its
    container, which would keep the dimensions of the outer map from being merged.

    The pass first integrates nested SDFGs into their parents (see :func:`~dace.sdfg.dealias.integrate_nested_sdfg`), so
    that containers and symbols have the same meaning in the entire scope of a map.
    """

    CATEGORY: str = "Optimization"

    def modifies(self) -> ppl.Modifies:
        return (
            ppl.Modifies.Scopes
            | ppl.Modifies.Descriptors
            | ppl.Modifies.Symbols
            | ppl.Modifies.AccessNodes
            | ppl.Modifies.NestedSDFGs
            | ppl.Modifies.InterstateEdges
            | ppl.Modifies.Memlets
        )

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.Scopes | ppl.Modifies.Descriptors | ppl.Modifies.Memlets))

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        """
        Flattens the maps of an SDFG and of its nested SDFGs.

        :param sdfg: The SDFG to modify.
        :return: The number of flattened maps, or None if there were none.
        """
        symbols = SymbolResolver()
        for nsdfg in sdfg.all_sdfgs_recursive():
            dealias.integrate_nested_sdfgs_within(nsdfg, symbols)

        flattened = 0
        for nsdfg in list(sdfg.all_sdfgs_recursive()):
            for state in nsdfg.states():
                entries = [n for n in sdutil.dfs_topological_sort(state) if isinstance(n, nodes.MapEntry)]
                for entry in entries:
                    if MapFlattening.can_be_applied_to(nsdfg, map_entry=entry):
                        MapFlattening.apply_to(nsdfg, map_entry=entry, verify=False, save=False)
                        flattened += 1
        return flattened or None

    def report(self, pass_retval: int) -> str:
        return f"Flattened {pass_retval} maps."
