# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Gives every array name one ``(ndim, strides, offset)`` signature, so each ``<name>_idx`` helper of the readable
CPU generator has one body. A nested array that clashes with an outer one of another layout is renamed."""

import re

from dace import data as dt
from dace.sdfg.sdfg import SDFG
from dace.transformation import pass_pipeline as ppl
from dace.transformation.pass_pipeline import Modifies
from dace.utils import find_new_name

RETURN_NAMESPACE = "__return"


def rename_in_hints(sdfg: SDFG, old: str, new: str) -> None:
    """Rename ``old`` to ``new`` in the loop and map labels of ``sdfg``: a label written before the rename would name
    a container the rendered function does not have. Only a name before ``[``, ``;``, ``,``, ``:``, ``)``, `` and``
    or the end is replaced, so a one-letter name never hits an English word."""
    pattern = re.compile(rf"\b{re.escape(old)}\b(?=[\[;,:)]| and |$)")
    blocks = [block for block in sdfg.all_control_flow_blocks(recursive=True) if block.sdfg is sdfg]
    holders = [*blocks, *(node for state in sdfg.states() for node in state.nodes())]
    for holder in holders:
        if holder.specialization_hint:
            holder.specialization_hint = pattern.sub(new, holder.specialization_hint)


class CanonicalizeNestedIndexNames(ppl.Pass):
    """Renames nested-SDFG arrays so each data name has one ``(ndim, strides, offset)`` signature. Never renames
    arrays of the top-level SDFG. Returns the number of renamed arrays, or None."""

    def modifies(self) -> Modifies:
        return Modifies.Descriptors | Modifies.AccessNodes | Modifies.Edges

    def should_reapply(self, modified: Modifies) -> bool:
        return False

    def signature(self, desc) -> tuple | None:
        # The key of ExperimentalCPUCodeGen.register_index_function; only arrays get an index helper
        if not isinstance(desc, dt.Array):
            return None
        return (len(desc.shape), tuple(str(s) for s in desc.strides), tuple(str(o) for o in desc.offset))

    def all_names(self, sdfg: SDFG) -> set[str]:
        names: set[str] = set()
        for sub in sdfg.all_sdfgs_recursive():
            names |= set(sub.arrays.keys())
            names |= set(sub.constants_prop.keys())
            names |= {str(s) for s in sub.free_symbols}
        return names

    def rename_in_nested(self, sub: SDFG, old: str, new: str) -> None:
        # Renames the descriptor, its memlets and access nodes
        sub.replace_dict({old: new})
        rename_in_hints(sub, old, new)
        # Renames the connector of the owning NestedSDFG node and its edges
        node = sub.parent_nsdfg_node
        state = sub.parent
        if node is None or state is None:
            return
        # ``force=True`` supports an inout connector, which has ``new`` on the node after the first add
        if old in node.in_connectors:
            ct = node.in_connectors[old]
            node.remove_in_connector(old)
            node.add_in_connector(new, ct, force=True)
            for e in state.in_edges(node):
                if e.dst_conn == old:
                    e.dst_conn = new
        if old in node.out_connectors:
            ct = node.out_connectors[old]
            node.remove_out_connector(old)
            node.add_out_connector(new, ct, force=True)
            for e in state.out_edges(node):
                if e.src_conn == old:
                    e.src_conn = new

    def apply_pass(self, sdfg: SDFG, pipeline_results) -> int | None:
        registry: dict[str, tuple] = {}  # name -> signature that owns it
        # One new name per clash, so nests with equal bodies stay equal and share one function
        clashes: dict[tuple[str, tuple], str] = {}
        used: set[str] = self.all_names(sdfg)
        renamed = 0
        # Top SDFG first, then nested SDFGs depth-first: on a clash, the nested array is renamed
        for sub in sdfg.all_sdfgs_recursive():
            is_root = sub is sdfg
            for name in list(sub.arrays.keys()):
                sig = self.signature(sub.arrays[name])
                if sig is None:
                    continue
                owner = registry.get(name)
                if owner is None:
                    registry[name] = sig
                    continue
                if owner == sig:
                    continue  # same signature, same helper
                if is_root:
                    continue
                # A derived name stays out of the ``__return`` namespace that validation reads as return values
                base = "nested" + name if name.startswith(RETURN_NAMESPACE) else name
                new = clashes.get((name, sig))
                if new is None or new in sub.arrays:
                    new = find_new_name(base, used)
                    used.add(new)
                    clashes[(name, sig)] = new
                self.rename_in_nested(sub, name, new)
                registry[new] = sig
                renamed += 1
        return renamed or None
