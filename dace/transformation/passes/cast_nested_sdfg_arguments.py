# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Converting copies around nested SDFG arguments whose dtype differs from the container passed in."""

import copy
import warnings
from typing import Any

import numpy

from dace import data, dtypes, nodes, properties
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.sdfg import SDFG
from dace.sdfg.state import SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation


def retyped(desc: data.Data, dtype: dtypes.typeclass) -> data.Data:
    """A copy of ``desc`` holding ``dtype`` elements."""
    result = copy.deepcopy(desc)
    result.dtype = dtype
    return result


def dtype_only_mismatch(inner: data.Data, outer: data.Data, symbol_mapping: dict[str, Any] | None) -> bool:
    """True if ``inner`` (a nested SDFG connector) and ``outer`` differ only in their plain scalar dtype.

    Pointers, vectors, structs and opaque types are not converted by value, so they never count.
    """
    plain = (data.Scalar, data.Array)
    return (
        type(inner) in plain
        and type(outer) in plain
        and type(inner.dtype) is dtypes.typeclass
        and type(outer.dtype) is dtypes.typeclass
        and inner.dtype != outer.dtype
        and inner.is_equivalent(retyped(outer, inner.dtype), symbol_mapping=symbol_mapping)
    )


@properties.make_properties
@transformation.explicit_cf_compatible
class CastNestedSDFGArguments(ppl.Pass):
    """Passes every nested SDFG argument whose dtype differs from the container through a converting copy.

    The nested SDFG would otherwise reinterpret the container's bytes as its own type. An input is cast into a
    transient of the nested dtype before the call, an output is cast back after it, both by a
    :class:`CopyLibraryNode` with implementation ``Cast``; the transient is the container retyped, so the memlets
    keep their subsets. A rewrite that can lose values (narrowing) warns.

    Scope: dtype mismatches at a NestedSDFG call are rewritten on call integration and again before codegen.
    A dtype-changing View already present in a stored/older SDFG (no NestedSDFG boundary remains) is deliberately
    out of scope: such SDFGs keep failing loudly at codegen and should be regenerated from source.
    """

    CATEGORY: str = "Cleanup"

    __slots__ = ()

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.AccessNodes | ppl.Modifies.Descriptors | ppl.Modifies.Edges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        targets = [(n, s) for n, s in sdfg.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG)]
        count = sum(self.cast_arguments(state, node) for node, state in targets)
        return count or None

    def cast_arguments(self, state: SDFGState, nsdfg: nodes.NestedSDFG) -> int:
        """Rewrite the mismatched arguments of ``nsdfg``; an in-out argument shares one transient.

        :returns: the number of rewritten edges.
        """
        transients: dict[str, str] = {}
        count = 0
        for edge in list(state.in_edges(nsdfg)):
            name = self.transient_for(state, nsdfg, edge, edge.dst_conn, transients)
            if name is not None:
                outer, inner = state.sdfg.arrays[edge.data.data], nsdfg.sdfg.arrays[edge.dst_conn]
                warn_if_lossy(nsdfg, edge.dst_conn, edge.data.data, name, outer.dtype, inner.dtype)
                self.cast_input(state, edge, name)
                count += 1
        for edge in list(state.out_edges(nsdfg)):
            name = self.transient_for(state, nsdfg, edge, edge.src_conn, transients)
            if name is not None:
                outer, inner = state.sdfg.arrays[edge.data.data], nsdfg.sdfg.arrays[edge.src_conn]
                warn_if_lossy(nsdfg, edge.src_conn, edge.data.data, name, inner.dtype, outer.dtype)
                self.cast_output(state, edge, name)
                count += 1
        return count

    @staticmethod
    def transient_for(
        state: SDFGState, nsdfg: nodes.NestedSDFG, edge, conn: str, transients: dict[str, str]
    ) -> str | None:
        """The transient in the connector's dtype that ``edge`` must pass through, or None if it needs no cast."""
        # A token edge has no connector: it carries no argument
        if conn is None or edge.data.is_empty() or edge.data.wcr is not None:
            return None
        sdfg = state.sdfg
        outer, inner = sdfg.arrays[edge.data.data], nsdfg.sdfg.arrays[conn]
        if not dtype_only_mismatch(inner, outer, nsdfg.symbol_mapping):
            return None
        if conn not in transients:
            desc = retyped(outer, inner.dtype)
            desc.transient = True
            desc.lifetime = dtypes.AllocationLifetime.Automatic
            # Inside a scope the call is per iteration (per GPU thread), so is its argument
            if state.entry_node(nsdfg) is not None:
                desc.storage = dtypes.StorageType.Register
            transients[conn] = sdfg.add_datadesc(f"__cast_{conn}", desc, find_new_name=True)
        return transients[conn]

    @staticmethod
    def cast_input(state: SDFGState, edge, name: str) -> None:
        """Route the input ``edge`` from its container through a ``Cast`` copy into ``name``."""
        cpy = cast_node(state, f"copy_{edge.data.data}_to_{name}")
        access = state.add_access(name)
        cast_memlet = copy.deepcopy(edge.data)
        cast_memlet.data = name
        state.add_edge(edge.src, edge.src_conn, cpy, CopyLibraryNode.INPUT_CONNECTOR_NAME, copy.deepcopy(edge.data))
        state.add_edge(cpy, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, access, None, copy.deepcopy(cast_memlet))
        state.add_edge(access, None, edge.dst, edge.dst_conn, cast_memlet)
        state.remove_edge(edge)

    @staticmethod
    def cast_output(state: SDFGState, edge, name: str) -> None:
        """Route the output ``edge`` from ``name`` through a ``Cast`` copy into its container."""
        cpy = cast_node(state, f"copy_{name}_to_{edge.data.data}")
        access = state.add_access(name)
        cast_memlet = copy.deepcopy(edge.data)
        cast_memlet.data = name
        state.add_edge(edge.src, edge.src_conn, access, None, copy.deepcopy(cast_memlet))
        state.add_edge(access, None, cpy, CopyLibraryNode.INPUT_CONNECTOR_NAME, cast_memlet)
        state.add_edge(cpy, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, edge.dst, edge.dst_conn, copy.deepcopy(edge.data))
        state.remove_edge(edge)


def cast_node(state: SDFGState, label: str) -> CopyLibraryNode:
    cpy = CopyLibraryNode(label)
    cpy.implementation = "Cast"
    cpy.instrument = state.instrument
    return cpy


def warn_if_lossy(
    nsdfg: nodes.NestedSDFG,
    conn: str,
    container: str,
    transient: str,
    source: dtypes.typeclass,
    target: dtypes.typeclass,
) -> None:
    """Warn when converting ``source`` to ``target`` can lose values; a widening conversion is silent."""
    if not numpy.can_cast(source.type, target.type, "safe"):
        warnings.warn(
            f"Nested SDFG '{nsdfg.label}' connector {conn!r} converts '{container}' from {source} to {target}, "
            f"which can lose values; inserted a converting copy through '{transient}'."
        )
