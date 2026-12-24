# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Start every private partial a nested SDFG folds into at the identity of its reduction.

Nesting a map body folds its reduction into a private partial (``partial += x``, then ``acc += partial`` at the map
exit). A tile reduction overwrites the partial. In a body left scalar, for whatever reason, nothing does, and it would
add to an undefined value. This runs after the tile emitters and looks at every nested SDFG of the graph, so it does
not depend on which gate left a body scalar. It cannot run where the partial is created: a start store in front of the
fold hides the reduction shape from the tile emitter.
"""

from collections.abc import Iterator
from typing import Any

import dace
from dace import dtypes, properties
from dace.frontend.operations import detect_reduction_type
from dace.sdfg import nodes
from dace.sdfg.state import is_read
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.canonicalize.normalization.normalize_wcr import NormalizeWCR, accumulates_into
from dace.transformation.passes.vectorization.utils.errors import VectorizeUnsupported


def stores_first(body: dace.SDFG, name: str) -> bool:
    """Whether the first state of ``body`` that accesses ``name`` always runs, plainly stores into it, and neither reads
    it nor folds into it."""
    block = body.start_block
    accesses: list[nodes.AccessNode] = []
    while isinstance(block, dace.SDFGState):
        accesses = [node for node in block.data_nodes() if node.data == name]
        following = body.successors(block)
        if accesses or len(following) != 1 or body.in_degree(following[0]) != 1:
            break
        block = following[0]
    return bool(accesses) and not any(
        is_read(block, node) or any(edge.data.wcr is not None for edge in block.in_edges(node)) for node in accesses
    )


def unset_partials(sdfg: dace.SDFG) -> Iterator[tuple[nodes.NestedSDFG, str, str]]:
    """Every nested SDFG that folds into an output connector nothing set, bound to a transient that only enters a
    reduction: ``(nested SDFG, connector, that reduction)``."""
    for nest, state in sdfg.all_nodes_recursive():
        if not isinstance(nest, nodes.NestedSDFG) or not isinstance(state, dace.SDFGState):
            continue
        for edge in state.out_edges(nest):
            name, partial = edge.src_conn, edge.dst
            if name is None or name in nest.in_connectors or edge.data.wcr is not None:
                continue
            if not isinstance(partial, nodes.AccessNode) or not state.sdfg.arrays[partial.data].transient:
                continue
            fold = next((out.data.wcr for out in state.out_edges(partial) if out.data.wcr is not None), None)
            if fold is not None and accumulates_into(nest.sdfg, {name}) and not stores_first(nest.sdfg, name):
                yield nest, name, fold


def seed_partial(body: dace.SDFG, name: str, wcr: str) -> None:
    """Store the identity of ``wcr`` into the one-element ``name`` in a new start state of ``body``, ahead of every
    branch and loop that may fold into it."""
    desc = body.arrays[name]
    reduction = detect_reduction_type(wcr)
    identity = None if reduction is dtypes.ReductionType.Custom else dtypes.reduction_identity(desc.dtype, reduction)
    if identity is None or desc.total_size != 1:
        raise VectorizeUnsupported(
            f"{body.label!r}, left scalar, folds into {name!r} of shape {desc.shape} by {wcr!r}: only one element of a "
            f"reduction with an identity can be started"
        )
    state = body.add_state_before(body.start_block, f"{name}_seed", is_start_block=True)
    code = f"__out = {NormalizeWCR.identity_literal(identity, desc.dtype)}"
    seed = state.add_tasklet(f"{name}_seed", {}, {"__out"}, code)
    state.add_edge(seed, "__out", state.add_write(name), None, dace.Memlet(data=name, subset="0"))


@properties.make_properties
class SeedScalarPartials(ppl.Pass):
    """Seed every partial of :func:`unset_partials` in a new start state of its nested SDFG."""

    CATEGORY: str = "Vectorization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.Nodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: dace.SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: how many partials were seeded, or ``None``."""
        found = list(unset_partials(sdfg))
        for nest, name, wcr in found:
            seed_partial(nest.sdfg, name, wcr)
        left = next(unset_partials(sdfg), None)
        if left is not None:
            raise RuntimeError(f"{left[0].label!r} still folds into {left[1]!r} before anything stores into it")
        return len(found) or None
