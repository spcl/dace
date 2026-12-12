# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Give communication nodes an explicit issue order with token edges.

Two communications with disjoint buffers have no SDFG dependency, so nothing keeps their issue
order. The pass chains the communication nodes of each state in program order: for every pair
that is not already ordered, it creates a one-element token transient and adds
``previous._token_out -> token -> next._token_in`` control edges. The edges carry no data; they
exist to make the order a dependency that transformations and code generation must respect.

One token per link, not one shared token, so the state stays a DAG. The pass is branch-neutral:
it uses only ``LibraryNode.add_in_connector``/``add_out_connector`` and ``SDFGState.add_edge``.
See ``doc/design/mpi_token_ordering.md``.
"""

from typing import Any

import dace
from dace import Memlet, dtypes
from dace.sdfg.analysis.comm_ordering import token_chain
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation

__all__ = ["TokenizeCommOrder"]

TOKEN_IN = "_token_in"
TOKEN_OUT = "_token_out"


@transformation.explicit_cf_compatible
class TokenizeCommOrder(ppl.Pass):
    """Chain the communication nodes of every state with per-link integer token edges."""

    CATEGORY: str = "Helper"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors | ppl.Modifies.Edges | ppl.Modifies.Nodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: dace.SDFG, _: dict[str, Any]) -> dict[str, int]:
        """``{state label: links added}``; a state already ordered adds none."""
        added: dict[str, int] = {}
        for state in sdfg.states():
            links = 0
            for previous, current in token_chain(state):
                name = f"__dace_comm_token_{len(sdfg.arrays)}"
                sdfg.add_scalar(name, dtypes.int32, transient=True)
                token = state.add_access(name)
                if TOKEN_OUT not in previous.out_connectors:
                    previous.add_out_connector(TOKEN_OUT, dtypes.int32)
                if TOKEN_IN not in current.in_connectors:
                    current.add_in_connector(TOKEN_IN, dtypes.int32)
                state.add_edge(previous, TOKEN_OUT, token, None, Memlet(data=name, subset="0"))
                state.add_edge(token, None, current, TOKEN_IN, Memlet(data=name, subset="0"))
                links += 1
            if links:
                added[state.label] = links
        return added
