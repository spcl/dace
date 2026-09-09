# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
from typing import TYPE_CHECKING

import dace
from dace.sdfg import SDFG, SDFGState

if TYPE_CHECKING:
    from dace.frontend.python.newast import ProgramVisitor
else:
    ProgramVisitor = "dace.frontend.python.newast.ProgramVisitor"


class NestedCall:
    """An object to support nested calls in replacement functions. It does this by keeping track of
    the last added state.

    Example usage:
    def _cos_then_max(pv, sdfg, state, a: str):
        nest = NestedCall(pv, sdfg, state)

        # you don't need to pass the first two args
        c = nest(_cos)(a)
        result = nest(_max)(a, axis=1)

        # return a tuple of the nest object and the result
        return nest, result
    """

    state: SDFGState
    last_state: SDFGState | None
    pv: ProgramVisitor
    sdfg: SDFG
    count: int

    def __init__(self, pv: ProgramVisitor, sdfg: SDFG, state: SDFGState):
        self.pv = pv
        self.sdfg = sdfg
        self.state = state
        self.last_state = state
        self.count = 0

    def __call__(self, func):

        def nested(*args, **kwargs):
            result = func(
                self.pv,
                self.sdfg,
                self.add_state(f"{self.state.label}_nested_call_{self.count}_{func.__name__}"),
                *args,
                **kwargs,
            )
            if isinstance(result, tuple) and type(result[0]) is NestedCall:
                self.last_state = result[0].last_state
                result = result[1]
            return result

        return nested

    def add_state(self, label=None):
        self.count += 1
        # The new state belongs to whatever control flow region already holds the
        # one we are continuing from, which is not always the SDFG itself -- a
        # replacement can be lowered inside a loop or an inlined call. Adding it
        # to the SDFG instead would make `add_edge` register the region's state
        # as an SDFG node as well (networkx creates missing endpoints silently),
        # leaving one block owned by two graphs.
        cfg = self.last_state.parent_graph or self.sdfg
        state = cfg.add_state(label=label)
        cfg.add_edge(self.last_state, state, dace.InterstateEdge())
        self.last_state = state
        return state
