# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The base of the tile library nodes."""

import functools
import math
import re
from typing import ClassVar

import dace
from dace import properties, symbolic
from dace.libraries.standard.block_reduce import in_kernel_block_implementation
from dace.libraries.tileops.dispatch import ISA, TileGroup
from dace.libraries.tileops.lanes import SEQUENTIAL, TileLowering
from dace.sdfg import nodes


@functools.cache
def expression_symbols(expression: str) -> frozenset[str]:
    """The names of the free symbols of the symbolic ``expression``."""
    names = {str(s) for s in symbolic.pystr_to_symbolic(expression).free_symbols}
    if "I" not in symbolic.symbols_in_code(expression):
        names.discard("I")  # the parser spells the imaginary unit of a complex literal (``1j``) like a symbol
    return frozenset(names)


@properties.make_properties
class TileOp(nodes.LibraryNode):
    """A library node over a tile of ``widths`` elements per dim, innermost last.

    The implementation is chosen from the vectorizer's ``target_isa`` (see :mod:`dace.libraries.tileops.dispatch`),
    not from the schedule, so device auto-selection must leave it alone. A node lowers either ``pure``, as a loop over
    the lanes, or, for K=1 and where :meth:`can_lower_to_isa` allows it, as a call into an ISA backend. A ``BLOCK``
    node in a GPU kernel lowers ``CUDA (block)``: its lanes spread over the block's threads. ``WARP`` has no GPU lowering.
    """

    auto_select_implementation = False

    #: Whether every lane of the output is computed from that lane alone, so the lanes may run on different threads.
    #: A node that combines lanes (a reduction) or writes where its indices say (a scatter) runs on one thread.
    lanes_independent: ClassVar[bool] = False

    target_isa = properties.EnumProperty(
        dtype=ISA,
        default=ISA.SCALAR,
        desc="Target ISA the implementation is selected for, stamped by the vectorizer before expansion; AUTO picks "
        "the host's. Tiles of more than one dim are pure.",
    )
    widths = properties.ListProperty(
        element_type=int,
        default=[],
        desc="Per-dim tile widths, innermost last; one to three dims.",
    )
    group = properties.EnumProperty(
        dtype=TileGroup,
        default=TileGroup.THREAD,
        desc="The threads that execute the node together. THREAD is one thread's register tile; BLOCK spreads lanes "
        "over a thread block in a GPU kernel; WARP has no GPU lowering yet. Non-THREAD groups lower as THREAD on a CPU.",
    )
    num_warps = properties.Property(
        dtype=int,
        default=4,
        desc="Warps of the thread block a BLOCK node spreads its lanes over (Triton's num_warps).",
    )
    lanes_per_thread = properties.Property(
        dtype=int,
        default=1,
        desc="Consecutive lanes each thread of a BLOCK node takes at a time (Triton's sizePerThread); a node "
        "with a target ISA runs its ISA call on them, two fp16 lanes for one half2 instruction.",
    )
    lane_bounds = properties.ListProperty(
        element_type=str,
        default=[],
        desc="Per-dim exclusive bound on the lane index of a BLOCK node, innermost last: the iterations its "
        "map has left from the tile start, a C++ expression of the symbols in scope. Its block lowering skips the "
        "lanes past the bound of a tile at the end of the map; empty: every lane is in range.",
    )

    def can_lower_to_isa(self, state: dace.SDFGState, sdfg: dace.SDFG) -> bool:
        """Whether the ISA backends have a lowering for this configuration of the node."""
        return True

    def symbolic_expressions(self) -> list[str]:
        """The symbolic expressions the lowerings emit as code, which the generic property walker cannot see: the
        lane bounds here, operands of kind Symbol and other expression strings in the subclasses."""
        return list(self.lane_bounds)

    def rename_symbols(self, repl: dict[str, str]) -> None:
        """Renames inside the :meth:`symbolic_expressions`: the property walker renames a string only when it is the
        name itself."""
        if not repl:
            return
        names = re.compile(rf"\b({'|'.join(map(re.escape, repl))})\b")
        expressions = set(self.symbolic_expressions())

        def renamed(value: str) -> str:
            return names.sub(lambda m: str(repl[m.group(1)]), value) if value in expressions else value

        for prop in type(self).__properties__.values():
            value = prop.__get__(self, type(self))
            if isinstance(value, str):
                prop.__set__(self, renamed(value))
            elif isinstance(value, list) and all(isinstance(item, str) for item in value):
                prop.__set__(self, [renamed(item) for item in value])

    @property
    def free_symbols(self) -> set[str]:
        symbols = super().free_symbols
        for expression in self.symbolic_expressions():
            symbols |= expression_symbols(expression)
        return symbols

    def pure_tasklet(
        self, state: dace.SDFGState, sdfg: dace.SDFG, lowering: TileLowering = SEQUENTIAL
    ) -> nodes.Tasklet:
        raise NotImplementedError(f"{type(self).__name__} defines no pure lowering")

    def isa_tasklet(
        self, state: dace.SDFGState, sdfg: dace.SDFG, backend: str, lowering: TileLowering = SEQUENTIAL
    ) -> nodes.Tasklet:
        raise NotImplementedError(f"{type(self).__name__} defines no ISA lowering")

    def block_collective(
        self, state: dace.SDFGState, sdfg: dace.SDFG, lowering: TileLowering = SEQUENTIAL
    ) -> nodes.Tasklet | None:
        """The tasklet every thread of the group runs together in a ``block`` lowering, a collective over the lanes
        with the thread index ``__tile_t``; ``None`` spreads the lanes as the ``block_layout`` of the node says."""
        return None

    def reads_lane_wise(self, connector: str) -> bool:
        """Whether lane ``l`` of the output reads lane ``l`` of ``connector`` alone (an output connector: writes)."""
        return self.lanes_independent

    def output_elements(self) -> int:
        """The elements of the output tile, over which a ``block`` lowering spreads its threads."""
        return math.prod(self.widths)

    def group_threads(self) -> int:
        """The threads of the node's group."""
        return 32 if self.group is TileGroup.WARP else 32 * self.num_warps

    def expand(self, state_or_sdfg, state_or_impl=None, **kwargs) -> str:
        # Both interfaces of ``LibraryNode.expand``: ``(state, implementation)`` and ``(sdfg, state)``
        if isinstance(state_or_sdfg, dace.SDFGState):
            state, requested = state_or_sdfg, state_or_impl
        else:
            state, requested = state_or_impl, kwargs.get("implementation")
        block = in_kernel_block_implementation(self, state) if requested is None else None
        if block is not None:
            # Avoid import loop
            from dace.transformation.passes.tile_synchronization import InsertTileSync

            # The barriers between the block-level nodes go in while they are still nodes; placed ones stay. The
            # expansion under way has passed some states already, so the new barriers expand here.
            sync = InsertTileSync()
            sync.apply_pass(state.sdfg.root_sdfg, {})
            for barrier_state, barrier in sync.inserted:
                barrier.expand(barrier_state)
            self.implementation = block
        return super().expand(state_or_sdfg, state_or_impl, **kwargs)
