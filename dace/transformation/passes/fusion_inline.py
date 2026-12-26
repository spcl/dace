# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Contains implementations of SDFG inlining and state fusion passes.
"""

import time
from dataclasses import dataclass
from typing import Any

from dace import SDFG, config, properties
from dace.sdfg import nodes
from dace.sdfg.sdfg import memoize_facts
from dace.sdfg.state import (
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    FunctionCallRegion,
    LoopRegion,
    NamedRegion,
    SDFGState,
    SymbolResolver,
    UnstructuredControlFlow,
)
from dace.sdfg.utils import inline_control_flow_regions, inline_sdfgs
from dace.transformation import pass_pipeline as ppl
from dace.transformation.transformation import explicit_cf_compatible


@dataclass(unsafe_hash=True)
@properties.make_properties
@explicit_cf_compatible
class FuseStates(ppl.Pass):
    """
    Fuses all possible states of an SDFG (and all sub-SDFGs).
    """

    CATEGORY: str = "Simplification"

    permissive = properties.Property(
        dtype=bool, default=False, category="Applicability", desc="If True, ignores some race condition checks."
    )
    aggressive_merges = properties.Property(
        dtype=bool,
        default=False,
        category="Applicability",
        desc="Passed to StateFusionExtended.aggressive_merges.",
    )
    order_array_seeds = properties.Property(
        dtype=bool,
        default=False,
        category="Applicability",
        desc="Passed to StateFusionExtended.order_array_seeds.",
    )
    progress = properties.Property(
        dtype=bool,
        default=None,
        allow_none=True,
        category="Diagnostics",
        desc="Whether to print progress, or None for default (print after 5 seconds).",
    )

    def __init__(self, aggressive_merges: bool = False, order_array_seeds: bool = False):
        super().__init__()
        self.aggressive_merges = aggressive_merges
        self.order_array_seeds = order_array_seeds

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & (ppl.Modifies.States | ppl.Modifies.InterstateEdges)

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.States

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        """
        Fuses all possible states of an SDFG (and all sub-SDFGs).

        :param sdfg: The SDFG to transform.

        :return: The total number of states fused, or None if did not apply.
        """
        # The probes resolve ``SDFG.facts()`` (a walk of every interstate edge and descriptor) per candidate pair. A
        # fusion leaves them as they are: it touches no symbol or descriptor, and it moves the assignments of the
        # fused edge onto the edges into the first block (or a new empty predecessor), so every SDFG assigns the same
        # names.
        with memoize_facts(sdfg):
            fused = fuse_states(sdfg, self.permissive, self.progress, self.aggressive_merges, self.order_array_seeds)
        return fused or None

    def report(self, pass_retval: int) -> str:
        return f"Fused {pass_retval} states."


@dataclass(unsafe_hash=True)
@properties.make_properties
@explicit_cf_compatible
class InlineSDFGs(ppl.Pass):
    """
    Inlines all possible nested SDFGs (and sub-SDFGs).
    """

    CATEGORY: str = "Simplification"

    permissive = properties.Property(
        dtype=bool, default=False, category="Applicability", desc="If True, ignores some checks on inlining."
    )
    progress = properties.Property(
        dtype=bool,
        default=None,
        allow_none=True,
        category="Diagnostics",
        desc="Whether to print progress, or None for default (print after 5 seconds).",
    )
    multistate = properties.Property(
        dtype=bool, default=True, category="Applicability", desc="If True, include multi-state inlining."
    )

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & (ppl.Modifies.NestedSDFGs | ppl.Modifies.States)

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.States | ppl.Modifies.NestedSDFGs

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        """
        Inlines all possible nested SDFGs (and all sub-SDFGs).

        :param sdfg: The SDFG to transform.

        :return: The total number of states fused, or None if did not apply.
        """
        inlined = inline_sdfgs(sdfg, self.permissive, self.progress, self.multistate)
        return inlined or None

    def report(self, pass_retval: int) -> str:
        return f"Inlined {pass_retval} SDFGs."


@dataclass(unsafe_hash=True)
@properties.make_properties
@explicit_cf_compatible
class InlineControlFlowRegions(ppl.Pass):
    """
    Inlines all control flow regions.
    """

    CATEGORY: str = "Simplification"

    progress = properties.Property(
        dtype=bool,
        default=None,
        allow_none=True,
        category="Diagnostics",
        desc="Whether to print progress, or None for default (print after 5 seconds).",
    )

    no_inline_loops = properties.Property(
        dtype=bool, default=True, category="Applicability", desc="Whether to prevent inlining loops."
    )
    no_inline_conditional = properties.Property(
        dtype=bool, default=True, category="Applicability", desc="Whether to prevent inlining conditional blocks."
    )
    no_inline_function_call_regions = properties.Property(
        dtype=bool, default=True, category="Applicability", desc="Whether to prevent inlining function call regions."
    )
    no_inline_named_regions = properties.Property(
        dtype=bool,
        default=True,
        category="Applicability",
        desc="Whether to prevent inlining named control flow regions.",
    )
    no_inline_unstructured = properties.Property(
        dtype=bool,
        default=True,
        desc="Whether to prevent inlining regions of unstructured control flow. Since control flow raising lifts "
        "unstructured control flow into such regions, inlining them prevents simplification from converging.",
    )

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & (ppl.Modifies.NestedSDFGs | ppl.Modifies.States)

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.States | ppl.Modifies.NestedSDFGs

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        """
        Inlines all possible nested SDFGs (and all sub-SDFGs).

        :param sdfg: The SDFG to transform.

        :return: The total number of states fused, or None if did not apply.
        """
        ignore_region_types = []
        if self.no_inline_loops:
            ignore_region_types.append(LoopRegion)
        if self.no_inline_conditional:
            ignore_region_types.append(ConditionalBlock)
        if self.no_inline_named_regions:
            ignore_region_types.append(NamedRegion)
        if self.no_inline_function_call_regions:
            ignore_region_types.append(FunctionCallRegion)
        if self.no_inline_unstructured:
            ignore_region_types.append(UnstructuredControlFlow)
        if len(ignore_region_types) < 1:
            ignore_region_types = None

        inlined = 0
        while True:
            inlined_in_iteration = inline_control_flow_regions(sdfg, None, ignore_region_types, self.progress)
            if inlined_in_iteration < 1:
                break
            inlined += inlined_in_iteration

        return inlined or None

    def report(self, pass_retval: int) -> str:
        return f"Inlined {pass_retval} regions."


@dataclass(unsafe_hash=True)
@properties.make_properties
@explicit_cf_compatible
class FixNestedSDFGReferences(ppl.Pass):
    """
    Fixes nested SDFG references to parent state/SDFG/node
    """

    CATEGORY: str = "Cleanup"

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & (ppl.Modifies.States | ppl.Modifies.NestedSDFGs)

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.NestedSDFGs

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        modified = 0
        for node, state in sdfg.all_nodes_recursive():
            if not isinstance(node, nodes.NestedSDFG) or node.sdfg is None:
                continue
            was_modified = False
            if node.sdfg.parent_nsdfg_node is not node:
                was_modified = True
                node.sdfg.parent_nsdfg_node = node
            if node.sdfg.parent is not state:
                was_modified = True
                node.sdfg.parent = state
            if node.sdfg.parent_sdfg is not state.parent:
                was_modified = True
                node.sdfg.parent_sdfg = state.parent

            if was_modified:
                modified += 1

        return modified or None

    def report(self, pass_retval: int) -> str:
        return f"Fixed {pass_retval} nested SDFG references."


def refusals_after_fusion(
    cfg: ControlFlowRegion, refused: set, first: ControlFlowBlock, second: ControlFlowBlock
) -> set:
    """The refused block pairs of ``cfg`` that still hold after fusing ``first`` and ``second``: a refusal reads the
    pair, the edges around it and data fusing leaves alone, so only the two blocks and their neighbours lose theirs."""
    touched = {first, second}
    for block in (first, second):
        if block in cfg._nodes:
            touched.update(cfg.predecessors(block), cfg.successors(block))
    return {pair for pair in refused if pair[0] not in touched and pair[1] not in touched}


def fuse_states(
    sdfg: SDFG,
    permissive: bool = False,
    progress: bool = None,
    aggressive_merges: bool = False,
    order_array_seeds: bool = False,
) -> int:
    """
    Fuses all possible states of an SDFG (and all sub-SDFGs) using an optimized
    routine that uses the structure of the StateFusionExtended transformation.

    :param sdfg: The SDFG to transform.
    :param permissive: If True, operates in permissive mode, which ignores some
                       race condition checks.
    :param progress: If True, prints out a progress bar of fusion (may be
                     inaccurate, requires ``tqdm``). If None, prints out
                     progress if over 5 seconds have passed. If False, never
                     shows progress bar.
    :return: The total number of states fused.
    """
    from dace.transformation.interstate import BlockFusion, StateFusionExtended  # Avoid import loop

    if progress is None and not config.Config.get_bool("progress"):
        progress = False

    if progress is True or progress is None:
        try:
            from tqdm import tqdm
        except ImportError:
            tqdm = None

    counter = 0
    if progress is True or progress is None:
        fusible_states = 0
        for cfg in sdfg.all_control_flow_regions():
            fusible_states += cfg.number_of_edges()

    if progress is True:
        pbar = tqdm(total=fusible_states, desc="Fusing states")

    start = time.time()

    # One instance, reused: ``setup_match(..., override=True)`` overwrites all a probe reads
    sf = StateFusionExtended()
    sf.aggressive_merges = aggressive_merges
    sf.order_array_seeds = order_array_seeds
    for sd in sdfg.all_sdfgs_recursive():
        for cfg in sd.all_control_flow_regions():
            # One resolver walks each path once; a fusion drops what it changes. A fused state inherits the verdicts on
            # its parts: both had no side effect and a fusible shape.
            sf.resolver = SymbolResolver()
            sf.side_effect_cache = {}
            sf.shape_cache = {}
            # Pairs refused in an earlier sweep, see ``refusals_after_fusion``.
            refused = set()
            while True:
                edges = list(cfg.nx.edges)
                applied = 0
                skip_nodes = set()
                for u, v in edges:
                    if progress is None and tqdm is not None and (time.time() - start) > 5:
                        progress = True
                        pbar = tqdm(total=fusible_states, desc="Fusing states", initial=counter)

                    if u in skip_nodes or v in skip_nodes or (u, v) in refused:
                        continue

                    if isinstance(u, SDFGState) and isinstance(v, SDFGState):
                        candidate = {StateFusionExtended.first_state: u, StateFusionExtended.second_state: v}
                        sf.setup_match(cfg, cfg.cfg_id, -1, candidate, 0, override=True)
                        fusible = sf.can_be_applied(cfg, 0, sd, permissive=permissive)
                        if fusible:
                            sf.fuse(cfg, sd)
                    else:
                        candidate = {BlockFusion.first_block: u, BlockFusion.second_block: v}
                        bf = BlockFusion()
                        bf.setup_match(cfg, cfg.cfg_id, -1, candidate, 0, override=True)
                        fusible = bf.can_be_applied(cfg, 0, sd, permissive=permissive)
                        if fusible:
                            bf.apply(cfg, sd)
                    if not fusible:
                        refused.add((u, v))
                        continue
                    applied += 1
                    counter += 1
                    if progress:
                        pbar.update(1)
                    skip_nodes.add(u)
                    skip_nodes.add(v)
                    refused = refusals_after_fusion(cfg, refused, u, v)
                if applied == 0:
                    break
    if progress:
        pbar.close()
    return counter
