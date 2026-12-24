# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Rewrite negative-stride loops into positive-stride form."""

from typing import Any

import dace
from dace import SDFG, properties, symbolic
from dace.sdfg.state import ConditionalBlock, LoopRegion, SymbolResolver
from dace.symbolic import as_expr
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation as xf
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.canonicalize.fresh_names import lowest_free_suffix
from dace.transformation.passes.canonicalize.normalization.substitute_iterator import replace_iterator
from dace.transformation.passes.offset_loop_and_maps import tasklets_assign

#: Prefix for the fresh positive-direction iterator the rewrite introduces.
POS_ITER_PREFIX = "_loop_pos_"


def is_negative_number(value: symbolic.SymbolicType, facts: symbolic.Facts) -> bool:
    """``True`` iff ``facts`` prove ``value`` negative."""
    relation = symbolic.predicate_relation(symbolic.Predicate.NEGATIVE, as_expr(value))
    return symbolic.ask(relation, facts) is symbolic.Truth.TRUE


def read_after_loop(loop: LoopRegion, name: str) -> bool:
    """Whether a block or interstate edge that may run after ``loop`` reads ``name``."""
    block, region = loop, loop.parent_graph
    while True:
        if isinstance(region, ConditionalBlock):
            block, region = region, region.parent_graph
            continue
        reached = list(region.bfs_nodes(block))
        if any(name in b.free_symbols for b in reached if b is not block):
            return True
        if any(name in e.data.free_symbols for b in reached for e in region.out_edges(b)):
            return True
        # The enclosing loop's header and next iteration run after ``loop`` as well. A body that redefines ``name``
        # before its own reads hides it from them, not from what follows the enclosing loop.
        if isinstance(region, LoopRegion) and (region.loop_variable == name or name in region.free_symbols):
            return True
        if isinstance(region, SDFG):
            return False
        block, region = region, region.parent_graph


@properties.make_properties
@xf.explicit_cf_compatible
class NormalizeNegativeStride(ppl.Pass):
    """Rewrite negative-stride loops into positive-stride form, substituting the old iterator in the body."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.Symbols

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        """Rewrite every eligible negative-stride loop in ``sdfg`` (and nested SDFGs)."""
        rewritten = 0
        for sd in sdfg.all_sdfgs_recursive():
            for cfg in list(sd.all_control_flow_regions()):
                if not (isinstance(cfg, LoopRegion) and cfg.loop_variable):
                    continue
                if self._try_normalize(cfg, sd):
                    rewritten += 1
        return rewritten or None

    def _try_normalize(self, loop: LoopRegion, sdfg: SDFG) -> bool:
        """Rewrite one loop if its stride is provably negative; return whether it ran."""
        stride = loop_analysis.get_loop_stride(loop)
        if stride is None:
            return False
        # A literal stride (almost every loop's ``1``) needs no facts to read its sign
        if stride.is_number:
            if not stride < 0:
                return False
        elif not is_negative_number(stride, SymbolResolver().facts_at(loop)):
            return False
        start = loop_analysis.get_init_assignment(loop)
        end = loop_analysis.get_loop_end(loop)
        # The substituted ``start + stride * j`` reads ``start`` in every iteration
        if start is None or end is None or loop_analysis.body_writes(loop, start):
            return False
        # The rewrite leaves the old iterator at its last body value (unset on a zero-trip loop) instead of the first
        # failing value, so a later read of it would change.
        if read_after_loop(loop, loop.loop_variable):
            return False
        trip = symbolic.simplify(symbolic.py_floor(start - end, -stride) + 1)

        old_var = loop.loop_variable
        new_var = f"{POS_ITER_PREFIX}{lowest_free_suffix(sdfg, (POS_ITER_PREFIX,), with_free_symbols=True)}"
        # The old iterator reads as ``start + stride * new_var`` in every iteration.
        sub_expr = symbolic.simplify(start + stride * symbolic.pystr_to_symbolic(new_var))
        repldict = {old_var: symbolic.symstr(sub_expr)}
        body_nodes = [node for state in loop.states() for node in state.nodes()]
        # A tasklet assigning the old iterator does not survive substitution.
        if tasklets_assign(body_nodes, repldict):
            return False
        if loop.start_block is None:
            return False

        # Rewrite the LoopRegion's iteration descriptors to drive ``new_var`` forward, then substitute the old
        # iterator by its step expression everywhere the body reads it.
        loop.loop_variable = new_var
        loop.init_statement = dace.properties.CodeBlock(f"{new_var} = 0")
        loop.loop_condition = dace.properties.CodeBlock(f"{new_var} < ({symbolic.symstr(trip)})")
        loop.update_statement = dace.properties.CodeBlock(f"{new_var} = {new_var} + 1")
        replace_iterator(loop, None, old_var, symbolic.pystr_to_symbolic(repldict[old_var]))
        return True


__all__ = ["NormalizeNegativeStride"]
