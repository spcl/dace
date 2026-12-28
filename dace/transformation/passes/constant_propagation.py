# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later

import ast
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import sympy

from dace import SDFG, SDFGState, data, dtypes, properties, symbolic
from dace.cli.progress import optional_progressbar
from dace.frontend.python import astutils
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.analysis import cfg as cfg_analysis
from dace.sdfg.sdfg import InterstateEdge
from dace.sdfg.state import AbstractControlFlowRegion, ConditionalBlock, ControlFlowBlock, ControlFlowRegion, LoopRegion
from dace.sdfg.utils import specialize_scalars
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.symbol_propagation import (
    assignment_converts,
    connector_shape_symbols,
    loop_bound_symbols,
    loop_header_targets,
    scope_bound_names,
)


class _UnknownValue:
    """A helper class that indicates a symbol value is ambiguous."""

    pass


ConstsT = dict[str, Any]
BlockConstsT = dict[ControlFlowBlock, ConstsT]
OrderCacheT = dict[ControlFlowBlock, list[ControlFlowBlock]]


@lru_cache(maxsize=16384, typed=True)
def _parse_assignment(value: str) -> tuple[str, frozenset[str]]:
    """
    Parses an assignment value once.

    :return: A tuple of the value as it is unparsed after a replacement, and the names ``ASTFindReplace`` would visit.
    """
    tree = ast.parse(value)
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.keyword) and node.arg is not None:
            names.add(node.arg)
    return astutils.unparse(tree), frozenset(names)


@lru_cache(maxsize=16384, typed=True)
def _free_symbols_cached(value: Any) -> frozenset[str]:
    return frozenset(symbolic.free_symbols_and_functions(value))


def _free_symbols(value: Any) -> frozenset[str]:
    """Memoized ``symbolic.free_symbols_and_functions``, as the same values are queried on every block."""
    if isinstance(value, (str, sympy.Basic)):
        return _free_symbols_cached(value)
    return frozenset(symbolic.free_symbols_and_functions(value))


def _value_names(value: Any, names: set[str]) -> bool:
    """Whether a tracked ``value`` reads one of ``names``; an ambiguous value reads nothing."""
    return value is not _UnknownValue and not names.isdisjoint(_free_symbols(value))


@lru_cache(maxsize=16384, typed=True)
def _arrays(value: Any) -> frozenset[str]:
    return frozenset(symbolic.arrays(value))


@dataclass(unsafe_hash=True)
@properties.make_properties
@transformation.explicit_cf_compatible
class ConstantPropagation(ppl.Pass):
    """
    Propagates constants and symbols that were assigned to one value forward through the SDFG, reducing
    the number of overall symbols.
    """

    CATEGORY: str = "Simplification"

    #: What each loop rebinds, for one SDFG's collection.
    _loop_bound: dict | None = field(default=None, init=False, hash=False, compare=False, repr=False)

    recursive = properties.Property(
        dtype=bool, default=True, category="Applicability", desc="Propagate recursively through nested SDFGs"
    )
    progress = properties.Property(
        dtype=bool, default=None, allow_none=True, category="Diagnostics", desc="Show progress"
    )

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Symbols | ppl.Modifies.Edges | ppl.Modifies.Nodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        # If anything was modified, reapply
        return modified != ppl.Modifies.Nothing

    def should_apply(self, sdfg: SDFG) -> bool:
        """
        Fast check (O(m)) whether the pass should early-exit without traversing the SDFG.
        """
        for edge in sdfg.all_interstate_edges():
            # If there are no assignments, there are no constants to propagate
            if len(edge.data.assignments) == 0:
                continue
            # If no assignment assigns a constant to a symbol, no constants can be propagated
            if any(not symbolic.issymbolic(aval) for aval in edge.data.assignments.values()):
                return True

        return False

    def apply_pass(self, sdfg: SDFG, _, initial_symbols: dict[str, Any] | None = None) -> set[str] | None:
        """
        Propagates constants throughout the SDFG.

        :param sdfg: The SDFG to modify.
        :param pipeline_results: If in the context of a ``Pipeline``, a dictionary that is populated with prior Pass
                                 results as ``{Pass subclass name: returned object from pass}``. If not run in a
                                 pipeline, an empty dictionary is expected.
        :param initial_symbols: If not None, sets values of initial symbols.
        :return: A set of propagated constants, or None if nothing was changed.
        """
        # Nested SDFGs are complete before the symbols of their parent are cleaned up, so their used symbols can be
        # computed once rather than on every enclosing SDFG
        with nodes.memoize_nested_used_symbols() as used_symbols_memo:
            return self._apply_pass(sdfg, _, initial_symbols or {}, used_symbols_memo)

    def _apply_pass(
        self, sdfg: SDFG, _, initial_symbols: dict[str, Any], used_symbols_memo: dict[SDFG, set[str]]
    ) -> set[str] | None:
        # A constant for a Scalar data descriptor is baked with specialize_scalars (folds reads, drops the
        # node); the replace_dict path below would rename its data to the literal and leave a dangling ref.

        # Bake them all in one call: the walk it costs is per call, not per scalar.
        scalars_to_bake = {
            name: value
            for name, value in initial_symbols.items()
            if name in sdfg.arrays and isinstance(sdfg.arrays[name], data.Scalar)
        }
        specialized_scalars: set[str] = set(scalars_to_bake)
        if specialized_scalars:
            specialize_scalars(sdfg, scalars_to_bake)
            initial_symbols = {k: v for k, v in initial_symbols.items() if k not in specialized_scalars}

        # Records the two graph edits that ``result`` does NOT witness: a nested-SDFG
        # modification (whose surviving symbols do not bubble up here) and a loop-update rewrite
        # (whose folded symbol may live only in the update statement). ``result`` already covers
        # every block/edge substitution in THIS SDFG, so those are deliberately NOT flagged here
        # -- flagging them broke idempotence (``block.replace_dict`` runs whenever a constant is
        # known at the block, i.e. every fixpoint iteration, even when it substitutes nothing),
        # which made SimplifyPass's FixedPointPipeline never converge. Both edits recorded here
        # are idempotent (a re-run finds nothing to fold), so convergence matches the original.
        # Bound before the early-exit branch so it is in scope on both paths.
        mutated = False

        # Early exit if no constants can be propagated
        if not initial_symbols and not self.should_apply(sdfg):
            result = {}
        else:
            # A symbol an enclosing SDFG binds to data is data here: a value that reads it is not a constant
            arrays: set[str] = set(sdfg.arrays.keys() | sdfg.constants_prop.keys() | sdutil.data_bound_symbols(sdfg))

            # Add nested data to arrays
            def _add_nested_datanames(name: str, desc: data.Structure):
                for k, v in desc.members.items():
                    if isinstance(v, data.Structure):
                        _add_nested_datanames(f"{name}.{k}", v)
                    elif isinstance(v, data.ContainerArray):
                        pass
                    arrays.add(f"{name}.{k}")

            for name, desc in sdfg.arrays.items():
                if isinstance(desc, data.Structure):
                    _add_nested_datanames(name, desc)

            # Trace all constants and symbols through blocks
            self._loop_bound = None
            in_constants: BlockConstsT = {sdfg: initial_symbols}
            pre_constants: BlockConstsT = {}
            post_constants: BlockConstsT = {}
            out_constants: BlockConstsT = {}
            self._collect_constants_for_region(sdfg, arrays, in_constants, pre_constants, post_constants, out_constants)

            # Keep track of replaced and ambiguous symbols
            symbols_replaced: dict[str, Any] = {}
            remaining_unknowns: set[str] = set()
            captured_symbols: set[str] = set()

            # Collect symbols from symbol-dependent data descriptors
            # If there can be multiple values over the SDFG, the symbols are not propagated
            desc_symbols, multivalue_desc_symbols = self._find_desc_symbols(sdfg, in_constants)

            # Replace constants per state
            for block, mapping in optional_progressbar(
                in_constants.items(), "Propagating constants", n=len(in_constants), progress=self.progress
            ):
                if block is sdfg:
                    continue

                remaining_unknowns.update(
                    {k for k, v in mapping.items() if v is _UnknownValue or k in multivalue_desc_symbols}
                )
                mapping = {
                    k: v for k, v in mapping.items() if v is not _UnknownValue and k not in multivalue_desc_symbols
                }
                out_mapping = {
                    k: v
                    for k, v in out_constants[block].items()
                    if v is not _UnknownValue and k not in multivalue_desc_symbols
                }

                if mapping and isinstance(block, SDFGState):
                    # A value naming a scope's parameter means something else inside the scope: the symbol stays
                    scoped = scope_bound_names(block)
                    captured = {k for k, v in mapping.items() if _value_names(v, scoped)}
                    remaining_unknowns |= captured
                    captured_symbols |= captured
                    mapping = {k: v for k, v in mapping.items() if k not in captured}

                if mapping:
                    # Update replaced symbols for later replacements
                    symbols_replaced.update(mapping)

                    if isinstance(block, SDFGState):
                        # Replace in state contents
                        block.replace_dict(mapping)
                    elif isinstance(block, AbstractControlFlowRegion):
                        block.replace_dict(mapping, replace_in_graph=False, replace_keys=False)

                if out_mapping:
                    # Replace in outgoing edges as well
                    for e in block.parent_graph.out_edges(block):
                        e.data.replace_dict(out_mapping, replace_keys=False)

                if isinstance(block, LoopRegion):
                    # Rewriting the loop's update expression is a graph edit that ``result`` does
                    #  not witness (the folded symbol may live only in the update statement), so
                    #  fold its outcome into ``mutated`` -- else apply_pass can report ``None``
                    #  after changing the loop's stride representation.
                    if self._propagate_loop(block, post_constants, multivalue_desc_symbols):
                        mutated = True

            # Gather initial propagated symbols
            result = {k: v for k, v in symbols_replaced.items() if k not in remaining_unknowns}

            # Remove single-valued symbols from data descriptors (e.g., symbolic array size). A symbol unknown only
            # where no descriptor naming it is accessed keeps its assignments, but has one value for the descriptors.
            single_valued = {
                k: v
                for k, v in symbols_replaced.items()
                if k in desc_symbols and k not in multivalue_desc_symbols and k not in captured_symbols
            }
            # ``SDFG.replace_dict`` has no empty early return: it would re-normalize every descriptor property.
            if single_valued:
                sdfg.replace_dict(single_valued, replace_in_graph=False, replace_keys=False)
                mutated |= not single_valued.keys() <= result.keys()

            # Cheap refusal first: with nothing propagated, the step below is a no-op that pays a full SDFG walk.
            if result:
                # Remove constant symbol assignments in interstate edges. A symbol read elsewhere drops out of
                # ``result`` below, so the deletion itself has to count as a modification.
                for edge in sdfg.all_interstate_edges():
                    intersection = result & edge.data.assignments.keys()
                    for sym in intersection:
                        del edge.data.assignments[sym]
                        mutated = True

        nested_result = set()
        if self.recursive:
            for state in sdfg.states():
                for node in state.nodes():
                    if isinstance(node, nodes.NestedSDFG):
                        nested_id = node.sdfg.cfg_id
                        # Parse each mapping value before testing it: a value may be a string, and
                        # ``issymbolic`` treats an unparsed ``'nat * nh'`` as non-symbolic. Propagating
                        # that into the nest substitutes the caller's symbol names into descriptors
                        # the nest has no mapping for. The result is ``Missing symbols on nested SDFG``,
                        # which npbench ``vexx_k`` hit on a batched-matmul nest whose strides name one.
                        const_syms = {
                            k: v
                            for k, v in node.symbol_mapping.items()
                            if not symbolic.issymbolic(symbolic.pystr_to_symbolic(v))
                        }
                        internal = self._apply_pass(node.sdfg, _, const_syms, used_symbols_memo)
                        # ``is not None``, not truthiness: a nested run that edited the graph but
                        #  propagated no surviving symbol returns an EMPTY collection (mutated but
                        #  empty). Testing ``if internal:`` would drop that signal and this SDFG
                        #  could then report ``None`` (= untouched) despite ``node.sdfg`` changing.
                        if internal is not None:
                            mutated = True
                            for nid, removed in internal:
                                nested_result.add((nid, removed))
                                # Remove symbol mapping if constant was completely propagated
                                if nid == nested_id and removed in node.symbol_mapping:
                                    del node.symbol_mapping[removed]

        # If symbols are never unknown any longer, remove from SDFG
        if result:
            fsyms = sdfg.used_symbols(all_symbols=False)
            # Removing unused symbols below does not change the used ones, so the enclosing SDFG can reuse them
            used_symbols_memo[sdfg] = fsyms
            result = {k: v for k, v in result.items() if k not in fsyms}
        for sym in result:
            if sym in sdfg.symbols:
                # Remove from symbol repository and nested SDFG symbol mapping
                sdfg.remove_symbol(sym)

        result = set(result.keys()) | specialized_scalars

        if self.recursive:
            # Change result to set of tuples
            sid = sdfg.cfg_id
            result = {(sid, sym) for sym in result} | nested_result

        # Return result. An empty SET distinguishes "edited the graph but propagated no symbol
        # that survived filtering" from "did nothing at all" -- only the latter is None. Must be a
        # set, not a dict: the non-empty return is a Set[str] (line above) / Set[Tuple] when
        # recursive, report() is typed Set[str], and a future consumer may do set algebra on it.
        if not result:
            return set() if mutated else None
        return result

    def report(self, pass_retval: set[str]) -> str:
        return f"Propagated {len(pass_retval)} constants."

    def _propagate_loop(
        self, loop: LoopRegion, post_constants: BlockConstsT, multivalue_desc_symbols: set[str]
    ) -> bool:
        """Fold post-loop constants into the loop's update expression.

        :returns: Whether a substitution actually rewrote the update RHS. Idempotent: a second
                  run finds the constant already folded, replaces nothing, and returns False --
                  so a caller can safely OR this into a "modified" flag without breaking a
                  FixedPointPipeline's convergence.
        """
        if loop in post_constants and post_constants[loop] is not None:
            if loop.update_statement is not None and (
                loop.inverted and loop.update_before_condition or not loop.inverted
            ):
                # Replace the RHS of the update expression
                post_mapping = {
                    k: v
                    for k, v in post_constants[loop].items()
                    if v is not _UnknownValue and k not in multivalue_desc_symbols
                }
                update_stmt = loop.update_statement
                updates = update_stmt.code if isinstance(update_stmt.code, list) else [update_stmt.code]
                replaced = 0
                for update in updates:
                    visitor = astutils.ASTReplaceAssignmentRHS(post_mapping)
                    visitor.visit(update)
                    replaced += visitor.repl_visitor.replace_count
                loop.update_statement.code = updates
                return replaced > 0
        return False

    def _collect_constants_for_conditional(
        self,
        conditional: ConditionalBlock,
        arrays: set[str],
        in_const_dict: BlockConstsT,
        pre_const_dict: BlockConstsT,
        post_const_dict: BlockConstsT,
        out_const_dict: BlockConstsT,
        order_cache: OrderCacheT,
        last_in: BlockConstsT,
    ) -> None:
        """
        Collect the constants for and inside of a conditional region.
        Recursively collects constants inside of nested regions.

        :param conditional: The conditional region to traverse.
        :param arrays: A set of data descriptors in the SDFG.
        :param in_const_dict: Dictionary mapping each control flow block to the set of constants observed right before
                              the block is executed. Populated by this function.
        :param pre_const_dict: Dictionary mapping each control flow block to the set of constants observed before its
                               contents are executed. Populated by this function.
        :param post_const_dict: Dictionary mapping each control flow block to the set of constants observed after its
                                contents are executed. Populated by this function.
        :param out_const_dict: Dictionary mapping each control flow block to the set of constants observed right after
                               the block is executed. Populated by this function.
        :param order_cache: See ``_collect_constants_for_region``.
        :param last_in: See ``_collect_constants_for_region``.
        """
        if order_cache is None:
            order_cache = {}
        if last_in is None:
            last_in = {}
        in_consts = in_const_dict[conditional]
        # First, collect all constants for each of the branches.
        for _, branch in conditional.branches:
            in_const_dict[branch] = in_consts
            self._collect_constants_for_region(
                branch, arrays, in_const_dict, pre_const_dict, post_const_dict, out_const_dict, order_cache, last_in
            )
        # Second, determine the 'post constants' (constants at the end of the conditional region) as an intersection
        # between the output constants of each of the branches.
        post_consts = {}
        post_consts_intersection = None
        has_else = False
        for cond, branch in conditional.branches:
            if post_consts_intersection is None:
                post_consts_intersection = set(out_const_dict[branch].keys())
            else:
                post_consts_intersection &= set(out_const_dict[branch].keys())
            if cond is None:
                has_else = True
        for _, branch in conditional.branches:
            for k, v in out_const_dict[branch].items():
                if k in post_consts_intersection:
                    if k not in post_consts:
                        post_consts[k] = v
                    elif post_consts[k] != _UnknownValue and post_consts[k] != v:
                        post_consts[k] = _UnknownValue
                else:
                    post_consts[k] = _UnknownValue
        post_const_dict[conditional] = post_consts

        # Finally, determine the conditional region's output constants.
        if has_else:
            # If there is an else, at least one branch will certainly be taken, so the output constants are the region's
            # post constants.
            out_const_dict[conditional] = post_consts
        else:
            # No else branch is present, so it is possible that no branch is executed. In this case the out constants
            # are the intersection between the in constants and the post constants.
            out_consts = in_consts.copy()
            for k, v in post_consts.items():
                if k not in out_consts:
                    out_consts[k] = _UnknownValue
                elif out_consts[k] != _UnknownValue and out_consts[k] != v:
                    out_consts[k] = _UnknownValue
            out_const_dict[conditional] = out_consts

    def _assignments_in_loop(self, loop: LoopRegion) -> set[str]:
        """:func:`loop_bound_symbols`, once per collection: the sweeps below ask it of a loop on every visit."""
        if self._loop_bound is None:
            self._loop_bound = {}
        bound = self._loop_bound.get(loop)
        if bound is None:
            bound = self._loop_bound[loop] = loop_bound_symbols(loop)
        return bound

    def _collect_constants_for_region(
        self,
        cfg: ControlFlowRegion,
        arrays: set[str],
        in_const_dict: BlockConstsT,
        pre_const_dict: BlockConstsT,
        post_const_dict: BlockConstsT,
        out_const_dict: BlockConstsT,
        order_cache: OrderCacheT | None = None,
        last_in: BlockConstsT | None = None,
    ) -> None:
        """
        Finds all constants and constant-assigned symbols in the control flow graph for each block.
        Recursively collects constants for nested control flow regions.

        ``order_cache``/``last_in`` are internal scheduling caches threaded through the recursion (created
        on the outermost call). ``order_cache`` memoizes each region's topological block order -- the CFG
        structure is invariant during collection, so the dominator-based sort is computed once instead of
        every ``while redo`` sweep. ``last_in`` records the last ``in`` constants a nested region was
        collected with, so a region is re-collected only when its inputs actually change (a region's
        internal constants depend solely on its ``in`` constants); this removes the multiplicative
        re-analysis of deeply nested regions across the outer fixpoint. Neither changes the computed
        result -- only how often collection runs -- so the fixpoint is bit-identical to the dense sweep.

        :param cfg: The CFG to traverse.
        :param arrays: A set of data descriptors in the SDFG.
        :param in_const_dict: Dictionary mapping each control flow block to the set of constants observed right before
                              the block is executed. Populated by this function.
        :param pre_const_dict: Dictionary mapping each control flow block to the set of constants observed before its
                               contents are executed. Populated by this function.
        :param post_const_dict: Dictionary mapping each control flow block to the set of constants observed after its
                                contents are executed. Populated by this function.
        :param out_const_dict: Dictionary mapping each control flow block to the set of constants observed right after
                               the block is executed. Populated by this function.
        :param order_cache: Avoids re-sorting a region on every sweep. Created on the outermost call.
        :param last_in: Avoids re-collecting a nested region whose inputs did not change.
        """
        order_cache = {} if order_cache is None else order_cache
        last_in = {} if last_in is None else last_in
        # Given the 'in constants', i.e., the constants for before the current region is executed, compute the 'pre
        # constants', i.e., the set of constants seen inside the region when executing.
        if cfg in in_const_dict:
            in_const = in_const_dict[cfg]
            if isinstance(cfg, LoopRegion):
                # In the case of a loop, the 'pre constants' are equivalent to the 'in constants', with the exception
                # of values that may at any point be re-assigned inside the loop, since that assignment would carry over
                # into the next iteration (including increments to the loop variable, if present).
                assigned_in_loop = self._assignments_in_loop(cfg)
                pre_const = {
                    k: _UnknownValue if k in assigned_in_loop or _value_names(v, assigned_in_loop) else v
                    for k, v in in_const.items()
                }
            else:
                # In any other case, the 'pre constants' are equivalent to the 'in constants'.
                pre_const = {}
                pre_const.update(in_const)
        else:
            # No 'in constants' for the current region - so initialize to nothing.
            pre_const = {}
            pre_const_dict[cfg] = pre_const
            in_const = {}
        pre_const_dict[cfg] = pre_const

        # Process:
        # * Collect constants in topologically ordered blocks
        # * Propagate forward symbols forward and edge assignments
        #   * If value is ambiguous (not the same), set value to UNKNOWN
        # * Repeat until no update is performed

        start_block = cfg.start_block
        if pre_const:
            in_const_dict[start_block] = {}
            in_const_dict[start_block].update(pre_const)

        # Collection does not mutate the CFG, so the order is the same on every sweep below.
        if cfg not in order_cache:
            order_cache[cfg] = cfg_analysis.blockorder_reverse_postorder(cfg)
        block_order = order_cache[cfg]

        redo = True
        while redo:
            redo = False
            # Traverse CFG topologically
            for block in optional_progressbar(
                block_order, "Collecting constants for " + cfg.label, cfg.number_of_nodes(), self.progress
            ):
                # Get predecessors
                in_edges = cfg.in_edges(block)
                assignments = {}
                for edge in in_edges:
                    # If source was already visited, use its propagated constants
                    constants: dict[str, Any] = {}
                    if edge.src in out_const_dict:
                        constants.update(out_const_dict[edge.src])

                    # Update constants with incoming edge
                    self._propagate(constants, self._data_independent_assignments(cfg.sdfg, edge.data, arrays))

                    for aname, aval in constants.items():
                        # If something was assigned more than once (to a different value), it's not a constant
                        # If a symbol appearing in the replacing expression of a constant is modified,
                        # the constant is not valid anymore
                        if (aname in assignments and aval != assignments[aname]) or (
                            edge.data.assignments and _free_symbols(aval) & edge.data.assignments.keys()
                        ):
                            assignments[aname] = _UnknownValue
                        else:
                            assignments[aname] = aval

                # A key some visited predecessor lacks keeps the value it came in with on that path
                if len(in_edges) > 1:
                    for edge in in_edges:
                        if edge.src in out_const_dict:
                            lacking = assignments.keys() - out_const_dict[edge.src].keys()
                            assignments.update(dict.fromkeys(lacking - edge.data.assignments.keys(), _UnknownValue))

                for edge in cfg.out_edges(block):
                    if not edge.data.assignments:
                        continue
                    edge_value_symbols = {k: _free_symbols(v) for k, v in edge.data.assignments.items()}
                    for aname, aval in assignments.items():
                        # If the specific replacement would result in the value being both used and reassigned on the
                        # same inter-state edge, remove it from consideration.
                        reassignments = _free_symbols(aval) & edge.data.assignments.keys()
                        if not reassignments:
                            continue
                        used_in_assignments = {k for k, fsyms in edge_value_symbols.items() if aname in fsyms}
                        if used_in_assignments - reassignments:
                            assignments[aname] = _UnknownValue

                if isinstance(block, LoopRegion):
                    # Any constants before a loop that may be overwritten inside the loop, or whose value names a symbol
                    # overwritten there, cannot be assumed as constants for the loop itself.
                    assigned_in_loop = self._assignments_in_loop(block)
                    for k, v in assignments.items():
                        if k in assigned_in_loop or _value_names(v, assigned_in_loop):
                            assignments[k] = _UnknownValue
                    # Unknown even without an incoming value: an assignment in the body reaches the next iteration
                    # (A data-dependent assignment is no constant anywhere, and most of a large body's are that.)
                    constant_inside = {
                        name
                        for edge in block.all_interstate_edges()
                        for name, value in self._data_independent_assignments(cfg.sdfg, edge.data, arrays).items()
                        if value is not _UnknownValue
                    }
                    only_inside = constant_inside - assignments.keys()
                    assignments.update(dict.fromkeys(constant_inside, _UnknownValue))

                if block not in in_const_dict:
                    in_const_dict[block] = {}
                if assignments:
                    redo |= self._propagate(in_const_dict[block], assignments)

                if isinstance(block, (ControlFlowRegion, ConditionalBlock)):
                    # A nested region is a function of its 'in constants', so unchanged ones give the
                    # same fixpoint and the post/out dicts it populated are still valid. This is what
                    # removes the multiplicative re-analysis of nested regions across the outer fixpoint.
                    if last_in.get(block) != in_const_dict[block]:
                        last_in[block] = in_const_dict[block].copy()
                        if isinstance(block, ControlFlowRegion):
                            self._collect_constants_for_region(
                                block,
                                arrays,
                                in_const_dict,
                                pre_const_dict,
                                post_const_dict,
                                out_const_dict,
                                order_cache,
                                last_in,
                            )
                            # Out of the loop, a key nothing knows is no key: most keep no value at all
                            if isinstance(block, LoopRegion):
                                known = out_const_dict.get(block, {})
                                for name in only_inside:
                                    if known.get(name, 0) is _UnknownValue:
                                        del known[name]
                        else:
                            self._collect_constants_for_conditional(
                                block,
                                arrays,
                                in_const_dict,
                                pre_const_dict,
                                post_const_dict,
                                out_const_dict,
                                order_cache,
                                last_in,
                            )
                else:
                    # Simple case, no change in constants through this block (states and other basic blocks).
                    pre_const_dict[block] = in_const_dict[block].copy()
                    post_const_dict[block] = in_const_dict[block].copy()
                    out_const_dict[block] = in_const_dict[block].copy()

        # For all sink nodes, compute the overlapping set of constants between them, making sure all constants in the
        # resulting intersection are actually constants (i.e., all blocks see the same constant value for them). This
        # resulting overlap forms the 'post constants' of this CFG.
        post_consts = {}
        post_consts_intersection = None
        # Only the sinks the block order actually reached: control can never leave this CFG through a
        # sink nothing reaches, so it is not an exit path and contributes nothing to what holds on exit.
        sinks = [s for s in cfg.sink_nodes() if s in out_const_dict]
        for sink in sinks:
            if post_consts_intersection is None:
                post_consts_intersection = set(out_const_dict[sink].keys())
            else:
                post_consts_intersection &= set(out_const_dict[sink].keys())
        for sink in sinks:
            for k, v in out_const_dict[sink].items():
                if k in post_consts_intersection:
                    if k not in post_consts:
                        post_consts[k] = v
                    elif post_consts[k] != _UnknownValue and post_consts[k] != v:
                        post_consts[k] = _UnknownValue
                else:
                    post_consts[k] = _UnknownValue
        post_const_dict[cfg] = post_consts

        out_consts = {}
        if isinstance(cfg, LoopRegion):
            # For a loop we can not determine if it is being executed and how many times it would be executed. The 'out
            # constants' are thus formed from the intersection of the loop's 'in constants' and 'post constants'.
            out_consts.update(in_const)
            for k, v in post_consts.items():
                if k not in out_consts:
                    out_consts[k] = _UnknownValue
                elif out_consts[k] != _UnknownValue and out_consts[k] != v:
                    out_consts[k] = _UnknownValue
        else:
            out_consts.update(post_consts)
        out_const_dict[cfg] = out_consts

    def _find_desc_symbols(self, sdfg: SDFG, constants: dict[SDFGState, dict[str, Any]]) -> tuple[set[str], set[str]]:
        """
        Finds constant symbols that data descriptors (e.g., arrays) depend on.

        :param sdfg: The SDFG to scan.
        :param constants: Constant symbols found in ``collect_constants``.
        :return: A tuple of two sets: (all descriptor-related symbols, symbols that take multiple values).
        """
        symbols_in_data: dict[str, set[str]] = {}
        symbols_in_data_with_multiple_values: set[str] = set()
        for name, arr in sdfg.arrays.items():
            for sym in map(str, arr.free_symbols):
                symbols_in_data.setdefault(sym, set()).add(name)

        values: dict[str, Any] = {}
        for block, mapping in constants.items():
            accessed = None
            # Symbols that data descriptors depend on must receive a single value, otherwise mark as unknown
            for k, v in mapping.items():
                if k not in symbols_in_data:
                    continue
                # Unknown where none of its descriptors is accessed says nothing about their size
                if v is _UnknownValue:
                    if accessed is None:
                        accessed = {n.data for n in block.data_nodes()} if isinstance(block, SDFGState) else set()
                    if symbols_in_data[k].isdisjoint(accessed):
                        continue
                if k in values:
                    if v is _UnknownValue or v != values[k]:
                        symbols_in_data_with_multiple_values.add(k)
                else:
                    if v is _UnknownValue:
                        symbols_in_data_with_multiple_values.add(k)
                    values[k] = v

        # Symbols bound by a loop header or entry scope vary over iterations and cannot be folded into descriptors.
        for blk in sdfg.all_control_flow_blocks():
            if isinstance(blk, LoopRegion):
                symbols_in_data_with_multiple_values |= loop_header_targets(blk) & symbols_in_data.keys()
            elif isinstance(blk, SDFGState):
                symbols_in_data_with_multiple_values |= scope_bound_names(blk) & symbols_in_data.keys()

        # A nested SDFG's connector keeps the shape of the container it is wired to, which this SDFG cannot restate.
        symbols_in_data_with_multiple_values |= connector_shape_symbols(sdfg) & symbols_in_data.keys()
        return set(symbols_in_data), symbols_in_data_with_multiple_values

    def _propagate(self, symbols: dict[str, Any], new_symbols: dict[str, Any]) -> bool:
        """
        Updates symbols dictionary in-place with new symbols, propagating existing ones within.

        :param symbols: The symbols dictionary to update.
        :param new_symbols: The new symbols to include (and propagate ``symbols`` into).
        :return: True if symbols was modified, False otherwise
        """
        if not new_symbols:
            return False

        repl = {k: v for k, v in symbols.items() if v is not _UnknownValue}

        # Replace interstate edge assignment (which is Python code)
        def _replace_assignment(v, assignment):
            # Special cases to speed up replacement
            v = str(v)
            if not v:
                return v
            if dtypes.validate_name(v) and v in repl:
                return repl[v]

            # Nothing to replace or trigger on: the result is the (normalized) value itself
            unparsed, names = _parse_assignment(v)
            if not (names & assignment) and names.isdisjoint(repl.keys()):
                return unparsed

            vast = ast.parse(v)
            replacer = astutils.ASTFindReplace(repl, assignment)
            try:
                vast = replacer.visit(vast)
            except astutils.NameFound:
                # If any of the unknowns were found in the expression, mark assignment as unknown
                return _UnknownValue
            return astutils.unparse(vast)

        # Update results with values of other propagated symbols
        propagated_symbols = {
            k: _replace_assignment(v, {k}) if v is not _UnknownValue else _UnknownValue for k, v in new_symbols.items()
        }
        original_symbols = symbols.copy()
        symbols.update(propagated_symbols)

        return original_symbols != symbols

    def _data_independent_assignments(self, sdfg: SDFG, edge: InterstateEdge, arrays: set[str]) -> dict[str, Any]:
        """
        Return symbol assignments that only depend on other symbols and constants, rather than data descriptors, and
        keep their value in the symbol's type.
        """
        return {
            k: _UnknownValue if (_free_symbols(v) | _arrays(v)) & arrays or assignment_converts(sdfg, k, v) else v
            for k, v in edge.assignments.items()
        }
