# Copyright 2019-2025 ETH Zurich and the DaCe authors. All rights reserved.

import ast
import itertools
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from dace import SDFG, SDFGState, properties
from dace import data as dt
from dace.frontend.python import astutils
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.analysis import cfg as cfg_analysis
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    memoize_state_free_symbols,
)
from dace.symbolic import pystr_to_symbolic
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation


def free_symbol_names(value) -> frozenset[str]:
    """Free symbol names of an interstate-edge assignment RHS; empty for ``None``."""
    if value is None:
        return frozenset()
    if isinstance(value, str):
        # The same few values are queried for every block they reach
        return _free_symbol_names(value)
    try:
        return frozenset(str(s) for s in pystr_to_symbolic(value).free_symbols)
    except Exception:
        return frozenset()


@lru_cache(maxsize=16384)
def _free_symbol_names(value: str) -> frozenset[str]:
    try:
        return frozenset(str(s) for s in pystr_to_symbolic(value).free_symbols)
    except Exception:
        return frozenset()


@lru_cache(maxsize=16384)
def _expression_names(value: str) -> frozenset[str] | None:
    """The names an expression reads, or None if it does not parse."""
    try:
        tree = ast.parse(value.strip(), mode="eval")
    except (SyntaxError, ValueError):
        return None
    return frozenset(node.id for node in ast.walk(tree) if isinstance(node, ast.Name))


def opaque_scalar_names(sdfg: SDFG) -> set[str]:
    """``Scalar`` descriptors of ``sdfg`` whose readers must not propagate. A scalar written here
    changes under the reader. A non-transient scalar of a nested SDFG is a connector the parent
    rewrites per invocation, and folding its value back into control flow undoes the
    ``ScalarToSymbolPromotion`` that put the symbol there; only a never-written argument of the
    top-level SDFG is a read-only parameter."""
    opaque: set[str] = set()
    for state in sdfg.states():
        for n in state.data_nodes():
            if state.in_degree(n) == 0:
                continue
            desc = sdfg.arrays.get(n.data)
            if isinstance(desc, dt.Scalar):
                opaque.add(n.data)
    if sdfg.parent_sdfg is not None:
        opaque |= {name for name, desc in sdfg.arrays.items() if isinstance(desc, dt.Scalar) and not desc.transient}
    return opaque


def meta_read_symbols(blk: ControlFlowBlock) -> set[str]:
    """Symbols read by a region's meta code, which ``free_symbols`` hides once the body rebinds
    them -- the meta code runs first, so the read is live."""
    if not isinstance(blk, AbstractControlFlowRegion):
        return set()
    names: set[str] = set()
    for code in blk.get_meta_codeblocks():
        if code is None:
            continue
        try:
            names |= {str(s) for s in code.get_free_symbols()}
        except Exception:
            pass
    return names


def is_array_access(value: str | None) -> bool:
    """``value`` reads a data container (``tbl[i]``, ``b_slice.idx``); never propagated, since a
    descriptor shape must be a function of symbols."""
    if value is None:
        return False
    if "[" in value or "]" in value:
        return True
    return reads_struct_member(value)


@lru_cache(maxsize=16384)
def reads_struct_member(value: str) -> bool:
    """``value`` reads an attribute off a plain name; a callee (``math.floor``) does not count."""
    try:
        tree = ast.parse(value.strip(), mode="eval")
    except (SyntaxError, ValueError):
        return False
    callees = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    return any(isinstance(node, ast.Attribute) and id(node) not in callees for node in ast.walk(tree))


def resolve_value(value, table: dict[str, Any]):
    """Substitute known symbol values from ``table`` into an assignment RHS, against the pre-edge
    table since one edge's assignments are simultaneous. Textual over the AST like
    ``InterstateEdge.replace_dict``: a sympy round trip renames every call it models, so
    ``abs(z)`` comes back as ``Abs(z)`` and codegen emits a name C++ does not have."""
    if value is None:
        return None
    if is_array_access(value):
        return value
    names = _expression_names(value)
    if names is None:
        return value
    repl = {}
    for name in names:
        known = table.get(name)
        if known is not None and not is_array_access(known):
            repl[name] = known
    if not repl:
        return value
    try:
        tree = ast.parse(value.strip(), mode="eval")
        return astutils.unparse(astutils.ASTFindReplace(repl).visit(tree))
    except Exception:
        return value


def assign_targets(code) -> set[str]:
    """Names bound by the statements of a ``CodeBlock``."""
    names: set[str] = set()
    if code is None:
        return names
    stmts = code.code if isinstance(code.code, list) else []
    for stmt in stmts:
        if not isinstance(stmt, ast.AST):
            continue
        for node in ast.walk(stmt):
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
                targets = [node.target]
            else:
                continue
            names |= {n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)}
    return names


def loop_bound_symbols(loop: LoopRegion) -> set[str]:
    """Symbols a loop rebinds per iteration: its interstate-edge assignments plus what the meta
    code of it and of any loop nested in it binds. ``replace_meta_accesses`` rewrites the init and
    update statements whole, LHS included, so a value known for an iteration variable would spell
    ``(- 1) = ((- 1) + 1)``."""
    bound = {s for e in loop.all_interstate_edges() for s in e.data.assignments.keys()}
    for blk in itertools.chain((loop,), loop.all_control_flow_blocks()):
        if not isinstance(blk, LoopRegion):
            continue
        if blk.loop_variable:
            bound.add(blk.loop_variable)
        bound |= assign_targets(blk.init_statement)
        bound |= assign_targets(blk.update_statement)
    return bound


def nested_sdfg_shape_symbols(state: SDFGState) -> set[str]:
    """Symbols in the descriptors of the containers connected to the nested SDFGs of ``state``."""
    names: set[str] = set()
    for node in state.nodes():
        if not isinstance(node, nodes.NestedSDFG):
            continue
        for edge in itertools.chain(state.in_edges(node), state.out_edges(node)):
            if not edge.data.is_empty():
                names |= {str(s) for s in state.sdfg.arrays[edge.data.data].free_symbols}
    return names


def reads_data(value, owner: SDFG, data_bound: set[str] = frozenset()) -> bool:
    """``value`` names a data container of ``owner``, or one of its ``data_bound`` symbols."""
    return any(name in data_bound or name in owner.arrays for name in free_symbol_names(value))


@dataclass(unsafe_hash=True)
@properties.make_properties
@transformation.explicit_cf_compatible
class SymbolPropagation(ppl.Pass):
    """
    Propagates symbols that were assigned to one value forward through the SDFG, reducing the number of overall symbols.
    """

    CATEGORY: str = "Simplification"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything & ~ppl.Modifies.States

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified != ppl.Modifies.Nothing

    def apply_pass(self, sdfg: SDFG, _) -> set[str] | None:
        # The free symbols of a state are used for its own replacements, for finding dead assignments, and as part of
        # the free symbols of its SDFG, but only few states are modified
        with memoize_state_free_symbols() as self._state_free_symbols:
            return self._apply_pass(sdfg)

    def _before_modification(self, sdfg: SDFG) -> None:
        """Keeps the free symbols from before the first modification, to test that none are introduced."""
        if self._free_before is None:
            self._free_before = sdfg.free_symbols

    def _apply_pass(self, sdfg: SDFG) -> set[str] | None:
        # Assumption: Symbols can only change in InterStateEdges
        self._root = sdfg
        self._free_before: set[str] | None = None

        all_cfg_blks = {
            node: parent for node, parent in sdfg.all_nodes_recursive() if isinstance(node, ControlFlowBlock)
        }

        # An unwritten Scalar of the top-level SDFG is read-only and propagates like a symbol.
        self._opaque_scalars: dict[SDFG, set[str]] = {}
        # Views are seen as pointers. Descriptors do not change until the fixed point is reached.
        self._view_names: dict[SDFG, set[str]] = {}
        # Symbols an enclosing SDFG binds to data stand for that data in a state
        self._data_bound: dict[SDFG, set[str]] = {}
        for sd in sdfg.all_sdfgs_recursive():
            self._data_bound[sd] = sdutil.data_bound_symbols(sd)
            self._opaque_scalars[sd] = opaque_scalar_names(sd)
            self._view_names[sd] = {name for name, desc in sd.arrays.items() if isinstance(desc, dt.View)}

        in_syms = {cfg_blk: {} for cfg_blk in all_cfg_blks.keys()}
        out_syms = {cfg_blk: {} for cfg_blk in all_cfg_blks.keys()}

        # Perform a forward fixed-point iteration to propagate symbols, in execution order: a value
        # then travels the length of a chain per sweep instead of one block per sweep, which is what
        # made the sweep count scale with the depth of the CFG. ConstantPropagation orders its own
        # fixed point the same way.
        ordered_blks = self._execution_order(sdfg, all_cfg_blks)
        readers = self._readers(ordered_blks)

        # Worklist over that order: a block is revisited only when something it reads moved, so the
        # sweeps after the first cost the blocks that actually changed rather than all of them.
        dirty = {id(blk) for blk, _ in ordered_blks}
        while dirty:
            for cfg_blk, parent in ordered_blks:
                if id(cfg_blk) not in dirty:
                    continue
                dirty.discard(id(cfg_blk))
                moved = False

                new_in_syms = self._get_in_syms(sdfg, cfg_blk, parent, in_syms, out_syms)
                if new_in_syms != in_syms[cfg_blk]:
                    moved = True
                    in_syms[cfg_blk] = new_in_syms

                new_out_syms = self._get_out_syms(cfg_blk, parent, in_syms, out_syms)
                if new_out_syms != out_syms[cfg_blk]:
                    moved = True
                    out_syms[cfg_blk] = new_out_syms

                if moved:
                    dirty |= readers[id(cfg_blk)]

        # An honest return set is what lets a FixedPointPipeline converge.
        propagated: set[str] = set()
        for cfg_blk, parent in all_cfg_blks.items():
            propagated |= self._update_syms(cfg_blk, parent, in_syms, out_syms)
        # Substitution leaves the defining assignment behind; sweep to a fixed point.
        eliminated = self._eliminate_dead_iedge_assignments(sdfg)
        if eliminated:
            propagated |= eliminated

        if self._free_before is None:  # Nothing was modified
            return None

        # A new free symbol means a value rendered into a name that does not resolve.
        new_free: set[str] = sdfg.free_symbols - self._free_before
        if new_free:
            raise ValueError(
                f"SymbolPropagation introduced free symbol(s) {sorted(new_free)}: a propagated "
                f"value rendered to an unresolvable name. Symbol propagation must only eliminate "
                f"symbols, never introduce them."
            )

        return propagated or None

    def _eliminate_dead_iedge_assignments(self, sdfg: SDFG) -> set[str]:
        """Drop interstate-edge assignments whose LHS is no longer referenced anywhere."""
        removed: set[str] = set()
        # What an SDFG reads does not depend on eliminations in its parent or in its nested SDFGs
        # (a nested SDFG is read through its whole symbol mapping), so each SDFG is swept to its
        # own fixed point rather than all of them until none changes.
        for sd in sdfg.all_sdfgs_recursive():
            while True:
                this_round = self._eliminate_round(sd)
                if not this_round:
                    break
                removed |= this_round
        return removed

    def _symbols_read(self, sd: SDFG) -> set[str]:
        """Symbols read in ``sd``, not across nested SDFGs: the free symbols of every block and the
        symbols its meta code and interstate edges read. A region's free symbols are those of its
        contents, meta code and edges, so they are assembled from those rather than recomputed for
        every enclosing region."""
        used: set[str] = set()
        for blk in sd.all_control_flow_blocks():
            if not isinstance(blk, AbstractControlFlowRegion):
                used |= {str(s) for s in blk.free_symbols}
            used |= meta_read_symbols(blk)
        for region in sd.all_control_flow_regions():
            for e in region.edges():
                for rhs in e.data.assignments.values():
                    used |= free_symbol_names(rhs)
                if e.data.condition is not None:
                    try:
                        used |= {str(s) for s in e.data.condition.get_free_symbols()}
                    except Exception:
                        pass
                if region is not sd:
                    # What a nested region adds for its edges, including the shapes of containers they read
                    edge_syms = e.data.used_symbols(all_symbols=True)
                    used |= edge_syms
                    for name in edge_syms & sd.arrays.keys():
                        used |= {str(s) for s in sd.arrays[name].used_symbols(True)}
        return used

    def _eliminate_round(self, sd: SDFG) -> set[str]:
        """One sweep across ``sd`` (not its nested SDFGs); descriptors go first, since
        ``free_symbols`` pulls shape symbols through the access nodes."""
        # Propagatable: every binding edge agrees, and the RHS is not self-referential.
        bindings: dict[str, str | None] = {}
        for e in sd.all_interstate_edges():
            for lhs, rhs in e.data.assignments.items():
                if rhs is None or lhs in free_symbol_names(rhs):
                    bindings[lhs] = None
                    continue
                if lhs not in bindings:
                    bindings[lhs] = rhs
                elif bindings[lhs] is not None and bindings[lhs] != rhs:
                    bindings[lhs] = None
        if not bindings:
            # No assignments: nothing to substitute into descriptors or to eliminate.
            return set()

        # ``replace_dict`` also rewrites descriptor shapes, which live at SDFG scope, so
        # ``K = i + 1`` would size a transient by a loop variable and allocate it outside.
        safe_subs = {sym: rhs for sym, rhs in bindings.items() if rhs is not None and not is_array_access(rhs)}
        if safe_subs:
            desc_symbols = {str(s) for desc in sd.arrays.values() for s in desc.free_symbols}
            safe_subs = {sym: rhs for sym, rhs in safe_subs.items() if sym in desc_symbols}
        if safe_subs:
            invariant = {str(s) for s in sd.free_symbols} | set(sd.constants_prop.keys())
            safe_subs = {sym: rhs for sym, rhs in safe_subs.items() if free_symbol_names(rhs) <= invariant}
        if safe_subs:
            self._before_modification(self._root)
            sd.replace_dict(safe_subs, replace_keys=False, replace_in_graph=False)
            # The free symbols of a state include those of the containers it accesses
            for state in sd.states():
                self._state_free_symbols.pop(state, None)

        used_in_ir = self._symbols_read(sd)

        eliminated: set[str] = set()
        for e in sd.all_interstate_edges():
            for lhs in list(e.data.assignments.keys()):
                if lhs not in used_in_ir:
                    self._before_modification(self._root)
                    del e.data.assignments[lhs]
                    eliminated.add(lhs)
        # Drop orphaned declarations, else nested-SDFG validation demands the symbol.
        if eliminated:
            still_bound = {k for ie in sd.all_interstate_edges() for k in ie.data.assignments.keys()}
            for name in eliminated:
                if name in sd.symbols and name not in still_bound and name not in used_in_ir:
                    del sd.symbols[name]
        return eliminated

    # Given a cfg_blk, builds the incoming set of symbols
    def _execution_order(self, sdfg: SDFG, all_cfg_blks: dict[ControlFlowBlock, ControlFlowRegion]):
        """``(block, parent)`` pairs in execution order, one entry per block of ``all_cfg_blks``.

        Each region is ordered in reverse postorder (linear, unlike ``blockorder_topological_sort``,
        whose dominator and branch analyses are quadratic in the length of a region) and followed
        by its contents, then by itself again: its outgoing table combines its contents, so what
        follows it is computed from final values within the same sweep. The order runs per SDFG
        because it does not cross nested SDFGs, and it only reaches blocks with a path from the
        start block -- an unreachable one still carries symbols, so it is appended rather than
        dropped."""
        ordered = []
        seen = set()

        def add(blk: ControlFlowBlock) -> None:
            if id(blk) not in seen and blk in all_cfg_blks:
                seen.add(id(blk))
                ordered.append((blk, all_cfg_blks[blk]))

        def revisit(blk: ControlFlowBlock) -> None:
            if blk in all_cfg_blks:
                ordered.append((blk, all_cfg_blks[blk]))

        def visit(region: AbstractControlFlowRegion) -> None:
            if region.number_of_nodes() == 0:
                return
            try:
                blocks = cfg_analysis.blockorder_reverse_postorder(region)
            except ValueError:
                # No unique start block; the remaining blocks are appended in insertion order.
                return
            for blk in blocks:
                add(blk)
                if isinstance(blk, ConditionalBlock):
                    for branch in blk.sub_regions():
                        add(branch)
                        visit(branch)
                        revisit(branch)
                    revisit(blk)
                elif isinstance(blk, AbstractControlFlowRegion):
                    visit(blk)
                    revisit(blk)

        for sd in sdfg.all_sdfgs_recursive():
            visit(sd)
        for blk, parent in all_cfg_blks.items():
            if id(blk) not in seen:
                seen.add(id(blk))
                ordered.append((blk, parent))
        return ordered

    def _readers(self, ordered_blks) -> dict[int, set[int]]:
        """For each block, the blocks whose own tables read it -- who to revisit when it moves.

        Deliberately a superset: missing an edge here would stop the iteration early, at a table
        that is not yet a fixed point, so every reader named by :meth:`_get_in_syms` and
        :meth:`_get_out_syms` is listed, and anything uncertain is listed too.
        """
        readers: dict[int, set[int]] = {id(blk): set() for blk, _ in ordered_blks}
        present = set(readers)

        def add(src: ControlFlowBlock, dst) -> None:
            if dst is not None and id(dst) in present:
                readers[id(src)].add(id(dst))

        for blk, parent in ordered_blks:
            # A successor's in_syms reads this block's out_syms. A ConditionalBlock holds its
            # branches as sub-regions rather than graph nodes, so it has no edges to walk.
            if not isinstance(parent, ConditionalBlock):
                for edge in parent.out_edges(blk):
                    add(blk, edge.dst)
            # The parent's out_syms combines its sinks, or its branches when it is conditional.
            add(blk, parent)
            # A region hands its in_syms to whatever runs first inside it.
            if isinstance(blk, ConditionalBlock):
                for branch in blk.sub_regions():
                    add(blk, branch)
            elif isinstance(blk, AbstractControlFlowRegion):
                add(blk, blk.start_block)

        return readers

    def _get_in_syms(
        self,
        sdfg: SDFG,
        cfg_blk: ControlFlowBlock,
        parent: ControlFlowRegion,
        in_syms: dict[ControlFlowBlock, dict[str, Any]],
        out_syms: dict[ControlFlowBlock, dict[str, Any]],
    ) -> dict[str, Any]:
        # The filters below need the SDFG that OWNS this block: ``sdfg`` is the top-level one.
        owner = cfg_blk.sdfg
        # Combine the outgoing symbols of all incoming edges with their assignments to the cfg_blk
        new_in_syms = {}
        for i, edge in enumerate(parent.in_edges(cfg_blk)):
            sym_table = dict(out_syms[edge.src])
            # One edge's assignments fire simultaneously: a value naming a symbol this edge
            # rebinds stays live, else the rebinding is counted twice.
            edge_keys = set(edge.data.assignments.keys())
            resolved = {}
            for k, v in edge.data.assignments.items():
                rv = resolve_value(v, sym_table)
                if rv is not None and (free_symbol_names(rv) & edge_keys):
                    rv = None
                resolved[k] = rv
            # A carried-in value naming a symbol this edge reassigns is stale downstream.
            for sym in list(sym_table.keys()):
                val = sym_table[sym]
                if sym not in edge_keys and val is not None and (free_symbol_names(val) & edge_keys):
                    sym_table[sym] = None
            sym_table.update(resolved)

            # Nested array accesses are not supported, views are seen as pointers, and opaque scalars change.
            unpropagatable = self._view_names.get(owner, set()) | self._opaque_scalars.get(owner, set())
            sym_table = {
                k: v
                for k, v in sym_table.items()
                if v is None or not (is_array_access(v) or free_symbol_names(v) & unpropagatable)
            }

            if i == 0:
                new_in_syms = sym_table
            else:
                self._combine_syms(new_in_syms, sym_table)

        # A nested start block inherits its parent's symbols; a nested SDFG has a symbol mapping.
        if (parent.start_block == cfg_blk and not isinstance(parent, SDFG)) or (
            isinstance(parent, ConditionalBlock) and cfg_blk in parent.sub_regions()
        ):
            # Some shapes carry their own, so combine rather than assert.
            if new_in_syms:
                self._combine_syms(new_in_syms, in_syms[parent])
            else:
                new_in_syms = in_syms[parent]

            if isinstance(parent, LoopRegion):
                new_in_syms = dict(new_in_syms)
                for sym in loop_bound_symbols(parent):
                    if sym in new_in_syms:
                        new_in_syms[sym] = None

        return new_in_syms

    # Given a cfg_blk, builds the outgoing set of symbols
    def _get_out_syms(
        self,
        cfg_blk: ControlFlowBlock,
        parent: ControlFlowRegion,
        in_syms: dict[ControlFlowBlock, dict[str, Any]],
        out_syms: dict[ControlFlowBlock, dict[str, Any]],
    ) -> dict[str, Any]:
        if isinstance(cfg_blk, LoopRegion):
            new_out_syms = dict(in_syms[cfg_blk])
            for sym in loop_bound_symbols(cfg_blk):
                if sym in new_out_syms:
                    new_out_syms[sym] = None
            return new_out_syms

        elif isinstance(cfg_blk, ConditionalBlock):
            new_out_syms = dict(out_syms[cfg_blk.sub_regions()[0]])
            for b in cfg_blk.sub_regions():
                self._combine_syms(new_out_syms, out_syms[b])

            # Without an else branch, the incoming table is the implicit else.
            has_non_conds = any(c is None for c, _ in cfg_blk.branches)
            if not has_non_conds:
                self._combine_syms(new_out_syms, in_syms[cfg_blk])

            return new_out_syms

        elif isinstance(cfg_blk, SDFGState):
            # Cannot change symbols in SDFGStates
            return in_syms[cfg_blk]

        else:
            # Use sink symbols as outgoing symbols
            sink_nodes = [n for n in cfg_blk.nodes() if cfg_blk.out_degree(n) == 0 and isinstance(n, ControlFlowBlock)]
            if len(sink_nodes) == 0:
                return in_syms[cfg_blk]

            new_out_syms = dict(out_syms[sink_nodes[0]])
            for n in sink_nodes:
                self._combine_syms(new_out_syms, out_syms[n])
            return new_out_syms

    # Given a cfg_blk, updates the symbols in the cfg_blk
    def _update_syms(
        self,
        cfg_blk: ControlFlowBlock,
        parent: ControlFlowRegion,
        in_syms: dict[ControlFlowBlock, dict[str, Any]],
        out_syms: dict[ControlFlowBlock, dict[str, Any]],
    ) -> set[str]:
        new_in_syms = dict(in_syms[cfg_blk])
        new_out_syms = dict(out_syms[cfg_blk])

        new_in_syms = {sym: val for sym, val in new_in_syms.items() if val is not None}
        new_out_syms = {sym: val for sym, val in new_out_syms.items() if val is not None}

        candidates = set(new_in_syms) | set(new_out_syms)
        if not candidates:
            return set()

        out_edges = parent.out_edges(cfg_blk)
        free_edge_sym = {str(s) for edge in out_edges for s in edge.data.free_symbols}
        # A region is only rewritten in its meta code and outgoing edges. If neither reads a
        # candidate, nothing changes, and the free symbols of its whole contents are not needed.
        if not isinstance(cfg_blk, SDFGState) and not (candidates & (meta_read_symbols(cfg_blk) | free_edge_sym)):
            return set()
        free_sym = {str(s) for s in cfg_blk.free_symbols}
        free_before = free_sym | free_edge_sym

        # An acyclic chain converges within ``#symbols`` rounds; the cap stops a cyclic one.
        max_iters = len(new_in_syms) + len(new_out_syms) + 2

        # Folding a loop-carried value into ``while udiff > 0.001`` spins forever.
        loop_carried: set[str] = set()
        if isinstance(cfg_blk, LoopRegion):
            loop_carried = loop_bound_symbols(cfg_blk)

        # A state reaches data through connectors only, so a container name written into tasklet
        # code or a subset stops being a read: the connector is pruned, ``used_symbols`` reports a
        # free symbol and ``arglist`` raises ``KeyError``, or inlining renames the container away.
        # Interstate edges and region meta code carry read memlets, so they stay allowed.
        # A nested SDFG's symbol mapping must keep matching the shapes of the containers connected to it, and those
        # shapes live at SDFG scope, which a state substitution does not reach.
        state_subs = new_in_syms
        if isinstance(cfg_blk, SDFGState):
            pinned = nested_sdfg_shape_symbols(cfg_blk)
            data_bound = self._data_bound.get(cfg_blk.sdfg, set())
            state_subs = {
                s: v for s, v in new_in_syms.items() if s not in pinned and not reads_data(v, cfg_blk.sdfg, data_bound)
            }

        changed = True
        iters = 0
        while changed and iters < max_iters:
            iters += 1
            changed = False
            replaced = False

            # Only what the block still reads: ``replace_in_codeblock`` shadows a name in a C++
            # tasklet by prepending ``auto i = ...;``, and a second round prepends it again.
            if isinstance(cfg_blk, LoopRegion):
                meta_read = meta_read_symbols(cfg_blk)
                subs = {s: v for s, v in new_in_syms.items() if s in meta_read and s not in loop_carried}
            elif isinstance(cfg_blk, ConditionalBlock):
                meta_read = meta_read_symbols(cfg_blk)
                subs = {s: v for s, v in new_in_syms.items() if s in meta_read}
            elif isinstance(cfg_blk, SDFGState):
                subs = {s: v for s, v in state_subs.items() if s in free_sym}
            else:
                subs = {}  # Nested CFGs inherit their parent's symbols
            if subs:
                self._before_modification(self._root)
                replaced = True
                if isinstance(cfg_blk, SDFGState):
                    cfg_blk.replace_dict(subs)
                    self._state_free_symbols.pop(cfg_blk, None)
                else:
                    cfg_blk.replace_meta_accesses(subs)

            # Same rule out: a substitution naming a key of this edge reads its own output.
            for edge in out_edges:
                edge_free = {str(s) for s in edge.data.free_symbols}
                edge_keys = set(edge.data.assignments.keys())
                edge_subs = {
                    s: v for s, v in new_out_syms.items() if s in edge_free and not (free_symbol_names(v) & edge_keys)
                }
                if edge_subs:
                    self._before_modification(self._root)
                    replaced = True
                    edge.data.replace_dict(edge_subs, replace_keys=False)
            if not replaced:
                break

            # The next round starts from what this one leaves behind.
            new_free_sym = {str(s) for s in cfg_blk.free_symbols}
            new_free_edge_sym = {str(s) for edge in out_edges for s in edge.data.free_symbols}
            if free_sym != new_free_sym or free_edge_sym != new_free_edge_sym:
                changed = True
            free_sym, free_edge_sym = new_free_sym, new_free_edge_sym

        # The candidate symbols that are no longer read here were propagated.
        return candidates & (free_before - (free_sym | free_edge_sym))

    def _combine_syms(self, sym1: dict[str, Any], sym2: dict[str, Any]) -> None:
        """Meet of two symbol tables at a join, in place: a symbol survives only when both sides
        agree, since a key absent on one side means no value is known there."""
        for sym, val in sym2.items():
            if sym not in sym1 or sym1[sym] != val:
                sym1[sym] = None
        for sym in sym1:
            if sym not in sym2:
                sym1[sym] = None
