# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later

import ast
import itertools
from collections import ChainMap
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import sympy
from sympy.logic.boolalg import Boolean, BooleanFunction

from dace import SDFG, SDFGState, properties
from dace import data as dt
from dace.frontend.python import astutils
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.analysis import cfg as cfg_analysis
from dace.sdfg.propagation import propagate_memlets_nested_sdfg
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    is_written,
)
from dace.sdfg.type_inference import infer_expr_type
from dace.symbolic import (
    SymbolicType,
    equalize_symbols_across,
    pystr_to_symbolic,
    replace_symbols,
    serialization_symbol_dtypes,
    symbol_replacements,
)
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.constant_table_reads import read_constant_tables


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


def binds_outside(nest: nodes.NestedSDFG, value) -> bool:
    """Whether ``value`` names symbols, and only symbols ``nest``'s symbol mapping binds from outside."""
    names = free_symbol_names(value)
    return bool(names) and names <= nest.symbol_mapping.keys()


@lru_cache(maxsize=16384, typed=True)
def _free_symbol_names(value: str) -> frozenset[str]:
    try:
        return frozenset(str(s) for s in pystr_to_symbolic(value).free_symbols)
    except Exception:
        return frozenset()


@lru_cache(maxsize=16384, typed=True)
def _expression_names(value: str) -> frozenset[str] | None:
    """The names an expression reads, or None if it does not parse."""
    try:
        tree = ast.parse(value.strip(), mode="eval")
    except (SyntaxError, ValueError):
        return None
    return frozenset(node.id for node in ast.walk(tree) if isinstance(node, ast.Name))


def blocks_with_parents(region: AbstractControlFlowRegion) -> Iterator[tuple[ControlFlowBlock, ControlFlowRegion]]:
    """Every ``(block, parent)`` below ``region``, depth first, nested SDFGs excluded."""
    for block in region.nodes():
        yield block, region
        if isinstance(block, AbstractControlFlowRegion):
            yield from blocks_with_parents(block)


def opaque_scalar_names(sdfg: SDFG) -> set[str]:
    """``Scalar`` descriptors of ``sdfg`` whose readers must not propagate. A scalar written here
    changes under the reader. A non-transient scalar of a nested SDFG is a connector the parent
    rewrites per invocation, and folding its value back into control flow undoes the
    ``ScalarToSymbolPromotion`` that put the symbol there; only a never-written argument of the
    top-level SDFG is a read-only parameter."""
    opaque: set[str] = set()
    for state in sdfg.states():
        for n in state.data_nodes():
            if not is_written(state, n):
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


@lru_cache(maxsize=8192, typed=True)
def reads_struct_member(value: str) -> bool:
    """``value`` reads an attribute off a plain name; a callee (``math.floor``) does not count.

    Memoized: pure in the string, and the fixed point re-asks the same handful of texts."""
    try:
        tree = ast.parse(value.strip(), mode="eval")
    except (SyntaxError, ValueError):
        return False
    callees = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    return any(isinstance(node, ast.Attribute) and id(node) not in callees for node in ast.walk(tree))


def assignment_converts(sdfg: SDFG, name: str, value: Any) -> bool:
    """Whether the interstate assignment ``name = value`` may change the value it assigns to ``name``'s type, so that
    ``value`` cannot stand for ``name``. Integers of 32 bits and more hold indices and count as one type."""
    target = sdfg.symbols.get(name)
    if target is None or value is None:
        return False
    text = str(value).strip()
    try:
        constant = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        constant = None
    if isinstance(constant, (int, float, complex)):
        return bool(np.asarray(constant).astype(target.type) != constant)
    arrays = {n: sdfg.arrays[n].dtype for n in free_symbol_names(text) if n in sdfg.arrays}
    source = infer_expr_type(text, ChainMap(arrays, sdfg.symbols))
    if source is None:
        return False
    given, kept = np.dtype(source.type), np.dtype(target.type)
    if np.can_cast(given, kept):
        return False
    return not (given.kind in "iu" and kept.kind in "iu" and kept.itemsize >= 4)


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


def loop_header_targets(loop: LoopRegion) -> set[str]:
    """Symbols assigned by ``loop``'s header: its loop variable, init statement, and update statement."""
    targets = assign_targets(loop.init_statement) | assign_targets(loop.update_statement)
    if loop.loop_variable:
        targets.add(loop.loop_variable)
    return targets


def loop_bound_symbols(loop: LoopRegion) -> set[str]:
    """Symbols a loop rebinds per iteration: its interstate-edge assignments plus what the meta
    code of it and of any loop nested in it binds. ``replace_meta_accesses`` rewrites the init and
    update statements whole, LHS included, so a value known for an iteration variable would spell
    ``(- 1) = ((- 1) + 1)``."""
    bound = {s for e in loop.all_interstate_edges() for s in e.data.assignments.keys()}
    for blk in itertools.chain((loop,), loop.all_control_flow_blocks()):
        if isinstance(blk, LoopRegion):
            bound |= loop_header_targets(blk)
    return bound


def rebound_names(sd: SDFG) -> set[str]:
    """The names ``sd``'s control flow assigns, on an interstate edge or by a loop header."""
    rebound = {lhs for e in sd.all_interstate_edges() for lhs in e.data.assignments}
    for blk in sd.all_control_flow_blocks():
        if isinstance(blk, LoopRegion):
            rebound |= loop_header_targets(blk)
    return rebound


def state_reads(state: SDFGState, memo: dict[SDFGState, set[str]]) -> set[str]:
    """``state.free_symbols`` as names, from ``memo`` when a walk over the same contents already answered."""
    reads = memo.get(state)
    if reads is None:
        reads = memo[state] = {str(s) for s in state.free_symbols}
    return reads


def unread_names(sd: SDFG, names: set[str], memo: dict[SDFGState, set[str]]) -> set[str]:
    """``names`` minus every name a block, region meta code or interstate edge of ``sd`` reads.

    Same answer as subtracting ``blk.free_symbols`` for every block, without its cost: a region's
    free symbols re-walk the whole body once per nesting level, yet only ever report what a state,
    meta code, or an interstate edge inside the region reads (plus the extents of a container that
    edge names). So regions are asked only for a survivor one of their edges reads under the
    ``used_symbols`` spelling, which ``free_symbol_names`` can miss.

    :param memo: :func:`state_reads` memo over ``sd``'s states."""
    remaining = set(names)
    for e in sd.all_interstate_edges():
        for rhs in e.data.assignments.values():
            remaining -= free_symbol_names(rhs)
        if e.data.condition is not None:
            try:
                remaining -= {str(s) for s in e.data.condition.get_free_symbols()}
            except Exception:
                pass
    regions = []
    for blk in sd.all_control_flow_blocks():
        if not remaining:
            return remaining
        if isinstance(blk, AbstractControlFlowRegion):
            remaining -= meta_read_symbols(blk)
            regions.append(blk)
        elif isinstance(blk, SDFGState):
            remaining -= state_reads(blk, memo)
        else:
            remaining -= {str(s) for s in blk.free_symbols}
    if not remaining or not regions:
        return remaining
    region_reads: set[str] = set()
    for region in sd.all_control_flow_regions():
        if region is sd:
            continue
        for e in region.edges():
            edge_reads = e.data.used_symbols(all_symbols=True)
            region_reads |= edge_reads
            for name in edge_reads & sd.arrays.keys():
                region_reads |= {str(s) for s in sd.arrays[name].used_symbols(True)}
    if remaining.isdisjoint(region_reads):
        return remaining
    for region in regions:
        remaining -= {str(s) for s in region.free_symbols}
    return remaining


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


def restate_symbol_mappings(state: SDFGState, values: dict[str, str]) -> None:
    """Replace the symbols ``values`` in what the nested SDFGs of ``state`` map their symbols to, after the shapes of the
    containers connected to them took those values."""
    replacements = symbol_replacements(values)
    for node in state.nodes():
        if values and isinstance(node, nodes.NestedSDFG):
            for name, value in node.symbol_mapping.items():
                node.symbol_mapping[name] = replace_symbols(pystr_to_symbolic(value), replacements)


def connector_shape_symbols(sd: SDFG) -> set[str]:
    """Symbols in the shapes of the connector arrays of a nested ``sd``: the parent's container has that shape, so a
    substitution into the nested descriptor alone would leave the connector describing a window of it."""
    if sd.parent is None:
        return set()
    return {str(s) for desc in sd.arrays.values() if not desc.transient for s in desc.free_symbols}


def scope_bound_names(state: SDFGState) -> set[str]:
    """The names a scope of ``state`` binds: a value naming one means something else inside that scope."""
    sdfg = state.sdfg
    return {name for n in state.nodes() if isinstance(n, nodes.EntryNode) for name in n.new_symbol_names(sdfg, state)}


def reads_data(value, owner: SDFG, data_bound: set[str] = frozenset()) -> bool:
    """``value`` names a data container of ``owner``, or one of its ``data_bound`` symbols."""
    names = free_symbol_names(value)
    arrays = owner.arrays
    return any(name in arrays or name in data_bound for name in names)


def consistent_bindings(sd: SDFG | ControlFlowRegion) -> dict[str, str | None]:
    """Every symbol ``sd``'s interstate edges bind, mapped to the RHS all its binding edges agree
    on -- or ``None`` where they disagree, the binding is self-referential (``i = i + 1``), or a
    loop header or entry scope also binds the symbol.

    Collection only; it says what a symbol IS, not whether substituting it is safe. The
    elimination round below adds its own scope guard on top, and
    :func:`resolve_bindings` reads the same table without mutating anything.
    """
    bindings: dict[str, str | None] = {}
    for e in sd.all_interstate_edges():
        for lhs, rhs in e.data.assignments.items():
            if rhs is None or lhs in free_symbol_names(rhs) or assignment_converts(sd.sdfg, lhs, rhs):
                bindings[lhs] = None
                continue
            if lhs not in bindings:
                bindings[lhs] = rhs
            elif bindings[lhs] is not None and bindings[lhs] != rhs:
                bindings[lhs] = None
    if not bindings:
        return bindings
    for blk in itertools.chain((sd,), sd.all_control_flow_blocks()):
        if isinstance(blk, LoopRegion):
            for lhs in loop_header_targets(blk) & bindings.keys():
                bindings[lhs] = None
        elif isinstance(blk, SDFGState):
            for lhs in scope_bound_names(blk) & bindings.keys():
                bindings[lhs] = None
    return bindings


def resolve_bindings(
    expr: SymbolicType,
    sd: SDFG,
    rounds: int = 8,
    expand_data_reads: bool = False,
    bindings: dict[str, str | None] | None = None,
) -> SymbolicType:
    """``expr`` with every consistently-bound interstate symbol expanded into its RHS, to a fixed
    point (bounded by ``rounds``).

    A QUERY, not a rewrite: it returns a new expression and leaves the SDFG bit-identical.
    :class:`SymbolPropagation` deliberately refuses to substitute a binding whose RHS names a loop
    variable, because ``replace_dict`` would then size a descriptor by it -- so a promoted index
    such as ``__sym_i_times_inc = i * inc`` stays opaque in the graph, and a structural matcher
    asking ``coeff(i)`` about it reads 0, i.e. "loop-invariant". This recovers the relation for the
    matcher without touching the descriptors.

    A binding that is a BARE data read (``bsym = b_scal``, ``bsym = b[i]``) is left alone by
    default: its value is a runtime datum, so for a structural matcher expanding it only renames
    the symbol to a container and answers nothing. A container reached inside a larger expression
    (``i * inc``, ``inc`` a scalar argument) is kept -- that is the spelling the index carried
    before promotion, and the relation to the loop variable is the whole point of asking.

    ``expand_data_reads`` expands those too, for the one caller that gains from it: a solver that
    models the container itself. The frontend materializes the SAME read under a fresh name at
    every use (a branch condition and the subscript it guards each get their own ``idx[i]``
    symbol), so leaving them opaque hands the solver two unrelated variables where the program has
    one value. Expanding restores the identity, and re-indexes it by the loop variable so distinct
    iterations no longer share one opaque symbol.

    :param expr: A symbolic expression (a memlet-subset bound, typically).
    :param sd: The SDFG whose interstate edges carry the bindings.
    :param rounds: Substitution rounds before giving up on a chain.
    :param expand_data_reads: Also expand bindings whose RHS reads a data container.
    :param bindings: A :func:`consistent_bindings` table for ``sd``, to hoist that whole-SDFG walk
        out of a caller's loop; recomputed here when omitted.
    :returns: The expanded expression; unresolved symbols simply stay put.
    """
    if bindings is None:
        bindings = consistent_bindings(sd)
    if not bindings:
        return expr
    resolved = expr
    for _ in range(rounds):
        repl = {}
        for sym in resolved.free_symbols:
            rhs = bindings.get(str(sym))
            if rhs is None:
                continue
            if not expand_data_reads and (is_array_access(rhs) or rhs.strip() in sd.arrays):
                continue
            try:
                repl[sym] = pystr_to_symbolic(rhs)
            except Exception:  # noqa: BLE001 - an unparseable RHS just stays opaque
                continue
        if not repl:
            break
        # A read in place of a condition symbol is a truth value through ``!= 0``; And and Not take nothing else
        conditions = {arg for operation in resolved.atoms(BooleanFunction) for arg in operation.args}
        repl = {
            sym: sympy.Ne(rhs, 0) if sym in conditions and not isinstance(rhs, Boolean) else rhs
            for sym, rhs in repl.items()
        }
        resolved = resolved.xreplace(repl)
    # Each RHS is parsed on its own, so one name can come back as several instances (a plain one
    # beside a stamped one). Merge them: ``coeff`` / ``in free_symbols`` on the result go through
    # identity, and duplicates make both answer wrong without raising.
    return equalize_symbols_across(resolved)[0]


@dataclass(unsafe_hash=True)
@properties.make_properties
@transformation.explicit_cf_compatible
class SymbolPropagation(ppl.Pass):
    """
    Propagates symbols that were assigned to one value forward through the SDFG, reducing the number of overall symbols.
    An element of a constant table is such a value: ``iqx = table[0]`` is a number.
    """

    CATEGORY: str = "Simplification"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Symbols | ppl.Modifies.Edges | ppl.Modifies.Nodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified != ppl.Modifies.Nothing

    def apply_pass(self, sdfg: SDFG, _) -> set[str] | None:
        # A substituted name is parsed from a string; without the declared dtypes it would come back as a default-int
        # instance beside the declared one, and one memlet would then hold the name at two dtypes.
        declared = {name: dtype for nested in sdfg.all_sdfgs_recursive() for name, dtype in nested.symbols.items()}
        with serialization_symbol_dtypes(declared):
            tables = read_constant_tables(sdfg)
            propagated = self.propagate(sdfg)
        return set() if tables and propagated is None else propagated

    def propagate(self, sdfg: SDFG) -> set[str] | None:
        # Assumption: Symbols can only change in InterStateEdges

        # The invariant check at the end costs two whole-SDFG walks. Arm the "before" half lazily,
        # from the first site that is about to rewrite something; a pass that rewrites nothing
        # cannot introduce a free symbol, so it pays for neither walk.
        self._invariant_sdfg = sdfg
        self._before_free: set[str] | None = None
        # What each state reads, for the span of this run: only ``_update_syms`` rewrites a state, and it renews the
        # entry; a substitution into a descriptor reaches the states of that SDFG through their access nodes.
        self._state_reads: dict[SDFGState, set[str]] = {}

        # A table never crosses a nested SDFG, so one no edge assigns in has nothing to know, propagate or drop.
        binding_sdfgs = [
            sd for sd in sdfg.all_sdfgs_recursive() if any(e.data.assignments for e in sd.all_interstate_edges())
        ]
        all_cfg_blks = {block: parent for sd in binding_sdfgs for block, parent in blocks_with_parents(sd)}

        # Live only for the fixed point below, which is a pure query -- rewriting starts at
        # ``_update_syms``, which may rewrite an init/update LHS and so change the answer.
        self._loop_bound_cache: dict[int, set[str]] | None = {}

        # An unwritten Scalar of the top-level SDFG is read-only and propagates like a symbol.
        self._opaque_scalars: dict[SDFG, set[str]] = {}
        # Views are seen as pointers. Descriptors do not change until the fixed point is reached.
        self._view_names: dict[SDFG, set[str]] = {}
        # Symbols an enclosing SDFG binds to data stand for that data in a state
        self._data_bound: dict[SDFG, set[str]] = {}
        for sd in binding_sdfgs:
            self._data_bound[sd] = sdutil.data_bound_symbols(sd)
            self._opaque_scalars[sd] = opaque_scalar_names(sd)
            self._view_names[sd] = {name for name, desc in sd.arrays.items() if isinstance(desc, dt.View)}

        in_syms = {cfg_blk: {} for cfg_blk in all_cfg_blks.keys()}
        out_syms = {cfg_blk: {} for cfg_blk in all_cfg_blks.keys()}

        # Perform a forward fixed-point iteration to propagate symbols, in execution order: a value
        # then travels the length of a chain per sweep instead of one block per sweep, which is what
        # made the sweep count scale with the depth of the CFG. ConstantPropagation orders its own
        # fixed point the same way.
        ordered_blks = self._execution_order(binding_sdfgs, all_cfg_blks)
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

        self._loop_bound_cache = None  # rewriting starts here; the memo is no longer sound

        # An honest return set is what lets a FixedPointPipeline converge.
        propagated: set[str] = set()
        # The nested SDFGs where a name the nest assigns itself became one its symbol mapping binds outside, innermost
        # first: their connector memlets were propagated while that name stood in their subsets, which widened them
        # to the whole container (an inlined one-iteration lane map's ``i = i_lane``), and now they can say where.
        rewritten: dict[SDFG, int] = {}
        for cfg_blk, parent in all_cfg_blks.items():
            names = self._update_syms(cfg_blk, parent, in_syms, out_syms)
            nest = cfg_blk.sdfg.parent_nsdfg_node
            if nest is not None and any(binds_outside(nest, in_syms[cfg_blk].get(name)) for name in names):
                rewritten.setdefault(cfg_blk.sdfg, len(rewritten))
            propagated |= names
        # Substitution leaves the defining assignment behind; sweep to a fixed point.
        eliminated = self._eliminate_dead_iedge_assignments(binding_sdfgs)
        if eliminated:
            propagated |= eliminated
        for nested in reversed(rewritten):
            propagate_memlets_nested_sdfg(nested.parent_sdfg, nested.parent, nested.parent_nsdfg_node)

        # A new free symbol means a value rendered into a name that does not resolve.
        if self._before_free is not None:
            new_free: set[str] = {str(s) for s in sdfg.free_symbols} - self._before_free
            if new_free:
                raise ValueError(
                    f"SymbolPropagation introduced free symbol(s) {sorted(new_free)}: a propagated "
                    f"value rendered to an unresolvable name. Symbol propagation must only eliminate "
                    f"symbols, never introduce them."
                )
        self._before_free = self._invariant_sdfg = None  # dropped with the rewrite span it brackets
        self._state_reads = {}

        return propagated or None

    def _arm_invariant(self, owner: SDFG) -> None:
        """Snapshot the SDFG's free symbols for the end-of-pass invariant, once per invocation.

        Called immediately before each rewrite, so the first non-empty one takes it: every
        replacement before that was empty, and an empty replacement can renormalize a property
        value but can neither add nor drop a name. A rewrite below a nested SDFG does not arm it:
        the free symbols of the top SDFG read a nested SDFG through its symbol mapping alone.

        :param owner: The SDFG whose contents are about to be rewritten."""
        if self._before_free is None and owner is self._invariant_sdfg:
            self._before_free = {str(s) for s in owner.free_symbols}

    def _eliminate_dead_iedge_assignments(self, sdfgs: list[SDFG]) -> set[str]:
        """Drop interstate-edge assignments whose LHS is no longer referenced anywhere."""
        removed: set[str] = set()
        # What an SDFG reads does not depend on eliminations in its parent or in its nested SDFGs
        # (a nested SDFG is read through its whole symbol mapping), so each SDFG is swept to its
        # own fixed point rather than all of them until none changes.
        for sd in sdfgs:
            while True:
                this_round = self._eliminate_round(sd)
                if not this_round:
                    break
                removed |= this_round
        return removed

    def _eliminate_round(self, sd: SDFG) -> set[str]:
        """One sweep across ``sd`` (not its nested SDFGs); descriptors go first, since
        ``free_symbols`` pulls shape symbols through the access nodes.

        :returns: The symbols it substituted into a descriptor or dropped an assignment of."""
        # Nothing binds a symbol here: there is neither a substitution to make nor an
        # assignment to drop, and both whole-SDFG walks below would be pure overhead.
        if not any(e.data.assignments for e in sd.all_interstate_edges()):
            return set()
        # Propagatable: every binding edge agrees, and the RHS is not self-referential.
        bindings = consistent_bindings(sd)
        # ``replace_dict`` also rewrites descriptor shapes, which live at SDFG scope, so
        # ``K = i + 1`` would size a transient by a loop variable and allocate it outside.
        candidates = {sym: rhs for sym, rhs in bindings.items() if rhs is not None and not is_array_access(rhs)}
        # The substitution reaches descriptors only, so a key none of them names rewrites nothing.
        if candidates:
            shape_names = {str(s) for desc in sd.arrays.values() for s in desc.free_symbols}
            pinned = connector_shape_symbols(sd)
            candidates = {sym: rhs for sym, rhs in candidates.items() if sym in shape_names and sym not in pinned}
        safe_subs = {}
        if candidates:
            constants = set(sd.constants_prop.keys())
            rhs_names = {sym: free_symbol_names(rhs) for sym, rhs in candidates.items()}
            # A descriptor sees one value of a name, so a name the control flow rebinds never qualifies, free or not.
            rebound = rebound_names(sd)
            # Declared and neither data nor rebound is free without a walk; only what that leaves open pays for one.
            invariant = (set(sd.symbols.keys()) - sd.arrays.keys() - rebound) | constants
            if not all(names <= invariant for names in rhs_names.values()):
                invariant = ({str(s) for s in sd.free_symbols} - rebound) | constants
            safe_subs = {sym: candidates[sym] for sym, names in rhs_names.items() if names <= invariant}

        if safe_subs:
            self._arm_invariant(sd)
            # The state substitution left the names these shapes use in the symbol mappings of the nested SDFGs
            restated = {state: nested_sdfg_shape_symbols(state) & safe_subs.keys() for state in sd.states()}
            sd.replace_dict(safe_subs, replace_keys=False, replace_in_graph=False)
            for state, names in restated.items():
                restate_symbol_mappings(state, {name: safe_subs[name] for name in names})
            for state in sd.states():
                self._state_reads.pop(state, None)

        targets = {lhs for e in sd.all_interstate_edges() for lhs in e.data.assignments}
        unread = unread_names(sd, targets, self._state_reads)

        sd_eliminated: set[str] = set()
        if unread:
            for e in sd.all_interstate_edges():
                for lhs in list(e.data.assignments.keys()):
                    if lhs in unread:
                        self._arm_invariant(sd)
                        del e.data.assignments[lhs]
                        sd_eliminated.add(lhs)
        # Drop orphaned declarations, else nested-SDFG validation demands the symbol.
        if sd_eliminated:
            still_bound = {k for ie in sd.all_interstate_edges() for k in ie.data.assignments.keys()}
            for name in sd_eliminated:
                if name in sd.symbols and name not in still_bound:
                    sd.remove_symbol(name)
        return sd_eliminated | safe_subs.keys()

    # Given a cfg_blk, builds the incoming set of symbols
    def _execution_order(self, sdfgs: list[SDFG], all_cfg_blks: dict[ControlFlowBlock, ControlFlowRegion]):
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

        for sd in sdfgs:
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
                if rv is not None and (free_symbol_names(rv) & edge_keys or assignment_converts(owner, k, v)):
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
                new_in_syms = self._without_loop_bound(new_in_syms, parent)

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
            return self._without_loop_bound(in_syms[cfg_blk], cfg_blk)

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

    def _loop_bound_symbols(self, loop: LoopRegion) -> set[str]:
        """:func:`loop_bound_symbols`, memoized per loop while the memo is armed."""
        cache = self._loop_bound_cache
        if cache is None:
            return loop_bound_symbols(loop)
        bound = cache.get(id(loop))
        if bound is None:
            bound = loop_bound_symbols(loop)
            cache[id(loop)] = bound
        return bound

    def _without_loop_bound(self, table: dict[str, Any], loop: LoopRegion) -> dict[str, Any]:
        """``table`` past ``loop``'s entry: neither a symbol the loop rebinds nor a value naming one stays known."""
        bound = self._loop_bound_symbols(loop)
        return {
            k: None if k in bound or (v is not None and free_symbol_names(v) & bound) else v for k, v in table.items()
        }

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
        # One free-symbol walk per round, carried across it: the snapshot taken after a round's
        # rewrites is what the next round reads, and it is also the "before" of the first round.
        is_state = isinstance(cfg_blk, SDFGState)
        free_sym = state_reads(cfg_blk, self._state_reads) if is_state else {str(s) for s in cfg_blk.free_symbols}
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
            scoped = scope_bound_names(cfg_blk)
            data_bound = self._data_bound.get(cfg_blk.sdfg, set())
            state_subs = {
                s: v
                for s, v in new_in_syms.items()
                if s not in pinned and not reads_data(v, cfg_blk.sdfg, data_bound) and not free_symbol_names(v) & scoped
            }

        iters = 0
        while iters < max_iters:
            iters += 1

            # Only what the block still reads: ``replace_in_codeblock`` shadows a name in a C++
            # tasklet by prepending ``auto i = ...;``, and a second round prepends it again.
            replace = None
            if isinstance(cfg_blk, LoopRegion):
                meta_read = meta_read_symbols(cfg_blk)
                blk_subs = {
                    s: v
                    for s, v in new_in_syms.items()
                    if s in meta_read and s not in loop_carried and not free_symbol_names(v) & loop_carried
                }
                replace = cfg_blk.replace_meta_accesses
            elif isinstance(cfg_blk, ConditionalBlock):
                meta_read = meta_read_symbols(cfg_blk)
                blk_subs = {s: v for s, v in new_in_syms.items() if s in meta_read}
                replace = cfg_blk.replace_meta_accesses
            elif isinstance(cfg_blk, SDFGState):
                blk_subs = {s: v for s, v in state_subs.items() if s in free_sym}
                replace = cfg_blk.replace_dict
            else:
                blk_subs = {}  # Nested CFGs inherit their parent's symbols
            substituted = bool(blk_subs)
            if substituted:
                self._arm_invariant(cfg_blk.sdfg)
            if replace is not None:
                replace(blk_subs)

            # Same rule out: a substitution naming a key of this edge reads its own output.
            for edge in out_edges:
                edge_free = {str(s) for s in edge.data.free_symbols}
                edge_keys = set(edge.data.assignments.keys())
                edge_subs = {
                    s: v for s, v in new_out_syms.items() if s in edge_free and not (free_symbol_names(v) & edge_keys)
                }
                if edge_subs:
                    substituted = True
                    self._arm_invariant(cfg_blk.sdfg)
                edge.data.replace_dict(edge_subs, replace_keys=False)

            # An empty replacement can renormalize a property value but can neither add nor drop a
            # name, so with nothing substituted the snapshots above still describe the block.
            if not substituted:
                break
            new_free_sym = {str(s) for s in cfg_blk.free_symbols}
            if is_state:
                self._state_reads[cfg_blk] = new_free_sym
            new_free_edge_sym = {str(s) for edge in out_edges for s in edge.data.free_symbols}
            settled = free_sym == new_free_sym and free_edge_sym == new_free_edge_sym
            free_sym, free_edge_sym = new_free_sym, new_free_edge_sym
            if settled:
                break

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
