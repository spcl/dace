# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Break loop-carried write-after-read anti-dependences by snapshotting the read array.

Only sound for pure WAR with no RAW: read-behind true recurrences must stay sequential. The pass
renames when every affine point read/write pair is WAR or non-aliasing; ``forward_reads=True``
instead breaks individual purely read-ahead edges, leaving same-index reads live. Runs after
``DistributeLoops`` so distribution removes anti-dependences before paying for a snapshot.
"""

import copy
import zlib
from functools import lru_cache
from typing import Any

import sympy
from ordered_set import OrderedSet

from dace import Memlet, data, dtypes, properties, subsets, symbolic
from dace.sdfg import SDFG, nodes, propagation
from dace.sdfg import tasklet_utils as tutil
from dace.sdfg.analysis import cfg as cfg_analysis
from dace.sdfg.replace import replace_dict
from dace.sdfg.state import LoopRegion, SymbolResolver, is_read, is_written
from dace.symbolic import as_basic, as_expr
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes import parse_or_none
from dace.transformation.passes.analysis import canon_stats, loop_analysis, smt_dependence
from dace.transformation.passes.canonicalize.guard_values import loop_guard_values
from dace.transformation.passes.canonicalize.guards import attached
from dace.transformation.passes.loop_fission import single_compute_state
from dace.transformation.passes.loop_specialization import specialize_loop_under_relations
from dace.transformation.passes.parallelization.facts import SolverFacts
from dace.transformation.passes.scalar_fission import rename_memlet_tree
from dace.transformation.passes.symbol_propagation import consistent_bindings, resolve_bindings


def _subset_key(subset):
    """Hashable ``ndrange`` key for deduplicating subsets, falling back to ``str`` if bounds are unhashable."""
    if subset is None:
        return None
    key = tuple(subset.ndrange())
    try:
        hash(key)
    except TypeError:
        return str(subset)
    return key


def _smt_loop_bounds(loop):
    """``(start, end, stride)`` of ``loop``; any ``None`` means the SMT query cannot be posed."""
    return (
        loop_analysis.get_init_assignment(loop),
        loop_analysis.get_loop_end(loop),
        loop_analysis.get_loop_stride(loop),
    )


def reparsed_index(raw):
    """A memlet bound re-read through DaCe's parser, normalizing division and symbol dtypes.

    Do not memoize on ``raw``: cached symbols carry the caller scope's dtypes and mismatch another SDFG.
    """
    return symbolic.pystr_to_symbolic(str(raw))


@lru_cache(maxsize=8192, typed=True)
def _index_under_bindings(expr, bindings):
    """``expr`` with loop iedge bindings inlined; memoized on pair tuples across the read/write cross product."""
    return symbolic.simplify(expr.subs(dict(bindings)))


@lru_cache(maxsize=8192, typed=True)
def _is_identically_zero(diff) -> bool:
    """Whether ``diff`` is zero, using exact polynomial ``expand`` and falling back to ``simplify`` otherwise."""
    expanded = sympy.expand(diff)
    if expanded.is_zero:
        return True
    if expanded.is_polynomial(*expanded.free_symbols):
        return False
    return symbolic.simplify(diff) == 0


def provably_nonnegative_offset(expr, facts: symbolic.Facts) -> bool:
    """Whether ``expr >= 0`` under loop facts: read-ahead offsets rename, while ``K - M`` stays undecidable/refused."""
    try:
        return symbolic.provably_nonnegative(expr, facts)
    except (AttributeError, TypeError):
        return False


def provably_nonpositive_offset(expr, facts: symbolic.Facts) -> bool:
    """Whether ``expr <= 0`` under loop facts, separating provable read-behind from undecidable offsets."""
    return provably_nonnegative_offset(-expr, facts)


def referenced_arrays(expr) -> set[str]:
    """Data containers read by ``expr``; the solver assumes immutable arrays and refuses written ones."""
    names: set[str] = set()
    for node in sympy.preorder_traversal(expr):
        if isinstance(node, symbolic.Subscript):
            names.add(str(node.args[0]))
        elif isinstance(node, sympy.Indexed):
            names.add(str(node.base))
    return names


def array_sourced_symbols(sdfg: SDFG) -> set[str]:
    """Transitively data-sourced interstate symbols; runtime values do not inherit nonnegative symbol assumptions."""
    bindings = {
        lhs: symbolic.pystr_to_symbolic(rhs)
        for e in sdfg.all_interstate_edges()
        for lhs, rhs in e.data.assignments.items()
    }
    sourced: set[str] = set()
    changed = True
    while changed:
        changed = False
        for lhs, rhs in bindings.items():
            if lhs in sourced or not isinstance(rhs, sympy.Basic):
                continue
            reads = referenced_arrays(rhs) | {s.name for s in rhs.free_symbols}
            if reads & (sourced | sdfg.arrays.keys()):
                sourced.add(lhs)
                changed = True
    return sourced


def loop_bindings(sdfg: SDFG, loop: LoopRegion) -> dict[str, str | None]:
    """The interstate bindings of ``sdfg`` plus the value of each guard scalar ``loop`` fills: a guard reads that
    scalar where the frontend's symbol read the same element, so both resolve to the read."""
    return {**consistent_bindings(sdfg), **loop_guard_values(sdfg, loop)}


def written_data(loop: LoopRegion) -> set[str]:
    """Every data container written anywhere in ``loop``'s body."""
    written: set[str] = set()
    for st in loop.states():
        for n in st.data_nodes():
            for e in st.in_edges(n):
                if e.data is not None and not e.data.is_empty():
                    written.add(n.data)
                    break
    return written


def point_index(subset):
    """The single index of a one-dimensional point subset, or ``None``."""
    nd = list(subset.ndrange())
    if len(nd) != 1:
        return None
    rb, re_, _ = nd[0]
    if rb != re_:
        return None
    return reparsed_index(rb)


@properties.make_properties
class BreakAntiDependence(ppl.Pass):
    """Snapshot-rename loops with a pure WAR anti-dependence so they can map."""

    CATEGORY: str = "Optimization Preparation"

    forward_reads = properties.Property(
        dtype=bool,
        default=False,
        desc="Break a read-ahead EDGE even when the array's other reads are true dependences, so the "
        "read-ahead stops binding two otherwise-independent statements (TSVC s1244).",
    )

    def __init__(self, forward_reads: bool = False) -> None:
        super().__init__()
        self.forward_reads = forward_reads
        #: The carried offsets of one loop whose sign the classification could not decide.
        self._unproven_offsets: list = []
        #: Index arrays a branch around the loop being renamed has checked to be positive
        self._positive: frozenset[str] = frozenset()
        #: The facts a loop's offsets are asked under, per loop, for one pass run.
        self._facts_memo: dict = {}
        #: What z3 may assume in a loop's queries, per loop, for one pass run.
        self._solver_facts: dict = {}
        #: Shared by the loops asked until one is rewritten; ``None`` while a loop is
        self._symbols: SymbolResolver | None = None

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self):
        return set()

    @staticmethod
    def _loops(sdfg: SDFG):
        return [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable]

    def _safe_stride(self, loop: LoopRegion, sdfg: SDFG) -> bool:
        """True for forward or symbolic strides; symbolic positivity is deferred to runtime offset guards."""
        stride = loop_analysis.get_loop_stride(loop)
        if stride is None:
            return False
        try:
            v = int(symbolic.evaluate(stride, sdfg.constants))
            return v > 0
        except (TypeError, ValueError):
            # Symbolic stride: defer the positivity check to the runtime guard.
            return True

    def dep_class(self, read, write, ivar, loop=None, sdfg=None, iedge_subs=None, facts=None):
        """Classify affine point read/write dependence under unit-stride ``ivar``.

        Returns ``('WAR', None)``, ``('WAR_symbolic', expr)``, ``('WAR_indirected', arr)``,
        ``('RAW', None)``, ``('none', None)``, ``('invariant', None)`` (always aliases at a
        loop-invariant location), or ``('complex', None)`` for refusal.
        """
        isym = symbolic.pystr_to_symbolic(ivar)
        rr, wr = list(read.ndrange()), list(write.ndrange())
        if len(rr) != len(wr):
            return ("complex", None)
        # Inline loop iedge bindings so subsets match the actual iterator directly.
        if iedge_subs is None:
            iedge_subs = self._collect_iedge_substitutions(loop, isym, sdfg) if loop is not None else {}
        bindings = tuple(iedge_subs.items())
        carried_offset = None
        for (rb, re_, _), (wb, we_, _) in zip(rr, wr):
            if rb != re_ or wb != we_:
                return ("complex", None)  # not a single-element (point) access
            rb = reparsed_index(rb)
            wb = reparsed_index(wb)
            if bindings:
                rb = _index_under_bindings(rb, bindings)
                wb = _index_under_bindings(wb, bindings)
            r_has = isym in as_basic(rb).free_symbols
            w_has = isym in as_basic(wb).free_symbols
            if not r_has and not w_has:
                if not _is_identically_zero(rb - wb):
                    # Different constants never alias; ``b[K]`` and ``b[M]`` may
                    return ("none", None) if as_basic(rb - wb).is_number else ("complex", None)
                continue
            # Decompose wb as alpha*isym + beta (alpha in {+1, -1}); simplify only if isym remains.
            wb_minus_i = wb - as_expr(isym)
            if (
                isym not in as_basic(wb_minus_i).free_symbols
                or isym not in as_basic(symbolic.simplify(wb_minus_i)).free_symbols
            ):
                alpha = 1
            else:
                wb_plus_i = wb + as_expr(isym)
                if (
                    isym not in as_basic(wb_plus_i).free_symbols
                    or isym not in as_basic(symbolic.simplify(wb_plus_i)).free_symbols
                ):
                    alpha = -1
                else:
                    return ("complex", None)
            if carried_offset is not None:
                return ("complex", None)  # more than one carried dimension
            carried_offset = symbolic.simplify(rb - wb)
            # Iteration-time offset is carried_offset / alpha; multiply by alpha to normalize sign tests.
            carried_offset = symbolic.simplify(alpha * carried_offset)
            # TODO(break-anti-dep): alpha=-1 post-NNS loops still carry reverse rebinding, blocking LoopToMap.
        if carried_offset is None:
            # Same loop-invariant location aliases every iteration; report invariant, not none.
            return ("invariant", None)
        if loop is not None and self.beyond_every_trip(loop, carried_offset, facts):
            return ("none", None)
        if as_basic(carried_offset).is_number:
            if carried_offset > 0:
                return ("WAR", None)
            if carried_offset < 0:
                return ("RAW", None)
            return ("none", None)
        # Symbolic offset: no isym (guarded WAR), isym in arr[isym] (indirected), or complex.
        if isym not in as_basic(carried_offset).free_symbols:
            if sdfg is not None and loop is not None:
                offset_names = {s.name for s in as_basic(carried_offset).free_symbols}
                # a[i + y] with y := arr[i] is sound only if every arr element is positive.
                if as_basic(carried_offset).is_Symbol:
                    arr = self._indirection_array(loop, str(carried_offset), str(isym), sdfg)
                    if arr is not None:
                        return ("WAR_indirected", arr)
                if offset_names & array_sourced_symbols(sdfg):
                    return ("complex", None)  # data-sourced offset has no assumed sign
            if facts is None:
                facts = self.offset_facts(loop, sdfg)
            if provably_nonnegative_offset(carried_offset, facts):
                return ("WAR_symbolic", carried_offset)
            if provably_nonpositive_offset(carried_offset, facts):
                return ("RAW", None)  # provable read-behind recurrence
            self._unproven_offsets.append(carried_offset)
            # Undecidable offset (K - M) stays sequential but is not proven RAW, so fusion refuses it.
            return ("complex", None)
        if loop is not None and sdfg is not None:
            arr = self._try_recognize_indirected(carried_offset, isym, loop, sdfg)
            if arr is not None:
                return ("WAR_indirected", arr)
        return ("complex", None)

    def beyond_every_trip(self, loop: LoopRegion, offset, facts: symbolic.Facts | None) -> bool:
        """Whether an iteration-time ``offset`` spans more than ``loop``'s whole unit-stride range: the access it
        reaches is one no iteration makes (``a[i] = a[i + N // 2]`` for ``i < N // 2``), so it never aliases."""
        start, end, stride = _smt_loop_bounds(loop)
        if start is None or end is None or stride is None or not symbolic.provably_equal(stride, 1):
            return False
        if facts is None:
            facts = self.offset_facts(loop, None)
        span = symbolic.simplify(end - start)
        return any(provably_nonnegative_offset(symbolic.simplify(o - span - 1), facts) for o in (offset, -offset))

    def _smt_dep_class(
        self,
        read,
        write,
        loop: LoopRegion,
        sdfg: SDFG,
        read_state,
        internal_syms: set[str],
        written: set[str],
        bindings=None,
        loop_bounds=None,
    ):
        """SMT fallback for ``dep_class`` returning only ``WAR`` or ``none``, else ``complex``.

        Requires loop-invariant free symbols and no loop-written container in the index.
        """
        if not smt_dependence.has_z3() or read_state is None:
            return ("complex", None)
        rb, wb = point_index(read), point_index(write)
        if rb is None or wb is None:
            return ("complex", None)
        ivar = loop.loop_variable
        guard = cfg_analysis.collect_enclosing_conditions(read_state, stop=loop)
        if bindings is None:
            bindings = loop_bindings(sdfg, loop)
        exprs = [resolve_bindings(e, sdfg, expand_data_reads=True, bindings=bindings) for e in (rb, wb, guard)]
        for e in exprs:
            if ({str(sym) for sym in as_basic(e).free_symbols} - {ivar}) & internal_syms:
                return ("complex", None)
            if referenced_arrays(e) & written:
                return ("complex", None)
        rb, wb, guard = exprs
        if loop_bounds is None:
            loop_bounds = _smt_loop_bounds(loop)
        start, end, stride = loop_bounds
        if start is None or end is None or stride is None:
            return ("complex", None)
        read_guard = None if guard is sympy.true else guard
        if loop not in self._solver_facts:
            self._solver_facts[loop] = SolverFacts(loop, self.offset_facts(loop, sdfg), set(internal_syms))
        facts = self._solver_facts[loop]
        with canon_stats.timed("z3", loop):
            ahead = smt_dependence.prove_read_ahead(
                rb, wb, ivar, start, end, stride, read_guard=read_guard, facts=facts
            )
        if ahead is not True:
            return ("complex", None)
        # If no later iteration writes it either, the accesses never alias: 'none', not 'WAR'.
        with canon_stats.timed("z3", loop):
            late = smt_dependence.prove_no_write_after_read(
                rb, wb, ivar, start, end, stride, read_guard=read_guard, facts=facts
            )
        return ("none", None) if late is True else ("WAR", None)

    def _walk_back_symbol_def(self, loop: LoopRegion, sym_name: str):
        """RHS of the first loop-body interstate assignment to ``sym_name``, or ``None``; use each state's parent graph."""
        for st in loop.states():
            parent = st.parent_graph
            if parent is None:
                continue
            for e in parent.in_edges(st):
                if e.data is not None and sym_name in (e.data.assignments or {}):
                    return e.data.assignments[sym_name]
        return None

    def _collect_iedge_substitutions(self, loop: LoopRegion, isym=None, sdfg: SDFG | None = None):
        """Pure iterator re-expression bindings for WAR matching, excluding data-read chains and out-of-scope symbols."""
        # In-scope names: iterator, SDFG symbols, and data containers.
        in_scope: set = set()
        if sdfg is not None:
            in_scope.update(sdfg.symbols.keys())
            in_scope.update(sdfg.arrays.keys())
        if isym is not None:
            in_scope.add(str(isym))
        # Collect candidates and taint those reading arrays, directly or transitively.
        candidates = {}
        tainted_syms = set()
        for e in loop.all_interstate_edges():
            for lhs, rhs in (e.data.assignments or {}).items():
                rhs_str = str(rhs)
                if "[" in rhs_str:
                    tainted_syms.add(lhs)
                    continue
                expr = parse_or_none.parse_or_none(rhs_str)
                if expr is not None:
                    candidates[lhs] = expr
        # Transitive taint propagation: if any candidate's RHS references a
        # tainted symbol, the candidate becomes tainted too.
        changed = True
        while changed:
            changed = False
            for lhs, expr in list(candidates.items()):
                if lhs in tainted_syms:
                    continue
                if any(str(s) in tainted_syms for s in expr.free_symbols):
                    tainted_syms.add(lhs)
                    changed = True
        # Keep untainted iterator re-expressions; opaque renames would erase indirected-gather chains.
        subs = {}
        all_binding_names = set(candidates.keys())
        isym_str = str(isym) if isym is not None else None
        for lhs, expr in candidates.items():
            if lhs in tainted_syms:
                continue
            if symbolic.pystr_to_symbolic(lhs) in expr.free_symbols:
                continue
            unknown = [s for s in expr.free_symbols if str(s) not in in_scope and str(s) not in all_binding_names]
            if unknown:
                continue
            # Inline only bindings mentioning the iterator.
            if isym_str is not None and isym_str not in (str(s) for s in expr.free_symbols):
                continue
            subs[symbolic.pystr_to_symbolic(lhs)] = expr
        return subs

    def _try_recognize_indirected(self, offset_expr, isym, loop: LoopRegion, sdfg: SDFG) -> str | None:
        """Recognize ``a[i + arr[i]]`` offset chains returning ``arr``, or ``None`` if unmatched."""
        import ast

        isym_name = str(isym)

        # 1. offset_expr must contain exactly one non-isym free symbol.
        free = list(offset_expr.free_symbols)
        non_isym = [s for s in free if str(s) != isym_name]
        if len(non_isym) != 1:
            return None
        sym1 = non_isym[0]
        # Offset must reduce to sym1 - isym (i.e. the read is ``sym1``).
        if symbolic.simplify(offset_expr - sym1 + isym) != 0:
            return None

        # 2. Walk back sym1 to its SDFG scalar container.
        sym1_def = self._walk_back_symbol_def(loop, str(sym1))
        if sym1_def is None:
            return None
        scalar_name = sym1_def.strip()
        if scalar_name not in sdfg.arrays:
            return None

        # 3. Find the tasklet that writes ``scalar_name`` inside the loop body.
        writer_tasklet = None
        for st in loop.states():
            for n in st.nodes():
                if isinstance(n, nodes.AccessNode) and n.data == scalar_name and is_written(st, n):
                    for e in st.in_edges(n):
                        if isinstance(e.src, nodes.Tasklet):
                            writer_tasklet = (e.src, st)
                            break
                if writer_tasklet is not None:
                    break
            if writer_tasklet is not None:
                break
        if writer_tasklet is None:
            return None
        tasklet, _ = writer_tasklet

        # 4. Parse the tasklet body: must be ``__out = (isym + Y)`` (possibly with
        #    a type cast around Y).
        try:
            tree = ast.parse((tasklet.code.as_string or "").strip())
        except SyntaxError:
            return None
        if not tree.body or not isinstance(tree.body[0], ast.Assign):
            return None
        rhs = tree.body[0].value
        if not isinstance(rhs, ast.BinOp) or not isinstance(rhs.op, ast.Add):
            return None

        # Strip only recognized integer casts, never intrinsics that would misread a guarded offset.
        int_cast_callees = frozenset(
            {"int", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "intc", "intp"}
        )

        def _strip_casts(node):
            while isinstance(node, ast.Call):
                fn = node.func
                name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else None)
                if name not in int_cast_callees or len(node.args) != 1:
                    return node  # not a recognised int cast -> leave as-is (won't match the iterator)
                node = node.args[0]
            return node

        y_node = None
        has_i = False
        for side in (rhs.left, rhs.right):
            stripped = _strip_casts(side)
            if isinstance(stripped, ast.Name) and stripped.id == isym_name:
                has_i = True
            else:
                y_node = stripped
        if not (has_i and y_node is not None):
            return None
        if not isinstance(y_node, ast.Name):
            return None
        y_name = y_node.id

        # 5. Walk back ``y_name`` to find ``arr[isym]``.
        return self._indirection_array(loop, y_name, isym_name, sdfg)

    def _indirection_array(self, loop: LoopRegion, sym_name: str, isym_name: str, sdfg: SDFG) -> str | None:
        """The array ``arr`` if the loop binds ``sym_name := arr[isym]`` on an interstate edge, else ``None``."""
        import ast

        y_def = self._walk_back_symbol_def(loop, sym_name)
        if y_def is None:
            return None
        try:
            y_tree = ast.parse(y_def)
        except SyntaxError:
            return None
        if not y_tree.body or not isinstance(y_tree.body[0], ast.Expr):
            return None
        sub = y_tree.body[0].value
        if not isinstance(sub, ast.Subscript) or not isinstance(sub.value, ast.Name):
            return None
        arr_name = sub.value.id
        # Guard is emitted before the loop; a loop-written array is not the checked value.
        if arr_name not in sdfg.arrays or arr_name in written_data(loop):
            return None
        if not (isinstance(sub.slice, ast.Name) and sub.slice.id == isym_name):
            return None
        return arr_name

    @staticmethod
    def _loop_internal_symbols(loop: LoopRegion) -> set[str]:
        """Loop variable plus nested map parameters and nested loop variables; offsets naming them are not invariant."""
        internal: set[str] = set()
        if loop.loop_variable:
            internal.add(loop.loop_variable)
        for st in loop.states():
            for n in st.nodes():
                if isinstance(n, nodes.MapEntry):
                    internal.update(str(p) for p in n.map.params)
        for cfr in loop.all_control_flow_regions():
            if isinstance(cfr, LoopRegion) and cfr is not loop and cfr.loop_variable:
                internal.add(cfr.loop_variable)
        return internal

    def _renamable_arrays(self, loop: LoopRegion, sdfg: SDFG):
        """Arrays in ``loop`` with pure WAR read-ahead pattern, as ``(name, symbolic_guards, array_guards)``."""
        # Deduplicate subsets by ndrange; identical ndranges classify identically.
        reads: dict[str, dict[Any, Any]] = {}
        read_states: dict[str, dict[Any, Any]] = {}
        writes: dict[str, dict[Any, Any]] = {}
        for st in loop.states():
            for n in st.data_nodes():
                if not isinstance(sdfg.arrays.get(n.data), data.Array):
                    continue
                for e in st.out_edges(n):
                    if e.data is not None and not e.data.is_empty():
                        sub = e.data.get_src_subset(e, st) or e.data.subset
                        reads.setdefault(n.data, {}).setdefault(_subset_key(sub), sub)
                        # The state a read sits in is what carries its branch guards, which the
                        # SMT fallback below needs and the affine matcher never looks at.
                        read_states.setdefault(n.data, {}).setdefault(_subset_key(sub), st)
                for e in st.in_edges(n):
                    if e.data is not None and not e.data.is_empty():
                        sub = e.data.get_dst_subset(e, st) or e.data.subset
                        writes.setdefault(n.data, {}).setdefault(_subset_key(sub), sub)

        internal_syms = self._loop_internal_symbols(loop)
        # Loop-invariant: compute once rather than per read/write pair.
        iedge_subs = self._collect_iedge_substitutions(loop, symbolic.pystr_to_symbolic(loop.loop_variable), sdfg)
        written = written_data(loop)

        # SMT bindings are lazy and read-only; affine-classified loops pay nothing.
        have_z3 = smt_dependence.has_z3()
        bindings, loop_bounds = None, None

        renamable = []
        for name, read_subsets in reads.items():
            write_subsets = writes.get(name)
            if not write_subsets:
                continue  # read-only in loop -> no anti-dependence to break
            # Stop at first RAW/complex verdict that disqualifies the array.
            classes = []
            disqualified = False
            for rkey, r in read_subsets.items():
                for w in write_subsets.values():
                    c = self.dep_class(r, w, loop.loop_variable, loop=loop, sdfg=sdfg, iedge_subs=iedge_subs)
                    if c[0] == "complex":
                        if bindings is None and have_z3:
                            bindings, loop_bounds = loop_bindings(sdfg, loop), _smt_loop_bounds(loop)
                        c = self._smt_dep_class(
                            r,
                            w,
                            loop,
                            sdfg,
                            read_states[name].get(rkey),
                            internal_syms,
                            written,
                            bindings=bindings,
                            loop_bounds=loop_bounds,
                        )
                    if c[0] == "RAW" or c[0] == "complex":
                        disqualified = True
                        break
                    classes.append(c)
                if disqualified:
                    break
            if disqualified:
                continue  # true dependence (or unanalyzable) -> not sound to rename
            verdicts = {c[0] for c in classes}
            # Symbolic offsets must be loop-invariant; nested iterator symbols can vary the read position.
            ok = True
            sym_guards: OrderedSet = OrderedSet()
            array_guards: OrderedSet[str] = OrderedSet()
            for kind, payload in classes:
                if kind == "WAR_symbolic":
                    free = {str(s) for s in payload.free_symbols}
                    if free & internal_syms:
                        ok = False
                        break
                    sym_guards.add(payload)
                elif kind == "WAR_indirected":
                    array_guards.add(payload)  # payload is the array name
            if not ok:
                continue
            if not (verdicts & {"WAR", "WAR_symbolic", "WAR_indirected"}):
                continue
            renamable.append((name, sym_guards, array_guards))
        return renamable

    def _emit_positive_guard(self, pre, expr) -> None:
        """Trap in ``pre`` when ``expr < 0`` via a connector-less abort tasklet."""
        expr_str = symbolic.symstr(expr)
        # crc32 not hash(): PYTHONHASHSEED must not change tasklet labels or build hashes.
        return tutil.add_abort_guard(
            pre, f"_break_antidep_guard_{zlib.crc32(expr_str.encode()) & 0xFFFFFFF:x}", f"not (({expr_str}) >= 0)"
        )

    def _snapshot_window(self, loop: LoopRegion, name: str, sdfg: SDFG, read_subsets) -> Memlet | None:
        """Copy memlet restricted to elements redirected reads touch, or ``None`` for a whole-array copy.

        Snapshot keeps full shape so reads index unchanged; returns ``None`` if bounds or symbols are unavailable.
        """
        start = loop_analysis.get_init_assignment(loop)
        end = loop_analysis.get_loop_end(loop)
        stride = loop_analysis.get_loop_stride(loop)
        if start is None or end is None or stride is None:
            return None
        desc = sdfg.arrays[name]
        memlets = [Memlet(data=name, subset=copy.deepcopy(s)) for s in read_subsets]
        window = propagation.propagate_subset(
            memlets, desc, [loop.loop_variable], subsets.Range([(start, end, stride)]), sdfg.facts()
        ).subset
        if window is None:
            return None
        # Loop-defined symbols do not exist in the pre-loop copy state.
        internal = self._loop_internal_symbols(loop)
        internal.update(k for e in loop.all_interstate_edges() for k in (e.data.assignments or {}))
        if {str(s) for s in window.free_symbols} & internal:
            return None
        return Memlet(data=name, subset=copy.deepcopy(window), other_subset=copy.deepcopy(window))

    def _snapshot_and_redirect(self, loop: LoopRegion, name: str, sdfg: SDFG, guards=None):
        """Snapshot ``name`` before ``loop``, emit positive guards, and redirect only strict read-ahead edges.

        Same-index reads stay live because they may consume a value written earlier in the same iteration.
        """
        desc = sdfg.arrays[name]
        ivar = loop.loop_variable

        # Collect write subsets so each read edge can be classified for redirection.
        unique_writes: dict[Any, Any] = {}
        for st in loop.states():
            for n in st.data_nodes():
                if n.data != name:
                    continue
                for e in st.in_edges(n):
                    if e.data is not None and not e.data.is_empty():
                        ws = e.data.get_dst_subset(e, st) or e.data.subset
                        if ws is not None:
                            unique_writes.setdefault(_subset_key(ws), ws)
        writes = list(unique_writes.values())
        iedge_subs = self._collect_iedge_substitutions(loop, symbolic.pystr_to_symbolic(ivar), sdfg)
        internal_syms = self._loop_internal_symbols(loop)
        written = written_data(loop)

        have_z3 = smt_dependence.has_z3()
        bindings, loop_bounds = None, None

        # Redirect only reads that are strict read-ahead against every write.
        ahead = {"WAR", "WAR_symbolic", "WAR_indirected"}
        to_move = []
        # Identical ndranges share a cached verdict.
        is_ahead: dict[Any, bool] = {}
        for st in loop.states():
            for n in list(st.data_nodes()):
                if n.data != name:
                    continue
                for e in st.out_edges(n):
                    if e.data is None or e.data.is_empty():
                        continue
                    rs = e.data.get_src_subset(e, st) or e.data.subset
                    if rs is None:
                        continue
                    key = _subset_key(rs)
                    verdict = is_ahead.get(key)
                    if verdict is None:
                        kinds = set()
                        for w in writes:
                            kind = self.dep_class(rs, w, ivar, loop=loop, sdfg=sdfg, iedge_subs=iedge_subs)[0]
                            if kind == "complex":
                                if bindings is None and have_z3:
                                    bindings, loop_bounds = loop_bindings(sdfg, loop), _smt_loop_bounds(loop)
                                kind = self._smt_dep_class(
                                    rs,
                                    w,
                                    loop,
                                    sdfg,
                                    st,
                                    internal_syms,
                                    written,
                                    bindings=bindings,
                                    loop_bounds=loop_bounds,
                                )[0]
                            kinds.add(kind)
                        verdict = bool(kinds) and kinds <= ahead
                        is_ahead[key] = verdict
                    if verdict:
                        to_move.append((st, e))
        if not to_move:
            return  # no genuine read-ahead edge to break -> nothing (and no snapshot)

        snap, _ = sdfg.add_transient(
            f"{name}_antidep_snap", desc.shape, desc.dtype, storage=desc.storage, find_new_name=True
        )

        # Copy the redirected reads' window before the loop.
        read_subsets = [e.data.get_src_subset(e, st) or e.data.subset for st, e in to_move]
        copy_mem = self._snapshot_window(loop, name, sdfg, read_subsets) or Memlet.from_array(name, desc)
        pre = loop.parent_graph.add_state_before(loop, label=f"{name}_snapshot")
        pre.add_nedge(pre.add_read(name), pre.add_write(snap), copy_mem)

        # Emit runtime positive-check tasklets for any symbolic guards.
        for expr in guards or ():
            self._emit_positive_guard(pre, expr)

        # Record device-neutral snapshot hint; CPU specialization may trade it for per-chunk seams.
        loop.specialization_hint = (
            f"write after read on {name}: a copy of {name} taken before the loop removes the order; "
            "alt: per-chunk boundary copies (CPU)"
        )

        # Redirect read-ahead edges to snap, preserving destination other_subset.
        for st, e in to_move:
            snap_node = st.add_access(snap)
            new_mem = Memlet(data=snap, subset=e.data.get_src_subset(e, st) or e.data.subset)
            if isinstance(e.dst, nodes.AccessNode):
                new_mem.other_subset = e.data.get_dst_subset(e, st)
            src = e.src
            moved = st.add_edge(snap_node, e.src_conn, e.dst, e.dst_conn, new_mem)
            st.remove_edge(e)
            rename_memlet_tree(st, moved, name, snap, snap_node)
            if st.degree(src) == 0:
                st.remove_node(src)

    def forward_read_plans(self, loop: LoopRegion, sdfg: SDFG) -> list | None:
        """Plan read-ahead edge redirections for a single-compute-state loop, keeping same-index reads live."""
        state = single_compute_state(loop)
        if state is None:
            return None
        ivar = loop.loop_variable
        # Reverse strides invert offset direction; refuse rather than misclassify as read-ahead.
        if not self._safe_stride(loop, sdfg):
            return None
        internal_syms = self._loop_internal_symbols(loop)
        written = sorted(
            dict.fromkeys(
                n.data for n in state.data_nodes() if is_written(state, n) and not sdfg.arrays[n.data].transient
            )
        )
        plans = []
        for arr in written:
            write_subsets = []
            for n in state.data_nodes():
                if n.data != arr:
                    continue
                for e in state.in_edges(n):
                    ws = e.data.get_dst_subset(e, state) if e.data is not None else None
                    if ws is not None:
                        write_subsets.append(ws)
            if not write_subsets:
                continue

            fwd_edges = []
            sym_guards = OrderedSet()
            for n in list(state.data_nodes()):
                if n.data != arr:
                    continue
                for e in state.out_edges(n):
                    rs = e.data.get_src_subset(e, state) if e.data is not None else None
                    if rs is None:
                        continue
                    verdicts = [self.dep_class(rs, ws, ivar, loop=loop, sdfg=sdfg) for ws in write_subsets]
                    kinds = dict.fromkeys(v[0] for v in verdicts)
                    # Redirect only if every write sees read-ahead; RAW/complex/none consumes a live value.
                    if not (kinds and all(k in ("WAR", "WAR_symbolic") for k in kinds)):
                        continue
                    guards = {p for k, p in verdicts if k == "WAR_symbolic"}
                    if any(str(s) in internal_syms for g in guards for s in as_basic(g).free_symbols):
                        continue
                    sym_guards |= guards
                    fwd_edges.append((n, e))
            if fwd_edges:
                plans.append((arr, fwd_edges, sym_guards, state))
        return plans

    def snapshot_forward_reads(self, loop: LoopRegion, sdfg: SDFG) -> int:
        """Break read-ahead edges, versioning loop when symbolic offsets are not proven ``>= 1``."""
        self._unproven_offsets = []
        plans = self.forward_read_plans(loop, sdfg)
        # Avoid deriving loop facts when nothing is breakable.
        if not plans and not self._unproven_offsets:
            return 0
        facts = self.offset_facts(loop, sdfg)
        one = symbolic.pystr_to_symbolic("1")
        unproven = [g for plan in plans for g in plan[2] if not symbolic.provably_le(one, g, facts)]
        unproven += self._unproven_offsets
        unproven = list(dict.fromkeys(unproven))
        # An offset the facts prove below 1 (as in the original loop of a versioning on it) is never broken here
        disproven = {
            g
            for g in unproven
            if symbolic.ask(symbolic.Relation(symbolic.RelationKind.LE, one, g), facts) is symbolic.Truth.FALSE
        }
        plans = [plan for plan in plans if not set(plan[2]) & disproven]
        unproven = [g for g in unproven if g not in disproven]
        if not unproven:
            return self.break_forward_reads(loop, sdfg, plans)
        proven = [plan for plan in plans if not set(plan[2]) & set(unproven)]
        memo = self._facts_memo
        # A loop the whole-array policy renames under the same ``offset >= 1`` is left to it: it maps the loop
        memo[loop] = facts.with_relations(symbolic.Relation(symbolic.RelationKind.LE, one, o) for o in unproven)
        try:
            whole = list(self._renamable_arrays(loop, sdfg))
        finally:
            memo[loop] = facts
        if whole:
            return self.break_forward_reads(loop, sdfg, proven)
        conditions = [symbolic.Relation(symbolic.RelationKind.LE, one, offset) for offset in unproven]
        memo[loop] = facts.with_relations(conditions)
        try:
            versioned = self.forward_read_plans(loop, sdfg)
        finally:
            memo[loop] = facts
        # The offsets the versioned break relies on: a condition on any other would only narrow the fast branch
        relied = list(dict.fromkeys(g for plan in versioned or () for g in plan[2] if g in unproven))
        if not relied:
            return self.break_forward_reads(loop, sdfg, proven)

        applied = 0

        def break_in_branch(par_loop: LoopRegion, region, owner: SDFG) -> None:
            nonlocal applied
            applied = self.snapshot_forward_reads(par_loop, owner)

        relations = [symbolic.Relation(symbolic.RelationKind.LE, one, offset) for offset in relied]
        specialize_loop_under_relations(loop, relations, break_in_branch, sdfg)
        return applied

    def break_forward_reads(self, loop: LoopRegion, sdfg: SDFG, plans: list) -> int:
        """Redirect planned read-ahead edges to pre-loop snapshots; offsets are already proven >= 1."""
        applied = 0
        for plan in plans:
            arr, fwd_edges, state = plan[0], plan[1], plan[3]
            desc = sdfg.arrays[arr]
            snap, snap_desc = sdfg.add_transient(
                f"{arr}_split_snap", desc.shape, desc.dtype, storage=desc.storage, find_new_name=True
            )
            read_subsets = [e.data.get_src_subset(e, state) for _, e in fwd_edges]
            copy_mem = self._snapshot_window(loop, arr, sdfg, read_subsets) or Memlet.from_array(arr, desc)
            pre = loop.parent_graph.add_state_before(loop, label=f"{arr}_split_snapshot")
            pre.add_nedge(pre.add_read(arr), pre.add_write(snap), copy_mem)

            for src, e in fwd_edges:
                snap_node = state.add_access(snap)
                new_mem = Memlet(data=snap, subset=e.data.get_src_subset(e, state))
                if isinstance(e.dst, nodes.AccessNode):
                    new_mem.other_subset = e.data.get_dst_subset(e, state)
                moved = state.add_edge(snap_node, e.src_conn, e.dst, e.dst_conn, new_mem)
                state.remove_edge(e)
                rename_memlet_tree(state, moved, arr, snap, snap_node)
                if state.degree(src) == 0:
                    state.remove_node(src)
            applied += 1
        return applied

    def offset_facts(self, loop: LoopRegion | None, sdfg: SDFG | None) -> symbolic.Facts:
        """Facts for offset sign queries, memoized per loop/pass run since rewriting adds no symbol facts."""
        memo = self._facts_memo
        key = loop if loop is not None else sdfg
        if key not in memo:
            if loop is not None:
                symbols = SymbolResolver() if self._symbols is None else self._symbols
                memo[key] = symbols.facts_at(loop)
            else:
                memo[key] = sdfg.facts() if sdfg is not None else symbolic.Facts.none()
        return memo[key]

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Snapshot-rename or forward-break read-ahead dependent loops; returns array count or ``None``."""
        self._facts_memo = {}
        self._solver_facts = {}
        self._symbols = None
        if self.forward_reads:
            applied = 0
            for loop in self._loops(sdfg):
                # A versioning replaces a loop and the loops nested in it with copies
                if attached(loop):
                    applied += self.snapshot_forward_reads(loop, sdfg)
            return applied or None
        renamed = 0
        for loop in self._loops(sdfg):
            # A loop nested in one versioned earlier is gone with it; its clones are renamed there
            if not attached(loop):
                continue
            if not self._safe_stride(loop, sdfg):
                continue
            self._unproven_offsets = []
            if self._symbols is None:
                self._symbols = SymbolResolver()
            renames = list(self._renamable_arrays(loop, sdfg))
            if not renames and not self._unproven_offsets:
                continue
            facts = self.offset_facts(loop, sdfg)
            unproven = [
                g
                for name, guards, array_guards in renames
                for g in guards
                if not symbolic.provably_le(self.least_offset(loop, name), g, facts)
            ]
            unproven = list(dict.fromkeys(unproven + self._unproven_offsets))
            self._symbols = None
            if not unproven:
                renamed += self.rename_loop(loop, sdfg, renames) if renames else 0
                continue
            renamed += self.version_on_offset_sign(loop, sdfg, unproven)
        self._symbols = None
        return renamed or None

    @staticmethod
    def least_offset(loop: LoopRegion, name: str) -> sympy.Integer:
        """Minimum sound snapshot offset: ``1`` if a read may follow a same-iteration write, else ``0``."""
        written, read, both = [], [], False
        for state in loop.states():
            nodes_of = [n for n in state.data_nodes() if n.data == name]
            if any(is_written(state, n) for n in nodes_of):
                written.append(state)
            if any(is_read(state, n) for n in nodes_of):
                read.append(state)
            both |= any(is_written(state, n) and is_read(state, n) for n in nodes_of)
        if both or len(written) > 1 or any(state not in written for state in read):
            return sympy.Integer(1)
        return sympy.Integer(0)

    def rename_loop(self, loop: LoopRegion, sdfg: SDFG, renames) -> int:
        """Snapshot-rename arrays from ``_renamable_arrays``, emitting guards only for offsets not already proven. An
        offset read from an index array versions the loop first (:meth:`version_on_positive_arrays`)."""
        unchecked: OrderedSet[str] = OrderedSet(
            a for _, _, arrays in renames for a in arrays if a not in self._positive
        )
        if unchecked:
            return self.version_on_positive_arrays(loop, sdfg, unchecked)
        facts = self.offset_facts(loop, sdfg)
        for name, sym_guards, _ in renames:
            least = self.least_offset(loop, name)
            needed = type(sym_guards)(g for g in sym_guards if not symbolic.provably_le(least, g, facts))
            self._snapshot_and_redirect(loop, name, sdfg, guards=needed)
        self.forwardize_reverse_iterator(loop, sdfg)
        return len(renames)

    def version_on_positive_arrays(self, loop: LoopRegion, sdfg: SDFG, arrays: OrderedSet) -> int:
        """Version ``loop`` as ``if every offset it reads from ``arrays`` is positive: renamed else: original``; each
        array is scanned once before the loop, over the elements the loop reads."""
        if loop.parent_graph is None:
            return 0
        start, end = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop)
        unit = loop_analysis.get_loop_stride(loop) == 1 and start is not None and end is not None
        check = loop.parent_graph.add_state_before(loop, label="antidep_offset_check")
        flags = {}
        for name in arrays:
            desc = sdfg.arrays[name]
            window = subsets.Range.from_array(desc)
            # A single constant element would reach the tasklet as a value, not as the array to scan
            if unit and symbolic.simplify(end - start) != 0:
                window = subsets.Range([(start, end, 1)])
            flag = sdfg.add_scalar(f"{name}_positive", dtypes.int64, transient=True, find_new_name=True)[0]
            code = f"__ok = detect_all_positive(__arr, {symbolic.symstr(window.num_elements())})"
            tasklet = check.add_tasklet(f"antidep_positive_{name}", {"__arr"}, {"__ok"}, code)
            check.add_edge(check.add_read(name), None, tasklet, "__arr", Memlet(data=name, subset=window))
            check.add_edge(tasklet, "__ok", check.add_write(flag), None, Memlet(f"{flag}[0]"))
            symbol = sdfg.find_new_symbol(f"__{flag}")
            sdfg.add_symbol(symbol, dtypes.int64)
            flags[symbol] = flag
        for edge in loop.parent_graph.in_edges(loop):
            edge.data.assignments.update(flags)
        renamed = 0

        def rename_in_branch(par_loop: LoopRegion, region, owner: SDFG) -> None:
            nonlocal renamed
            outer = self._positive
            self._positive = outer | frozenset(arrays)
            renamed = self.rename_loop(par_loop, owner, list(self._renamable_arrays(par_loop, owner)))
            self._positive = outer

        positive = [
            symbolic.Relation(symbolic.RelationKind.LE, sympy.Integer(1), symbolic.pystr_to_symbolic(symbol))
            for symbol in flags
        ]
        specialize_loop_under_relations(loop, positive, rename_in_branch, sdfg)
        return renamed

    def version_on_offset_sign(self, loop: LoopRegion, sdfg: SDFG, offsets: list) -> int:
        """Version on unknown-sign offsets as ``if offset >= least: renamed else: original`` when renames then prove."""
        if loop.parent_graph is None:
            return 0
        zero = sympy.Integer(0)
        conditions = [symbolic.Relation(symbolic.RelationKind.LE, zero, offset) for offset in offsets]
        memo = self._facts_memo
        facts = self.offset_facts(loop, sdfg)
        memo[loop] = facts.with_relations(conditions)
        try:
            renames = list(self._renamable_arrays(loop, sdfg))
        finally:
            memo[loop] = facts
        # Condition only on offsets the versioned renames rely on, at their least required value.
        relied: dict[Any, sympy.Integer] = {}
        for name, guards, array_guards in renames:
            least = self.least_offset(loop, name)
            for g in guards:
                if g in offsets or not symbolic.provably_le(least, g, facts):
                    relied[g] = max(relied.get(g, zero), least)

        def conditions_on(bounds: dict) -> list[symbolic.Relation]:
            return [symbolic.Relation(symbolic.RelationKind.LE, least, offset) for offset, least in bounds.items()]

        if not relied:
            # Nothing renamable relies on an unproven offset: rename what the facts already prove
            proven = [r for r in renames if not set(r[1]) & set(offsets)]
            return self.rename_loop(loop, sdfg, proven) if proven else 0

        renamed = 0

        def rename_in_branch(par_loop: LoopRegion, region, owner: SDFG) -> None:
            nonlocal renamed
            renamed = self.rename_loop(par_loop, owner, list(self._renamable_arrays(par_loop, owner)))

        specialize_loop_under_relations(loop, conditions_on(relied), rename_in_branch, sdfg)
        return renamed

    def forwardize_reverse_iterator(self, loop: LoopRegion, sdfg: SDFG) -> None:
        """Inline this loop's admitted reverse-iterator bindings so LoopToMap sees forward indexing."""
        isym = symbolic.pystr_to_symbolic(loop.loop_variable)
        subs = self._collect_iedge_substitutions(loop, isym, sdfg)
        if not subs:
            return

        inlined = {str(k) for k in subs}
        str_repl = {str(k): f"({symbolic.symstr(v)})" for k, v in subs.items()}
        for st in loop.states():
            replace_dict(st, str_repl)
        # Rewrite edge conditions/RHS without clobbering keys, then drop dead bindings.
        for e in loop.all_interstate_edges():
            e.data.replace_dict(str_repl, replace_keys=False)
            for k in list((e.data.assignments or {}).keys()):
                if k in inlined:
                    del e.data.assignments[k]
