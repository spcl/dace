# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Runtime guard: abort if a scatter index array has duplicates.

Permissive ``LoopToMap`` lifts an indirect write ``out[idx[i]] = ...`` into a parallel
scatter Map *assuming* ``idx`` is a permutation (duplicates -> write-write races). This
pass checks that contract at runtime with an opaque ``ScatterConflictCheck`` libnode (tag each
written slot with its writer, then verify the tags -> host ``int64`` count); an interstate edge
binds the count to a symbol, and a trap tasklet ``abort()``s if it is positive.

- Opaque libnode -> the tile vectorizer never looks inside it, so the guard leaves the
  scatter Map it guards fully vectorizable. Only Maps are tiled; the guard is a libnode +
  a top-level trap tasklet, neither a Map.
- Host scalar out on every backend (CPU + CUDA) -> the symbol bind + trap run on the host
  wherever ``idx`` lives.
- Emitted at the earliest CFG point where ``idx`` is fully defined.
- The check's tag array is a real transient sized by the scattered array's domain (see
  :func:`scatter_index_window`), persistent so DaCe allocates it in ``__dace_init`` rather
  than on every call inside the program body.
- Abort-only; the sequential-scatter fallback is the caller's, outside the SDFG.
"""

from collections.abc import Iterable
from typing import NamedTuple

import numpy as np
import sympy
from ordered_set import OrderedSet

import dace
from dace import SDFG, SDFGState, data, dtypes, properties, subsets, symbolic
from dace import memlet as mm
from dace.frontend.python import astutils
from dace.libraries.sort.nodes.helpers import is_integer_dtype
from dace.libraries.sort.nodes.scatter_conflict_check import ScatterConflictCheck
from dace.optionals import required
from dace.sdfg import nodes
from dace.sdfg import tasklet_utils as tutil
from dace.sdfg.graph import SubgraphView
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, ControlFlowRegion, LoopRegion, is_written
from dace.symbolic import as_expr
from dace.transformation import helpers
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import analysis, loop_analysis
from dace.transformation.passes.scalar_fission import AccessIndex, DefiniteWrites, MustDefinition
from dace.utils import find_new_name

#: Prefix for the collision-count scalar the guard allocates (one per guarded idx).
_COUNT_PREFIX = "_scatter_guard_count_"

#: Prefix for the tag array the conflict check indexes by idx VALUE (one per guarded idx).
_OWNER_PREFIX = "_scatter_guard_owner_"


class ScatterIndexSlice(NamedTuple):
    """A 1-D scan window into a rank>=2 index array, for a loop whose scatter subscript
    varies in exactly one dimension (``dim``) and is loop-invariant in every other.

    ``offset``/``extent``/``stride`` describe ``dim``'s own index range -- the guard sweeps
    ``idx[offset + k*stride, <fixed>]`` for ``k`` in ``[0, extent)`` while every other
    dimension ``d`` stays pinned at ``fixed[d]``; that window is exactly the elements the
    lifted loop reads. ``stride`` must resolve to element-stride 1 (the check scans through a
    flat pointer), so a caller only ever builds one where that holds.
    """

    dim: int
    offset: str
    extent: str
    stride: str
    fixed: dict[int, str]


@properties.make_properties
class GuardScatterConflicts(ppl.Pass):
    """Insert a tag-and-verify runtime guard for each named scatter index array.

    :param idx_names: Names of integer arrays whose values must be a permutation
        (no duplicates) at runtime. The pass emits, for each name, a tag-and-verify
        duplicate scan that calls ``abort()`` on violation. Emission point is the
        earliest CFG state where the array is fully defined: the SDFG's entry if the
        array has no internal writes; the topologically-latest state with an
        in-degree-positive AccessNode of the array otherwise.
    """

    CATEGORY: str = "Optimization Preparation"

    def __init__(self, idx_names: Iterable[str]):
        super().__init__()
        self._idx_names = list(idx_names)

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.Descriptors | ppl.Modifies.Nodes | ppl.Modifies.Memlets

    def should_reapply(self, _modified: ppl.Modifies) -> bool:
        # Single-shot: re-running re-emits guards (idempotent only on a fresh-name basis).
        return False

    def depends_on(self):
        return set()

    def apply_pass(self, sdfg: SDFG, _pipeline_results) -> int | None:
        emitted = 0
        for idx_name in self._idx_names:
            if idx_name not in sdfg.arrays:
                continue
            insert_scatter_guard(sdfg, idx_name)
            emitted += 1
        return emitted or None


def scatter_index_is_provably_injective(sdfg: SDFG, idx_name: str) -> bool:
    """True iff every runtime value of ``idx_name`` is provably distinct at compile time.

    The runtime ``ScatterConflictCheck`` guard exists to prove, at run time, that the whole
    index array holds no duplicate values (a duplicate = two scatter iterations writing the
    same output slot = a race). When that fact is already decidable statically, the guard is
    pure overhead and can be dropped (*Lever 1*). This is the static side of the same
    predicate the guard checks dynamically, so eliding on a ``True`` verdict is behaviourally
    identical to running the guard and having it pass.

    Sound and deliberately conservative -- returns ``True`` ONLY for the forms it can prove,
    and ``False`` (keep the guard) on any uncertainty. Two forms are recognised:

    1. **Compile-time constant** -- ``idx_name`` is an SDFG constant whose integer values are
       all distinct (a compile-time permutation / injective sequence).
    2. **Affine full-domain producer** -- ``idx_name`` is a transient written by exactly one
       ``LoopRegion`` ``for j in range(0, M): idx[j] = a*j + b`` where ``M`` is the array's
       full extent, the write lands at the point ``[j]`` (so iterating ``j`` over ``[0, M)``
       covers every element), and the stored value is an affine function of ``j`` with a
       non-zero integer leading coefficient and an offset that holds still over the loop. An affine map with ``a != 0`` over a contiguous
       integer domain is injective, so the values are pairwise distinct.

    Anything outside these forms -- a parameter array (unknown contents), multiple or partial
    writers, a non-affine or data-dependent producer, a strided/offset write position, or a
    non-``LoopRegion`` (e.g. already-lifted Map) producer -- returns ``False``.

    :param sdfg: The SDFG owning ``idx_name``.
    :param idx_name: The candidate scatter index array.
    :returns: ``True`` iff the values are provably all-distinct; ``False`` otherwise.
    """
    desc = sdfg.arrays.get(idx_name)
    if not isinstance(desc, data.Array) or len(desc.shape) != 1 or not is_integer_dtype(desc.dtype):
        return False

    # Form 1: compile-time constant with distinct integer values.
    const_val = sdfg.constants.get(idx_name)
    if isinstance(const_val, np.ndarray) and const_val.dtype.kind in ("i", "u"):
        flat = const_val.reshape(-1)
        return int(np.unique(flat).size) == int(flat.size)

    # Form 2: transient fully written by a single injective affine producer loop.
    if not desc.transient:
        return False

    writers = [(st, n) for st in sdfg.states() for n in st.data_nodes() if n.data == idx_name and is_written(st, n)]
    if len(writers) != 1:  # multiple / partial / no writers -> cannot prove full-domain coverage
        return False
    state, node = writers[0]
    in_edges = list(state.in_edges(node))
    if len(in_edges) != 1:
        return False
    write = in_edges[0]
    if not isinstance(write.src, nodes.Tasklet):  # a copy from another array -> unknown values
        return False

    region = state.parent_graph
    if not isinstance(region, LoopRegion) or not region.loop_variable:
        return False
    loop_var = symbolic.pystr_to_symbolic(str(region.loop_variable))
    init = loop_analysis.get_init_assignment(region)
    end = loop_analysis.get_loop_end(region)
    stride = loop_analysis.get_loop_stride(region)
    if init is None or end is None or stride is None:
        return False
    # Loop must sweep the array's full extent [0, M) with unit stride, else some element is
    # left uninitialised (garbage the guard would still sort) or the coverage is non-contiguous.
    # The loop end comes back from a reparsed CodeBlock while the shape carries the declared
    # assumptions, so one name yields two sympy instances whose difference never cancels.
    hi, extent = symbolic.equalize_symbols_across(end, desc.shape[0])
    if symbolic.simplify(init) != 0 or symbolic.simplify(stride - 1) != 0 or symbolic.simplify(hi - (extent - 1)) != 0:
        return False

    # Write position must be the bare point ``[loop_var]`` so sweeping j covers exactly [0, M).
    ndrange = list(required(write.data.subset).ndrange())
    if len(ndrange) != 1:
        return False
    begin, stop, _ = ndrange[0]
    if (
        symbolic.simplify(as_expr(symbolic.pystr_to_symbolic(str(begin))) - as_expr(loop_var)) != 0
        or symbolic.simplify(as_expr(symbolic.pystr_to_symbolic(str(stop))) - as_expr(loop_var)) != 0
    ):
        return False

    # Stored value must be an affine function of the loop variable with a non-zero integer
    # leading coefficient (a*j + b with a != 0 -> distinct values over the contiguous domain).
    code = write.src.code.code
    statements = code if isinstance(code, list) else [code]
    finder = astutils.FindAssignment()
    for stmt in statements:
        finder.visit(stmt)
    if finder.multiple:
        return False
    value_expr = finder.assignments.get(write.src_conn)
    if value_expr is None:
        return False
    if not value_is_injective_affine(value_expr, region.loop_variable):
        return False
    # ``b`` holds one value over the whole loop: no input of the tasklet, and no symbol the body assigns
    offset = symbolic.affine_coefficients(str(value_expr), region.loop_variable)[1]
    varying = write.src.in_connectors.keys() | {
        name for e in region.all_interstate_edges() for name in e.data.assignments
    }
    return all(str(sym) in sdfg.symbols and str(sym) not in varying for sym in offset.free_symbols)


def value_is_injective_affine(value_expr: str, loop_var: str) -> bool:
    """True iff ``value_expr`` is an affine ``a*loop_var + b`` with a non-zero integer ``a``.

    Such a map is injective over any contiguous integer domain, so the values it produces as
    ``loop_var`` sweeps a range are pairwise distinct. Any input-dependent or non-affine
    expression (a runtime read, ``loop_var % k``, ``loop_var * loop_var``) yields ``a == 0`` or
    fails the affinity check and returns ``False``. Parsed through the symbol registry via
    :func:`dace.symbolic.pystr_to_symbolic` so loop-variable assumptions never break the match.

    :param value_expr: The stored value as a string expression (a producer tasklet's RHS).
    :param loop_var: The producing loop's iteration variable.
    :returns: ``True`` iff ``value_expr`` is ``a*loop_var + b`` with a non-zero integer ``a``.
    """
    coefficients = symbolic.affine_coefficients(str(value_expr), str(loop_var))
    return coefficients is not None and bool(coefficients[0].is_Integer) and coefficients[0] != 0


def insert_scatter_guard(
    sdfg: SDFG,
    idx_name: str,
    emit_trap: bool = True,
    index_slice: ScatterIndexSlice | None = None,
    region: SDFG | None = None,
) -> str | None:
    """Emit a tag+verify+abort guard for ``idx_name`` at the earliest legal CFG point, or none when a whole 1-D index
    array is distinct at compile time (:func:`scatter_index_is_provably_injective`).

    :param sdfg: The data-owning SDFG: ``idx_name`` and the new count/tag descriptors are
        resolved and added here. Normally the root SDFG.
    :param idx_name: The integer array whose runtime values must be all distinct.
    :param emit_trap: When ``True`` (default), the chain ends in a state whose
        tasklet calls ``abort()`` if the duplicate count is positive.
        When ``False``, the trap state is omitted and the duplicate-count
        symbol is returned for the caller to thread into its own runtime
        check (e.g. a ``ConditionalBlock`` selecting between a parallel and
        a fallback sequential branch).
    :param index_slice: When given, ``idx_name`` may be a rank>=2 Array: the guard scans only
        the 1-D window ``index_slice`` describes instead of requiring the whole array be 1-D.
    :param region: The control-flow region the new guard STATES are placed into (its own
        ``add_state``/``start_block``/edges), defaulting to ``sdfg`` itself. Pass a nested
        ``LoopRegion`` here to place a sliced guard OUTSIDE an inner loop-to-map nest whose
        wrapper NestedSDFG must stay a trivial single-state body for a later inline+collapse
        pass to fuse -- ``index_slice.fixed`` expressions only need to resolve against
        ``region``, not the innermost owning sdfg.
        The guard goes into the branch that writes ``idx_name`` where only that one does (:func:`guard_region`). The
        count is then 1 on the other paths: nothing was compared, so the caller takes its fallback.
    :returns: ``None`` when ``emit_trap=True`` OR when the guard was elided as provably
              conflict-free; the duplicate-count symbol name
              (``__scatter_guard_check_<count>``) when ``emit_trap=False`` and a guard was
              emitted. Callers in the latter mode dispatch on ``sym > 0``; a ``None`` return
              there means "no dispatch needed -- proven safe, lift unconditionally". A guard that
              already checks the same window at the same point is reused (:func:`placed_guard`).
    :raises ValueError: If ``idx_name`` is not an integer Array in ``sdfg.arrays`` (1-D unless
        ``index_slice`` is given), or if the elements to compare are written on every path to no place for the guard.
    """
    region = sdfg if region is None else region

    desc = sdfg.arrays.get(idx_name)
    if desc is None:
        raise ValueError(f"insert_scatter_guard: '{idx_name}' is not a data descriptor in this SDFG.")
    if not isinstance(desc, data.Array):
        raise ValueError(f"insert_scatter_guard: '{idx_name}' must be an Array; got {type(desc).__name__}.")
    if index_slice is None and len(desc.shape) != 1:
        raise ValueError(f"insert_scatter_guard: '{idx_name}' must be 1-D; got shape {tuple(desc.shape)}.")
    if index_slice is not None and index_slice.dim >= len(desc.shape):
        raise ValueError(
            f"insert_scatter_guard: index_slice.dim {index_slice.dim} out of range for "
            f"'{idx_name}' shape {tuple(desc.shape)}."
        )
    if not is_integer_dtype(desc.dtype):
        raise ValueError(f"insert_scatter_guard: '{idx_name}' must have an integer dtype; got {desc.dtype}.")

    # Lever 1: static-injective elision. When the index array is provably a set of distinct
    # values at compile time, the runtime conflict check is dead weight -- drop it entirely.
    if index_slice is None and scatter_index_is_provably_injective(sdfg, idx_name):
        return None

    around, region = region, guard_region(sdfg, region, idx_name, guard_window(desc, index_slice))
    if region is None:
        raise ValueError(f"insert_scatter_guard: '{idx_name}' may be unwritten wherever a guard could read it.")

    # Capture the original CFG entry + definer states BEFORE adding the guard states, whose
    # new states would otherwise pollute the source-node set both queries depend on.
    def_states = definers(sdfg, region, idx_name)
    placed = placed_guard(region, idx_name, guard_window(desc, index_slice), def_states, emit_trap)
    if placed is not None:
        return None if emit_trap else placed
    def_states = split_definitions_from_readers(region, idx_name, def_states)
    original_start = region.start_block

    check_state, trap_state, count_name, trap_sym = build_guard_states(
        sdfg, idx_name, emit_trap=emit_trap, index_slice=index_slice, region=region
    )
    _splice_guard_into_cfg(region, check_state, trap_state, count_name, trap_sym, def_states, original_start)
    if region is not around and not emit_trap:
        branches = top_level_block(region, around)
        around.add_state_before(
            branches,
            f"_scatter_guard_unchecked_{idx_name}",
            is_start_block=around.start_block is branches,
            assignments={trap_sym: "1"},
        )
    return None if emit_trap else trap_sym


class IndexWrites(DefiniteWrites):
    """Definite writes of an index array, those of a map body or a library node that fill all of it included."""

    def writes(self, state: SDFGState, node: nodes.AccessNode) -> list:
        desc = state.sdfg.arrays[node.data]
        filled = any(analysis.writes_whole_array(state, e, desc) for e in state.in_edges(node) if not e.data.is_empty())
        return super().writes(state, node) + ([subsets.Range.from_array(desc)] if filled else [])


def index_definitions(sdfg: SDFG, idx_name: str) -> MustDefinition | None:
    """What is written of ``idx_name`` where in ``sdfg``; ``None`` for a constant or an input of the program, which hold
    their values from the start."""
    if idx_name in sdfg.constants_prop or (sdfg.parent_sdfg is None and not sdfg.arrays[idx_name].transient):
        return None
    return MustDefinition(IndexWrites(idx_name, sdfg.facts()), AccessIndex(sdfg))


def definers(sdfg: SDFG, region: ControlFlowRegion, idx_name: str) -> OrderedSet[ControlFlowBlock]:
    """The blocks of ``region`` itself that write ``idx_name``, at any depth."""
    defining = _find_definition_states(sdfg, idx_name)
    return OrderedSet(top_level_block(state, region) for state in region.states() if state in defining)


def guard_region(
    sdfg: SDFG, region: ControlFlowRegion, idx_name: str, window: subsets.Range
) -> ControlFlowRegion | None:
    """The region to check ``window`` of ``idx_name`` in, behind its last writer there: ``region``, or where only one
    branch of a conditional writes the elements, that branch. ``None`` when no such place has all of them written on
    every path to it: the check would read what the heap held."""
    definitions = index_definitions(sdfg, idx_name)
    while definitions is not None:
        blocks = definers(sdfg, region, idx_name)
        if blocks:
            last = max(blocks, key=list(region.bfs_nodes(region.start_block)).index)
            written = definitions.through(last)
        else:
            last, written = None, definitions.before(region.start_block)
        if definitions.accesses.covered(list(written.values()), window):
            break
        branches = [branch for _, branch in last.branches] if isinstance(last, ConditionalBlock) else []
        writing = [branch for branch in branches if definers(sdfg, branch, idx_name)]
        if len(writing) != 1:
            return None
        region = writing[0]
    return region


def guard_window(desc: data.Array, index_slice: ScatterIndexSlice | None) -> subsets.Range:
    """The elements of the index array ``desc`` a guard compares: all of it, or the window ``index_slice`` names."""
    if index_slice is None:
        return subsets.Range([(0, desc.shape[0] - 1, 1)])
    ranges = []
    for d in range(len(desc.shape)):
        if d == index_slice.dim:
            end = f"({index_slice.offset}) + (({index_slice.extent}) - 1) * ({index_slice.stride})"
            ranges.append((index_slice.offset, end, index_slice.stride))
        else:
            ranges.append((index_slice.fixed[d], index_slice.fixed[d], 1))
    return subsets.Range(ranges)


def placed_guard(
    region: SDFG, idx_name: str, window: subsets.Range, def_states: set[ControlFlowBlock], trapping: bool
) -> str | None:
    """The count symbol of a guard that already checks ``window`` of ``idx_name`` where a new one would go: in the
    chain of states behind the last of ``def_states``, or at the start of ``region``. The chain ends at the first block
    that can hold a scatter, since a guard behind that one binds its count too late for it. With ``trapping``, only a
    guard that aborts counts."""
    if def_states:
        order = list(region.bfs_nodes(region.start_block))
        after = region.out_edges(max(def_states, key=order.index))
        block = after[0].dst if len(after) == 1 else None
    else:
        block = region.start_block
    while isinstance(block, SDFGState) and not any(isinstance(n, nodes.NestedSDFG) for n in block.nodes()):
        after = region.out_edges(block)
        if len(after) != 1:
            return None
        for check in block.nodes():
            if not isinstance(check, ScatterConflictCheck) or check.rows != 1:
                continue
            read = next(iter(block.in_edges_by_connector(check, ScatterConflictCheck.INPUT_CONNECTOR_NAME))).data
            count = next(iter(block.out_edges_by_connector(check, ScatterConflictCheck.OUTPUT_CONNECTOR_NAME))).data
            if read.data != idx_name or read.subset != window:
                continue
            symbol = next((lhs for lhs, rhs in after[0].data.assignments.items() if rhs == count.data), None)
            if symbol is not None and not (trapping and not aborts_on(after[0].dst, symbol)):
                return symbol
        block = after[0].dst
    return None


def aborts_on(block: ControlFlowBlock, symbol: str) -> bool:
    """Whether ``block`` is the trap state of the guard that counts into ``symbol``."""
    return isinstance(block, SDFGState) and any(
        tutil.is_abort_guard(n) and symbol in n.code.as_string for n in block.nodes()
    )


def split_definitions_from_readers(
    region: SDFG, idx_name: str, def_states: Iterable[ControlFlowBlock]
) -> OrderedSet[ControlFlowBlock]:
    """``def_states`` with every state of ``region`` that reads ``idx_name`` after writing it split in two: the
    writes and what they depend on move to a new state before it, which replaces it in the result.

    The guard is spliced after the latest definer, so a reader in the definer's own state would run before the guard
    and read its flag unassigned: a map whose body scatters through ``idx_name``, once ``LoopToMap`` mapped the loop
    around the scatter into the state that computes the index array.
    """
    split: OrderedSet[ControlFlowBlock] = OrderedSet()
    for block in def_states:
        writers = (
            [n for n in block.data_nodes() if n.data == idx_name and is_written(block, n)]
            if isinstance(block, SDFGState) and block.parent_graph is region
            else []
        )
        if not any(block.out_degree(w) > 0 for w in writers):
            split.add(block)
            continue
        split.add(helpers.state_fission(SubgraphView(block, writers), allow_isolated_nodes=False))
    return split


def _find_definition_states(sdfg: SDFG, idx_name: str) -> set[SDFGState]:
    """Return every state that has an in-degree-positive AccessNode for ``idx_name``."""
    return {
        st
        for sd in sdfg.all_sdfgs_recursive()
        for st in sd.states()
        if any(n.data == idx_name and is_written(st, n) for n in st.data_nodes())
    }


def build_guard_states(
    sdfg: SDFG,
    idx_name: str,
    emit_trap: bool = True,
    index_slice: ScatterIndexSlice | None = None,
    region: SDFG | None = None,
    domain: symbolic.SymbolicType | None = None,
    rows: symbolic.SymbolicType = 1,
    derive_domain: bool = True,
    lowest: symbolic.SymbolicType = 0,
    reach: symbolic.SymbolicType = 0,
) -> tuple[SDFGState, SDFGState | None, str, str]:
    """Build (but do not splice) the guard states: check, [trap].

    ``check`` runs the opaque ``ScatterConflictCheck`` libnode over ``idx_name`` into the
    ``int64`` host collision count, with a domain-sized tag array wired in when derivable.
    ``trap`` (emitted iff ``emit_trap``) reads the flag via the ``trap_sym`` interstate
    binding and ``abort()``s if it is positive. The check OR-reduces rather than
    counting, so the flag says THAT a duplicate exists, not how many.

    Without ``index_slice`` the scan covers ``idx_name[0 : shape[0]]`` (the whole 1-D array).
    With it, the scan is the 1-D window ``index_slice`` describes into a rank>=2 ``idx_name``:
    dimension ``index_slice.dim`` ranges over ``offset + k*stride`` for ``extent`` steps, every
    other dimension pinned at ``index_slice.fixed[d]``.

    ``sdfg`` owns the new count/tag descriptors; the new STATES are added to ``region``
    (``sdfg`` when not given) -- see :func:`insert_scatter_guard`'s ``region`` parameter.

    The states are built but NOT spliced into the control flow, so a caller that knows where the
    guard belongs can wire it itself: :func:`insert_scatter_guard` places it at the earliest point
    where ``idx_name`` is fully defined, which is right for an index array written once, and wrong
    for one recomputed every iteration of an enclosing loop.

    :param domain: Exclusive upper bound on ``idx_name``'s values, when the caller knows it.
        Defaults to deriving it from the scatter targets (:func:`scatter_index_window`), which only
        works for an index array that literally appears in a write subset -- a synthesized key array
        does not, and must state its own bound.
    :param derive_domain: ``False`` when the scatter names the array in a nested SDFG: the targets ``sdfg`` itself scatters
        into through ``idx_name`` do not bound what that scatter reads, so the check sizes its buffer at run time.
    :param lowest: The smallest value counted (:func:`scatter_index_window`), where ``derive_domain`` does not derive it.
    :param reach: The check's ``reach`` (:func:`scatter_index_reach`), where ``derive_domain`` does not derive it.
    :param rows: Consecutive rows of ``idx_name`` checked each alone (``ScatterConflictCheck.rows``).
    :returns: ``(check_state, trap_state, count_name, trap_sym)``.
    """
    region = sdfg if region is None else region
    desc = sdfg.arrays[idx_name]
    idx_subset = guard_window(desc, index_slice)
    root = sdfg
    while root.parent_sdfg is not None:
        root = root.parent_sdfg
    # One name per count in the whole graph: a dispatcher in a nested SDFG reads the count under this name
    taken = {name for nested in root.all_sdfgs_recursive() for name in nested.arrays}
    count_name = find_new_name(f"{_COUNT_PREFIX}{idx_name}", taken)
    sdfg.add_scalar(count_name, dtypes.int64, transient=True)
    trap_sym = f"__scatter_guard_check_{count_name}"
    sdfg.add_symbol(trap_sym, dtypes.int64)

    # Resolve the domain before adding detached guard states to ``region``: deriving the domain
    # walks the enclosing CFG (via ``guard_values`` / dominators), which queries ``region.start_block``.
    if domain is None and derive_domain:
        lowest, domain = scatter_index_window(sdfg, idx_name)
        if domain is None:
            reach = scatter_index_reach(sdfg, idx_name)

    # Preserve ``region.start_block`` while the new guard states are detached: adding an unconnected
    # state creates a second zero-in-degree block, making ``region.start_block`` ambiguous unless pinned.
    if region.number_of_nodes() > 0:
        region.start_block = region.node_id(region.start_block)
        check_state = region.add_state(f"_scatter_guard_check_{idx_name}")
    else:
        check_state = region.add_state(f"_scatter_guard_check_{idx_name}", is_start_block=True)
    idx_read = check_state.add_read(idx_name)
    count_write = check_state.add_write(count_name)
    check_node = ScatterConflictCheck(
        f"conflict_check_{idx_name}", rows=rows, exact=emit_trap, lowest=lowest, reach=reach
    )
    check_state.add_node(check_node)
    check_state.add_edge(
        idx_read,
        None,
        check_node,
        ScatterConflictCheck.INPUT_CONNECTOR_NAME,
        mm.Memlet(data=idx_name, subset=idx_subset),
    )
    check_state.add_edge(
        check_node,
        ScatterConflictCheck.OUTPUT_CONNECTOR_NAME,
        count_write,
        None,
        mm.Memlet(data=count_name, subset="0"),
    )
    if domain is not None:
        _wire_owner_scratch(sdfg, idx_name, check_state, check_node, domain=domain)

    # trap: top-level tasklet reading only ``trap_sym`` (bound to the count on the incoming
    # edge), so no connectors. ``side_effects`` keeps DeadDataflowElimination from pruning it --
    # else the whole guard chain feeding ``trap_sym`` looks dead and the scatter goes unguarded.
    trap_state: SDFGState | None = None
    if emit_trap:
        trap_state = region.add_state(f"_scatter_guard_trap_{idx_name}")
        tutil.add_abort_guard(trap_state, f"check_assumption_{idx_name}", f"{trap_sym} > 0")

    return check_state, trap_state, count_name, trap_sym


def insert_row_injective_guard(
    sdfg: SDFG, source: str, lowest: symbolic.SymbolicType = 0, reach: symbolic.SymbolicType = 0
) -> str:
    """Check once, at ``sdfg``'s entry, that each row of the two-dimensional integer input ``source``, which nothing
    writes, holds pairwise distinct entries (``DISTINCT`` by row): one ``ScatterConflictCheck`` per row, O(rows * cols)
    in all. A scatter through a whole copy of any one row is then conflict-free. Returns the symbol counting the rows
    that hold a value twice, bound on the guard's exit; a second call for ``source`` returns the same symbol.

    :param lowest: The smallest entry that can be a slot (:func:`scatter_index_window` of the copies scattered
        through). Entries below it are not counted.
    :param reach: The largest extent a copy subscripts (:func:`scatter_index_reach`), 0 if unknown.
    """
    total = f"__row_guard_dups_{source}"
    if total in sdfg.symbols:
        for region in sdfg.all_control_flow_regions():
            if region.label == f"_row_guard_{source}":
                for node, _ in region.all_nodes_recursive():
                    if isinstance(node, ScatterConflictCheck):
                        node.lowest = sympy.Min(node.lowest, lowest)
                        node.reach = 0 if 0 in (node.reach, reach) else sympy.Max(node.reach, reach)
        return total
    rows, cols = sdfg.arrays[source].shape
    row = f"__row_guard_r_{source}"
    original_start = sdfg.start_block
    # Derive the scatter domain before mutating ``sdfg``: adding a detached ``init`` as start_block
    # disconnects ``original_start`` from the CFG entry until the guard loop is wired in below.
    domain = scatter_index_domain(sdfg, source)
    init = sdfg.add_state(f"_row_guard_init_{source}", is_start_block=True)
    loop = LoopRegion(f"_row_guard_{source}", f"{row} < {rows}", row, f"{row} = 0", f"{row} = {row} + 1", sdfg=sdfg)
    sdfg.add_node(loop)
    sdfg.add_symbol(total, dtypes.int64)
    window = ScatterIndexSlice(dim=1, offset="0", extent=str(cols), stride="1", fixed={0: row})
    check, no_trap, count, flag = build_guard_states(
        sdfg,
        source,
        emit_trap=False,
        index_slice=window,
        region=loop,
        domain=domain,
        derive_domain=False,
        lowest=lowest,
        reach=reach,
    )
    found = loop.add_state(f"_row_guard_found_{source}")
    summed = loop.add_state(f"_row_guard_sum_{source}")
    loop.add_edge(check, found, dace.InterstateEdge(assignments={flag: count}))
    loop.add_edge(found, summed, dace.InterstateEdge(assignments={total: f"{total} + {flag}"}))
    sdfg.add_edge(init, loop, dace.InterstateEdge(assignments={total: "0"}))
    sdfg.add_edge(loop, original_start, dace.InterstateEdge())
    return total


#: ``lowest`` of a check that must count every value of the index array: nothing says which are slots.
EVERY_VALUE = -(2**62)


def scatter_index_window(sdfg: SDFG, idx_name: str) -> tuple[symbolic.SymbolicType, symbolic.SymbolicType | None]:
    """``(lowest, capacity)``: the values of ``idx_name`` that can be a slot of a scatter are ``lowest`` to
    ``lowest + capacity - 1``. A ``capacity`` of ``None`` is unknown: the check sizes its buffer at run time and counts
    every value from ``lowest`` on.

    A scatter ``a[idx[i] + b] = ...`` stays in bounds while ``idx[i] + b`` is below ``a``'s extent, so the extent and
    the slot's offset bound the values, with no runtime sweep. ``lowest`` is 0 or negative: a value below it is never a
    slot, as the sentinel of a masked scatter is not.

    :param sdfg: The SDFG owning ``idx_name``.
    :param idx_name: The scatter index array.
    :returns: ``(lowest, capacity)``; ``lowest`` is :data:`EVERY_VALUE` when a slot's offset is unknown here.
    """
    # Local import: ``guarded_scatter`` imports this module at load time
    from dace.transformation.passes.parallelization.contracts.guarded_scatter import scatter_slot_uses

    own, inner_lowest = [], []
    inner = False
    for nested in sdfg.all_sdfgs_recursive():
        uses = scatter_slot_uses(nested, idx_name)
        if nested is sdfg:
            own = uses
        elif uses:
            inner = True
            inner_lowest += [value_window(nested, *use)[0] for use in uses]
    windows = [value_window(sdfg, *use) for use in own]
    lows = [low for low, _ in windows] + inner_lowest
    if EVERY_VALUE in lows:
        return EVERY_VALUE, None
    lowest = sympy.Min(0, *lows)
    uppers = [upper for _, upper in windows]
    if inner or not uppers or None in uppers:
        # A nested SDFG's extents are not the ones of this one
        return (lowest if not inner or lowest == 0 else EVERY_VALUE), None
    return lowest, sympy.Max(*uppers) - lowest


def scatter_index_domain(sdfg: SDFG, idx_name: str) -> symbolic.SymbolicType | None:
    """The ``capacity`` of :func:`scatter_index_window`: the length of the check's tag array, or ``None``."""
    return scatter_index_window(sdfg, idx_name)[1]


def scatter_index_reach(sdfg: SDFG, idx_name: str) -> symbolic.SymbolicType:
    """The largest extent a value of ``idx_name`` subscripts in the scatters of ``sdfg``, or 0 where one is unknown
    here (``ScatterConflictCheck.reach``)."""
    # Local import: ``guarded_scatter`` imports this module at load time
    from dace.transformation.passes.parallelization.contracts.guarded_scatter import scatter_slot_uses

    extents = []
    for nested in sdfg.all_sdfgs_recursive():
        uses = scatter_slot_uses(nested, idx_name)
        if uses and nested is not sdfg:
            return 0
        extents += [extent for _, _, extent in uses]
    return 0 if not extents or None in extents else sympy.Max(*extents)


def value_window(
    sdfg: SDFG, slot: str | None, value: str, extent: symbolic.SymbolicType
) -> tuple[symbolic.SymbolicType, symbolic.SymbolicType | None]:
    """``(low, upper)``: the values ``value`` for which ``slot``, an expression of it, lies in ``0 .. extent - 1`` are
    in ``[low, upper)``. ``slot`` is ``None`` where it was not seen: the value is taken for the slot itself, without an
    upper bound."""
    if slot is None:
        return 0, None
    coefficients = symbolic.affine_coefficients(slot, value)
    if coefficients is None:
        return EVERY_VALUE, None
    scale, offset = coefficients
    offset_names = {str(sym) for sym in offset.free_symbols}
    if not scale.is_Integer or scale == 0 or offset.atoms(sympy.Function):
        return EVERY_VALUE, None
    if offset_names and not names_are_free_symbols(sdfg, offset_names):
        return EVERY_VALUE, None
    if scale > 0:
        low = -offset if scale == 1 else -symbolic.int_floor(offset, scale)
    else:
        low = offset - extent + 1 if scale == -1 else -symbolic.int_floor(extent - 1 - offset, -scale)
    return low, low + extent


def names_are_free_symbols(sdfg: SDFG, names: set[str]) -> bool:
    """``names <= sdfg.free_symbols``, without the whole-SDFG walk when the answer is plainly yes.

    ``free_symbols`` holds every declared symbol and drops only what ``sdfg`` itself defines: array
    names, constants, interstate-edge assignment targets (conditional branches included) and loop
    variables. A declared name none of those claims is therefore in it; anything else walks.
    """
    if not all(n in sdfg.symbols and n not in sdfg.arrays and n not in sdfg.constants_prop for n in names):
        return names <= set(sdfg.free_symbols)
    for region in sdfg.all_control_flow_regions():
        if isinstance(region, LoopRegion) and region.loop_variable in names:
            return names <= set(sdfg.free_symbols)
        if any(names & edge.data.assignments.keys() for edge in region.edges()):
            return names <= set(sdfg.free_symbols)
    return True


def _wire_owner_scratch(
    sdfg: SDFG,
    idx_name: str,
    check_state: SDFGState,
    check_node: nodes.LibraryNode,
    domain: symbolic.SymbolicType,
) -> None:
    """Give the conflict check a DaCe-owned tag array sized by the scatter target's domain.

    Without it the libnode sweeps ``idx`` for its maximum on every call and sizes a buffer from
    that, kept per thread by the runtime and grown only when the maximum grows, inside the timed
    body. As a transient it is allocated
    once in ``__dace_init`` (``Persistent``), which is legal exactly when the size's symbols are
    SDFG parameters, the same eligibility rule
    :func:`~dace.transformation.auto.auto_optimize.make_transients_persistent` uses; the size is
    then fixed at init, so as with every persistent transient the caller must not grow those
    symbols between calls to one compiled SDFG. Sizes that fail the rule fall back to ``SDFG``
    lifetime (allocated at program entry instead of at init).

    Storage is pinned to host memory: the check runs in host code on every backend.
    """
    lifetime = (
        dtypes.AllocationLifetime.Persistent
        if names_are_free_symbols(sdfg, set(symbolic.symlist(domain)))
        else dtypes.AllocationLifetime.SDFG
    )
    # int64 DELIBERATELY, and not to be narrowed. The tag holds an index, and an index is kept at
    # 64 bits for safety here even though the array is domain-sized and both passes walk it by
    # ``idx[i]``: a narrower tag wraps, and two writers whose indices agree modulo the tag width
    # then read each other's tag back as their own -- a MISSED duplicate, which is the one failure
    # this check may not have. Trading that for random-access traffic is not a trade worth making.
    owner_name, _ = sdfg.add_array(
        f"{_OWNER_PREFIX}{idx_name}",
        [domain],
        dtypes.int64,
        transient=True,
        storage=dtypes.StorageType.CPU_Heap,
        lifetime=lifetime,
        find_new_name=True,
    )
    check_node.add_out_connector(ScatterConflictCheck.SCRATCH_CONNECTOR_NAME)
    check_state.add_edge(
        check_node,
        ScatterConflictCheck.SCRATCH_CONNECTOR_NAME,
        check_state.add_write(owner_name),
        None,
        mm.Memlet(data=owner_name, subset=subsets.Range([(0, domain - 1, 1)])),
    )


def top_level_block(block, region):
    """The block of ``region`` itself that holds ``block``, at any nesting depth: a definer inside a loop
    is ordered by the loop it sits in (nfa_frontier)."""
    while block.parent_graph is not region:
        block = block.parent_graph
    return block


def _splice_guard_into_cfg(
    region: SDFG,
    check_state: SDFGState,
    trap_state: SDFGState | None,
    count_name: str,
    trap_sym: str,
    def_states: set[ControlFlowBlock],
    original_start,
) -> None:
    """Splice ``check -> [trap] -> downstream`` in at the earliest legal CFG point of ``region``
    (the same control-flow region the guard states were added to -- ``sdfg`` itself, or the
    hoisted ``region`` from :func:`insert_scatter_guard`).

    The edge leaving the last guard state binds the count to ``trap_sym``: onto ``check ->
    trap`` when a trap is emitted, else onto the edge out of ``check`` (the caller then
    dispatches on the symbol, e.g. a parallel-vs-sequential ``ConditionalBlock``).

    - ``def_states`` empty (``idx_name`` has no internal writes) -> the chain becomes the start.
    - Otherwise -> inserted right after the topologically-latest top-level definer state.
    """
    if trap_state is not None:
        region.add_edge(check_state, trap_state, dace.InterstateEdge(assignments={trap_sym: count_name}))
        chain_tail = trap_state
        downstream_iedge_assignments = None
    else:
        chain_tail = check_state
        downstream_iedge_assignments = {trap_sym: count_name}

    if def_states:
        topo_order = list(region.bfs_nodes(original_start))
        last_def = max(def_states, key=topo_order.index)
        if region.out_degree(last_def) == 0:
            # The count is bound on the edge out of the check, also at the end of a branch
            region.add_state_after(last_def, f"{check_state.label}_done")
        for e in list(region.out_edges(last_def)):
            region.remove_edge(e)
            if downstream_iedge_assignments is not None:
                merged = dict(e.data.assignments or {})
                merged.update(downstream_iedge_assignments)
                region.add_edge(chain_tail, e.dst, dace.InterstateEdge(condition=e.data.condition, assignments=merged))
            else:
                region.add_edge(chain_tail, e.dst, e.data)
        region.add_edge(last_def, check_state, dace.InterstateEdge())
    else:
        region.add_edge(chain_tail, original_start, dace.InterstateEdge(assignments=downstream_iedge_assignments))
        region.start_block = region.node_id(check_state)


# Public re-exports for the explicit-API style ("call this function") on top of
# the Pass class. Callers that already know which idx arrays need guarding
# typically use ``insert_scatter_guard`` directly; callers driving a batch via
# the Pass pipeline use ``GuardScatterConflicts``.
__all__ = [
    "GuardScatterConflicts",
    "ScatterIndexSlice",
    "build_guard_states",
    "guard_region",
    "guard_window",
    "index_definitions",
    "insert_row_injective_guard",
    "insert_scatter_guard",
    "names_are_free_symbols",
    "scatter_index_domain",
    "scatter_index_is_provably_injective",
    "scatter_index_window",
]
