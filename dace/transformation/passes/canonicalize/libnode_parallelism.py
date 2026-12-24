# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Whether a CPU library node opens its own parallel region, and the implementation that follows."""

import sympy

from dace import dtypes, symbolic
from dace.libraries.standard.nodes.arg_reduce import ArgReduce
from dace.libraries.standard.nodes.copy import CopyLibraryNode, select_copy_implementation
from dace.libraries.standard.nodes.fill import FillLibraryNode, select_fill_implementation
from dace.libraries.standard.nodes.find_first import FindFirst
from dace.libraries.standard.nodes.reduce import Reduce
from dace.libraries.standard.nodes.scan import Scan
from dace.sdfg import SDFG, nodes
from dace.sdfg.state import SDFGState, SymbolResolver
from dace.transformation import helpers as xfh

#: Fewest elements of work for which a parallel region pays for its fork and join.
PARALLEL_MIN_WORK_PER_REGION = 256


def serial_on_loop_reentry(node: nodes.LibraryNode) -> bool:
    """Whether a parallel schedule of ``node`` is serialized when an enclosing loop re-enters it. ``FindFirst`` opts
    out: a lifted early exit's chunk loop re-enters the search once per chunk of work, which the fork amortizes as it
    does a map's."""
    return not isinstance(node, FindFirst)


def libnode_work_is_below_break_even(node: nodes.LibraryNode, state: SDFGState) -> bool:
    """Whether ``node`` moves PROVABLY too few elements to pay for its own OpenMP region.

    The compile-time home of a decision the runtime used to re-take for itself: ``dace/scan.hpp``
    carried a ``PARALLEL_MIN_ELEMENTS_CONTIGUOUS`` gate that re-tested the element count on every
    call. Canonical form is parallel and the specialization band decides what goes back to
    sequential, so the gate belonged here, once, and not in the emitted kernel forever.

    Only a PROVABLY small count is sequential. A symbolic one is assumed big and stays parallel --
    reading "unknown" as "small" would single-thread every dynamically sized reduction and scan in
    the program, which is the opposite of the canonical form. The threshold is
    ``PARALLEL_MIN_WORK_PER_REGION``.

    :param node: the library node to classify.
    :param state: the state containing it.
    :returns: ``True`` only when the element count is provably below the break-even.
    """
    threshold = PARALLEL_MIN_WORK_PER_REGION
    counts = [e.data.subset.num_elements() for e in state.in_edges(node) if e.data.subset is not None]
    if not counts:
        return False
    biggest = counts[0]
    for count in counts[1:]:
        biggest = sympy.Max(biggest, count)

    facts = SymbolResolver().facts_at(state, node)
    margin = symbolic.simplify(biggest - threshold, facts)
    return symbolic.ask(symbolic.predicate_relation(symbolic.Predicate.NEGATIVE, margin), facts) is symbolic.Truth.TRUE


def libnode_runs_multicore(node: nodes.LibraryNode) -> bool:
    """Whether ``node``'s OWN schedule is one that runs as an OpenMP team on the CPU.

    The other half of the top-level rule. Being top-level only says nobody re-enters the node; it
    does not say the node would run multicore. Opening a parallel region is right only when both
    hold, so this answers the second question and :func:`libnode_is_sequential` the first.

    ``Default`` counts as multicore: the enum documents it as the scope-default PARALLEL schedule and
    ``dtypes.SCOPEDEFAULT_SCHEDULE[None]`` resolves a top-level scope to ``CPU_Multicore``, so a node
    a pass introduces before :func:`~dace.sdfg.infer_types.set_default_schedule_and_storage_types`
    has run is not misread as sequential and silently single-threaded. Every other schedule
    (``Sequential``, ``MPI``, ``SVE_Map``, the GPU and Snitch ones) names an execution context that
    is not an OpenMP team, and takes the single-core expansion.

    :param node: the library node to classify.
    :returns: True if the node's schedule would run as an OpenMP team.
    """
    return node.schedule in (dtypes.ScheduleType.Default, *dtypes.CPU_SCHEDULES)


def libnode_domain_small(node: nodes.LibraryNode, state: SDFGState) -> bool:
    """Whether every memlet of ``node`` moves a ``SMALL`` volume (:func:`~dace.symbolic.is_small_extent`): a
    library node is a map over a blackbox, with no inner domain to share out instead.

    :param node: The library node.
    :param state: The state containing ``node``.
    """
    facts = state.sdfg.facts()
    volumes = [edge.data.volume for edge in state.all_edges(node) if not edge.data.is_empty()]
    return bool(volumes) and all(symbolic.is_small_extent(volume, facts) for volume in volumes)


def libnode_reads_data_segment(node: nodes.LibraryNode, state: SDFGState) -> bool:
    """Whether a sequential loop encloses ``node``, a memlet volume of it is read from data (a CSR row), and every memlet
    volume is that data times only a small extent: a handful of elements per entry that nothing bounds at compile
    time, as for a map
    (:mod:`~dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes`, rule 4).

    :param node: The library node.
    :param state: The state containing ``node``.
    """
    from dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes import (
        assigned_in_enclosing_loop,
        data_derived,
        in_sequential_loop,
    )  # Avoid an import cycle.

    if not in_sequential_loop(state):
        return False
    facts = state.sdfg.facts()
    segment = False
    for edge in state.all_edges(node):
        if edge.data.is_empty():
            continue
        volume = symbolic.pystr_to_symbolic(edge.data.volume)
        # A segment is read from data by the loop's iteration; an extent read once before the loop (``kdim``) is not
        moving = assigned_in_enclosing_loop(state, {str(free) for free in volume.free_symbols})
        derived = {
            free for free in volume.free_symbols if str(free) in moving and data_derived(state.sdfg, {str(free)})
        }
        segment = segment or bool(derived)
        # Any memlet large besides its segments is large work (``nbase x notcnv`` Ritz block over ``npwx`` plane
        # waves): the node is a handful of elements only when every memlet is
        if not symbolic.is_small_extent(volume.subs(dict.fromkeys(derived, 1)), facts):
            return False
    return segment


def libnode_is_sequential(node: nodes.LibraryNode, state: SDFGState, sdfg: SDFG) -> bool:
    """Whether ``node`` must NOT open its own parallel region -- it lowers to its efficient single-core expansion
    instead. A library node follows the rules of a map over a blackbox: sequential under a parallel parent map, over a
    ``SMALL`` domain (:func:`libnode_domain_small`), or over a data segment under a sequential loop
    (:func:`libnode_reads_data_segment`). A sequential loop alone is no reason: it multiplies the fork and the work
    alike, and under a parent that is sequential because it is small the node IS the axis of parallelism.

    The storage-derived ``node.schedule`` is NOT a reliable signal here:
    :func:`~dace.sdfg.infer_types.set_default_schedule_and_storage_types` sets a library node's
    schedule from the *storage* of its neighbouring memlets (``CPU_Heap`` ->
    ``ScheduleType.CPU_Multicore``), NOT from the parallelism of the enclosing scope, so a ``Reduce``
    nested in a parallel map can carry ``CPU_Multicore`` and would then wrongly open a nested
    ``#pragma omp parallel`` per outer iteration -- the "constant parallel reductions" catastrophe.
    Determine sequentiality from SCOPE instead.

    A ``NestedSDFG`` node carries no ``schedule`` of its own, so "lives inside a sequential nested
    SDFG" is not a distinct case to probe for:
    :func:`~dace.transformation.helpers.get_parent_map_and_loop_scopes` walks OUT across every
    nested-SDFG boundary up to the root and yields every enclosing ``MapEntry`` / ``LoopRegion``
    regardless of how many nsdfg levels separate ``node`` from them. A genuinely top-level node
    returns ``False`` and is free to open its own OpenMP / device-parallel region.

    :param node: The library node to classify.
    :param state: The state containing ``node``.
    :param sdfg: The root SDFG.
    :returns: True if ``node`` runs on one core.
    """
    if node.schedule == dtypes.ScheduleType.Sequential:
        return True
    for scope in xfh.get_parent_map_and_loop_scopes(sdfg, node, state):
        if isinstance(scope, nodes.MapEntry) and scope.map.schedule != dtypes.ScheduleType.Sequential:
            return True
    if libnode_domain_small(node, state):
        return True
    return serial_on_loop_reentry(node) and libnode_reads_data_segment(node, state)


def apply_cpu_library_parallelism(node: nodes.LibraryNode, state: SDFGState, sdfg: SDFG) -> bool:
    """Pick the CPU lowering of the library nodes whose parallel form depends on their SCOPE.

    The single home for the CPU parallel-lowering rule, shared by :func:`~dace.transformation.auto.auto_optimize.set_fast_implementations`
    and canonicalize's
    :func:`~dace.transformation.passes.finalize.finalize.canonicalize_set_fast_implementations`,
    so the ``auto_optimize`` and ``canonicalize`` paths cannot drift onto different implementations
    of the same node. :func:`~dace.transformation.auto.auto_optimize.find_fast_library` lists only the vendor BLAS names, so without this the
    nodes below all fell through to the terminal ``pure`` fallback and a top-level reduction/scan lost
    its parallelism.

    A node opens its own parallel region only when it is top-level (nothing re-enters it --
    :func:`libnode_is_sequential`) AND its own schedule would run as an OpenMP team
    (:func:`libnode_runs_multicore`). Fail either half -- re-entered inside a parallel map or a loop,
    or scheduled onto something that is not an OpenMP team -- and it takes its efficient single-core
    expansion instead.

    * ``Reduce`` / ``ArgReduce``: ``CPU`` (privatized ``reduction(op:var)``; for ArgReduce a
      ``declare reduction`` over the (value, index) pair) vs the plain ``pure`` accumulate loop --
      never a contended ``omp atomic`` or a re-forked team per outer iteration.
    * ``Scan`` / ``ScatterConflictCheck``: ``CPU`` (OpenMP 5.0 ``reduction(inscan,..)`` +
      ``#pragma omp scan`` for the scan; an OpenMP tagged-write + verify for the conflict check) vs
      the serial ``pure`` form.
    * ``Sort`` / ``IntegerSort``: ``CPU`` (rows, or one long row's blocks, over the team) vs ``sequential``.
    * ``Copy`` / ``Memset``: ``Auto`` at top level, whose own size gate routes a large contiguous
      transfer to the element map that DaCe parallelizes across threads. A nested node asks its OWN
      selector for a concrete expansion, because the contiguous-only single-call forms would raise.

    :param node: The library node to select an implementation for.
    :param state: The state containing ``node``.
    :param sdfg: The root SDFG.
    :returns: True if ``node`` is one of the governed types and its implementation was set.
    """
    from dace.libraries.sort.nodes import IntegerSort, ScatterConflictCheck, Sort

    if not isinstance(
        node, (Reduce, ArgReduce, Scan, ScatterConflictCheck, Sort, IntegerSort, CopyLibraryNode, FillLibraryNode)
    ):
        return False
    # A node that opts out of the selection chose its own lowering: a masked tile copy is a ``CopyLibraryNode`` but is
    # lowered from the vectorizer's target ISA.
    if not node.auto_select_implementation:
        return False
    impls = type(node).implementations
    # The rule, both halves. A node opens its own parallel region only when nothing re-enters it
    # (:func:`libnode_is_sequential`) AND its own schedule would run as an OpenMP team
    # (:func:`libnode_runs_multicore`); a node re-entered by an outer parallel map or loop, or one
    # scheduled onto anything that is not an OpenMP team, takes the single-core expansion. Then the
    # size rule: provably too little work to pay for a region of its own. That one covers the
    # copy/fill nodes through their own selectors, so it is applied to the rest.
    sequential = libnode_is_sequential(node, state, sdfg) or not libnode_runs_multicore(node)
    if not sequential and not isinstance(node, (CopyLibraryNode, FillLibraryNode)):
        sequential = libnode_work_is_below_break_even(node, state)
    if isinstance(node, (Reduce, ArgReduce, Scan, ScatterConflictCheck, Sort, IntegerSort)):
        # The single-core lowering, by name, pinned Sequential.
        node.implementation = "sequential" if sequential else ("CPU" if "CPU" in impls else node.implementation)
        # A reduction the chosen lowering refuses (a degenerate one, a struct element type) takes the pure maps
        if isinstance(node, Reduce) and impls[node.implementation].unsupported(node, state, state.sdfg) is not None:
            node.implementation = "pure"
    elif isinstance(node, CopyLibraryNode):
        node.implementation = select_copy_implementation(node, state) if sequential else "Auto"
    else:
        node.implementation = select_fill_implementation(node, state) if sequential else "Auto"
    return True
