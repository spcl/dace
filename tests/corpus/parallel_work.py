# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""How much of an SDFG's work runs in parallel, and how often its threads start: two numbers that do not move when a pass
fuses or splits maps, which a count of maps does.

Imports nothing but DaCe, so that a survey over many commits can carry the file along.
"""

import dataclasses
import itertools
import math
from collections.abc import Callable, Collection, Iterable, Mapping
from typing import NamedTuple

import sympy

from dace import data, dtypes, symbolic
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    BreakBlock,
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    ReturnBlock,
)
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.canonicalize.libnode_parallelism import libnode_is_sequential, libnode_runs_multicore

Values = Mapping[str, int]


class Uncounted(NamedTuple):
    """A loop, map or library node whose size the values do not give."""

    reason: str
    #: Whether it runs in parallel itself, or inside of something that does.
    parallel: bool
    iteration: "ParallelWork"


@dataclasses.dataclass
class ParallelWork:
    """The work of one run, or of one iteration of a loop whose trip count is unknown.

    A tasklet is one unit of work per execution, a library node one per element of its largest operand: as many as the
    map it was lifted from.
    """

    total: int = 0
    #: The part of ``total`` inside a parallel map, or in a library node that runs on a team.
    parallel: int = 0
    #: How often a parallel region is entered from sequential code.
    entries: int = 0
    #: What ``total``, ``parallel`` and ``entries`` leave out, by name: a trip count read from data, or none at all (a
    #: while loop), with the numbers of one iteration.
    unknown: dict[str, Uncounted] = dataclasses.field(default_factory=dict)

    @property
    def coverage(self) -> float:
        """The share of the known work that runs in parallel; 1 without work."""
        return self.parallel / self.total if self.total else 1.0

    def add(self, other: "ParallelWork", times: int = 1) -> None:
        """Count ``other`` ``times`` more. A loop unknown on both sides keeps the iteration with more work."""
        self.total += times * other.total
        self.parallel += times * other.parallel
        self.entries += times * other.entries
        if times == 0:
            return
        for name, loop in other.unknown.items():
            if name not in self.unknown or self.unknown[name].iteration.total < loop.iteration.total:
                self.unknown[name] = loop

    def on_one_thread(self) -> "ParallelWork":
        """The same work, none of it in parallel."""
        unknown = {
            name: Uncounted(loop.reason, False, loop.iteration.on_one_thread()) for name, loop in self.unknown.items()
        }
        return ParallelWork(self.total, unknown=unknown)

    def sequential_loops(self) -> dict[str, "ParallelWork"]:
        """One iteration of every loop of unknown length that runs one iteration after the other, nested ones too."""
        found = {name: loop.iteration for name, loop in self.unknown.items() if not loop.parallel}
        for loop in self.unknown.values():
            found |= loop.iteration.sequential_loops()
        return found

    def lines(self, indent: str = "") -> list[str]:
        """The numbers as text, one line per loop left out."""
        text = [
            f"{indent}coverage {self.coverage:.4f} ({self.parallel} of {self.total}), region entries {self.entries}"
        ]
        for name, loop in sorted(self.unknown.items()):
            kind = "parallel" if loop.parallel else "sequential"
            text.append(f"{indent}  {kind} {name}, {loop.reason}, per iteration:")
            text += loop.iteration.lines(indent + "    ")
        return text


def sized(sdfg: SDFG, size: int) -> dict[str, int]:
    """``size`` for every free symbol of ``sdfg`` and every integer scalar that is passed in and never written."""
    written = {
        node.data for nested in sdfg.all_sdfgs_recursive() for state in nested.states()
        for node in state.data_nodes() if state.in_degree(node)
    }  # fmt: skip
    scalars = {
        name
        for name, desc in sdfg.arrays.items()
        if isinstance(desc, data.Scalar)
        and not desc.transient
        and desc.dtype in dtypes.INTEGER_TYPES
        and desc.dtype != dtypes.bool_
    }
    return dict.fromkeys(sorted({str(symbol) for symbol in sdfg.free_symbols} | (scalars - written)), size)


def parallel_work(sdfg: SDFG, values: Values, every_branch: bool = False) -> ParallelWork:
    """Measure ``sdfg`` for the given ``values`` of its symbols, and of scalars that it only reads.

    Every branch that the values do not rule out counts as run, the sequential fallback of a runtime guard too: a loop
    that gains a guarded parallel form gains coverage, and a map that turns into one loses some. With ``every_branch``
    the values rule out none, for sizes made up to compare two versions of a program (:func:`sized`).

    :raises ValueError: If a free symbol of ``sdfg`` has no value.
    """
    missing = sorted(set(map(str, sdfg.free_symbols)) - set(values))
    if missing:
        raise ValueError(f"no value for the symbols {missing}")
    return Walk(sdfg, every_branch).region(sdfg, dict(values), False)


class Walk:
    """One measurement. Repeated bodies with the same values are measured once."""

    def __init__(self, root: SDFG, every_branch: bool):
        self.root = root
        self.every_branch = every_branch
        self.read_names: dict[int, frozenset[str]] = {}
        self.labels: dict[int, str] = {}
        self.measured: dict[tuple, ParallelWork] = {}

    # Values

    def value(self, expression: object, values: Values) -> int | None:
        """``expression`` as an integer, or None if it reads anything without a value."""
        try:
            parsed = symbolic.pystr_to_symbolic(expression)
            names = free_names(parsed)
            if not names <= values.keys() or symbolic.arrays(parsed):
                return None
            result = float(symbolic.evaluate(parsed, {name: values[name] for name in names}))
        except (TypeError, ValueError, SyntaxError, AttributeError, ZeroDivisionError):
            return None
        return int(result) if result.is_integer() else None

    def decided(self, condition: str, values: Values) -> bool | None:
        """Whether ``condition`` holds, or None if the values do not say."""
        if self.every_branch:
            return None
        try:
            parsed = symbolic.pystr_to_symbolic(condition)
            names = free_names(parsed)
            if not names <= values.keys() or symbolic.arrays(parsed):
                return None
            return bool(symbolic.evaluate(parsed, {name: values[name] for name in names}))
        except (TypeError, ValueError, SyntaxError, AttributeError, ZeroDivisionError):
            return None

    def region_names(self, region: ControlFlowBlock) -> frozenset[str]:
        """Every name an extent, condition or assignment in ``region`` may read."""
        if id(region) not in self.read_names:
            names: set[str] = set()
            for block in region.all_control_flow_blocks():
                if isinstance(block, SDFGState):
                    names |= self.node_names(block, block.nodes())
            for inner in region.all_control_flow_regions():
                for code in inner.get_meta_codeblocks():
                    names |= code.get_free_symbols()
            for edge in region.all_interstate_edges():
                names |= set(edge.data.free_symbols) | set(edge.data.condition.get_free_symbols())
            self.read_names[id(region)] = frozenset(names)
        return self.read_names[id(region)]

    def node_names(self, state: SDFGState, members: Iterable[nodes.Node]) -> set[str]:
        """The names that the extents of ``members`` and of what is in them read."""
        names: set[str] = set()
        for node in members:
            if isinstance(node, nodes.MapEntry):
                names |= {str(symbol) for symbol in node.map.range.free_symbols}
            elif isinstance(node, nodes.LibraryNode):
                for edge in state.all_edges(node):
                    names |= free_names(symbolic.pystr_to_symbolic(edge.data.volume))
            elif isinstance(node, nodes.NestedSDFG):
                for mapped in node.symbol_mapping.values():
                    names |= free_names(symbolic.pystr_to_symbolic(mapped))
                names |= self.region_names(node.sdfg)
        return names

    def name(self, element: ControlFlowBlock | nodes.Node, label: str) -> str:
        """``label``, numbered if another loop, map or node in the SDFG has it as well."""
        if id(element) not in self.labels:
            taken = set(self.labels.values())
            candidates = itertools.chain([label], (f"{label}#{number}" for number in itertools.count(2)))
            self.labels[id(element)] = next(candidate for candidate in candidates if candidate not in taken)
        return self.labels[id(element)]

    # The walk

    def region(self, region: ControlFlowRegion, values: dict[str, int], inside: bool) -> ParallelWork:
        """The blocks of ``region`` in order, each with the values every way into it agrees on."""
        names = self.region_names(region)
        key = (id(region), inside, tuple(sorted((k, v) for k, v in values.items() if k in names)))
        if key in self.measured:
            return self.measured[key]
        work = ParallelWork()
        arriving: dict[ControlFlowBlock, list[dict[str, int]]] = {region.start_block: [values]}
        waiting = {block: region.in_degree(block) for block in region.nodes()}
        ready = [region.start_block]
        done = set()
        while ready:
            block = ready.pop()
            done.add(block)
            ways = arriving.get(block, [])
            here = {k: v for k, v in ways[0].items() if all(way.get(k) == v for way in ways[1:])} if ways else {}
            work.add(self.block(block, here, inside))
            here = self.after(block, here)
            for edge in region.out_edges(block):
                if self.decided(edge.data.condition.as_string, here) is not False:
                    arriving.setdefault(edge.dst, []).append(self.assigned(edge.data.assignments, here))
                waiting[edge.dst] -= 1
                if waiting[edge.dst] == 0:
                    if arriving.get(edge.dst):
                        ready.append(edge.dst)
                    else:
                        done.add(edge.dst)
        if len(done) != region.number_of_nodes():
            work.unknown[f"{region.label} (goto loop)"] = Uncounted("unstructured control flow", inside, ParallelWork())
        self.measured[key] = work
        return work

    def block(self, block: ControlFlowBlock, values: dict[str, int], inside: bool) -> ParallelWork:
        if isinstance(block, SDFGState):
            return self.scope(block, None, values, inside)
        if isinstance(block, LoopRegion):
            return self.loop(block, values, inside)
        if isinstance(block, ConditionalBlock):
            return self.branches(block, values, inside)
        if isinstance(block, ControlFlowRegion):
            return self.region(block, values, inside)
        return ParallelWork()

    def loop(self, loop: LoopRegion, values: dict[str, int], inside: bool) -> ParallelWork:
        body = {name: number for name, number in values.items() if name not in loop_analysis.assigned_symbols(loop)}
        counter = loop_analysis.loop_range(loop) if loop.loop_variable else None
        reason, bounds = "", [None]
        if counter is None:
            reason = "a while loop"
        elif any(isinstance(jump, BreakBlock) for jump in loop_analysis.loop_jumps(loop)) or any(
            isinstance(block, ReturnBlock) for block in loop.all_control_flow_blocks()
        ):
            reason = "an early exit"
        elif loop_analysis.loop_header_names(loop) & loop_analysis.written_names(loop):
            reason = "bounds that its body changes"
        else:
            bounds = [self.value(bound, body) for bound in counter]
            reason = "a range read from data, {}:{}:{}".format(*counter)
        if None in bounds:
            work = ParallelWork()
            work.unknown[self.name(loop, loop.label)] = Uncounted(reason, inside, self.region(loop, body, inside))
            return work
        return self.repeated(
            [bounds], [loop.loop_variable], self.region_names(loop), body, lambda at: self.region(loop, at, inside)
        )

    def repeated(
        self,
        ranges: list[list[int]],
        params: list[str],
        read: Collection[str],
        values: dict[str, int],
        measure: Callable[[dict[str, int]], ParallelWork],
    ) -> ParallelWork:
        """``measure`` over the inclusive ``ranges`` of ``params``, one by one only for the parameters in ``read``."""
        points = [range(begin, end + (1 if step > 0 else -1), step) for begin, end, step in ranges]
        moving = [d for d, param in enumerate(params) if param in read]
        repeats = math.prod(len(axis) for d, axis in enumerate(points) if d not in moving)
        work = ParallelWork()
        if repeats:
            for place in itertools.product(*(points[d] for d in moving)):
                work.add(measure(values | {params[d]: index for d, index in zip(moving, place)}), repeats)
        return work

    def branches(self, block: ConditionalBlock, values: dict[str, int], inside: bool) -> ParallelWork:
        """The branch that is taken, or every one that may be."""
        possible = []
        for condition, branch in block.branches:
            taken = True if condition is None else self.decided(condition.as_string, values)
            if taken is False:
                continue
            possible.append(self.region(branch, values, inside))
            if taken:
                break
        work = ParallelWork()
        for side in possible:
            work.add(side)
        return work

    def scope(
        self, state: SDFGState, entry: nodes.EntryNode | None, values: dict[str, int], inside: bool
    ) -> ParallelWork:
        """The nodes of ``state`` right inside ``entry``."""
        work = ParallelWork()
        for node in state.scope_children()[entry]:
            if isinstance(node, nodes.Tasklet):
                work.add(ParallelWork(1, int(inside)))
            elif isinstance(node, nodes.LibraryNode):
                work.add(self.library(state, node, values, inside))
            elif isinstance(node, nodes.NestedSDFG):
                work.add(self.region(node.sdfg, self.passed(state, node, values), inside))
            elif isinstance(node, nodes.MapEntry):
                work.add(self.map(state, node, values, inside))
            elif isinstance(node, nodes.EntryNode):
                body = self.scope(state, node, values, inside)
                work.add(
                    ParallelWork(unknown={self.name(node, node.label): Uncounted("a consume scope", inside, body)})
                )
        return work

    def map(self, state: SDFGState, entry: nodes.MapEntry, values: dict[str, int], inside: bool) -> ParallelWork:
        if not inside and has_one_thread(entry.map):
            return self.iterations(state, entry, values, True).on_one_thread()
        return self.iterations(state, entry, values, inside)

    def iterations(self, state: SDFGState, entry: nodes.MapEntry, values: dict[str, int], inside: bool) -> ParallelWork:
        parallel = entry.map.schedule != dtypes.ScheduleType.Sequential
        body = {name: number for name, number in values.items() if name not in entry.map.params}
        for edge in state.in_edges(entry):
            # A range symbol read from data at run time
            if edge.dst_conn is not None and not edge.dst_conn.startswith("IN_"):
                body.pop(edge.dst_conn, None)
                if edge.data.data in values:
                    body[edge.dst_conn] = values[edge.data.data]
        ranges = [[self.value(bound, body) for bound in axis] for axis in entry.map.range.ranges]
        work = ParallelWork(entries=int(parallel and not inside))
        if any(None in axis for axis in ranges):
            iteration = self.scope(state, entry, body, inside or parallel)
            reason = f"a range read from data, {entry.map.range}"
            work.unknown[self.name(entry, entry.map.label)] = Uncounted(reason, inside or parallel, iteration)
            return work
        if id(entry) not in self.read_names:
            members = state.scope_subgraph(entry, include_entry=False, include_exit=False).nodes()
            self.read_names[id(entry)] = frozenset(self.node_names(state, members))
        inner = self.repeated(
            ranges,
            entry.map.params,
            self.read_names[id(entry)],
            body,
            lambda at: self.scope(state, entry, at, inside or parallel),
        )
        if not inner.total and not inner.unknown:
            return ParallelWork()  # an empty range starts no team
        work.add(inner)
        return work

    def library(self, state: SDFGState, node: nodes.LibraryNode, values: dict[str, int], inside: bool) -> ParallelWork:
        sizes = [self.value(edge.data.volume, values) for edge in state.all_edges(node) if not edge.data.is_empty()]
        team = not inside and libnode_runs_multicore(node) and not libnode_is_sequential(node, state, self.root)
        known = [size for size in sizes if size is not None]
        if len(known) < len(sizes):
            one = ParallelWork(1, int(inside or team))
            name = self.name(node, node.label)
            return ParallelWork(
                entries=int(team), unknown={name: Uncounted("an operand sized by data", inside or team, one)}
            )
        size = max(known, default=1)
        return ParallelWork(size, size if inside or team else 0, int(team)) if size else ParallelWork()

    # What a block leaves behind

    def passed(self, state: SDFGState, node: nodes.NestedSDFG, values: dict[str, int]) -> dict[str, int]:
        """The values inside ``node``: its mapped symbols, and the scalars with a value that it is handed."""
        inner = {name: self.value(mapped, values) for name, mapped in node.symbol_mapping.items()}
        for edge in state.in_edges(node):
            if edge.data.data in values and isinstance(state.sdfg.arrays[edge.data.data], data.Scalar):
                inner[edge.dst_conn] = values[edge.data.data]
        return {name: number for name, number in inner.items() if number is not None}

    def assigned(self, assignments: Mapping[str, str], values: dict[str, int]) -> dict[str, int]:
        """``values`` after the assignments of one edge, which all read the values from before it."""
        new = {name: self.value(expression, values) for name, expression in assignments.items()}
        kept = {name: number for name, number in values.items() if name not in new}
        return kept | {name: number for name, number in new.items() if number is not None}

    def after(self, block: ControlFlowBlock, values: dict[str, int]) -> dict[str, int]:
        """``values`` without the names ``block`` may change."""
        if not isinstance(block, AbstractControlFlowRegion):
            return values
        return {name: number for name, number in values.items() if name not in loop_analysis.assigned_symbols(block)}


def free_names(parsed: object) -> set[str]:
    """The names of the free symbols of a parsed expression; a plain number has none."""
    return {str(symbol) for symbol in getattr(parsed, "free_symbols", ())}


def has_one_thread(shared: nodes.Map) -> bool:
    """Whether the team of a parallel map has one thread at any size: ``if(false)`` or ``num_threads(1)``."""
    condition = shared.omp_parallel_if
    return (shared.schedule in dtypes.CPU_SCHEDULES and shared.schedule.num_threads == 1) or (
        condition is not None and symbolic.pystr_to_symbolic(condition) == sympy.false
    )
