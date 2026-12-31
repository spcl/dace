# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A transient is allocated once, at the size its symbols have then. Where an assignment raises that size while the
array is allocated, and the array is written afterwards, the generated program stops with an error instead of writing
past the end of the buffer."""

from collections.abc import Iterator
from typing import NamedTuple

from ordered_set import OrderedSet

from dace import cpf_lowering, data, dtypes, symbolic
from dace.codegen.common import sym2cpp
from dace.sdfg import SDFG, SDFGState
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.state import AbstractControlFlowRegion, ControlFlowBlock, LoopRegion


def size_symbols(desc: data.Data) -> set[str]:
    return {str(symbol) for symbol in symbolic.pystr_to_symbolic(desc.total_size).free_symbols}


def states_from(block: ControlFlowBlock) -> Iterator[SDFGState]:
    """The states that can run once control has reached ``block``."""
    sdfg = block.sdfg
    while block is not sdfg:
        region = block.parent_graph
        seen = OrderedSet([block])
        frontier = [block]
        while frontier:
            for edge in region.out_edges(frontier.pop()):
                if edge.dst not in seen:
                    seen.add(edge.dst)
                    frontier.append(edge.dst)
        # A loop around runs its body again
        for reached in region.nodes() if isinstance(region, LoopRegion) else seen:
            if isinstance(reached, SDFGState):
                yield reached
            elif isinstance(reached, AbstractControlFlowRegion):  # A break, continue or return block has no states
                yield from reached.states()
        block = region


def written_from(block: ControlFlowBlock, name: str) -> bool:
    """Whether an element of ``name`` that depends on a symbol can be written once control has reached ``block``."""
    return any(
        any(subset is not None and subset.free_symbols for subset in (edge.data.subset, edge.data.other_subset))
        for state in states_from(block)
        for node in state.data_nodes()
        if node.data == name
        for edge in state.in_edges(node)
        if not edge.data.is_empty()
    )


class Lifetime(NamedTuple):
    """The scopes that allocate a transient and those that free it: SDFGs, control flow blocks and states."""

    allocated: list[SDFG | ControlFlowBlock]
    freed: list[SDFG | ControlFlowBlock]


def ancestors(block: ControlFlowBlock | SDFG) -> list[ControlFlowBlock | SDFG]:
    """``block`` and the regions around it, up to its SDFG."""
    chain = [block]
    while not isinstance(chain[-1], SDFG):
        chain.append(chain[-1].parent_graph)
    return chain


def allocated_before(block: ControlFlowBlock, lifetime: Lifetime) -> bool:
    """Whether the buffer can exist on an edge into ``block``."""
    around = ancestors(block)[1:]  # The regions the edge is part of
    for start in lifetime.allocated:
        for end in lifetime.freed or [block.sdfg]:
            # A scope around the edge, or one of another SDFG, holds the buffer while the edge runs
            if start in around or end in around or ancestors(start)[-1] is not block.sdfg:
                return True
            if start is end:
                continue
            starts, ends = ancestors(start), ancestors(end)
            region = next(r for r in starts[1:] if r in ends[1:])
            first, last = starts[starts.index(region) - 1], ends[ends.index(region) - 1]
            seen = OrderedSet([first])
            frontier = [first]
            while frontier:
                node = frontier.pop()
                for edge in region.out_edges(node) if node is not last else ():
                    if edge.dst not in seen:
                        seen.add(edge.dst)
                        frontier.append(edge.dst)
            seen.discard(first)
            if first is last or any(reached in seen for reached in ancestors(block)):
                return True
    return False


class GrowthChecks:
    """The capacities the program keeps, and the checks against them."""

    def __init__(self, top_sdfg: SDFG, sized_anew: set[tuple[int, str]], lifetimes: dict[tuple[int, str], Lifetime]):
        self.lifetimes = lifetimes
        #: ``(cfg_id, name)`` of each transient that has a check, to its SDFG
        self.watched: dict[tuple[int, str], SDFG] = {}
        for sdfg in top_sdfg.all_sdfgs_recursive():
            parent = sdfg.parent_nsdfg_node
            if parent is not None and is_devicelevel_gpu(sdfg.parent_sdfg, sdfg.parent, parent):
                continue  # Arrays inside a kernel have a size the kernel's code fixes, and cannot throw
            edges = [edge for edge in sdfg.all_interstate_edges() if edge.data.assignments]
            assigned = {name for edge in edges for name in edge.data.assignments}
            for name, desc in sdfg.arrays.items():
                if (
                    desc.transient
                    and isinstance(desc, data.Array)
                    and not isinstance(desc, (data.View, data.Reference))
                    and desc.lifetime != dtypes.AllocationLifetime.External
                    and (sdfg.cfg_id, name) not in sized_anew
                    and (sdfg.cfg_id, name) in lifetimes
                    and size_symbols(desc) & assigned
                    and any(self.may_outgrow(edge.dst, name, edge.data.assignments) for edge in edges)
                ):
                    self.watched[(sdfg.cfg_id, name)] = sdfg

    def may_outgrow(self, block: ControlFlowBlock, name: str, assignments: dict[str, str]) -> bool:
        """Whether ``assignments``, ahead of ``block``, may raise the size of ``name`` while it is allocated and written
        afterwards."""
        sdfg = block.sdfg
        desc = sdfg.arrays[name]
        if (
            not size_symbols(desc) & assignments.keys()
            or not allocated_before(block, self.lifetimes[(sdfg.cfg_id, name)])
            or not written_from(block, name)
        ):
            return False
        size = symbolic.pystr_to_symbolic(desc.total_size)
        values = {
            symbol: symbolic.pystr_to_symbolic(assignments[str(symbol)])
            for symbol in size.free_symbols
            if str(symbol) in assignments
        }
        smaller = symbolic.Relation(symbolic.RelationKind.LE, size.subs(values, simultaneous=True), size)
        return not symbolic.holds(smaller, sdfg.facts())

    @staticmethod
    def outlives_the_body(sdfg: SDFG, name: str) -> bool:
        """Whether ``name`` is allocated once for all runs of its SDFG's code. Any other buffer belongs to one run,
        and so does its capacity: threads run a nested SDFG's code at the same time."""
        return sdfg.arrays[name].lifetime in (dtypes.AllocationLifetime.Persistent, dtypes.AllocationLifetime.Global)

    def capacity(self, sdfg: SDFG, name: str) -> str:
        member = "__state->" if self.outlives_the_body(sdfg, name) else ""
        return f"{member}__capacity_{sdfg.cfg_id}_{name}"

    def declaration(self, sdfg: SDFG, name: str) -> str:
        # Signed: a size such as ``N - i - 1`` may fall below zero. No allocation yet has no limit
        return f"long long __capacity_{sdfg.cfg_id}_{name} = INT64_MAX;\n"

    def members(self) -> list[str]:
        """The capacities the state struct keeps."""
        return [
            self.declaration(sdfg, name)
            for (_, name), sdfg in self.watched.items()
            if self.outlives_the_body(sdfg, name)
        ]

    def locals(self, sdfg: SDFG) -> str:
        """The capacities declared where the code of ``sdfg`` starts."""
        return "".join(
            self.declaration(sdfg, name)
            for (cfg_id, name) in self.watched
            if cfg_id == sdfg.cfg_id and not self.outlives_the_body(sdfg, name)
        )

    def allocated(self, sdfg: SDFG, name: str) -> str:
        if (sdfg.cfg_id, name) not in self.watched:
            return ""
        return f"{self.capacity(sdfg, name)} = (long long)({sym2cpp(sdfg.arrays[name].total_size)});\n"

    def freed(self, sdfg: SDFG, name: str) -> str:
        if (sdfg.cfg_id, name) not in self.watched:
            return ""
        return f"{self.capacity(sdfg, name)} = INT64_MAX;\n"

    def checks(self, block: ControlFlowBlock, assignments: dict[str, str]) -> str:
        """The checks after ``assignments``, ahead of ``block``. All of them have run, so two symbols that change
        together count once."""
        sdfg = block.sdfg
        code = ""
        for cfg_id, name in self.watched:
            if cfg_id != sdfg.cfg_id or not self.may_outgrow(block, name, assignments):
                continue
            size = sdfg.arrays[name].total_size
            new, old = f"(long long)({sym2cpp(size)})", self.capacity(sdfg, name)
            if cpf_lowering.standalone():
                # As every check of a standalone unit: it ends the program, the comment says why
                abort = "abort()" if cpf_lowering.standalone_c() else "std::abort()"
                stop = f"/* SDFG {sdfg.name}: {name} outgrew its allocation, which is not reallocated */\n{abort};\n"
            else:
                message = f'"SDFG {sdfg.name}: an assignment raised the size of the array {name} from "'
                stop = (
                    f'throw std::runtime_error(std::string({message}) + std::to_string({old}) + " to " + '
                    f'std::to_string({new}) + " elements, which DaCe does not reallocate.");\n'
                )
            code += f"if ({new} > {old}) {{\n{stop}}}\n"
        return code
