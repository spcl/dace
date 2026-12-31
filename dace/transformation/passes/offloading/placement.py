# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Copy a container where a side needs its value and does not have it, and nowhere else.

One walk over the structured control flow carries the sides each container is valid on. A block copies what it uses to
its side, unless it is valid there or the block overwrites it whole. A write leaves only the side it runs on valid.

* A container that nothing writes is copied once, at the entry.
* A loop copies in front of it what its body does not change. The side a loop changes a container on is valid at its
  head, and every way back to the head restores that.
* After a branch a side is valid if every arm that arrives has it. If none is left, the first arm decides and the others
  copy at their end. The fallback arm of a specialization adapts to the other arm and copies inside itself only.
* A return and the end of the SDFG bring the arguments home, to the side the caller stores them on.
"""

import ast
import dataclasses
import enum
from collections.abc import Iterable
from collections.abc import Set as AbstractSet
from typing import NamedTuple

from ordered_set import OrderedSet

from dace import Memlet, data, dtypes, properties, subsets, symbolic
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
from dace.sdfg import SDFG, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.state import (
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    ReturnBlock,
    SDFGState,
    SymbolResolver,
    is_written,
)
from dace.transformation.helpers import gpu_map_has_explicit_threadblocks
from dace.transformation.passes.analysis.analysis import data_in_edges, writes_whole_array
from dace.transformation.passes.offloading.host_maps import holds_fallback_loop
from dace.transformation.passes.offloading.offloading_helpers import (
    control_flow_reads,
    is_array,
    is_array_stored_on_GPU,
    outermost_kernel,
)


class Side(enum.Enum):
    """Where code runs and data lives; the value ends the name of a twin."""

    HOST = "host"
    DEVICE = "gpu"


#: The sides each container is valid on, the one used last at the end. A container without a value is not in it.
Where = dict[str, tuple[Side, ...]]

#: Storage of a container that lives in the scope that allocates it, a register or a thread block's shared memory.
SCOPE_LOCAL_STORAGE = (dtypes.StorageType.GPU_Shared, dtypes.StorageType.Register)


@dataclasses.dataclass(slots=True)
class Use:
    """What a block does with one container: the side of its first use (None: its paths differ), the sides that use it,
    the sides that write it, and whether its first use overwrites it whole. What a fallback arm does counts as writes only,
    on a side not known."""

    first: Side | None = None
    wants: OrderedSet[Side] = dataclasses.field(default_factory=OrderedSet)
    writes: OrderedSet[Side] = dataclasses.field(default_factory=OrderedSet)
    overwrites: bool = False


class Copy(NamedTuple):
    """Copy ``names`` to ``side`` in a new state before or after ``block``."""

    block: ControlFlowBlock
    before: bool
    names: OrderedSet[str]
    side: Side


class Placement:
    """Places the containers of one SDFG, given the side on which each of its states uses them; see :meth:`apply`."""

    def __init__(
        self,
        sdfg: SDFG,
        wants: dict[SDFGState, dict[str, Side]],
        without_value: AbstractSet[str],
        on_both_sides: AbstractSet[str],
        entry: SDFGState | None,
        overlapping: AbstractSet[str],
    ) -> None:
        """
        :param without_value: arguments whose value at entry nothing reads.
        :param on_both_sides: device arguments that host code reads from a copy made at entry.
        :param entry: a state at entry that takes the copies to the host made there.
        :param overlapping: arguments that are parts of one container (:func:`join_connectors`).
        """
        self.sdfg = sdfg
        self.entry = entry
        self.overlapping = overlapping
        on_device = OrderedSet(name for sides in wants.values() for name, side in sides.items() if side is Side.DEVICE)
        self.scope_local = keep_scope_locals(sdfg, on_device)
        self.wants = {
            state: {name: side for name, side in sides.items() if name not in self.scope_local}
            for state, sides in wants.items()
        }
        self.placed: OrderedSet[str] = OrderedSet()
        #: The containers behind each view of a state outside every kernel.
        self.viewed: dict[str, OrderedSet[str]] = {}
        for state in sdfg.states():
            for node in state.data_nodes():
                origin = sdutil.get_last_view_node(state, node) if isinstance(node.desc(sdfg), data.View) else None
                if origin is not None and state.entry_node(node) is None:
                    self.viewed.setdefault(node.data, OrderedSet()).add(origin.data)
        self.known_uses: dict[ControlFlowBlock, dict[str, Use]] = {}
        self.copies: list[Copy] = []
        uses = self.uses(sdfg)
        #: Where the caller, or an earlier run, left the values that this run finds.
        self.homes: Where = {}
        for name in [name for name in sdfg.arrays if is_array(name, sdfg) and name not in self.scope_local]:
            desc = sdfg.arrays[name]
            if isinstance(desc, data.View):
                continue
            keeps_value = name in sdfg.constants_prop or desc.lifetime.outlives_call
            if desc.transient and keeps_value and name in uses:
                self.place(name, uses[name].first or Side.HOST)  # paths that differ copy it where they need it
            if not desc.transient or name in self.placed:
                self.homes[name] = (self.home(name),)
        self.at_entry: dict[Side, OrderedSet[str]] = {side: OrderedSet() for side in Side}
        self.start: Where = {name: sides for name, sides in self.homes.items() if name not in without_value}
        for name, (home,) in self.start.items():
            away = Side.HOST if home is Side.DEVICE else Side.DEVICE
            use = uses.get(name, Use())
            if name in on_both_sides or (away in use.wants and not use.writes):
                self.at_entry[away].add(name)
                self.start[name] = (away, home)

    def apply(self) -> None:
        """Point every access at the container on its side, and insert the copies."""
        where, last = self.walk(self.sdfg, dict(self.start), {})
        if where is not None:
            self.restore(where, self.homes, last, before=False)
        for block, before, names, side in self.copies:
            region = block.parent_graph
            for names_of_state in self.one_guard_each(names):
                label = f"copy_{'_'.join(sorted(names_of_state))}_to_{side.value}"
                if before:
                    state = region.add_state_before(block, label, is_start_block=block is region.start_block)
                else:
                    state = region.add_state_after(block, label)
                self.fill(state, names_of_state, side)
        for side, names in self.at_entry.items():
            for names_of_state in self.one_guard_each(names):
                state = self.entry
                if state is None or side is Side.DEVICE or self.sdfg.arrays[names_of_state[0]].optional:
                    label = f"copy_{'_'.join(sorted(names_of_state))}_to_{side.value}"
                    state = self.sdfg.add_state_before(self.sdfg.start_block, label, is_start_block=True)
                self.fill(state, names_of_state, side)

    def one_guard_each(self, names: OrderedSet[str]) -> list[OrderedSet[str]]:
        """``names`` in the groups that share a copy state: an argument that may be absent has its own, with a guard."""
        optional = [name for name in names if self.sdfg.arrays[name].optional]
        rest = names - OrderedSet(optional)
        return ([rest] if rest else []) + [OrderedSet([name]) for name in optional]

    def fill(self, state: SDFGState, names: OrderedSet[str], side: Side) -> None:
        """Copy ``names`` to ``side`` in ``state``, behind a test that the argument is there if it is optional."""
        for name in sorted(names):
            twin = declare_twin(self.sdfg, name)
            source, target = (twin, name) if self.home(name) is side else (name, twin)
            whole = [subsets.Range.from_array(self.sdfg.arrays[end]) for end in (source, target)]
            memlet = Memlet(data=source, subset=whole[0], other_subset=whole[1])
            # The entry state can hold reads of the copy already
            readers = [node for node in state.data_nodes() if node.data == target]
            state.add_nedge(state.add_access(source), readers[0] if readers else state.add_access(target), memlet)
        if self.sdfg.arrays[names[0]].optional:
            run_if_present(state, names[0])

    def home(self, name: str) -> Side:
        return home(self.sdfg, name)

    def place(self, name: str, side: Side) -> None:
        """Store a transient on the side of its first use."""
        desc = self.sdfg.arrays[name]
        if desc.transient and name not in self.placed:
            desc.storage = dtypes.StorageType.GPU_Global if side is Side.DEVICE else dtypes.StorageType.Default
            self.placed.add(name)

    # What a block uses

    def uses(self, block: ControlFlowBlock) -> dict[str, Use]:
        """What ``block`` does with each container, before any access is renamed."""
        if block not in self.known_uses:
            if isinstance(block, SDFGState):
                found = self.uses_of_state(block)
            elif isinstance(block, ConditionalBlock):
                found = self.uses_of_branches(block)
            else:
                found = {}
                for child in block.bfs_nodes() if isinstance(block, ControlFlowRegion) else ():
                    add_uses(found, {name: Use(Side.HOST, OrderedSet([Side.HOST])) for name in self.edge_reads(child)})
                    add_uses(found, self.uses(child))
            header = {name: Use(Side.HOST, OrderedSet([Side.HOST])) for name in self.header_reads(block)}
            add_uses(header, found)
            self.known_uses[block] = header
        return self.known_uses[block]

    def uses_of_state(self, state: SDFGState) -> dict[str, Use]:
        found = {name: Use(side, OrderedSet([side])) for name, side in self.wants[state].items()}
        in_full: dict[str, bool] = {}
        for node in state.data_nodes():
            in_full[node.data] = in_full.get(node.data, True) and any(
                writes_whole_array(state, edge, node.desc(self.sdfg)) for edge in data_in_edges(state, node)
            )
            if is_written(state, node) and is_array(node.data, self.sdfg) and node.data not in self.scope_local:
                # Only a copy between containers writes one that the state wants on neither side: it follows the value
                use = found.setdefault(node.data, Use())
                use.writes |= use.wants or OrderedSet(Side)
        for name, use in found.items():
            use.overwrites = in_full.get(name, False)
        return found

    def uses_of_branches(self, block: ConditionalBlock) -> dict[str, Use]:
        found: dict[str, Use] = {}
        for _, arm in block.branches:
            fallback = holds_fallback_loop(arm)
            for name, use in self.uses(arm).items():
                known = found.setdefault(name, Use())
                if fallback:
                    known.writes |= OrderedSet(Side) if use.writes else ()
                    continue
                if use.wants:
                    known.first = use.first if not known.wants or known.first is use.first else None
                known.wants |= use.wants
                known.writes |= use.writes
        return found

    def edge_reads(self, block: ControlFlowBlock) -> OrderedSet[str]:
        """The arrays that the interstate edges into ``block`` read, on the host."""
        edges = block.parent_graph.in_edges(block)
        names = OrderedSet(name for edge in edges for name in edge.data.used_arrays(self.sdfg.arrays))
        code = [part for edge in edges for part in edge.data.condition.code]
        code += [ast.parse(str(value)) for edge in edges for value in edge.data.assignments.values()]
        return self.data_read(names, code)

    def header_reads(self, block: ControlFlowBlock) -> OrderedSet[str]:
        return self.data_read(header_reads(block), [part for code in block.get_meta_codeblocks() for part in code.code])

    def data_read(self, names: OrderedSet[str], code: list[ast.AST]) -> OrderedSet[str]:
        """The arrays among ``names`` whose data the host code ``code`` reads, with the containers behind views. A test
        against None reads the pointer of the caller, which a copy does not have."""
        tested, used = none_tests(code), [n.id for part in code for n in ast.walk(part) if isinstance(n, ast.Name)]
        only_tested = OrderedSet(name for name in tested if used.count(name) == tested.count(name))
        both = [name for name in tested if name not in only_tested and self.home(name) is Side.DEVICE]
        if both:
            raise NotImplementedError(
                f"{both} on the device is tested against None and read in one place: test it alone"
            )
        reads = OrderedSet(name for name in names - only_tested if is_array(name, self.sdfg))
        return reads | OrderedSet(name for view in reads for name in self.viewed.get(view, ()))

    # The walk

    def walk(self, region: ControlFlowRegion, where: Where, head: Where) -> tuple[Where | None, ControlFlowBlock]:
        """Place the blocks of ``region``, entered with ``where``; ``head`` is what the loop around it needs at its head.

        :return: where the data is at its end, None if every path jumps out before, and its last block.
        """
        arrives = True
        previous = region.start_block
        for block in list(region.bfs_nodes()):
            reads = self.edge_reads(block)
            if reads:  # The edge is host code between the two blocks
                self.move(where, ((name, Side.HOST) for name in reads), previous, before=False)
                renamed = self.host_names(reads)
                for edge in region.in_edges(block):
                    for name in edge.data.used_arrays(renamed):
                        edge.data.replace(name, renamed[name])
            if isinstance(block, SDFGState):
                self.visit_state(block, where)
            elif isinstance(block, ReturnBlock):
                self.restore(where, self.homes, block, before=True)
                arrives = False
            elif isinstance(block, (BreakBlock, ContinueBlock)):
                self.restore(where, head, block, before=True)
                arrives = False
            elif isinstance(block, LoopRegion):
                self.visit_loop(block, where)
            else:
                if isinstance(block, ConditionalBlock):
                    after = self.visit_branches(block, where, head)
                else:
                    after, _ = self.walk(block, dict(where), head)
                # Nothing reaches the blocks after a jump on every path, and they are placed all the same
                arrives = arrives and after is not None
                where = where if after is None else after
            previous = block
        return where if arrives else None, previous

    def visit_state(self, state: SDFGState, where: Where) -> None:
        sides = dict(self.wants[state])
        for name in [name for name in sides if self.uses(state)[name].overwrites]:
            where.pop(name, None)  # Nothing reads the value from before
        self.move(where, sides.items(), state, before=True)
        scopes = state.scope_dict()
        accesses = OrderedSet(node for node in state.data_nodes() if is_array(node.data, self.sdfg))
        accesses = OrderedSet(node for node in accesses if node.data not in self.scope_local)

        def side_of(node: nodes.AccessNode) -> Side | None:
            origin = node
            if node.data not in sides and isinstance(node.desc(self.sdfg), data.View):
                origin = sdutil.get_last_view_node(state, node) or node
            return sides.get(origin.data) or where.get(origin.data, (None,))[-1]

        # A copy between containers runs on no side: it reads where the value is, and writes a new container there too
        for node in sdutil.dfs_topological_sort(state):
            if node not in accesses or scopes[node] is not None:
                continue
            for edge in state.in_edges(node):
                source = edge.src
                if (
                    source not in accesses
                    or scopes[source] is not None
                    or edge.data.is_empty()
                    or isinstance(node.desc(self.sdfg), data.View)
                ):
                    continue
                if side_of(node) is None and (side := side_of(source)) is not None:
                    self.place(node.data, side)
                    where[node.data] = (side,)
        found = {node.data: side for node in accesses if (side := side_of(node)) is not None}
        for node in accesses:
            if node.data in found and is_written(state, node):
                where[node.data] = (found[node.data],)
            elif (
                node.data not in found
                and data_in_edges(state, node)
                and not isinstance(node.desc(self.sdfg), data.View)
            ):
                # Filled from a scalar, which is on no side: the value goes where the container is used first
                self.place(node.data, self.uses(self.sdfg)[node.data].first or Side.HOST)
                where[node.data] = (self.home(node.data),)
        for name in found:
            self.place(name, found[name])
        rename_in_state(state, self.twins(name for name, side in found.items() if side is not self.home(name)))

    def visit_loop(self, loop: LoopRegion, where: Where) -> None:
        header = self.header_reads(loop)
        uses = self.uses(loop)
        unchanged, changed = [], {}
        for name, use in uses.items():
            if not use.writes:
                unchanged += [(name, side) for side in use.wants]
            elif name in header:  # It is read on every way back, where no copy fits in between
                changed[name] = Side.HOST
            elif use.first is None:  # The paths of the body differ: leave it where it is
                if name in where:
                    changed[name] = where[name][-1]
            else:
                changed[name] = use.writes[0] if len(use.writes) == 1 else use.first
        self.move(where, [*unchanged, *changed.items()], loop, before=True)
        loop.replace_meta_accesses(self.host_names(header))
        where |= {name: (side,) for name, side in changed.items()}
        end, last = self.walk(loop, dict(where), dict(where))
        if end is not None:
            self.restore(end, where, last, before=False)
        # Only copies between containers used it, on the side where it lives
        where |= {name: (self.home(name),) for name in uses if name not in where and name in self.placed}

    def visit_branches(self, block: ConditionalBlock, where: Where, head: Where) -> Where | None:
        header = self.header_reads(block)
        self.move(where, ((name, Side.HOST) for name in header), block, before=True)
        block.replace_meta_accesses(self.host_names(header))
        arms = [arm for _, arm in block.branches]
        fallbacks = [arm for arm in arms if holds_fallback_loop(arm)]
        if not fallbacks:  # What every arm needs on the same side first is copied once, ahead of them
            used = [self.uses(arm).items() for arm in arms]
            first = [{name: use.first for name, use in uses if use.first and not use.overwrites} for uses in used]
            shared = [(name, side) for name, side in first[0].items() if all(arm.get(name) is side for arm in first)]
            self.move(where, shared, block, before=True)
        ends = [(arm, *self.walk(arm, dict(where), head)) for arm in arms]
        if all(condition is not None for condition, _ in block.branches):
            ends.append((None, dict(where), block))
        ends = [(arm, end, last) for arm, end, last in ends if end is not None]
        after: Where = {}
        for deciding in ([end for arm, end, _ in ends if arm not in fallbacks], [end for _, end, _ in ends]):
            for name in OrderedSet(name for end in deciding for name in end) - after.keys():
                sides = [end[name] for end in deciding if name in end]
                shared_sides = tuple(side for side in sides[0] if all(side in other for other in sides))
                after[name] = shared_sides or sides[0][-1:]
        for arm, end, last in ends:
            if arm is None and any(side not in end[name] for name in end for side in after[name]):
                # The path that takes no arm needs copies of its own
                arm = ControlFlowRegion(f"{block.label}_fallthrough", sdfg=self.sdfg)
                last = arm.add_state(f"{block.label}_fallthrough_entry", is_start_block=True)
                block.add_branch(None, arm)
            self.restore(end, after, last, before=False)
        return after if ends else None

    def move(self, where: Where, wanted: Iterable[tuple[str, Side]], block: ControlFlowBlock, before: bool) -> None:
        """Make each container of ``wanted`` valid on its side next to ``block``. One without a value needs no copy, and a
        view has none: it follows its container."""
        copied: dict[Side, OrderedSet[str]] = {}
        for name, side in wanted:
            sides = where.get(name, ())
            self.place(name, side)
            if sides and side not in sides and not isinstance(self.sdfg.arrays[name], data.View):
                copied.setdefault(side, OrderedSet()).add(name)
            where[name] = (*(other for other in sides if other is not side), side)
        self.copies += [Copy(block, before, names, side) for side, names in copied.items()]

    def restore(self, where: Where, needed: Where, block: ControlFlowBlock, before: bool) -> None:
        """Make each container that has a value valid on the sides ``needed`` names."""
        missing = [(name, side) for name, sides in needed.items() if name in where for side in sides]
        self.move(where, [(name, side) for name, side in missing if side not in where[name]], block, before)

    def host_names(self, names: OrderedSet[str]) -> dict[str, str]:
        """The twins that host code reads in place of those of ``names`` that live on the device."""
        away = [name for name in names if self.home(name) is Side.DEVICE]
        if views := [name for name in away if isinstance(self.sdfg.arrays[name], data.View)]:
            raise NotImplementedError(
                f"control flow reads the views {views} of device data, which exist in their states only: copy the value "
                "to a scalar"
            )
        return self.twins(away)

    def twins(self, names: Iterable[str]) -> dict[str, str]:
        """The copies of ``names`` away from home. Two of parts that overlap would not see each other's writes."""
        names = list(names)
        if overlapping := [name for name in names if name in self.overlapping]:
            raise NotImplementedError(
                f"the nested SDFG {self.sdfg.label} takes {overlapping} from a container that it also takes, in part, through "
                "another connector and writes, and uses them on the host and on the device: bind the container once"
            )
        return {name: declare_twin(self.sdfg, name) for name in names}


def add_uses(found: dict[str, Use], later: dict[str, Use]) -> None:
    """Add what a ``later`` block does to ``found``."""
    for name, use in later.items():
        known = found.setdefault(name, Use(overwrites=use.overwrites))
        known.first = known.first or use.first
        known.wants |= use.wants
        known.writes |= use.writes


def keep_scope_locals(sdfg: SDFG, on_device: AbstractSet[str]) -> OrderedSet[str]:
    """The containers that live in the scope that allocates them, so on neither side.

    A transient accessed only inside one kernel is thread-private, and so is a scalar in several kernels: one that
    carries a value out of its kernel is an array by now. ``Register`` is what a kernel scope resolves ``Default`` to. With
    thread-block maps in the kernel, the threads can share the container, and code generation decides.
    """
    touched_by: dict[str, OrderedSet[nodes.MapEntry | None]] = {}
    with_thread_blocks: dict[nodes.MapEntry | None, bool] = {None: False}
    for state in sdfg.states():
        scopes = state.scope_dict()
        for node in state.data_nodes():
            kernel = outermost_kernel(scopes, node)
            if kernel not in with_thread_blocks:
                with_thread_blocks[kernel] = gpu_map_has_explicit_threadblocks(state, kernel)
            touched_by.setdefault(node.data, OrderedSet()).add(kernel)
    for name in control_flow_reads(sdfg):
        touched_by.setdefault(name, OrderedSet()).add(None)
    found: OrderedSet[str] = OrderedSet()
    for name, desc in sdfg.arrays.items():
        kernels = touched_by.get(name, OrderedSet([None]))
        in_one_kernel = None not in kernels and len(kernels) == 1
        if desc.storage in SCOPE_LOCAL_STORAGE and (in_one_kernel or name not in on_device):
            found.add(name)
        if None in kernels or not (in_one_kernel or isinstance(desc, data.Scalar)):
            continue
        if desc.transient and desc.storage not in GPU_RESIDENT_STORAGES:
            found.add(name)
            if not any(with_thread_blocks[kernel] for kernel in kernels):
                desc.storage = dtypes.StorageType.Register
    return found


def home(sdfg: SDFG, name: str) -> Side:
    """The side ``name`` is stored on."""
    return Side.DEVICE if is_array_stored_on_GPU(sdfg, name) else Side.HOST


def declare_twin(sdfg: SDFG, name: str) -> str:
    """The copy of ``name`` on the side it does not live on, declared if it is new. It keeps the layout, so that the
    connector of a nested SDFG still fits."""
    side = Side.HOST if home(sdfg, name) is Side.DEVICE else Side.DEVICE
    twin = twin_name(name, side.value)
    if twin not in sdfg.arrays:
        desc = sdfg.arrays[name]
        layout = {"strides": desc.strides, "offset": desc.offset, "total_size": desc.total_size}
        layout["storage"] = dtypes.StorageType.Default if side is Side.HOST else dtypes.StorageType.GPU_Global
        if isinstance(desc, data.View):
            sdfg.add_view(twin, desc.shape, desc.dtype, **layout)
        else:
            sdfg.add_array(twin, desc.shape, desc.dtype, transient=True, **layout)
    elif not sdfg.arrays[twin].transient:
        raise NotImplementedError(f"the argument {twin!r} has the name of the copy of {name!r}: rename it")
    return twin


def twin_name(name: str, side: str) -> str:
    """The copy of ``name`` on ``side``; ``__return`` gets a buffer twin, not another return value."""
    if name.startswith("__return"):
        return f"buffer__return{name[len('__return') :]}_{side}"
    return f"{name}_{side}"


def none_tests(code: list[ast.AST]) -> list[str]:
    """The name in each comparison with None in ``code``."""
    return [
        node.left.id
        for part in code
        for node in ast.walk(part)
        if isinstance(node, ast.Compare)
        and isinstance(node.left, ast.Name)
        and len(node.comparators) == 1
        and isinstance(node.comparators[0], ast.Constant)
        and node.comparators[0].value is None
    ]


def header_reads(block: ControlFlowBlock) -> OrderedSet[str]:
    """The containers that the condition or the loop header of ``block`` reads, on the host."""
    return OrderedSet(memlet.data for memlet in block.get_meta_read_memlets() if memlet.data in block.sdfg.arrays)


def rename_in_state(state: SDFGState, renamed: dict[str, str]) -> None:
    """Point the accesses of ``state`` to the containers ``renamed`` at their new names."""
    for access in state.data_nodes():
        access.data = renamed.get(access.data, access.data)
    for edge in state.edges():
        if not edge.data.is_empty():
            edge.data.data = renamed.get(edge.data.data, edge.data.data)


def run_if_present(state: SDFGState, name: str) -> None:
    """Put ``state`` behind the test that the optional argument ``name`` was passed."""
    region = state.parent_graph
    was_start = state is region.start_block
    guard = ConditionalBlock(f"{state.label}_if_present", state.sdfg, region)
    region.add_node(guard, ensure_unique_name=True)
    for edge in region.in_edges(state):
        region.add_edge(edge.src, guard, edge.data)
    for edge in region.out_edges(state):
        region.add_edge(guard, edge.dst, edge.data)
    region.remove_node(state)
    if was_start:
        region.start_block = region.node_id(guard)
    arm = ControlFlowRegion(f"{state.label}_present", state.sdfg)
    guard.add_branch(properties.CodeBlock(f"{name} is not None"), arm)
    arm.add_node(state, is_start_block=True)


def join_connectors(state: SDFGState, node: nodes.NestedSDFG) -> OrderedSet[str]:
    """Let the body of ``node`` read what it also writes through the connector that it writes, if it takes both alike: then
    there is one container, with one copy on the other side.

    :return: the connectors that it cannot join and whose elements may overlap.
    """
    bound: dict[str, tuple[str, str, subsets.Subset]] = {}
    for edge in state.all_edges(node):
        if not edge.data.is_empty():
            path = state.memlet_path(edge)
            end, connector = (path[0].src, edge.dst_conn) if edge.dst is node else (path[-1].dst, edge.src_conn)
            origin = sdutil.get_last_view_node(state, end) or end if isinstance(end, nodes.AccessNode) else None
            bound[connector] = (origin.data if origin else edge.data.data, edge.data.data, edge.data.subset)
    facts = SymbolResolver().facts_at(state, node)
    overlapping: OrderedSet[str] = OrderedSet()
    for written in node.out_connectors:
        for read in [name for name in bound if name != written and bound[name][0] == bound[written][0]]:
            if read not in node.out_connectors and bound[read] == bound[written] and alike(node.sdfg, read, written):
                read_through(state, node, read, written)
                del bound[read]
            elif (
                bound[read][1] != bound[written][1]
                or subsets.intersects(bound[read][2], bound[written][2], facts) is not symbolic.Truth.FALSE
            ):
                overlapping |= [read, written]
    return overlapping


def alike(sdfg: SDFG, read: str, written: str) -> bool:
    """Whether two arrays have one layout, and no copy between them."""
    a, b = sdfg.arrays[read], sdfg.arrays[written]
    copied = any(
        {end.data for end in (edge.src, edge.dst) if isinstance(end, nodes.AccessNode)} == {read, written}
        for state in sdfg.states()
        for edge in state.edges()
    )
    layouts = [(desc.dtype, desc.shape, desc.strides, desc.offset) for desc in (a, b)]
    return type(a) is type(b) is data.Array and layouts[0] == layouts[1] and not copied


def read_through(state: SDFGState, node: nodes.NestedSDFG, read: str, written: str) -> None:
    """Remove the input connector ``read`` of ``node`` and read the connector ``written`` in its place."""
    (edge,) = state.in_edges_by_connector(node, read)
    if written in node.in_connectors:
        state.remove_memlet_path(edge)
    else:
        node.add_in_connector(written, force=True)  # The same name comes out
        state.add_edge(edge.src, edge.src_conn, node, written, edge.data)
        state.remove_edge(edge)
    node.remove_in_connector(read)
    body = node.sdfg
    for inner in body.states():
        rename_in_state(inner, {read: written})
    for region in body.all_control_flow_regions():
        region.replace_meta_accesses({read: written})
    for interstate in body.all_interstate_edges():
        interstate.data.replace(read, written)
    body.remove_data(read, validate=False)
