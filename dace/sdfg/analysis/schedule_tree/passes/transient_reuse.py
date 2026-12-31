# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Reusing the memory of transients whose live ranges do not overlap, and moving small transients to the stack."""

import copy
import itertools
from dataclasses import dataclass, field

from dace import data, dtypes, subsets, symbolic, utils
from dace.config import Config
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.sdfg.analysis.schedule_tree.passes.common import (
    bound_names,
    connector_memlets,
    iteration_spaces,
    names_in_subtrees,
    names_read,
    names_written,
    repository_of,
)

# A region: per dimension, (first, last) as integers, or as equal symbolic expressions for dimensions indexed by
# variables of loops outside the context (the same in every access of one iteration)
Box = list[tuple[object, object]]


def _subtract(box: list[tuple[int, int]], other: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """``box`` minus ``other`` (integer boxes as lists of ``(first, last)``), as a list of disjoint boxes."""
    for (a, b), (c, d) in zip(box, other):
        if d < a or c > b:
            return [box]
    result, rest = [], list(box)
    for dim, ((a, b), (c, d)) in enumerate(zip(box, other)):
        if a < c:
            result.append(rest[:dim] + [(a, c - 1)] + rest[dim + 1 :])
        if d < b:
            result.append(rest[:dim] + [(d + 1, b)] + rest[dim + 1 :])
        rest[dim] = (max(a, c), min(b, d))
    return result


def _covered(read: Box | None, writes: list[Box]) -> bool:
    """Whether the union of ``writes`` contains ``read``."""
    if read is None:
        return False
    symbolic_dims = [
        d for d, (lo, hi) in enumerate(read) if symbolic.as_integer(lo) is None or symbolic.as_integer(hi) is None
    ]
    integer_dims = [d for d in range(len(read)) if d not in symbolic_dims]
    remaining = [[(symbolic.as_integer(read[d][0]), symbolic.as_integer(read[d][1])) for d in integer_dims]]
    for write in writes:
        if write is None or len(write) != len(read):
            continue
        if any(
            not symbolic.is_zero(write[d][0] - read[d][0]) or not symbolic.is_zero(write[d][1] - read[d][1])
            for d in symbolic_dims
        ):
            continue
        bounds = [(symbolic.as_integer(write[d][0]), symbolic.as_integer(write[d][1])) for d in integer_dims]
        if any(lo is None or hi is None for lo, hi in bounds):
            continue
        remaining = [piece for box in remaining for piece in _subtract(box, bounds)]
        if not remaining:
            return True
    return not remaining


def _covered_under(
    read: tuple[Box | None, frozenset], writes: list[tuple[Box | None, frozenset]], max_conditions: int = 6
) -> bool:
    """Whether a read is covered by the writes that run whenever it does. Guards are sets of ``(condition, value)``;
    the read's guards hold, and every combination of the other conditions of the writes is considered (e.g., writes
    in both branches of an ``if``/``else`` together cover a read outside it)."""
    box, guards = read
    if _covered(box, [w for w, g in writes if g <= guards]):
        return True
    known = dict(guards)
    free = sorted({c for _, g in writes for c, _ in g if c not in known})
    if not free or len(free) > max_conditions:
        return False
    for values in itertools.product((False, True), repeat=len(free)):
        case = dict(known, **dict(zip(free, values)))
        if not _covered(box, [w for w, g in writes if all(case.get(c) == v for c, v in g)]):
            return False
    return True


@dataclass
class Use:
    node: tn.ScheduleTreeNode
    memlets: dict
    connector: str
    write: bool


@dataclass
class _Event:
    """What a child of a context does with a container: its reads that need values from before it (as regions of the
    context), the regions it certainly writes, and its extent in program order."""

    start: int
    end: int
    reads: list[tuple[Box | None, frozenset]] = field(default_factory=list)  # (region, guards)
    writes: list[tuple[Box | None, frozenset]] = field(default_factory=list)
    inner: list[tuple[int, int]] | None = None  # Live segments within one iteration, if the child is a loop whose
    # iterations do not pass values of the container to each other
    writes_at_all: bool = False  # Whether the child may write the container (also conditionally)


class Liveness:
    """Live segments of transients in program order (preorder positions of the tree), taking loops into account: a
    container whose values do not flow between the iterations of a loop is live only in parts of the loop body."""

    def __init__(self, root: tn.ScheduleTreeRoot, trust_reads: bool):
        self.root = root
        self.trust_reads = trust_reads
        self.repository = repository_of(root)
        self.position: dict[int, int] = {}
        self.last: dict[int, int] = {}
        self._number(root, 0)
        self._spaces: dict[int, list[tuple[str, int, int]] | None] = {}
        self._boxes: dict[tuple, Box | None] = {}
        self._written: dict[int, set[str]] = {}

    def _ranges(self, scope: tn.ScheduleTreeScope) -> list[tuple[str, int, int]] | None:
        """``(variable, first, last)`` of each variable a loop or map binds (in iteration order), or ``None`` if some
        bound is not a constant (computed once per scope)."""
        key = id(scope)
        if key not in self._spaces:
            result = []
            for _, var, space in iteration_spaces(scope, self.repository):
                first, last = (
                    (None, None)
                    if space is None
                    else (symbolic.as_integer(space.start), symbolic.as_integer(space.end))
                )
                if first is None or last is None:
                    result = None
                    break
                result.append((var, first, last))
                if (last - first) * (1 if space.stride > 0 else -1) < 0:
                    result.append((var, None, None))  # Runs no iteration
            self._spaces[key] = result
        return self._spaces[key]

    def _number(self, node: tn.ScheduleTreeNode, pos: int) -> int:
        self.position[id(node)] = pos
        end = pos
        if isinstance(node, tn.ScheduleTreeScope):
            for child in node.children:
                end = self._number(child, end + 1)
        self.last[id(node)] = end
        return end

    def _path(self, node: tn.ScheduleTreeNode, context: tn.ScheduleTreeNode) -> list[tn.ScheduleTreeNode]:
        """The ancestors of ``node`` below ``context``, outermost first (``node`` included)."""
        path = [node]
        while path[-1].parent is not context:
            path.append(path[-1].parent)
        return path[::-1]

    def _box(self, use: Use, context: tn.ScheduleTreeNode) -> Box | None:
        """The region of an access, over the iterations of the loops between it and ``context``."""
        ranges: dict[str, tuple[int, int]] = {}
        for scope in self._path(use.node, context)[:-1]:
            if isinstance(scope, (tn.ForScope, tn.MapScope)):
                spaces = self._ranges(scope)
                if spaces is None or any(first is None for _, first, _ in spaces):
                    return None
                for var, first, last in spaces:
                    ranges[var] = (min(first, last), max(first, last))
        subset = use.memlets[use.connector].subset
        key = (tuple(tuple(r) for r in subset.ndrange()), tuple(sorted(ranges.items())))
        if key not in self._boxes:
            self._boxes[key] = self._region(subset, ranges)
        return self._boxes[key]

    @staticmethod
    def _region(subset: subsets.Subset, ranges: dict[str, tuple[int, int]]) -> Box | None:
        box = []
        for start, end, _ in subset.ndrange():
            bounds = []
            for expr, pick in ((start, 0), (end, 1)):
                expr = symbolic.pystr_to_symbolic(expr).expand()
                value = expr
                for sym in expr.free_symbols:
                    if sym.name not in ranges:
                        continue
                    coefficient = expr.coeff(sym)
                    if not coefficient.is_number:
                        return None
                    lo, hi = ranges[sym.name]
                    low_end = (coefficient > 0) == (pick == 0)
                    value = value.subs(sym, lo if low_end else hi)
                if any(sym.name in ranges for sym in value.free_symbols):
                    return None
                bounds.append(value)
            box.append(tuple(bounds))
        return box

    def _written_in(self, context: tn.ScheduleTreeNode) -> set[str]:
        """Names assigned within one iteration of ``context`` (its own iteration variables excluded)."""
        if id(context) not in self._written:
            self._written[id(context)] = names_in_subtrees([context], names_written) - bound_names(context)
        return self._written[id(context)]

    def _guards(self, use: Use, context: tn.ScheduleTreeNode) -> frozenset | None:
        """The conditions under which an access runs in an iteration of ``context`` (empty if it always runs), or
        ``None`` if that cannot be described by conditions that are the same throughout the iteration (conditions on
        variables of inner loops or on names assigned in the iteration, loops that may not run, other scopes)."""
        guards, inner_variables = set(), set()
        for scope in self._path(use.node, context)[:-1]:
            if isinstance(scope, (tn.ForScope, tn.MapScope)):
                spaces = self._ranges(scope)
                if spaces is None or any(first is None for _, first, _ in spaces):
                    return None
                inner_variables |= bound_names(scope)
            elif isinstance(scope, tn.IfScope) and not isinstance(scope, tn.StateIfScope):
                condition = scope.condition
            elif isinstance(scope, tn.ElseScope):
                siblings = scope.parent.children
                previous = siblings[next(k for k, c in enumerate(siblings) if c is scope) - 1]
                if type(previous) is not tn.IfScope:
                    return None
                condition = previous.condition
            else:
                return None
            if isinstance(scope, (tn.IfScope, tn.ElseScope)):
                if condition.get_free_symbols() & (inner_variables | self._written_in(context)):
                    return None
                guards.add((condition.as_string, isinstance(scope, tn.IfScope)))  # (condition, whether it holds)
        return frozenset(guards)

    def _read(self, use: Use, context: tn.ScheduleTreeNode) -> tuple[Box | None, frozenset]:
        guards = self._guards(use, context)
        return self._box(use, context), frozenset() if guards is None else guards

    def segments(self, uses: list[Use]) -> tuple[list[tuple[int, int]], bool]:
        """Live segments of a container, and whether it is read before being written (live on entry)."""
        return self._analyze(self.root, uses)

    def exposed_in(self, scope: tn.ScheduleTreeScope, uses: list[Use]) -> bool:
        """
        Whether one execution of a scope's children (e.g., one iteration of a loop) may read a container before
        writing it there.

        :param scope: The scope, which must contain all of ``uses``.
        :param uses: The uses of the container (see ``usable_accesses``).
        :return: True unless every read is proven to follow a write of the same elements in the same execution.
        """
        return self._analyze(scope, uses)[1]

    def _analyze(self, context: tn.ScheduleTreeNode, uses: list[Use]) -> tuple[list[tuple[int, int]], bool]:
        # Group the uses by the child of the context containing them, in program order
        groups: dict[int, tuple[tn.ScheduleTreeNode, list[Use]]] = {}
        for use in uses:
            child = self._path(use.node, context)[0]
            groups.setdefault(id(child), (child, []))[1].append(use)
        events = []
        for child, child_uses in sorted(groups.values(), key=lambda g: self.position[id(g[0])]):
            start, end = self.position[id(child)], self.last[id(child)]
            if isinstance(child, (tn.ForScope, tn.MapScope)):
                inner, exposed = self._analyze(child, child_uses)
                reads = [self._read(u, context) for u in child_uses if not u.write] if exposed else []
                event = _Event(start, end, reads, inner=None if exposed else inner)
            elif isinstance(child, tn.ScheduleTreeScope):
                event = _Event(start, end, [self._read(u, context) for u in child_uses if not u.write])
            else:  # A statement reads its inputs before writing its outputs
                event = _Event(start, start, [self._read(u, context) for u in child_uses if not u.write])
            event.writes = [
                (self._box(u, context), g)
                for u in child_uses
                if u.write
                for g in [self._guards(u, context)]
                if g is not None
            ]
            event.writes_at_all = any(u.write for u in child_uses)
            events.append(event)

        # Chains of events through which a value of the container stays live
        chains: list[list[_Event]] = []
        chain_writes: list[tuple[Box | None, frozenset]] = []
        all_writes: list[tuple[Box | None, frozenset]] = []
        chain_written = any_written = False  # For trusted reads: whether the chain or context wrote at all before
        exposed = False
        for event in events:
            needs_older = False
            for read in event.reads:
                if self.trust_reads:
                    covered_here, covered_before = chain_written, any_written
                else:
                    covered_here = bool(chains) and _covered_under(read, chain_writes)
                    covered_before = covered_here or _covered_under(read, all_writes)
                if covered_here:
                    continue
                needs_older = True
                if not covered_before:
                    exposed = True
            if needs_older and len(chains) > 1:  # The value may come from any earlier chain: merge them all
                chains = [[e for chain in chains for e in chain]]
                chain_writes, chain_written = list(all_writes), any_written
            if not event.reads and event.writes or not chains:
                chains.append([event])
                chain_writes, chain_written = [], False
            else:
                chains[-1].append(event)
            chain_writes += event.writes
            all_writes += event.writes
            chain_written = chain_written or event.writes_at_all
            any_written = any_written or event.writes_at_all
        result = []
        for chain in chains:
            if len(chain) == 1 and chain[0].inner is not None:
                result += chain[0].inner  # A loop whose iterations do not pass values to each other
            else:
                result.append((chain[0].start, chain[-1].end))
        if exposed and chains:  # Live on entry to the context: from its beginning
            first = result[0] if result else (self.position[id(context)], self.position[id(context)])
            result[0:1] = [(self.position[id(context)], first[1])]
        return result, exposed


def _overlaps(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> bool:
    return any(x0 <= y1 and y0 <= x1 for x0, x1 in a for y0, y1 in b)


def _fits(desc: data.Array, slot: data.Array) -> bool:
    """Whether every element of ``desc`` can be addressed in ``slot`` with the same indices."""
    if (
        desc.dtype != slot.dtype
        or len(desc.shape) != len(slot.shape)
        or desc.storage != slot.storage
        or any(symbolic.as_integer(o) != 0 for o in list(desc.offset) + list(slot.offset))
    ):
        return False
    for extent, slot_extent, stride, slot_stride in zip(desc.shape, slot.shape, desc.strides, slot.strides):
        extent, slot_extent = symbolic.as_integer(extent), symbolic.as_integer(slot_extent)
        if extent is None or slot_extent is None or extent > slot_extent:
            return False
        if extent > 1 and not symbolic.is_zero(stride - slot_stride):
            return False
    return True


def usable_accesses(root: tn.ScheduleTreeRoot) -> tuple[dict[str, list[Use]], set[str]]:
    """The memlet uses of every container, and the containers accessed in ways other than through the memlets of
    statements (e.g., by name in conditions, as copy targets or through views)."""
    uses: dict[str, list[Use]] = {}
    opaque: set[str] = set()
    names = set(root.containers.keys())
    for node in root.preorder_traversal():
        covered = set()
        for memlets, connector, write in connector_memlets(node):
            memlet = memlets[connector]
            uses.setdefault(memlet.data, []).append(Use(node, memlets, connector, write))
            covered.add(memlet.data)
            if memlet.wcr is not None or memlet.other_subset is not None:
                opaque.add(memlet.data)
        if isinstance(node, tn.ViewNode):
            opaque |= {node.source, node.target}
        opaque |= (names_read(node) | names_written(node)) & names - covered
    return uses, opaque


def reuse_transients(stree: tn.ScheduleTreeScope, trust_reads: bool = False) -> int:
    """
    Let transient arrays whose live ranges do not overlap share memory.

    Live ranges are computed on the program order of the tree, loop by loop: a transient whose values do not flow
    between the iterations of a loop (every element an iteration reads was written earlier in that iteration, which
    is proven by comparing the regions the accesses cover over the inner loops) is live only in the part of the loop
    body between its writes and its reads, so the per-iteration temporaries of a loop body (e.g., planes of a vertical
    loop) can share memory; otherwise it is live throughout the loop. Transients are then packed into as few slots as
    possible (a greedy sweep over the live segments in program order), where a transient can use a slot of the same
    element type whose extents are at least its own and whose strides equal its own in every dimension it uses more
    than one index of, so that its accesses need not change beyond the name.

    :param stree: The schedule tree to transform in place.
    :param trust_reads: Assume that every read of a transient in a loop iteration reads an element written earlier in
                        that iteration if the iteration writes the transient before at all (as in stencil programs,
                        where a temporary is only read where it was computed), instead of proving it.
    :return: The number of transients that now share the memory of another.
    """
    root = stree.get_root()
    containers = root.containers
    uses, opaque = usable_accesses(root)
    liveness = Liveness(root, trust_reads)
    candidates = []
    for name, name_uses in uses.items():
        desc = containers.get(name)
        if (
            desc is None
            or not desc.transient
            or type(desc) is not data.Array
            or name in opaque
            or desc.may_alias
            or symbolic.as_integer(desc.total_size) is None
            or desc.total_size == 1
        ):
            continue
        if desc.lifetime in (dtypes.AllocationLifetime.Global, dtypes.AllocationLifetime.External):
            continue
        if (desc.lifetime.is_scope or desc.lifetime.is_region) and desc.lifetime not in (
            dtypes.AllocationLifetime.State,
            dtypes.AllocationLifetime.SDFG,
        ):
            continue  # An explicit level of the caller: a slot shared with others would move it
        segments, exposed = liveness.segments(name_uses)
        if exposed or not segments:
            continue  # Read before written: its value may come from outside (or a previous call)
        candidates.append((min(s for s, _ in segments), name, segments))

    # Largest first within the sweep order, so that slots take the shape of their largest member
    candidates.sort(key=lambda c: (c[0], -int(containers[c[1]].total_size)))
    slots: list[tuple[data.Array, list[str], list[tuple[int, int]]]] = []
    for _, name, segments in candidates:
        desc = containers[name]
        for k, (slot, members, occupied) in enumerate(slots):
            if _overlaps(segments, occupied):
                continue
            if _fits(desc, slot):
                members.append(name)
                occupied += segments
                break
            if all(_fits(containers[m], desc) for m in members):  # The new member can host the others
                slots[k] = (desc, members + [name], occupied + segments)
                break
        else:
            slots.append((desc, [name], list(segments)))

    shared = 0
    for slot, members, _ in slots:
        if len(members) < 2:
            continue
        slot_desc = copy.deepcopy(slot)
        slot_desc.transient = True
        if any(containers[m].lifetime == dtypes.AllocationLifetime.Persistent for m in members):
            slot_desc.lifetime = dtypes.AllocationLifetime.Persistent
        slot_name = utils.find_new_name("__reused", containers)
        containers[slot_name] = slot_desc
        for member in members:
            for use in uses[member]:
                old = use.memlets[use.connector]
                memlet = copy.deepcopy(old)
                memlet.data = slot_name
                use.memlets[use.connector] = memlet
            del containers[member]
        shared += len(members)
    return shared


def move_small_transients_to_stack(
    stree: tn.ScheduleTreeScope,
    max_array_bytes: int = 16 * 1024,
    max_total_bytes: int = 512 * 1024,
    zero_read_before_written: bool = False,
) -> int:
    """
    Allocate small transient arrays of constant size on the stack (``StorageType.Register``) rather than on the heap,
    as auto-optimization does for SDFGs: their accesses need no base pointers loaded from memory, and they cannot
    alias other data. Arrays are chosen by how often they are accessed, until the total reaches ``max_total_bytes``
    (keep it below the stack size of the threads that run the program, e.g., ``OMP_STACKSIZE``). Run after
    :func:`reuse_transients`, which reduces how much memory the transients need.

    Arrays that may be read before being written (live on entry, e.g., stencils reading halo points of a temporary
    that were never computed) are not moved by default: on the heap such reads see the values of a previous call (or
    of freshly allocated memory), and on the stack they would see whatever the stack held, which changes results.
    With ``zero_read_before_written``, they are moved too and zeroed once per call when allocated (at the start of the
    program, so values still flow from one iteration of an enclosing loop to the next as before): those reads then see
    zeros (or values of earlier iterations of the same call) instead of what a previous call left, which makes every
    call independent of the previous ones but may change results where such values reach outputs.

    :param stree: The schedule tree to transform in place.
    :param max_array_bytes: Only move arrays of at most this many bytes (by default, planes of up to 2048 doubles),
                            and of at most ``compiler.max_stack_array_size``: code generation allocates larger
                            register arrays on the heap, every time their scope is entered.
    :param max_total_bytes: Move arrays of at most this many bytes in total.
    :param zero_read_before_written: Also move arrays that may be read before being written, zero-initialized.
    :return: The number of arrays moved.
    """
    root = stree.get_root()
    containers = root.containers
    uses, opaque = usable_accesses(root)
    liveness = Liveness(root, trust_reads=False)
    max_array_bytes = min(max_array_bytes, Config.get("compiler", "max_stack_array_size"))
    candidates = []
    for name, desc in containers.items():
        if (
            not desc.transient
            or type(desc) is not data.Array
            or name in opaque
            or name not in uses
            or desc.storage not in (dtypes.StorageType.Default, dtypes.StorageType.CPU_Heap)
        ):
            continue
        size = symbolic.as_integer(desc.total_size)
        if size is None or size * desc.dtype.bytes > max_array_bytes:
            continue
        exposed = liveness.segments(uses[name])[1]
        if exposed and not zero_read_before_written:
            continue  # Read before written
        candidates.append((-len(uses.get(name, ())), name, size * desc.dtype.bytes, exposed))
    moved, total = 0, 0
    for _, name, size, exposed in sorted(candidates):
        if total + size > max_total_bytes:
            continue
        desc = containers[name]
        desc.storage = dtypes.StorageType.Register
        if exposed:  # Allocated (and zeroed) once, at the start of the program
            desc.lifetime = dtypes.AllocationLifetime.Region(levels_up=-1)
            root.zero_initialized.add(name)
        else:
            desc.lifetime = dtypes.AllocationLifetime.Automatic
        total += size
        moved += 1
    return moved
