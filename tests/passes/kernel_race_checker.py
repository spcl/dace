# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Runs the threads of one block of a GPU kernel on paper and looks for races. Shares no code with the pass that places
the barriers."""

import itertools
import random
import zlib
from collections import defaultdict
from collections.abc import Iterator

import dace
from dace import dtypes, nodes, symbolic
from dace.libraries.standard.nodes.sync import Sync, SyncScope
from dace.sdfg.state import ConditionalBlock, LoopRegion

PRIVATE = (dtypes.StorageType.Register, dtypes.StorageType.CPU_Heap, dtypes.StorageType.Default)


class Thread:
    """The accesses of one thread, each with the barriers of its block and of its warp before it."""

    def __init__(self, number: int, count: int, warp_size: int, seed: int):
        self.number, self.count, self.seed = number, count, seed
        self.warp = number // warp_size
        self.block_barriers = self.warp_barriers = self.choices = 0
        self.log: list[tuple] = []

    def access(self, kind: str, container: tuple, elements: Iterator) -> None:
        for element in elements:
            self.log.append((container, element, kind, self.number, self.warp, self.block_barriers, self.warp_barriers))

    def choose(self) -> bool:
        """The outcome of a condition on data, the same for all threads that evaluated as many before."""
        self.choices += 1
        return zlib.crc32(f"{self.seed} {self.choices}".encode()) % 2 == 0

    def region(self, region, names: dict, symbols: dict) -> None:
        block = region.start_block
        while block is not None:
            self.block(block, names, symbols)
            following = None
            for edge in region.out_edges(block):
                if self.condition(edge.data.condition, names, symbols):
                    following = edge.dst
                    for name, value in edge.data.assignments.items():
                        symbols[name] = self.value(value, names, symbols)
                    break
            block = following

    def value(self, code: str, names: dict, symbols: dict) -> int:
        """Data has the value 1, everything else the value of its symbols."""
        used = {str(s) for s in symbolic.free_symbols_and_functions(code) | symbolic.arrays(code)} & names.keys()
        for name in used:
            self.access("read", names[name], [(0,)])
        return 1 if used else int(symbolic.evaluate(symbolic.pystr_to_symbolic(code), symbols))

    def condition(self, code, names: dict, symbols: dict) -> bool:
        used = {str(s) for s in code.get_free_symbols()} & names.keys()
        for name in used:
            self.access("read", names[name], [(0,)])
        return self.choose() if used else bool(eval(code.as_string, {}, dict(symbols)))

    def block(self, block, names: dict, symbols: dict) -> None:
        if isinstance(block, dace.SDFGState):
            self.scope(block, None, names, symbols)
        elif isinstance(block, ConditionalBlock):
            for condition, branch in block.branches:
                if condition is None or self.condition(condition, names, symbols):
                    self.region(branch, names, symbols)
                    break
        elif isinstance(block, LoopRegion):
            if block.init_statement is not None:
                exec(block.init_statement.as_string, {}, symbols)
            while self.condition(block.loop_condition, names, symbols):
                self.region(block, names, symbols)
                if block.update_statement is not None:
                    exec(block.update_statement.as_string, {}, symbols)
        else:
            self.region(block, names, symbols)

    def scope(self, state: dace.SDFGState, scope, names: dict, symbols: dict) -> None:
        """The nodes in some order that the edges allow, the same for all threads."""
        choice = random.Random(self.seed)
        waiting = [n for n in state.scope_children()[scope] if not isinstance(n, nodes.ExitNode)]
        while waiting:
            behind = {n for other in waiting for n in state.bfs_nodes(other) if n is not other}
            node = choice.choice([n for n in waiting if n not in behind])
            waiting.remove(node)
            self.node(state, node, names, symbols)

    def node(self, state: dace.SDFGState, node, names: dict, symbols: dict) -> None:
        if isinstance(node, Sync):
            if node.scope == SyncScope.WARP:
                self.warp_barriers += 1
            else:
                self.block_barriers += 1
        elif isinstance(node, nodes.MapEntry):
            for values in self.iterations(node.map, symbols):
                self.scope(state, node, names, {**symbols, **dict(zip(node.map.params, values))})
        elif isinstance(node, nodes.NestedSDFG):
            inner = {name: (id(node.sdfg), name) for name in node.sdfg.arrays}
            for edge in state.all_edges(node):
                if not edge.data.is_empty():
                    inner[edge.dst_conn if edge.dst is node else edge.src_conn] = names[edge.data.data]
            inner = {n: c for n, c in inner.items() if node.sdfg.arrays[n].storage not in PRIVATE}
            given = {k: int(symbolic.evaluate(v, symbols)) for k, v in node.symbol_mapping.items()}
            self.region(node.sdfg, inner, given)
        elif isinstance(node, nodes.Tasklet):
            if node.location.get("gpu_thread", self.number) != self.number:
                return
            for edge in (*state.in_edges(node), *state.out_edges(node)):
                if not edge.data.is_empty() and edge.data.data in names:
                    kind = "read" if edge.dst is node else str(edge.data.wcr or "write")
                    elements = self.elements(edge.data.subset, symbols)
                    if node.label.startswith("copy"):  # The threads of the block share the elements
                        elements = (e for e in elements if e[-1] % self.count == self.number)
                    self.access(kind, names[edge.data.data], elements)

    def iterations(self, map_: nodes.Map, symbols: dict) -> Iterator[tuple]:
        everything = list(self.elements(map_.range, symbols))
        if map_.schedule == dtypes.ScheduleType.GPU_ThreadBlock:
            return everything[self.number : self.number + 1]
        return everything[self.warp : self.warp + 1] if map_.schedule == dtypes.ScheduleType.GPU_Warp else everything

    @staticmethod
    def elements(subset, symbols: dict) -> Iterator[tuple]:
        bounds = [[int(symbolic.evaluate(x, symbols)) for x in dim] for dim in subset.ranges]
        return itertools.product(*(range(begin, end + 1, step) for begin, end, step in bounds))


def races(sdfg: dace.SDFG, threads: int = 4, warp_size: int = 32, seeds: int = 3) -> set[str]:
    """The containers with a race in the only kernel of ``sdfg``, in some order of its code."""
    ((state, kernel),) = [
        (s, n) for s in sdfg.states() for n in s.nodes() if isinstance(n, nodes.MapEntry) and s.entry_node(n) is None
    ]
    names = {name: (id(sdfg), name) for name, desc in sdfg.arrays.items() if desc.storage not in PRIVATE}
    found = set()
    for seed in range(seeds):
        log = defaultdict(list)
        block = [Thread(number, threads, warp_size, seed) for number in range(threads)]
        for thread in block:
            thread.scope(state, kernel, names, dict.fromkeys(kernel.map.params, 0))
            for container, element, *access in thread.log:
                log[(container, element)].append(access)
        assert len({thread.block_barriers for thread in block}) == 1, "not every thread reaches every barrier"
        for (container, _), accesses in log.items():
            for first, second in itertools.combinations(accesses, 2):
                kind, number, warp, block_barriers, warp_barriers = first
                other_kind, other_number, other_warp, other_block_barriers, other_warp_barriers = second
                if number == other_number or (kind == other_kind and kind != "write"):
                    continue
                if block_barriers == other_block_barriers and (
                    warp != other_warp or warp_barriers == other_warp_barriers
                ):
                    found.add(container[1])
                    break
    return found
