# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Checks the waits of a program. Shares no code with the pass that places the waits."""

from collections.abc import Iterable

import dace
from dace import dtypes, nodes
from dace.libraries.standard.environments.cuda import CUDA
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.libraries.standard.nodes.sync import Sync, SyncScope
from dace.sdfg.state import BreakBlock, ConditionalBlock, ContinueBlock, ControlFlowRegion, LoopRegion, ReturnBlock
from dace.sdfg.utils import dfs_topological_sort

#: The containers that queued GPU work still reads (``("r", x)``) and writes (``("w", x)``)
Queued = frozenset
#: The container behind each name of an SDFG
Names = dict[str, tuple[int, str]]


class HostWaitChecker:
    """Follows each path through an SDFG with wired streams, in code order."""

    def __init__(self, sdfg: dace.SDFG):
        names = {name: (id(sdfg), name) for name in sdfg.arrays}
        ends, jumps = self.region(sdfg, names, {Queued()})
        assert not any(ends | jumps[ReturnBlock]), "the program returns before its GPU work ends"

    @staticmethod
    def host(reads: Iterable, writes: Iterable, queued: Queued, where: str) -> None:
        wrong = [x for x in reads if ("w", x) in queued]
        wrong += [x for x in writes if ("r", x) in queued or ("w", x) in queued]
        assert not wrong, f"{where} accesses {[name for _, name in wrong]} without a wait for the GPU"

    def region(self, region: ControlFlowRegion, names: Names, entering: set[Queued]) -> tuple[set, dict[type, set]]:
        """Returns what may be queued at the end of ``region`` and at each kind of jump out of ``region``."""

        def evaluate(symbols, queued, where):
            self.host([names[str(s)] for s in symbols if str(s) in names], [], queued, where)

        jumps = {BreakBlock: set(), ContinueBlock: set(), ReturnBlock: set()}
        ends, seen, todo = set(), set(), [(region.start_block, queued) for queued in entering]
        while todo:
            block, queued = todo.pop()
            if (block, queued) in seen:
                continue
            seen.add((block, queued))
            code = {s for block_code in block.get_meta_codeblocks() for s in block_code.get_free_symbols()}
            evaluate(code, queued, block.label)
            if type(block) in jumps:
                jumps[type(block)].add(queued)
                continue
            if isinstance(block, dace.SDFGState):
                after = self.scope(block, None, names, {queued})
            else:
                bodies = [arm for _, arm in block.branches] if isinstance(block, ConditionalBlock) else [block]
                exhaustive = not isinstance(block, (ConditionalBlock, LoopRegion)) or (
                    isinstance(block, ConditionalBlock) and any(condition is None for condition, _ in block.branches)
                )
                after = set() if exhaustive else {queued}
                for body in bodies:
                    iterate = {queued}
                    while iterate:
                        end, inner = self.region(body, names, iterate)
                        jumps[ReturnBlock] |= inner[ReturnBlock]
                        if not isinstance(body, LoopRegion):
                            after |= end
                            jumps[BreakBlock] |= inner[BreakBlock]
                            jumps[ContinueBlock] |= inner[ContinueBlock]
                            break
                        end |= inner[ContinueBlock]
                        for left in end:
                            evaluate(code, left, f"the next iteration of {block.label}")
                        iterate = end - after
                        after |= end | inner[BreakBlock]
            for left in after:
                for edge in region.out_edges(block):
                    evaluate(edge.data.read_symbols(), left, f"the edge to {edge.dst.label}")
                    todo.append((edge.dst, left))
                if region.out_degree(block) == 0:
                    ends.add(left)
        return ends, jumps

    def scope(self, state: dace.SDFGState, scope: nodes.EntryNode | None, names: Names, queue: set) -> set:
        children = state.scope_children()[scope]
        for node in dfs_topological_sort(state):
            if node in children and not isinstance(node, nodes.ExitNode):
                queue = {after for queued in queue for after in self.node(state, node, names, queued)}
        return queue

    def node(self, state: dace.SDFGState, node: nodes.Node, names: Names, queued: Queued) -> set[Queued]:
        if isinstance(node, Sync):
            # A stream wait without a stream connector waits for no stream
            waits = node.scope == SyncScope.DEVICE or (node.scope == SyncScope.STREAM and node.in_connectors)
            return {Queued()} if waits else {queued}
        on_gpu = dtypes.gpuStream_t in node.in_connectors.values()
        if isinstance(node, nodes.NestedSDFG):
            inner = {name: (id(node.sdfg), name) for name in node.sdfg.arrays}
            for edge in state.all_edges(node):
                if not edge.data.is_empty():
                    inner[edge.dst_conn if edge.dst is node else edge.src_conn] = names[edge.data.data]
            ends, jumps = self.region(node.sdfg, inner, {queued})
            return ends | jumps[ReturnBlock]
        if isinstance(node, nodes.EntryNode) and not on_gpu:
            after, iterate = {queued}, {queued}
            while iterate:
                end = self.scope(state, node, names, iterate)
                iterate = end - after
                after |= end
            return after

        exit_node = state.exit_node(node) if isinstance(node, nodes.EntryNode) else node
        host, gpu = {"r": set(), "w": set()}, {"r": set(), "w": set()}
        for kind, edges in (("r", state.in_edges(node)), ("w", state.out_edges(exit_node))):
            for edge in edges:
                if edge.data.is_empty() or isinstance(node, nodes.AccessNode):
                    continue
                desc = state.sdfg.arrays[edge.data.data]
                if desc.dtype != dtypes.gpuStream_t:
                    # The host evaluates the subset
                    host["r"] |= {names[symbol] for symbol in edge.data.free_symbols if symbol in names}
                    connectors, name = (
                        (node.in_connectors, edge.dst_conn) if kind == "r" else (node.out_connectors, edge.src_conn)
                    )
                    by_host, by_gpu = self.users(node, desc, connectors.get(name), kind) if on_gpu else (True, False)
                    if by_host:
                        host[kind].add(names[edge.data.data])
                    if by_gpu:
                        gpu[kind].add(names[edge.data.data])
        if isinstance(node, nodes.AccessNode):
            sources = [n for n in state.predecessors(node) if isinstance(n, nodes.AccessNode)]
            host["r"] = {names[source.data] for source in sources}
            host["w"] = {names[node.data]} if sources else set()
        self.host(host["r"], host["w"], queued, f"{state.label}/{node}")
        # The program must also wait for work that uses no data
        return {queued | {(kind, x) for kind in "rw" for x in gpu[kind]} | ({("r", (0, "work"))} if on_gpu else set())}

    @staticmethod
    def users(node: nodes.Node, desc: dace.data.Data, connector, kind: str) -> tuple[bool, bool]:
        """Whether the host and the queued work access the operand of ``node``."""
        if desc.storage == dace.StorageType.GPU_Global or isinstance(node, CopyLibraryNode):
            return False, True
        if isinstance(node, nodes.Tasklet):
            by_pointer = isinstance(connector, dace.pointer)
            return not by_pointer or CUDA.full_class_path() not in node.environments, by_pointer
        by_value = isinstance(desc, dace.data.Scalar) or desc.storage != dace.StorageType.CPU_Pinned
        return kind == "r" and by_value, kind == "w" or not by_value
