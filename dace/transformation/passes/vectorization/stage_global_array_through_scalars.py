# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage ``Tasklet -> Global -> Tasklet`` hops through per-subset transient scalars.

Each distinct array subset gets its own scalar; write subsets drain out through
enclosing map exits and read-only subsets source in through map entries, with
empty-dependency edges enforcing all-writes-before-all-reads. Only all-tasklet
map bodies are eligible.

A staged write reaches the array only at the end of the body. An access node of its own that reads the element
after the write, held behind it by ordering edges alone, therefore reads the scalar as well. Where the scalar
cannot serve an access that is ordered with the write, the container stays in memory in that body.
"""

import copy
from collections.abc import Callable, Iterable
from typing import Any

import dace
from dace import SDFG, dtypes, subsets, symbolic
from dace import graphlib as nx
from dace.memlet import Memlet
from dace.sdfg.facts_analysis import SymbolResolver
from dace.sdfg.graph import MultiConnectorEdge
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.analysis.map_scope import map_body_nodes
from dace.transformation.passes.vectorization.utils.pass_invariants import (
    assert_invariant,
    no_duplicate_connector_edges,
    no_isolated_access_nodes,
    no_memlet_dim_mismatch,
)

#: Storage type used for the staged scalars (kept in registers, never spilled).
_STAGED_SCALAR_STORAGE = dtypes.StorageType.Register


@transformation.explicit_cf_compatible
class StageGlobalArrayThroughScalars(ppl.Pass):
    """Stage ``Tasklet -> global -> Tasklet`` hops through per-subset scalars."""

    #: This pass is tested as part of the vectorization pipeline.
    CATEGORY: str = "Vectorization"

    def modifies(self) -> ppl.Modifies:
        """Adds descriptors / access nodes and rewires memlets."""
        return ppl.Modifies.AccessNodes | ppl.Modifies.Descriptors | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        """Idempotent: nothing left to stage after the first run."""
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        """Standalone pass: no dependencies."""
        return []

    # Helpers
    @staticmethod
    def _array_side_subset(edge: MultiConnectorEdge[Memlet], array_name: str) -> subsets.Subset | None:
        # Return the subset of ``edge`` that addresses ``array_name``.
        mem = edge.data
        if mem is None:
            return None
        if mem.data == array_name:
            return mem.subset
        return mem.other_subset

    @staticmethod
    def _is_single_element(s: subsets.Subset | None) -> bool:
        # True iff ``s`` provably describes exactly one element.
        if s is None:
            return False
        try:
            return bool(dace.symbolic.simplify(s.num_elements()) == 1)
        except (AttributeError, TypeError, ValueError):
            return False

    @staticmethod
    def _subset_key(s: subsets.Subset | None) -> str:
        # Canonical hashable key (string form) for grouping by subset.
        return str(s).strip()

    @staticmethod
    def _enclosing_map_chain(state: "dace.SDFGState", node: dace.nodes.Node) -> list[dace.nodes.MapEntry]:
        # Walk every enclosing ``MapEntry`` from innermost to outermost.
        chain: list[dace.nodes.MapEntry] = []
        cur = state.entry_node(node)
        while cur is not None:
            chain.append(cur)
            cur = state.entry_node(cur)
        return chain

    @staticmethod
    def _carries_data_read(edge: MultiConnectorEdge[Memlet], array_name: str) -> bool:
        # Whether ``edge`` carries a non-empty memlet referencing ``array_name``.
        m = edge.data
        if m is None or m.is_empty():
            return False
        if m.data != array_name and m.other_subset is None:
            return False
        return True

    def _eligible_map_bodies(self, state: "dace.SDFGState") -> dict[dace.nodes.MapEntry, list[dace.nodes.Node]]:
        # Build ``MapEntry -> body-node-list`` for every Map whose body is composed only of tasklets and access nodes.
        eligible: dict[dace.nodes.MapEntry, list[dace.nodes.Node]] = {}
        for entry in state.nodes():
            if not isinstance(entry, dace.nodes.MapEntry):
                continue
            exit_node = state.exit_node(entry)
            if exit_node is None:
                continue
            body = map_body_nodes(state, entry)
            if any(not isinstance(n, (dace.nodes.Tasklet, dace.nodes.AccessNode)) for n in body):
                continue
            eligible[entry] = body
        return eligible

    @staticmethod
    def _is_nsdfg_inside_map_body(sdfg: SDFG) -> bool:
        # Whether ``sdfg`` is an NSDFG whose parent state encloses it in a Map scope.
        parent_node = sdfg.parent_nsdfg_node
        parent_state = sdfg.parent
        if parent_node is None or parent_state is None:
            return False
        if parent_state.entry_node(parent_node) is None:
            return False
        for s in sdfg.states():
            for n in s.nodes():
                if isinstance(n, (dace.nodes.NestedSDFG, dace.nodes.MapEntry, dace.nodes.MapExit)):
                    return False
        return True

    @classmethod
    def _downstream_same_subset_write(
        cls, state: "dace.SDFGState", bridge: dace.nodes.AccessNode, array_name: str, subset_key: str
    ) -> bool:
        # True iff a LATER access node of ``array_name`` in this state rewrites ``subset_key``.
        seen = {bridge}
        stack = [e.dst for e in state.out_edges(bridge)]
        while stack:
            node = stack.pop()
            if node in seen or isinstance(node, dace.nodes.ExitNode):
                continue
            seen.add(node)
            if (
                isinstance(node, dace.nodes.AccessNode)
                and node.data == array_name
                and any(
                    not (isinstance(e.src, dace.nodes.AccessNode) and e.src.data == array_name)
                    and cls._subset_key(cls._array_side_subset(e, array_name)) == subset_key
                    for e in state.in_edges(node)
                )
            ):
                return True
            stack.extend(e.dst for e in state.out_edges(node))
        return False

    def _find_outer_drain(
        self, state: "dace.SDFGState", bridge: dace.nodes.AccessNode, outermost_exit: dace.nodes.MapExit | None
    ) -> dace.nodes.AccessNode | None:
        # Locate the outer ``AccessNode`` the bridge currently drains into.
        array_name = bridge.data
        if outermost_exit is not None:
            for fe in state.out_edges(outermost_exit):
                if isinstance(fe.dst, dace.nodes.AccessNode) and fe.dst.data == array_name:
                    return fe.dst
        scope_dict = state.scope_dict()
        for n in state.data_nodes():
            if n is bridge or scope_dict.get(n) is not None or n.data != array_name:
                continue
            return n
        return None

    def _find_outer_source(
        self,
        state: "dace.SDFGState",
        bridge: dace.nodes.AccessNode,
        outermost_entry: dace.nodes.MapEntry | None,
        outer_drain: dace.nodes.AccessNode | None,
    ) -> dace.nodes.AccessNode:
        # Locate the outer ``AccessNode`` to source read-only subsets from.
        array_name = bridge.data
        if outermost_entry is not None:
            for ie in state.in_edges(outermost_entry):
                if isinstance(ie.src, dace.nodes.AccessNode) and ie.src.data == array_name:
                    return ie.src
        scope_dict = state.scope_dict()
        for n in state.data_nodes():
            if n is bridge or n is outer_drain or scope_dict.get(n) is not None:
                continue
            if n.data == array_name:
                return n
        return outer_drain

    @staticmethod
    def _scalar_basename(array_name: str, tag: str) -> str:
        # Build a descriptive base name for a staged scalar.
        return f"stage_{array_name}_{tag}"

    @staticmethod
    def _read_in_other_state(state: "dace.SDFGState", array_name: str) -> bool:
        # Whether ``array_name`` is read by a tasklet in a body state other than ``state``.
        for other in state.sdfg.states():
            if other is state:
                continue
            for n in other.data_nodes():
                if n.data != array_name:
                    continue
                if any(isinstance(e.dst, dace.nodes.Tasklet) for e in other.out_edges(n)):
                    return True
        return False

    @classmethod
    def later_reads(
        cls,
        state: "dace.SDFGState",
        bridge: dace.nodes.AccessNode,
        producers: list[MultiConnectorEdge[Memlet]],
        consumers: list[MultiConnectorEdge[Memlet]],
        in_body: Callable[[dace.nodes.Node], bool],
    ) -> list[tuple[dace.nodes.AccessNode, str]] | None:
        """The access nodes of the body that nothing writes and that read behind ``bridge`` what ``producers`` write,
        each with its element. They have to read the staged scalar.

        None if the array has to hold the value before the end of the body, because another access it is ordered with
        cannot take the scalar: a read or a write that may touch the element without naming the same one, a later
        write that adds to it, or a read behind two writes without an order."""
        name = bridge.data
        facts = SymbolResolver().facts_at(state)

        def meet(a: subsets.Subset | None, b: subsets.Subset | None) -> bool:
            return a is None or b is None or subsets.intersects(a, b, facts) is not symbolic.Truth.FALSE

        def elements(edges: Iterable[MultiConnectorEdge[Memlet]]) -> dict[str, subsets.Subset | None]:
            found = (cls._array_side_subset(e, name) for e in edges if not e.data.is_empty())
            return {cls._subset_key(subset): subset for subset in found}

        written = elements(producers)

        def meets_written(subset: subsets.Subset | None) -> bool:
            return any(meet(subset, own) for own in written.values())

        same = [n for n in state.data_nodes() if n is not bridge and n.data == name and in_body(n)]
        stores = {n: [e for e in state.in_edges(n) if not e.data.is_empty()] for n in same}
        before, after = nx.ancestors(state.nx, bridge), nx.descendants(state.nx, bridge)

        # What the bridge reads without writing it comes from the array: no write of the body may be under way
        for key, subset in elements(consumers).items():
            earlier = [own for n in same if n in before for own in elements(stores[n]).values()]
            if key not in written and (meets_written(subset) or any(meet(subset, own) for own in earlier)):
                return None

        def readers(node: dace.nodes.AccessNode) -> list[dace.nodes.Node]:
            """The nodes whose turn makes the reads off ``node``: a tasklet that an ordering edge holds back reads then,
            however early its access node comes. A copy between access nodes is made at its source."""
            ends = [e.dst for e in state.out_edges(node) if not e.data.is_empty()]
            return [node if isinstance(end, dace.nodes.AccessNode) else end for end in ends]

        # A consumer of the bridge that an ordering edge holds behind another write reads what that write stored
        rewritten = {n for n in same if n in after and any(meets_written(w) for w in elements(stores[n]).values())}
        if rewritten and any(rewritten & nx.ancestors(state.nx, reader) for reader in readers(bridge)):
            return None

        found: list[tuple[dace.nodes.AccessNode, str]] = []
        for node in same:
            behind = [reader in after for reader in readers(node)]
            if node not in after and not any(behind):
                continue
            for store in stores[node]:
                subset = cls._array_side_subset(store, name)
                if meets_written(subset) and (cls._subset_key(subset) not in written or store.data.wcr is not None):
                    return None
            own_writes = elements(stores[node])
            reads = {k: r for k, r in elements(state.out_edges(node)).items() if k not in own_writes}
            if not any(meets_written(read) for read in reads.values()):
                continue
            if not all(behind) or stores[node] or len(reads) != 1 or not reads.keys() <= written.keys():
                return None
            ((key, read),) = reads.items()
            writes = {n for n in same if any(meet(w, read) for w in elements(stores[n]).values())}
            seen = [writes & nx.ancestors(state.nx, reader) for reader in readers(node)]
            overwritten = [any(n in after for n in others) for others in seen]
            if all(overwritten):
                continue  # It reads what a later write stored
            if any(overwritten) or any(n not in before for others in seen for n in others):
                return None
            found.append((node, key))
        return found

    # Collection
    def _collect_occurrences(
        self, state: "dace.SDFGState"
    ) -> list[tuple[dace.nodes.AccessNode, list, list, list[tuple[dace.nodes.AccessNode, str]]]]:
        # Enumerate every stageable bridge in ``state`` with its producers, its consumers and its later reads.
        sdfg = state.sdfg
        eligible = self._eligible_map_bodies(state)
        body_owner: dict[dace.nodes.Node, dace.nodes.MapEntry] = {}
        for entry, body in eligible.items():
            for n in body:
                body_owner[n] = entry

        # For an NSDFG state inside a parent Map (states-only body), every
        # tasklet / access node IS "in body" -- accept all of them.
        nsdfg_internal = self._is_nsdfg_inside_map_body(sdfg)

        in_memory: set[tuple[str, dace.nodes.MapEntry | None]] = set()
        occurrences: list[tuple[dace.nodes.AccessNode, list, list, list[tuple[dace.nodes.AccessNode, str]]]] = []
        for node in state.data_nodes():
            desc = sdfg.arrays.get(node.data)
            if desc is None or desc.transient:
                continue
            owning_entry = body_owner.get(node)
            if owning_entry is None and not nsdfg_internal:
                continue
            # For nsdfg-internal flat states ``owning_entry`` is ``None``;
            # the body filter on producer / consumer tasklets is ``None ==
            # None`` instead of matching a real entry node.
            producers = [
                e
                for e in state.in_edges(node)
                if isinstance(e.src, dace.nodes.Tasklet)
                and body_owner.get(e.src) is owning_entry
                and self._carries_data_read(e, node.data)
            ]
            # A copy out of the bridge into other data reads the written value as a tasklet does: left on the bridge,
            # it reads the array the write no longer reaches.
            consumers = [
                e
                for e in state.out_edges(node)
                if (
                    isinstance(e.dst, dace.nodes.Tasklet)
                    or (isinstance(e.dst, dace.nodes.AccessNode) and e.dst.data != node.data)
                )
                and body_owner.get(e.dst) is owning_entry
                and self._carries_data_read(e, node.data)
            ]
            # A write is required, a consumer is not. Stage a pure-writer bridge only at a real serialization
            # point: in a top-level Map body, >= 2 distinct write subsets (cloudsc ``zsolqa``); in an
            # NSDFG-internal flat state, a read by a tasklet in another body state. Plain outputs are left alone.
            if not producers:
                continue
            if not consumers:
                if owning_entry is not None:
                    wsubsets = {self._subset_key(self._array_side_subset(e, node.data)) for e in producers}
                    if len(wsubsets) < 2:
                        continue
                elif not self._read_in_other_state(state, node.data):
                    continue
            if any(e.data.wcr is not None for e in producers + consumers):
                continue
            # A conditional write (``IT``, a tasklet's dynamic write) leaves the element as it was where it does not
            # write: a fresh scalar has no old value to keep, and an earlier hop it follows must still publish its
            # value. A scope exit's dynamic memlet is only propagation's summary of the writes inside.
            if any(
                e.data.dynamic and isinstance(e.src, dace.nodes.CodeNode)
                for n in state.data_nodes()
                if n.data == node.data
                for e in state.in_edges(n)
            ):
                continue
            if any(not self._is_single_element(self._array_side_subset(e, node.data)) for e in producers + consumers):
                continue
            later = self.later_reads(
                state, node, producers, consumers, lambda n, owner=owning_entry: body_owner.get(n) is owner
            )
            if later is None:
                in_memory.add((node.data, owning_entry))
                continue
            occurrences.append((node, producers, consumers, later))
        # One write that has to reach the array at once leaves the container alone in the whole body
        return [found for found in occurrences if (found[0].data, body_owner.get(found[0])) not in in_memory]

    # Rewrite
    def _apply_multi(
        self,
        sdfg: SDFG,
        state: "dace.SDFGState",
        bridge: dace.nodes.AccessNode,
        producers: list[MultiConnectorEdge[Memlet]],
        consumers: list[MultiConnectorEdge[Memlet]],
        later: list[tuple[dace.nodes.AccessNode, str]],
    ) -> bool:
        # Replace the bridge with one scalar per distinct subset plus dep edges.
        array_name = bridge.data
        dtype = sdfg.arrays[array_name].dtype

        entries = self._enclosing_map_chain(state, bridge)
        exits = [state.exit_node(e) for e in entries]
        if any(x is None for x in exits):
            return False
        if entries:
            outermost_entry, outermost_exit = entries[-1], exits[-1]
            outer_drain = self._find_outer_drain(state, bridge, outermost_exit)
            if outer_drain is None:
                return False
            outer_source = self._find_outer_source(state, bridge, outermost_entry, outer_drain)
        else:
            # NSDFG-internal flat state: a straight ``t_i -> scalar -> t_{i+1}`` reroute; persistence comes from
            # the NSDFG connectors in the parent state.
            outer_drain = None
            outer_source = None

        writes_by_key: dict[str, dict[str, Any]] = {}
        for e in producers:
            s = self._array_side_subset(e, array_name)
            writes_by_key.setdefault(self._subset_key(s), {"subset": s, "edges": []})["edges"].append(e)
        reads_by_key: dict[str, dict[str, Any]] = {}
        for e in consumers:
            s = self._array_side_subset(e, array_name)
            reads_by_key.setdefault(self._subset_key(s), {"subset": s, "edges": []})["edges"].append(e)

        write_keys = set(writes_by_key.keys())
        read_keys = set(reads_by_key.keys())
        shared_keys = write_keys & read_keys
        read_only_keys = read_keys - shared_keys

        # Write subsets this bridge does NOT own the final value of: a later access node of the same
        # array rewrites them (an intermediate hop of an RMW chain). Captured HERE because the
        # rewiring below detaches the bridge from its consumers, erasing the downstream path.
        superseded_keys = {k for k in write_keys if self._downstream_same_subset_write(state, bridge, array_name, k)}

        # Allocate one scalar per distinct subset (shared if RMW).
        scalar_nodes: dict[str, dace.nodes.AccessNode] = {}
        for idx, k in enumerate(sorted(write_keys | read_keys)):
            tag = "rmw" if k in shared_keys else ("w" if k in write_keys else "r")
            name, _ = sdfg.add_scalar(
                self._scalar_basename(array_name, f"{tag}{idx}"),
                dtype,
                storage=_STAGED_SCALAR_STORAGE,
                transient=True,
                find_new_name=True,
            )
            scalar_nodes[k] = state.add_access(name)

        # Apply all mutations at once so no stranded node confuses the scope walker. Edges are added
        # manually with fresh ``IN_/OUT_<data>_N`` connectors; ``add_memlet_path`` would propagate early.
        for k in sorted(write_keys):
            sn = scalar_nodes[k]
            for e in writes_by_key[k]["edges"]:
                if not state.contains_edge(e):
                    continue
                state.remove_edge(e)
                state.add_edge(e.src, e.src_conn, sn, None, Memlet(f"{sn.data}[0]"))

        for k in sorted(read_keys):
            sn = scalar_nodes[k]
            for e in reads_by_key[k]["edges"]:
                if not state.contains_edge(e):
                    continue
                # A copy's memlet may name either end, which it knows once it is read as part of the graph
                written = e.data.get_dst_subset(e, state)
                state.remove_edge(e)
                state.add_edge(sn, None, e.dst, e.dst_conn, Memlet(data=sn.data, subset="0", other_subset=written))

        # A later read keeps its own node and with it its place in the order, now of the scalar
        for node, k in later:
            again = state.add_access(scalar_nodes[k].data)
            for e in state.in_edges(node):
                state.add_nedge(e.src, again, Memlet())
            state.add_nedge(scalar_nodes[k], again, Memlet())
            for e in state.out_edges(node):
                read = Memlet()
                if not e.data.is_empty():
                    read = Memlet(data=again.data, subset="0", other_subset=e.data.get_dst_subset(e, state))
                state.add_edge(again, None, e.dst, e.dst_conn, read)
            state.remove_node(node)

        for x in exits:
            self._purge_bridge_scope_edges(state, bridge, x, array_name, direction="drain")
        for n in entries:
            self._purge_bridge_scope_edges(state, bridge, n, array_name, direction="source")

        # Drain / source paths need an enclosing Map chain. In the flat case, if the bridge is an NSDFG
        # out-connector, add a ``scalar -> bridge`` edge per write key and keep the bridge alive, else the
        # outer write is dropped (``cloudsc_snippet_two[fp_factor]``).
        bridge_is_out_connector = False
        if not entries:
            parent_nsdfg_node = sdfg.parent_nsdfg_node
            if parent_nsdfg_node is not None and array_name in parent_nsdfg_node.out_connectors:
                bridge_is_out_connector = True
        if entries and outer_drain is not None:
            # Same rule as the out-connector branch below: an intermediate hop of an RMW chain must
            # not drain its partial value to the outer array, or every hop becomes an unordered
            # writer of the same element. Inert for the distinct-subset fan-out (zsolqa), where no
            # write subset is ever rewritten downstream.
            for k in sorted(write_keys - superseded_keys):
                self._add_scoped_path(
                    state,
                    src=scalar_nodes[k],
                    scope_nodes=exits,
                    dst=outer_drain,
                    array_name=array_name,
                    subset=writes_by_key[k]["subset"],
                )

            for k in sorted(read_only_keys):
                self._add_scoped_path(
                    state,
                    src=outer_source,
                    scope_nodes=list(reversed(entries)),
                    dst=scalar_nodes[k],
                    array_name=array_name,
                    subset=reads_by_key[k]["subset"],
                )
        elif bridge_is_out_connector:
            # Out-connector path: one ``scalar -> bridge`` edge per write key, except subsets a later AN
            # rewrites: in an RMW chain (cloudsc_four ``zqlhs``) only the final hop publishes, or partial sums race.
            for k in sorted(write_keys - superseded_keys):
                state.add_edge(
                    scalar_nodes[k], None, bridge, None, Memlet(data=array_name, subset=writes_by_key[k]["subset"])
                )
            # A bridge whose every write is superseded published nothing, so the keep-alive below
            # must not spare it -- it is now an ordinary detached bridge and has to be dropped like
            # any other (an isolated access node fails ``no_isolated_access_nodes``).
            bridge_is_out_connector = bool(write_keys - superseded_keys)

        if not entries and read_only_keys:
            # A read-only subset still needs a source; in the flat case read it back from the bridge, as the
            # original edge did (else TSVC s353 read uninitialized storage).
            for k in sorted(read_only_keys):
                state.add_edge(
                    bridge, None, scalar_nodes[k], None, Memlet(data=array_name, subset=reads_by_key[k]["subset"])
                )

        # W x R cross-product dep edges (empty memlets) -- enforce
        # all-writes-before-all-reads ordering for cross-subset hops.
        # Shared scalars don't need dep edges (natural serialization
        # through producer / consumer).
        for wk in sorted(write_keys):
            for rk in sorted(read_only_keys):
                state.add_edge(scalar_nodes[wk], None, scalar_nodes[rk], None, Memlet())

        # Keep the bridge alive when it is the out-connector path's
        # final sink for the staged writes -- the NSDFG's outer view
        # reads from it. Otherwise drop the bridge if it has been left
        # disconnected by the producer / consumer redirects.
        if (
            not bridge_is_out_connector
            and bridge in state.nodes()
            and state.in_degree(bridge) == 0
            and state.out_degree(bridge) == 0
        ):
            state.remove_node(bridge)
        # The bridge's source purge may have left a now-isolated outer
        # input access node for the same array (it only fed the bridge's
        # MapEntry-source path). Drop any such orphans so the SDFG
        # validates.
        for n in list(state.data_nodes()):
            if n is bridge and bridge_is_out_connector:
                continue
            if n.data == array_name and state.in_degree(n) == 0 and state.out_degree(n) == 0:
                state.remove_node(n)
        return True

    @staticmethod
    def _add_scoped_path(
        state: "dace.SDFGState",
        *,
        src: dace.nodes.AccessNode,
        scope_nodes: list[dace.nodes.EntryNode | dace.nodes.ExitNode],
        dst: dace.nodes.AccessNode,
        array_name: str,
        subset: subsets.Subset,
    ) -> None:
        # Add a memlet chain ``src -> scope_0 -> ... -> scope_N -> dst``.
        # Reserve a single ``base`` per scope so its IN_/OUT_ pair matches.
        scope_bases = [n.next_connector(array_name) for n in scope_nodes]
        for n, base in zip(scope_nodes, scope_bases):
            n.add_in_connector(f"IN_{base}")
            n.add_out_connector(f"OUT_{base}")
        chain = [src, *scope_nodes, dst]
        for idx, (u, v) in enumerate(zip(chain[:-1], chain[1:])):
            mem = Memlet(data=array_name, subset=copy.deepcopy(subset))
            src_conn = f"OUT_{scope_bases[idx - 1]}" if idx > 0 else None
            dst_conn = f"IN_{scope_bases[idx]}" if idx < len(scope_nodes) else None
            state.add_edge(u, src_conn, v, dst_conn, mem)

    @staticmethod
    def _purge_bridge_scope_edges(
        state: "dace.SDFGState",
        bridge: dace.nodes.AccessNode,
        scope_node: dace.nodes.EntryNode | dace.nodes.ExitNode | None,
        array_name: str,
        *,
        direction: str,
    ) -> None:
        # Strip the bridge's redundant ``bridge <-> scope_node`` edges and their orphaned connectors after the new paths
        # are in place.
        if direction == "drain":
            edges = [
                e
                for e in state.out_edges(bridge)
                if isinstance(e.dst, dace.nodes.MapExit)
                and e.dst is scope_node
                and e.data is not None
                and e.data.data == array_name
            ]
        else:
            edges = [
                e
                for e in state.in_edges(bridge)
                if isinstance(e.src, dace.nodes.MapEntry)
                and e.src is scope_node
                and e.data is not None
                and e.data.data == array_name
            ]
        for edge in edges:
            state.remove_edge(edge)
            if direction == "drain":
                StageGlobalArrayThroughScalars._drop_scope_path(state, scope_node, edge.dst_conn, downstream=True)
            else:
                StageGlobalArrayThroughScalars._drop_scope_path(state, scope_node, edge.src_conn, downstream=False)

    @staticmethod
    def _drop_scope_path(
        state: "dace.SDFGState", scope_node: dace.nodes.Node, conn: str | None, *, downstream: bool
    ) -> None:
        # The bridge's old path through ``scope_node`` at ``conn`` (its IN_ connector going downstream, its OUT_ one
        # going upstream), and on through every enclosing scope node of the same chain: an outer map's pair is as
        # orphaned as the inner one once the inner one is gone.
        mine, theirs = ("IN_", "OUT_") if downstream else ("OUT_", "IN_")
        if (
            not isinstance(scope_node, (dace.nodes.EntryNode, dace.nodes.ExitNode))
            or not conn
            or not conn.startswith(mine)
        ):
            return
        other = theirs + conn[len(mine) :]
        if downstream:
            scope_node.remove_in_connector(conn)
            onward = [e for e in state.out_edges(scope_node) if e.src_conn == other]
        else:
            scope_node.remove_out_connector(conn)
            onward = [e for e in state.in_edges(scope_node) if e.dst_conn == other]
        if downstream and other in scope_node.out_connectors:
            scope_node.remove_out_connector(other)
        if not downstream and other in scope_node.in_connectors:
            scope_node.remove_in_connector(other)
        for edge in onward:
            state.remove_edge(edge)
            nxt, nxt_conn = (edge.dst, edge.dst_conn) if downstream else (edge.src, edge.src_conn)
            StageGlobalArrayThroughScalars._drop_scope_path(state, nxt, nxt_conn, downstream=downstream)

    # Driver
    def _apply(self, sdfg: SDFG) -> int:
        # Stage every eligible bridge in ``sdfg`` and recurse into NSDFGs.
        count = 0
        for state in sdfg.states():
            for bridge, producers, consumers, later in self._collect_occurrences(state):
                if bridge not in state.nodes():
                    continue
                if self._apply_multi(sdfg, state, bridge, producers, consumers, later):
                    count += 1
            for node in state.nodes():
                if isinstance(node, dace.nodes.NestedSDFG):
                    count += self._apply(node.sdfg)
        return count

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Run the staging pass over ``sdfg``.

        :returns: Number of bridges rewritten, or ``None`` when nothing changed.
        """
        count = self._apply(sdfg)
        assert_invariant(
            no_memlet_dim_mismatch(sdfg),
            "StageGlobalArrayThroughScalars",
            "memlet subset and other_subset have matching dimensionality",
        )
        assert_invariant(
            no_duplicate_connector_edges(sdfg),
            "StageGlobalArrayThroughScalars",
            "every connector has <=1 edge per direction",
        )
        assert_invariant(
            no_isolated_access_nodes(sdfg),
            "StageGlobalArrayThroughScalars",
            "no AccessNode left isolated after staging",
        )
        return count if count > 0 else None
