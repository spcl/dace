# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Privatize a WCR into an array element to a seeded scalar for OpenMP reduction."""

from collections.abc import Iterable

from dace import SDFG, data, dtypes, subsets
from dace import memlet as mm
from dace.optionals import required
from dace.sdfg import SDFGState, nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import SymbolResolver
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.mark_simd_maps import MarkSIMDMaps
from dace.transformation.transformation import explicit_cf_compatible


def order_after_writeback(state: SDFGState, arr_node: nodes.AccessNode, after_map: Iterable[nodes.Node]) -> None:
    """Order every access to ``arr_node``'s container that followed the map behind the in-state writeback into ``arr_node``: the map's WCR wrote the slot before it ended, the writeback copy only runs once the map has."""
    behind, scope = set(state.bfs_nodes(arr_node)), state.scope_dict()
    for n in after_map:
        if not isinstance(n, nodes.AccessNode) or n.data != arr_node.data or n in behind:
            continue
        for target in [e.src for e in state.in_edges(n) if not e.data.is_empty()] or [n]:
            while scope[target] is not None:
                target = scope[target]
            if target not in behind and arr_node not in state.bfs_nodes(target):
                state.add_nedge(arr_node, target, mm.Memlet())
                behind |= set(state.bfs_nodes(target))


def reduction_slot(
    state: SDFGState, map_exit: nodes.MapExit, wcr_edge: MultiConnectorEdge[mm.Memlet]
) -> tuple[MultiConnectorEdge[mm.Memlet], list[MultiConnectorEdge[mm.Memlet]]] | None:
    """The map exit's out-edge to the array and the in-scope edges of the path, when ``wcr_edge`` reduces into one array element, the same for every iteration, of a map in the state's top scope."""
    if wcr_edge.data is None or wcr_edge.data.wcr is None:
        return None
    in_conn = wcr_edge.dst_conn
    if not in_conn or not in_conn.startswith("IN_"):
        return None
    out_edges = [e for e in state.out_edges(map_exit) if e.src_conn == "OUT_" + in_conn[3:]]
    if len(out_edges) != 1:
        return None
    oedge = out_edges[0]
    arr_node = oedge.dst
    if not isinstance(arr_node, nodes.AccessNode):
        return None
    desc = state.sdfg.arrays.get(arr_node.data)
    if desc is None or isinstance(desc, data.Scalar):
        return None
    # The in-edge carries the slot each iteration writes; the out-edge the union over iterations.
    write_subset = wcr_edge.data.subset
    if write_subset is None or write_subset.num_elements() != 1:
        return None
    map_entry = state.entry_node(map_exit)
    assert isinstance(map_entry, nodes.MapEntry)
    map_param_set = dict.fromkeys(map_entry.map.params)
    if any(s in map_param_set for s in (str(x) for x in write_subset.free_symbols)):
        return None
    # Every edge of the scope's path writes that slot: a map nest renames them all to the scalar.
    inner = [e for e in state.memlet_path(wcr_edge) if e is not oedge]
    if any(e.data.data != arr_node.data or e.data.subset != write_subset for e in inner):
        return None
    # A nested body's connector keeps its own descriptor: renaming the edge to a scalar would not rename it.
    if any(isinstance(e.src, nodes.NestedSDFG) for e in inner):
        return None
    # A map nested in another scope may reduce into a slot that scope's parameters pick, and the seed would bypass
    # that scope's entry.
    if state.entry_node(map_entry) is not None:
        return None
    return oedge, inner


def in_state_seed(
    state: SDFGState, arr_node: nodes.AccessNode, after_map: dict[nodes.Node, None]
) -> nodes.AccessNode | None:
    """The access node of a plain write of ``arr_node``'s container ahead of the map in ``state`` (the kernel's own ``acc[c] = init``), which seeds the scalar instead of the buffer's prior contents."""
    for n in state.nodes():
        if not isinstance(n, nodes.AccessNode) or n is arr_node or n.data != arr_node.data:
            continue
        # A write after the map (``acc[c] = acc[c] * 2``) seeds nothing: reading the seed from it closes a cycle.
        if n in after_map:
            continue
        if not any(e.data is not None and not e.data.is_empty() for e in state.in_edges(n)):
            continue
        # A WCR write is another reduction target, not an init.
        if any(e.data is not None and e.data.wcr is not None for e in state.in_edges(n)):
            continue
        return n
    return None


def privatize_reduction_accumulator(
    state: SDFGState, map_exit: nodes.MapExit, wcr_edge: MultiConnectorEdge[mm.Memlet]
) -> bool:
    """Rewrite one map's WCR write into an array element as a WCR into a transient scalar, seeded before the map and written back after it."""
    slot = reduction_slot(state, map_exit, wcr_edge)
    if slot is None:
        return False
    oedge, inner = slot
    arr_node, write_subset, map_entry = oedge.dst, wcr_edge.data.subset, state.entry_node(map_exit)
    sdfg = state.sdfg
    after_map = dict.fromkeys(state.bfs_nodes(map_exit))
    in_state_init_an = in_state_seed(state, arr_node, after_map)

    # Another writer of ``arr`` in this state (a sibling map reducing into the same slot) would get its own seed and
    # writeback, and only the last writeback would survive. A writer after the map runs after the writeback.
    if state.in_degree(arr_node) != 1 or any(
        n.data == arr_node.data
        and n is not arr_node
        and n is not in_state_init_an
        and n not in after_map
        and any(not e.data.is_empty() for e in state.in_edges(n))
        for n in state.data_nodes()
    ):
        return False

    # An access to ``arr`` that follows the map in this state (lu's division of the reduced ``A[i, j]``) reads the
    # reduced value: the writeback stays in this state, ahead of it
    writeback_here = in_state_init_an is None and any(
        isinstance(n, nodes.AccessNode) and n.data == arr_node.data and (n is not arr_node or state.out_degree(n))
        for n in after_map
    )

    slot_desc = sdfg.arrays[arr_node.data]
    # A GPU kernel reduces into device memory, so its private scalar lives there too: a host scalar it cannot write
    storage = slot_desc.storage if slot_desc.storage is dtypes.StorageType.GPU_Global else dtypes.StorageType.Default
    scalar_name, _ = sdfg.add_scalar(
        f"_priv_{arr_node.data}", dtype=slot_desc.dtype, storage=storage, transient=True, find_new_name=True
    )
    for edge in inner:
        edge.data.data = scalar_name
        edge.data.subset = subsets.Range([(0, 0, 1)])

    def slot_memlet() -> mm.Memlet:
        return mm.Memlet(data=arr_node.data, subset=subsets.Range.from_string(str(write_subset)))

    if in_state_init_an is not None:
        seed_an = state.add_access(scalar_name)
        state.add_edge(in_state_init_an, None, seed_an, None, slot_memlet())
        # The map's WCR accumulates onto the seed, so the seed must be written before the map starts.
        state.add_nedge(seed_an, required(map_entry), mm.Memlet())
    else:
        init_state = state.parent_graph.add_state_before(state, label=f"priv_init_{scalar_name}")
        init_state.add_edge(
            init_state.add_read(arr_node.data), None, init_state.add_write(scalar_name), None, slot_memlet()
        )
    new_scalar_an = state.add_write(scalar_name)
    state.add_edge(
        map_exit,
        oedge.src_conn,
        new_scalar_an,
        None,
        mm.Memlet(data=scalar_name, subset=subsets.Range([(0, 0, 1)]), wcr=oedge.data.wcr),
    )
    state.remove_edge(oedge)
    if in_state_init_an is not None or writeback_here:
        state.add_edge(new_scalar_an, None, arr_node, None, slot_memlet())
        order_after_writeback(state, arr_node, after_map)
        return True
    if state.degree(arr_node) == 0:
        state.remove_node(arr_node)
    wb_state = state.parent_graph.add_state_after(state, label=f"priv_wb_{scalar_name}")
    wb_state.add_edge(wb_state.add_read(scalar_name), None, wb_state.add_write(arr_node.data), None, slot_memlet())
    return True


def privatize_slot_reductions(sdfg: SDFG) -> int:
    """Privatize every reduction of a parallel top-level map into one array element (:func:`privatize_reduction_accumulator`):
    OpenMP reduces a scalar by a clause, an array element only by one atomic per iteration. :returns: how many."""
    count = 0
    for state in [s for sd in sdfg.all_sdfgs_recursive() for s in sd.states()]:
        for map_exit in [n for n in state.nodes() if isinstance(n, nodes.MapExit)]:
            if map_exit.map.schedule == dtypes.ScheduleType.Sequential:
                continue
            count += sum(privatize_reduction_accumulator(state, map_exit, e) for e in list(state.in_edges(map_exit)))
    return count


def single_element(desc: data.Data) -> bool:
    """Whether ``desc`` holds one element as a ``Scalar`` does: a ``Scalar`` or a length-1 array."""
    return isinstance(desc, data.Scalar) or (type(desc) is data.Array and tuple(desc.shape) == (1,))


def privatized_slot(state: SDFGState, written: nodes.AccessNode) -> tuple[nodes.AccessNode, nodes.AccessNode] | None:
    """``(seed, writeback)`` when ``written`` is the private scalar a sequential map's WCR reduces into, seeded in ``state`` from a single-element container ``x`` and written back to it, and nothing else in the SDFG touches the scalar or, in ``state``, ``x``: the access node of ``x`` the seed reads and the one the writeback writes."""
    sdfg = state.sdfg
    desc = sdfg.arrays[written.data]
    if not desc.transient or not isinstance(desc, data.Scalar):
        return None
    if state.in_degree(written) != 1 or state.out_degree(written) != 1:
        return None
    reduced, wb_edge = state.in_edges(written)[0], state.out_edges(written)[0]
    if not isinstance(reduced.src, nodes.MapExit) or not (reduced.src_conn or "").startswith("OUT_"):
        return None
    # The privatization writes the scalar plainly; the WCR is on the exit's in-edge.
    if not any(e.data.wcr is not None for e in state.in_edges_by_connector(reduced.src, "IN_" + reduced.src_conn[4:])):
        return None
    if not isinstance(wb_edge.dst, nodes.AccessNode) or wb_edge.data.wcr is not None:
        return None
    # A thread team's OpenMP clause takes the private scalar, not a pointer the scope holds.
    if reduced.src.map.schedule != dtypes.ScheduleType.Sequential:
        return None
    writeback = wb_edge.dst
    target = sdfg.arrays[writeback.data]
    if not single_element(target) or target.dtype != desc.dtype or state.in_degree(writeback) != 1:
        return None
    privates = [n for n in state.data_nodes() if n.data == written.data and n is not written]
    targets = [n for n in state.data_nodes() if n.data == writeback.data and n is not writeback]
    if len(privates) != 1 or len(targets) != 1 or state.in_degree(privates[0]) != 1:
        return None
    seed_edge = state.in_edges(privates[0])[0]
    if seed_edge.src is not targets[0]:
        return None
    # The seed is the one read of ``x`` before the writeback; an empty memlet only orders.
    if any(e is not seed_edge and not e.data.is_empty() for e in state.out_edges(targets[0])):
        return None
    # As the privatization leaves it: outside every scope, where no enclosing map shares ``x`` among iterations.
    if state.entry_node(written) is not None:
        return None
    # Only this state names the scalar: no other state, no interstate edge.
    if any(n.data == written.data for s in sdfg.states() if s is not state for n in s.data_nodes()) or any(
        written.data in e.data.free_symbols for e in sdfg.all_interstate_edges()
    ):
        return None
    # Last, the costliest: a vector loop's ``simd`` clause takes the private scalar too.

    reduced_entry = state.entry_node(reduced.src)
    assert isinstance(reduced_entry, nodes.MapEntry)
    if reduced.src.map.omp_simd or MarkSIMDMaps().map_takes_simd(state, reduced_entry, SymbolResolver()):
        return None
    return privates[0], writeback


@explicit_cf_compatible
class FoldSequentialPrivateAccumulators(ppl.Pass):  # type: ignore[type-var]  # decorator is typed for instances
    """Undo :func:`privatize_reduction_accumulator` where nothing takes the private scalar: a sequential map that no ``simd`` clause vectorizes reduces into the single-element container it was seeded from and written back to."""

    CATEGORY: str = "Code Generation Preparation"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.AccessNodes | ppl.Modifies.Memlets | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, _) -> int | None:
        folded = 0
        for state in [s for nsdfg in sdfg.all_sdfgs_recursive() for s in nsdfg.states()]:
            for written in [n for n in state.data_nodes() if isinstance(state.sdfg.arrays[n.data], data.Scalar)]:
                # A fold before removed this one, the seed of its scalar
                if written.data not in state.sdfg.arrays:
                    continue
                found = privatized_slot(state, written)
                if found is None:
                    continue
                seed, writeback = found
                fold_private_accumulator(state, written, seed, writeback)
                folded += 1
        return folded or None


def fold_private_accumulator(
    state: SDFGState, written: nodes.AccessNode, seed: nodes.AccessNode, writeback: nodes.AccessNode
) -> None:
    """Rename the private scalar of :func:`privatized_slot` to the container it stages and drop both copies."""
    private, wb_edge = written.data, state.out_edges(written)[0]
    seed_edge = state.in_edges(seed)[0]
    origin = seed_edge.src
    # Both hold one element: the scalar's ``[0]`` is the container's.
    for edge in state.edges():
        if edge.data.data == private:
            edge.data.data = writeback.data
    state.remove_edge(seed_edge)
    for edge in state.out_edges(seed):
        state.add_edge(origin, edge.src_conn, edge.dst, edge.dst_conn, edge.data)
    state.remove_node(seed)
    state.remove_edge(wb_edge)
    for edge in state.out_edges(writeback):
        state.add_edge(written, edge.src_conn, edge.dst, edge.dst_conn, edge.data)
    state.remove_node(writeback)
    written.data = writeback.data
    state.sdfg.remove_data(private, validate=False)
