# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pass replacing implicit copy patterns with explicit ``CopyLibraryNode`` instances."""

import copy
from collections.abc import Callable
from typing import Any

from ordered_set import OrderedSet

from dace import data, dtypes, nodes, properties, subsets, symbolic
from dace.libraries.standard.helper import CPU_RESIDENT_STORAGES, GPU_RESIDENT_STORAGES
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.libraries.standard.nodes.copy.node import copy_node
from dace.memlet import Memlet
from dace.sdfg import SDFG
from dace.sdfg import utils as sdutils
from dace.sdfg.sdfg import memoize_facts
from dace.sdfg.state import SDFGState, SymbolResolver
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation


def copy_instrumentation(state: SDFGState) -> dtypes.InstrumentationType:
    """What a copy of ``state`` keeps of the state's instrumentation once it is a node. A provider that measures copy
    edges (``on_copy_begin``) reads the setting off the state, so the node needs it to stay measured. For any other,
    such as the timer, the node would be a new measurement inside the one of the state."""
    from dace.codegen.instrumentation.provider import InstrumentationProvider  # Avoid import loop

    provider = InstrumentationProvider.get_provider_mapping().get(state.instrument)
    if provider is None or provider.on_copy_begin is InstrumentationProvider.on_copy_begin:
        return dtypes.InstrumentationType.No_Instrumentation
    return state.instrument


def _derive_matching_dst_subset(src_subset: subsets.Range, dst_desc: data.Data) -> subsets.Range:
    """Derive the absent side of a copy memlet: the full array when volumes are not
    provably unequal, else ``src_subset``.

    :param src_subset: the known (source) side of the copy.
    :param dst_desc: descriptor whose subset is being derived.
    :returns: the destination :class:`~dace.subsets.Range`.
    """
    dst_range = subsets.Range.from_array(dst_desc)
    if symbolic.equal(src_subset.num_elements(), dst_range.num_elements()) is not False:
        return dst_range
    return src_subset


def competing_writes(state: SDFGState, target: nodes.Node, edge, name: str, subset: subsets.Subset) -> list:
    """The edges into ``target`` other than ``edge`` that write a region of ``name`` that may overlap ``subset``.

    An overlap ``subsets.intersects`` cannot decide counts as one.
    """
    others = [
        other
        for other in state.in_edges(target)
        if other is not edge and not other.data.is_empty() and other.data.data == name
    ]
    if not others:
        return []
    facts = SymbolResolver().facts_at(state, target)
    return [
        other
        for other in others
        if subsets.intersects(other.data.get_dst_subset(other, state) or other.data.subset, subset, facts)
        is not symbolic.Truth.FALSE
    ]


def runner_of(state: SDFGState, edge, reads: bool) -> nodes.Node:
    """The node whose turn makes the access on ``edge``, a read off its source or a write into its destination: the code
    node there, the entry of a scope as a whole, and for a copy that is still an edge its source."""
    end = edge.dst if reads else edge.src
    if isinstance(end, nodes.ExitNode):
        return edge.src if reads else state.entry_node(end)
    return edge.src if isinstance(end, nodes.AccessNode) else end


def nodes_by_container(state: SDFGState) -> dict[str, list[nodes.AccessNode]]:
    """The access nodes of ``state`` by the container behind them, past every view."""
    found: dict[str, list[nodes.AccessNode]] = {}
    for node in state.data_nodes():
        found.setdefault(container_behind(state, node), []).append(node)
    return found


def container_behind(state: SDFGState, node: nodes.AccessNode) -> str:
    viewed = sdutils.get_last_view_node(state, node) if isinstance(node.desc(state.sdfg), data.View) else None
    return node.data if viewed is None else viewed.data


def competing_accesses(
    state: SDFGState, end: nodes.AccessNode, others: list[nodes.AccessNode], subset: subsets.Subset, reads: bool
) -> list[nodes.Node]:
    """The nodes that write elements which may be in ``subset`` of ``end``, through one of ``others`` in its scope; with
    ``reads`` also those that read them.

    An overlap ``subsets.intersects`` cannot decide counts as one, and so does any access through a view."""
    others = [n for n in others if state.entry_node(n) is state.entry_node(end)]
    if not others:
        return []
    facts = SymbolResolver().facts_at(state, end)
    found: list[nodes.Node] = []
    for node in others:
        binding = sdutils.get_view_edge(state, node) if isinstance(node.desc(state.sdfg), data.View) else None
        for edge, is_read in [(e, False) for e in state.in_edges(node)] + [(e, True) for e in state.out_edges(node)]:
            if edge.data.is_empty() or edge is binding or (is_read and not reads):
                continue
            far = edge.dst if is_read else edge.src
            if isinstance(far, nodes.AccessNode) and isinstance(far.desc(state.sdfg), data.View):
                if sdutils.get_view_edge(state, far) is edge:
                    continue  # it binds the view, whose own accesses count
            touched = edge.data.get_src_subset(edge, state) if is_read else edge.data.get_dst_subset(edge, state)
            if (
                node.data == end.data
                and touched is not None
                and subsets.intersects(touched, subset, facts) is symbolic.Truth.FALSE
            ):
                continue
            found.append(runner_of(state, edge, is_read))
    return found


def _carry_write_ordering(state: SDFGState, written: nodes.AccessNode, libnode: nodes.Node) -> None:
    """Repeat onto ``libnode`` the ordering edges that sequenced writes to ``written``.

    An empty memlet is a happens-before edge, and the write it constrained is no longer the access
    node's own -- it is the libnode's. Left behind, it orders a node that no longer writes anything,
    and the libnode is free to be scheduled ahead of the write it was supposed to follow.

    :param state: the state both nodes live in.
    :param written: the access node the libnode now writes.
    :param libnode: the inserted copy node.
    """
    for edge in state.in_edges(written):
        if not edge.data.is_empty() or edge.src is libnode:
            continue
        if any(existing.src is edge.src for existing in state.in_edges(libnode)):
            continue
        if isinstance(edge.src, nodes.CodeNode):
            state.add_order(edge.src, libnode)
        else:
            state.add_edge(edge.src, None, libnode, None, Memlet())


def drop_scope_alias(state: SDFGState, edge, inner: nodes.AccessNode) -> bool:
    """Removes ``inner``, a stage-in access node that only renames the container across the map entry, unless a
    consumer is an access node or a scope exit; returns whether it did."""
    consumers = list(state.out_edges(inner))
    if (
        state.in_degree(inner) != 1
        or not consumers
        or any(isinstance(e.dst, (nodes.AccessNode, nodes.ExitNode)) for e in consumers)
    ):
        return False
    for e in consumers:
        if e.data.is_empty():
            state.add_nedge(edge.src, e.dst, Memlet())
        else:
            state.add_edge(edge.src, edge.src_conn, e.dst, e.dst_conn, copy.deepcopy(e.data))
    state.remove_node(inner)
    return True


def drop_scope_exit_alias(state: SDFGState, edge, inner: nodes.AccessNode) -> bool:
    """The stage-out mirror of :func:`drop_scope_alias`: ``inner`` needs one non-empty producer that is no access
    node or map entry."""
    producers = list(state.in_edges(inner))
    if state.out_degree(inner) != 1 or len(producers) != 1:
        return False
    producer = producers[0]
    if producer.data.is_empty() or isinstance(producer.src, (nodes.AccessNode, nodes.MapEntry)):
        return False
    state.add_edge(producer.src, producer.src_conn, edge.dst, edge.dst_conn, copy.deepcopy(producer.data))
    state.remove_node(inner)
    return True


def order_against_competing_accesses(
    state: SDFGState, libnode: CopyLibraryNode, source: nodes.Node, writers: list[nodes.Node], later: list[nodes.Node]
) -> None:
    """Order a lifted copy against the competing accesses its implicit form was ordered with.

    A copy edge is a copy made when its SOURCE node is visited, and passes order accesses by that rule. So the
    implicit copy landed before every competing access downstream of the source, and after any other copy out of the
    same source emitted ahead of it. Both orders are kept with empty-memlet edges: nothing else in the graph orders
    accesses that reach the container on separate edges or nodes, and a lifted copy would be re-sorted against them,
    silently flipping which value survives or is read. A competing access not downstream of the source was never
    ordered with the copy and stays unordered. An edge is only added where the pair is not already ordered, so no
    cycle appears.

    :param libnode: The lifted copy, already wired between its two ends.
    :param source: The node the copy reads (the map entry when staging in).
    :param writers: The nodes that write what the copy writes.
    :param later: The nodes that read what the copy writes, or write what it reads.
    """
    if not writers and not later:
        return
    after_libnode = sdutils.find_downstream_nodes(libnode, state)
    for writer in writers:
        # Another copy out of the same source, emitted ahead of this one, keeps landing first.
        if (
            isinstance(writer, CopyLibraryNode)
            and writer not in after_libnode
            and any(e.src is source for e in state.in_edges(writer))
        ):
            state.add_order(writer, libnode)
    after_source = sdutils.find_downstream_nodes(source, state)
    before_libnode = sdutils.find_upstream_nodes(libnode, state)
    for other in OrderedSet([*writers, *later]):
        if other is libnode or other is source:
            continue
        if other in after_source and other not in before_libnode and other not in after_libnode:
            state.add_order(libnode, other)


@properties.make_properties
@transformation.explicit_cf_compatible
class InsertExplicitCopies(ppl.Pass):
    """Replaces implicit copy patterns with ``CopyLibraryNode`` instances: direct
    ``AccessNode -> AccessNode`` edges (View endpoints included), and stage-in/stage-out through
    chained ``MapEntry``/``MapExit`` (libnode placed inside the map scope).

    A copy edge is a copy made at its source, and passes order accesses by that rule. The lifted copy keeps it by
    empty memlets: it comes before every read and write behind its source that may touch what it writes, and before
    every write there that may touch what it reads. No copy is left implicit because another write competes with it."""

    # Other storages (TensorCore_*, FPGA_*, Snitch_*) use their own codegen ``copy_memory`` hook.
    _STANDARD_STORAGES = (
        CPU_RESIDENT_STORAGES | GPU_RESIDENT_STORAGES | {dtypes.StorageType.Default, dtypes.StorageType.Register}
    )

    def __init__(self, only: Callable[[SDFGState, Any], bool] | None = None):
        """:param only: lift just the direct copy edges this accepts (``(state, edge)``), and no staging copy."""
        super().__init__()
        self._only = only

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.States | ppl.Modifies.Nodes | ppl.Modifies.Edges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self):
        return set()

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Lift every implicit copy in ``sdfg`` (and nested SDFGs) to a ``CopyLibraryNode``.

        :param sdfg: The SDFG to transform, recursively including nested SDFGs.
        :param pipeline_results: Results of previously applied passes (unused).
        :returns: The number of copy nodes inserted, or ``None`` if none.
        """
        count = 0
        # The copies it inserts change no symbol, interstate edge or existing descriptor: the facts hold throughout
        with memoize_facts(sdfg):
            for nsdfg in sdfg.all_sdfgs_recursive():
                self.free_copy_connector_names(nsdfg, connectors=False)
                inserted = 0
                for state in nsdfg.states():
                    inserted += self._replace_direct_copies(state)
                    if self._only is None:
                        inserted += self._replace_map_staging_copies(state)
                if inserted:
                    self.free_copy_connector_names(nsdfg)
                count += inserted
        return count if count > 0 else None

    @classmethod
    def free_copy_connector_names(cls, sdfg: SDFG, connectors: bool = True) -> None:
        """Renames data named like a copy node's connectors, which a connector may not share a name with.

        An expanded and inlined copy leaves its wrapper views behind under those names (``_cpy_in``); those
        transients move in every SDFG, since any later copy-like node beside them would clash. With
        ``connectors``, a non-transient of that name moves too, together with its nested SDFG node's connector:
        only for an SDFG that received copies, since the wrapper of a copy expanded but not inlined binds its
        connectors under exactly these names.
        """
        taken = [
            name
            for name in (CopyLibraryNode.INPUT_CONNECTOR_NAME, CopyLibraryNode.OUTPUT_CONNECTOR_NAME)
            if name in sdfg.arrays and (connectors or sdfg.arrays[name].transient)
        ]
        if not taken:
            return
        renames = {name: sdutils.find_new_name_avoiding_connectors(sdfg, name.lstrip("_")) for name in taken}
        sdfg.replace_dict(renames)
        # A non-transient is also the name of the nested SDFG node's connector, which the parent spells.
        node, parent = sdfg.parent_nsdfg_node, sdfg.parent
        if node is None or parent is None:
            return
        for old, new in renames.items():
            if sdfg.arrays[new].transient:
                continue
            for edge in list(parent.in_edges_by_connector(node, old)):
                edge.dst_conn = new
            for edge in list(parent.out_edges_by_connector(node, old)):
                edge.src_conn = new
            if old in node.in_connectors:
                node.add_in_connector(new, node.in_connectors[old], force=True)
                node.remove_in_connector(old)
            if old in node.out_connectors:
                node.add_out_connector(new, node.out_connectors[old], force=True)
                node.remove_out_connector(old)

    def _replace_direct_copies(self, state: SDFGState) -> int:
        """Replace direct ``AccessNode -> AccessNode`` edges with ``CopyLibraryNode`` instances.

        :param state: The state to scan for direct copy edges (owning SDFG is ``state.sdfg``).
        :returns: The number of copy nodes inserted in ``state``.
        """
        sdfg = state.sdfg
        edges = list(state.edges())
        count = 0
        # The pass adds no access node, so the containers stay where they are
        by_container: dict[str, list[nodes.AccessNode]] | None = None
        for edge in edges:
            if not (isinstance(edge.src, nodes.AccessNode) and isinstance(edge.dst, nodes.AccessNode)):
                continue

            src_node: nodes.AccessNode = edge.src
            dst_node: nodes.AccessNode = edge.dst
            memlet: Memlet = edge.data

            # An ordering edge moves no data
            if memlet.is_empty():
                continue

            if self._only is not None and not self._only(state, edge):
                continue

            # WCR edges aren't copies.
            if memlet.wcr is not None:
                continue

            # A reference-set edge assigns a POINTER; rewriting it would drop the ``set`` connector.
            if edge.dst_conn == "set":
                continue

            src_desc = sdfg.arrays[src_node.data]
            dst_desc = sdfg.arrays[dst_node.data]

            # A view's alias (view-defining) edge references the underlying buffer, not data -- skip.
            if any(
                isinstance(sdfg.arrays[an.data], data.View) and sdutils.get_view_edge(state, an) is edge
                for an in (src_node, dst_node)
            ):
                continue

            if not isinstance(src_desc, (data.Array, data.Scalar)) or not isinstance(
                dst_desc, (data.Array, data.Scalar)
            ):
                continue

            # Custom-target storages are handled by their own codegen, not CopyLibraryNode.
            if src_desc.storage not in self._STANDARD_STORAGES or dst_desc.storage not in self._STANDARD_STORAGES:
                continue

            src_name = src_node.data
            dst_name = dst_node.data

            # The memlet path maps ``data`` to an endpoint; in a self-copy, where both match, ``_is_data_src``
            # decides, exactly as in copy-edge codegen.
            src_subset = memlet.get_src_subset(edge, state)
            dst_subset = memlet.get_dst_subset(edge, state)

            if src_name == dst_name:
                # A self-copy naming one side is an identity: the other side is the same cells, not the whole
                # array (an inlined body's write leaving its scope, ``a[i] -> a``). Cells copied onto themselves
                # move nothing; only the ordering the edge carries remains.
                src_subset = src_subset or dst_subset
                dst_subset = dst_subset or src_subset
                if src_subset is not None and src_subset == dst_subset:
                    state.remove_edge(edge)
                    state.add_nedge(src_node, dst_node, Memlet())
                    continue

            # Derive any side the memlet omitted from the array shape (same-volume, different-shape).
            if src_subset is None:
                src_subset = _derive_matching_dst_subset(dst_subset, src_desc)
            if dst_subset is None:
                dst_subset = _derive_matching_dst_subset(src_subset, dst_desc)

            # A copy of zero elements moves nothing, and plain copy-edge codegen emits nothing for
            # it. Lifting it would put a node in the state that has no work to do.
            if symbolic.equal(src_subset.num_elements(), 0, is_length=False) is True:
                continue

            in_memlet = Memlet(data=src_name, subset=copy.deepcopy(src_subset))
            in_memlet.dynamic = memlet.dynamic
            out_memlet = Memlet(data=dst_name, subset=copy.deepcopy(dst_subset))
            out_memlet.dynamic = memlet.dynamic
            # ``allow_oob`` is the author's waiver of the src/dst volume check (``validation.py``
            # honours it the same way); dropping it here turns a legal copy into an expansion error.
            in_memlet.allow_oob = memlet.allow_oob
            out_memlet.allow_oob = memlet.allow_oob
            # A memlet access policy (e.g. a loop-carried address cursor) describes the side the memlet's data names.
            if not memlet.access_policy.is_default:
                (in_memlet if memlet.data == src_name else out_memlet).access_policy = memlet.access_policy.copy()

            label = f"copy_{src_name}_to_{dst_name}"
            libnode = copy_node(state, label, src_node, src_desc, src_subset, dst_desc, dst_subset)
            libnode.instrument = copy_instrumentation(state)

            state.remove_edge(edge)
            state.add_node(libnode)
            state.add_edge(src_node, None, libnode, CopyLibraryNode.INPUT_CONNECTOR_NAME, in_memlet)
            state.add_edge(libnode, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, dst_node, None, out_memlet)
            _carry_write_ordering(state, dst_node, libnode)
            if by_container is None:
                by_container = nodes_by_container(state)
            read, written = (
                [n for n in by_container[container_behind(state, end)] if n is not src_node and n is not dst_node]
                for end in (src_node, dst_node)
            )
            out_edge = next(state.out_edges_by_connector(libnode, CopyLibraryNode.OUTPUT_CONNECTOR_NAME))
            beside = competing_writes(state, dst_node, out_edge, dst_name, dst_subset)
            order_against_competing_accesses(
                state,
                libnode,
                src_node,
                [runner_of(state, e, reads=False) for e in beside]
                + competing_accesses(state, dst_node, written, dst_subset, reads=False),
                competing_accesses(state, dst_node, written, dst_subset, reads=True)
                + competing_accesses(state, src_node, read, src_subset, reads=False),
            )
            count += 1

        return count

    def _replace_map_staging_copies(self, state: SDFGState) -> int:
        """Lift stage-in / stage-out copies through ``MapEntry`` / ``MapExit`` to ``CopyLibraryNode``.

        The libnode sits inside the map scope; chained MapEntries / MapExits are followed via
        ``memlet_path``.

        :param state: The state to scan (owning SDFG is ``state.sdfg``).
        :returns: Number of libnodes inserted.
        """
        count = 0
        # Stage-ins first: a stage-out alias is only removable once what feeds it is a node, not a scope entry.
        for node in state.nodes():
            if isinstance(node, nodes.MapEntry):
                for edge in list(state.out_edges(node)):
                    if self._lift_staging_edge(state, edge, stage_in=True):
                        count += 1
        for node in state.nodes():
            if isinstance(node, nodes.MapExit):
                for edge in list(state.in_edges(node)):
                    if self._lift_staging_edge(state, edge, stage_in=False):
                        count += 1
        return count

    def _lift_staging_edge(self, state: SDFGState, edge, stage_in: bool) -> bool:
        """Lift one stage-in (``stage_in=True``) or stage-out copy edge to a libnode.

        :returns: True iff the edge was lifted.
        """
        sdfg = state.sdfg
        inner_node = edge.dst if stage_in else edge.src
        if not isinstance(inner_node, nodes.AccessNode) or edge.data.is_empty():
            return False
        # A reference-set edge binds a POINTER rather than moving data; lifting it would drop the
        # ``set`` connector and leave the Reference unbound.
        if edge.dst_conn == "set":
            return False
        inner_desc = sdfg.arrays[inner_node.data]
        # A view is bound by its defining edge, which moves nothing; a copy on its other side is lifted like any other.
        if isinstance(inner_desc, data.View) and sdutils.get_view_edge(state, inner_node) in (edge, None):
            return False
        find_outer = sdutils.find_input_arraynode if stage_in else sdutils.find_output_arraynode
        try:
            outer = find_outer(state, edge)
        except RuntimeError:
            return False
        # One container through the scope with one subset moves nothing: drop the renaming node. A stage-in one that
        # cannot be dropped stays implicit (both code generators emit nothing for it, ``hands_on_unchanged``); a
        # stage-out one keeps an identity copy whose far side is the same slice, not the whole array
        identity = inner_node.data == outer.data and edge.data.other_subset is None
        if identity and stage_in:
            drop_scope_alias(state, edge, inner_node)
            return False
        if identity and drop_scope_exit_alias(state, edge, inner_node):
            return False
        # A container handed on through the map exit as itself, also when the edge spells the
        # one subset twice (MapFusionVertical's in-place intermediate), moves nothing; both code generators emit
        # nothing for it (``hands_on_unchanged``), a lifted copy would copy the slice onto itself in every iteration.
        if (
            not stage_in
            and inner_node.data == outer.data
            and edge.data.wcr is None
            and (edge.data.other_subset is None or edge.data.other_subset == edge.data.subset)
        ):
            return False
        outer_desc = sdfg.arrays[outer.data]
        # A dtype change is fine: the copy node's selector lowers a converting copy to a casting tasklet.
        if outer_desc.storage not in self._STANDARD_STORAGES or inner_desc.storage not in self._STANDARD_STORAGES:
            return False
        # A WCR edge isn't a copy -- it's a reduction (e.g. AccumulateTransient's tile merge back
        # into the real output), and the memcpy expansions store unconditionally, so lifting one
        # turns the accumulate into an overwrite. A host single-element stage-out is the exception:
        # ``Auto`` has nothing but ``Tasklet`` to pick for it, and a tasklet keeps the WCR on its
        # output edge for the generator's own conflict resolution to lower. Left implicit that shape
        # has no explicit spelling at all -- ``cpu.py`` falls back to ``dace::CopyND::Accumulate``.
        if edge.data.wcr is not None:
            liftable = (
                not stage_in
                and not GPU_RESIDENT_STORAGES & {outer_desc.storage, inner_desc.storage}
                and all(
                    sbs is None or sbs.num_elements_exact() == 1 for sbs in (edge.data.subset, edge.data.other_subset)
                )
            )
            if not liftable:
                return False

        outer_memlet = edge.data
        # May be dst-relative (subset in ``other_subset``); resolve via ``get_src/dst_subset``.
        if stage_in:
            outer_subset = outer_memlet.get_src_subset(edge, state) or outer_memlet.subset
        else:
            outer_subset = outer_memlet.get_dst_subset(edge, state) or outer_memlet.subset
        outer_side_memlet = Memlet(data=outer.data, subset=copy.deepcopy(outer_subset))
        outer_side_memlet.dynamic = outer_memlet.dynamic
        outer_side_memlet.wcr = outer_memlet.wcr
        outer_side_memlet.wcr_nonatomic = outer_memlet.wcr_nonatomic
        # When the memlet already names both sides that mapping IS the copy -- deriving from the
        # outer subset instead silently retargets the write.
        if stage_in:
            inner_subset = outer_memlet.get_dst_subset(edge, state)
        else:
            inner_subset = outer_memlet.get_src_subset(edge, state)
        if identity:
            inner_subset = copy.deepcopy(outer_subset)
        elif inner_subset is None or outer_memlet.other_subset is None:
            inner_subset = _derive_matching_dst_subset(outer_subset, inner_desc)
        else:
            inner_subset = copy.deepcopy(inner_subset)
        # One container over one subset on both sides of the scope is the same memory: nothing moves,
        # and a node left for it would still be emitted as a copy onto itself.
        if (
            stage_in
            and outer.data == inner_node.data
            and inner_subset == outer_subset
            and drop_scope_alias(state, edge, inner_node)
        ):
            return False
        inner_memlet = Memlet(data=inner_node.data, subset=inner_subset)
        label = f"copy_{outer.data}_to_{inner_node.data}" if stage_in else f"copy_{inner_node.data}_to_{outer.data}"
        ends = [(outer_desc, outer_subset), (inner_desc, inner_subset)]
        src, dst = ends if stage_in else ends[::-1]
        libnode = copy_node(state, label, inner_node, *src, *dst)
        libnode.instrument = copy_instrumentation(state)
        state.add_node(libnode)
        if stage_in:
            map_node = edge.src
            state.add_edge(map_node, edge.src_conn, libnode, CopyLibraryNode.INPUT_CONNECTOR_NAME, outer_side_memlet)
            state.add_edge(libnode, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, inner_node, None, inner_memlet)
            _carry_write_ordering(state, inner_node, libnode)
            source, written, written_name, written_subset = map_node, inner_node, inner_node.data, inner_subset
            boundary_conn = "IN_" + edge.src_conn[len("OUT_") :]
            boundary_edges = list(state.in_edges_by_connector(map_node, boundary_conn))
        else:
            map_node = edge.dst
            state.add_edge(inner_node, None, libnode, CopyLibraryNode.INPUT_CONNECTOR_NAME, inner_memlet)
            state.add_edge(libnode, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, map_node, edge.dst_conn, outer_side_memlet)
            source, written, written_name, written_subset = inner_node, map_node, outer.data, outer_subset
            boundary_conn = "OUT_" + edge.dst_conn[len("IN_") :]
            boundary_edges = list(state.out_edges_by_connector(map_node, boundary_conn))
        state.remove_edge(edge)
        out_edge = next(state.out_edges_by_connector(libnode, CopyLibraryNode.OUTPUT_CONNECTOR_NAME))
        beside = competing_writes(state, written, out_edge, written_name, written_subset)
        writers = [runner_of(state, e, reads=False) for e in beside]
        order_against_competing_accesses(state, libnode, source, writers, [])

        # The scope-boundary edge on this connector may still carry a memlet whose ``.data``
        # names the inner array, relying on memlet_path continuing through the scope entry/exit
        # straight to inner_node for validation (validation.py resolves src/dst from the full
        # path, not the edge's immediate neighbours). That continuation broke: the libnode now
        # sits between the scope node and inner_node, so the path ends at a non-AccessNode and
        # the boundary edge needs its own outer-relative memlet instead.
        for bedge in boundary_edges:
            if bedge.data.data != outer.data:
                bedge.data = Memlet(data=outer.data, subset=copy.deepcopy(outer_subset))
        return True
