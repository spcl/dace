# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Lift contiguous zero-assignments and element-wise copies out of maps into Memset / Copy library nodes."""

import warnings
from collections.abc import Iterable

from ordered_set import OrderedSet

import dace
from dace import graphlib, properties
from dace.libraries.standard.nodes import copy, fill
from dace.memlet import Memlet
from dace.optionals import required
from dace.sdfg import graph
from dace.sdfg import utils as sdutils
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.state import LoopRegion, is_written
from dace.symbolic import as_expr
from dace.transformation import helpers, transformation
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import loop_analysis


@properties.make_properties
@transformation.explicit_cf_compatible
class AssignmentAndCopyKernelToMemsetAndMemcpy(ppl.Pass):
    """Lift contiguous zero-assignments and element-wise copies out of maps.

    Walks every map in the SDFG, identifies data paths that perform a
    constant-zero write or a direct element-wise copy over a contiguous
    region, and replaces them with the corresponding library node. When a
    map mixes compute paths with pure data-movement paths, the map is
    fissioned first so that the data-movement part can be extracted
    independently.
    """

    overapproximate_first_dimension = properties.Property(
        dtype=bool,
        default=False,
        desc="If True, overapproximate the first dimension as contiguous over its stride-one extent, "
        "even if the map range isn't. Useful when the dimension is known to be contiguous in memory.",
    )
    node_label_whitelist = properties.ListProperty(
        element_type=str,
        default=[],
        allow_none=False,
        desc="If non-empty, only map entries whose label appears in this list "
        "are considered for lifting. An empty list means all maps are eligible.",
    )

    rmid = 0

    def __init__(self, overapproximate_first_dimensions: bool = False, node_label_whitelist: list[str] | None = None):
        self.overapproximate_first_dimension = overapproximate_first_dimensions
        self.node_label_whitelist = node_label_whitelist if node_label_whitelist is not None else []

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def _get_edges_from_path(
        self, state: dace.SDFGState, node_path: list[dace.nodes.Node]
    ) -> list[graph.MultiConnectorEdge[Memlet]]:
        if len(node_path) == 1:
            return []
        edges = []
        for i in range(len(node_path) - 1):
            src = node_path[i]
            dst = node_path[i + 1]
            oes = {oe for oe in state.out_edges(src) if oe.dst == dst}
            if len(oes) != 1:
                # Ambiguous or missing edge between consecutive path nodes.
                return []
            oe = oes.pop()
            edges.append(oe)
        return edges

    @staticmethod
    def _subset_param_order(subset, map_params: list[str]) -> list[str] | None:
        """Per-dimension list of which map parameter the subset uses.

        Dimensions that don't reference any map param drop out. Used to compare
        in- vs. out-subset access orderings, see :meth:`_in_out_subsets_are_pure_copy`.

        :param subset: Memlet subset to inspect.
        :param map_params: Names of the enclosing map's parameters.
        :returns: One map-parameter name per dimension that references exactly one; ``None`` if a dimension mixes
                  several (a flattened index), which has no per-dimension order.
        """
        param_set = set(map_params)
        order = []
        for b, e, _s in subset:
            # Treat a [b, e] dim as using a map param iff exactly one map
            # param appears anywhere in ``b`` or ``e``. Per-iteration accesses
            # encode as (p, p, 1); broadcast slices may encode wider but
            # still reference a single param.
            free = set()
            for expr in (b, e):
                free |= {str(s) for s in dace.symbolic.symlist(expr).keys()} & param_set
            if len(free) > 1:
                return None
            if len(free) == 1:
                order.append(next(iter(free)))
        return order

    def _in_out_subsets_are_pure_copy(self, in_subset, out_subset, map_params: list[str]) -> bool:
        """Reject permutations (e.g. transpose) but accept copies and broadcasts.

        ``_out = _in`` is identical for a copy, a broadcast and a transpose;
        only the first two lower safely to ``cudaMemcpyAsync``. A map
        parameter appearing in both in- and out-subsets must keep the same
        relative order -- transpose swaps it, copy/broadcast preserve it.

        :param in_subset: Subset of the tasklet's input memlet.
        :param out_subset: Subset of the tasklet's output memlet.
        :param map_params: Names of the enclosing map's parameters.
        :returns: True iff the in/out ordering is a copy or broadcast, not a permutation.
        """
        in_order = self._subset_param_order(in_subset, map_params)
        out_order = self._subset_param_order(out_subset, map_params)
        if in_order is None or out_order is None:
            return False
        shared = set(in_order) & set(out_order)
        if not shared:
            return True
        return [p for p in in_order if p in shared] == [p for p in out_order if p in shared]

    def _detect_contiguous_paths(
        self, state: dace.SDFGState, node: dace.nodes.MapEntry, is_memset: bool
    ) -> list[list[graph.MultiConnectorEdge[Memlet]]]:
        """Find ``MapEntry -> tasklet -> MapExit`` data-movement paths under a map.

        Matches a tasklet that is a pure element-wise copy (``is_memset=False``)
        or a constant-zero write (``is_memset=True``).

        :param state: State containing the map.
        :param node: Map entry of the kernel to scan.
        :param is_memset: Match constant-zero writes when True, copies when False.
        :returns: One edge list per matched path; empty if none match.
        """
        if any(s != 1 for (_, _, s) in node.map.range):
            return []

        # Only ``entry -> body node -> exit`` survives the filter below, so those two-hop paths are read
        # off the entry's successors directly, in the order a path enumeration would yield them.
        # Enumerating every simple path of a large map body to find them was this pass's whole cost.
        exit_node = state.exit_node(node)
        path_candidates = [
            self._get_edges_from_path(state, [node, successor, required(exit_node)])
            for successor in OrderedSet(e.dst for e in state.out_edges(node))
            if successor is not exit_node and any(e.dst is exit_node for e in state.out_edges(successor))
        ]

        paths = []
        for path_candidate in path_candidates:
            if len(path_candidate) != 2:
                continue

            tasklet = path_candidate[1].src
            if not isinstance(tasklet, dace.nodes.Tasklet):
                continue

            expected_in_conns = 0 if is_memset else 1
            if len(tasklet.in_connectors) != expected_in_conns or len(tasklet.out_connectors) != 1:
                continue

            # The lift deletes the tasklet and keeps only the map's access nodes, so every edge the
            # tasklet carries BESIDE the two on this path is dropped. Such an extra edge is an empty
            # memlet -- an ORDERING edge sequencing this body node against a sibling in the same map
            # body -- and ``carry_ordering_edges`` re-attaches only the SCOPE nodes' ordering, never a
            # body node's. Refuse rather than lift and silently lose the happens-before: no match, no
            # mutation. Only reachable on a SECOND canonicalize -- the first run's map body has no such
            # sibling ordering yet (npbench cavity_flow, where the sibling edge was also picked up
            # positionally by ``out_edges(tasklet)[0]`` and died as ``NoneType is not iterable`` in the
            # subset arithmetic, an empty memlet carrying no subset).
            if state.degree(tasklet) != 2:
                continue
            # A WCR on the write combines with the old value (``a[i] *= c[i]``), which a copy or memset would drop.
            if path_candidate[-1].data.wcr is not None:
                continue

            oe = next(
                state.out_edges_by_connector(path_candidate[-1].dst, path_candidate[-1].dst_conn.replace("IN_", "OUT_"))
            )
            if not isinstance(oe.dst, dace.nodes.AccessNode) or oe.data.wcr is not None:
                continue

            out_conn = next(iter(tasklet.out_connectors))
            suffix = ";" if tasklet.language == dace.Language.CPP else ""
            if tasklet.language not in (dace.Language.Python, dace.Language.CPP):
                continue

            if is_memset:
                expected_codes = {f"{out_conn} = 0{suffix}", f"{out_conn} = 0.0{suffix}"}
                if tasklet.code.as_string not in expected_codes:
                    continue
                paths.append(path_candidate + [oe])
            else:
                entry_edge = path_candidate[0]
                if entry_edge.dst_conn is None or not entry_edge.src_conn.startswith("OUT_"):
                    continue
                ie = next(state.in_edges_by_connector(entry_edge.src, entry_edge.src_conn.replace("OUT_", "IN_")))
                if not isinstance(ie.src, dace.nodes.AccessNode):
                    continue
                # A same-array copy is a shift / carried dependence, not a pure copy (the same guard
                # _detect_loop_transfer applies to loops). The map reads and writes the one array
                # through a merged passthrough, so propagation over-approximates the map's outer
                # footprint (e.g. read ``[.,0,.]`` + write ``[.,1,.]`` collapse into a single
                # ``[.,0:2,.]`` exit memlet). A Copy libnode carries only the precise per-side
                # subset, so lifting silently shrinks the state's declared write-set and miscompiles.
                if ie.src.data == oe.dst.data:
                    continue
                in_conn = next(iter(tasklet.in_connectors))
                if tasklet.code.as_string != f"{out_conn} = {in_conn}{suffix}":
                    continue
                # Reject permutations (e.g. transpose) -- the tasklet body
                # ``_out = _in`` is identical for copy and transpose, so
                # without this check we'd silently lower a transpose to
                # ``cudaMemcpyAsync``. See ``_in_out_subsets_are_pure_copy``.
                if not self._in_out_subsets_are_pure_copy(
                    path_candidate[0].data.subset, path_candidate[1].data.subset, node.map.params
                ):
                    continue
                paths.append([ie] + path_candidate + [oe])

        return paths

    def _detect_contiguous_memcpy_paths(
        self, state: dace.SDFGState, node: dace.nodes.MapEntry
    ) -> list[list[graph.MultiConnectorEdge[Memlet]]]:
        """Element-wise-copy specialization of :meth:`_detect_contiguous_paths`.

        :param state: State containing the map.
        :param node: Map entry of the kernel to scan.
        :returns: One edge list per matched copy path; empty if none match.
        """
        return self._detect_contiguous_paths(state, node, is_memset=False)

    def _detect_contiguous_memset_paths(
        self, state: dace.SDFGState, node: dace.nodes.MapEntry
    ) -> list[list[graph.MultiConnectorEdge[Memlet]]]:
        """Constant-zero-write specialization of :meth:`_detect_contiguous_paths`.

        :param state: State containing the map.
        :param node: Map entry of the kernel to scan.
        :returns: One edge list per matched memset path; empty if none match.
        """
        return self._detect_contiguous_paths(state, node, is_memset=True)

    def _get_num_tasklets_within_map(self, state: dace.SDFGState, node: dace.nodes.MapEntry) -> int:
        """Count the tasklets nested inside the scope of map ``node``.

        :param state: State containing the map.
        :param node: Map entry whose body is scanned.
        :returns: Number of distinct tasklets between the map entry and its exit.
        """
        assert node in state.nodes(), f"Map entry {node} not in state {state}"
        assert isinstance(node, dace.nodes.MapEntry), f"Node {node} is not a MapEntry"
        assert state.exit_node(node) in state.nodes(), f"Map exit {state.exit_node(node)} not in state {state}"
        n = {
            n
            for n in state.all_nodes_between(node, required(state.exit_node(node)))
            if isinstance(n, dace.nodes.Tasklet)
        }
        return len(n)

    @staticmethod
    def _subst_range(data_range: list, range_list: dict) -> list:
        """Substitute map parameters into ``data_range``, one dimension at a time.

        Each map symbol is replaced by its own ``(begin, end)`` bound, yielding the exact
        dense box the map sweeps. No widening is applied -- this is the substituted subset
        BEFORE any :meth:`_overapprox_first_dimension` extension, so its collapsed volume is
        exactly the set the body wrote (see the exactness guard in
        :meth:`_begin_and_length_from_ranges`).

        :param data_range: ``(begin, end, step)`` per dimension (map-relative).
        :param range_list: map symbol -> ``(begin, end, step)``.
        :returns: the substituted range.
        """
        new_range = []
        for b, e, s in data_range:
            nb, ne, ns = b, e, s
            for p, (b2, e2, s2) in range_list.items():
                nb = nb.subs(p, b2)
                ne = ne.subs(p, e2)
            new_range.append((nb, ne, ns))
        return new_range

    def _overapprox_first_dimension(self, subst_range: list, data_name: str, sdfg: dace.SDFG) -> list | None:
        """Widen the stride-1 axis of a substituted range to the array's full contiguous extent.

        Applies only when ``overapproximate_first_dimension`` is set; otherwise the range is
        returned unchanged. This is a user-opted-in extension for dimensions known to be
        contiguous in memory, distinct from the exactness guard: the widened run is what the
        lifted library node actually transfers, so the contiguity check and the returned copy
        subset use this (widened) range, while the exactness guard uses the un-widened
        substituted range so a correlated / strided index is still rejected.

        :param subst_range: the substituted (non-widened) range.
        :param data_name: array the subset addresses.
        :param sdfg: SDFG owning ``data_name``.
        :returns: the widened range; the input range unchanged when the flag is off; or ``None``
            when the flag is set but the array has no stride-1 axis to widen.
        """
        if not self.overapproximate_first_dimension:
            return subst_range
        arr = sdfg.arrays[data_name]
        stride_one = {(i, d) for i, (d, s) in enumerate(zip(arr.shape, arr.strides)) if s == 1}
        assert len(stride_one) <= 1  # a view inside a nested SDFG can have 0
        if len(stride_one) == 0:
            return None
        dim_offset, extent = stride_one.pop()
        widened = list(subst_range)
        widened[dim_offset] = (0, extent - 1, 1)
        return widened

    @staticmethod
    def _reject_if_not_contiguous(new_range: list, data_name: str, sdfg: dace.SDFG, *, is_input: bool) -> bool:
        """Warn and return ``False`` when ``new_range`` is non-contiguous in its array.

        :param new_range: the rewritten subset range.
        :param data_name: array the range addresses.
        :param sdfg: SDFG owning ``data_name``.
        :param is_input: selects the input vs output warning message.
        :returns: ``True`` iff the subset is contiguous (safe to lower).
        """
        if dace.subsets.Range(new_range).is_contiguous_subset(sdfg.arrays[data_name]):
            return True
        if is_input:
            warnings.warn(f"Input array {data_name} is not contiguous, cannot remove memcpy/memset.", UserWarning)
        else:
            warnings.warn(
                f"Output array {data_name} subset {new_range} is not contiguous, cannot remove memcpy/memset.",
                UserWarning,
            )
        return False

    @staticmethod
    def _collapsed_length(new_range: list) -> dace.symbolic.SymExpr:
        """Product of per-dimension lengths of a (contiguous) subset range."""
        total = dace.symbolic.SymExpr(1)
        for b, e, s in new_range:
            total *= (e + 1) - b
        return total

    def _get_write_begin_and_length(
        self, state: dace.SDFGState, map_entry: dace.nodes.MapEntry, tasklet: dace.nodes.Tasklet
    ) -> tuple[list | None, list | None, dace.symbolic.SymExpr | None]:
        range_list = {
            dace.symbolic.symbol(p): (b, e, s) for (p, (b, e, s)) in zip(map_entry.map.params, map_entry.map.range)
        }
        in_edge = state.in_edges(tasklet)[0]
        out_edge = state.out_edges(tasklet)[0]
        in_subset = in_edge.data.subset if in_edge.data.data is not None else None

        return self._begin_and_length_from_ranges(
            state.sdfg, range_list, in_subset, in_edge.data.data, out_edge.data.subset, out_edge.data.data
        )

    def _begin_and_length_from_ranges(
        self,
        sdfg: dace.SDFG,
        range_list: dict,
        in_subset,
        in_data: str | None,
        out_subset,
        out_data: str | None,
        per_iteration=1,
    ) -> tuple[list | None, list | None, dace.symbolic.SymExpr | None]:
        """Substitute ``range_list`` into the in/out subsets, reject non-contiguous or
        length-mismatched transfers, and return the source begin range, destination begin
        range, and collapsed transfer length. Shared by the map and loop lift paths;
        ``in_subset`` / ``in_data`` are ``None`` for a memset (no source).

        :param sdfg: SDFG owning the addressed arrays.
        :param range_list: iterator symbol -> ``(begin, end, step)`` to substitute.
        :param in_subset: source memlet subset, or ``None`` for a memset.
        :param in_data: source array name, or ``None`` for a memset.
        :param out_subset: destination memlet subset.
        :param out_data: destination array name.
        :param per_iteration: elements the body writes per iteration (one for a tasklet).
        :returns: ``(begin_subset, exit_subset, copy_length)`` or all-``None`` on bail.
        """
        has_in = in_data is not None
        # A strided sweep or subset is no single contiguous run: no memcpy/memset describes it.
        strides = [s for (_, _, s) in range_list.values()]
        for subset in (in_subset, out_subset):
            if subset is not None:
                strides.extend(s for (_, _, s) in subset)
        if range_list and any(s != 1 for s in strides):
            return None, None, None

        # Substitute first (the exact box the map sweeps), then optionally widen the stride-1 axis.
        # The exactness guard below compares the un-widened ``subst_out`` volume against the trip
        # count; the widened ``new_out`` is what the lifted node actually transfers.
        subst_out = self._subst_range([(b, e, s) for (b, e, s) in out_subset], range_list)
        new_out = self._overapprox_first_dimension(subst_out, out_data, sdfg)
        if new_out is None:
            return None, None, None
        new_in = []
        if has_in:
            subst_in = self._subst_range([(b, e, s) for (b, e, s) in in_subset], range_list)
            new_in = self._overapprox_first_dimension(subst_in, in_data, sdfg)
            if new_in is None:
                return None, None, None

        if has_in and not self._reject_if_not_contiguous(new_in, in_data, sdfg, is_input=True):
            return None, None, None
        if out_data is not None and not self._reject_if_not_contiguous(new_out, out_data, sdfg, is_input=False):
            return None, None, None

        out_length_collapsed = self._collapsed_length(new_out)
        # Reject when the inner access spans a non-unit-stride dimension.
        if has_in and self._collapsed_length(new_in) != out_length_collapsed:
            return None, None, None

        # EXACTNESS guard: the lifted contiguous transfer must cover EXACTLY the set the loop / map
        # wrote -- its collapsed element count must equal the total trip count (the body writes one
        # contiguous element per iteration). A correlated multi-dim index (``A[i, i]``) or a non-unit
        # coefficient (``A[2*i]``) substitutes each dimension independently into a dense box / range
        # STRICTLY LARGER than the swept set (both endpoints widen to the axis extent), so a memcpy /
        # memset would touch elements the loop never wrote -- silently zeroing / copying the whole
        # array. Refuse: the loop stays a loop (and ``LoopToMap`` parallelizes it as a map of element
        # assignments -- the correct lowering for a non-contiguous / strided write), never a Copy /
        # Memset library node. The ``has_in`` cross-check above does NOT catch this: for a copy both
        # subsets widen identically, so their collapsed lengths still match (both wrong).
        #
        # Measure the guard on the UN-WIDENED ``subst_out`` volume, not ``out_length_collapsed``:
        # ``overapproximate_first_dimension`` is a separate, user-opted-in extension of a genuine
        # 1:1-per-iteration write to its full contiguous extent (sound by the flag's contract). If we
        # measured the widened volume the guard would spuriously reject every overapproximated
        # sub-range copy; measuring the substituted volume still rejects ``A[i, i]`` / ``A[2*i]``,
        # whose substituted box is already strictly larger than the trip count before any widening.
        trip_count = dace.symbolic.SymExpr(per_iteration)
        for b2, e2, _s2 in range_list.values():
            trip_count *= (e2 + 1) - b2
        if dace.symbolic.simplify(self._collapsed_length(subst_out) - trip_count) != 0:
            return None, None, None

        return new_in, new_out, out_length_collapsed

    def _hoist_dynamic_inputs_to_symbols(
        self, state: dace.SDFGState, map_entry: dace.nodes.MapEntry, used_symbols: set[str]
    ) -> bool:
        """Promote dynamic map-input connectors referenced by ``used_symbols`` to in-scope symbols.

        A dynamic map input binds a scalar value to a connector that the map range -- and thus the
        lifted library node's subset -- references as a symbol. Once the map is removed that binding is
        gone, so the scalar is read into the same-named symbol on a state inserted before ``state``; the
        lifted subset already uses the connector name, so no subset rewrite is needed.

        Hoisting is sound only when the source scalar is not written within ``state`` (otherwise the
        hoisted read would observe a stale value). When it is, the caller falls back to nesting the map
        in its own SDFG, where the scalar arrives as a read-only input.

        :param state: The state containing the map.
        :param map_entry: The map entry whose dynamic inputs are promoted.
        :param used_symbols: Symbol names referenced by the lifted subset.
        :returns: True if every referenced dynamic input was promoted; False if any source scalar is
            written in ``state`` (the caller must nest instead).
        """
        dynamic_edges = [e for e in sdutils.dynamic_map_inputs(state, map_entry) if e.dst_conn in used_symbols]
        if not dynamic_edges:
            return True

        sdfg = state.sdfg
        written = state.read_and_write_sets()[1]
        if any(not isinstance(e.src, dace.nodes.AccessNode) or e.src.data in written for e in dynamic_edges):
            return False

        # A connector shadowing a data descriptor cannot become an SDFG symbol -- nest instead.
        if any(e.dst_conn in sdfg.arrays for e in dynamic_edges):
            return False

        assignments = {}
        for e in dynamic_edges:
            desc = sdfg.arrays[e.src.data]
            # A Scalar is passed by value (referenced bare, like the frontend's own
            # range-bound assignments); an Array is indexed by the edge's subset.
            assignments[e.dst_conn] = (
                e.src.data if isinstance(desc, dace.data.Scalar) else f"{e.src.data}[{e.data.subset}]"
            )
        state.parent_graph.add_state_before(state, assignments=assignments)
        for e in dynamic_edges:
            state.remove_edge(e)
            if e.dst_conn in map_entry.in_connectors:
                map_entry.remove_in_connector(e.dst_conn)
        # Declared once the map no longer binds them as connectors
        for e in dynamic_edges:
            if e.dst_conn not in sdfg.symbols:
                sdfg.add_symbol(e.dst_conn, sdfg.arrays[e.src.data].dtype)
        return True

    @staticmethod
    def _passthrough_is_shared(state: dace.SDFGState, scope: dace.nodes.Node, conn: str) -> bool:
        """Whether the ``IN_x`` / ``OUT_x`` pair ``conn`` belongs to carries more than one edge.

        The two sides of a passthrough are one channel, and which of them fans out depends on the
        scope node: a map ENTRY has one producer on ``IN_x`` and one consumer edge per reader on
        ``OUT_x``, a map EXIT the other way round. Lifting a path out of a shared channel would tear
        out the edges the other paths still use, so both sides decide.

        :param state: The state containing ``scope``.
        :param scope: The map entry or exit owning the connector.
        :param conn: Either half of the pair, ``IN_x`` or ``OUT_x``.
        :returns: True iff either side carries more than one edge.
        """
        suffix = conn[len("IN_") :] if conn.startswith("IN_") else conn[len("OUT_") :]
        in_edges = list(state.in_edges_by_connector(scope, "IN_" + suffix))
        out_edges = list(state.out_edges_by_connector(scope, "OUT_" + suffix))
        return len(in_edges) > 1 or len(out_edges) > 1

    @staticmethod
    def _subset_symbols(*subsets: list | None) -> set[str]:
        """Collect free-symbol names referenced by one or more ``(begin, end, step)`` range lists."""
        used = set()
        for subset in subsets:
            if subset:
                used |= {str(s) for s in dace.subsets.Range(subset).free_symbols}
        return used

    @staticmethod
    def _needs_nesting_for_dynamic_inputs(state: dace.SDFGState, map_entry: dace.nodes.MapEntry) -> bool:
        """Whether ``map_entry`` has a dynamic-range bound whose source scalar is written in ``state``.

        Such a bound cannot be hoisted to a preceding-state symbol assignment (the read would be
        stale); the map must first be nested in its own SDFG, where the scalar becomes a read-only
        input.

        :param state: The state containing the map.
        :param map_entry: The map entry to inspect.
        :returns: True if a dynamic input's source scalar is written in ``state``.
        """
        dynamic_edges = sdutils.dynamic_map_inputs(state, map_entry)
        if not dynamic_edges:
            return False
        written = state.read_and_write_sets()[1]
        return any(not isinstance(e.src, dace.nodes.AccessNode) or e.src.data in written for e in dynamic_edges)

    def _lift_preconditions_ok(
        self,
        state: dace.SDFGState,
        map_entry: dace.nodes.MapEntry,
        *,
        kind: str,
        passthrough_conns: list,
        libnode_conn_names: set[str],
        begin_subset: list | None,
        exit_subset: list,
        copy_length: dace.symbolic.SymExpr,
        verbose: bool,
    ) -> bool:
        """Shared skip-checks run before lifting a memcpy / memset path to a library node.

        In order: reject single-element transfers; reject when a passthrough connector is shared with
        other tasklets (lifting would sever their data path); reject when the new library node's
        connector names collide with parent-SDFG array names; finally promote any dynamic-range bound
        to an in-scope symbol (returning False when that requires the nested-SDFG fallback instead).

        :param state: The state containing the map.
        :param map_entry: The map entry being lifted.
        :param kind: ``'memcpy'`` or ``'memset'`` -- used only in warning text.
        :param passthrough_conns: ``(connector, scope_node)`` pairs whose sharing blocks the lift.
        :param libnode_conn_names: connector names the new library node publishes.
        :param begin_subset: source-side range, or ``None`` for memset.
        :param exit_subset: destination-side range.
        :param copy_length: collapsed transfer length.
        :param verbose: emit a warning on each skip.
        :returns: True iff the lift may proceed.
        """
        if self._is_single_element_copy(copy_length):
            return False

        for conn, scope in passthrough_conns:
            # A passthrough is one connector PAIR and EITHER side can fan out, so both are checked.
            # Counting only the in-edges reads the wrong side of a map ENTRY: its ``IN_x`` holds the
            # single producer edge while ``OUT_x`` carries one edge per reader of that array inside
            # the scope. An entry connector feeding a copy tasklet and a compute tasklet therefore
            # looked unshared, the lift tore out the shared outer read edge along with the connector
            # pair, and the compute tasklet was left on a connector its map no longer had --
            # "Memlet ... coming from nonexistent connector OUT_1" out of validate().
            if conn is not None and self._passthrough_is_shared(state, scope, conn):
                if verbose:
                    warnings.warn(
                        f"Skipping {kind} lift in map {map_entry.map.label}: passthrough connector ``{conn}`` "
                        f"is shared with other tasklets -- lifting would break their data paths.",
                        UserWarning,
                    )
                return False

        clashes = libnode_conn_names & set(state.sdfg.arrays)
        if clashes:
            if verbose:
                warnings.warn(
                    f"Skipping {kind} lift in map {map_entry.map.label}: parent SDFG already has arrays "
                    f"{clashes} which would clash with the new library node's connectors.",
                    UserWarning,
                )
            return False

        if not self._hoist_dynamic_inputs_to_symbols(state, map_entry, self._subset_symbols(begin_subset, exit_subset)):
            if verbose:
                warnings.warn(
                    f"Skipping {kind} lift in map {map_entry.map.label}: a dynamic range cannot be hoisted "
                    f"to a symbol (source scalar written in this state, or connector shadows a data "
                    f"descriptor); nesting fallback required.",
                    UserWarning,
                )
            return False

        return True

    def remove_memcpy_from_kernel(self, state: dace.SDFGState, node: dace.nodes.MapEntry, verbose: bool = True) -> int:
        """Lift every pure element-wise-copy path under map ``node`` to a ``CopyLibraryNode``.

        :param state: State containing the map.
        :param node: Map entry of the kernel to scan.
        :param verbose: Emit warnings for skipped lift opportunities.
        :returns: Number of paths lifted.
        """
        return self._lift_paths(state, node, is_memset=False, verbose=verbose)

    def remove_memset_from_kernel(self, state: dace.SDFGState, node: dace.nodes.MapEntry, verbose: bool = True) -> int:
        """Lift every constant-zero-write path under map ``node`` to a ``FillLibraryNode``.

        :param state: State containing the map.
        :param node: Map entry of the kernel to scan.
        :param verbose: Emit warnings for skipped lift opportunities.
        :returns: Number of paths lifted.
        """
        return self._lift_paths(state, node, is_memset=True, verbose=verbose)

    def nested_map_chain(
        self, state: dace.SDFGState, node: dace.nodes.MapEntry
    ) -> tuple[list[dace.nodes.MapEntry], list[dace.nodes.MapExit], list[dace.nodes.Tasklet]] | None:
        """Return a root-owned perfect nest whose complete body consists of tasklets."""
        if state.entry_node(node) is not None:
            return None
        entries = [node]
        exits = [required(state.exit_node(node))]
        while True:
            outer = entries[-1]
            outer_exit = exits[-1]
            successors = list(OrderedSet(edge.dst for edge in state.out_edges(outer)))
            if len(successors) != 1 or not isinstance(successors[0], dace.nodes.MapEntry):
                break
            inner = successors[0]
            inner_exit = required(state.exit_node(inner))
            if any(
                edge.src is not outer
                and not (
                    isinstance(edge.src, dace.nodes.AccessNode)
                    and edge.dst_conn is not None
                    and not edge.dst_conn.startswith("IN_")
                )
                for edge in state.in_edges(inner)
            ):
                return None
            if any(edge.dst is not outer_exit for edge in state.out_edges(inner_exit)):
                return None
            if any(edge.src is not inner_exit for edge in state.in_edges(outer_exit)):
                return None
            outer_params = {param for entry in entries for param in entry.map.params}
            range_expressions = [expr for bounds in inner.map.range for expr in bounds]
            if outer_params & dace.symbolic.symlist(range_expressions).keys():
                return None
            for edge in state.in_edges(inner):
                if edge.dst_conn is None or edge.dst_conn.startswith("IN_") or edge.data.subset is None:
                    continue
                subset_expressions = [expr for bounds in edge.data.subset for expr in bounds]
                if outer_params & dace.symbolic.symlist(subset_expressions).keys():
                    return None
            entries.append(inner)
            exits.append(inner_exit)

        if len(entries) == 1:
            return None
        scopes = OrderedSet([*entries, *exits])
        body = list(state.all_nodes_between(node, exits[0]))
        tasklets = [item for item in body if item not in scopes]
        if not tasklets or any(not isinstance(item, dace.nodes.Tasklet) for item in tasklets):
            return None
        direct = OrderedSet(edge.dst for edge in state.out_edges(entries[-1]))
        if any(tasklet not in direct for tasklet in tasklets):
            return None
        return entries, exits, tasklets

    def lift_nested_paths(self, state: dace.SDFGState, node: dace.nodes.MapEntry, *, is_memset: bool) -> int:
        """Lift a complete nested transfer without first collapsing its CPU maps."""
        chain = self.nested_map_chain(state, node)
        if chain is None:
            return 0
        entries, exits, tasklets = chain
        map_params = [param for entry in entries for param in entry.map.params]
        if len(map_params) != len(OrderedSet(map_params)):
            return 0
        libnode_cls = fill.FillLibraryNode if is_memset else copy.CopyLibraryNode
        connector_names = {libnode_cls.OUTPUT_CONNECTOR_NAME}
        if not is_memset:
            connector_names.add(libnode_cls.INPUT_CONNECTOR_NAME)
        if connector_names & set(state.sdfg.arrays):
            return 0

        prepared = []
        destinations: OrderedSet[str] = OrderedSet()
        for tasklet in tasklets:
            expected_inputs = 0 if is_memset else 1
            if len(tasklet.in_connectors) != expected_inputs or len(tasklet.out_connectors) != 1:
                return 0
            if state.degree(tasklet) != 2 or tasklet.language not in (dace.Language.Python, dace.Language.CPP):
                return 0
            in_edges = state.in_edges(tasklet)
            out_edges = state.out_edges(tasklet)
            if len(in_edges) != 1 or len(out_edges) != 1:
                return 0
            in_edge, out_edge = in_edges[0], out_edges[0]
            if in_edge.src is not entries[-1] or out_edge.dst is not exits[-1]:
                return 0
            out_path = state.memlet_path(out_edge)
            if [edge.src for edge in out_path] != [tasklet, *reversed(exits)]:
                return 0
            destination = out_path[-1].dst
            if not isinstance(destination, dace.nodes.AccessNode) or destination.data in destinations:
                return 0
            source = None
            in_path = []
            if not is_memset:
                in_path = state.memlet_path(in_edge)
                source = in_path[0].src
                if not isinstance(source, dace.nodes.AccessNode):
                    return 0
                if [edge.dst for edge in in_path] != [*entries, tasklet] or source.data == destination.data:
                    return 0
            if any(edge.data.wcr is not None for edge in [*in_path, *out_path]):
                return 0
            for edge in [*in_path, *out_path]:
                for scope, connector in ((edge.src, edge.src_conn), (edge.dst, edge.dst_conn)):
                    if not isinstance(scope, (dace.nodes.MapEntry, dace.nodes.MapExit)) or connector is None:
                        continue
                    if connector.startswith(("IN_", "OUT_")) and self._passthrough_is_shared(state, scope, connector):
                        return 0

            suffix = ";" if tasklet.language == dace.Language.CPP else ""
            output_connector = next(iter(tasklet.out_connectors))
            if is_memset:
                expected_codes = {f"{output_connector} = 0{suffix}", f"{output_connector} = 0.0{suffix}"}
                if tasklet.code.as_string not in expected_codes:
                    return 0
            else:
                input_connector = next(iter(tasklet.in_connectors))
                if tasklet.code.as_string != f"{output_connector} = {input_connector}{suffix}":
                    return 0
                if not self._in_out_subsets_are_pure_copy(in_edge.data.subset, out_edge.data.subset, map_params):
                    return 0
                source_desc = state.sdfg.arrays[source.data]
                destination_desc = state.sdfg.arrays[destination.data]
                if source_desc.dtype != destination_desc.dtype or source_desc.storage != destination_desc.storage:
                    return 0

            subsets = [out_edge.data.subset] if is_memset else [in_edge.data.subset, out_edge.data.subset]
            expressions = [expr for subset in subsets for bounds in subset for expr in bounds]
            parameter_symbols = dace.symbolic.symlist(expressions)
            ranges = {}
            for entry in entries:
                for param, bounds in zip(entry.map.params, entry.map.range):
                    if param not in parameter_symbols:
                        return 0
                    ranges[parameter_symbols[param]] = bounds
            in_data = None if is_memset else in_edge.data.data
            in_subset = None if is_memset else in_edge.data.subset
            begin, end, length = self._begin_and_length_from_ranges(
                state.sdfg, ranges, in_subset, in_data, out_edge.data.subset, out_edge.data.data
            )
            if length is None or self._is_single_element_copy(length):
                return 0
            if any(
                other.data == destination.data and other is not destination and is_written(state, other)
                for other in state.data_nodes()
            ):
                return 0
            destinations.add(destination.data)
            prepared.append((source, destination, begin, end, in_path, out_path))

        if not is_memset and any(record[0].data in destinations for record in prepared):
            return 0
        used_symbols = self._subset_symbols(
            *[subset for record in prepared for subset in (record[2], record[3]) if subset is not None]
        )
        dynamic_edges = {
            entry: [edge for edge in sdutils.dynamic_map_inputs(state, entry) if edge.dst_conn in used_symbols]
            for entry in entries
        }
        if any(dynamic_edges.values()):
            written = state.read_and_write_sets()[1]
            for edges in dynamic_edges.values():
                if any(
                    not isinstance(edge.src, dace.nodes.AccessNode)
                    or edge.src.data in written
                    or edge.dst_conn in state.sdfg.arrays
                    for edge in edges
                ):
                    return 0

        joined_edges = OrderedSet()
        for outer, inner in zip(entries, entries[1:]):
            joined_edges.update(state.out_edges(outer))
        joined_edges.update(state.out_edges(entries[-1]))
        for entry in entries:
            if dynamic_edges[entry]:
                assert self._hoist_dynamic_inputs_to_symbols(state, entry, used_symbols)
        for source, destination, begin, end, in_path, out_path in prepared:
            if is_memset:
                libnode = libnode_cls(name=f"memsetLib_{destination.data}_{self.rmid}")
            else:
                libnode = libnode_cls(name=f"copyLib_{source.data}_{destination.data}_{self.rmid}")
            state.add_node(libnode)
            if not is_memset:
                state.add_edge(
                    source,
                    None,
                    libnode,
                    libnode_cls.INPUT_CONNECTOR_NAME,
                    Memlet(subset=dace.subsets.Range(begin), data=source.data),
                )
            state.add_edge(
                libnode,
                libnode_cls.OUTPUT_CONNECTOR_NAME,
                destination,
                None,
                Memlet(subset=dace.subsets.Range(end), data=destination.data),
            )
            self.carry_ordering_edges(state, entries[0], exits[0], libnode)
            joined_edges.update(in_path)
            joined_edges.update(out_path)
            self.rmid += 1
        self.rm_edges(state, joined_edges)
        return len(prepared)

    def _lift_paths(self, state: dace.SDFGState, node: dace.nodes.MapEntry, *, is_memset: bool, verbose: bool) -> int:
        """Lift every detected pure-copy / constant-zero path under map ``node`` to a library node.

        Both flavours share one skeleton: detect the contiguous
        ``MapEntry -> tasklet -> MapExit -> AccessNode`` paths, validate each via
        :meth:`_lift_preconditions_ok`, and replace it with a ``CopyLibraryNode``
        (memcpy) or ``FillLibraryNode`` (memset). A memcpy additionally carries
        a source AccessNode + input edge and requires matching src/dst dtype and
        storage; a memset writes a constant and has neither.

        :param state: State containing the map.
        :param node: Map entry of the kernel to scan.
        :param is_memset: Lift constant-zero writes when True, element-wise copies when False.
        :param verbose: Emit warnings for skipped lift opportunities.
        :returns: Number of paths lifted.
        """
        lifted_nested = self.lift_nested_paths(state, node, is_memset=is_memset)
        if lifted_nested:
            return lifted_nested
        if is_memset:
            paths = self._detect_contiguous_memset_paths(state, node)
            libnode_cls, kind = fill.FillLibraryNode, "memset"
            libnode_conn_names = {libnode_cls.OUTPUT_CONNECTOR_NAME}
        else:
            paths = self._detect_contiguous_memcpy_paths(state, node)
            libnode_cls, kind = copy.CopyLibraryNode, "memcpy"
            libnode_conn_names = {libnode_cls.INPUT_CONNECTOR_NAME, libnode_cls.OUTPUT_CONNECTOR_NAME}

        joined_edges = OrderedSet()
        rmed_count = 0
        for path in paths:
            # Read the common tail from the exit side: ``tasklet -> MapExit -> AccessNode``.
            # A memcpy path additionally prepends ``source AccessNode -> MapEntry`` at ``path[0]``.
            tasklet = path[-2].src
            map_exit = path[-2].dst
            dst_access_node = path[-1].dst
            src_access_node = None if is_memset else path[0].src

            present = [node, tasklet, map_exit, dst_access_node] + ([] if is_memset else [src_access_node])
            if any(n not in state.nodes() for n in present):
                warnings.warn(
                    f"Skipping {kind} removal: map {node.map.label} or its tasklet/exit is no longer in state.",
                    UserWarning,
                )
                continue

            # The lifted node is an INDEPENDENT library node with no map ordering. Another writer of the
            # destination array is safe only when the ordering the lift keeps places it before this write:
            # through the kept destination access node (this write first), or through an ordering edge into
            # the map entry -- or the copy's kept source access node -- that the lift carries to the library
            # node. Any other same-array writer (e.g. bicg's WCR accumulate the original map ordered by node
            # tiebreak, or an edge into the map exit or destination access node the lift drops) would be
            # free to move across the lifted memset/memcpy.
            incoming = [e.src for e in state.in_edges(node) if e.data.is_empty()]
            if not is_memset and src_access_node is not None:
                incoming.append(src_access_node)
            if any(
                other.data == dst_access_node.data
                and other is not dst_access_node
                and is_written(state, other)
                and not graphlib.has_path(state.nx, dst_access_node, other)
                and not any(other is pred or graphlib.has_path(state.nx, other, pred) for pred in incoming)
                for other in state.data_nodes()
            ):
                if verbose:
                    warnings.warn(
                        f"Skipping {kind} removal: destination array {dst_access_node.data!r} has another "
                        "writer in the state; lifting would lose write ordering.",
                        UserWarning,
                    )
                continue

            # A memcpy lowers to a byte copy, so source and destination must agree on dtype and storage.
            if not is_memset:
                src_desc = state.sdfg.arrays[required(src_access_node).data]
                dst_desc = state.sdfg.arrays[dst_access_node.data]
                if src_desc.dtype != dst_desc.dtype:
                    if verbose:
                        warnings.warn(
                            f"Skipping memcpy removal: dtype mismatch ({src_desc.dtype} != {dst_desc.dtype}).",
                            UserWarning,
                        )
                    continue
                if src_desc.storage != dst_desc.storage:
                    if verbose:
                        warnings.warn(
                            f"Skipping memcpy removal: storage mismatch ({src_desc.storage} != {dst_desc.storage}).",
                            UserWarning,
                        )
                    continue

            # Must run before the path is torn down: needs the tasklet's edges. A bail returns all-None.
            begin_subset, exit_subset, copy_length = self._get_write_begin_and_length(state, node, tasklet)
            if copy_length is None:
                if is_memset and verbose:
                    warnings.warn(
                        f"Skipping memset removal in map {node.map.label}: subset or copy length "
                        "could not be determined or is non-contiguous.",
                        UserWarning,
                    )
                continue

            # The exit-side IN_X passthrough (destination data) -- and, for memcpy, the entry-side
            # IN_X (source data) -- block the lift if shared with other tasklets.
            passthrough_conns = [(path[-2].dst_conn, map_exit)]
            if not is_memset:
                passthrough_conns.append((path[0].dst_conn, node))
            if not self._lift_preconditions_ok(
                state,
                node,
                kind=kind,
                passthrough_conns=passthrough_conns,
                libnode_conn_names=libnode_conn_names,
                begin_subset=begin_subset,
                exit_subset=exit_subset,
                copy_length=copy_length,
                verbose=verbose,
            ):
                continue

            if is_memset:
                libnode = libnode_cls(name=f"memsetLib_{dst_access_node.data}_{self.rmid}")
                state.add_node(libnode)
                state.add_edge(
                    libnode,
                    libnode_cls.OUTPUT_CONNECTOR_NAME,
                    dst_access_node,
                    None,
                    dace.memlet.Memlet(subset=dace.subsets.Range(exit_subset), data=dst_access_node.data),
                )
            else:
                libnode = libnode_cls(
                    name=f"copyLib_{required(src_access_node).data}_{dst_access_node.data}_{self.rmid}"
                )
                state.add_node(libnode)
                state.add_edge(
                    src_access_node,
                    None,
                    libnode,
                    libnode_cls.INPUT_CONNECTOR_NAME,
                    dace.memlet.Memlet(subset=dace.subsets.Range(begin_subset), data=required(src_access_node).data),
                )
                state.add_edge(
                    libnode,
                    libnode_cls.OUTPUT_CONNECTOR_NAME,
                    dst_access_node,
                    None,
                    dace.memlet.Memlet(subset=dace.subsets.Range(exit_subset), data=dst_access_node.data),
                )
            # The map entry/exit are about to be torn down: their data preds/succs are the reused
            # src/dst access nodes (which keep their dependencies), but any pure happens-before
            # (empty-memlet) edges those scope nodes carried are ordering that would otherwise be
            # lost. Re-attach them to the free-floating libnode so it keeps the map's ordering.
            self.carry_ordering_edges(state, node, map_exit, libnode)
            self.rmid += 1
            rmed_count += 1
            joined_edges.update(path)

        self.rm_edges(state, joined_edges)
        # The torn-down edges also ordered the rest of the map against those access nodes
        if node in state.nodes():
            map_exit = state.exit_node(node)
            for edge in joined_edges:
                if edge.dst is node:
                    state.add_nedge(edge.src, node, Memlet())
                elif edge.src is map_exit:
                    state.add_nedge(map_exit, edge.dst, Memlet())
        return rmed_count

    def _has_passthrough_connectors(self, n: dace.nodes.Node) -> bool:
        """Whether ``n`` carries scope-passthrough connectors.

        :param n: Node to inspect (typically a map entry/exit).
        :returns: True if any connector is an ``IN_`` / ``OUT_`` passthrough pair.
        """
        in_conns = n.in_connectors
        out_conns = n.out_connectors

        has_passtrough = any(c.startswith("IN_") for c in in_conns)
        has_passtrough |= any(c.startswith("OUT_") for c in out_conns)

        return has_passtrough

    @staticmethod
    def carry_ordering_edges(
        state: dace.SDFGState, map_entry: dace.nodes.MapEntry, map_exit: dace.nodes.MapExit, libnode: dace.nodes.Node
    ):
        """Re-attach the map's pure happens-before (empty-memlet) ordering to the lifted libnode.

        The lift reuses the src/dst access nodes, so data dependencies survive teardown. Any
        empty-memlet dep edges the map entry/exit carried to/from other nodes are ordering with no
        data path, so they must be carried explicitly: a predecessor sequenced before the map
        becomes ``pred -> libnode``, a successor sequenced after it ``libnode -> succ``.

        :param state: State containing the map and the new libnode.
        :param map_entry: The map entry whose empty-memlet predecessors are carried.
        :param map_exit: The map exit whose empty-memlet successors are carried.
        :param libnode: The lifted library node to re-attach the ordering to.
        """
        for e in state.in_edges(map_entry):
            if e.data.is_empty() and e.src is not libnode:
                state.add_edge(e.src, None, libnode, None, Memlet())
        for e in state.out_edges(map_exit):
            if e.data.is_empty() and e.dst is not libnode:
                state.add_edge(libnode, None, e.dst, None, Memlet())

    def rm_edges(self, state: dace.SDFGState, edges: Iterable[graph.Edge[Memlet]]):
        edges = list(edges)
        if not edges:
            return  # nothing torn down; the orphan sweep runs once per state in apply_pass
        nodes_to_check = OrderedSet()
        for i, e in enumerate(edges):
            assert state.contains_edge(e), f"{e} not in {state.edges()}"
            state.remove_edge(e)
            if e.src_conn is not None:
                e.src.remove_out_connector(e.src_conn)
            if e.dst_conn is not None:
                e.dst.remove_in_connector(e.dst_conn)
            nodes_to_check.add(e.src)
            nodes_to_check.add(e.dst)

        for n in nodes_to_check:
            if isinstance(n, dace.nodes.MapEntry):
                # If it has passthrough connectors then data is left,
                # Otherwise only dynamic connectors and we should remove them
                if (not self._has_passthrough_connectors(n)) and state.out_degree(n) == 0:
                    state.remove_node(n)
            if isinstance(n, dace.nodes.MapExit):
                if not self._has_passthrough_connectors(n) and state.in_degree(n) == 0:
                    state.remove_node(n)

        self.remove_orphans(state)

    @staticmethod
    def remove_orphans(state: dace.SDFGState) -> int:
        """:returns: The number of nodes removed."""
        removed = 0
        for n in state.nodes():
            if state.degree(n) == 0:
                # A connector-less side-effect tasklet (e.g. BreakAntiDependence's
                # positive-offset trap guard) is degree-0 BY DESIGN and marks itself
                # side-effecting precisely so it is not dead-code-eliminated -- the
                # snapshot rename it guards is only sound when that check runs. Honour
                # that contract; only genuinely-orphaned nodes are removed here.
                if isinstance(n, dace.nodes.CodeNode) and n.has_side_effects(state.sdfg):
                    continue
                state.remove_node(n)
                removed += 1
        return removed

    @staticmethod
    def _is_single_element_copy(copy_length) -> bool:
        """True iff the lift would write a single element.

        Single-element transfers must not be lifted: the libnode pure expansion
        collapses every singleton dim, yielding an empty map shape that breaks
        memlet propagation. There is also no perf gain over the original tasklet.

        :param copy_length: Collapsed transfer length expression.
        :returns: True iff the length simplifies to the integer 1.
        """
        try:
            return int(as_expr(dace.symbolic.simplify(copy_length))) == 1
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _is_nested_in_gpu_scope(state: dace.SDFGState, node: dace.nodes.MapEntry) -> bool:
        """True iff ``node`` sits inside any ancestor map with a GPU schedule.

        An in-kernel lift would expand to ``cudaMemcpyAsync`` / ``cudaMemsetAsync``,
        which are host-only and cannot run from device code.

        :param state: State containing the map.
        :param node: Map entry whose ancestor chain is checked.
        :returns: True iff any ancestor map has a GPU schedule.
        """
        parent_tuple = helpers.get_parent_map(state, node)
        while parent_tuple is not None:
            parent_map, parent_state = parent_tuple
            assert isinstance(parent_map, dace.nodes.MapEntry)
            if parent_map.map.schedule in dace.dtypes.GPU_SCHEDULES:
                return True
            parent_tuple = helpers.get_parent_map(parent_state, parent_map)
        return False

    def _detect_loop_transfer(self, loop: LoopRegion, is_memset: bool):
        """Match a ``LoopRegion`` whose body is a single contiguous copy / zero statement.

        Accepts ``for i: dst[...] = src[...]`` (``is_memset=False``) or ``for i: dst[...] = 0``
        (``is_memset=True``) with a single, stride-1, closed-form iteration variable and a body
        that is exactly one SDFGState holding the transfer tasklet and its access node(s) --
        nothing else. Rejects while-loops / non-unit strides (no closed-form bounds), WCR writes,
        and self-referential copies (same source and destination array -- a carried dependence,
        not a pure copy).

        :param loop: the loop region to inspect.
        :param is_memset: match a constant-zero write when True, an element-wise copy when False.
        :returns: ``(body_state, tasklet, src_access_or_None, dst_access, start, end, stride)`` or ``None``.
        """
        if not loop.loop_variable:
            return None
        start = loop_analysis.get_init_assignment(loop)
        end = loop_analysis.get_loop_end(loop)
        stride = loop_analysis.get_loop_stride(loop)
        if start is None or end is None or stride is None:
            return None
        # The contiguity helpers assume a unit step; only lift stride-1 loops.
        try:
            if int(as_expr(dace.symbolic.simplify(stride))) != 1:
                return None
        except (TypeError, ValueError):
            return None

        # Body must be a single SDFGState with no internal interstate edges.
        blocks = list(loop.nodes())
        if len(blocks) != 1 or not isinstance(blocks[0], dace.SDFGState) or len(loop.edges()) != 0:
            return None
        body = blocks[0]

        # A row zeroed by an earlier map lift, alone in a loop over the rows: the loop widens it
        if is_memset and len(body.nodes()) == 2:
            fills = [n for n in body.nodes() if isinstance(n, fill.FillLibraryNode) and body.in_degree(n) == 0]
            if len(fills) == 1 and body.out_degree(fills[0]) == 1:
                oe = body.out_edges(fills[0])[0]
                if isinstance(oe.dst, dace.nodes.AccessNode) and oe.data.wcr is None:
                    return body, fills[0], None, oe.dst, start, end, stride

        tasklets = [n for n in body.nodes() if isinstance(n, dace.nodes.Tasklet)]
        if len(tasklets) != 1:
            return None
        tasklet = tasklets[0]
        if tasklet.language not in (dace.Language.Python, dace.Language.CPP):
            return None
        if len(tasklet.out_connectors) != 1:
            return None
        suffix = ";" if tasklet.language == dace.Language.CPP else ""

        out_edges = body.out_edges(tasklet)
        if len(out_edges) != 1 or not isinstance(out_edges[0].dst, dace.nodes.AccessNode):
            return None
        oe = out_edges[0]
        if oe.data.wcr is not None:
            return None
        dst_access = oe.dst
        out_conn = next(iter(tasklet.out_connectors))

        if is_memset:
            if len(tasklet.in_connectors) != 0 or body.in_degree(tasklet) != 0:
                return None
            if tasklet.code.as_string not in {f"{out_conn} = 0{suffix}", f"{out_conn} = 0.0{suffix}"}:
                return None
            src_access = None
        else:
            if len(tasklet.in_connectors) != 1:
                return None
            in_edges = body.in_edges(tasklet)
            if len(in_edges) != 1 or not isinstance(in_edges[0].src, dace.nodes.AccessNode):
                return None
            in_conn = next(iter(tasklet.in_connectors))
            if tasklet.code.as_string != f"{out_conn} = {in_conn}{suffix}":
                return None
            src_access = in_edges[0].src
            # A same-array copy is a shift / carried dependence, not a pure copy.
            if src_access.data == dst_access.data:
                return None

        # The body must hold ONLY the transfer nodes -- any extra compute means it is not a
        # pure data-movement loop.
        expected = {tasklet, dst_access} | ({src_access} if src_access is not None else set())
        if set(body.nodes()) != expected:
            return None

        return body, tasklet, src_access, dst_access, start, end, stride

    def _lift_loop_transfer(self, loop: LoopRegion, detected, is_memset: bool, verbose: bool) -> bool:
        """Replace a detected single-statement copy / zero ``LoopRegion`` with a library node.

        The loop is swapped in place (its interstate in/out edges are rewired to a fresh state
        holding the ``CopyLibraryNode`` / ``FillLibraryNode``), preserving control-flow ordering,
        and the now-unused loop-iterator symbol is dropped.

        :param loop: the loop region to lift.
        :param detected: the tuple returned by :meth:`_detect_loop_transfer`.
        :param is_memset: lift a memset when True, a copy when False.
        :param verbose: emit a warning on each skip.
        :returns: True iff the loop was lifted.
        """
        body, tasklet, src_access, dst_access, start, end, stride = detected
        sdfg = loop.sdfg

        range_list = {dace.symbolic.symbol(loop.loop_variable): (start, end, stride)}
        out_edge = body.out_edges(tasklet)[0]
        in_edge = body.in_edges(tasklet)[0] if not is_memset else None
        in_subset = in_edge.data.subset if in_edge is not None else None
        in_data = in_edge.data.data if in_edge is not None else None
        # A widened fill writes its whole subset per iteration, a tasklet one element
        widened = tasklet if isinstance(tasklet, fill.FillLibraryNode) else None
        per_iteration = out_edge.data.subset.num_elements() if widened is not None else 1
        begin_subset, exit_subset, copy_length = self._begin_and_length_from_ranges(
            sdfg, range_list, in_subset, in_data, out_edge.data.subset, out_edge.data.data, per_iteration
        )
        if copy_length is None:
            if verbose:
                warnings.warn(
                    f"Skipping {'memset' if is_memset else 'memcpy'} loop lift in {loop.label}: subset or "
                    "length could not be determined or is non-contiguous.",
                    UserWarning,
                )
            return False
        if self._is_single_element_copy(copy_length):
            return False

        if is_memset:
            libnode_conn_names = {fill.FillLibraryNode.OUTPUT_CONNECTOR_NAME}
        else:
            libnode_conn_names = {copy.CopyLibraryNode.INPUT_CONNECTOR_NAME, copy.CopyLibraryNode.OUTPUT_CONNECTOR_NAME}
        if libnode_conn_names & set(sdfg.arrays):
            if verbose:
                warnings.warn(
                    f"Skipping loop lift in {loop.label}: library node connector names clash with "
                    "existing array names.",
                    UserWarning,
                )
            return False

        # A memcpy lowers to a byte copy: source and destination must agree on dtype and storage.
        if not is_memset:
            src_desc, dst_desc = sdfg.arrays[src_access.data], sdfg.arrays[dst_access.data]
            if src_desc.dtype != dst_desc.dtype or src_desc.storage != dst_desc.storage:
                return False

        parent = loop.parent_graph
        is_start = parent.start_block is loop
        new_state = parent.add_state(f"{loop.label}_lifted", is_start_block=is_start)
        if is_memset:
            libnode = fill.FillLibraryNode(
                name=f"memsetLib_{dst_access.data}_{self.rmid}", value=widened.value if widened is not None else 0
            )
            new_state.add_node(libnode)
            new_state.add_edge(
                libnode,
                fill.FillLibraryNode.OUTPUT_CONNECTOR_NAME,
                new_state.add_access(dst_access.data),
                None,
                Memlet(subset=dace.subsets.Range(exit_subset), data=dst_access.data),
            )
        else:
            libnode = copy.CopyLibraryNode(name=f"copyLib_{src_access.data}_{dst_access.data}_{self.rmid}")
            new_state.add_node(libnode)
            new_state.add_edge(
                new_state.add_access(src_access.data),
                None,
                libnode,
                copy.CopyLibraryNode.INPUT_CONNECTOR_NAME,
                Memlet(subset=dace.subsets.Range(begin_subset), data=src_access.data),
            )
            new_state.add_edge(
                libnode,
                copy.CopyLibraryNode.OUTPUT_CONNECTOR_NAME,
                new_state.add_access(dst_access.data),
                None,
                Memlet(subset=dace.subsets.Range(exit_subset), data=dst_access.data),
            )
        self.rmid += 1

        for e in list(parent.in_edges(loop)):
            parent.add_edge(e.src, new_state, e.data)
        for e in list(parent.out_edges(loop)):
            parent.add_edge(new_state, e.dst, e.data)
        parent.remove_node(loop)

        itervar = loop.loop_variable
        if itervar in sdfg.symbols and helpers.is_symbol_unused(sdfg, itervar):
            sdfg.remove_symbol(itervar)
        return True

    def _lift_loops(self, sdfg: dace.SDFG, verbose: bool = True) -> int:
        """Lift every single-statement contiguous copy / zero ``LoopRegion`` in ``sdfg`` (and its
        nested SDFGs) to a library node. Runs to a fixpoint: lifting rewrites the CFG, so the
        loop set is re-collected after each successful lift.

        :param sdfg: SDFG to mutate in place.
        :param verbose: emit warnings for skipped lift opportunities.
        :returns: number of loops lifted.
        """
        count = 0
        for nsdfg in sdfg.all_sdfgs_recursive():
            changed = True
            while changed:
                changed = False
                # Each SDFG walks its own loops: the device-level test below climbs from the SDFG it is given.
                for loop in [r for r in nsdfg.all_control_flow_regions() if isinstance(r, LoopRegion)]:
                    for is_memset in (False, True):
                        detected = self._detect_loop_transfer(loop, is_memset)
                        if detected is None:
                            continue
                        body = detected[0]
                        # An in-kernel lift would expand to cudaMemcpyAsync / cudaMemsetAsync,
                        # which are host-only; skip loops nested in device-level GPU code.
                        if is_devicelevel_gpu(nsdfg, body, detected[1]):
                            continue
                        if self._lift_loop_transfer(loop, detected, is_memset, verbose):
                            count += 1
                            changed = True
                            break
                    if changed:
                        break
        return count

    def apply_pass(self, sdfg: dace.SDFG, pipeline_res: dict) -> int | None:
        """Walk every map in ``sdfg`` and lift its element-wise-copy / constant-zero paths.

        :param sdfg: SDFG to mutate in place.
        :param pipeline_res: Unused; provided by the pass-pipeline contract.
        :returns: Total number of memcpy + memset paths lifted and orphans removed, or ``None`` if none was.
        """
        # Graph order, not address order: a lift decides whether a later map still has another writer.
        map_entries = OrderedSet()

        for n, g in sdfg.all_nodes_recursive():
            if isinstance(n, dace.nodes.MapEntry):
                map_entries.add((n, g))

        rmed_memcpies = dict()
        rmed_memsets = dict()
        visited_states: OrderedSet[dace.SDFGState] = OrderedSet()

        for node, state in map_entries:
            # A node may have been nested away by an earlier iteration's fallback.
            if node not in state.nodes():
                continue

            if (
                self.node_label_whitelist != []
                and self.node_label_whitelist is not None
                and node.label not in self.node_label_whitelist
            ):
                continue

            if self._get_num_tasklets_within_map(state, node) == 0:
                continue

            if self._is_nested_in_gpu_scope(state, node):
                continue

            # A dynamic-range bound written in this state cannot be hoisted to a
            # symbol directly; nest the map in its own SDFG (whole arrays passed
            # in, the scalar arriving as a read-only input) and lift inside,
            # where the safe-hoist applies.
            if self._needs_nesting_for_dynamic_inputs(state, node) and (
                self._detect_contiguous_memcpy_paths(state, node) or self._detect_contiguous_memset_paths(state, node)
            ):
                subgraph = state.scope_subgraph(node, include_entry=True, include_exit=True)
                nsdfg_node = helpers.nest_state_subgraph(state.sdfg, state, subgraph)
                # The nesting alone is a change
                rmed_memcpies[node] = self.apply_pass(nsdfg_node.sdfg, {}) or 1
                rmed_memsets[node] = 0
                continue

            visited_states.add(state)
            rmed_memcpy = self.remove_memcpy_from_kernel(state, node)

            # If the map is only used for 1 memcpy, then it might have been already removed
            if node in state.nodes():
                rmed_memset = self.remove_memset_from_kernel(state, node)
            else:
                rmed_memset = 0

            assert node not in rmed_memsets
            assert node not in rmed_memcpies
            rmed_memcpies[node] = rmed_memcpy
            rmed_memsets[node] = rmed_memset

        # One orphan sweep per state whose maps were scanned, instead of one per scanned map.
        orphans = sum(self.remove_orphans(state) for state in visited_states)

        num_rmed_memcpies = sum(rmed_memcpies.values())
        num_rmed_memsets = sum(rmed_memsets.values())

        # Also lift single-statement contiguous copy / zero LoopRegions (the loop analog of the
        # map paths above), so a plain ``for i: dst[i] = src[i]`` / ``for i: dst[i] = 0`` becomes a
        # Copy / Fill library node instead of surviving as a naive loop.
        num_lifted_loops = self._lift_loops(sdfg)

        return num_rmed_memcpies + num_rmed_memsets + num_lifted_loops + orphans or None


@properties.make_properties
@transformation.explicit_cf_compatible
class LiftFillAndCopyMaps(AssignmentAndCopyKernelToMemsetAndMemcpy):
    """Lift the maps that hold one copy or fill and nothing else. A map of several statements keeps them: splitting
    one off would undo the fusion that joined them, and walk the iteration space twice."""

    def _lift_paths(self, state: dace.SDFGState, node: dace.nodes.MapEntry, *, is_memset: bool, verbose: bool) -> int:
        if self._get_num_tasklets_within_map(state, node) != 1:
            return 0
        return super()._lift_paths(state, node, is_memset=is_memset, verbose=verbose)
