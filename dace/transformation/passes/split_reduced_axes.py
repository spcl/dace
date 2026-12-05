# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Split the reduced axes of a map off into an inner ``Sequential`` map, so the owner axes outside update their
elements alone (:mod:`~dace.transformation.passes.analysis.owner_axes`): the CPU shares the owner axes out over its
team, the GPU makes them a kernel's threads."""

from dace import Memlet, dtypes, symbolic
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState


def split_off_reduced_axes(
    state: SDFGState, entry: nodes.MapEntry, indexing: set[str], scatters: list[tuple[nodes.NestedSDFG, str, str]]
) -> None:
    """Move the ``indexing`` axes of ``entry`` to the front and the others into an inner ``Sequential`` map; mark
    the injective ``scatters`` non-atomic (:func:`mark_nonatomic`) and accumulate in registers
    (:func:`accumulate_in_registers`). ``entry`` keeps the indexing axes and its schedule."""
    from dace.transformation.dataflow import MapDimShuffle, MapExpansion  # Avoid an import cycle

    order = [p for p in entry.map.params if p in indexing] + [p for p in entry.map.params if p not in indexing]
    if order != entry.map.params:
        MapDimShuffle.apply_to(state.sdfg, map_entry=entry, options={"parameters": order}, save=False)
    MapExpansion.apply_to(
        state.sdfg,
        map_entry=entry,
        options={"inner_schedule": dtypes.ScheduleType.Sequential, "split_at": len(indexing)},
        save=False,
    )
    mark_nonatomic(state, entry, scatters)
    accumulate_in_registers(state, entry)


def mark_nonatomic(state: SDFGState, entry: nodes.MapEntry, scatters: list[tuple[nodes.NestedSDFG, str, str]]) -> None:
    """Marks non-atomic each scatter of ``scatters``: its writes in the nested SDFG and the edges out of ``entry``'s
    exit. With the distinct axes shared out and the others walked in order inside, no two threads update
    one element. The edges of the inner sequential maps keep their marks, so their loop notes still name the
    reduction."""
    names = {name for nsdfg, conn, name in scatters}
    for edge in state.out_edges(state.exit_node(entry)):
        if edge.data.wcr is not None and edge.data.data in names:
            edge.data.wcr_nonatomic = True
    for nsdfg, conn, scattered in scatters:
        for inner in nsdfg.sdfg.states():
            for edge in inner.edges():
                if edge.data.wcr is not None and edge.data.data == conn:
                    edge.data.wcr_nonatomic = True


def accumulate_in_registers(state: SDFGState, entry: nodes.MapEntry) -> None:
    """Accumulate every write-conflict-resolved output of the inner map ``entry`` walks its reduced axes in into a
    ``Register`` transient seeded with the operator's identity, resolved into the output once per iteration of
    ``entry``: every reduced iteration updates the same elements, so the sum stays in a register, not in memory
    (examinimd's per-atom force over its neighbours). Not for an output the scope also reads."""
    from dace.frontend.operations import detect_reduction_type  # Avoid an import cycle
    from dace.transformation.dataflow.local_storage import OutLocalStorage
    from dace.transformation.dataflow.map_fusion_helper import scope_accesses

    sdfg, outer_exit = state.sdfg, state.exit_node(entry)
    inner = next(e.dst for e in state.out_edges(entry) if isinstance(e.dst, nodes.MapEntry))
    inner_exit = state.exit_node(inner)
    read = {name for name, _ in scope_accesses(state, entry, outer_exit)[0]}
    edges = [e for e in state.edges_between(inner_exit, outer_exit) if not e.data.is_empty()]
    for edge in edges:
        name = edge.data.data
        if edge.data.wcr is None or edge.data.dynamic or None in read or name in read:
            continue
        # A register holds a literal number of elements: not a scatter's whole row (``out[j, idx[j, i]]``)
        if [e.data.data for e in edges].count(name) != 1 or symbolic.issymbolic(edge.data.subset.num_elements()):
            continue
        identity = dtypes.reduction_identity(sdfg.arrays[name].dtype, detect_reduction_type(edge.data.wcr))
        if identity is None:
            continue
        acc = OutLocalStorage.apply_to(
            sdfg, {"array": name, "prefix": "__acc_"}, verify=False, save=False, node_a=inner_exit, node_b=outer_exit
        )
        shape = sdfg.arrays[acc.data].shape
        sdfg.arrays[acc.data].storage = dtypes.StorageType.Register
        ranges = {f"__a{d}": f"0:{size}" for d, size in enumerate(shape) if size != 1}
        index = ", ".join(f"__a{d}" if size != 1 else "0" for d, size in enumerate(shape))
        seeded = state.add_access(acc.data)
        out = {"__out": Memlet(f"{acc.data}[{index}]")}
        if ranges:
            _, first, _ = state.add_mapped_tasklet(
                "accumulator_init",
                ranges,
                {},
                f"__out = {identity}",
                out,
                external_edges=True,
                output_nodes={acc.data: seeded},
                schedule=dtypes.ScheduleType.Sequential,
            )
        else:
            first = state.add_tasklet("accumulator_init", {}, {"__out"}, f"__out = {identity}")
            state.add_edge(first, "__out", seeded, None, out["__out"])
        state.add_nedge(entry, first, Memlet())
        state.add_nedge(seeded, inner, Memlet())
