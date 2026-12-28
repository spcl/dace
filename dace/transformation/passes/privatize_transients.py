# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Move a root transient into the nested SDFG that uses it, dropping the dims its enclosing maps index.

Downstream users: tactics (privatize-transient move, ICON VT recipe).

The inverse of ``LiftTransients``. A root transient ``t`` reached only through memlet paths to one connector of
one ``NestedSDFG`` becomes a transient of that nested SDFG. Every enclosing map parameter ``p`` must index its
own dim of ``t`` at the single point ``p + offset`` (each iteration owns a slab); the slab spans every other dim
whole. Privatizing drops the map dims, so the nested SDFG must never read a value it did not write in the same
call: no value crosses iterations, calls or scopes. ``privatize_refusal`` returns the reason it is illegal,
``privatize_transient`` applies it.
"""

import copy
import dataclasses
import math
from collections.abc import Callable, Collection, Sequence
from typing import Any

from ordered_set import OrderedSet

from dace import SDFG, Memlet, SDFGState, data, dtypes, subsets, symbolic
from dace import graphlib as nx
from dace.sdfg import dealias, nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import AbstractControlFlowRegion, ControlFlowBlock
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes import lift_transients
from dace.transformation.passes.analysis import loop_analysis


@dataclasses.dataclass
class Privatization:
    """Where root transient ``name`` goes: connector ``connector`` of ``node`` in ``state``. ``slab`` is the part one
    call addresses, ``map_dims`` the dims its enclosing maps index."""

    name: str
    state: SDFGState
    node: nodes.NestedSDFG
    connector: str
    outer_edges: list[MultiConnectorEdge[Memlet]]
    slab: subsets.Range
    map_dims: list[int]


@dataclasses.dataclass
class PrivatizeReport:
    """Privatized transients, and refused ones with the reason."""

    privatized: list[str] = dataclasses.field(default_factory=list)
    refused: dict[str, str] = dataclasses.field(default_factory=dict)


class PrivatizeTransients(ppl.Pass):
    """Privatize the named root transients, or every root transient when none are named."""

    CATEGORY: str = "Optimization Preparation"

    def __init__(self, names: Sequence[str] | None = None):
        super().__init__()
        self.names = names

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors | ppl.Modifies.Edges | ppl.Modifies.Nodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & (ppl.Modifies.Descriptors | ppl.Modifies.Nodes) != ppl.Modifies.Nothing

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> PrivatizeReport | None:
        """Privatize every legal candidate.

        :returns: the report, or ``None`` when nothing was privatized or refused.
        """
        names = self.names if self.names is not None else [n for n, d in sdfg.arrays.items() if d.transient]
        report = PrivatizeReport()
        for name in names:
            plan = plan_privatization(sdfg, name)
            if isinstance(plan, str):
                report.refused[name] = plan
            else:
                apply_privatization(sdfg, plan)
                report.privatized.append(name)
        return report if report.privatized or report.refused else None


def privatize_refusal(sdfg: SDFG, name: str) -> str | None:
    """Why root transient ``name`` cannot be privatized, or ``None`` if it can."""
    plan = plan_privatization(sdfg, name)
    return plan if isinstance(plan, str) else None


def privatize_transient(sdfg: SDFG, name: str) -> None:
    """Privatize root transient ``name``. Raises ``ValueError`` with the reason when it is illegal."""
    plan = plan_privatization(sdfg, name)
    if isinstance(plan, str):
        raise ValueError(f"Cannot privatize {name!r}: {plan}")
    apply_privatization(sdfg, plan)


def plan_privatization(sdfg: SDFG, name: str) -> Privatization | str:
    """The privatization of ``name``, or the reason it is illegal."""
    desc = sdfg.arrays.get(name)
    if desc is None or not desc.transient or not isinstance(desc, data.Array) or isinstance(desc, data.View):
        return f"{name!r} is not a transient array of the root SDFG"
    reason = control_flow_read(sdfg, name)
    if reason is not None:
        return reason

    leaves: list[PathLeaf] = []
    states: list[SDFGState] = []
    for state in sdfg.states():
        found = path_leaves(state, name)
        if isinstance(found, str):
            return found
        if found:
            states.append(state)
        leaves += found
    if not leaves:
        return f"{name!r} is never accessed"
    # A node lies in one state, so one nested SDFG connector means one state
    bound = nest_connector(leaves, name)
    if isinstance(bound, str):
        return bound
    node, connector = bound
    state = states[0]
    slabs = OrderedSet(str(leaf.data.subset) for leaf, outer, far, conn in leaves)
    if len(slabs) != 1:
        return f"{name!r} is passed to {node.label!r} through different slabs {list(slabs)}"

    slab = copy.deepcopy(leaves[0][0].data.subset)
    assert isinstance(slab, subsets.Range)
    map_dims = map_dims_of(state, node, slab, desc)
    if isinstance(map_dims, str):
        return map_dims
    reason = read_before_write(node.sdfg, connector)
    if reason is not None:
        return f"{name!r} would carry values between calls of {node.label!r}: {reason}"
    if len(map_dims) == len(desc.shape):
        return f"privatizing {name!r} would drop every dim"
    return Privatization(name, state, node, connector, [leaf for leaf, outer, far, conn in leaves], slab, map_dims)


#: The innermost edge of a memlet path from an access node, the edge at that access node, and the node and connector
#: at the far end of the path.
PathLeaf = tuple[MultiConnectorEdge[Memlet], MultiConnectorEdge[Memlet], nodes.Node, str | None]


def path_leaves(state: SDFGState, name: str) -> list[PathLeaf] | str:
    """Every memlet path from an access node of ``name`` in ``state``, or the reason one is an ordering edge."""
    leaves: list[PathLeaf] = []
    for access in state.data_nodes():
        if access.data != name:
            continue
        for edge in state.all_edges(access):
            if edge.data.is_empty():
                return f"access node of {name!r} in {state.label!r} has an ordering edge"
            is_read = edge.src is access
            leaves.extend(
                (leaf, edge, leaf.dst if is_read else leaf.src, leaf.dst_conn if is_read else leaf.src_conn)
                for leaf in state.memlet_tree(edge).leaves()
            )
    return leaves


def nest_connector(leaves: list[PathLeaf], name: str) -> tuple[nodes.NestedSDFG, str] | str:
    """The one nested SDFG connector all ``leaves`` end at, or the reason there is none."""
    node, connector = leaves[0][2], leaves[0][3]
    if (
        not isinstance(node, nodes.NestedSDFG)
        or connector is None
        or any((far, conn) != (node, connector) for e, o, far, conn in leaves)
    ):
        return f"{name!r} is not reached only through connector {connector!r} of one nested SDFG"
    return node, connector


def control_flow_read(sdfg: SDFG, name: str) -> str | None:
    """An interstate edge or control flow block of ``sdfg`` or its nests that reads ``name``, or ``None``."""
    for edge in sdfg.all_interstate_edges(recursive=True):
        if name in edge.data.read_symbols():
            return f"interstate edge {edge.src} -> {edge.dst} reads {name!r}"
    for block in sdfg.all_control_flow_blocks(recursive=True):
        if name in loop_analysis.control_reads(block, nested=False, edges=False):
            return f"control flow of {block.label!r} reads {name!r}"
    return None


def map_dims_of(state: SDFGState, node: nodes.NestedSDFG, slab: subsets.Range, desc: data.Array) -> list[int] | str:
    """The dim each enclosing map parameter indexes, or the reason the slab is shared between iterations."""
    params: list[str] = []
    scope = state.entry_node(node)
    while scope is not None:
        if not isinstance(scope, nodes.MapEntry):
            return f"{node.label!r} is inside a {type(scope).__name__} scope, only maps are supported"
        params.extend(scope.map.params)
        scope = state.entry_node(scope)
    ranges = slab.ndrange()
    map_dims: list[int] = []
    for param in params:
        dims = [d for d, (begin, end, step) in enumerate(ranges) if param in map(str, symbolic.symlist(begin))]
        if len(dims) != 1:
            return f"map parameter {param!r} indexes dims {dims} of slab {slab}, a value crosses iterations"
        begin, end, step = ranges[dims[0]]
        offset = symbolic.simplify(begin - symbolic.pystr_to_symbolic(param))
        if symbolic.simplify(end - begin) != 0 or any(str(s) in params for s in symbolic.symlist(offset)):
            return f"map parameter {param!r} does not give each iteration its own point of slab {slab}"
        map_dims.append(dims[0])
    for dim, (begin, end, step) in enumerate(ranges):
        if dim in map_dims:
            continue
        if symbolic.simplify(begin) != 0 or symbolic.simplify(end - desc.shape[dim] + 1) != 0:
            return f"slab {slab} does not span dim {dim} whole, the iterations share it"
    return map_dims


def read_before_write(inner: SDFG, name: str) -> str | None:
    """A read of ``name`` in ``inner`` that no earlier write of the same call covers, or ``None``. Accesses must
    sit in the blocks of a straight chain: a write in a loop or branch may not run, so only reads in the same
    block see it."""
    blocks = list(inner.nodes())
    for member in blocks:
        if inner.out_degree(member) > 1 or inner.in_degree(member) > 1:
            return f"control flow of {inner.label!r} is not a straight chain of blocks"
    reason = control_flow_read(inner, name)
    if reason is not None:
        return reason

    facts = inner.facts()
    full = subsets.Range.from_array(inner.arrays[name])
    written: list[subsets.Subset] = []
    block: ControlFlowBlock | None = inner.start_block
    while block is not None:
        assert isinstance(block, (SDFGState, AbstractControlFlowRegion))
        states = [block] if isinstance(block, SDFGState) else list(block.states())
        for state in states:
            reason = reads_uncovered(state, name, written, full, facts)
            if reason is not None:
                return reason
        if isinstance(block, SDFGState):
            written.extend(write_subsets(block, name))
        successors = list(inner.successors(block))
        block = successors[0] if successors else None
    return None


def reads_uncovered(
    state: SDFGState, name: str, written: list[subsets.Subset], full: subsets.Range, facts: symbolic.Facts
) -> str | None:
    accesses = [n for n in state.data_nodes() if n.data == name]
    for reader in accesses:
        reads = [e.data.get_src_subset(e, state) or full for e in state.out_edges(reader)]
        reads += [e.data.get_dst_subset(e, state) or full for e in state.in_edges(reader) if e.data.wcr is not None]
        if not reads:
            continue
        covering = written + [
            subset
            for writer in accesses
            if writer is reader or nx.has_path(state.nx, writer, reader)
            for subset in surely_written_subsets(state, writer)
        ]
        for read in reads:
            if not any(w.covers(read, facts) for w in covering):
                return f"{state.label!r} reads {name}[{read}] before writing it"
    return None


def surely_written_subsets(state: SDFGState, node: nodes.AccessNode) -> list[subsets.Subset]:
    """The one answer to what writes into ``node`` surely cover: a WCR write reads the old value, a dynamic one may
    not happen, and one whose subset is unknown may write anything, so none of them covers a read."""
    return [
        subset
        for e in state.in_edges(node)
        if not e.data.is_empty() and e.data.wcr is None and not e.data.dynamic
        if (subset := e.data.get_dst_subset(e, state)) is not None
    ]


def write_subsets(state: SDFGState, name: str) -> list[subsets.Subset]:
    return [s for n in state.data_nodes() if n.data == name for s in surely_written_subsets(state, n)]


def privatize_connector(
    sdfg: SDFG,
    name: str,
    state: SDFGState,
    nest: nodes.NestedSDFG,
    connector: str,
    bound: list[MultiConnectorEdge[Memlet]],
    restate: Callable[[], None],
) -> None:
    """Make ``connector`` of ``nest`` a transient the nested SDFG owns: ``restate`` rewrites it and its accesses,
    then the paths in ``bound`` binding root transient ``name`` to it and ``name`` itself leave ``sdfg``."""
    restate()
    desc = nest.sdfg.arrays[connector]
    desc.transient = True
    desc.lifetime = dtypes.AllocationLifetime.Automatic
    # Also removes the connectors and the orphaned outer access nodes
    for edge in bound:
        state.remove_memlet_path(edge)
    for conns, remove in (
        (nest.in_connectors, nest.remove_in_connector),
        (nest.out_connectors, nest.remove_out_connector),
    ):
        if connector in conns:
            remove(connector)
    for node in [n for n in state.data_nodes() if n.data == name]:
        if state.degree(node) == 0:
            state.remove_node(node)
    if not any(n.data == name for other in sdfg.states() for n in other.data_nodes()):
        sdfg.remove_data(name, validate=False)


def apply_privatization(sdfg: SDFG, plan: Privatization) -> None:
    inner = plan.node.sdfg
    inner_desc = inner.arrays[plan.connector]
    kept = [d for d in range(len(inner_desc.shape)) if d not in plan.map_dims]
    shape = [inner_desc.shape[d] for d in kept]
    outer_desc = sdfg.arrays[plan.name]
    assert isinstance(outer_desc, data.Array)
    is_fortran = lift_transients.is_fortran_layout(outer_desc)
    private = copy.deepcopy(inner_desc)
    private.set_shape(
        shape,
        strides=lift_transients.packed_strides(shape, is_fortran),
        total_size=math.prod(shape),
        offset=[0] * len(shape),
    )
    private.lifetime = dtypes.AllocationLifetime.Automatic
    offset = subsets.Range.from_indices(
        [plan.slab.ndrange()[d][0] if d in plan.map_dims else 0 for d in range(len(inner_desc.shape))]
    )
    privatize_connector(
        sdfg,
        plan.name,
        plan.state,
        plan.node,
        plan.connector,
        plan.outer_edges,
        lambda: dealias.reduce_connector(inner, plan.connector, private, offset=offset, squeeze=sorted(plan.map_dims)),
    )


def may_read_from_scope(
    state: SDFGState, node: nodes.AccessNode, others: Collection[nodes.AccessNode], entry: nodes.MapEntry
) -> bool:
    """Whether ``node``, a use of a transient outside ``entry``'s scope, may read an element that only that scope set.
    A guarded, partial or accumulating write keeps what the container held. That is safe where one of the ``others``
    before it sets the elements read, and the scope does not run in between."""
    facts = state.sdfg.facts()

    def reads_are_set_by(writers: Collection[nodes.AccessNode]) -> bool:
        sure = [
            e.data.get_dst_subset(e, state)
            for writer in writers
            for e in state.in_edges(writer)
            if not e.data.is_empty() and not e.data.dynamic and e.data.wcr is None
        ]
        reads = [e.data.get_src_subset(e, state) for e in state.out_edges(node) if not e.data.is_empty()]
        return all(
            read is not None and any(w is not None and w.covers_precise(read, facts) for w in sure) for read in reads
        )

    if reads_are_set_by([node]):
        return False
    before: OrderedSet[nodes.Node] = OrderedSet()
    pending: list[nodes.Node] = [node]
    while pending:
        for edge in state.in_edges(pending.pop()):
            if edge.src not in before:
                before.add(edge.src)
                pending.append(edge.src)
    return entry in before or not reads_are_set_by([other for other in others if other in before])


def interior_transients_to_privatize(
    owner: SDFG,
    state: SDFGState,
    entry: nodes.MapEntry,
    data_storages: Collection[dtypes.StorageType] = (),
) -> list[tuple[str, list[nodes.AccessNode], list[MultiConnectorEdge[Memlet]]]] | None:
    """The transients :func:`privatize_interior_transients` renames, each with its accesses inside ``entry``'s scope
    and the edges that name it there; ``None`` if it refuses. Nothing is changed."""
    interior = state.scope_subgraph(entry, include_entry=False, include_exit=False).nodes()
    exit_node = state.exit_node(entry)
    names: dict[str, list[nodes.AccessNode]] = {}
    for node in interior:
        if not isinstance(node, nodes.AccessNode):
            continue
        desc = owner.arrays[node.data]
        if desc.transient and desc.storage not in data_storages:
            names.setdefault(node.data, []).append(node)
    inside = {id(node) for node in interior}
    shared = []
    for name, local in names.items():
        others = [(st, n) for st in owner.states() for n in st.data_nodes() if n.data == name and id(n) not in inside]
        if not others:
            continue
        # An access elsewhere that nothing writes may read what this scope left
        if any(all(e.data.is_empty() for e in st.in_edges(n)) for st, n in others):
            return None
        if any(may_read_from_scope(st, n, [o for t, o in others if t is st], entry) for st, n in others):
            # An array the scope also writes through its exit is its output: each iteration sets elements of its own
            if owner.arrays[name].total_size != 1 and any(
                isinstance(e.dst, nodes.AccessNode) and e.dst.data == name for e in state.out_edges(exit_node)
            ):
                continue
            return None
        written = [n for n in local if any(not e.data.is_empty() for e in state.in_edges(n))]
        if isinstance(owner.arrays[name], data.View) or len(written) != len(local):
            return None
        # A memlet names its container on every edge of its path (a copy ``s -> map entry -> t`` is named ``t``
        # through the entry), so the whole tree is renamed; one ending at an access of the container outside the
        # scope would then name the wrong container.
        path_edges = [
            tree.edge
            for node in local
            for edge in state.all_edges(node)
            for tree in state.memlet_tree(edge).root().traverse_children(include_self=True)
            if tree.edge.data.data == name
        ]
        if any(
            isinstance(end, nodes.AccessNode) and end.data == name and id(end) not in inside
            for e in path_edges
            for end in (e.src, e.dst)
        ):
            return None
        renamed = {id(e) for e in path_edges}
        if any(
            id(bound) not in renamed
            for e in path_edges
            for end, conn in ((e.src, e.src_conn), (e.dst, e.dst_conn))
            if isinstance(end, nodes.NestedSDFG)
            for bound in state.edges_by_connector(end, conn)
        ):
            return None
        shared.append((name, local, path_edges))
    return shared


def privatize_interior_transients(
    owner: SDFG,
    state: SDFGState,
    entry: nodes.MapEntry,
    data_storages: Collection[dtypes.StorageType] = (),
) -> bool:
    """Give every transient the inside of ``entry``'s scope shares with another scope a descriptor of its own, so
    a parallel schedule allocates it per iteration; ``False`` (and nothing renamed) if one of them is read there
    before the scope writes it, or elsewhere at an access nothing writes.

    Code generation allocates a transient at the scope common to all of its access nodes. Under a sequential
    parent, map fusion's per-element scalars may share one name across two maps of the same body, and are then
    declared once outside both: harmless while each map runs on one thread, a data race once one is shared out
    (``cloudsc_monolith``'s peeled level, ``__map_fusion_zmfdn_0``). A copy that every use in the scope writes
    before reading carries no value in from the other scope. It carries none out if no other use may read what the
    scope set (:func:`may_read_from_scope`), so renaming it there is exact. An inout connector of a nested SDFG binds
    one container: a use in the scope that is one side of it, where the other side enters or leaves the scope, keeps
    its name. So does an array the scope also writes through its exit, where a use may read what the scope set.

    :param data_storages: A container in one of these storages is data every scope shares by design, no per-iteration
        temporary, and is left alone.
    """
    shared = interior_transients_to_privatize(owner, state, entry, data_storages)
    if shared is None:
        return False
    for name, local, path_edges in shared:
        fresh = owner.add_datadesc(name, copy.deepcopy(owner.arrays[name]), find_new_name=True)
        for node in local:
            node.data = fresh
        for edge in path_edges:
            edge.data.data = fresh
    return True
