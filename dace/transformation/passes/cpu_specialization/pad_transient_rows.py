# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""CPU data layout of a transient read row by row per thread-loop iteration: pad each row by one cache line.

NumPy code batched over a long axis spells per-item tables as ``(taps, n)`` arrays (warpx_field_gather's shape
factors ``sx[k, i]``): one iteration of the parallel loop over ``i`` reads or writes ``sx[0, i] .. sx[taps-1, i]``,
elements a whole row of ``n`` apart. With ``n`` a multiple of 512 doubles (a power of two: the bench's L and XL
sizes) every such element of every table maps to one L1 set, and the 30-odd tables of one iteration evict each other
on every read (warpx at L: IPC 0.16 against 0.93 at ``n`` = 2^22 + 29, 6x the time). One cache line of padding per
row moves row ``k`` ``k`` lines over, and every table by its row count, so they spread over the sets again.

A transient is padded when the outermost map of some access indexes only its last axis and one iteration of that map
touches more than one row of it (a row index walked by an inner loop, or two different rows). It keeps its layout
when it reaches a nested SDFG, a library node other than a fill, a view, or control flow, since those see the strides
through descriptors or code of their own, or when it is not row-major. Only the strides and the allocation size
change; subsets and memlets stay, so the result computes exactly what the input does.
"""

from typing import Any

from dace import SDFG, data, properties, symbolic
from dace.libraries.standard.nodes.fill.node import FillLibraryNode
from dace.ordered import OrderedSet
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation as xf

#: Bytes one row is padded by: a cache line.
ROW_PAD_BYTES = 64

#: The L1 way size: rows whose byte length is a multiple of it start in one cache set.
SET_PERIOD_BYTES = 4096


def row_major(desc: data.Array) -> bool:
    """Whether ``desc`` has the plain row-major layout, without padding or offset."""
    strides, total = desc.strides_from_layout(*reversed(range(len(desc.shape))))
    same = all(symbolic.simplify(a - b) == 0 for a, b in zip(desc.strides, strides, strict=True))
    return same and symbolic.simplify(desc.total_size - total) == 0 and desc.start_offset == 0


def control_flow_names(sdfg: SDFG) -> OrderedSet[str]:
    """The names interstate edges, loop headers and branch conditions of ``sdfg`` read."""
    names: OrderedSet[str] = OrderedSet()
    for edge in sdfg.all_interstate_edges():
        names.update(edge.data.free_symbols)
    for region in sdfg.all_control_flow_regions():
        if isinstance(region, LoopRegion):
            for code in (region.loop_condition, region.init_statement, region.update_statement):
                if code is not None:
                    names.update(code.get_free_symbols())
        elif isinstance(region, ConditionalBlock):
            for branch in region.branches:
                if (condition := branch[0]) is not None:
                    names.update(condition.get_free_symbols())
    return names


def may_alias(desc: data.Array) -> bool:
    """Whether the rows of ``desc`` may start in one cache set: a symbolic row length, or a multiple of the period."""
    row = desc.shape[-1] * desc.dtype.bytes
    return symbolic.issymbolic(row) or int(row) % SET_PERIOD_BYTES == 0


def candidates(sdfg: SDFG) -> dict[str, data.Array]:
    """The row-major transients of ``sdfg`` of two or more axes that control flow does not read, whose rows may
    alias."""
    fixed = control_flow_names(sdfg)
    found: dict[str, data.Array] = {}
    for name, desc in sdfg.arrays.items():
        if not desc.transient or not isinstance(desc, data.Array) or isinstance(desc, (data.View, data.Reference)):
            continue
        if len(desc.shape) < 2 or name in fixed or ROW_PAD_BYTES % desc.dtype.bytes != 0:
            continue
        if may_alias(desc) and row_major(desc):
            found[name] = desc
    return found


def scope_chain(scopes: dict[nodes.Node, nodes.Node | None], node: nodes.Node) -> list[nodes.MapEntry] | None:
    """The maps around ``node``, innermost first; ``None`` if a scope there is not a map."""
    chain: list[nodes.MapEntry] = []
    scope = scopes[node]
    while scope is not None:
        if not isinstance(scope, nodes.MapEntry):
            return None
        chain.append(scope)
        scope = scopes[scope]
    return chain


def names_in(rng: tuple) -> OrderedSet[str]:
    """The names one ``(start, end, step)`` range of a subset reads."""
    return OrderedSet(str(sym) for part in rng for sym in symbolic.pystr_to_symbolic(part).free_symbols)


def padded(sdfg: SDFG, names: dict[str, data.Array]) -> OrderedSet[str]:
    """The names in ``names`` the module docstring's rule pads, over the states of ``sdfg``."""
    pinned: OrderedSet[str] = OrderedSet()
    rows: dict[tuple[str, int, nodes.MapEntry], OrderedSet[str]] = {}
    walked: OrderedSet[str] = OrderedSet()
    for state in sdfg.states():
        scopes = state.scope_dict()
        for edge in state.edges():
            if edge.data.is_empty() or edge.data.data not in names:
                continue
            name = edge.data.data
            ends = [n for n in (edge.src, edge.dst) if isinstance(n, nodes.AccessNode)]
            if any(isinstance(sdfg.arrays[n.data], data.View) for n in ends):
                pinned.add(name)
            inner = next((n for n in (edge.dst, edge.src) if isinstance(n, nodes.CodeNode)), None)
            if inner is None or isinstance(inner, FillLibraryNode):
                continue
            chain = scope_chain(scopes, inner)
            if isinstance(inner, (nodes.NestedSDFG, nodes.LibraryNode)) or chain is None:
                pinned.add(name)
                continue
            if not chain:
                continue
            ranges = edge.data.subset.ndrange()
            thread = OrderedSet(chain[-1].map.params)
            if any(names_in(rng) & thread for rng in ranges[:-1]) or not names_in(ranges[-1]) & thread:
                continue
            inner_params = OrderedSet(p for entry in chain[:-1] for p in entry.map.params)
            leading = ranges[:-1]
            if any(names_in(rng) & inner_params or rng[0] != rng[1] for rng in leading):
                walked.add(name)
            rows.setdefault((name, id(state), chain[-1]), OrderedSet()).add(str(leading))
    walked.update(key[0] for key, seen in rows.items() if len(seen) > 1)
    return OrderedSet(name for name in walked if name not in pinned)


def pad_rows(desc: data.Array) -> None:
    """Pad every row (the last axis) of the row-major ``desc`` by :data:`ROW_PAD_BYTES`."""
    shape = desc.shape
    strides = [1, shape[-1] + ROW_PAD_BYTES // desc.dtype.bytes]
    for extent in reversed(shape[1:-1]):
        strides.append(strides[-1] * extent)
    desc.strides = tuple(reversed(strides))
    desc.total_size = shape[0] * desc.strides[0]


@properties.make_properties
@xf.explicit_cf_compatible
class PadTransientRows(ppl.Pass):
    """Pad the rows of transients one thread-loop iteration reads row by row (see the module docstring)."""

    CATEGORY: str = "CPU Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self):
        return set()

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Pad every transient the rule selects; returns how many, or ``None``."""
        count = 0
        for sd in sdfg.all_sdfgs_recursive():
            names = candidates(sd)
            for name in padded(sd, names) if names else ():
                pad_rows(names[name])
                count += 1
        return count or None
