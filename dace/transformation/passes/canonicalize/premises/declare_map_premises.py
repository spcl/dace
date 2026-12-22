# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The premises the parallel maps of a program declare: see :class:`DeclareMapPremises`."""

from collections import Counter
from collections.abc import Iterator
from typing import Any

from dace import SDFG, dtypes, symbolic
from dace.libraries.sort.nodes.helpers import is_integer_dtype
from dace.sdfg import nodes
from dace.sdfg.sdfg import interstate_bound_names
from dace.sdfg.state import SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.analysis import array_facts
from dace.transformation.passes.analysis.infer_premises import range_runs, running_scope


@transformation.explicit_cf_compatible
class DeclareMapPremises(ppl.Pass):
    """Record that ``idx`` is injective over the range of a map that stores ``X[idx[i]] = v``: a parallel map declares
    its iterations independent, and equal indices would store one element twice. The loop the map lowers to is proven
    parallel from the premise again, with no run-time check. A premise holds from the entry of the SDFG, or inside the
    branch or loop the map runs in when the SDFG may skip that.

    It runs before guards become selects, which store in every iteration. No premise comes from a map with a
    write-conflict resolution, a store that updates what it reads (``X[idx[i]] = min(X[idx[i]], v)``, a reduction in
    other words), a store under a condition, an index array the SDFG writes or allocates, or a sequential map.
    """

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: how many premises were recorded, or ``None``."""
        del pipeline_results
        declared = 0
        for sd in sdfg.all_sdfgs_recursive():
            for state in sd.states():
                for entry in state.scope_children()[None]:
                    if not isinstance(entry, nodes.MapEntry) or entry.map.schedule == dtypes.ScheduleType.Sequential:
                        continue
                    for name, premise in implied_premises(state, entry):
                        scope = running_scope(state)
                        if scope is sd:
                            sd.add_data_assumption(name, premise)
                        elif scope is not None:
                            sd.premise_repo.add(name, premise, at=scope)
                        declared += scope is not None
        return declared or None


def implied_premises(state: SDFGState, entry: nodes.MapEntry) -> Iterator[tuple[str, symbolic.Premise]]:
    """``(index array, premise)`` for each plain store of the map ``entry`` through a loaded index."""
    bodies = [n for n in state.scope_children()[entry] if isinstance(n, nodes.NestedSDFG)]
    edges = [*state.scope_subgraph(entry).edges(), *state.out_edges(state.exit_node(entry))]
    edges += [e for body in bodies for sd in body.sdfg.all_sdfgs_recursive() for st in sd.states() for e in st.edges()]
    if any(e.data.wcr is not None for e in edges):
        return
    for body in bodies:
        yield from stored_through(state, entry, body)


def stored_through(
    state: SDFGState, entry: nodes.MapEntry, body: nodes.NestedSDFG
) -> Iterator[tuple[str, symbolic.Premise]]:
    """The premises of the stores in ``body``, the nested SDFG of the map ``entry``, that run in every iteration."""
    inner = body.sdfg
    bound = interstate_bound_names(inner)
    assigned = Counter(name for edge in inner.all_interstate_edges() for name in edge.data.assignments)
    # The edges outside every branch and loop: all of them run where a store does
    values = {name: value for edge in inner.edges() for name, value in edge.data.assignments.items()}
    read = inner.read_and_write_sets()[0]
    for st in inner.states():
        if running_scope(st) is not inner:
            continue
        stored = [n for n in st.data_nodes() if n.data in body.out_connectors and n.data not in read]
        for edge in [e for n in stored for e in st.in_edges(n)]:
            if edge.data.is_empty() or edge.data.dynamic:
                continue
            subset = edge.data.get_dst_subset(edge, st)
            if subset is None or not symbolic.simplify(subset.num_elements()).is_positive:
                continue
            names = {str(s) for s in subset.free_symbols}
            loaded = sorted(names & bound)
            if len(loaded) != 1 or loaded[0] not in values or assigned[loaded[0]] != 1:
                continue
            beside = {param for name in names - {loaded[0]} for param in outer_names(body, name)}
            found = declared_index(state, entry, body, values[loaded[0]], bound, beside)
            if found is not None:
                yield found


def outer_names(body: nodes.NestedSDFG, name: str) -> set[str]:
    """The names outside ``body`` its symbol ``name`` is computed from."""
    return {str(s) for s in symbolic.pystr_to_symbolic(body.symbol_mapping.get(name, name)).free_symbols}


def declared_index(
    state: SDFGState, entry: nodes.MapEntry, body: nodes.NestedSDFG, value: str, bound: set[str], beside: set[str]
) -> tuple[str, symbolic.Premise] | None:
    """The premise of a store whose slot depends on one parameter of ``entry`` only through the element ``value`` loads,
    and on every other parameter through the names ``beside`` it: two values of the first parameter with one index
    would store one element."""
    sdfg = state.sdfg
    load = symbolic.pystr_to_symbolic(value)
    if not isinstance(load, symbolic.Subscript) or len(load.args) != 2:
        return None
    conn, index = str(load.args[0]), load.args[1]
    sources = [e for e in state.in_edges(body) if e.dst_conn == conn]
    if len(sources) != 1 or index.atoms(symbolic.Subscript) or {str(s) for s in index.free_symbols} & bound:
        return None
    name = sources[0].data.data
    desc, inner_desc = sdfg.arrays[name], body.sdfg.arrays[conn]
    mapping = {inner: symbolic.pystr_to_symbolic(outer) for inner, outer in body.symbol_mapping.items()}
    # Inside, the index counts from the start of the array only while the connector has the array's shape
    if (
        desc.transient
        or len(desc.shape) != 1
        or not is_integer_dtype(desc.dtype)
        or [symbolic.simplify(symbolic.replace_symbols(d, mapping) - s) for d, s in zip(inner_desc.shape, desc.shape)]
        != [0]
        or name in array_facts.written_containers(sdfg)
    ):
        return None
    index = symbolic.replace_symbols(index, mapping)
    params = dict(zip(entry.map.params, entry.map.range.ranges))
    moving = {str(s) for s in index.free_symbols} & params.keys()
    if len(moving) != 1 or moving & beside or not params.keys() <= moving | beside:
        return None
    (param,) = moving
    begin, end, step = params.pop(param)
    facts = sdfg.facts()
    # With an empty dimension the map stores nothing and declares nothing
    if not all(range_runs(bounds, facts) for bounds in params.values()):
        return None
    coefficients = symbolic.affine_coefficients(index, param)
    if coefficients is None or symbolic.simplify(coefficients[0] * step) not in (1, -1):
        return None
    scale, offset = coefficients
    low, high = (symbolic.simplify(scale * x + offset) for x in (begin, end))
    if symbolic.simplify(scale).is_negative:
        low, high = high, low
    # The premise speaks of values on entry: only a symbol nothing reassigns has the same one there
    if not {str(s) for x in (low, high) for s in x.free_symbols} <= sdfg.symbols.keys() - interstate_bound_names(sdfg):
        return None
    origin = f"declared by the map {entry.map.label}"
    if low == 0 and symbolic.simplify(high - desc.shape[0] + 1) == 0:
        return name, symbolic.Premise(symbolic.PremiseKind.DISTINCT, origin=origin)
    group = symbolic.DistinctGroup.SPAN
    return name, symbolic.Premise(symbolic.PremiseKind.DISTINCT, low, high, group=group, origin=origin)
