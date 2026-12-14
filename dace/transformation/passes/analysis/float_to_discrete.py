# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Which reassociated floating-point results reach a discrete value: an integer or boolean container, a symbol, or a
branch or loop condition.

A lifted sum or product (a ``Reduce``, a ``Scan``, a WCR write in a map) adds its terms in another order than the
program, so its result may differ in the last bits. Where that result only flows into other floats, the difference
stays a rounding difference. Where it reaches a comparison, a cast to an integer, or a branch, one bit can flip a
discrete outcome (paper condition (d)). ``optimizer.canonicalization.fp_stable`` rules such a flow: ``true`` (the
default) warns and continues -- the caller asserts the outcome is stable, which is why the CPF header states the
assertion instead of the lift refusing (refusing would serialize every ``while norm > tol``); ``false`` raises,
refusing to continue.

The analysis is static and flow-insensitive: one influence graph over the containers and symbols of every SDFG in the
nest, where a code node's outputs depend on all of its inputs, and one reachability walk from the sources, skipped
outright when there is none. Each invocation is one full traversal of the nest; that overhead is the accepted cost,
and no cache or second framework is kept for it. A canonicalize-then-render CPF flow may report the same flow twice
under an ``always`` warnings filter; the default filter coalesces identical warnings at one location, so that residual
is accepted too.
"""

import warnings
from collections import deque
from dataclasses import dataclass, field

import numpy as np

import dace
from dace import dtypes, properties
from dace.config import Config
from dace.frontend.operations import detect_reduction_type
from dace.libraries.standard.nodes.reduce import Reduce
from dace.libraries.standard.nodes.scan import Scan, ScanOp
from dace.ordered import OrderedSet
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation

#: A container or symbol: the SDFG it belongs to and its name there.
Key = tuple[int, str]

#: Reductions whose result does not depend on the order of the terms, even in floating point.
EXACT_REDUCTIONS = (dtypes.ReductionType.Min, dtypes.ReductionType.Max)
EXACT_SCANS = (ScanOp.MIN, ScanOp.MAX)


@dataclass
class FloatToDiscrete:
    """A reassociated float result and the discrete values it reaches."""

    source: str
    sinks: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        return f"{self.source} -> {', '.join(self.sinks)}"


def inexact(sdfg: dace.SDFG, name: str) -> bool:
    """Whether ``name`` is a floating-point or complex container of ``sdfg``."""
    desc = sdfg.arrays.get(name)
    if desc is None:
        return False
    try:
        return np.issubdtype(desc.dtype.type, np.inexact)
    except (TypeError, AttributeError):
        # numpy cannot read the dtype (a struct's ``ctypes.Structure``, say): the container holds no float result.
        return False


def reassociated(wcr: str | None) -> bool:
    """Whether a reduction with ``wcr`` reorders terms in a way floating point notices."""
    return wcr is not None and detect_reduction_type(wcr) not in EXACT_REDUCTIONS


def out_data(state: dace.SDFGState, node: nodes.Node) -> list[str]:
    return [e.data.data for e in state.out_edges(node) if not e.data.is_empty()]


def code_names(code: CodeBlock | None) -> set[str]:
    return set() if code is None else set(map(str, code.get_free_symbols()))


class InfluenceGraph:
    """Containers and symbols of a nest of SDFGs, an edge from each to the values it flows into, and the sources and
    the discrete control uses (branch and loop conditions) on the way."""

    def __init__(self) -> None:
        self.flows: dict[Key, OrderedSet[Key]] = {}
        self.sources: OrderedSet[Key] = OrderedSet()
        self.decides: dict[Key, OrderedSet[str]] = {}
        self.sdfgs: dict[int, dace.SDFG] = {}

    def flow(self, src: Key, dst: Key) -> None:
        self.flows.setdefault(src, OrderedSet()).add(dst)

    def decide(self, sdfg: dace.SDFG, names: set[str], what: str) -> None:
        for name in sorted(names):
            self.decides.setdefault((sdfg.cfg_id, name), OrderedSet()).add(what)

    def add_state(self, sdfg: dace.SDFG, state: dace.SDFGState) -> None:
        sid = sdfg.cfg_id
        for node in state.nodes():
            if isinstance(node, nodes.AccessNode):
                for edge in state.out_edges(node):
                    if isinstance(edge.dst, nodes.AccessNode) and not edge.data.is_empty():
                        self.flow((sid, node.data), (sid, edge.dst.data))
            elif isinstance(node, nodes.MapEntry):
                for edge in state.in_edges(node):
                    if edge.dst_conn and not edge.dst_conn.startswith("IN_") and not edge.data.is_empty():
                        self.flow((sid, edge.data.data), (sid, edge.dst_conn))
                        self.decide(sdfg, {edge.dst_conn}, f"the range of map {node.map.label}")
            elif isinstance(node, nodes.NestedSDFG):
                inner = node.sdfg.cfg_id
                for edge in state.in_edges(node):
                    if not edge.data.is_empty():
                        self.flow((sid, edge.data.data), (inner, edge.dst_conn))
                for edge in state.out_edges(node):
                    if not edge.data.is_empty():
                        self.flow((inner, edge.src_conn), (sid, edge.data.data))
                for inner_name, value in node.symbol_mapping.items():
                    for name in map(str, dace.symbolic.pystr_to_symbolic(value).free_symbols):
                        self.flow((sid, name), (inner, inner_name))
            elif isinstance(node, nodes.CodeNode):
                reads = [e.data.data for e in state.in_edges(node) if not e.data.is_empty()]
                reads += sorted(map(str, node.free_symbols))
                for read in reads:
                    for written in out_data(state, node):
                        self.flow((sid, read), (sid, written))
                if (isinstance(node, Reduce) and reassociated(node.wcr)) or (
                    isinstance(node, Scan) and node.op not in EXACT_SCANS
                ):
                    self.sources.update((sid, name) for name in out_data(state, node) if inexact(sdfg, name))
        # A WCR write in a map adds its terms in the order the iterations run
        for edge in state.edges():
            if (
                reassociated(edge.data.wcr)
                and isinstance(edge.dst, nodes.AccessNode)
                and isinstance(edge.src, nodes.MapExit)
                and inexact(sdfg, edge.dst.data)
            ):
                self.sources.add((sid, edge.dst.data))

    def add_sdfg(self, sdfg: dace.SDFG) -> None:
        self.sdfgs[sdfg.cfg_id] = sdfg
        sid = sdfg.cfg_id
        for edge in sdfg.all_interstate_edges():
            for target, value in edge.data.assignments.items():
                for name in map(str, dace.symbolic.free_symbols_and_functions(value) | dace.symbolic.arrays(value)):
                    self.flow((sid, name), (sid, target))
            if not edge.data.is_unconditional():
                self.decide(sdfg, code_names(edge.data.condition), f"the branch {edge.src.label} -> {edge.dst.label}")
        for region in sdfg.all_control_flow_regions():
            if isinstance(region, LoopRegion):
                self.decide(sdfg, code_names(region.loop_condition), f"the condition of loop {region.label}")
                for statement in (region.init_statement, region.update_statement):
                    for name in code_names(statement):
                        self.flow((sid, name), (sid, region.loop_variable))
            elif isinstance(region, ConditionalBlock):
                for condition, _ in region.branches:
                    self.decide(sdfg, code_names(condition), f"the branch {region.label}")
        for state in sdfg.states():
            self.add_state(sdfg, state)

    def discrete(self, key: Key) -> list[str]:
        """What makes ``key`` a discrete value: its integer or boolean type, being a symbol, or a condition it
        decides."""
        sdfg = self.sdfgs[key[0]]
        desc = sdfg.arrays.get(key[1])
        found = list(self.decides.get(key, ()))
        if desc is None:
            # Not a container: an SDFG symbol, an interstate assignment or a map's dynamic range input, all integers
            found.append(f"symbol {key[1]}")
        elif not inexact(sdfg, key[1]):
            found.append(f"{key[1]} ({desc.dtype.to_string()})")
        return found

    def reached_from(self, source: Key) -> list[str]:
        seen: OrderedSet[Key] = OrderedSet([source])
        queue = deque([source])
        sinks: OrderedSet[str] = OrderedSet()
        while queue:
            key = queue.popleft()
            sinks.update(self.discrete(key))
            for nxt in self.flows.get(key, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        return list(sinks)


@properties.make_properties
@transformation.explicit_cf_compatible
class FloatToDiscreteFlow(ppl.Pass):
    """Names every reassociated float result that reaches a discrete value (module docstring)."""

    CATEGORY: str = "Analysis"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nothing

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.CFG | ppl.Modifies.Nodes | ppl.Modifies.Memlets | ppl.Modifies.Edges))

    def apply_pass(self, sdfg: dace.SDFG, pipeline_results: dict) -> list[FloatToDiscrete]:
        graph = InfluenceGraph()
        for nested in sdfg.all_sdfgs_recursive():
            graph.add_sdfg(nested)
        found = []
        for source in graph.sources:
            sinks = graph.reached_from(source)
            if sinks:
                found.append(FloatToDiscrete(source[1], sinks))
        # fp_stable rules a flow that reaches a discrete value: true (the default) warns and continues; false raises,
        # refusing to continue -- never rolling back nor permitting a lift already performed.
        if found:
            report = (
                f"{sdfg.name}: the reassociated floating-point result(s) {', '.join(map(str, found))} reach a "
                "discrete value (an integer or boolean container, a symbol, or a branch or loop condition), so the "
                "outcome may depend on the summation order"
            )
            if Config.get_bool("optimizer", "canonicalization", "fp_stable"):
                warnings.warn(report + "; continuing (optimizer.canonicalization.fp_stable is true)")
            else:
                raise RuntimeError(report + "; refusing to continue (optimizer.canonicalization.fp_stable is false)")
        return found
