# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Keep the elements a sequential loop stored in its last iterations in scalars, where the next iterations read them.

``for j: x[j + 1] = f(x[j])`` loads in every iteration what the iteration before it stored, and waits for that store.
GCC's predictive commoning removes the load, but it also loses writes of other threads, so host builds go without it
(``compiler_family.GNU_NO_STORE_RACES``): seidel_2d took 1.6 times and adi 1.4 times as long. Written out, the scalar
costs nothing and touches no element that the loop does not store itself::

    if (<the loop runs>) carried = x[0];
    for j: { carried = f(carried); x[j + 1] = carried; }

The body has to be one state of tasklets and access nodes, or a conditional with an ``else`` whose every branch is one
such state and stores the same element: a scan that treats its first iteration apart. Every write of the array is a
plain store into one element, the same one within an iteration and another one in the next, and what the next iteration
reads is that element. A loop without a conditional may also read the elements stored up to :data:`MAX_DISTANCE`
iterations back (``x[j + 2] = f(x[j])``): one scalar for each, shifted along at the end of the iteration.
Loops inside GPU kernels are left alone: the device compiler builds them.
"""

import copy
from typing import Any, NamedTuple

from ordered_set import OrderedSet

from dace import SDFG, data, dtypes, subsets, symbolic
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg import InterstateEdge, nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, SDFGState
from dace.sdfg.utils import data_in_edges, data_out_edges
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.analysis import loop_analysis

#: The most iterations back a value is carried. Further back, that many independent chains hide the store's latency.
MAX_DISTANCE: int = 8


class Carry(NamedTuple):
    """The array ``name`` whose element ``stored`` (in terms of the loop variable) a later iteration reads through
    ``reads``, keyed by how many iterations later; ``store`` is the last write of an iteration."""

    name: str
    stored: subsets.Range
    store: MultiConnectorEdge[Memlet]
    reads: dict[int, list[MultiConnectorEdge[Memlet]]]


def one_element(subset: subsets.Subset | None) -> subsets.Range | None:
    """``subset`` as a range if it is a single element, else ``None``."""
    if not isinstance(subset, subsets.Range) or any(begin != end for begin, end, _ in subset.ranges):
        return None
    return subset


def at(expression: Any, variable: str, value: Any) -> Any:
    """``expression`` where the loop ``variable`` is ``value``. By name: a symbol's identity holds its type as well."""
    named = {symbol: value for symbol in expression.free_symbols if str(symbol) == variable}
    return symbolic.simplify(expression.subs(named)) if named else expression


def element_at(element: subsets.Range, variable: str, value: Any) -> subsets.Range:
    indices = [at(symbolic.pystr_to_symbolic(begin), variable, value) for begin, _, _ in element.ranges]
    return subsets.Range([(index, index, 1) for index in indices])


def same_element(first: subsets.Range, second: subsets.Range) -> bool:
    return len(first) == len(second) and all(
        symbolic.equal(a[0], b[0]) is True for a, b in zip(first.ranges, second.ranges)
    )


def never_the_same(first: subsets.Range, second: subsets.Range) -> bool:
    """Whether some index of the two elements differs by a constant other than zero."""
    differences = (symbolic.simplify(a[0] - b[0]) for a, b in zip(first.ranges, second.ranges))
    return any(difference.is_number and difference != 0 for difference in differences)


def reaches(state: SDFGState, start: nodes.Node, target: nodes.Node) -> bool:
    return start is target or any(node is target for node in state.bfs_nodes(start))


def find_carry(state: SDFGState, name: str, variable: str, stride: Any) -> Carry | None:
    """How ``state``, the body of a loop over ``variable``, carries elements of ``name`` into later iterations."""
    accesses = [node for node in state.data_nodes() if node.data == name]
    writes = [edge for node in accesses for edge in data_in_edges(state, node)]
    stored = one_element(writes[0].data.get_dst_subset(writes[0], state)) if writes else None
    if stored is None or {str(symbol) for symbol in stored.free_symbols} & state.sdfg.arrays.keys():
        return None
    for edge in writes:
        element = one_element(edge.data.get_dst_subset(edge, state))
        if edge.data.wcr is not None or edge.data.dynamic or element is None or not same_element(element, stored):
            return None
    earlier: dict[int, subsets.Range] = {}
    for distance in range(1, MAX_DISTANCE + 1):
        element = element_at(stored, variable, symbolic.pystr_to_symbolic(variable) - distance * stride)
        if not never_the_same(stored, element):
            return None
        earlier[distance] = element
    reads: dict[int, list[MultiConnectorEdge[Memlet]]] = {}
    for node in accesses:
        for edge in data_out_edges(state, node):
            element = one_element(edge.data.get_src_subset(edge, state))
            if edge.data.wcr is not None:
                return None  # an update of what it writes: a plain read of the scalar would overwrite it
            if element is None or edge.data.dynamic:
                continue
            for distance, before in earlier.items():
                if same_element(element, before):
                    reads.setdefault(distance, []).append(edge)
                    break
    # The value to keep is that of the write every other one comes before
    last = [edge for edge in writes if all(reaches(state, other.dst, edge.dst) for other in writes)]
    if len(last) != 1:
        return None
    source = last[0].src
    scalar_source = isinstance(source, nodes.AccessNode) and isinstance(source.desc(state.sdfg), data.Scalar)
    if not isinstance(source, nodes.Tasklet) and not scalar_source:
        return None
    # A reader of the old element that waits for the new one would read the scalar too late
    if any(reaches(state, source, edge.dst) and edge.dst is not source for edges in reads.values() for edge in edges):
        return None
    return Carry(name, stored, last[0], reads)


def body_states(body: Any) -> list[SDFGState] | None:
    """The states one iteration picks from: ``body`` itself, or one for each branch of a conditional with an ``else``."""
    if isinstance(body, SDFGState):
        return [body]
    if not isinstance(body, ConditionalBlock) or body.branches[-1][0] is not None:
        return None
    if any(len(branch.nodes()) != 1 or not isinstance(branch.nodes()[0], SDFGState) for _, branch in body.branches):
        return None
    return [branch.nodes()[0] for _, branch in body.branches]


def branch_at(block: ConditionalBlock, variable: str, value: Any) -> int | None:
    """The branch of ``block`` that runs where the loop ``variable`` is ``value``, if the conditions alone tell."""
    for index, (condition, _) in enumerate(block.branches):
        if condition is None:
            return index
        holds = at(symbolic.pystr_to_symbolic(condition.as_string), variable, value)
        if holds == True:  # noqa: E712, a sympy boolean
            return index
        if holds != False:  # noqa: E712
            return None
    return None


def rewire(state: SDFGState, value: str, scalars: list[str], carry: Carry) -> None:
    """Read ``scalars`` (the values stored one, two, ... iterations ago) in ``state`` in place of the elements of
    ``carry``, store the element through ``value`` and shift the scalars along once everything has read them."""
    readers: list[list[nodes.Node]] = []
    for distance, scalar in enumerate(scalars, start=1):
        reads = carry.reads.get(distance, [])
        readers.append([edge.dst for edge in reads])
        read = state.add_access(scalar) if reads else None
        for edge in reads:
            memlet = Memlet(data=scalar, subset="0")
            if isinstance(edge.dst, nodes.AccessNode):
                memlet.other_subset = copy.deepcopy(edge.data.get_dst_subset(edge, state))
            state.remove_edge(edge)
            state.add_edge(read, None, edge.dst, edge.dst_conn, memlet)
            if state.degree(edge.src) == 0:
                state.remove_node(edge.src)
    stored = state.add_access(value)
    # A copy is emitted where its source is, so a scalar is overwritten by a copy whose source follows every reader
    later: nodes.AccessNode | None = None
    for index in range(len(scalars) - 1, -1, -1):
        source = stored if index == 0 else state.add_access(scalars[index - 1])
        target = state.add_access(scalars[index])
        memlet = Memlet(data=source.data, subset="0", other_subset="0")
        state.add_edge(source, None, target, None, memlet)
        for reader in readers[index]:
            if reader is not carry.store.src or index > 0:
                state.add_nedge(reader, source, Memlet())
        if later is not None:
            state.add_nedge(later, source, Memlet())
        later = target
    store = carry.store
    state.remove_edge(store)
    state.add_edge(store.src, store.src_conn, stored, None, Memlet(data=value, subset="0"))
    state.add_edge(stored, None, store.dst, None, Memlet(data=carry.name, subset=copy.deepcopy(carry.stored)))


def load_before(loop: LoopRegion, scalar: str, carry: Carry, distance: int, first_read: Any, stride: Any) -> None:
    """Load ``scalar`` ahead of ``loop`` with the element stored ``distance`` iterations before the first one, which
    the iteration at ``first_read`` is the first to read."""
    sdfg = loop.sdfg
    start = loop_analysis.get_init_assignment(loop)
    # A loop that ends before it reads the value may name an element outside the array
    guard = ConditionalBlock(f"{loop.label}_carries")
    first = ControlFlowRegion(f"{loop.label}_first", sdfg=sdfg)
    condition = loop_analysis.header_expression(loop.loop_condition.as_string, loop)
    guard.add_branch(CodeBlock(symbolic.symstr(at(condition, loop.loop_variable, first_read))), first)
    parent = loop.parent_graph
    parent.add_node(guard, is_start_block=parent.start_block is loop, ensure_unique_name=True)
    for edge in parent.in_edges(loop):
        parent.remove_edge(edge)
        parent.add_edge(edge.src, guard, edge.data)
    parent.add_edge(guard, loop, InterstateEdge())
    load = first.add_state(f"{loop.label}_load", is_start_block=True)
    element = element_at(carry.stored, loop.loop_variable, start - distance * stride)
    load.add_nedge(
        load.add_read(carry.name),
        load.add_write(scalar),
        Memlet(data=carry.name, subset=element, other_subset=subsets.Range([(0, 0, 1)])),
    )


@transformation.explicit_cf_compatible
class CarryStoredElement(ppl.Pass):
    """Hold the elements a sequential loop stores and reads in later iterations in scalars (module docstring)."""

    CATEGORY: str = "CPU Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.Descriptors | ppl.Modifies.Nodes | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: the number of elements now carried in a scalar, or ``None`` if there are none."""
        carried = 0
        for nested in list(sdfg.all_sdfgs_recursive()):
            node = nested.parent_nsdfg_node
            if node is not None and is_devicelevel_gpu(nested.parent_sdfg, nested.parent, node):
                continue
            for region in list(nested.all_control_flow_regions()):
                if isinstance(region, LoopRegion):
                    carried += self.carry_in_loop(region)
        if carried:
            sdfg.reset_cfg_list()
        return carried or None

    def carry_in_loop(self, loop: LoopRegion) -> int:
        """Carry what the body of ``loop`` allows, one scalar per array."""
        blocks = loop.nodes()
        variable = loop.loop_variable
        if loop.inverted or not variable or len(blocks) != 1:
            return 0
        states = body_states(blocks[0])
        if states is None or any(
            not isinstance(node, (nodes.Tasklet, nodes.AccessNode)) for state in states for node in state.nodes()
        ):
            return 0
        start, stride = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_stride(loop)
        if start is None or stride is None or not stride.is_number or stride == 0:
            return 0
        arrays = loop.sdfg.arrays
        # A view, or an array that shares its memory, may name the same element under another name
        names = OrderedSet(node.data for state in states for node in state.data_nodes())
        if any(isinstance(arrays[name], (data.View, data.Reference, data.Structure)) for name in names):
            return 0
        carried = 0
        for name in names:
            desc = arrays[name]
            if type(desc) is not data.Array or desc.may_alias or desc.total_size == 1:
                continue
            found = [find_carry(state, name, variable, stride) for state in states]
            carries = [carry for carry in found if carry is not None]
            if len(carries) != len(states) or not any(carry.reads for carry in carries):
                continue
            if not all(same_element(carry.stored, carries[0].stored) for carry in carries):
                continue
            depth = max(distance for carry in carries for distance in carry.reads)
            # A branch that does not read an element must not decide whether it exists
            if depth > 1 and len(states) > 1:
                continue
            # The element before the first store exists only if the first iteration reads it
            loads = all(carry.reads for carry in carries)
            if not loads:
                first = branch_at(blocks[0], variable, start)
                if first is None:
                    continue
                loads = bool(carries[first].reads)
            value, *scalars = [
                loop.sdfg.add_scalar(
                    f"{name}_{role}", desc.dtype, dtypes.StorageType.Register, transient=True, find_new_name=True
                )[0]
                for role in ["stored"] + ["carried"] * depth
            ]
            for state, carry in zip(states, carries):
                rewire(state, value, scalars, carry)
            if loads:
                for distance, scalar in enumerate(scalars, start=1):
                    wait = min(read for read in carries[0].reads if read >= distance) - distance if depth > 1 else 0
                    load_before(loop, scalar, carries[0], distance, start + wait * stride, stride)
            carried += 1
        return carried
