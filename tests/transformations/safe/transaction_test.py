# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests that a transaction that is rolled back leaves the SDFG exactly as it was: the same serialized program, and the
same objects in the same order inside every graph.
"""

import random
from collections.abc import Callable
from typing import Any

import pytest

import dace
from dace import SDFG, InterstateEdge, Memlet, SDFGState, journal, serialize, subsets, symbolic
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.replace import replace_datadesc_names
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.safe import RollbackError, Transaction


def add_scaling_map(state: SDFGState, source: str, destination: str, label: str) -> None:
    """Adds a map that writes twice each element of one array into another one."""
    state.add_mapped_tasklet(
        label,
        {"i": "0:20"},
        {"value": Memlet(f"{source}[i]")},
        "result = 2 * value",
        {"result": Memlet(f"{destination}[i]")},
        external_edges=True,
    )


def make_nested_program(name: str) -> SDFG:
    """Builds the SDFG of a nested SDFG node, which scales ``x`` into ``y``."""
    nested = SDFG(name)
    nested.add_array("x", [20], dace.float64)
    nested.add_array("y", [20], dace.float64)
    add_scaling_map(nested.add_state("scale", is_start_block=True), "x", "y", "scale_nested")
    return nested


def make_program() -> SDFG:
    """Builds an SDFG with a structure, a nested SDFG, a loop region and a conditional block."""
    sdfg = SDFG("transaction_program")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_array("B", [20], dace.float64)
    sdfg.add_transient("intermediate", [20], dace.float64)
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_symbol("k", dace.int32)
    record = dace.data.Structure(
        {"values": dace.data.Array(dace.float64, [20]), "count": dace.data.Scalar(dace.int32)}, name="Record"
    )
    sdfg.add_datadesc("record", record)

    first = sdfg.add_state("first", is_start_block=True)
    add_scaling_map(first, "A", "intermediate", "scale_first")

    second = sdfg.add_state_after(first, "second")
    nested_node = second.add_nested_sdfg(make_nested_program("nested_program"), {"x"}, {"y"})
    second.add_edge(second.add_read("intermediate"), None, nested_node, "x", Memlet("intermediate[0:20]"))
    second.add_edge(nested_node, "y", second.add_write("B"), None, Memlet("B[0:20]"))

    loop = LoopRegion("loop", "k < N", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(second, loop, InterstateEdge(assignments={"N": "N + 0"}))
    add_scaling_map(loop.add_state("body", is_start_block=True), "B", "intermediate", "scale_in_loop")

    conditional = ConditionalBlock("choice")
    sdfg.add_node(conditional)
    sdfg.add_edge(loop, conditional, InterstateEdge())
    branch = ControlFlowRegion("branch", sdfg=sdfg)
    conditional.add_branch(CodeBlock("N > 5"), branch)
    add_scaling_map(branch.add_state("in_branch", is_start_block=True), "intermediate", "B", "scale_in_branch")
    sdfg.validate()
    return sdfg


def identities(elements: Any) -> list[int]:
    """Returns the identities of a sequence of objects, in order."""
    return [id(element) for element in elements]


def graph_internals(graph: Any) -> list[Any]:
    """Describes the nodes and edges of a graph as the graph stores them: which objects, and in which order."""
    graph_nodes = graph.nodes()
    return [
        identities(graph_nodes),
        [graph.node_id(node) for node in graph_nodes],
        [(id(edge), id(edge.src), id(edge.dst), id(edge.data)) for edge in graph.edges()],
        [(identities(graph.in_edges(node)), identities(graph.out_edges(node))) for node in graph_nodes],
        [(graph.in_degree(node), graph.out_degree(node)) for node in graph_nodes],
        identities(graph.nx.nodes),
        # An edge of a networkx graph is (source, destination), followed by the key in a multigraph
        [(id(edge[0]), id(edge[1]), edge[2:]) for edge in graph.nx.edges],
    ]


def internals(sdfg: SDFG) -> list[Any]:
    """
    Describes the state of an SDFG that its serialized form does not show: the identity and order of the objects in
    every graph, the networkx graphs, the pointers to parents, the list of control flow graphs and the cached scopes.
    """
    result: list[Any] = []
    for nested in sdfg.all_sdfgs_recursive():
        result.append(
            [
                "sdfg",
                id(nested),
                list(nested.arrays.keys()),
                identities(nested.arrays.values()),
                list(nested.symbols.items()),
                id(nested.parent),
                id(nested.parent_sdfg),
                id(nested.parent_nsdfg_node),
            ]
        )
        for region in nested.all_control_flow_regions():
            entry = ["region", id(region), id(region.sdfg), id(region.parent_graph), sorted(region._labels)]
            entry.append(identities(region.cfg_list))
            entry.append(region.cfg_id)
            if isinstance(region, ConditionalBlock):
                entry.append([(str(condition), id(branch)) for condition, branch in region.branches])
            else:
                entry.append(graph_internals(region))
                entry.append(id(region.start_block) if region.number_of_nodes() > 0 else None)
            result.append(entry)
        for state in nested.states():
            scopes = state.scope_dict()
            result.append(
                [
                    "state",
                    id(state),
                    id(state.sdfg),
                    id(state.parent_graph),
                    graph_internals(state),
                    [id(scopes[node]) for node in state.nodes()],
                    [(dict(node.in_connectors), dict(node.out_connectors)) for node in state.nodes()],
                ]
            )
    return result


def fingerprint(sdfg: SDFG) -> tuple[str, list[Any]]:
    """Returns the serialized SDFG together with its internal state."""
    return serialize.dumps(sdfg.to_json()), internals(sdfg)


# ----------------------------------------------------------------------------------------------------------------------
# Changes. Each takes the SDFG and a random number generator, picks where to apply itself, and uses the ordinary
# methods of DaCe. A change may fail with an exception on an unsuitable pick; the journal has to cope with that too.


def all_states(sdfg: SDFG) -> list[SDFGState]:
    return [state for nested in sdfg.all_sdfgs_recursive() for state in nested.states()]


def all_regions(sdfg: SDFG) -> list[ControlFlowRegion]:
    return [
        region
        for nested in sdfg.all_sdfgs_recursive()
        for region in nested.all_control_flow_regions()
        if not isinstance(region, ConditionalBlock)
    ]


def add_access_node(sdfg: SDFG, rng: random.Random) -> None:
    state = rng.choice(all_states(sdfg))
    state.add_access(rng.choice(sorted(state.sdfg.arrays.keys())))


def add_tasklet_with_edge(sdfg: SDFG, rng: random.Random) -> None:
    state = rng.choice(all_states(sdfg))
    name = rng.choice(sorted(state.sdfg.arrays.keys()))
    tasklet = state.add_tasklet("added", {"value"}, {"result"}, "result = value + 1")
    state.add_edge(state.add_read(name), None, tasklet, "value", Memlet(f"{name}[0]"))
    state.add_edge(tasklet, "result", state.add_write(name), None, Memlet(f"{name}[1]"))


def add_edge_between_existing_nodes(sdfg: SDFG, rng: random.Random) -> None:
    state = rng.choice(all_states(sdfg))
    state.add_nedge(rng.choice(state.nodes()), rng.choice(state.nodes()), Memlet())


def remove_dataflow_node(sdfg: SDFG, rng: random.Random) -> None:
    state = rng.choice(all_states(sdfg))
    state.remove_node(rng.choice(state.nodes()))


def remove_dataflow_edge(sdfg: SDFG, rng: random.Random) -> None:
    state = rng.choice(all_states(sdfg))
    state.remove_edge(rng.choice(state.edges()))


def remove_edge_and_its_connectors(sdfg: SDFG, rng: random.Random) -> None:
    state = rng.choice(all_states(sdfg))
    edge = rng.choice(state.edges())
    state.remove_edge(edge)
    if edge.src_conn is not None:
        edge.src.remove_out_connector(edge.src_conn)
    if edge.dst_conn is not None:
        edge.dst.remove_in_connector(edge.dst_conn)


def add_connectors(sdfg: SDFG, rng: random.Random) -> None:
    state = rng.choice(all_states(sdfg))
    node = rng.choice(state.nodes())
    node.add_in_connector("added_input", dace.float64)
    node.add_out_connector("added_output", dace.float64)


def replace_memlet(sdfg: SDFG, rng: random.Random) -> None:
    state = rng.choice(all_states(sdfg))
    edge = rng.choice(state.edges())
    edge.data = Memlet(f"{rng.choice(sorted(state.sdfg.arrays.keys()))}[3]")


def change_memlet_properties(sdfg: SDFG, rng: random.Random) -> None:
    state = rng.choice(all_states(sdfg))
    memlet = rng.choice(state.edges()).data
    memlet.subset = subsets.Range([(1, 4, 1)])
    memlet.wcr = "lambda old, new: old + new"
    memlet.dynamic = True


def change_node_properties(sdfg: SDFG, rng: random.Random) -> None:
    state = rng.choice(all_states(sdfg))
    node = rng.choice(state.nodes())
    if isinstance(node, nodes.Tasklet):
        node.code = CodeBlock("result = 3 * value")
        node.label = "changed"
    elif isinstance(node, nodes.MapEntry):
        node.map.range = subsets.Range([(2, 9, 1)])
        node.map.schedule = dace.ScheduleType.Sequential
        node.map.params = ["j"]
    elif isinstance(node, nodes.AccessNode):
        node.data = rng.choice(sorted(state.sdfg.arrays.keys()))
    elif isinstance(node, nodes.NestedSDFG):
        node.symbol_mapping = {"extra": 1}


def change_values_in_place(sdfg: SDFG, rng: random.Random) -> None:
    """Changes values that properties hold, after reporting them, as the transaction requires."""
    state = rng.choice(all_states(sdfg))
    node = rng.choice(state.nodes())
    if isinstance(node, nodes.MapEntry):
        journal.touch(node.map.params, node.map.range, node.map.range.ranges)
        node.map.params.append("extra")
        node.map.range.ranges.append((0, 3, 1))
    elif isinstance(node, nodes.NestedSDFG):
        journal.touch(node.symbol_mapping)
        node.symbol_mapping["added"] = 5
    elif isinstance(node, nodes.Tasklet):
        journal.touch(node.code)
        node.code.as_string = "result = value - 1"
    edges = sdfg.all_interstate_edges()
    edge = rng.choice(list(edges))
    journal.touch(edge.data.assignments)
    edge.data.assignments["k"] = "k + 2"


def change_descriptor(sdfg: SDFG, rng: random.Random) -> None:
    nested = rng.choice(list(sdfg.all_sdfgs_recursive()))
    descriptor = nested.arrays[rng.choice(sorted(nested.arrays.keys()))]
    descriptor.transient = not descriptor.transient
    descriptor.storage = dace.StorageType.CPU_Heap
    descriptor.lifetime = dace.AllocationLifetime.SDFG
    if isinstance(descriptor, dace.data.Array):
        descriptor.shape = (30,)


def add_and_remove_descriptors(sdfg: SDFG, rng: random.Random) -> None:
    nested = rng.choice(list(sdfg.all_sdfgs_recursive()))
    nested.add_transient("added", [5], dace.int32, find_new_name=True)
    nested.add_scalar("added_scalar", dace.int64, transient=True, find_new_name=True)
    nested.remove_data(rng.choice(sorted(nested.arrays.keys())), validate=False)


def add_and_remove_symbols(sdfg: SDFG, rng: random.Random) -> None:
    nested = rng.choice(list(sdfg.all_sdfgs_recursive()))
    nested.add_symbol("added_symbol", dace.int64, find_new_name=True)
    nested.remove_symbol(rng.choice(sorted(nested.symbols.keys())))


def add_state(sdfg: SDFG, rng: random.Random) -> None:
    region = rng.choice(all_regions(sdfg))
    if region.number_of_nodes() > 0 and rng.random() < 0.7:
        block = rng.choice(region.nodes())
        if rng.random() < 0.5:
            region.add_state_after(block, "added_after")
        else:
            region.add_state_before(block, "added_before")
    else:
        add_scaling_map(region.add_state("added", is_start_block=rng.random() < 0.3), "A", "B", "added_map")


def add_regions(sdfg: SDFG, rng: random.Random) -> None:
    region = rng.choice(all_regions(sdfg))
    loop = LoopRegion("added_loop", "k < 3", "k", "k = 0", "k = k + 1")
    region.add_node(loop, ensure_unique_name=True)
    loop.add_state("added_body", is_start_block=True)
    conditional = ConditionalBlock("added_choice")
    region.add_node(conditional, ensure_unique_name=True)
    region.add_edge(loop, conditional, InterstateEdge(condition="N > 1"))
    for condition in ("N > 2", None):
        branch = ControlFlowRegion("added_branch", sdfg=region.sdfg)
        conditional.add_branch(condition, branch)
        branch.add_state("added_in_branch", is_start_block=True)
    conditional.remove_branch(branch)


def add_nested_sdfg(sdfg: SDFG, rng: random.Random) -> None:
    state = rng.choice(all_states(sdfg))
    node = state.add_nested_sdfg(make_nested_program("added_nested"), {"x"}, {"y"})
    state.add_edge(state.add_read("A"), None, node, "x", Memlet("A[0:20]"))


def remove_block(sdfg: SDFG, rng: random.Random) -> None:
    region = rng.choice(all_regions(sdfg))
    region.remove_node(rng.choice(region.nodes()))


def change_start_block(sdfg: SDFG, rng: random.Random) -> None:
    region = rng.choice(all_regions(sdfg))
    region.start_block = rng.randrange(region.number_of_nodes())


def add_interstate_edge(sdfg: SDFG, rng: random.Random) -> None:
    region = rng.choice(all_regions(sdfg))
    region.add_edge(
        rng.choice(region.nodes()),
        rng.choice(region.nodes()),
        InterstateEdge(condition="N > 3", assignments={"k": "1"}),
    )


def remove_interstate_edge(sdfg: SDFG, rng: random.Random) -> None:
    region = rng.choice(all_regions(sdfg))
    region.remove_edge(rng.choice(region.edges()))


def change_control_flow_properties(sdfg: SDFG, rng: random.Random) -> None:
    edge = rng.choice(list(sdfg.all_interstate_edges()))
    edge.data.condition = CodeBlock("N > 7")
    edge.data.assignments = {"k": "k + 1"}
    region = rng.choice(all_regions(sdfg))
    if isinstance(region, LoopRegion):
        region.loop_condition = CodeBlock("k < 2 * N")
        region.update_statement = CodeBlock("k = k + 3")
    state = rng.choice(all_states(sdfg))
    state.label = "renamed"
    state.nosync = not state.nosync


CHANGES: list[Callable[[SDFG, random.Random], None]] = [
    add_access_node,
    add_tasklet_with_edge,
    add_edge_between_existing_nodes,
    remove_dataflow_node,
    remove_dataflow_edge,
    remove_edge_and_its_connectors,
    add_connectors,
    replace_memlet,
    change_memlet_properties,
    change_node_properties,
    change_values_in_place,
    change_descriptor,
    add_and_remove_descriptors,
    add_and_remove_symbols,
    add_state,
    add_regions,
    add_nested_sdfg,
    remove_block,
    change_start_block,
    add_interstate_edge,
    remove_interstate_edge,
    change_control_flow_properties,
]


def apply_random_changes(sdfg: SDFG, rng: random.Random, count: int) -> int:
    """
    Applies randomly chosen changes to an SDFG.

    :return: The number of changes that went through without an exception.
    """
    succeeded = 0
    for _ in range(count):
        change = rng.choice(CHANGES)
        try:
            change(sdfg, rng)
            succeeded += 1
        except Exception:  # An unsuitable random pick may fail in any way
            pass
    return succeeded


# ----------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("change", CHANGES, ids=lambda change: change.__name__)
def test_rollback_of_one_kind_of_change(change: Callable[[SDFG, random.Random], None]):
    """Each kind of change on its own, so that a failure names the change that is not undone."""
    applied = 0
    for seed in range(12):
        sdfg = make_program()
        before = fingerprint(sdfg)
        rng = random.Random(seed)
        with Transaction(sdfg) as transaction:
            for _ in range(3):
                try:
                    change(sdfg, rng)
                    applied += 1
                except Exception:  # An unsuitable random pick may fail in any way
                    pass
            transaction.rollback()
        assert fingerprint(sdfg) == before
        sdfg.validate()
    assert applied > 0


@pytest.mark.parametrize("seed", range(40))
def test_rollback_of_random_changes(seed: int):
    sdfg = make_program()
    before = fingerprint(sdfg)
    rng = random.Random(seed)
    with Transaction(sdfg, check_rollback=True) as transaction:
        assert apply_random_changes(sdfg, rng, 25) > 0
        assert serialize.dumps(sdfg.to_json()) != before[0]
        transaction.rollback()
    assert fingerprint(sdfg) == before
    sdfg.validate()


@pytest.mark.parametrize("seed", range(20))
def test_rollback_of_inner_transaction(seed: int):
    """An inner transaction returns to the moment at which it began; the outer one to the very beginning."""
    sdfg = make_program()
    before = fingerprint(sdfg)
    rng = random.Random(seed)
    with Transaction(sdfg) as outer:
        apply_random_changes(sdfg, rng, 10)
        serialized_in_between = serialize.dumps(sdfg.to_json())
        with Transaction(sdfg) as inner:
            apply_random_changes(sdfg, rng, 10)
            inner.rollback()
        assert serialize.dumps(sdfg.to_json()) == serialized_in_between
        with Transaction(sdfg):
            # Kept by the inner transaction, undone by the outer one
            apply_random_changes(sdfg, rng, 10)
        apply_random_changes(sdfg, rng, 5)
        outer.rollback()
    assert fingerprint(sdfg) == before
    sdfg.validate()


def names_in_program(sdfg: SDFG) -> list[str]:
    """Returns the names of the containers, symbols and map parameters of an SDFG and its nested SDFGs."""
    names: set[str] = set()
    for nested in sdfg.all_sdfgs_recursive():
        names |= nested.arrays.keys() | nested.symbols.keys()
        for state in nested.states():
            for node in state.nodes():
                if isinstance(node, nodes.MapEntry):
                    names |= set(node.map.params)
    return sorted(name for name in names if "." not in name)


def rename_everywhere(sdfg: SDFG, name: str) -> None:
    sdfg.replace(name, name + "_renamed")


def replace_by_expression(sdfg: SDFG, name: str) -> None:
    sdfg.replace_dict({name: f"({name}_other + 1)"})


def swap_with_symbol(sdfg: SDFG, name: str) -> None:
    symbolic.safe_replace({name: "N", "N": name}, sdfg.replace_dict)


def rename_in_every_state(sdfg: SDFG, name: str) -> None:
    for state in all_states(sdfg):
        state.replace(name, name + "_renamed")


def rename_descriptor(sdfg: SDFG, name: str) -> None:
    replace_datadesc_names(sdfg, {name: name + "_renamed"})


def rename_in_control_flow(sdfg: SDFG, name: str) -> None:
    for nested in sdfg.all_sdfgs_recursive():
        for region in nested.all_control_flow_regions():
            region.replace_meta_accesses({name: name + "_renamed"})


REPLACEMENTS: list[Callable[[SDFG, str], None]] = [
    rename_everywhere,
    replace_by_expression,
    swap_with_symbol,
    rename_in_every_state,
    rename_descriptor,
    rename_in_control_flow,
]


@pytest.mark.parametrize("replacement", REPLACEMENTS, ids=lambda replacement: replacement.__name__)
def test_rollback_of_replacement(replacement: Callable[[SDFG, str], None]):
    """
    The functions that replace names rewrite ranges, code and dictionaries in place. They are applied to every name
    of the program; a replacement that makes no sense for a name may fail, and is rolled back all the same.
    """
    applied = 0
    for name in names_in_program(make_program()):
        sdfg = make_program()
        before = fingerprint(sdfg)
        with Transaction(sdfg) as transaction:
            try:
                replacement(sdfg, name)
                applied += 1
            except (TypeError, ValueError, KeyError, SyntaxError):
                pass
            transaction.rollback()
        assert fingerprint(sdfg) == before, name
    assert applied > 0


def records_without_change(transaction: Transaction) -> list[Any]:
    """
    Returns the objects that a transaction recorded without a reason: their attributes and items are what they were,
    and none of the values they hold was itself recorded and changed (as a memlet holds the subset that was rewritten).
    """
    first_states = {id(entry[1]): entry for entry in transaction.journal.log if entry[0] == journal.STATE}

    def changed(element: Any, visiting: frozenset[int] = frozenset()) -> bool:
        _, _, attributes, items = first_states[id(element)]
        if attributes is not None:
            current = vars(element)
            if attributes.keys() != current.keys() or any(current[name] is not attributes[name] for name in current):
                return True
            held = list(current.values())
            # A subset keeps its ranges in a list of its own, and reports that list
            held.extend(
                part for value in current.values() if isinstance(value, subsets.Subset) for part in vars(value).values()
            )
            for value in held:
                if id(value) in first_states and id(value) not in visiting and changed(value, visiting | {id(element)}):
                    return True
        if isinstance(element, dict):
            return list(element.items()) != list(items.items())
        if isinstance(element, (list, set)):
            return element != items
        return False

    return [entry[1] for entry in first_states.values() if not changed(entry[1])]


@pytest.mark.parametrize("replacement", [rename_everywhere, replace_by_expression, rename_in_every_state])
def test_replacement_records_only_what_it_changes(replacement: Callable[[SDFG, str], None]):
    """
    What a replacement adds to the journal, and what a rollback has to put back, is in proportion to what the
    replacement changes, and not to the size of the SDFG it searches.
    """
    applied = 0
    for name in names_in_program(make_program()) + ["a_name_that_occurs_nowhere"]:
        sdfg = make_program()
        with Transaction(sdfg) as transaction:
            try:
                replacement(sdfg, name)
            except (TypeError, ValueError, KeyError, SyntaxError):
                transaction.rollback()
                continue
            applied += 1
            assert records_without_change(transaction) == [], name
            if name == "a_name_that_occurs_nowhere":
                assert transaction.journal.log == []
            transaction.rollback()
    assert applied > 2


def test_transaction_lists_what_a_replacement_reached():
    sdfg = make_program()
    loop = next(block for block in sdfg.nodes() if isinstance(block, LoopRegion))
    interstate_edge = next(edge.data for edge in sdfg.edges() if edge.data.assignments)
    with Transaction(sdfg) as transaction:
        sdfg.replace("N", "size")
        reached = transaction.touched()
        transaction.rollback()
        assert transaction.touched() == []
    # The symbol is declared by the SDFG, read by the loop condition and by an assignment on an interstate edge
    for element in (sdfg.symbols, loop.loop_condition, interstate_edge.assignments):
        assert any(element is reached_element for reached_element in reached)
    # Only what changes is listed: the condition of that edge and the states of this program do not mention the symbol
    assert not any(
        isinstance(reached_element, (InterstateEdge, SDFGState, nodes.Node, Memlet)) for reached_element in reached
    )


def test_exception_rolls_back():
    sdfg = make_program()
    before = fingerprint(sdfg)
    with pytest.raises(KeyError, match="stop"):
        with Transaction(sdfg):
            apply_random_changes(sdfg, random.Random(0), 10)
            raise KeyError("stop")
    assert fingerprint(sdfg) == before
    assert journal.open_journals == 0


def test_changes_are_kept_without_rollback():
    sdfg = make_program()
    before = serialize.dumps(sdfg.to_json())
    with Transaction(sdfg):
        state = sdfg.add_state_after(sdfg.start_block, "kept")
        state.add_access("A")
        sdfg.add_transient("kept_container", [2], dace.int32)
        serialized_inside = serialize.dumps(sdfg.to_json())
    assert serialize.dumps(sdfg.to_json()) == serialized_inside
    assert serialized_inside != before
    assert "kept_container" in sdfg.arrays
    assert journal.open_journals == 0


def test_unreported_change_is_detected():
    """A value that is changed in place without a report is not restored; ``check_rollback`` finds that."""
    sdfg = make_program()
    edge = next(iter(sdfg.all_interstate_edges()))
    with pytest.raises(RollbackError):
        with Transaction(sdfg, check_rollback=True) as transaction:
            edge.data.assignments["unreported"] = "1"
            transaction.rollback()


def test_changes_outside_a_transaction_are_not_recorded():
    sdfg = make_program()
    assert journal.open_journals == 0
    assert journal.active_journal.get() is None
    state = sdfg.add_state("outside")
    state.add_access("A")
    assert journal.open_journals == 0


if __name__ == "__main__":
    for change_function in CHANGES:
        test_rollback_of_one_kind_of_change(change_function)
    for seed_value in range(40):
        test_rollback_of_random_changes(seed_value)
    for seed_value in range(20):
        test_rollback_of_inner_transaction(seed_value)
    for replacement_function in REPLACEMENTS:
        test_rollback_of_replacement(replacement_function)
    for replacement_function in (rename_everywhere, replace_by_expression, rename_in_every_state):
        test_replacement_records_only_what_it_changes(replacement_function)
    test_transaction_lists_what_a_replacement_reached()
    test_exception_rolls_back()
    test_changes_are_kept_without_rollback()
    test_unreported_change_is_detected()
    test_changes_outside_a_transaction_are_not_recorded()
