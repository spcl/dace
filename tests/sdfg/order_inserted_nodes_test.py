# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An expansion that connects a value the state already has leaves the order of that value's producer alone."""

import dace
from dace.sdfg import nodes
from dace.transformation.transformation import ExpandTransformation


@dace.library.expansion
class ReadsAnEarlierValue(ExpandTransformation):
    """Connects ``value`` as a second input, as a gradient node does with a value of the forward pass."""

    environments = []

    @staticmethod
    def expansion(node, parent_state, parent_sdfg):
        value = next(n for n in parent_state.data_nodes() if n.data == "value")
        node.add_in_connector("b")
        parent_state.add_edge(value, None, node, "b", dace.Memlet("value[0]"))
        return nodes.Tasklet(node.label, set(node.in_connectors), node.out_connectors, "o = a + b")


@dace.library.node
class AddsAnEarlierValue(nodes.LibraryNode):
    implementations = {"pure": ReadsAnEarlierValue}
    default_implementation = "pure"


# Reproducer (never remove): the producer of the earlier value was ordered as a copy the expansion had inserted, and
# the state had a cycle (test_full_training_graph.py::test_two_backward_passes)
def test_the_producer_of_an_earlier_value_gets_no_order():
    sdfg = dace.SDFG("connects_an_earlier_value")
    for name in ("seed", "value", "result"):
        sdfg.add_scalar(name, dace.float64, transient=True)
    state = sdfg.add_state()
    seed, value, result = (state.add_access(name) for name in ("seed", "value", "result"))
    producer = state.add_tasklet("producer", {}, {"o"}, "o = 1")
    state.add_edge(producer, "o", value, None, dace.Memlet("value[0]"))
    later = state.add_tasklet("later", {"i"}, {"o"}, "o = i")
    state.add_edge(value, None, later, "i", dace.Memlet("value[0]"))
    state.add_edge(later, "o", seed, None, dace.Memlet("seed[0]"))
    node = AddsAnEarlierValue("adds", inputs={"a"}, outputs={"o"})
    state.add_edge(seed, None, node, "a", dace.Memlet("seed[0]"))
    state.add_edge(node, "o", result, None, dace.Memlet("result[0]"))

    node.expand(state)

    sdfg.validate()
    assert not state.edges_between(seed, producer)


if __name__ == "__main__":
    test_the_producer_of_an_earlier_value_gets_no_order()
