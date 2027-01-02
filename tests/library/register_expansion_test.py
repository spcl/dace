# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
import pytest

import dace
import dace.library
from dace.transformation import transformation as xf


@dace.library.node
class MyLibNode(dace.nodes.LibraryNode):
    implementations = {}
    default_implementation = "pure"

    def __init__(self, name="MyLibNode", **kwargs):
        super().__init__(name=name, **kwargs)


def test_register_expansion():
    sdfg = dace.SDFG("libtest")
    state = sdfg.add_state()
    n = state.add_node(MyLibNode())

    # Expect KeyError as pure expansion not given
    with pytest.raises(KeyError):
        sdfg()

    @dace.library.register_expansion(MyLibNode, "pure")
    class ExpandMyLibNode(xf.ExpandTransformation):
        environments = []

        @staticmethod
        def expansion(node: MyLibNode, state: dace.SDFGState, sdfg: dace.SDFG, **kwargs):
            return dace.nodes.Tasklet("donothing", code="pass")

    # After registering the expansion, the code should work
    sdfg()


def _make_expansion() -> type[xf.ExpandTransformation]:
    class ExpandToEmptyTasklet(xf.ExpandTransformation):
        environments = []

        @staticmethod
        def expansion(node: dace.nodes.LibraryNode, state: dace.SDFGState, sdfg: dace.SDFG, **kwargs):
            return dace.nodes.Tasklet("donothing", code="pass")

    return dace.library.expansion(ExpandToEmptyTasklet)


def test_reuse_expansion_with_new_pattern_node():
    """An expansion class can be applied again after its matched node was replaced."""
    expansion = _make_expansion()
    sdfg = dace.SDFG("reuse_expansion_with_new_pattern_node")
    state = sdfg.add_state()
    library_nodes = [MyLibNode("first"), MyLibNode("second")]
    state.add_nodes_from(library_nodes)

    for node in library_nodes:
        expansion._match_node = xf.PatternNode(type(node))
        expansion.apply_to(sdfg, verify=False, _match_node=node)

    assert len(state.nodes()) == 2
    assert all(isinstance(node, dace.nodes.Tasklet) for node in state.nodes())


def test_register_used_expansion_for_another_node():
    """An expansion class that was already applied can be registered for another library node."""

    @dace.library.node
    class FirstLibNode(dace.nodes.LibraryNode):
        implementations = {}
        default_implementation = "pure"

    @dace.library.node
    class SecondLibNode(dace.nodes.LibraryNode):
        implementations = {}
        default_implementation = "pure"

    expansion = _make_expansion()
    sdfg = dace.SDFG("register_used_expansion_for_another_node")
    state = sdfg.add_state()
    for node_class in (FirstLibNode, SecondLibNode):
        node_class.register_implementation("pure", expansion)
        node = node_class("node")
        state.add_node(node)
        node.expand(state)

    assert len(state.nodes()) == 2
    assert all(isinstance(node, dace.nodes.Tasklet) for node in state.nodes())


if __name__ == "__main__":
    test_register_expansion()
    test_reuse_expansion_with_new_pattern_node()
    test_register_used_expansion_for_another_node()
