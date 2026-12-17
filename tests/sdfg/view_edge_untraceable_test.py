# Reproducer: Tactics item 8 family - a view edge from a scope boundary with no connector cannot
# resolve; get_view_edge/get_view_node return None instead of crashing inside the memlet-path walk.
import warnings

import dace
from dace import Memlet
from dace.sdfg.utils import get_last_view_node, get_view_edge, get_view_node


def test_an_entry_attached_view_edge_does_not_resolve():
    sdfg = dace.SDFG("view_untraceable")
    state = sdfg.add_state("s")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_view("V", [4], dace.float64)
    v = state.add_access("V")
    me, mx = state.add_map("m", {"i": "0:4"})
    v.add_in_connector("views", force=True)
    state.add_edge(me, None, v, "views", Memlet(data="A", subset="0:4"))
    state.add_nedge(mx, v, Memlet())
    assert get_view_edge(state, v) is None
    assert get_view_node(state, v) is None
    assert get_last_view_node(state, v) is None


def test_a_well_formed_view_still_resolves():
    sdfg = dace.SDFG("view_traceable")
    state = sdfg.add_state("s")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_view("V", [4], dace.float64)
    a = state.add_access("A")
    v = state.add_access("V")
    me, mx = state.add_map("m", {"i": "0:4"})
    v.add_in_connector("views", force=True)
    state.add_edge(a, None, v, "views", Memlet(data="A", subset="0:4"))
    state.add_nedge(me, v, Memlet())
    state.add_nedge(mx, v, Memlet())
    assert get_view_node(state, v) is a
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert get_last_view_node(state, v) is a


def test_an_untraceable_view_edge_next_to_a_traceable_one():
    sdfg = dace.SDFG("view_mixed")
    state = sdfg.add_state("s")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_view("V", [4], dace.float64)
    a = state.add_access("A")
    v = state.add_access("V")
    me, mx = state.add_map("m", {"i": "0:4"})
    v.add_in_connector("views", force=True)
    state.add_edge(a, None, v, "views", Memlet(data="A", subset="0:4"))
    state.add_nedge(me, v, Memlet())
    state.add_nedge(mx, v, Memlet())
    assert get_view_node(state, v) is a


if __name__ == "__main__":
    test_an_entry_attached_view_edge_does_not_resolve()
    test_a_well_formed_view_still_resolves()
    test_an_untraceable_view_edge_next_to_a_traceable_one()
    print("view_edge_untraceable_test: ALL TESTS PASSED")
