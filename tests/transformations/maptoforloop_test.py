# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A test for the MapToForLoop transformation."""

import numpy as np

import dace
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.dataflow import MapExpansion, MapToForLoop


@dace.program
def map2for(A: dace.float64[20, 20, 20]):
    for k in range(1, 19):
        for i, j in dace.map[0:20, 0:20]:
            with dace.tasklet:
                inp << A[i, j, k]
                inp2 << A[i, j, k - 1]
                out >> A[i, j, k + 1]
                out = inp + inp2


@dace.program
def map2for_scalar_range(A: dace.float64[20], lo: dace.int64, hi: dace.int64):
    for i in dace.map[lo:hi]:
        A[i] = A[i] + 1.0


def test_map2for_overlap():
    A = np.random.rand(20, 20, 20)
    expected = np.copy(A)
    for k in range(1, 19):
        expected[:, :, k + 1] = expected[:, :, k] + expected[:, :, k - 1]

    sdfg = map2for.to_sdfg()
    assert sdfg.apply_transformations([MapExpansion, MapToForLoop]) == 2
    sdfg(A=A)
    assert np.allclose(A, expected)


def test_map2for_scalar_dynamic_range():
    """A dynamic map range read from a ``Scalar`` parameter lowers to that scalar's VALUE.

    ``MapToForLoop`` splices the range into the LoopRegion's init / condition / update statements,
    which are PYTHON source over SDFG names. A ``Scalar`` is emitted as a by-value variable, so
    subscripting it there (``lo[0]``) is not lowerable: the C++ indexes an ``int64_t`` and the
    build fails with ``invalid types 'int64_t[int]' for array subscript``. The statement text is
    asserted too -- a ``Subscript(lo, 0)`` term also poisons every symbolic expression a later
    pass derives from the range, including array shapes, long before any compiler sees it.
    """
    sdfg = map2for_scalar_range.to_sdfg(simplify=True)
    assert sdfg.apply_transformations(MapToForLoop) == 1

    loops = [b for s in sdfg.all_sdfgs_recursive() for b in s.all_control_flow_blocks() if isinstance(b, LoopRegion)]
    assert len(loops) == 1
    statements = [
        loops[0].init_statement.as_string,
        loops[0].loop_condition.as_string,
        loops[0].update_statement.as_string,
    ]
    assert not any("lo[" in s or "hi[" in s for s in statements), statements

    A = np.random.rand(20)
    expected = np.copy(A)
    expected[3:17] += 1.0
    sdfg(A=A, lo=3, hi=17)
    assert np.allclose(A, expected)


def test_lowering_one_map_never_rebuilds_the_cfg_list(monkeypatch):
    """Nesting, the loop region and the inline each rebuilt the CFG list of the whole tree -- six
    whole-tree walks per map, the cost of the canonicalization ``lower`` stage on warpx_field_gather.
    The graph operations keep it exact in place."""
    sdfg = map2for_scalar_range.to_sdfg(simplify=True)
    lists = [sdfg.cfg_list]
    original = dace.sdfg.state.AbstractControlFlowRegion.reset_cfg_list

    def recorded(self):
        result = original(self)
        if sdfg.cfg_list is not lists[-1]:
            lists.append(sdfg.cfg_list)
        return result

    monkeypatch.setattr(dace.sdfg.state.AbstractControlFlowRegion, "reset_cfg_list", recorded)
    assert sdfg.apply_transformations(MapToForLoop) == 1
    assert len(lists) == 1, len(lists)
    assert sdfg.cfg_list == list(sdfg.all_control_flow_regions(recursive=True))
    sdfg.validate()


def test_an_access_node_inside_the_map_is_not_copied_into_itself():
    # Reproducer: CloudSC's GPU offload left ``zlcust -> zlcust`` after lowering; the lane move narrowed one side only
    sdfg = dace.SDFG("written_then_read_in_map")
    sdfg.add_array("A", [5], dace.float64)
    sdfg.add_array("B", [5], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", {"i": "0:5"})
    write = state.add_tasklet("w", {}, {"o"}, "o = i * 2.0")
    read = state.add_tasklet("r", {"x"}, {"y"}, "y = x + 1.0")
    inner = state.add_access("A")
    state.add_nedge(entry, write, dace.Memlet())
    state.add_edge(write, "o", inner, None, dace.Memlet("A[i]"))
    state.add_edge(inner, None, read, "x", dace.Memlet("A[i]"))
    state.add_memlet_path(inner, exit_node, state.add_access("A"), memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(read, exit_node, state.add_access("B"), src_conn="y", memlet=dace.Memlet("B[i]"))
    sdfg.validate()
    assert sdfg.apply_transformations(MapToForLoop) == 1
    sdfg.validate()
    for body in (s for g in sdfg.all_sdfgs_recursive() for s in g.states()):
        assert not any(
            isinstance(e.src, nodes.AccessNode) and isinstance(e.dst, nodes.AccessNode) and e.src.data == e.dst.data
            for e in body.edges()
        )
    A, B = np.zeros(5), np.zeros(5)
    sdfg(A=A, B=B)
    assert np.allclose(A, np.arange(5) * 2.0) and np.allclose(B, np.arange(5) * 2.0 + 1.0)


if __name__ == "__main__":
    test_map2for_overlap()
    test_map2for_scalar_dynamic_range()
    test_an_access_node_inside_the_map_is_not_copied_into_itself()
