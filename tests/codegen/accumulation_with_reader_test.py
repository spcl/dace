# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests maps that accumulate into a container and access it again in the same iteration, so that an access node of the
container is in the map. The accumulation must remain atomic, and the container must not be copied to itself.
"""

import numpy as np
import pytest

import dace

SIZE = 100000


def _accumulate_and_read(name: str) -> dace.SDFG:
    sdfg = dace.SDFG(name)
    sdfg.add_array("total", [1], dace.float64)
    sdfg.add_array("values", [SIZE], dace.float64)
    sdfg.add_array("result", [SIZE], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("accumulate", {"i": f"0:{SIZE}"})
    add = state.add_tasklet("add", {"value"}, {"sum"}, "sum = value")
    read = state.add_tasklet("read", {"current"}, {"out"}, "out = current")
    inner = state.add_access("total")
    sum_memlet = "lambda x, y: x + y"
    state.add_memlet_path(state.add_read("values"), entry, add, dst_conn="value", memlet=dace.Memlet("values[i]"))
    state.add_edge(add, "sum", inner, None, dace.Memlet("total[0]", wcr=sum_memlet))
    state.add_edge(inner, None, read, "current", dace.Memlet("total[0]"))
    state.add_memlet_path(read, exit_node, state.add_write("result"), src_conn="out", memlet=dace.Memlet("result[i]"))
    state.add_memlet_path(inner, exit_node, state.add_write("total"), memlet=dace.Memlet("total[0]"))
    return sdfg


def _check(sdfg: dace.SDFG) -> None:
    code = sdfg.generate_code()[0].clean_code
    assert code.count("reduce_atomic") == 1
    assert "copy_total_to_total" not in code and "CopyImpl" not in code
    compiled = sdfg.compile()
    for _ in range(5):
        total, result = np.zeros(1), np.zeros(SIZE)
        compiled(total=total, values=np.ones(SIZE), result=result)
        assert total[0] == SIZE
        assert result.min() >= 1 and result.max() <= SIZE


def test_read_after_accumulation():
    _check(_accumulate_and_read("read_after_accumulation"))


def test_partitioned_accumulation_is_not_atomic():
    """Every iteration writes another element."""
    sdfg = _accumulate_and_read("partitioned_accumulation")
    sdfg.arrays["total"].set_shape([SIZE])
    for edge, _ in sdfg.all_edges_recursive():
        if edge.data.data == "total" and not isinstance(edge.src, dace.nodes.ExitNode):
            edge.data.subset = dace.subsets.Range([("i", "i", 1)])
    assert "reduce_atomic" not in sdfg.generate_code()[0].clean_code
    total, result = np.zeros(SIZE), np.zeros(SIZE)
    sdfg(total=total, values=np.ones(SIZE), result=result)
    assert np.all(total == 1) and np.all(result == 1)


@pytest.mark.parametrize("simplify", [False, True])
def test_two_updates_of_a_slice(simplify):

    @dace.program
    def two_updates(a: dace.float64[4], b: dace.float64[20000], c: dace.float64[20000]):
        for i in dace.map[0:20000]:
            a[:] = b[i] + a + c[i]

    sdfg = two_updates.to_sdfg(simplify=simplify)
    for _ in range(5):
        a = np.zeros(4)
        sdfg(a=a, b=np.ones(20000), c=np.ones(20000))
        assert np.all(a == 40000)


if __name__ == "__main__":
    test_read_after_accumulation()
    test_partitioned_accumulation_is_not_atomic()
    test_two_updates_of_a_slice(False)
    test_two_updates_of_a_slice(True)
