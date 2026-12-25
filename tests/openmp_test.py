# Copyright 2019-2022 ETH Zurich and the DaCe authors. All rights reserved.
import re
from typing import Any

import numpy as np
import pytest

import dace
from dace import dtypes, nodes
from dace.codegen.targets import framecode

N = dace.symbol("N")


@dace.program
def arrayop(inp: dace.float32[N], out: dace.float32[N]):
    for i in dace.map[0:N]:
        out[i] = 2 * inp[i]


def key_exists(d: list[Any] | dict[str, Any], key: str):
    if isinstance(d, list):
        for item in d:
            if key_exists(item, key):
                return True
    elif isinstance(d, dict):
        for k, v in d.items():
            if k == key:
                return True
            if key_exists(v, key):
                return True

    return False


def test_lack_of_omp_props():

    sdfg = arrayop.to_sdfg(simplify=True)
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.EntryNode):
            assert isinstance(node, nodes.MapEntry)
            node.map.schedule = dtypes.ScheduleType.Sequential
            break

    json = sdfg.to_json()
    assert not key_exists(json, "num_threads")
    assert not key_exists(json, "chunk_size")
    assert not key_exists(json, "collapse")


def test_omp_props():

    sdfg = arrayop.to_sdfg(simplify=True)
    mapnode = None
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.EntryNode):
            assert isinstance(node, nodes.MapEntry)
            mapnode = node.map
            break

    mapnode.schedule = dtypes.ScheduleType.CPU_Multicore

    code = sdfg.generate_code()[0].clean_code
    assert "#pragma omp parallel for" in code

    mapnode.schedule = mapnode.schedule.replace(num_threads=10)
    code = sdfg.generate_code()[0].clean_code
    assert "#pragma omp parallel for num_threads(10)" in code

    mapnode.schedule = mapnode.schedule.replace(schedule=dtypes.OMPScheduleType.Guided)
    code = sdfg.generate_code()[0].clean_code
    assert "#pragma omp parallel for schedule(guided) num_threads(10)" in code

    mapnode.schedule = mapnode.schedule.replace(chunk_size=5)
    code = sdfg.generate_code()[0].clean_code
    assert "#pragma omp parallel for schedule(guided, 5) num_threads(10)" in code

    # Assigning the bare schedule kind keeps the attributes
    mapnode.schedule = dtypes.ScheduleType.CPU_Multicore
    assert mapnode.schedule.chunk_size == 5

    json = sdfg.to_json()
    assert key_exists(json, "num_threads")
    assert key_exists(json, "chunk_size")

    # The attributes survive a round trip through JSON
    reloaded = dace.SDFG.from_json(json)
    entry = next(n for n, _ in reloaded.all_nodes_recursive() if isinstance(n, nodes.MapEntry))
    assert entry.map.schedule == dtypes.ScheduleType.CPU_Multicore(
        num_threads=10, schedule=dtypes.OMPScheduleType.Guided, chunk_size=5
    )


def test_omp_parallel():

    @dace.program
    def tester(A: dace.float64[1]):
        for t in dace.map[0:1] @ dace.ScheduleType.CPU_Persistent:
            A[0] += 1

    sdfg = tester.to_sdfg()
    me = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry))
    me.map.schedule = dace.ScheduleType.CPU_Persistent(num_threads=2)

    code = sdfg.generate_code()[0].clean_code
    assert "#pragma omp parallel num_threads(2)" in code

    a = np.random.rand(1)
    ref = a + 2
    sdfg(a)
    assert np.allclose(a, ref)


def test_omp_parallel_for_in_parallel():
    """
    Tests that an OpenMP map inside a parallel section ends up without an
    extra (semantically-incorrect) ``parallel`` statement.
    """

    @dace.program
    def tester(A: dace.float64[20]):
        for t in dace.map[0:1] @ dace.ScheduleType.CPU_Persistent:
            for i in dace.map[0:20] @ dace.ScheduleType.CPU_Multicore:
                A[i] += 1

    sdfg = tester.to_sdfg()
    code = sdfg.generate_code()[0].clean_code
    assert "#pragma omp parallel" in code
    assert "#pragma omp for" in code

    a = np.random.rand(20)
    ref = a + 1
    sdfg(a)
    assert np.allclose(a, ref)


def test_omp_get_tid():

    @dace.program
    def tester(A: dace.float64[20]):
        for t in dace.map[0:1] @ dace.ScheduleType.CPU_Persistent:
            A[t] += 1

    sdfg = tester.to_sdfg()
    me = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry))
    me.map.schedule = dace.ScheduleType.CPU_Persistent(num_threads=2)

    code = sdfg.generate_code()[0].clean_code
    assert "#pragma omp parallel num_threads(2)" in code
    assert "omp_get_thread_num()" in code

    a = np.random.rand(20)
    ref = np.copy(a)
    ref[:2] += 1

    sdfg(a)
    assert np.allclose(a, ref)


def test_omp_get_tid_elision():

    @dace.program
    def tester(A: dace.float64[20]):
        for t in dace.map[0:1] @ dace.ScheduleType.CPU_Persistent:
            A[0] += 1

    sdfg = tester.to_sdfg()
    code = sdfg.generate_code()[0].clean_code
    assert "omp_get_thread_num()" not in code


def test_omp_get_ntid():
    __omp_num_threads = dace.symbol("__omp_num_threads")

    @dace.program
    def tester(A: dace.int64[1]):
        for _ in dace.map[0:__omp_num_threads] @ dace.ScheduleType.CPU_Persistent:
            A[0] = __omp_num_threads

    sdfg = tester.to_sdfg()
    code = sdfg.generate_code()[0].clean_code
    assert "omp_get_num_threads()" in code

    me = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry))
    me.map.schedule = dace.ScheduleType.CPU_Persistent(num_threads=3)

    a = np.zeros([1], dtype=np.int64)
    sdfg(a, __omp_num_threads=1)  # Feed in some other value
    assert np.allclose(a, 3)


def _firstprivate_clauses(sdfg: dace.SDFG) -> list[list[str]]:
    """The variables in the ``firstprivate`` clause of each parallel loop, in the order of the generated code."""
    pragmas = re.findall(r"#pragma omp parallel for.*", sdfg.generate_code()[0].clean_code)
    clauses = [re.search(r"firstprivate\((.*?)\)", pragma) for pragma in pragmas]
    return [clause.group(1).split(", ") if clause else [] for clause in clauses]


def _scale_sdfg(name: str, dtype: dace.typeclass, storage: dtypes.StorageType = dtypes.StorageType.Default):
    """Computes ``B = A * factor + 1`` through a transient ``T`` of constant size, counting iterations in ``count``."""
    H, W = dace.symbol("H"), dace.symbol("W")
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [H, W, 3], dtype)
    sdfg.add_array("B", [H, W, 3], dtype)
    sdfg.add_scalar("factor", dtype)
    sdfg.add_scalar("total", dace.int64, transient=True)
    sdfg.add_array("count", [1], dace.int64)
    sdfg.add_transient("T", [8], dtype, storage=storage)
    first = sdfg.add_state("first")
    first.add_mapped_tasklet(
        "fill",
        {"i": "0:8"},
        {},
        "t = 1",
        {"t": dace.Memlet("T[i]")},
        dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    second = sdfg.add_state_after(first, "second")
    second.add_mapped_tasklet(
        "scale",
        {"i": "0:H", "j": "0:W", "k": "0:3"},
        {"a": dace.Memlet("A[i, j, k]"), "f": dace.Memlet("factor[0]"), "t": dace.Memlet("T[k]")},
        "b = a * f + t\nc = 1",
        {"b": dace.Memlet("B[i, j, k]"), "c": dace.Memlet("total[0]", wcr="lambda x, y: x + y")},
        dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    total = next(n for n in second.data_nodes() if n.data == "total")
    total.setzero = True
    second.add_nedge(total, second.add_write("count"), dace.Memlet("count[0]"))
    return sdfg


@pytest.mark.parametrize("storage", (dtypes.StorageType.Register, dtypes.StorageType.CPU_Heap))
@pytest.mark.parametrize("firstprivate", (True, False))
def test_omp_firstprivate(storage, firstprivate):
    """
    Threads get copies of pointers and symbols, but share arrays on the stack (which would be copied entirely, losing
    what the map writes) and scalars.
    """
    sdfg = _scale_sdfg(f"omp_firstprivate_{storage.name}_{firstprivate}", dace.uint8, storage)
    if not firstprivate:
        for node, _ in sdfg.all_nodes_recursive():
            if isinstance(node, nodes.MapEntry):
                node.map.schedule = dtypes.ScheduleType.CPU_Multicore(firstprivate=False)
        assert _firstprivate_clauses(sdfg) == [[], []]
    elif storage == dtypes.StorageType.Register:
        assert _firstprivate_clauses(sdfg) == [[], ["A", "B", "H", "W"]]
    else:
        assert _firstprivate_clauses(sdfg) == [["T"], ["A", "B", "T", "H", "W"]]

    A = np.random.randint(0, 100, (30, 20, 3), np.uint8)
    B, count = np.zeros_like(A), np.zeros([1], np.int64)
    sdfg(A=A, B=B, count=count, factor=np.uint8(2), H=30, W=20)
    assert np.array_equal(B, A * 2 + 1)
    assert count[0] == A.size


def test_free_symbols_of_temporary_scopes():
    """
    The code generator finds the symbols of a map through a temporary view of its scope. The next view may be created at
    the same address, but must not get the cached symbols of the previous one.
    """
    sdfg = _scale_sdfg("free_symbols_of_temporary_scopes", dace.uint8)
    maps = [(node, state) for node, state in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry)]
    expected = {"fill_map": set(), "scale_map": {"H", "W"}}
    assert {node.label for node, _ in maps} == set(expected)
    frame = framecode.DaCeCodeGenerator(sdfg)
    for _ in range(100):
        for node, state in maps:
            assert frame.free_symbols(state.scope_subgraph(node)) == expected[node.label]


def test_omp_firstprivate_persistent_array():
    """The state of the program holds pointers to persistent arrays, which are copied if they are in a variable."""
    sdfg = _scale_sdfg("omp_firstprivate_persistent", dace.uint8, dtypes.StorageType.CPU_Heap)
    sdfg.arrays["T"].lifetime = dtypes.AllocationLifetime.Persistent
    for clause in _firstprivate_clauses(sdfg):
        assert all(name.isidentifier() for name in clause)

    A = np.random.randint(0, 100, (30, 20, 3), np.uint8)
    B, count = np.zeros_like(A), np.zeros([1], np.int64)
    sdfg(A=A, B=B, count=count, factor=np.uint8(2), H=30, W=20)
    assert np.array_equal(B, A * 2 + 1)


def test_omp_firstprivate_view():
    """Pointers of views are copied as well."""
    sdfg = dace.SDFG("omp_firstprivate_view")
    sdfg.add_array("A", [N, 4], dace.uint8)
    sdfg.add_array("B", [4 * N], dace.uint8)
    sdfg.add_view("V", [4 * N], dace.uint8)
    state = sdfg.add_state()
    view = state.add_access("V")
    state.add_edge(state.add_read("A"), None, view, "views", dace.Memlet("A[0:N, 0:4]"))
    state.add_mapped_tasklet(
        "increment",
        {"i": "0:4*N"},
        {"a": dace.Memlet("V[i]")},
        "b = a + 1",
        {"b": dace.Memlet("B[i]")},
        dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
        input_nodes={"V": view},
    )
    assert _firstprivate_clauses(sdfg) == [["B", "V", "N"]]

    A, B = np.random.randint(0, 100, (10, 4), np.uint8), np.zeros([40], np.uint8)
    sdfg(A=A, B=B, N=10)
    assert np.array_equal(B, A.flatten() + 1)


def test_omp_firstprivate_in_parallel_region():
    """A loop that is shared among the threads of a parallel region cannot copy the region's private variables."""

    @dace.program
    def tester(A: dace.uint8[N]):
        for _ in dace.map[0:1] @ dace.ScheduleType.CPU_Persistent:
            for i in dace.map[0:N] @ dace.ScheduleType.CPU_Multicore:
                A[i] += 1

    sdfg = tester.to_sdfg()
    code = sdfg.generate_code()[0].clean_code
    assert "#pragma omp for" in code
    assert "firstprivate" not in code


if __name__ == "__main__":
    test_lack_of_omp_props()
    test_omp_props()
    test_omp_parallel()
    test_omp_parallel_for_in_parallel()
    test_omp_get_tid()
    test_omp_get_tid_elision()
    test_omp_get_ntid()
    for test_storage in (dtypes.StorageType.Register, dtypes.StorageType.CPU_Heap):
        test_omp_firstprivate(test_storage, True)
        test_omp_firstprivate(test_storage, False)
    test_free_symbols_of_temporary_scopes()
    test_omp_firstprivate_persistent_array()
    test_omp_firstprivate_view()
    test_omp_firstprivate_in_parallel_region()
