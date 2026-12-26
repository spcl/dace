# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``IntegerSort`` against NumPy for every integer dtype, and the merge of its thread blocks."""

import numpy as np
import pytest

import dace
from dace.libraries.sort.nodes import IntegerSort

_DTYPES = [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64]


def integer_sort_sdfg(name: str, dtype: type, n: int, argsort: bool, implementation: str) -> dace.SDFG:
    sdfg = dace.SDFG(name)
    sdfg.add_array("keys", [n], dace.dtype_to_typeclass(dtype))
    sdfg.add_array("out", [n], dace.int64 if argsort else dace.dtype_to_typeclass(dtype))
    state = sdfg.add_state()
    node = IntegerSort(argsort=argsort)
    node.implementation = implementation
    state.add_node(node)
    state.add_edge(state.add_read("keys"), None, node, "_keys_in", dace.Memlet(f"keys[0:{n}]"))
    state.add_edge(node, "_keys_out", state.add_write("out"), None, dace.Memlet(f"out[0:{n}]"))
    return sdfg


@pytest.mark.parametrize("implementation", ["CPU", "pure"])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_integer_sort_matches_numpy_over_the_whole_range(dtype: type, implementation: str):
    n = 1057  # past ska_sort's std::sort cutoff
    info = np.iinfo(dtype)
    keys = np.random.default_rng(info.bits).integers(info.min, info.max, size=n, dtype=dtype, endpoint=True)
    keys[::7] = keys[0]
    for argsort in (False, True):
        sdfg = integer_sort_sdfg(
            f"isort_{implementation}_{dtype.__name__}_{int(argsort)}", dtype, n, argsort, implementation
        )
        before = keys.copy()
        out = np.zeros(n, np.int64 if argsort else dtype)
        sdfg(keys=keys, out=out)
        np.testing.assert_array_equal(out, (np.argsort if argsort else np.sort)(before, kind="stable"))
        np.testing.assert_array_equal(keys, before)


def test_any_number_of_thread_blocks_merges_to_the_stable_order():
    """``sort_row`` and ``argsort_row`` with 1 to 9 threads, odd counts and empty blocks included."""
    n, teams = 1009, 9
    sdfg = dace.SDFG("isort_blocks")
    sdfg.add_array("keys", [n], dace.int32)
    sdfg.add_array("ordered", [teams, n], dace.int32)
    sdfg.add_array("positions", [teams, n], dace.int64)
    sdfg.add_array("merged_positions", [teams, n], dace.int64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet(
        "blocks",
        {"__k": dace.pointer(dace.int32)},
        {"__o": dace.pointer(dace.int32), "__p": dace.pointer(dace.int64), "__m": dace.pointer(dace.int64)},
        f"""for (int __t = 1; __t <= {teams}; ++__t) {{
    const long long __at = (__t - 1) * {n};
    dace::integer_sort::sort_row(__k, 1, __o + __at, 1, {n}, __t);
    dace::integer_sort::argsort_row(__k, 1, __p + __at, 1, {n}, __t);
    dace::sort::argsort_row(__k, 1, __m + __at, 1, {n}, [](int a, int b) {{ return a < b; }}, __t);
}}
dace::integer_sort::sort_row(__k, 1, __o, 1, 3, {teams});""",
        language=dace.Language.CPP,
    )
    tasklet.code_global = dace.properties.CodeBlock("#include <dace/integer_sort.hpp>\n", dace.Language.CPP)
    state.add_edge(state.add_read("keys"), None, tasklet, "__k", dace.Memlet.from_array("keys", sdfg.arrays["keys"]))
    for conn, name in (("__o", "ordered"), ("__p", "positions"), ("__m", "merged_positions")):
        state.add_edge(tasklet, conn, state.add_write(name), None, dace.Memlet.from_array(name, sdfg.arrays[name]))

    keys = np.random.default_rng(3).integers(-5, 5, size=n, dtype=np.int32)
    ordered = np.zeros((teams, n), np.int32)
    positions, merged = np.zeros((teams, n), np.int64), np.zeros((teams, n), np.int64)
    sdfg(keys=keys, ordered=ordered, positions=positions, merged_positions=merged)
    want = np.argsort(keys, kind="stable")
    np.testing.assert_array_equal(positions, np.tile(want, (teams, 1)))
    np.testing.assert_array_equal(merged, np.tile(want, (teams, 1)))
    # The first row was overwritten by the sort of 3 keys over more threads than keys
    np.testing.assert_array_equal(ordered[0, :3], np.sort(keys[:3]))
    np.testing.assert_array_equal(ordered[1:], np.tile(np.sort(keys), (teams - 1, 1)))


def test_integer_sort_refuses_float_dtype():
    sdfg = integer_sort_sdfg("isort_refuses_float", np.float64, 8, False, "CPU")
    with pytest.raises(Exception, match="requires an integer dtype"):
        sdfg.validate()


if __name__ == "__main__":
    for dtype in _DTYPES:
        for implementation in ("CPU", "pure"):
            test_integer_sort_matches_numpy_over_the_whole_range(dtype, implementation)
    test_any_number_of_thread_blocks_merges_to_the_stable_order()
    test_integer_sort_refuses_float_dtype()
