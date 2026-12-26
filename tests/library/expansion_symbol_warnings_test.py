# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Frontend helpers and library expansions declare the symbols their descriptors use, with the outer types, and
connector sets reach nodes in an order that does not follow PYTHONHASHSEED."""

import warnings

import numpy as np
import pytest

import dace
from dace.sdfg import nodes

M, K, N = (dace.symbol(name, dtype=dace.int64) for name in "MKN")


@dace.program
def einsum_product(a: dace.float64[M, K], b: dace.float64[K, N], c: dace.float64[M, N]):
    c[:] = np.einsum("ik,kj->ij", a, b)


@dace.program
def tensordot_product(a: dace.float64[M, K, N], b: dace.float64[N, K], c: dace.float64[M, K, K]):
    c[:] = np.tensordot(a, b, axes=([2], [0]))


@dace.program
def permuted(a: dace.float64[M, K, N], c: dace.float64[N, M, K]):
    c[:] = np.transpose(a, (2, 0, 1))


@dace.program
def row_sums(a: dace.float64[M, K], c: dace.float64[M]):
    c[:] = np.sum(a, axis=1)


@dace.program
def conditional_augmented_assignment(a: dace.float64[N], b: dace.float64[N], s: dace.float64):
    if s > 0:
        a[0] += b[0]


def flagged_warnings(program) -> list[str]:
    """The undeclared-symbol and set-connector warnings parsing and expanding ``program`` emits."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sdfg = program.to_sdfg()
        sdfg.expand_library_nodes()
    return [
        str(w.message) for w in caught if "is not declared" in str(w.message) or "sets for connectors" in str(w.message)
    ]


# Reproducer: einsum, tensordot, transpose and reduce expansions left their extent symbols undeclared (relayout suite)
@pytest.mark.parametrize("program", [einsum_product, tensordot_product, permuted, row_sums], ids=lambda p: p.name)
def test_expansions_declare_their_extent_symbols(program):
    assert flagged_warnings(program) == []


# Reproducer: an augmented assignment inside an if added its tasklet with set connectors (relayout suite)
def test_augmented_assignment_in_a_branch_names_connectors_in_order():
    assert flagged_warnings(conditional_augmented_assignment) == []


# Reproducer: library nodes built with connector sets ordered their connectors by PYTHONHASHSEED
def test_set_connectors_are_sorted():
    tasklet = nodes.Tasklet("t", {"_src", "_tag", "_a"}, {"_x", "_b"}, "pass")
    assert list(tasklet.in_connectors) == ["_a", "_src", "_tag"]
    assert list(tasklet.out_connectors) == ["_b", "_x"]


# Reproducer: the symm expansion's add_nested_mapped_tasklet passed connector sets to add_tasklet (relayout suite)
def test_add_tasklet_sorts_set_connectors():
    state = dace.SDFG("set_connectors").add_state()
    tasklet = state.add_tasklet("t", {"_src", "_tag", "_a"}, {"_x", "_b"}, "pass")
    assert list(tasklet.in_connectors) == ["_a", "_src", "_tag"]
    assert list(tasklet.out_connectors) == ["_b", "_x"]


if __name__ == "__main__":
    for program in (einsum_product, tensordot_product, permuted, row_sums):
        test_expansions_declare_their_extent_symbols(program)
    test_augmented_assignment_in_a_branch_names_connectors_in_order()
    test_set_connectors_are_sorted()
    test_add_tasklet_sorts_set_connectors()
