# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Value-range premises (scifix2-ranges): the POSITIVE fact and int32 copies of swept index
arrays (DecideIndexWidths)."""

import numpy as np
import pytest

import dace
from dace import PremiseKind as P
from dace.sdfg import nodes
from dace.sdfg.premise_repo import premise_from_json, premise_to_json
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.cpu_specialization.pipeline import cpu_specialize
from dace.transformation.passes.decide_index_widths import DecideIndexWidths
from dace.transformation.passes.finalize.finalize import offload_to_gpu

N = dace.symbol("N")
NNZ = dace.symbol("NNZ")
INT32 = P.BOUNDED(low=0, high=2**31 - 1)


def tasklet_code(sdfg: dace.SDFG) -> list[str]:
    return [n.code.as_string for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.Tasklet)]


def hints(sdfg: dace.SDFG) -> list[str]:
    return [
        n.specialization_hint
        for n, parent in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.MapEntry) and n.specialization_hint
    ]


#: A CSR pattern: nondecreasing row pointers, and columns distinct within each row
CSR = {
    "ptr": [P.NONDECREASING],
    "idx": [INT32, P.SEGMENT_INJECTIVE(segments="ptr")],
}


@dace.program(premises=CSR)
def csr_sweeps(
    ptr: dace.int64[N + 1],
    idx: dace.int64[NNZ],
    val: dace.float64[NNZ],
    x: dace.float64[N],
    y: dace.float64[N],
    steps: dace.int64,
):
    for t in range(steps):
        for i in range(N):
            s = 0.0
            for k in range(ptr[i], ptr[i + 1]):
                s += val[k] * x[idx[k]]
            y[i] = s
        for i in range(N):
            x[i] = 0.5 * y[i]


@dace.program(premises={"idx": [INT32]})
def gather_once(idx: dace.int64[NNZ], val: dace.float64[NNZ], x: dace.float64[N], y: dace.float64[NNZ]):
    for k in range(NNZ):
        y[k] = val[k] * x[idx[k]]


@dace.program(premises={"idx": [INT32]})
def gather_three_times(idx: dace.int64[NNZ], x: dace.float64[N], y: dace.float64[NNZ]):
    for t in range(3):
        for k in range(NNZ):
            y[k] += x[idx[k]]


def test_positive_fact_is_elementwise_and_serializes() -> None:
    sdfg = dace.SDFG("positive_fact")
    sdfg.add_array("A", [N, 3], dace.float64)
    sdfg.add_premise("A", P.POSITIVE)
    sdfg.add_state()
    sdfg.validate()
    (fact,) = sdfg.premises("A")
    assert premise_from_json(premise_to_json(fact)) == fact
    assert fact.text("A") == "A positive"


# Reproducer: an index array a premise bounds within int32 and a loop sweeps is read through one int32 copy.
def test_swept_bounded_index_array_is_read_through_an_int32_copy() -> None:
    sdfg = csr_sweeps.to_sdfg(simplify=True)
    narrowed = DecideIndexWidths().apply_pass(sdfg, {})
    assert narrowed is not None and list(narrowed) == ["idx"]
    copy = narrowed["idx"]
    assert sdfg.arrays[copy].dtype == dace.int32 and sdfg.arrays[copy].transient
    assert sdfg.arrays["idx"].dtype == dace.int64
    assert any("int32 copy of idx" in h and "declared" in h for h in hints(sdfg))
    readers = [n.data for st in sdfg.states() for n in st.data_nodes() if n.data in ("idx", copy) and st.out_degree(n)]
    assert readers.count("idx") == 1  # only the copy map reads the original
    rng = np.random.default_rng(0)
    n, nnz = 50, 400
    ptr = np.sort(rng.integers(0, nnz, n + 1))
    ptr[0], ptr[-1] = 0, nnz
    idx = rng.integers(0, n, nnz).astype(np.int64)
    val, x = rng.random(nnz), rng.random(n)
    expected = x.copy()
    for step in range(5):
        expected = 0.5 * np.array([val[ptr[i] : ptr[i + 1]] @ expected[idx[ptr[i] : ptr[i + 1]]] for i in range(n)])
    sdfg(ptr=ptr, idx=idx, val=val, x=x, y=np.zeros(n), steps=5, N=n, NNZ=nnz)
    assert np.allclose(x, expected)


def index_types_in_the_solver_loop(target: str, bound: P, size: P | None) -> set[dace.typeclass]:
    """The types of the column indices ``csr_sweeps`` reads in its time loop on ``target``, under the given premises."""
    sdfg = csr_sweeps.to_sdfg(simplify=True)
    sdfg.set_premises("idx", [bound, P.SEGMENT_INJECTIVE(segments="ptr")])
    if size is not None:
        sdfg.add_premise("N", size)
    canonicalize(sdfg)
    if target == "gpu":
        offload_to_gpu(sdfg)
    else:
        cpu_specialize(sdfg)
    sdfg.validate()
    return {
        node.desc(state).dtype
        for state in sdfg.states()
        if state.parent_graph is not sdfg
        for node in state.data_nodes()
        if state.out_degree(node) and node.desc(state).shape == (NNZ,) and node.desc(state).dtype != dace.float64
    }


# Reproducer (cg, bicgstab): the GPU path left the kernels of a CSR solver loop on the 64-bit column indices.
@pytest.mark.parametrize("target", ["cpu", "gpu"])
@pytest.mark.parametrize(
    "bound, size",
    [
        pytest.param(INT32, None, id="literal"),
        pytest.param(P.BOUNDED(low=0, high="N - 1"), P.LESS_THAN(2**31), id="symbolic"),
        pytest.param(P.BOUNDED(low=0, high="N - 1"), P.LESS_THAN(2**31 + 1), id="symbolic, largest that fits"),
        pytest.param(P.BOUNDED(low=0, high="N - 1"), P.SMALL, id="symbolic, small states an upper bound"),
    ],
)
def test_a_solver_loop_reads_32_bit_indices_that_provably_fit(target: str, bound: P, size: P | None) -> None:
    assert index_types_in_the_solver_loop(target, bound, size) == {dace.int32}


@pytest.mark.parametrize("target", ["cpu", "gpu"])
@pytest.mark.parametrize(
    "bound, size",
    [
        pytest.param(P.BOUNDED(low=0, high="N - 1"), None, id="no premise on the size"),
        pytest.param(P.BOUNDED(low=0, high="N - 1"), P.LESS_THAN(2**31 + 2), id="symbolic, one too large"),
        pytest.param(P.BOUNDED(low=0, high=2**31), None, id="literal, one too large"),
        pytest.param(P.BOUNDED(low=-(2**31) - 1, high=0), None, id="literal, one too small"),
    ],
)
def test_a_solver_loop_keeps_64_bit_indices_without_a_proof(target: str, bound: P, size: P | None) -> None:
    assert index_types_in_the_solver_loop(target, bound, size) == {dace.int64}


@pytest.mark.parametrize(
    "premises, specialize, narrows",
    [
        pytest.param([INT32], True, True, id="proof"),
        pytest.param([], True, False, id="no premise"),
        pytest.param([P.BOUNDED(low=0, high=2**31)], True, False, id="no proof"),
        pytest.param([INT32], False, False, id="no specialization"),
    ],
)
def test_the_offload_narrows_on_the_device(premises: list[P], specialize: bool, narrows: bool) -> None:
    """The host array is sent as it is, once; a kernel fills the ``int32`` array, which only the device holds."""
    sdfg = csr_sweeps.to_sdfg(simplify=True)
    sdfg.set_premises("idx", [*premises, P.SEGMENT_INJECTIVE(segments="ptr")])
    canonicalize(sdfg)
    for desc in sdfg.arrays.values():
        if isinstance(desc, dace.data.Array) and not desc.transient:
            desc.storage = dace.StorageType.CPU_Heap

    offload_to_gpu(sdfg, specialize=specialize)

    sdfg.validate()
    held = {name: (desc.dtype, desc.storage) for name, desc in sdfg.arrays.items() if "idx" in name}
    host, device = dace.StorageType.CPU_Heap, dace.StorageType.GPU_Global
    wide = {"idx": (dace.int64, host), "idx_gpu": (dace.int64, device)}
    assert held == (wide | {"idx_i32": (dace.int32, device)} if narrows else wide)
    sent = [(e.src.data, e.dst.data) for st in sdfg.states() for e in st.edges() if e.data.data == "idx"]
    assert sent == [("idx", "idx_gpu")]


def test_the_copy_states_the_premises_its_proof_used() -> None:
    sdfg = csr_sweeps.to_sdfg(simplify=True)
    sdfg.set_premises("idx", [P.BOUNDED(low=0, high="N - 1")])
    sdfg.add_premise("N", P.LESS_THAN(2**31))
    DecideIndexWidths().apply_pass(sdfg, {})
    (hint,) = hints(sdfg)
    assert "[0, N - 1] (declared) with N < 2147483648 (checked on every call)" in hint


# Reproducer (bicgstab): an empty memlet that only orders the index array's read is no write to it.
def test_ordering_edge_into_the_index_array_is_no_write() -> None:
    sdfg = csr_sweeps.to_sdfg(simplify=True)
    state = next(st for st in sdfg.states() if any(n.data == "x" for n in st.data_nodes()))
    state.add_nedge(state.add_access("val"), state.add_access("idx"), dace.Memlet())
    narrowed = DecideIndexWidths().apply_pass(sdfg, {})
    assert narrowed is not None and list(narrowed) == ["idx"]
    sdfg.validate()


# Reproducer: one sweep, or three, never pays for the copy; nor does an unbounded array.
def test_copy_is_skipped_below_the_break_even() -> None:
    assert DecideIndexWidths().apply_pass(gather_once.to_sdfg(simplify=True), {}) is None
    assert DecideIndexWidths().apply_pass(gather_three_times.to_sdfg(simplify=True), {}) is None
    unbounded = csr_sweeps.to_sdfg(simplify=True)
    unbounded.set_premises("idx", [])
    assert DecideIndexWidths().apply_pass(unbounded, {}) is None


if __name__ == "__main__":
    test_positive_fact_is_elementwise_and_serializes()
    test_swept_bounded_index_array_is_read_through_an_int32_copy()
    test_the_copy_states_the_premises_its_proof_used()
    test_ordering_edge_into_the_index_array_is_no_write()
    test_copy_is_skipped_below_the_break_even()
