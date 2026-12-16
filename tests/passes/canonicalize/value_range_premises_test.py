# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Value-range premises (scifix2-ranges): the POSITIVE fact, sign folds (SignPremises) and int32 copies of swept index
arrays (NarrowIndexArrays)."""

import numpy as np
import sympy

import dace
from dace.sdfg import nodes
from dace.sdfg.symbol_repo import data_fact_from_json, data_fact_to_json
from dace.symbolic import DistinctGroup, Premise, PremiseKind
from dace.transformation.passes.canonicalize.premises.sign_premises import SignPremises
from dace.transformation.passes.cpu_specialization.narrow_index_arrays import NarrowIndexArrays

N = dace.symbol("N")
NNZ = dace.symbol("NNZ")
INT32 = Premise(PremiseKind.BOUND, sympy.Integer(0), sympy.Integer(2**31 - 1))


def tasklet_code(sdfg: dace.SDFG) -> list[str]:
    return [n.code.as_string for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.Tasklet)]


def hints(sdfg: dace.SDFG) -> list[str]:
    return [
        n.specialization_hint
        for n, parent in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.MapEntry) and n.specialization_hint
    ]


@dace.program(
    facts={
        "a": Premise(PremiseKind.BOUND, sympy.Integer(0)),
        "p": Premise(PremiseKind.BOUND, sympy.Integer(0), strict=True),
    }
)
def clips(a: dace.float64[N], p: dace.float64[N], c: dace.float64[N], b: dace.float64[N]):
    for i in dace.map[0:N]:
        b[i] = np.maximum(0.0, a[i]) + abs(a[i]) + np.where(p[i] > 0.0, c[i] / p[i], 0.0) + np.maximum(c[i], 0.0)


@dace.program
def clipped_twice(c: dace.float64[N], b: dace.float64[N]):
    t = np.maximum(c, 0.0)
    for i in dace.map[0:N]:
        b[i] = abs(t[i]) + np.where(t[i] >= 0.0, np.sqrt(t[i]), -1.0)


@dace.program
def nested_body(a: dace.float64[N], p: dace.float64[N], c: dace.float64[N], b: dace.float64[N]):
    for i in dace.map[0:N]:
        b[i] = np.maximum(0.0, a[i]) + abs(a[i]) + np.where(p[i] > 0.0, c[i] / p[i], 0.0) + np.maximum(c[i], 0.0)


@dace.program(
    facts={
        "a": Premise(PremiseKind.BOUND, sympy.Integer(0)),
        "p": Premise(PremiseKind.BOUND, sympy.Integer(0), strict=True),
    }
)
def nested_clips(a: dace.float64[N], p: dace.float64[N], c: dace.float64[N], b: dace.float64[N]):
    nested_body(a, p, c, b)


#: A CSR pattern: nondecreasing row pointers, and columns distinct within each row
CSR = {
    "ptr": Premise(PremiseKind.ORDER, sympy.Integer(0), N),
    "idx": [INT32, Premise(PremiseKind.DISTINCT, group=DistinctGroup.SEGMENT, segments="ptr")],
}


@dace.program(facts=CSR)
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


@dace.program(facts={"idx": INT32})
def gather_once(idx: dace.int64[NNZ], val: dace.float64[NNZ], x: dace.float64[N], y: dace.float64[NNZ]):
    for k in range(NNZ):
        y[k] = val[k] * x[idx[k]]


@dace.program(facts={"idx": INT32})
def gather_three_times(idx: dace.int64[NNZ], x: dace.float64[N], y: dace.float64[NNZ]):
    for t in range(3):
        for k in range(NNZ):
            y[k] += x[idx[k]]


def test_positive_fact_is_elementwise_and_serializes() -> None:
    sdfg = dace.SDFG("positive_fact")
    sdfg.add_array("A", [N, 3], dace.float64)
    sdfg.add_data_assumption("A", Premise(PremiseKind.BOUND, sympy.Integer(0), strict=True))
    sdfg.add_state()
    sdfg.validate()
    (fact,) = sdfg.data_assumptions("A")
    assert data_fact_from_json(data_fact_to_json(fact)) == fact
    assert fact.text("A") == "A positive"


# Reproducer: a declared sign premise folds abs, the clip at zero and the positivity test; c stays clipped.
def test_declared_sign_premises_fold_abs_clip_and_test() -> None:
    sdfg = clips.to_sdfg(simplify=True)
    folds = SignPremises().apply_pass(sdfg, {})
    assert folds is not None and sum(folds.values()) == 3
    code = "\n".join(tasklet_code(sdfg))
    assert "abs(" not in code and "max(0.0" not in code and "max(__in1, 0.0)" in code
    assert any("declared" in h for h in hints(sdfg))
    rng = np.random.default_rng(0)
    a, p, c = rng.random(64), rng.random(64) + 0.5, rng.standard_normal(64)
    b = np.zeros(64)
    sdfg(a=a, p=p, c=c, b=b, N=64)
    assert np.allclose(b, a + a + c / p + np.maximum(c, 0.0))


# Reproducer: without facts, a value clipped at zero is proven nonnegative, so its abs and domain test fold.
def test_proven_clip_folds_without_facts() -> None:
    sdfg = clipped_twice.to_sdfg(simplify=True)
    folds = SignPremises().apply_pass(sdfg, {})
    assert folds is not None and sum(folds.values()) == 2
    assert all("abs(" not in code and ">=" not in code for code in tasklet_code(sdfg))
    assert any("proven" in h for h in hints(sdfg))
    c = np.random.default_rng(1).standard_normal(64)
    b = np.zeros(64)
    sdfg(c=c, b=b, N=64)
    t = np.maximum(c, 0.0)
    assert np.allclose(b, t + np.sqrt(t))


# Reproducer (01-F'): the declared clips inside a nested SDFG fold through the parent premises translated to it.
def test_nested_sign_premises_fold_through_parent_translation() -> None:
    sdfg = nested_clips.to_sdfg(simplify=True)
    assert any(isinstance(n, nodes.NestedSDFG) for n, _ in sdfg.all_nodes_recursive())
    folds = SignPremises().apply_pass(sdfg, {})
    assert folds is not None and sum(folds.values()) == 3
    code = "\n".join(tasklet_code(sdfg))
    assert "abs(" not in code and "max(0.0" not in code and "max(__in1, 0.0)" in code
    assert any("declared" in h for h in hints(sdfg))
    rng = np.random.default_rng(0)
    a, p, c = rng.random(64), rng.random(64) + 0.5, rng.standard_normal(64)
    b = np.zeros(64)
    sdfg(a=a, p=p, c=c, b=b, N=64)
    assert np.allclose(b, a + a + c / p + np.maximum(c, 0.0))


# Reproducer: an index array a premise bounds within int32 and a loop sweeps is read through one int32 copy.
def test_swept_bounded_index_array_is_read_through_an_int32_copy() -> None:
    sdfg = csr_sweeps.to_sdfg(simplify=True)
    narrowed = NarrowIndexArrays().apply_pass(sdfg, {})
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


# Reproducer (bicgstab): an empty memlet that only orders the index array's read is no write to it.
def test_ordering_edge_into_the_index_array_is_no_write() -> None:
    sdfg = csr_sweeps.to_sdfg(simplify=True)
    state = next(st for st in sdfg.states() if any(n.data == "x" for n in st.data_nodes()))
    state.add_nedge(state.add_access("val"), state.add_access("idx"), dace.Memlet())
    narrowed = NarrowIndexArrays().apply_pass(sdfg, {})
    assert narrowed is not None and list(narrowed) == ["idx"]
    sdfg.validate()


# Reproducer: one sweep, or three, never pays for the copy; nor does an unbounded array.
def test_copy_is_skipped_below_the_break_even() -> None:
    assert NarrowIndexArrays().apply_pass(gather_once.to_sdfg(simplify=True), {}) is None
    assert NarrowIndexArrays().apply_pass(gather_three_times.to_sdfg(simplify=True), {}) is None
    unbounded = csr_sweeps.to_sdfg(simplify=True)
    unbounded.set_data_assumptions("idx", [])
    assert NarrowIndexArrays().apply_pass(unbounded, {}) is None


if __name__ == "__main__":
    test_positive_fact_is_elementwise_and_serializes()
    test_declared_sign_premises_fold_abs_clip_and_test()
    test_proven_clip_folds_without_facts()
    test_nested_sign_premises_fold_through_parent_translation()
    test_swept_bounded_index_array_is_read_through_an_int32_copy()
    test_ordering_edge_into_the_index_array_is_no_write()
    test_copy_is_skipped_below_the_break_even()
