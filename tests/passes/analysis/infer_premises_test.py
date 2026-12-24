# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""InferPremises records what the program itself implies: always-executed accesses bound extent symbols, unsigned
arrays are nonnegative."""

import dataclasses

import dace
from dace.properties import CodeBlock
from dace.sdfg.premise_repo import premise_from_json, premise_to_json
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, ReturnBlock
from dace.sdfg.symbol_repo import program_assumptions
from dace.transformation.passes.analysis.infer_premises import InferPremises, infer_in_bounds_extents
from dace.transformation.passes.fusion_inline import InlineControlFlowRegions

NZ = dace.symbol("NZ")


def write_at(parent, index: str) -> None:
    state = parent.add_state("write", is_start_block=True)
    tasklet = state.add_tasklet("one", {}, {"o"}, "o = 1")
    state.add_edge(tasklet, "o", state.add_write("A"), None, dace.Memlet(f"A[{index}]"))


def sdfg_over(name: str) -> dace.SDFG:
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("NZ", dace.int64)
    sdfg.add_array("A", ["NZ"], dace.float64)
    return sdfg


def test_an_always_executed_access_bounds_its_extent():
    sdfg = sdfg_over("always")
    write_at(sdfg, "NZ - 2")
    assert infer_in_bounds_extents(sdfg) == {"NZ": 2}
    assert any("NZ" in str(relation) for relation in program_assumptions(sdfg))


# Reproducer: the bound was stored as if the caller had declared it
def test_an_inferred_extent_bound_names_its_source_until_the_caller_declares_it():
    sdfg = sdfg_over("inferred_bound")
    write_at(sdfg, "NZ - 2")
    infer_in_bounds_extents(sdfg)
    for params in (sdfg.symbol_repo.params, dace.SDFG.from_json(sdfg.to_json()).symbol_repo.params):
        (relation,) = params.relations
        assert params.source(relation) is dace.symbolic.PremiseSource.INFERRED
    sdfg.replace_dict({"NZ": "NNZ"})
    params = sdfg.symbol_repo.params
    (relation,) = params.relations
    assert params.source(relation) is dace.symbolic.PremiseSource.INFERRED
    sdfg.add_premise("NNZ", dace.PremiseKind.BOUNDED(low=2))
    assert list(params.relations) == [relation]
    assert params.source(relation) is dace.symbolic.PremiseSource.DECLARED


def test_an_access_in_a_branch_bounds_nothing():
    sdfg = sdfg_over("branch")
    guard = ConditionalBlock("guard")
    sdfg.add_node(guard, is_start_block=True)
    arm = ControlFlowRegion("arm", sdfg=sdfg)
    guard.add_branch(CodeBlock("NZ > 3"), arm)
    write_at(arm, "NZ - 2")
    assert infer_in_bounds_extents(sdfg) == {}


def test_an_access_after_a_possible_return_bounds_nothing():
    sdfg = sdfg_over("after_return")
    guard = ConditionalBlock("guard")
    sdfg.add_node(guard, is_start_block=True)
    arm = ControlFlowRegion("arm", sdfg=sdfg)
    arm.add_node(ReturnBlock("leave"), is_start_block=True)
    guard.add_branch(CodeBlock("NZ > 3"), arm)
    after = sdfg.add_state_after(guard, "after")
    tasklet = after.add_tasklet("one", {}, {"o"}, "o = 1")
    after.add_edge(tasklet, "o", after.add_write("A"), None, dace.Memlet("A[NZ - 2]"))
    assert infer_in_bounds_extents(sdfg) == {}


def read_under_map(name: str, extent: str) -> dace.SDFG:
    sdfg = sdfg_over(name)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("B", [extent], dace.float64)
    state = sdfg.add_state("broadcast", is_start_block=True)
    state.add_mapped_tasklet(
        "broadcast",
        {"i": f"0:{extent}"},
        {"a": dace.Memlet("A[NZ - 3]")},
        "b = a",
        {"b": dace.Memlet("B[i]")},
        external_edges=True,
    )
    return sdfg


def write_in_nested_under_map(name: str) -> dace.SDFG:
    sdfg = sdfg_over(name)
    sdfg.add_symbol("M", dace.int64)
    body = sdfg_over(f"{name}_body")
    write_at(body, "NZ - 2")
    state = sdfg.add_state("lifted", is_start_block=True)
    entry, exit_node = state.add_map("lifted", {"i": "0:M"})
    nested = state.add_nested_sdfg(body, {}, {"A"}, symbol_mapping={"NZ": "NZ"})
    state.add_nedge(entry, nested, dace.Memlet())
    state.add_memlet_path(nested, exit_node, state.add_write("A"), src_conn="A", memlet=dace.Memlet("A[NZ - 2]"))
    return sdfg


# Reproducer: CPF: render and canonicalization fixes for v1.0.1 (6db8721f3d)
def test_an_access_under_a_map_that_may_not_run_bounds_nothing():
    """With ``M == 0`` neither map runs, so ``NZ == 1`` is a valid input and no bound on ``NZ`` holds."""
    assert infer_in_bounds_extents(read_under_map("possibly_empty_map", "M")) == {}
    assert infer_in_bounds_extents(write_in_nested_under_map("possibly_empty_nested")) == {}
    assert infer_in_bounds_extents(read_under_map("nonempty_map", "4")) == {"NZ": 3}


def test_a_fact_hidden_by_a_region_is_inferred_only_after_normalization():
    sdfg = sdfg_over("hidden")
    wrapper = ControlFlowRegion("wrapper", sdfg=sdfg)
    sdfg.add_node(wrapper, is_start_block=True)
    write_at(wrapper, "NZ - 2")
    assert InferPremises().apply_pass(sdfg, {}) is None
    assert not any("NZ" in str(relation) for relation in program_assumptions(sdfg))
    inline = InlineControlFlowRegions()
    inline.no_inline_named_regions = False
    inline.no_inline_unstructured = False
    inline.apply_pass(sdfg, {})
    assert InferPremises().apply_pass(sdfg, {}) == {"InferInBoundsExtents": {"NZ": 2}}
    assert any("NZ" in str(relation) for relation in program_assumptions(sdfg))
    assert InferPremises().apply_pass(sdfg, {}) == {"InferInBoundsExtents": {"NZ": 2}}
    assert len([r for r in program_assumptions(sdfg) if "NZ" in str(r)]) == 1


def test_an_unsigned_argument_array_is_nonnegative_and_a_signed_one_is_not():
    sdfg = dace.SDFG("dtype_bounds")
    sdfg.add_array("U", [4], dace.uint32)
    sdfg.add_array("S", [4], dace.int32)
    sdfg.add_array("T", [4], dace.uint32, transient=True)
    sdfg.add_state()
    assert InferPremises().apply_pass(sdfg, {}) == {"InferDtypeBounds": 1}
    assert [f.kind for f in sdfg.premises("U")] == [dace.symbolic.FactKind.BOUND]
    assert sdfg.premises("S") == () and sdfg.premises("T") == ()
    assert InferPremises().apply_pass(sdfg, {}) is None


# Reproducer: a rerun decided by the display text ``origin``, so without it the dtype bound was dropped
def test_a_rerun_decides_by_the_source_of_a_fact_not_by_its_text():
    sdfg = dace.SDFG("dtype_source")
    sdfg.add_array("U", [4], dace.uint32)
    sdfg.add_array("S", [4], dace.int32)
    sdfg.add_premise("S", dace.PremiseKind.NONNEGATIVE)
    state = sdfg.add_state()
    for argument, copied in (("U", "T"), ("S", "V")):
        sdfg.add_array(copied, [4], dace.int32, transient=True)
        state.add_edge(state.add_read(argument), None, state.add_write(copied), None, dace.Memlet(f"{argument}[0:4]"))
    source = dace.symbolic.PremiseSource
    # The copy of ``U`` rests on no declaration, that of ``S`` does
    expected = {"U": source.DTYPE, "S": source.DECLARED, "T": source.INFERRED, "V": source.DERIVED}
    assert InferPremises().apply_pass(sdfg, {}) == {"InferDtypeBounds": 1, "InferSignFacts": 2}
    for attempt in range(2):
        assert {name: fact.source for name in expected for fact in sdfg.premises(name)} == expected
        for name in expected:
            sdfg.premise_repo.set(name, [dataclasses.replace(fact, origin="") for fact in sdfg.premises(name)])
        assert InferPremises().apply_pass(sdfg, {}) is None


@dace.program
def squared(X: dace.float64[NZ], Y: dace.float64[NZ]):
    t = X * X
    u = X**2
    for i in dace.map[0:NZ]:
        Y[i] = t[i] + u[i]


@dace.program
def complex_squared(X: dace.complex64[NZ], Y: dace.complex64[NZ]):
    t = X * X
    for i in dace.map[0:NZ]:
        Y[i] = t[i]


# Reproducer (01-F'): a square of a real array is nonnegative, so InferSignFacts records it.
def test_sign_facts_record_nonnegative_squares():
    sdfg = squared.to_sdfg(simplify=False)
    assert InferPremises().apply_pass(sdfg, {}) == {"InferSignFacts": 5}
    for name in ("t", "u"):
        (fact,) = sdfg.premises(name)
        assert (fact.kind, fact.lo, fact.hi, fact.strict) == (dace.symbolic.FactKind.BOUND, 0, None, False)
        assert fact.source is dace.symbolic.PremiseSource.INFERRED
        assert premise_from_json(premise_to_json(fact)) == fact
        assert premise_to_json(fact)["source"] == "INFERRED"
    assert InferPremises().apply_pass(sdfg, {}) is None


# Reproducer (01-F'): a square of a complex array is not nonnegative, so InferSignFacts records nothing.
def test_sign_facts_ignore_complex_squares():
    sdfg = complex_squared.to_sdfg(simplify=False)
    assert InferPremises().apply_pass(sdfg, {}) is None
    assert sdfg.premises("t") == ()


if __name__ == "__main__":
    test_an_always_executed_access_bounds_its_extent()
    test_an_inferred_extent_bound_names_its_source_until_the_caller_declares_it()
    test_an_access_in_a_branch_bounds_nothing()
    test_an_access_after_a_possible_return_bounds_nothing()
    test_an_access_under_a_map_that_may_not_run_bounds_nothing()
    test_a_fact_hidden_by_a_region_is_inferred_only_after_normalization()
    test_an_unsigned_argument_array_is_nonnegative_and_a_signed_one_is_not()
    test_a_rerun_decides_by_the_source_of_a_fact_not_by_its_text()
    test_sign_facts_record_nonnegative_squares()
    test_sign_facts_ignore_complex_squares()
