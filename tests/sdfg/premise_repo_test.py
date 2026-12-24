# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import copy

import pytest
import sympy

import dace
from dace import symbolic
from dace.sdfg.state import ControlFlowRegion, LoopRegion, SymbolResolver
from dace.transformation.passes.canonicalize.normalization.iteration_domains import NormalizeIterationDomains
from dace.transformation.passes.canonicalize.normalization.normalize_loops_and_maps import NormalizeLoopsAndMaps


def scoped_sdfg() -> tuple[dace.SDFG, ControlFlowRegion, symbolic.Premise]:
    sdfg = dace.SDFG("scoped_premise")
    sdfg.add_array("idx", [8], dace.int64)
    region = ControlFlowRegion("arm", sdfg=sdfg)
    sdfg.add_node(region, is_start_block=True)
    region.add_state("body", is_start_block=True)
    checked = symbolic.Premise(
        symbolic.FactKind.BOUND, sympy.Integer(0), source=symbolic.PremiseSource.CHECKED, origin="guarded"
    )
    sdfg.premise_repo.add("idx", checked, at=region)
    return sdfg, region, checked


def test_scoped_premise_is_not_global_and_survives_copy_and_json():
    sdfg, region, checked = scoped_sdfg()
    assert sdfg.premises("idx") == ()
    assert sdfg.premise_repo.get("idx", at=region) == (checked,)
    sdfg.validate()
    copied = copy.deepcopy(sdfg)
    assert list(copied.premise_repo.scopes) == [copied.start_block]
    loaded = dace.SDFG.from_json(sdfg.to_json())
    assert loaded.premise_repo.get("idx", at=loaded.start_block) == (checked,)
    assert loaded.symbol_repo.scopes == {}


def test_scope_of_a_removed_owner_is_dropped_by_serialization():
    sdfg, region, _ = scoped_sdfg()
    sdfg.add_state("other", is_start_block=True)
    sdfg.remove_node(region)
    assert not dace.SDFG.from_json(sdfg.to_json()).premise_repo.scopes


def test_removing_a_container_drops_its_scoped_premises():
    sdfg, region, _ = scoped_sdfg()
    sdfg.remove_data("idx", validate=False)
    assert sdfg.premise_repo.get("idx", at=region) == ()


# Reproducer: a fact a check established for one arm was still read behind a store into its container
@pytest.mark.parametrize("written", ["idx", "starts"])
def test_a_scoped_premise_ends_at_a_store_into_a_container_it_speaks_of(written):
    sdfg = dace.SDFG("premise_behind_a_store")
    sdfg.add_array("idx", [8], dace.int64)
    sdfg.add_array("starts", [3], dace.int64)
    region = ControlFlowRegion("arm", sdfg=sdfg)
    sdfg.add_node(region, is_start_block=True)
    before = region.add_state("before", is_start_block=True)
    store = region.add_state_after(before, "store")
    after = region.add_state_after(store, "after")
    tasklet = store.add_tasklet("set", {}, {"out"}, "out = 0")
    store.add_edge(tasklet, "out", store.add_write(written), None, dace.Memlet(f"{written}[0]"))
    fact = symbolic.Premise(
        symbolic.FactKind.DISTINCT,
        group=symbolic.DistinctGroup.SEGMENT,
        segments="starts",
        source=symbolic.PremiseSource.CHECKED,
    )
    sdfg.premise_repo.add("idx", fact, at=region)
    resolver = SymbolResolver()
    assert resolver.data_facts_at(before, "idx") == (fact,)
    assert resolver.data_facts_at(store, "idx") == (fact,)
    assert resolver.data_facts_at(after, "idx") == ()


def premise_under_an_iterator() -> tuple[dace.SDFG, LoopRegion, ControlFlowRegion]:
    """``for k = 1..N: { idx[x] + (w if kind[x] == k else 0) <= idx[y] }``: a checked arm's premise names ``k``."""
    sdfg = dace.SDFG("premise_under_an_iterator")
    for name in ("N", "w"):
        sdfg.add_symbol(name, dace.int64)
    for name in ("idx", "kind"):
        sdfg.add_array(name, ["N"], dace.int64)
    loop = LoopRegion("kinds", "k < N + 1", "k", "k = 1", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    arm = ControlFlowRegion("arm", sdfg=sdfg)
    loop.add_node(arm, is_start_block=True)
    arm.add_state("body", is_start_block=True)
    width = symbolic.pystr_to_symbolic("IfExpr(Eq(kind[x], k), w, 0)")
    fact = symbolic.Premise(
        symbolic.FactKind.ORDER, 0, width=width, element="x", source=symbolic.PremiseSource.CHECKED
    )
    sdfg.premise_repo.add("idx", fact, at=arm)
    return sdfg, loop, arm


def scoped_width(sdfg: dace.SDFG, arm: ControlFlowRegion) -> sympy.Basic:
    (fact,) = sdfg.premise_repo.get("idx", at=arm)
    return fact.width


# Reproducer: QE init_us_2_acc. The normalized species loop counts from 0, and the checked arm's segments kept naming
# the species of the loop that counted from 1
@pytest.mark.parametrize("normalize", [NormalizeLoopsAndMaps, NormalizeIterationDomains])
def test_shifting_a_loop_shifts_the_premises_inside_it(normalize):
    sdfg, loop, arm = premise_under_an_iterator()
    assert normalize().apply_pass(sdfg, {}) is not None
    assert loop.init_statement.as_string == "k = 0"
    assert scoped_width(sdfg, arm) == symbolic.pystr_to_symbolic("IfExpr(Eq(kind[x], k + 1), w, 0)")


@pytest.mark.parametrize("whole", [True, False])
def test_substituting_a_symbol_reaches_the_premises_of_the_regions_once(whole):
    sdfg, loop, arm = premise_under_an_iterator()
    (sdfg if whole else loop).replace_dict({"w": "w + 1"})
    assert scoped_width(sdfg, arm) == symbolic.pystr_to_symbolic("IfExpr(Eq(kind[x], k), w + 1, 0)")


def test_premises_about_data_under_the_symbol_repo_refuse_to_load():
    sdfg, _, _ = scoped_sdfg()
    saved = sdfg.to_json()
    saved["attributes"]["symbol_repo"]["data"] = {"idx": []}
    with pytest.raises(ValueError, match="premise"):
        dace.SDFG.from_json(saved)


if __name__ == "__main__":
    test_scoped_premise_is_not_global_and_survives_copy_and_json()
    test_scope_of_a_removed_owner_is_dropped_by_serialization()
    test_removing_a_container_drops_its_scoped_premises()
    test_a_scoped_premise_ends_at_a_store_into_a_container_it_speaks_of("idx")
    test_a_scoped_premise_ends_at_a_store_into_a_container_it_speaks_of("starts")
    test_shifting_a_loop_shifts_the_premises_inside_it(NormalizeLoopsAndMaps)
    test_shifting_a_loop_shifts_the_premises_inside_it(NormalizeIterationDomains)
    test_substituting_a_symbol_reaches_the_premises_of_the_regions_once(True)
    test_substituting_a_symbol_reaches_the_premises_of_the_regions_once(False)
    test_premises_about_data_under_the_symbol_repo_refuse_to_load()
