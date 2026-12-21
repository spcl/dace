# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import copy

import pytest
import sympy

import dace
from dace import symbolic
from dace.sdfg.state import ControlFlowRegion


def scoped_sdfg() -> tuple[dace.SDFG, ControlFlowRegion, symbolic.Premise]:
    sdfg = dace.SDFG("scoped_premise")
    sdfg.add_array("idx", [8], dace.int64)
    region = ControlFlowRegion("arm", sdfg=sdfg)
    sdfg.add_node(region, is_start_block=True)
    region.add_state("body", is_start_block=True)
    checked = symbolic.Premise(
        symbolic.PremiseKind.BOUND, sympy.Integer(0), source=symbolic.PremiseSource.CHECKED, origin="guarded"
    )
    sdfg.premise_repo.add("idx", checked, at=region)
    return sdfg, region, checked


def test_scoped_premise_is_not_global_and_survives_copy_and_json():
    sdfg, region, checked = scoped_sdfg()
    assert sdfg.data_assumptions("idx") == ()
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
    test_premises_about_data_under_the_symbol_repo_refuse_to_load()
