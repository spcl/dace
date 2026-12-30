# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Control flow regions are always used: no SDFG flag or transformation marker decides whether passes may run."""

import json
import warnings

import pytest

import dace
from dace.sdfg.propagation import propagate_states
from dace.sdfg.state import LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation as xf


@dace.program
def loop_program(A: dace.float64[10]):
    for i in range(10):
        A[i] = A[i] + 1


class RenameMarkedStates(xf.MultiStateTransformation):
    """A multi-state transformation without any control-flow marker, which renames states labeled ``mark_me``."""

    state = xf.PatternNode(dace.SDFGState)

    @classmethod
    def expressions(cls):
        return [dace.sdfg.utils.node_path_graph(cls.state)]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        return self.state.label == "mark_me"

    def apply(self, graph, sdfg):
        self.state.label = "renamed"


def test_loading_old_sdfg_with_removed_flag():
    sdfg = loop_program.to_sdfg()
    json_obj = sdfg.to_json()
    # SDFG files saved by DaCe 1.x carry the removed property
    json_obj["attributes"]["using_explicit_control_flow"] = True

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loaded = dace.SDFG.from_json(json.loads(json.dumps(json_obj)))

    assert any(isinstance(block, LoopRegion) for block in loaded.all_control_flow_regions())
    assert "using_explicit_control_flow" not in loaded.to_json()["attributes"]


def test_deprecated_marker_is_a_no_op():
    with pytest.warns(DeprecationWarning, match="explicit_cf_compatible"):

        @xf.explicit_cf_compatible
        class MarkedPass(ppl.Pass):
            def modifies(self):
                return ppl.Modifies.Nothing

            def should_reapply(self, modified):
                return False

            def apply_pass(self, sdfg, pipeline_results):
                return None

    assert "__explicit_cf_compatible__" not in vars(MarkedPass)


def test_pattern_matching_applies_unmarked_transformation_in_region():
    sdfg = loop_program.to_sdfg()
    loop = next(region for region in sdfg.all_control_flow_regions() if isinstance(region, LoopRegion))
    marked = loop.add_state_after(loop.sink_nodes()[0], "mark_me")

    applied = sdfg.apply_transformations_repeated(RenameMarkedStates)

    assert applied == 1
    assert marked.label == "renamed"


def test_state_propagation_of_sdfg_built_without_frontend():
    # SDFGs built through the API used to take a state-machine algorithm that does not look into loop regions
    sdfg = dace.SDFG("built_without_frontend")
    sdfg.add_array("B", [10], dace.float64)
    loop = LoopRegion("inner_loop", "j < 10", "j", "j = 0", "j = j + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("increment", {"x"}, {"y"}, "y = x + 1")
    body.add_edge(body.add_read("B"), None, tasklet, "x", dace.Memlet("B[j]"))
    body.add_edge(tasklet, "y", body.add_write("B"), None, dace.Memlet("B[j]"))

    propagate_states(sdfg)

    assert body.executions == 10
    assert not body.dynamic_executions
    assert "j" in body.ranges


if __name__ == "__main__":
    test_loading_old_sdfg_with_removed_flag()
    test_deprecated_marker_is_a_no_op()
    test_pattern_matching_applies_unmarked_transformation_in_region()
    test_state_propagation_of_sdfg_built_without_frontend()
