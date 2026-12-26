# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A repeated application asks a refused match again only once nothing else applies."""

import collections

import dace
from dace.sdfg import nodes
from dace.transformation import transformation as xf
from dace.transformation.passes.pattern_matching import PatternMatchAndApplyRepeated


class Rename(xf.SingleStateTransformation):
    """Renames ``lift*`` tasklets to ``done*``; ``after*`` ones too, once no ``lift*`` tasklet is left."""

    tasklet = xf.PatternNode(nodes.Tasklet)
    asked: collections.Counter = collections.Counter()

    @classmethod
    def expressions(cls):
        return [dace.sdfg.utils.node_path_graph(cls.tasklet)]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        label = self.tasklet.label
        self.asked[label] += 1
        if label.startswith("after"):
            return not any(n.label.startswith("lift") for n in graph.nodes() if isinstance(n, nodes.Tasklet))
        return label.startswith("lift")

    def apply(self, graph, sdfg):
        self.tasklet.label = "done_" + self.tasklet.label


def apply(labels: list[str]) -> tuple[list[str], collections.Counter]:
    sdfg = dace.SDFG("refused")
    state = sdfg.add_state(is_start_block=True)
    tasklets = [state.add_tasklet(label, {}, {}, "") for label in labels]
    Rename.asked = collections.Counter()
    PatternMatchAndApplyRepeated([Rename()], validate=False).apply_pass(sdfg, {})
    return [t.label for t in tasklets], Rename.asked


def test_a_refused_match_is_not_asked_after_every_application():
    labels, asked = apply(["never", "lift0", "lift1", "lift2", "lift3"])
    assert labels == ["never", "done_lift0", "done_lift1", "done_lift2", "done_lift3"]
    # Once before the applications, once after all of them
    assert asked["never"] == 2


def test_a_match_an_application_makes_valid_is_still_applied():
    labels, _ = apply(["after", "lift0", "lift1"])
    assert labels == ["done_after", "done_lift0", "done_lift1"]


if __name__ == "__main__":
    test_a_refused_match_is_not_asked_after_every_application()
    test_a_match_an_application_makes_valid_is_still_applied()
