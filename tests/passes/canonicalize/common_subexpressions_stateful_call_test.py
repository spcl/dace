# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Two calls without any input are two values."""

import dace
from dace.transformation.passes.canonicalize.common_subexpressions import merge_duplicate_values


# Reproducer (never remove): two rand() tasklets were merged, both outputs got one number (value-forwarding-2)
def test_two_calls_without_an_input_stay_two_tasklets():
    sdfg = dace.SDFG("two_random_numbers")
    state = sdfg.add_state()
    for name in ("x", "y"):
        sdfg.add_scalar(name, dace.int64, transient=True)
        tasklet = state.add_tasklet(f"draw_{name}", {}, {"o"}, "o = rand()")
        state.add_edge(tasklet, "o", state.add_access(name), None, dace.Memlet(f"{name}[0]"))
    assert merge_duplicate_values(sdfg, state, {"x": 1, "y": 1}) == {}
    assert len([node for node in state.nodes() if isinstance(node, dace.nodes.Tasklet)]) == 2


if __name__ == "__main__":
    test_two_calls_without_an_input_stay_two_tasklets()
