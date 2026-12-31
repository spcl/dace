# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A C++ tasklet that pushes into a persistent stream names the stream that the state struct holds."""

import dace


def push_from_cpp() -> dace.SDFG:
    sdfg = dace.SDFG("push_from_cpp")
    sdfg.add_stream("queue", dace.int32, buffer_size=4, transient=True, lifetime=dace.AllocationLifetime.Persistent)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("push_one", {}, {"o"}, "o.push(1);", dace.Language.CPP)
    state.add_edge(tasklet, "o", state.add_write("queue"), None, dace.Memlet("queue[0]", dynamic=True))
    return sdfg


# Reproducer (never remove): the tasklet named the stream without the state struct, which did not compile
def test_the_tasklet_names_the_stream_of_the_state_struct():
    code = "".join(obj.clean_code for obj in push_from_cpp().generate_code() if obj.language == "cpp")
    assert "auto &o = __state->__0_queue;" in code


if __name__ == "__main__":
    test_the_tasklet_names_the_stream_of_the_state_struct()
