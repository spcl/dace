# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The instrumentation of a state covers the state, and not each tasklet in it."""

import dace


# Reproducer (never remove): a timer on a state also timed every tasklet in it, in device code too (second #2259 review, 5)
def test_a_timed_state_does_not_time_its_tasklets():
    sdfg = dace.SDFG("timed_state")
    sdfg.add_array("A", [8], dace.float64)
    state = sdfg.add_state()
    state.instrument = dace.InstrumentationType.Timer
    state.add_mapped_tasklet("fill", {"i": "0:8"}, {}, "o = i", {"o": dace.Memlet("A[i]")}, external_edges=True)
    code = sdfg.generate_code()[0].clean_code
    assert code.count("report.add_completion(") == 1, code


if __name__ == "__main__":
    test_a_timed_state_does_not_time_its_tasklets()
