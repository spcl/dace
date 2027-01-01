# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.

import dace


# Reproducer (never remove): a timer on a state also timed each tasklet, even in device code (second #2259 review, 5)
def test_a_timed_state_does_not_time_its_tasklets():
    sdfg = dace.SDFG("timed_state")
    sdfg.add_array("A", [8], dace.float64)
    state = sdfg.add_state()
    state.instrument = dace.InstrumentationType.Timer
    state.add_mapped_tasklet("fill", {"i": "0:8"}, {}, "o = i", {"o": dace.Memlet("A[i]")}, external_edges=True)
    code = sdfg.generate_code()[0].clean_code
    assert code.count("report.add_completion(") == 1, code


# Reproducer (never remove): a state timer ended before the GPU work of the state (#2259 review 9)
def test_a_timed_state_waits_for_its_gpu_work():
    sdfg = dace.SDFG("timed_gpu_state")
    sdfg.add_array("A", [8], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("B", [8], dace.float64)
    state = sdfg.add_state()
    state.instrument = dace.InstrumentationType.Timer
    state.add_mapped_tasklet(
        "fill",
        {"i": "0:8"},
        {},
        "o = i",
        {"o": dace.Memlet("A[i]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    host = sdfg.add_state_after(state, "host")
    host.instrument = dace.InstrumentationType.Timer
    host.add_mapped_tasklet("set", {"i": "0:8"}, {}, "o = i", {"o": dace.Memlet("B[i]")}, external_edges=True)
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="new"):
        code = sdfg.generate_code()[0].clean_code

    first_end = code.index("report.add_completion(")
    assert "StreamSynchronize(" in code[:first_end], code
    assert code.count("report.add_completion(") == 2, code


if __name__ == "__main__":
    test_a_timed_state_does_not_time_its_tasklets()
    test_a_timed_state_waits_for_its_gpu_work()
