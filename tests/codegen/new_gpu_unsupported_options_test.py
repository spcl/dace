# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The new GPU code generator refuses the options that only the old one implements."""

import pytest

import dace
from dace import dtypes


@pytest.mark.parametrize("option, value", (("chiplet_number", 6), ("syncdebug", True)))
def test_an_option_of_the_old_generator_is_refused(option, value):
    sdfg = dace.SDFG(f"refuse_{option}")
    sdfg.add_array("A", [64], dace.int32, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_state().add_mapped_tasklet(
        "fill",
        {"i": "0:64"},
        {},
        "o = i",
        {"o": dace.Memlet("A[i]")},
        schedule=dtypes.ScheduleType.GPU_Device,
        external_edges=True,
    )
    with dace.config.temporary_config():
        dace.Config.set("compiler", "cuda", "implementation", value="new")
        dace.Config.set("compiler", "cuda", option, value=value)
        with pytest.raises(NotImplementedError, match=option):
            sdfg.generate_code()


if __name__ == "__main__":
    test_an_option_of_the_old_generator_is_refused("chiplet_number", 6)
    test_an_option_of_the_old_generator_is_refused("syncdebug", True)
